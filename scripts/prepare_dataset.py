#!/usr/bin/env python
"""Prepare annotation images and, later, verified train/val/test splits.

Modes:
    --export-images
        Copy photographs out of the original ZIPs for manual annotation.
        Does NOT copy or convert old condition labels into scalp/hair masks.

    --build-splits
        Convert verified 3-class masks in data/annotations/verified into
        70/15/15 splits. Refuses if verified masks are missing.

Original ZIP files are never modified or deleted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.constants import CLASS_HAIR, CLASS_SCALP
from training.region.dataset import READY_FLAG

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ZIPS = [
    ROOT / "data" / "raw" / "scalp" / "scalp-data.zip",
    ROOT / "data" / "raw" / "scalp" / "scalp-Forked.coco.zip",
    ROOT / "data" / "raw" / "hair" / "hair-mask-dataset.zip",
]


def export_images(dest: Path, limit: int | None = None) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    manifest = []
    copied = 0
    seen_hashes = set()
    for zip_path in ZIPS:
        if not zip_path.is_file():
            continue
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                suffix = Path(info.filename).suffix.lower()
                if suffix not in IMAGE_EXTS:
                    continue
                if "mask" in Path(info.filename).name.lower():
                    continue
                raw = zf.read(info.filename)
                digest = hashlib.sha256(raw).hexdigest()
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                try:
                    with Image.open(io_bytes(raw)) as img:
                        img.verify()
                except Exception:
                    continue
                stem = f"{zip_path.stem}__{Path(info.filename).stem}"
                out_name = f"{stem}{suffix if suffix != '.jpeg' else '.jpg'}"
                out_path = dest / out_name
                out_path.write_bytes(raw)
                manifest.append(
                    {
                        "file": out_name,
                        "source_zip": zip_path.name,
                        "inner_path": info.filename,
                        "sha256": digest,
                    }
                )
                copied += 1
                if limit and copied >= limit:
                    break
            if limit and copied >= limit:
                break
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (dest / "README.txt").write_text(
        "Images only. Old condition annotations were NOT copied.\n"
        "Annotate visible scalp (class 1) and all visible hair (class 2).\n"
        "See docs/ANNOTATION_GUIDE.md.\n",
        encoding="utf-8",
    )
    print(f"Exported {copied} unique images to {dest}")
    return copied


def io_bytes(raw: bytes):
    import io

    return io.BytesIO(raw)


def load_verified_pairs(verified_dir: Path) -> list[tuple[Path, Path]]:
    images_dir = verified_dir / "images"
    masks_dir = verified_dir / "masks"
    if not images_dir.is_dir() or not masks_dir.is_dir():
        return []
    pairs = []
    for image_path in sorted(images_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTS:
            continue
        mask_path = masks_dir / f"{image_path.stem}.png"
        if mask_path.is_file():
            pairs.append((image_path, mask_path))
    return pairs


def validate_mask(mask_path: Path, image_path: Path) -> None:
    image = Image.open(image_path).convert("RGB")
    mask = Image.open(mask_path).convert("L")
    if image.size != mask.size:
        raise ValueError(f"{mask_path.name}: size {mask.size} != image {image.size}")
    import numpy as np

    arr = np.asarray(mask)
    unexpected = set(np.unique(arr).tolist()) - {0, CLASS_SCALP, CLASS_HAIR}
    if unexpected:
        raise ValueError(f"{mask_path.name}: unexpected class ids {sorted(unexpected)}")


def group_by_source(pairs: list[tuple[Path, Path]]) -> dict[str, list[tuple[Path, Path]]]:
    groups = defaultdict(list)
    for image_path, mask_path in pairs:
        name = image_path.stem
        source = name.split("__", 1)[0] if "__" in name else name.rsplit("_", 1)[0]
        groups[source].append((image_path, mask_path))
    return groups


def assign_splits(pairs: list[tuple[Path, Path]], seed: int = 13) -> dict[str, list[tuple[Path, Path]]]:
    """70/15/15 without splitting obvious source groups across sets."""
    groups = list(group_by_source(pairs).values())
    rng = random.Random(seed)
    rng.shuffle(groups)
    ordered = [pair for group in groups for pair in group]
    n = len(ordered)
    n_train = int(round(n * 0.70))
    n_val = int(round(n * 0.15))
    # Keep remainder as test; adjust so all images are used.
    if n_train + n_val >= n:
        n_val = max(0, n - n_train - 1) if n > 1 else 0
    splits = {
        "train": ordered[:n_train],
        "val": ordered[n_train : n_train + n_val],
        "test": ordered[n_train + n_val :],
    }
    return splits


def copy_split(pairs: list[tuple[Path, Path]], dest: Path) -> None:
    images_dir = dest / "images"
    masks_dir = dest / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    for image_path, mask_path in pairs:
        shutil.copy2(image_path, images_dir / image_path.name)
        shutil.copy2(mask_path, masks_dir / f"{image_path.stem}.png")


def build_splits(verified_dir: Path, data_dir: Path, min_count: int = 20) -> None:
    """Delegate to the QC-approved 25/6/6 splitter. Does not unlock training."""
    from scripts.split_verified_dataset import build_splits as build_verified_splits
    from scripts.split_verified_dataset import render_markdown
    from scripts.split_verified_dataset import SPLIT_DOC, SPLIT_MANIFEST

    pairs = load_verified_pairs(verified_dir)
    if not pairs:
        print("NOT_READY_FOR_TRAINING")
        print(
            f"No verified image/mask pairs in {verified_dir}/images and {verified_dir}/masks."
        )
        raise SystemExit(2)
    for image_path, mask_path in pairs:
        validate_mask(mask_path, image_path)
    if len(pairs) < min_count:
        print("NOT_READY_FOR_TRAINING")
        print(
            f"Only {len(pairs)} verified masks found. Annotate at least {min_count} "
            "quality masks before splitting."
        )
        raise SystemExit(2)

    report = build_verified_splits(verified_dir=verified_dir, data_dir=data_dir)
    SPLIT_MANIFEST.write_text(json.dumps(report, indent=2), encoding="utf-8")
    SPLIT_DOC.write_text(render_markdown(report), encoding="utf-8")
    ready_path = data_dir / READY_FLAG
    if ready_path.is_file():
        ready_path.unlink()
    print(json.dumps({k: report[k] for k in ("counts", "total", "seed", "training_ready")}, indent=2))
    print("DATASET_READY.json not written. Do not train yet.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-images", action="store_true")
    parser.add_argument("--build-splits", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--min-count", type=int, default=20)
    parser.add_argument(
        "--verified-dir",
        type=Path,
        default=ROOT / "data" / "annotations" / "verified",
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.export_images and not args.build_splits:
        print("Specify --export-images and/or --build-splits.")
        return 1
    if args.export_images:
        export_images(ROOT / "data" / "processed" / "to_annotate", limit=args.limit)
    if args.build_splits:
        build_splits(args.verified_dir, args.data_dir, min_count=args.min_count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
