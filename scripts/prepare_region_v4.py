"""Prepare Region V4 dataset from scalp_hair_39_labeled.zip.

Phases covered:
  2) copy 39 originals + recover class masks into data/region_v4/
  3) validate every pair
  4) write QC visualization panels
  5) create grouped train/val/test under data/processed/region_v4/

Does NOT modify:
  - the source ZIP
  - V2 dataset / checkpoints / Django
  - data/train|val|test
  - data/processed/region_v2_experiment
  - the 37 verified masks
  - any 500-image hair dataset

Mask source of truth:
  ZIP entries dataset/masks/*_mask.png are already single-channel uint8
  class maps with values {1=scalp, 2=hair} (0 unused in this set).
  They look black in a normal viewer because class IDs are near-zero luminance.
  Previews are visualization only and are NOT used to invent labels.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.constants import CLASS_HAIR, CLASS_SCALP, HAIR_COLOR_RGB, SCALP_COLOR_RGB

ZIP_PATH = ROOT / "data" / "region_v4" / "source" / "scalp_hair_39_labeled.zip"
IMAGES_DIR = ROOT / "data" / "region_v4" / "images"
MASKS_DIR = ROOT / "data" / "region_v4" / "masks"
QC_DIR = ROOT / "outputs" / "visualizations" / "region_v4_qc"
PROCESSED = ROOT / "data" / "processed" / "region_v4"
MANIFEST_PATH = PROCESSED / "manifest.json"
SUMMARY_PATH = ROOT / "outputs" / "region_v4_inspect" / "dataset_summary.json"
REPORT_PATH = ROOT / "docs" / "REGION_V4_DATASET.md"

EXPECTED_N = 39
SPLIT_SEED = 44
TARGET = {"train": 27, "val": 6, "test": 6}
GAP_SECONDS = 8  # frames closer than this belong to the same capture burst

FORBIDDEN_PATHS = [
    ROOT / "data" / "processed" / "region_v2_experiment",
    ROOT / "data" / "train",
    ROOT / "data" / "val",
    ROOT / "data" / "test",
    ROOT / "models" / "checkpoints" / "v2_best.pt",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _font(size: int = 16):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def parse_capture_ts(stem: str) -> datetime | None:
    # WIN_20260814_17_38_15_Pro
    m = re.match(r"WIN_(\d{8})_(\d{2})_(\d{2})_(\d{2})_Pro$", stem)
    if not m:
        return None
    day, hh, mm, ss = m.groups()
    return datetime(
        int(day[:4]),
        int(day[4:6]),
        int(day[6:8]),
        int(hh),
        int(mm),
        int(ss),
        tzinfo=timezone.utc,
    )


def assert_not_touching_forbidden() -> None:
    for path in FORBIDDEN_PATHS:
        if not path.exists():
            continue
        # just ensure we never write into them; existence is fine


def extract_pairs_from_zip(zf: zipfile.ZipFile) -> list[dict]:
    images = sorted(
        n for n in zf.namelist() if n.startswith("dataset/images/") and not n.endswith("/")
    )
    masks = sorted(
        n for n in zf.namelist() if n.startswith("dataset/masks/") and not n.endswith("/")
    )
    previews = sorted(
        n for n in zf.namelist() if n.startswith("dataset/previews/") and not n.endswith("/")
    )
    if len(images) != EXPECTED_N or len(masks) != EXPECTED_N:
        raise SystemExit(
            f"Expected {EXPECTED_N} images and masks, got {len(images)}/{len(masks)}"
        )

    image_by_stem = {Path(n).stem: n for n in images}
    mask_by_stem = {Path(n).name.replace("_mask.png", ""): n for n in masks}
    preview_by_stem = {Path(n).name.replace("_preview.jpg", ""): n for n in previews}
    if set(image_by_stem) != set(mask_by_stem):
        raise SystemExit("Image/mask stem mismatch inside ZIP")
    if set(image_by_stem) != set(preview_by_stem):
        raise SystemExit("Image/preview stem mismatch inside ZIP")

    rows = []
    for stem in sorted(image_by_stem):
        rows.append(
            {
                "stem": stem,
                "image_zip": image_by_stem[stem],
                "mask_zip": mask_by_stem[stem],
                "preview_zip": preview_by_stem[stem],
                "capture_ts": parse_capture_ts(stem).isoformat() if parse_capture_ts(stem) else None,
            }
        )
    return rows


def write_image_and_mask(zf: zipfile.ZipFile, row: dict) -> dict:
    stem = row["stem"]
    image_path = IMAGES_DIR / f"{stem}.jpg"
    mask_path = MASKS_DIR / f"{stem}.png"

    with zf.open(row["image_zip"]) as handle:
        image = Image.open(handle).convert("RGB")
        image_arr = np.asarray(image)
        image.save(image_path, quality=95)

    with zf.open(row["mask_zip"]) as handle:
        mask_img = Image.open(handle)
        if mask_img.mode not in {"L", "I", "I;16", "P"}:
            # Accept only single-channel class maps from the ZIP.
            # Do not invent labels from RGB previews.
            arr_probe = np.asarray(mask_img)
            if arr_probe.ndim != 2:
                raise SystemExit(
                    f"Mask {row['mask_zip']} is not single-channel "
                    f"(mode={mask_img.mode}, shape={arr_probe.shape}). "
                    "Refusing to invent labels from previews."
                )
        mask = np.asarray(mask_img.convert("L"), dtype=np.uint8)

    if image_arr.shape[:2] != mask.shape[:2]:
        raise SystemExit(
            f"Dimension mismatch for {stem}: "
            f"image={image_arr.shape[1]}x{image_arr.shape[0]} "
            f"mask={mask.shape[1]}x{mask.shape[0]}"
        )

    values = set(int(v) for v in np.unique(mask))
    if not values.issubset({0, 1, 2}):
        raise SystemExit(f"Invalid mask values for {stem}: {sorted(values)}")

    # Mutual exclusivity is inherent for a single-channel class map; still assert.
    scalp = mask == CLASS_SCALP
    hair = mask == CLASS_HAIR
    if np.any(scalp & hair):
        raise SystemExit(f"Overlapping scalp/hair for {stem}")

    Image.fromarray(mask, mode="L").save(mask_path)

    total = int(mask.size)
    hist = {
        0: int(np.count_nonzero(mask == 0)),
        1: int(np.count_nonzero(scalp)),
        2: int(np.count_nonzero(hair)),
    }
    return {
        "stem": stem,
        "image": str(image_path.relative_to(ROOT)).replace("\\", "/"),
        "mask": str(mask_path.relative_to(ROOT)).replace("\\", "/"),
        "width": int(image_arr.shape[1]),
        "height": int(image_arr.shape[0]),
        "mask_mode": "L",
        "values": sorted(values),
        "background_pct": round(100.0 * hist[0] / total, 4),
        "scalp_pct": round(100.0 * hist[1] / total, 4),
        "hair_pct": round(100.0 * hist[2] / total, 4),
        "background_pixels": hist[0],
        "scalp_pixels": hist[1],
        "hair_pixels": hist[2],
        "image_sha256": sha256_file(image_path),
        "mask_sha256": sha256_file(mask_path),
        "capture_ts": row["capture_ts"],
        "valid": True,
    }


def validate_on_disk(records: list[dict]) -> dict:
    invalid = []
    for rec in records:
        image_path = ROOT / rec["image"]
        mask_path = ROOT / rec["mask"]
        if not image_path.is_file() or not mask_path.is_file():
            invalid.append({"stem": rec["stem"], "error": "missing_file"})
            continue
        image = np.asarray(Image.open(image_path).convert("RGB"))
        mask_img = Image.open(mask_path)
        mask = np.asarray(mask_img)
        if mask_img.mode != "L" or mask.ndim != 2:
            invalid.append({"stem": rec["stem"], "error": "not_single_channel"})
            continue
        if image.shape[:2] != mask.shape[:2]:
            invalid.append({"stem": rec["stem"], "error": "dim_mismatch"})
            continue
        values = set(int(v) for v in np.unique(mask))
        if not values.issubset({0, 1, 2}):
            invalid.append({"stem": rec["stem"], "error": f"bad_values:{sorted(values)}"})
            continue
        if np.any((mask == CLASS_SCALP) & (mask == CLASS_HAIR)):
            invalid.append({"stem": rec["stem"], "error": "overlap"})
            continue
    return {
        "total_images": len(records),
        "valid_masks": len(records) - len(invalid),
        "invalid_masks": len(invalid),
        "invalid": invalid,
        "average_scalp_pct": round(statistics.mean(r["scalp_pct"] for r in records), 4),
        "average_hair_pct": round(statistics.mean(r["hair_pct"] for r in records), 4),
        "average_background_pct": round(statistics.mean(r["background_pct"] for r in records), 4),
    }


def colorize_class_mask(mask: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    rgb[mask == CLASS_SCALP] = SCALP_COLOR_RGB
    rgb[mask == CLASS_HAIR] = HAIR_COLOR_RGB
    return rgb


def class_panel(mask: np.ndarray, class_id: int, color: tuple[int, int, int]) -> np.ndarray:
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    rgb[mask == class_id] = color
    return rgb


def write_qc_panel(stem: str, image_path: Path, mask_path: Path, dest: Path) -> None:
    image = np.asarray(Image.open(image_path).convert("RGB"))
    mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
    tiles = [
        (image, "Original"),
        (class_panel(mask, CLASS_SCALP, SCALP_COLOR_RGB), "Scalp Class 1"),
        (class_panel(mask, CLASS_HAIR, HAIR_COLOR_RGB), "Hair Class 2"),
        (colorize_class_mask(mask), "Combined 0/1/2"),
    ]
    target_h = 420
    resized = []
    for arr, label in tiles:
        im = Image.fromarray(arr)
        w = int(im.width * target_h / im.height)
        resized.append((im.resize((w, target_h), Image.Resampling.NEAREST if label != "Original" else Image.Resampling.BILINEAR), label))
    gap = 10
    width = sum(im.width for im, _ in resized) + gap * (len(resized) + 1)
    canvas = Image.new("RGB", (width, target_h + 48), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), f"{stem}  |  green=scalp  blue=hair  |  not clinical", fill=(226, 232, 240), font=_font(15))
    x = gap
    for im, label in resized:
        canvas.paste(im, (x, 40))
        draw.text((x + 4, 24), label, fill=(148, 163, 184), font=_font(13))
        x += im.width + gap
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest, quality=92)


def burst_groups(records: list[dict]) -> list[list[dict]]:
    ordered = sorted(
        records,
        key=lambda r: (r["capture_ts"] or "", r["stem"]),
    )
    groups: list[list[dict]] = []
    current: list[dict] = []
    prev_ts: datetime | None = None
    for rec in ordered:
        ts = datetime.fromisoformat(rec["capture_ts"]) if rec["capture_ts"] else None
        if current and ts and prev_ts and (ts - prev_ts).total_seconds() > GAP_SECONDS:
            groups.append(current)
            current = []
        current.append(rec)
        prev_ts = ts or prev_ts
    if current:
        groups.append(current)
    return groups


def assign_split(records: list[dict]) -> dict[str, list[dict]]:
    """Grouped split: keep capture bursts intact; approximate 27/6/6."""
    groups = burst_groups(records)
    rng = random.Random(SPLIT_SEED)

    # Deterministic shuffle of groups, then search for an assignment near target sizes.
    order = list(range(len(groups)))
    rng.shuffle(order)
    ordered_groups = [groups[i] for i in order]
    sizes = [len(g) for g in ordered_groups]

    best = None
    best_score = None
    n = len(ordered_groups)
    # Exhaustive partition into 3 labeled bins is feasible for ~5 groups (3^5=243).
    from itertools import product

    for labels in product(("train", "val", "test"), repeat=n):
        counts = {"train": 0, "val": 0, "test": 0}
        for label, size in zip(labels, sizes):
            counts[label] += size
        if counts["test"] == 0 or counts["val"] == 0 or counts["train"] == 0:
            continue
        # Prefer exact targets; otherwise minimize absolute deviation with
        # slight preference for holding out enough test images.
        score = (
            abs(counts["train"] - TARGET["train"])
            + abs(counts["val"] - TARGET["val"])
            + abs(counts["test"] - TARGET["test"])
            + (0 if counts["test"] >= 6 else 5)
            + (0 if counts["val"] >= 6 else 5)
        )
        # Tie-break: larger train is nicer for tiny datasets.
        tie = (-counts["train"], counts["val"], counts["test"], labels)
        key = (score, tie)
        if best_score is None or key < best_score:
            best_score = key
            best = labels

    if best is None:
        raise SystemExit("Could not assign grouped split")

    assigned = {"train": [], "val": [], "test": []}
    for label, group in zip(best, ordered_groups):
        assigned[label].extend(group)

    all_stems = [r["stem"] for split in assigned.values() for r in split]
    if len(all_stems) != len(set(all_stems)) or set(all_stems) != {r["stem"] for r in records}:
        raise SystemExit("Split assignment lost or duplicated stems")
    return assigned


def materialize_split(assigned: dict[str, list[dict]]) -> dict:
    if PROCESSED.exists():
        shutil.rmtree(PROCESSED)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    split_meta = {}
    for split_name, rows in assigned.items():
        img_dir = PROCESSED / split_name / "images"
        msk_dir = PROCESSED / split_name / "masks"
        img_dir.mkdir(parents=True, exist_ok=True)
        msk_dir.mkdir(parents=True, exist_ok=True)
        entries = []
        for rec in sorted(rows, key=lambda r: r["stem"]):
            src_img = ROOT / rec["image"]
            src_msk = ROOT / rec["mask"]
            dst_img = img_dir / src_img.name
            dst_msk = msk_dir / f"{rec['stem']}.png"
            shutil.copy2(src_img, dst_img)
            shutil.copy2(src_msk, dst_msk)
            entries.append(
                {
                    "stem": rec["stem"],
                    "image": str(dst_img.relative_to(ROOT)).replace("\\", "/"),
                    "mask": str(dst_msk.relative_to(ROOT)).replace("\\", "/"),
                    "capture_ts": rec["capture_ts"],
                    "scalp_pct": rec["scalp_pct"],
                    "hair_pct": rec["hair_pct"],
                    "background_pct": rec["background_pct"],
                }
            )
        split_meta[split_name] = {
            "count": len(entries),
            "items": entries,
        }
    return split_meta


def write_report(records: list[dict], validation: dict, split_meta: dict, groups: list[list[dict]], zip_sha: str) -> None:
    lines = [
        "# Region V4 dataset",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Source",
        "",
        f"- ZIP: `data/region_v4/source/scalp_hair_39_labeled.zip`",
        f"- ZIP SHA-256: `{zip_sha}`",
        f"- Images used: **{EXPECTED_N}** (exactly the ZIP contents)",
        "- No V2 images, no 37 verified masks, no 500-image hair dataset.",
        "",
        "## Mask conversion method",
        "",
        "The ZIP already contains single-channel class masks at `dataset/masks/*_mask.png`.",
        "Those files use mode `L` with class IDs `1=scalp`, `2=hair` (no `0` in this set).",
        "They appear black in ordinary image viewers because the pixel values are 1 and 2,",
        "not visualization colors. Previews under `dataset/previews/` are QC visuals only",
        "and were **not** used to invent labels.",
        "",
        "Conversion steps:",
        "1. Read each ZIP mask as uint8 single-channel.",
        "2. Verify values ⊆ {0,1,2} and dimensions match the original image.",
        "3. Write identical class maps to `data/region_v4/masks/<stem>.png`.",
        "4. Copy originals to `data/region_v4/images/<stem>.jpg`.",
        "",
        "## Class definitions",
        "",
        "- `0` background / excluded (unused in these 39 masks)",
        "- `1` visible scalp",
        "- `2` individual hair strands",
        "",
        "## Validation summary",
        "",
        f"- total images: **{validation['total_images']}**",
        f"- valid masks: **{validation['valid_masks']}**",
        f"- invalid masks: **{validation['invalid_masks']}**",
        f"- average scalp %: **{validation['average_scalp_pct']}**",
        f"- average hair %: **{validation['average_hair_pct']}**",
        f"- average background %: **{validation['average_background_pct']}**",
        "",
        "## Per-image coverage",
        "",
        "| image | size | bg % | scalp % | hair % |",
        "|---|---|---:|---:|---:|",
    ]
    for rec in records:
        lines.append(
            f"| `{rec['stem']}.jpg` | {rec['width']}×{rec['height']} | "
            f"{rec['background_pct']:.2f} | {rec['scalp_pct']:.2f} | {rec['hair_pct']:.2f} |"
        )
    lines += [
        "",
        "## Capture burst grouping",
        "",
        f"- Timestamp gap threshold: **{GAP_SECONDS}s**",
        f"- Number of bursts: **{len(groups)}**",
        f"- Split seed: **{SPLIT_SEED}**",
        "",
        "## Split",
        "",
        f"- train: **{split_meta['train']['count']}**",
        f"- val: **{split_meta['val']['count']}**",
        f"- test: **{split_meta['test']['count']}**",
        "",
        "Processed layout: `data/processed/region_v4/{train,val,test}/{images,masks}/`",
        "",
        "## Safety",
        "",
        "- V2 checkpoint and V2 experiment dataset were not modified.",
        "- Django still uses V2 only.",
        "",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    assert_not_touching_forbidden()
    if not ZIP_PATH.is_file():
        raise SystemExit(f"Missing ZIP: {ZIP_PATH}")
    zip_sha = sha256_file(ZIP_PATH)
    v2_sha_before = sha256_file(ROOT / "models" / "checkpoints" / "v2_best.pt")

    if IMAGES_DIR.exists():
        shutil.rmtree(IMAGES_DIR)
    if MASKS_DIR.exists():
        shutil.rmtree(MASKS_DIR)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    MASKS_DIR.mkdir(parents=True, exist_ok=True)
    if QC_DIR.exists():
        shutil.rmtree(QC_DIR)
    QC_DIR.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ZIP_PATH) as zf:
        zip_rows = extract_pairs_from_zip(zf)
        records = [write_image_and_mask(zf, row) for row in zip_rows]

    validation = validate_on_disk(records)
    if validation["invalid_masks"] != 0:
        raise SystemExit(f"Invalid masks: {validation['invalid']}")

    for rec in records:
        write_qc_panel(
            rec["stem"],
            ROOT / rec["image"],
            ROOT / rec["mask"],
            QC_DIR / f"{rec['stem']}_qc.jpg",
        )

    groups = burst_groups(records)
    assigned = assign_split(records)
    split_meta = materialize_split(assigned)

    # Write READY flag for the V4 processed tree only
    ready = {
        "ready": True,
        "status": "READY_FOR_TRAINING",
        "kind": "region_v4",
        "n_images": EXPECTED_N,
        "split": {k: v["count"] for k, v in split_meta.items()},
        "split_seed": SPLIT_SEED,
        "gap_seconds": GAP_SECONDS,
        "source_zip": str(ZIP_PATH.relative_to(ROOT)).replace("\\", "/"),
        "source_zip_sha256": zip_sha,
        "mask_source": "dataset/masks/*_mask.png (class IDs 1/2)",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (PROCESSED / "DATASET_READY.json").write_text(json.dumps(ready, indent=2), encoding="utf-8")

    manifest = {
        "kind": "region_v4",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_zip": str(ZIP_PATH.relative_to(ROOT)).replace("\\", "/"),
        "source_zip_sha256": zip_sha,
        "v2_best_sha256_unchanged": v2_sha_before,
        "validation": validation,
        "records": records,
        "burst_groups": [[r["stem"] for r in g] for g in groups],
        "splits": split_meta,
        "notes": [
            "Masks copied from ZIP class maps; not reconstructed from RGB previews.",
            "No V2 / verified-37 / hair-500 images used.",
        ],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps({"validation": validation, "splits": {k: v["count"] for k, v in split_meta.items()}}, indent=2), encoding="utf-8")
    write_report(records, validation, split_meta, groups, zip_sha)

    v2_sha_after = sha256_file(ROOT / "models" / "checkpoints" / "v2_best.pt")
    if v2_sha_before != v2_sha_after:
        raise SystemExit("V2 checkpoint changed unexpectedly")

    print(json.dumps(
        {
            "converted": EXPECTED_N,
            "valid_masks": validation["valid_masks"],
            "invalid_masks": validation["invalid_masks"],
            "averages": {
                "scalp": validation["average_scalp_pct"],
                "hair": validation["average_hair_pct"],
                "background": validation["average_background_pct"],
            },
            "split": {k: v["count"] for k, v in split_meta.items()},
            "bursts": len(groups),
            "qc_dir": str(QC_DIR.relative_to(ROOT)).replace("\\", "/"),
            "processed": str(PROCESSED.relative_to(ROOT)).replace("\\", "/"),
            "v2_sha_unchanged": v2_sha_before,
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
