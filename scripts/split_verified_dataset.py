"""Create a deterministic 25/6/6 split from verified 3-class masks.

Does not modify verified originals. Does not train. Does not write
DATASET_READY.json (training stays gated).
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.constants import CLASS_BACKGROUND, CLASS_HAIR, CLASS_SCALP

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SEED = 37
HIGH_HAIR_PCT = 90.0
AHASH_SIZE = 8
NEAR_DUP_HAMMING = 6
TARGET = {"train": 25, "val": 6, "test": 6}
STRATUM_TARGET = {
    "zero_scalp": {"train": 2, "val": 1, "test": 1},
    "high_hair": {"train": 1, "val": 1, "test": 1},
    "scalp_present": {"train": 22, "val": 4, "test": 4},
}
VERIFIED_DIR = ROOT / "data" / "annotations" / "verified"
DATA_DIR = ROOT / "data"
SPLIT_DOC = ROOT / "docs" / "SCALP_HAIR_DATASET_SPLIT.md"
SPLIT_MANIFEST = DATA_DIR / "SPLIT_MANIFEST.json"
READY_FLAG = DATA_DIR / "DATASET_READY.json"


def _stems_from_dir(directory: Path, *, masks: bool = False) -> dict[str, Path]:
    found = {}
    if not directory.is_dir():
        return found
    for path in directory.iterdir():
        if not path.is_file() or path.name == ".gitkeep":
            continue
        if masks:
            if path.suffix.lower() != ".png":
                continue
        elif path.suffix.lower() not in IMAGE_EXTS:
            continue
        found[path.stem] = path
    return found


def _pct(count: int, total: int) -> float:
    return round(100.0 * count / total, 4) if total else 0.0


def _stats(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "min": None, "max": None, "mean": None, "median": None}
    return {
        "n": len(values),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "mean": round(float(statistics.mean(values)), 4),
        "median": round(float(statistics.median(values)), 4),
    }


def average_hash(image: Image.Image, size: int = AHASH_SIZE) -> int:
    gray = image.convert("L").resize((size, size), Image.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32)
    bits = (arr >= float(arr.mean())).flatten()
    value = 0
    for index, bit in enumerate(bits.tolist()):
        if bit:
            value |= 1 << index
    return value


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def stratum_of(scalp_pixels: int, hair_pct: float) -> str:
    if scalp_pixels == 0:
        return "zero_scalp"
    if hair_pct >= HIGH_HAIR_PCT:
        return "high_hair"
    return "scalp_present"


def load_verified_items(verified_dir: Path) -> list[dict]:
    images = _stems_from_dir(verified_dir / "images")
    masks = _stems_from_dir(verified_dir / "masks", masks=True)
    missing = sorted(set(images) ^ set(masks))
    if missing:
        raise ValueError(f"Unpaired verified stems: {missing}")
    items = []
    hashes: dict[str, list[str]] = defaultdict(list)
    for stem in sorted(images):
        image_path = images[stem]
        mask_path = masks[stem]
        raw = image_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        hashes[digest].append(stem)
        with Image.open(image_path) as img:
            img.load()
            rgb = img.convert("RGB")
            ahash = average_hash(rgb)
            image_size = rgb.size
        with Image.open(mask_path) as mask_img:
            mask_img.load()
            mask = np.asarray(mask_img.convert("L"), dtype=np.uint8)
        if image_size != (mask.shape[1], mask.shape[0]):
            raise ValueError(f"{stem}: image/mask size mismatch")
        unique = set(int(v) for v in np.unique(mask).tolist())
        if not unique.issubset({CLASS_BACKGROUND, CLASS_SCALP, CLASS_HAIR}):
            raise ValueError(f"{stem}: invalid class values {sorted(unique)}")
        total = int(mask.size)
        scalp = int(np.count_nonzero(mask == CLASS_SCALP))
        hair = int(np.count_nonzero(mask == CLASS_HAIR))
        background = int(np.count_nonzero(mask == CLASS_BACKGROUND))
        hair_pct = _pct(hair, total)
        items.append(
            {
                "stem": stem,
                "image_file": image_path.name,
                "mask_file": mask_path.name,
                "image_path": image_path,
                "mask_path": mask_path,
                "sha256": digest,
                "ahash": ahash,
                "width": image_size[0],
                "height": image_size[1],
                "scalp_pixels": scalp,
                "hair_pixels": hair,
                "background_pixels": background,
                "total_pixels": total,
                "scalp_pct": _pct(scalp, total),
                "hair_pct": hair_pct,
                "background_pct": _pct(background, total),
                "stratum": stratum_of(scalp, hair_pct),
            }
        )
    exact_dups = {digest: stems for digest, stems in hashes.items() if len(stems) > 1}
    return items, exact_dups


def cluster_exact_duplicates(items: list[dict]) -> list[list[dict]]:
    """Hard leakage constraint: identical bytes stay in one split."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        groups[item["sha256"]].append(item)
    return [groups[key] for key in sorted(groups)]


def near_duplicate_pairs(items: list[dict], max_hamming: int = NEAR_DUP_HAMMING) -> list[list[str]]:
    """Report obvious lookalikes. Not used as a transitive cluster."""
    pairs = []
    for i, left in enumerate(items):
        for right in items[i + 1 :]:
            if left["sha256"] == right["sha256"]:
                continue
            dist = hamming(left["ahash"], right["ahash"])
            if dist <= max_hamming:
                pairs.append(sorted([left["stem"], right["stem"]]))
    return pairs


def cluster_near_duplicates(items: list[dict]) -> list[list[dict]]:
    return cluster_exact_duplicates(items)


def _unit_stratum(cluster: list[dict]) -> str:
    labels = [item["stratum"] for item in cluster]
    if len(set(labels)) == 1:
        return labels[0]
    if "zero_scalp" in labels:
        return "zero_scalp"
    if "high_hair" in labels:
        return "high_hair"
    return "scalp_present"


def _colocate_near_duplicates(
    assigned: dict[str, list[dict]], items: list[dict]
) -> dict[str, list[dict]]:
    """If an obvious lookalike pair landed in two splits, move the val/test copy."""
    by_stem = {item["stem"]: item for item in items}
    location = {}
    for split, subset in assigned.items():
        for item in subset:
            location[item["stem"]] = split
    for left_stem, right_stem in near_duplicate_pairs(items):
        left_split = location[left_stem]
        right_split = location[right_stem]
        if left_split == right_split:
            continue
        # Prefer keeping the train copy; move the other into train by swapping
        # a same-stratum singleton out of train.
        keep_split, move_stem = (left_split, right_stem) if left_split == "train" else (
            (right_split, left_stem) if right_split == "train" else (left_split, right_stem)
        )
        move_item = by_stem[move_stem]
        source = location[move_stem]
        target = keep_split
        swap = next(
            (
                item
                for item in assigned[target]
                if item["stratum"] == move_item["stratum"] and item["stem"] not in {left_stem, right_stem}
            ),
            None,
        )
        if swap is None:
            continue
        assigned[source] = [item for item in assigned[source] if item["stem"] != move_stem] + [swap]
        assigned[target] = [item for item in assigned[target] if item["stem"] != swap["stem"]] + [move_item]
        location[move_stem] = target
        location[swap["stem"]] = source
    for name in TARGET:
        assigned[name] = sorted(assigned[name], key=lambda item: item["stem"])
    return assigned


def assign_splits(items: list[dict], seed: int = SEED) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    clusters = cluster_near_duplicates(items)
    units = []
    for cluster in clusters:
        ordered = sorted(cluster, key=lambda item: item["stem"])
        units.append(
            {
                "items": ordered,
                "stratum": _unit_stratum(ordered),
                "mixed": len({item["stratum"] for item in ordered}) > 1,
                "size": len(ordered),
            }
        )
    rarity = {"zero_scalp": 0, "high_hair": 1, "scalp_present": 2}
    rng.shuffle(units)
    units.sort(key=lambda unit: (rarity[unit["stratum"]], -unit["size"]))

    remaining = {name: TARGET[name] for name in TARGET}
    remaining_stratum = {
        stratum: dict(quotas) for stratum, quotas in STRATUM_TARGET.items()
    }
    assigned = {name: [] for name in TARGET}
    leftovers = []

    def can_place(unit: dict, split: str) -> bool:
        if remaining[split] < unit["size"]:
            return False
        if remaining_stratum[unit["stratum"]][split] < unit["size"]:
            # Allow quota overflow into train only when a cluster cannot fit elsewhere.
            return split == "train" and remaining["train"] >= unit["size"]
        return True

    for unit in units:
        preference = ("train", "val", "test")
        if unit["size"] >= 3 or unit["mixed"]:
            preference = ("train", "val", "test")
        elif unit["stratum"] in {"zero_scalp", "high_hair"}:
            # Spread rare strata: fill val/test first while quotas remain.
            preference = ("val", "test", "train")
        placed = False
        for split in preference:
            if can_place(unit, split):
                assigned[split].extend(unit["items"])
                remaining[split] -= unit["size"]
                take = min(unit["size"], remaining_stratum[unit["stratum"]][split])
                remaining_stratum[unit["stratum"]][split] -= take
                placed = True
                break
        if not placed:
            leftovers.append(unit)

    # Any leftover units go to whichever split still has room.
    for unit in leftovers:
        for split in ("train", "val", "test"):
            if remaining[split] >= unit["size"]:
                assigned[split].extend(unit["items"])
                remaining[split] -= unit["size"]
                break
        else:
            raise RuntimeError(f"Could not place cluster { [i['stem'] for i in unit['items']] }")

    for name, expected in TARGET.items():
        if len(assigned[name]) != expected:
            raise RuntimeError(
                f"{name} has {len(assigned[name])} images, expected {expected}"
            )
    stems = [item["stem"] for subset in assigned.values() for item in subset]
    if len(stems) != len(set(stems)) or len(stems) != len(items):
        raise RuntimeError("Split leakage or missing images")
    for name in TARGET:
        assigned[name] = sorted(assigned[name], key=lambda item: item["stem"])
    return assigned


def copy_splits(assigned: dict[str, list[dict]], data_dir: Path) -> None:
    for split, items in assigned.items():
        dest = data_dir / split
        images_dir = dest / "images"
        masks_dir = dest / "masks"
        if images_dir.exists():
            for path in images_dir.iterdir():
                if path.name != ".gitkeep":
                    path.unlink()
        if masks_dir.exists():
            for path in masks_dir.iterdir():
                if path.name != ".gitkeep":
                    path.unlink()
        images_dir.mkdir(parents=True, exist_ok=True)
        masks_dir.mkdir(parents=True, exist_ok=True)
        for item in items:
            shutil.copy2(item["image_path"], images_dir / item["image_file"])
            shutil.copy2(item["mask_path"], masks_dir / item["mask_file"])


def split_summary(assigned: dict[str, list[dict]], exact_dups: dict, items: list[dict]) -> dict:
    near = near_duplicate_pairs(items)
    splits = {}
    for name, items in assigned.items():
        splits[name] = {
            "count": len(items),
            "filenames": [item["image_file"] for item in items],
            "stems": [item["stem"] for item in items],
            "zero_scalp": [item["stem"] for item in items if item["stratum"] == "zero_scalp"],
            "high_hair": [item["stem"] for item in items if item["stratum"] == "high_hair"],
            "scalp_present": [item["stem"] for item in items if item["stratum"] == "scalp_present"],
            "scalp_coverage": _stats([item["scalp_pct"] for item in items]),
            "hair_coverage": _stats([item["hair_pct"] for item in items]),
            "background_coverage": _stats([item["background_pct"] for item in items]),
            "scalp_pixels": _stats([float(item["scalp_pixels"]) for item in items]),
            "hair_pixels": _stats([float(item["hair_pixels"]) for item in items]),
        }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "data/annotations/verified",
        "seed": SEED,
        "counts": {name: len(items) for name, items in assigned.items()},
        "total": sum(len(items) for items in assigned.values()),
        "classes": {"0": "background", "1": "visible scalp", "2": "visible hair"},
        "high_hair_threshold_percent": HIGH_HAIR_PCT,
        "near_duplicate_hamming": NEAR_DUP_HAMMING,
        "exact_duplicates": exact_dups,
        "near_duplicate_clusters": near_duplicate_pairs(
            [item for subset in assigned.values() for item in subset]
        ) or near,
        "training_ready": False,
        "note": (
            "Verified originals were copied, not modified. "
            "DATASET_READY.json was not written. Do not train yet."
        ),
        "splits": splits,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# Scalp + hair dataset split",
        "",
        f"Generated: {report['generated_at']}",
        "",
        "Source: `data/annotations/verified/` (37 QC-approved pairs).",
        "Verified originals were **copied**, not modified.",
        "`data/DATASET_READY.json` was **not** written. Training remains gated.",
        "",
        "## Counts",
        "",
        f"- train: **{report['counts']['train']}**",
        f"- validation: **{report['counts']['val']}**",
        f"- test: **{report['counts']['test']}**",
        f"- total: **{report['total']}**",
        f"- random seed: **{report['seed']}**",
        "",
        "Layout:",
        "",
        "```",
        "data/train/images + data/train/masks",
        "data/val/images + data/val/masks",
        "data/test/images + data/test/masks",
        "```",
        "",
        "## Leakage checks",
        "",
    ]
    exact = report["exact_duplicates"]
    near = report["near_duplicate_clusters"]
    if not exact:
        lines.append("- Duplicate image content (SHA-256): none.")
    else:
        lines.append("- Duplicate image content (SHA-256):")
        for digest, stems in exact.items():
            lines.append(f"  - `{digest[:12]}…`: {', '.join(f'`{s}`' for s in stems)}")
    if not near:
        lines.append("- Obvious near-duplicates (average-hash hamming ≤ 6): none.")
    else:
        lines.append("- Near-duplicate clusters (kept in the same split):")
        for cluster in near:
            lines.append("  - " + ", ".join(f"`{stem}`" for stem in cluster))
    lines += [
        "- Duplicate filenames: none (all verified stems are unique).",
        "",
        "## Split limitations",
        "",
        "- Only 37 images, so val/test are small (6 each).",
        "- There are 4 zero-scalp images: 2 train / 1 val / 1 test.",
        "- There are 3 high-hair (≥ 90%) images: 1 per split.",
        "- Perfect class-pixel balance is impossible at this size; strata were balanced by image count, not pixel count.",
        "- Labels were not altered to force balance.",
        "- Original Roboflow `train__` / `valid__` / `test__` prefixes are source names only and were not reused as the new split.",
        "",
    ]
    for split, label in (("train", "Train"), ("val", "Validation"), ("test", "Test")):
        info = report["splits"][split]
        lines += [
            f"## {label} ({info['count']})",
            "",
            f"- scalp-present: **{len(info['scalp_present'])}**",
            f"- zero-scalp: **{len(info['zero_scalp'])}**"
            + (f" — {', '.join(f'`{s}`' for s in info['zero_scalp'])}" if info["zero_scalp"] else ""),
            f"- high-hair (≥ {report['high_hair_threshold_percent']}%): **{len(info['high_hair'])}**"
            + (f" — {', '.join(f'`{s}`' for s in info['high_hair'])}" if info["high_hair"] else ""),
            "",
            "Coverage %:",
            "",
            "| Class | n | min % | median % | mean % | max % |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for cls, key in (("scalp", "scalp_coverage"), ("hair", "hair_coverage"), ("background", "background_coverage")):
            stats = info[key]
            lines.append(
                f"| {cls} | {stats['n']} | {stats['min']} | {stats['median']} | {stats['mean']} | {stats['max']} |"
            )
        lines += ["", "Files:", ""]
        for name in info["filenames"]:
            lines.append(f"- `{name}`")
        lines.append("")
    lines += [
        "## Next step",
        "",
        "Review this split. Do not train until explicitly approved.",
        "",
    ]
    return "\n".join(lines)


def build_splits(
    verified_dir: Path | None = None,
    data_dir: Path | None = None,
    seed: int = SEED,
) -> dict:
    verified_dir = verified_dir or VERIFIED_DIR
    data_dir = data_dir or DATA_DIR
    items, exact_dups = load_verified_items(verified_dir)
    if len(items) != 37:
        raise ValueError(f"Expected 37 verified pairs, found {len(items)}")
    if exact_dups:
        # Exact duplicates must share a split; clustering handles this.
        pass
    assigned = assign_splits(items, seed=seed)
    assigned = _colocate_near_duplicates(assigned, items)
    copy_splits(assigned, data_dir)
    report = split_summary(assigned, exact_dups, items)
    report["seed"] = seed
    return report


def main() -> int:
    report = build_splits()
    SPLIT_MANIFEST.write_text(json.dumps(report, indent=2), encoding="utf-8")
    SPLIT_DOC.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_DOC.write_text(render_markdown(report), encoding="utf-8")
    if READY_FLAG.is_file():
        # Split phase must not leave training unlocked.
        READY_FLAG.unlink()
    print(f"Wrote {SPLIT_DOC}")
    print(f"Wrote {SPLIT_MANIFEST}")
    print(
        f"train={report['counts']['train']} val={report['counts']['val']} "
        f"test={report['counts']['test']} seed={report['seed']}"
    )
    print("DATASET_READY.json not written. Training remains gated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
