"""Stage 23 SAFE extra conversions and build a 60-image Region V2 split.

Does not modify original ZIPs, verified 37 masks, V1 train/val/test,
DATASET_READY.json, or checkpoints. Does not train.
Does not import REQUIRES_REVIEW or NOT_USABLE samples.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.constants import (
    CLASS_BACKGROUND,
    CLASS_HAIR,
    CLASS_SCALP,
    HAIR_COLOR_RGB,
    SCALP_COLOR_RGB,
)
from ml.postprocessing import build_overlay
from scripts.split_verified_dataset import average_hash, hamming, stratum_of

AUDIT_JSON = ROOT / "outputs" / "audit" / "scalp_extra_conversion_audit.json"
EXTRACT_ROOT = ROOT / "data" / "processed" / "scalp_extra_audit"
CAND_SRC = ROOT / "outputs" / "scalp_extra_conversion_candidates"
STAGE_DIR = ROOT / "data" / "processed" / "region_v2_candidates"
EXPERIMENT_DIR = ROOT / "data" / "processed" / "region_v2_experiment"
VERIFIED_DIR = ROOT / "data" / "annotations" / "verified"
VIZ_DIR = ROOT / "outputs" / "visualizations" / "region_v2_candidates"
QC_JSON = ROOT / "outputs" / "audit" / "region_v2_candidates_qc.json"
QC_DOC = ROOT / "docs" / "REGION_V2_CANDIDATE_QC.md"
SPLIT_DOC = ROOT / "docs" / "REGION_V2_DATASET_SPLIT.md"
READY_FLAG = ROOT / "data" / "DATASET_READY.json"
CHECKPOINT = ROOT / "models" / "checkpoints" / "best.pt"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SEED = 60
HIGH_HAIR_PCT = 90.0
NEAR_DUP_HAMMING = 6
TARGET = {"train": 42, "val": 9, "test": 9}
DATASET_SHORT = {
    "archive_1_hair_loss_men": "a1",
    "archive_2_hair_loss_women": "a2",
    "archive_3_bald_people": "a3",
}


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


def _font(size: int = 13):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe_pairs_from_audit(payload: dict) -> list[dict]:
    pairs = []
    for rec in payload.get("pairs") or []:
        if rec.get("action") != "SAFE_TO_CONVERT":
            continue
        recipe = rec.get("recipe_used_for_proposal")
        if recipe not in {"R1", "R2"}:
            continue
        pairs.append(rec)
    return pairs


def candidate_stem(rec: dict) -> str:
    short = DATASET_SHORT[rec["dataset"]]
    rel = Path(rec["image"]).with_suffix("")
    parts = [p for p in rel.parts if p]
    return "extra__" + "__".join([short, *parts])


def subject_group(rec: dict) -> str:
    short = DATASET_SHORT[rec["dataset"]]
    rel = Path(rec["image"])
    parent = "/".join(rel.parts[:-1]) or "unknown"
    return f"extra__{short}__{parent.replace('/', '__')}"


def load_mask_l(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        img.load()
        if img.mode not in {"L", "1"}:
            arr = np.asarray(img)
            if arr.ndim == 3:
                if not np.array_equal(arr[..., 0], arr[..., 1]) or not np.array_equal(
                    arr[..., 0], arr[..., 2]
                ):
                    raise ValueError(f"{path}: mask is not single-channel")
                return arr[..., 0].astype(np.uint8)
        return np.asarray(img.convert("L"), dtype=np.uint8)


def inspect_candidate(
    stem: str,
    image_path: Path | None,
    mask_path: Path | None,
    *,
    require_scalp: bool = True,
    require_hair: bool = True,
) -> dict:
    record = {
        "stem": stem,
        "image_file": image_path.name if image_path else None,
        "mask_file": mask_path.name if mask_path else None,
        "valid": False,
        "issues": [],
        "width": None,
        "height": None,
        "mask_mode": None,
        "mask_bands": None,
        "unique_values": [],
        "scalp_pixels": 0,
        "hair_pixels": 0,
        "background_pixels": 0,
        "total_pixels": 0,
        "scalp_pct": 0.0,
        "hair_pct": 0.0,
        "background_pct": 0.0,
        "sha256": None,
        "ahash": None,
        "stratum": None,
    }
    if image_path is None or not image_path.is_file():
        record["issues"].append("missing_image")
    if mask_path is None or not mask_path.is_file():
        record["issues"].append("missing_mask")
    if record["issues"]:
        return record
    try:
        with Image.open(image_path) as img:
            img.load()
            if img.width < 8 or img.height < 8:
                record["issues"].append("corrupted_or_tiny_image")
            rgb = img.convert("RGB")
            image_size = rgb.size
            record["ahash"] = average_hash(rgb)
            original = np.asarray(rgb)
            if original.size == 0:
                record["issues"].append("corrupted_image")
    except (OSError, ValueError) as exc:
        record["issues"].append(f"corrupted_image ({exc})")
        return record
    try:
        with Image.open(mask_path) as mask_img:
            mask_img.load()
            record["mask_mode"] = mask_img.mode
            record["mask_bands"] = len(mask_img.getbands())
            if mask_img.mode not in {"L", "1"}:
                record["issues"].append(
                    f"mask_not_single_channel (mode={mask_img.mode}, bands={record['mask_bands']})"
                )
            mask = np.asarray(mask_img.convert("L"), dtype=np.uint8)
    except (OSError, ValueError) as exc:
        record["issues"].append(f"corrupted_mask ({exc})")
        return record
    record["width"], record["height"] = image_size
    if image_size != (mask.shape[1], mask.shape[0]):
        record["issues"].append(
            f"dimension_mismatch image={image_size[0]}x{image_size[1]} "
            f"mask={mask.shape[1]}x{mask.shape[0]}"
        )
    unique = sorted(int(v) for v in np.unique(mask).tolist())
    record["unique_values"] = unique
    unexpected = [v for v in unique if v not in {CLASS_BACKGROUND, CLASS_SCALP, CLASS_HAIR}]
    if unexpected:
        record["issues"].append(f"invalid_class_values {unexpected}")
    total = int(mask.size)
    scalp = int(np.count_nonzero(mask == CLASS_SCALP))
    hair = int(np.count_nonzero(mask == CLASS_HAIR))
    background = int(np.count_nonzero(mask == CLASS_BACKGROUND))
    record.update(
        {
            "scalp_pixels": scalp,
            "hair_pixels": hair,
            "background_pixels": background,
            "total_pixels": total,
            "scalp_pct": _pct(scalp, total),
            "hair_pct": _pct(hair, total),
            "background_pct": _pct(background, total),
            "sha256": sha256_file(image_path),
            "stratum": stratum_of(scalp, _pct(hair, total)),
        }
    )
    if scalp + hair == 0:
        record["issues"].append("empty_or_fully_background")
    if require_scalp and scalp == 0:
        record["issues"].append("missing_scalp_where_expected")
    if require_hair and hair == 0:
        record["issues"].append("missing_hair_where_expected")
    record["valid"] = not record["issues"]
    return record


def _resize(img: Image.Image, width: int = 340) -> Image.Image:
    ratio = width / max(img.width, 1)
    return img.resize((width, max(1, int(round(img.height * ratio)))), Image.BILINEAR)


def write_qc_panel(stem: str, image_path: Path, mask_path: Path, dest: Path) -> str:
    with Image.open(image_path) as img:
        rgb = np.asarray(img.convert("RGB"))
    mask = load_mask_l(mask_path)
    scalp = np.zeros_like(rgb)
    hair = np.zeros_like(rgb)
    scalp[mask == CLASS_SCALP] = np.array(SCALP_COLOR_RGB, dtype=np.uint8)
    hair[mask == CLASS_HAIR] = np.array(HAIR_COLOR_RGB, dtype=np.uint8)
    overlay = build_overlay(rgb, mask)
    tiles = [
        (Image.fromarray(rgb), "original"),
        (Image.fromarray(scalp), "scalp (green)"),
        (Image.fromarray(hair), "hair (blue)"),
        (Image.fromarray(overlay), "combined 0/1/2"),
    ]
    prepared = [(_resize(im), cap) for im, cap in tiles]
    w, h = prepared[0][0].size
    canvas = Image.new("RGB", (w * 4 + 28, h + 72), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), stem, fill=(248, 250, 252), font=_font(13))
    draw.text(
        (10, 26),
        "Green=scalp (1)  Blue=hair (2)  |  staging copy only",
        fill=(203, 213, 225),
        font=_font(12),
    )
    for i, (im, cap) in enumerate(prepared):
        x = 8 + i * (w + 6)
        draw.rectangle((x, 44, x + w, 64), fill=(30, 41, 59))
        draw.text((x + 6, 48), cap, fill=(226, 232, 240), font=_font(12))
        canvas.paste(im, (x, 68))
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest, quality=90)
    return str(dest.relative_to(ROOT)).replace("\\", "/")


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


def load_reference_images() -> list[dict]:
    """37 verified + current V1 train/val/test copies (for leakage)."""
    refs = []
    seen = set()
    locations = [
        ("verified", VERIFIED_DIR),
        ("v1_train", ROOT / "data" / "train"),
        ("v1_val", ROOT / "data" / "val"),
        ("v1_test", ROOT / "data" / "test"),
    ]
    for loc, root in locations:
        images = _stems_from_dir(root / "images")
        for stem, path in images.items():
            key = (stem, sha256_file(path))
            with Image.open(path) as img:
                ahash = average_hash(img.convert("RGB"))
            refs.append(
                {
                    "location": loc,
                    "stem": stem,
                    "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": key[1],
                    "ahash": ahash,
                }
            )
            seen.add(key)
    return refs


def import_safe_samples(
    audit_pairs: list[dict],
    stage_dir: Path,
    extract_root: Path,
    cand_src: Path,
) -> list[dict]:
    images_dir = stage_dir / "images"
    masks_dir = stage_dir / "masks"
    if images_dir.exists():
        for path in images_dir.iterdir():
            if path.is_file():
                path.unlink()
    if masks_dir.exists():
        for path in masks_dir.iterdir():
            if path.is_file():
                path.unlink()
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    imported = []
    for rec in audit_pairs:
        stem = candidate_stem(rec)
        src_image = extract_root / rec["dataset"] / rec["image"]
        src_mask = ROOT / rec["proposed_path"] if rec.get("proposed_path") else None
        if src_mask is None or not Path(src_mask).is_file():
            src_mask = cand_src / rec["dataset"] / Path(rec["image"]).with_name(
                Path(rec["image"]).stem + "__proposed_012.png"
            )
        if not src_image.is_file():
            raise FileNotFoundError(f"Missing extracted image: {src_image}")
        if not Path(src_mask).is_file():
            raise FileNotFoundError(f"Missing proposed mask: {src_mask}")
        dest_image = images_dir / f"{stem}{src_image.suffix.lower()}"
        dest_mask = masks_dir / f"{stem}.png"
        shutil.copy2(src_image, dest_image)
        mask = load_mask_l(Path(src_mask))
        Image.fromarray(mask, mode="L").save(dest_mask)
        imported.append(
            {
                "stem": stem,
                "original_source_zip": rec["zip"],
                "original_filename": rec["image"],
                "source_mask_filename": rec["mask"],
                "conversion_recipe": rec["recipe_used_for_proposal"],
                "original_mask_levels": rec["unique_values"],
                "new_image_filename": dest_image.name,
                "new_mask_filename": dest_mask.name,
                "dataset": rec["dataset"],
                "subject_group": subject_group(rec),
                "view": rec.get("view"),
                "confidence": rec.get("confidence"),
                "source_image_path": str(src_image.relative_to(ROOT)).replace("\\", "/"),
                "source_proposed_mask": str(Path(src_mask).relative_to(ROOT)).replace("\\", "/"),
                "image_path": dest_image,
                "mask_path": dest_mask,
            }
        )
    return imported


def write_staging_manifest(imported: list[dict], stage_dir: Path, qc_rows: list[dict]) -> dict:
    by_stem = {row["stem"]: row for row in qc_rows}
    items = []
    for rec in imported:
        qc = by_stem[rec["stem"]]
        items.append(
            {
                "original_source_zip": rec["original_source_zip"],
                "original_filename": rec["original_filename"],
                "source_mask_filename": rec["source_mask_filename"],
                "conversion_recipe": rec["conversion_recipe"],
                "original_mask_levels": rec["original_mask_levels"],
                "new_image_filename": rec["new_image_filename"],
                "new_mask_filename": rec["new_mask_filename"],
                "stem": rec["stem"],
                "dataset": rec["dataset"],
                "subject_group": rec["subject_group"],
                "qc_passed": qc["valid"],
                "scalp_pct": qc["scalp_pct"],
                "hair_pct": qc["hair_pct"],
                "background_pct": qc["background_pct"],
                "stratum": qc["stratum"],
            }
        )
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_imported": len(items),
        "n_qc_passed": sum(1 for item in items if item["qc_passed"]),
        "n_qc_rejected": sum(1 for item in items if not item["qc_passed"]),
        "note": (
            "SAFE_TO_CONVERT extra samples only. Proposed 0/1/2 copies. "
            "Original ZIPs and data/annotations/verified were not modified."
        ),
        "items": items,
    }
    (stage_dir / "manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (stage_dir / "README.txt").write_text(
        "Region V2 SAFE extra candidates only.\n"
        "0=background 1=scalp 2=hair\n"
        "Do not confuse with data/annotations/verified (37 originals).\n"
        "Do not copy into data/train until the V2 experiment is approved.\n",
        encoding="utf-8",
    )
    return payload


def leakage_report(qc_rows: list[dict], refs: list[dict]) -> dict:
    exact = []
    near = []
    ref_by_sha = defaultdict(list)
    for ref in refs:
        ref_by_sha[ref["sha256"]].append(ref)
    for row in qc_rows:
        matches = ref_by_sha.get(row["sha256"]) or []
        if matches:
            exact.append(
                {
                    "candidate": row["stem"],
                    "sha256": row["sha256"],
                    "matches": [
                        {"location": m["location"], "stem": m["stem"]} for m in matches
                    ],
                }
            )
        for ref in refs:
            if ref["sha256"] == row["sha256"]:
                continue
            dist = hamming(row["ahash"], ref["ahash"])
            if dist <= NEAR_DUP_HAMMING:
                near.append(
                    {
                        "candidate": row["stem"],
                        "reference": ref["stem"],
                        "location": ref["location"],
                        "hamming": dist,
                    }
                )
    internal_exact = defaultdict(list)
    for row in qc_rows:
        internal_exact[row["sha256"]].append(row["stem"])
    internal_dups = {
        digest: stems for digest, stems in internal_exact.items() if len(stems) > 1
    }
    internal_near = []
    for i, left in enumerate(qc_rows):
        for right in qc_rows[i + 1 :]:
            if left["sha256"] == right["sha256"]:
                continue
            dist = hamming(left["ahash"], right["ahash"])
            if dist <= NEAR_DUP_HAMMING:
                internal_near.append(
                    {"a": left["stem"], "b": right["stem"], "hamming": dist}
                )
    return {
        "exact_vs_verified_or_v1_splits": exact,
        "near_vs_verified_or_v1_splits": near,
        "exact_within_candidates": internal_dups,
        "near_within_candidates": internal_near,
        "near_duplicate_hamming": NEAR_DUP_HAMMING,
    }


class UnionFind:
    def __init__(self, keys: list[str]):
        self.parent = {key: key for key in keys}

    def find(self, key: str) -> str:
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def cluster_items(items: list[dict]) -> list[list[dict]]:
    """Cluster exact SHA-256 duplicates and extra same-person views.

    Average-hash near-duplicates are *not* unioned here. Whole-head studio
    photos share framing and would otherwise form one oversized cluster.
    Near-dups are colocated after assignment instead.
    """
    uf = UnionFind([item["stem"] for item in items])
    sha_groups = defaultdict(list)
    subject_groups = defaultdict(list)
    for item in items:
        sha_groups[item["sha256"]].append(item["stem"])
        subject_groups[item["subject_group"]].append(item["stem"])
    for stems in sha_groups.values():
        for stem in stems[1:]:
            uf.union(stems[0], stem)
    for stems in subject_groups.values():
        for stem in stems[1:]:
            uf.union(stems[0], stem)
    v1_manifest = ROOT / "data" / "SPLIT_MANIFEST.json"
    if v1_manifest.is_file():
        v1 = json.loads(v1_manifest.read_text(encoding="utf-8"))
        known = v1.get("near_duplicate_clusters") or []
        stems_present = {item["stem"] for item in items}
        for pair in known:
            pair = [stem for stem in pair if stem in stems_present]
            for stem in pair[1:]:
                uf.union(pair[0], stem)
    clusters: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        clusters[uf.find(item["stem"])].append(item)
    return [sorted(group, key=lambda row: row["stem"]) for group in clusters.values()]


def _colocate_near_duplicates(
    assigned: dict[str, list[dict]], items: list[dict]
) -> dict[str, list[dict]]:
    """Move ahash near-dups into the same split without breaking 42/9/9."""
    by_stem = {item["stem"]: item for item in items}
    location = {}
    for split, subset in assigned.items():
        for item in subset:
            location[item["stem"]] = split
    pairs = []
    for i, left in enumerate(items):
        for right in items[i + 1 :]:
            if left["sha256"] == right["sha256"]:
                continue
            if hamming(left["ahash"], right["ahash"]) <= NEAR_DUP_HAMMING:
                pairs.append((left["stem"], right["stem"]))
    for left_stem, right_stem in pairs:
        left_split = location[left_stem]
        right_split = location[right_stem]
        if left_split == right_split:
            continue
        keep_split, move_stem = (
            (left_split, right_stem)
            if left_split == "train"
            else (
                (right_split, left_stem)
                if right_split == "train"
                else (left_split, right_stem)
            )
        )
        move_item = by_stem[move_stem]
        source = location[move_stem]
        target = keep_split
        blocked_groups = {
            by_stem[left_stem]["subject_group"],
            by_stem[right_stem]["subject_group"],
        }
        target_group_sizes = Counter(item["subject_group"] for item in assigned[target])
        source_group_sizes = Counter(item["subject_group"] for item in assigned[source])
        if source_group_sizes[move_item["subject_group"]] > 1:
            # Moving one member would split a subject group; skip.
            continue
        swap = next(
            (
                item
                for item in assigned[target]
                if item["stratum"] == move_item["stratum"]
                and item["stem"] not in {left_stem, right_stem}
                and item["subject_group"] not in blocked_groups
                and target_group_sizes[item["subject_group"]] == 1
            ),
            None,
        )
        if swap is None:
            continue
        assigned[source] = [item for item in assigned[source] if item["stem"] != move_stem] + [swap]
        assigned[target] = [item for item in assigned[target] if item["stem"] != swap["stem"]] + [
            move_item
        ]
        location[move_stem] = target
        location[swap["stem"]] = source
    for name in TARGET:
        assigned[name] = sorted(assigned[name], key=lambda item: item["stem"])
    return assigned


def _unit_stratum(cluster: list[dict]) -> str:
    labels = [item["stratum"] for item in cluster]
    if len(set(labels)) == 1:
        return labels[0]
    if "zero_scalp" in labels:
        return "zero_scalp"
    if "high_hair" in labels:
        return "high_hair"
    return "scalp_present"


def stratum_targets(items: list[dict]) -> dict[str, dict[str, int]]:
    counts = Counter(item["stratum"] for item in items)
    targets = {
        "zero_scalp": {"train": 0, "val": 0, "test": 0},
        "high_hair": {"train": 0, "val": 0, "test": 0},
        "scalp_present": {"train": 0, "val": 0, "test": 0},
    }
    remaining = dict(TARGET)
    for rare in ("zero_scalp", "high_hair"):
        n = counts.get(rare, 0)
        val_n = 1 if n >= 2 else 0
        test_n = 1 if n >= 3 else (1 if n == 2 and val_n == 1 else 0)
        if n == 2:
            val_n, test_n = 1, 1
        if n == 1:
            val_n = test_n = 0
        train_n = n - val_n - test_n
        targets[rare] = {"train": train_n, "val": val_n, "test": test_n}
        remaining["train"] -= train_n
        remaining["val"] -= val_n
        remaining["test"] -= test_n
    present = counts.get("scalp_present", 0)
    targets["scalp_present"] = {
        "train": remaining["train"],
        "val": remaining["val"],
        "test": remaining["test"],
    }
    if sum(targets["scalp_present"].values()) != present:
        # Fall back to filling remaining slots; leftover present goes to train.
        extra = present - sum(targets["scalp_present"].values())
        targets["scalp_present"]["train"] += extra
    return targets


def assign_splits(items: list[dict], seed: int = SEED) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    clusters = cluster_items(items)
    units = []
    for cluster in clusters:
        units.append(
            {
                "items": cluster,
                "stratum": _unit_stratum(cluster),
                "size": len(cluster),
                "mixed": len({item["stratum"] for item in cluster}) > 1,
            }
        )
    quotas = stratum_targets(items)
    remaining = dict(TARGET)
    remaining_stratum = {name: dict(vals) for name, vals in quotas.items()}
    assigned = {name: [] for name in TARGET}
    leftovers = []
    rarity = {"zero_scalp": 0, "high_hair": 1, "scalp_present": 2}
    rng.shuffle(units)
    units.sort(key=lambda unit: (rarity[unit["stratum"]], -unit["size"]))

    def can_place(unit: dict, split: str) -> bool:
        if remaining[split] < unit["size"]:
            return False
        if remaining_stratum[unit["stratum"]][split] < unit["size"]:
            return split == "train" and remaining["train"] >= unit["size"]
        return True

    for unit in units:
        preference = ("train", "val", "test")
        if unit["stratum"] in {"zero_scalp", "high_hair"} and unit["size"] == 1:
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
    for unit in leftovers:
        for split in ("train", "val", "test"):
            if remaining[split] >= unit["size"]:
                assigned[split].extend(unit["items"])
                remaining[split] -= unit["size"]
                break
        else:
            raise RuntimeError(
                f"Could not place cluster {[i['stem'] for i in unit['items']]}"
            )
    stems = [item["stem"] for subset in assigned.values() for item in subset]
    if len(stems) != len(set(stems)) or len(stems) != len(items):
        raise RuntimeError("Split leakage or missing images")
    for name, expected in TARGET.items():
        if len(assigned[name]) != expected:
            raise RuntimeError(
                f"{name} has {len(assigned[name])} images, expected {expected}"
            )
    for name in TARGET:
        assigned[name] = sorted(assigned[name], key=lambda item: item["stem"])
    return assigned


def assert_no_cross_split_duplicates(assigned: dict[str, list[dict]]) -> list[str]:
    issues = []
    location = {}
    for split, subset in assigned.items():
        for item in subset:
            location[item["stem"]] = split
    flat = [item for subset in assigned.values() for item in subset]
    sha_groups = defaultdict(list)
    for item in flat:
        sha_groups[item["sha256"]].append(item["stem"])
    for digest, stems in sha_groups.items():
        splits = {location[stem] for stem in stems}
        if len(splits) > 1:
            issues.append(f"exact SHA {digest[:12]} crosses {sorted(splits)}: {stems}")
    for i, left in enumerate(flat):
        for right in flat[i + 1 :]:
            if left["sha256"] == right["sha256"]:
                continue
            if hamming(left["ahash"], right["ahash"]) <= NEAR_DUP_HAMMING:
                if location[left["stem"]] != location[right["stem"]]:
                    issues.append(
                        f"near-dup {left['stem']} / {right['stem']} "
                        f"in {location[left['stem']]} vs {location[right['stem']]}"
                    )
    subject_splits = defaultdict(set)
    for item in flat:
        subject_splits[item["subject_group"]].add(location[item["stem"]])
    for group, splits in subject_splits.items():
        if len(splits) > 1 and group.startswith("extra__"):
            issues.append(f"subject {group} crosses {sorted(splits)}")
    return issues


def load_verified_items(verified_dir: Path) -> list[dict]:
    images = _stems_from_dir(verified_dir / "images")
    masks = _stems_from_dir(verified_dir / "masks", masks=True)
    missing = sorted(set(images) ^ set(masks))
    if missing:
        raise ValueError(f"Unpaired verified stems: {missing}")
    items = []
    for stem in sorted(images):
        image_path = images[stem]
        mask_path = masks[stem]
        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            ahash = average_hash(rgb)
            size = rgb.size
        mask = load_mask_l(mask_path)
        if size != (mask.shape[1], mask.shape[0]):
            raise ValueError(f"{stem}: verified image/mask size mismatch")
        total = int(mask.size)
        scalp = int(np.count_nonzero(mask == CLASS_SCALP))
        hair = int(np.count_nonzero(mask == CLASS_HAIR))
        background = int(np.count_nonzero(mask == CLASS_BACKGROUND))
        hair_pct = _pct(hair, total)
        items.append(
            {
                "stem": stem,
                "source": "verified_37",
                "subject_group": f"verified__{stem}",
                "image_file": image_path.name,
                "mask_file": mask_path.name,
                "image_path": image_path,
                "mask_path": mask_path,
                "sha256": sha256_file(image_path),
                "ahash": ahash,
                "width": size[0],
                "height": size[1],
                "scalp_pixels": scalp,
                "hair_pixels": hair,
                "background_pixels": background,
                "total_pixels": total,
                "scalp_pct": _pct(scalp, total),
                "hair_pct": hair_pct,
                "background_pct": _pct(background, total),
                "stratum": stratum_of(scalp, hair_pct),
                "conversion_recipe": None,
            }
        )
    return items


def combine_items(verified: list[dict], extra: list[dict]) -> list[dict]:
    sha_verified = {item["sha256"] for item in verified}
    combined = list(verified)
    rejected = []
    for item in extra:
        if item["sha256"] in sha_verified:
            rejected.append(item["stem"])
            continue
        combined.append(item)
    if rejected:
        raise RuntimeError(
            "Exact SHA duplicates vs verified 37 were found and must not be added: "
            + ", ".join(rejected)
        )
    if len(combined) != 60:
        raise RuntimeError(f"Expected 60 combined images, got {len(combined)}")
    return combined


def extra_items_from_qc(imported: list[dict], qc_rows: list[dict]) -> list[dict]:
    by_stem = {row["stem"]: row for row in qc_rows}
    items = []
    for rec in imported:
        qc = by_stem[rec["stem"]]
        if not qc["valid"]:
            continue
        items.append(
            {
                "stem": rec["stem"],
                "source": "extra_safe",
                "subject_group": rec["subject_group"],
                "image_file": rec["new_image_filename"],
                "mask_file": rec["new_mask_filename"],
                "image_path": rec["image_path"],
                "mask_path": rec["mask_path"],
                "sha256": qc["sha256"],
                "ahash": qc["ahash"],
                "width": qc["width"],
                "height": qc["height"],
                "scalp_pixels": qc["scalp_pixels"],
                "hair_pixels": qc["hair_pixels"],
                "background_pixels": qc["background_pixels"],
                "total_pixels": qc["total_pixels"],
                "scalp_pct": qc["scalp_pct"],
                "hair_pct": qc["hair_pct"],
                "background_pct": qc["background_pct"],
                "stratum": qc["stratum"],
                "conversion_recipe": rec["conversion_recipe"],
            }
        )
    return items


def copy_experiment(
    assigned: dict[str, list[dict]], experiment_dir: Path, combined: list[dict]
) -> None:
    if experiment_dir.exists():
        for path in experiment_dir.rglob("*"):
            if path.is_file() and path.name != ".gitkeep":
                path.unlink()
    for split, items in assigned.items():
        images_dir = experiment_dir / split / "images"
        masks_dir = experiment_dir / split / "masks"
        images_dir.mkdir(parents=True, exist_ok=True)
        masks_dir.mkdir(parents=True, exist_ok=True)
        for item in items:
            shutil.copy2(item["image_path"], images_dir / item["image_file"])
            shutil.copy2(item["mask_path"], masks_dir / item["mask_file"])
    all_images = experiment_dir / "all" / "images"
    all_masks = experiment_dir / "all" / "masks"
    all_images.mkdir(parents=True, exist_ok=True)
    all_masks.mkdir(parents=True, exist_ok=True)
    for item in combined:
        shutil.copy2(item["image_path"], all_images / item["image_file"])
        shutil.copy2(item["mask_path"], all_masks / item["mask_file"])
    (experiment_dir / "README.txt").write_text(
        "Region V2 experimental combined dataset (37 verified + 23 SAFE extra).\n"
        "Verified originals were copied, not modified.\n"
        "This is NOT data/train|val|test (those remain the 37-image V1 split).\n"
        "Do not train until this experiment is approved.\n",
        encoding="utf-8",
    )


def split_summary(
    assigned: dict[str, list[dict]],
    combined: list[dict],
    leakage: dict,
    split_issues: list[str],
) -> dict:
    splits = {}
    for name, items in assigned.items():
        splits[name] = {
            "count": len(items),
            "filenames": [item["image_file"] for item in items],
            "stems": [item["stem"] for item in items],
            "zero_scalp": [item["stem"] for item in items if item["stratum"] == "zero_scalp"],
            "high_hair": [item["stem"] for item in items if item["stratum"] == "high_hair"],
            "scalp_present": [item["stem"] for item in items if item["stratum"] == "scalp_present"],
            "n_verified_37": sum(1 for item in items if item["source"] == "verified_37"),
            "n_extra_safe": sum(1 for item in items if item["source"] == "extra_safe"),
            "scalp_coverage": _stats([item["scalp_pct"] for item in items]),
            "hair_coverage": _stats([item["hair_pct"] for item in items]),
            "background_coverage": _stats([item["background_pct"] for item in items]),
        }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "37 verified + 23 SAFE extra (region_v2_candidates)",
        "seed": SEED,
        "counts": {name: len(items) for name, items in assigned.items()},
        "total": sum(len(items) for items in assigned.values()),
        "classes": {"0": "background", "1": "visible scalp", "2": "visible hair"},
        "high_hair_threshold_percent": HIGH_HAIR_PCT,
        "near_duplicate_hamming": NEAR_DUP_HAMMING,
        "leakage": leakage,
        "split_integrity_issues": split_issues,
        "training_ready": False,
        "v1_paths_unmodified": True,
        "verified_unmodified": True,
        "note": (
            "Combined copies live under data/processed/region_v2_experiment/. "
            "data/train|val|test and data/annotations/verified were not changed. "
            "DATASET_READY.json still describes the 37-image V1 split. Do not train yet."
        ),
        "splits": splits,
        "combined_coverage": {
            "scalp": _stats([item["scalp_pct"] for item in combined]),
            "hair": _stats([item["hair_pct"] for item in combined]),
            "background": _stats([item["background_pct"] for item in combined]),
        },
        "stratum_counts": dict(Counter(item["stratum"] for item in combined)),
    }


def _md_stats_table(stats: dict) -> list[str]:
    return [
        "| Class | n | min % | median % | mean % | max % |",
        "|---|---:|---:|---:|---:|---:|",
        f"| scalp | {stats['scalp']['n']} | {stats['scalp']['min']} | {stats['scalp']['median']} | {stats['scalp']['mean']} | {stats['scalp']['max']} |",
        f"| hair | {stats['hair']['n']} | {stats['hair']['min']} | {stats['hair']['median']} | {stats['hair']['mean']} | {stats['hair']['max']} |",
        f"| background | {stats['background']['n']} | {stats['background']['min']} | {stats['background']['median']} | {stats['background']['mean']} | {stats['background']['max']} |",
    ]


def render_qc_doc(
    imported: list[dict],
    qc_rows: list[dict],
    leakage: dict,
    split_report: dict | None,
) -> str:
    n_pass = sum(1 for row in qc_rows if row["valid"])
    n_fail = len(qc_rows) - n_pass
    lines = [
        "# Region V2 candidate QC",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "Imported **only** `SAFE_TO_CONVERT` extra conversions.",
        "`REQUIRES_REVIEW` (11) and `NOT_USABLE` (16) were excluded.",
        "",
        "Original ZIPs, `data/annotations/verified/`, V1 `data/train|val|test`,",
        "`models/checkpoints/best.pt`, and `data/DATASET_READY.json` were not modified.",
        "",
        "## Import",
        "",
        f"- Imported SAFE samples: **{len(imported)}**",
        f"- Passing QC: **{n_pass}**",
        f"- Rejected by QC: **{n_fail}**",
        "",
        "## QC checks",
        "",
        "- image exists, mask exists",
        "- dimensions match",
        "- mask is single-channel",
        "- mask values are only 0 / 1 / 2",
        "- scalp pixels exist (expected for every SAFE sample)",
        "- hair pixels exist (expected for every SAFE sample)",
        "- no empty masks",
        "- no corrupted images",
        "",
        "## Imported filenames",
        "",
    ]
    for rec in imported:
        qc = next(row for row in qc_rows if row["stem"] == rec["stem"])
        status = "PASS" if qc["valid"] else "FAIL"
        lines.append(
            f"- `{rec['new_image_filename']}` ← `{rec['original_source_zip']}` "
            f"`{rec['original_filename']}` · {rec['conversion_recipe']} · {status}"
        )
    lines += [
        "",
        "## Candidate coverage %",
        "",
    ]
    cand_stats = {
        "scalp": _stats([row["scalp_pct"] for row in qc_rows]),
        "hair": _stats([row["hair_pct"] for row in qc_rows]),
        "background": _stats([row["background_pct"] for row in qc_rows]),
    }
    lines += _md_stats_table(cand_stats)
    lines += [
        "",
        "## Duplicate / leakage vs 37 verified and V1 splits",
        "",
    ]
    if not leakage["exact_vs_verified_or_v1_splits"]:
        lines.append("- Exact SHA-256 duplicates vs verified / V1 train / val / test: **none**.")
    else:
        lines.append("- Exact SHA-256 duplicates:")
        for hit in leakage["exact_vs_verified_or_v1_splits"]:
            lines.append(f"  - `{hit['candidate']}` matches {hit['matches']}")
    if not leakage["near_vs_verified_or_v1_splits"]:
        lines.append(
            f"- Near-duplicates (ahash hamming ≤ {NEAR_DUP_HAMMING}) vs verified / V1 splits: **none**."
        )
    else:
        lines.append("- Near-duplicates vs verified / V1 splits:")
        for hit in leakage["near_vs_verified_or_v1_splits"]:
            lines.append(
                f"  - `{hit['candidate']}` ~ `{hit['reference']}` "
                f"({hit['location']}, hamming={hit['hamming']})"
            )
    if not leakage["exact_within_candidates"]:
        lines.append("- Exact duplicates within the 23: **none**.")
    else:
        lines.append("- Exact duplicates within the 23:")
        for digest, stems in leakage["exact_within_candidates"].items():
            lines.append(f"  - `{digest[:12]}…`: {', '.join(f'`{s}`' for s in stems)}")
    if not leakage["near_within_candidates"]:
        lines.append("- Near-duplicates within the 23: **none** (front/top of one person may still be grouped).")
    else:
        lines.append("- Near-duplicates within the 23:")
        for hit in leakage["near_within_candidates"]:
            lines.append(f"  - `{hit['a']}` ~ `{hit['b']}` (hamming={hit['hamming']})")
    lines += [
        "",
        "Same-person extra views (front+top from one folder) are treated as one subject",
        "group and are kept in the same V2 split even when ahash does not match.",
        "",
        "## Visuals",
        "",
        "`outputs/visualizations/region_v2_candidates/`",
        "",
        "Panel: Original | Scalp (green) | Hair (blue) | Combined overlay.",
        "",
    ]
    if split_report:
        lines += [
            "## Combined experiment",
            "",
            f"- Final dataset count: **{split_report['total']}** (37 verified copies + 23 SAFE extra)",
            f"- train: **{split_report['counts']['train']}**",
            f"- val: **{split_report['counts']['val']}**",
            f"- test: **{split_report['counts']['test']}**",
            f"- seed: **{split_report['seed']}**",
            f"- layout: `data/processed/region_v2_experiment/{{train,val,test,all}}/`",
            "",
            "The existing 37 verified masks were **copied**, not edited.",
            "V1 `data/train|val|test` still holds the 25/6/6 Region V1 split.",
            "",
            "See `docs/REGION_V2_DATASET_SPLIT.md`.",
            "",
        ]
    lines += [
        "## Do not",
        "",
        "- Do not train yet.",
        "- Do not copy these into `data/train` / `val` / `test` until approved.",
        "- Do not overwrite `models/checkpoints/best.pt`.",
        "",
    ]
    return "\n".join(lines)


def render_split_doc(report: dict) -> str:
    lines = [
        "# Region V2 experimental dataset split",
        "",
        f"Generated: {report['generated_at']}",
        "",
        "Source: 37 QC-approved verified copies + 23 SAFE extra conversions.",
        "Verified originals were **copied**, not modified.",
        "This split lives under `data/processed/region_v2_experiment/`.",
        "V1 `data/train|val|test` and `data/DATASET_READY.json` were not changed.",
        "Training remains gated for this experiment.",
        "",
        "## Counts",
        "",
        f"- train: **{report['counts']['train']}**",
        f"- validation: **{report['counts']['val']}**",
        f"- test: **{report['counts']['test']}**",
        f"- total: **{report['total']}**",
        f"- random seed: **{report['seed']}**",
        f"- stratum counts: `{report['stratum_counts']}`",
        "",
        "## Combined coverage %",
        "",
    ]
    lines += _md_stats_table(report["combined_coverage"])
    lines += ["", "## Leakage / integrity", ""]
    if report["split_integrity_issues"]:
        lines.append("Split integrity issues:")
        for issue in report["split_integrity_issues"]:
            lines.append(f"- {issue}")
    else:
        lines.append("- No exact or near-duplicate crosses a split.")
        lines.append("- Extra same-person front/top views stay in one split.")
    lines += [
        "",
        "## Split limitations",
        "",
        "- Extra images are whole-head 1920×1080 photos; the 37 are close-ups.",
        "- Strata are balanced by image count, not pixel count.",
        "- Labels were not altered to force balance.",
        "",
    ]
    for split, label in (("train", "Train"), ("val", "Validation"), ("test", "Test")):
        info = report["splits"][split]
        lines += [
            f"## {label} ({info['count']})",
            "",
            f"- verified 37 copies: **{info['n_verified_37']}**",
            f"- extra SAFE: **{info['n_extra_safe']}**",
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
            f"| scalp | {info['scalp_coverage']['n']} | {info['scalp_coverage']['min']} | {info['scalp_coverage']['median']} | {info['scalp_coverage']['mean']} | {info['scalp_coverage']['max']} |",
            f"| hair | {info['hair_coverage']['n']} | {info['hair_coverage']['min']} | {info['hair_coverage']['median']} | {info['hair_coverage']['mean']} | {info['hair_coverage']['max']} |",
            f"| background | {info['background_coverage']['n']} | {info['background_coverage']['min']} | {info['background_coverage']['median']} | {info['background_coverage']['mean']} | {info['background_coverage']['max']} |",
            "",
            "Files:",
            "",
        ]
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


def write_qc_index(qc_rows: list[dict]) -> None:
    cards = []
    for row in qc_rows:
        name = f"{row['stem']}.jpg"
        status = "PASS" if row["valid"] else "FAIL"
        cards.append(
            "<article class='card'>"
            f"<h2>{status} · {row['stem']}</h2>"
            f"<p>scalp={row['scalp_pct']}% hair={row['hair_pct']}% bg={row['background_pct']}% "
            f"· {', '.join(row['issues']) if row['issues'] else 'no issues'}</p>"
            f"<img src='{name}' alt='{row['stem']}'></article>"
        )
    (VIZ_DIR / "index.html").write_text(
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<title>region v2 candidates</title>"
        "<style>body{font-family:Segoe UI,sans-serif;background:#0f172a;color:#e2e8f0;padding:24px}"
        ".card{background:#1e293b;margin:16px 0;padding:12px;border-radius:12px}"
        "img{width:100%;border-radius:8px}</style></head><body>"
        "<h1>Region V2 SAFE candidates</h1>"
        "<p>Green=scalp. Blue=hair. Original 37 verified masks were not modified.</p>"
        + "\n".join(cards)
        + "</body></html>",
        encoding="utf-8",
    )


def fingerprint_protected() -> dict[str, str]:
    paths = {
        "verified_manifest": VERIFIED_DIR / "manifest.json",
        "v1_split_manifest": ROOT / "data" / "SPLIT_MANIFEST.json",
        "dataset_ready": READY_FLAG,
        "checkpoint": CHECKPOINT,
    }
    out = {}
    for name, path in paths.items():
        out[name] = sha256_file(path) if path.is_file() else None
    return out


def main() -> int:
    before = fingerprint_protected()
    payload = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    safe = safe_pairs_from_audit(payload)
    if len(safe) != 23:
        raise SystemExit(f"Expected 23 SAFE pairs, found {len(safe)}")
    if any(rec.get("action") != "SAFE_TO_CONVERT" for rec in safe):
        raise SystemExit("Non-SAFE pair leaked into import list")

    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    imported = import_safe_samples(safe, STAGE_DIR, EXTRACT_ROOT, CAND_SRC)

    qc_rows = []
    for rec in imported:
        row = inspect_candidate(rec["stem"], rec["image_path"], rec["mask_path"])
        row["panel"] = write_qc_panel(
            rec["stem"], rec["image_path"], rec["mask_path"], VIZ_DIR / f"{rec['stem']}.jpg"
        )
        qc_rows.append(row)
        print(f"{'PASS' if row['valid'] else 'FAIL':4} {rec['stem']}  {rec['conversion_recipe']}")

    write_qc_index(qc_rows)
    write_staging_manifest(imported, STAGE_DIR, qc_rows)
    refs = load_reference_images()
    leakage = leakage_report(qc_rows, refs)

    n_fail = sum(1 for row in qc_rows if not row["valid"])
    split_report = None
    if n_fail:
        print(f"QC rejected {n_fail} samples; combined experiment not created.")
    else:
        extra_items = extra_items_from_qc(imported, qc_rows)
        verified_items = load_verified_items(VERIFIED_DIR)
        if len(verified_items) != 37:
            raise SystemExit(f"Expected 37 verified, found {len(verified_items)}")
        combined = combine_items(verified_items, extra_items)
        assigned = assign_splits(combined, seed=SEED)
        assigned = _colocate_near_duplicates(assigned, combined)
        split_issues = assert_no_cross_split_duplicates(assigned)
        if split_issues:
            raise SystemExit("Split leakage:\n" + "\n".join(split_issues))
        EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
        copy_experiment(assigned, EXPERIMENT_DIR, combined)
        split_report = split_summary(assigned, combined, leakage, split_issues)
        (EXPERIMENT_DIR / "SPLIT_MANIFEST.json").write_text(
            json.dumps(split_report, indent=2), encoding="utf-8"
        )
        SPLIT_DOC.write_text(render_split_doc(split_report), encoding="utf-8")

    qc_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_imported": len(imported),
        "n_qc_passed": sum(1 for row in qc_rows if row["valid"]),
        "n_qc_rejected": n_fail,
        "final_dataset_count": 60 if split_report else None,
        "counts": split_report["counts"] if split_report else None,
        "imported_filenames": [rec["new_image_filename"] for rec in imported],
        "leakage": leakage,
        "qc": [{k: v for k, v in row.items() if k != "ahash"} for row in qc_rows],
        "training_ready": False,
        "protected_fingerprints_before": before,
        "protected_fingerprints_after": fingerprint_protected(),
    }
    QC_JSON.parent.mkdir(parents=True, exist_ok=True)
    QC_JSON.write_text(json.dumps(qc_payload, indent=2), encoding="utf-8")
    QC_DOC.write_text(render_qc_doc(imported, qc_rows, leakage, split_report), encoding="utf-8")

    after = qc_payload["protected_fingerprints_after"]
    if after != before:
        raise SystemExit(f"Protected files changed: {before} -> {after}")

    print(
        json.dumps(
            {
                "imported": len(imported),
                "qc_passed": qc_payload["n_qc_passed"],
                "qc_rejected": n_fail,
                "final_dataset_count": qc_payload["final_dataset_count"],
                "counts": qc_payload["counts"],
                "training": False,
            },
            indent=2,
        )
    )
    print(f"Wrote {QC_DOC}")
    if split_report:
        print(f"Wrote {SPLIT_DOC}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
