#!/usr/bin/env python
"""PHASE 3–4: inspect the three original ZIP files without modifying them.

Writes:
    docs/DATASET_AUDIT.md
    outputs/audit/audit.json

Does not train. Does not fabricate scalp/hair masks. Does not delete ZIPs.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXPECTED_ZIPS = {
    "scalp-data": ROOT / "data" / "raw" / "scalp" / "scalp-data.zip",
    "scalp-Forked.coco": ROOT / "data" / "raw" / "scalp" / "scalp-Forked.coco.zip",
    "hair-mask-dataset": ROOT / "data" / "raw" / "hair" / "hair-mask-dataset.zip",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
ANNOTATION_EXTS = {".json", ".xml", ".txt", ".csv", ".yaml", ".yml"}
MASK_HINT_EXTS = {".png", ".tif", ".tiff"}
LICENSE_NAMES = {
    "license",
    "licence",
    "copying",
    "copyright",
    "readme",
    "terms",
    "attribution",
    "notice",
}

# Names that must NEVER be auto-promoted to a scalp-region mask.
# Recorded only when they actually appear in annotation files.
CONDITION_BLOCKLIST = {
    "dandruff",
    "oiliness",
    "redness",
    "white_flakes",
    "yellow_sebum",
    "clear_scalp",
    "healthy scalp",
    "healthy_scalp",
    "sebum",
    "pimple",
    "pimples",
    "flakes",
    "white flakes",
    "yellow sebum",
}


def sha256_file(path: Path, limit_bytes: int | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        remaining = limit_bytes
        while True:
            chunk_size = 1024 * 1024
            if remaining is not None:
                chunk_size = min(chunk_size, remaining)
                if chunk_size <= 0:
                    break
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    return digest.hexdigest()


def list_zip(path: Path) -> list[zipfile.ZipInfo]:
    with zipfile.ZipFile(path, "r") as zf:
        return list(zf.infolist())


def read_zip_bytes(path: Path, inner: str, max_bytes: int = 32_000_000) -> bytes | None:
    with zipfile.ZipFile(path, "r") as zf:
        try:
            info = zf.getinfo(inner)
        except KeyError:
            return None
        if info.file_size > max_bytes:
            return None
        return zf.read(inner)


def try_parse_json(raw: bytes):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = raw.decode("latin-1")
        except UnicodeDecodeError:
            return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def inspect_image_bytes(raw: bytes) -> dict:
    result = {"readable": False, "width": None, "height": None, "format": None, "mode": None}
    try:
        with Image.open(io.BytesIO(raw)) as img:
            result["width"], result["height"] = img.size
            result["format"] = img.format
            result["mode"] = img.mode
            result["readable"] = True
    except (UnidentifiedImageError, OSError, ValueError):
        pass
    return result


def inspect_coco(obj: dict, zip_image_names: set[str]) -> dict:
    images = obj.get("images") or []
    anns = obj.get("annotations") or []
    cats = obj.get("categories") or []
    info = obj.get("info") or {}
    licenses = obj.get("licenses") or []

    cat_names = []
    cat_by_id = {}
    for cat in cats:
        name = cat.get("name")
        cat_names.append(name)
        cat_by_id[cat.get("id")] = name

    ann_by_cat = Counter()
    seg_types = Counter()
    malformed = []
    image_ids = {im.get("id") for im in images}
    ann_image_ids = set()
    for i, ann in enumerate(anns):
        if not isinstance(ann, dict):
            malformed.append({"index": i, "reason": "annotation is not an object"})
            continue
        cat_id = ann.get("category_id")
        ann_by_cat[cat_by_id.get(cat_id, f"id:{cat_id}")] += 1
        ann_image_ids.add(ann.get("image_id"))
        seg = ann.get("segmentation")
        if seg is None:
            seg_types["none"] += 1
        elif isinstance(seg, dict) and ("counts" in seg or "size" in seg):
            seg_types["rle"] += 1
        elif isinstance(seg, list) and seg and isinstance(seg[0], list):
            seg_types["polygon"] += 1
        elif isinstance(seg, list):
            seg_types["polygon_or_empty"] += 1
        else:
            seg_types["unknown"] += 1
            malformed.append({"index": i, "reason": "unrecognized segmentation"})
        if "bbox" in ann:
            seg_types["has_bbox"] += 1
        if "segmentation" not in ann and "bbox" not in ann:
            malformed.append({"index": i, "reason": "no segmentation or bbox"})

    file_names = [im.get("file_name") for im in images if im.get("file_name")]
    dims = []
    for im in images:
        w, h = im.get("width"), im.get("height")
        if w and h:
            dims.append((w, h))

    zip_basenames = {Path(name).name.lower() for name in zip_image_names}
    missing_images = []
    for name in file_names:
        base = Path(name).name.lower()
        if base not in zip_basenames and name.lower() not in {n.lower() for n in zip_image_names}:
            missing_images.append(name)

    missing_annotations = sorted(image_ids - ann_image_ids)
    orphan_annotations = sorted(ann_image_ids - image_ids)

    condition_hits = sorted(
        {
            str(name)
            for name in cat_names
            if name and str(name).strip().lower() in CONDITION_BLOCKLIST
        }
    )

    unused_categories = [
        name
        for name in cat_names
        if name is not None and ann_by_cat.get(name, 0) == 0
    ]
    used_names = [name for name, count in ann_by_cat.items() if count > 0]
    genuine_scalp = any(str(name).strip().lower() == "scalp" for name in used_names)
    genuine_hair = any(str(name).strip().lower() == "hair" for name in used_names)

    return {
        "format": "coco",
        "info": info,
        "licenses_field": licenses,
        "image_count_in_json": len(images),
        "annotation_count": len(anns),
        "categories": cats,
        "category_names": cat_names,
        "annotation_counts_by_category": dict(ann_by_cat),
        "segmentation_types": dict(seg_types),
        "image_dimensions_declared": sorted(set(dims)),
        "missing_images_vs_zip": missing_images[:50],
        "missing_images_count": len(missing_images),
        "images_without_annotations": missing_annotations[:50],
        "images_without_annotations_count": len(missing_annotations),
        "orphan_annotations_count": len(orphan_annotations),
        "malformed_annotations": malformed[:50],
        "malformed_count": len(malformed),
        "condition_like_categories_observed": condition_hits,
        "unused_categories": unused_categories,
        "used_category_names": used_names,
        "has_literal_scalp_category": genuine_scalp,
        "has_literal_hair_category": genuine_hair,
        "has_unused_placeholder_scalp_name": (
            any(str(n).strip().lower() == "scalp" for n in unused_categories)
            and not genuine_scalp
        ),
        "usable_as_scalp_region_mask": False if condition_hits or not genuine_scalp else genuine_scalp,
        "note": (
            "Category names are recorded exactly as written. "
            "Condition-like names are NOT treated as scalp-region masks. "
            "Clear_scalp / Healthy Scalp / similar labels are not full scalp masks."
        ),
    }


def inspect_json_generic(obj, name: str) -> dict:
    if isinstance(obj, dict) and {"images", "annotations", "categories"} <= set(obj):
        return {"kind": "coco_like", "name": name}
    if isinstance(obj, dict) and "shapes" in obj:
        labels = []
        for shape in obj.get("shapes") or []:
            if isinstance(shape, dict) and shape.get("label"):
                labels.append(shape.get("label"))
        return {
            "kind": "labelme_like",
            "name": name,
            "labels": sorted(set(labels)),
            "shape_count": len(obj.get("shapes") or []),
        }
    if isinstance(obj, dict):
        return {"kind": "json_object", "name": name, "top_keys": sorted(obj.keys())[:40]}
    if isinstance(obj, list):
        return {"kind": "json_list", "name": name, "length": len(obj)}
    return {"kind": type(obj).__name__, "name": name}


def inspect_zip(label: str, path: Path) -> dict:
    report = {
        "dataset_key": label,
        "expected_path": str(path),
        "present": path.is_file(),
        "size_bytes": None,
        "sha256": None,
        "file_count": 0,
        "image_files": [],
        "image_count": 0,
        "image_formats": {},
        "image_dimensions_sampled": [],
        "unreadable_images": [],
        "annotation_files": [],
        "possible_mask_files": [],
        "overlay_files": [],
        "photograph_count": 0,
        "mask_count": 0,
        "overlay_count": 0,
        "license_or_readme_files": [],
        "license_excerpts": [],
        "coco_reports": [],
        "other_json_reports": [],
        "duplicate_image_basenames": [],
        "splits_observed": [],
        "source": "unknown — not documented inside this ZIP yet",
        "license": "unknown — not explicitly documented in the ZIP",
        "attribution_requirements": "unknown",
        "commercial_use": "unknown — do not assume free-to-download means commercial-use",
        "status": "MISSING",
    }
    if not path.is_file():
        report["notes"] = [
            "ZIP file is not present. Place the original archive at the expected path.",
            "Do not train until this archive is audited.",
        ]
        return report

    report["size_bytes"] = path.stat().st_size
    report["sha256"] = sha256_file(path)
    infos = list_zip(path)
    report["file_count"] = len(infos)

    image_infos = []
    basename_counter = Counter()
    split_hits = set()
    json_members = []

    for info in infos:
        if info.is_dir():
            continue
        name = info.filename.replace("\\", "/")
        lower = name.lower()
        suffix = Path(lower).suffix
        parts = Path(lower).parts
        for token in ("train", "val", "valid", "validation", "test", "images", "annotations", "masks"):
            if token in parts:
                split_hits.add(token)

        stem = Path(lower).name
        if any(token in stem for token in LICENSE_NAMES) or any(
            token in lower for token in ("license", "licence", "readme")
        ):
            report["license_or_readme_files"].append(name)
            raw = read_zip_bytes(path, info.filename, max_bytes=200_000)
            if raw:
                try:
                    excerpt = raw.decode("utf-8", errors="replace")[:1500]
                except Exception:
                    excerpt = ""
                if excerpt.strip():
                    report["license_excerpts"].append({"file": name, "excerpt": excerpt.strip()})

        parts = Path(name).parts
        leaf = Path(name).name.lower()
        parent = Path(name).parent.name.lower() if Path(name).parent else ""
        is_photo = suffix in IMAGE_EXTS
        looks_like_mask = (
            suffix in MASK_HINT_EXTS
            and (
                parent in {"hair_mask", "masks", "mask", "gt", "groundtruth"}
                or leaf.endswith("_mask.png")
                or leaf.endswith("-mask.png")
                or "/hair_mask/" in lower
            )
        )
        looks_like_overlay = parent in {"overlay", "overlays"}
        if is_photo and not looks_like_mask and not looks_like_overlay:
            image_infos.append(info)
            basename_counter[Path(lower).name] += 1
        if suffix in ANNOTATION_EXTS:
            report["annotation_files"].append(name)
            if suffix == ".json":
                json_members.append(info)
        if looks_like_mask:
            report["possible_mask_files"].append(name)
        if looks_like_overlay:
            report.setdefault("overlay_files", []).append(name)

    report["splits_observed"] = sorted(split_hits)
    report["image_count"] = len(image_infos)
    report["photograph_count"] = len(image_infos)
    report["mask_count"] = len(report["possible_mask_files"])
    report["overlay_count"] = len(report["overlay_files"])
    report["duplicate_image_basenames"] = [
        name for name, count in basename_counter.items() if count > 1
    ]
    report["image_files"] = [i.filename for i in image_infos[:80]]

    formats = Counter()
    dims = Counter()
    zip_image_names = {i.filename.replace("\\", "/") for i in image_infos}
    sample_n = min(40, len(image_infos))
    with zipfile.ZipFile(path, "r") as zf:
        for info in image_infos[:sample_n]:
            try:
                raw = zf.read(info.filename)
            except Exception:
                report["unreadable_images"].append(info.filename)
                continue
            meta = inspect_image_bytes(raw)
            if not meta["readable"]:
                report["unreadable_images"].append(info.filename)
                continue
            formats[meta["format"] or "unknown"] += 1
            dims[(meta["width"], meta["height"])] += 1
    report["image_formats"] = dict(formats)
    report["image_dimensions_sampled"] = [
        {"width": w, "height": h, "sampled_count": c} for (w, h), c in dims.most_common(20)
    ]

    for info in json_members:
        raw = read_zip_bytes(path, info.filename, max_bytes=80_000_000)
        if raw is None:
            report["other_json_reports"].append(
                {"name": info.filename, "error": "too large or unreadable"}
            )
            continue
        obj = try_parse_json(raw)
        if obj is None:
            report["other_json_reports"].append({"name": info.filename, "error": "invalid json"})
            continue
        if isinstance(obj, dict) and {"images", "annotations", "categories"} <= set(obj.keys()):
            coco = inspect_coco(obj, zip_image_names)
            coco["file"] = info.filename
            report["coco_reports"].append(coco)
            licenses_field = coco.get("licenses_field") or []
            if licenses_field:
                report["license"] = json.dumps(licenses_field)
                blob = json.dumps(licenses_field).lower()
                if "cc by 4.0" in blob or "creativecommons.org/licenses/by/4.0" in blob:
                    report["attribution_requirements"] = (
                        "CC BY 4.0 stated in the COCO licenses field — attribution required if relied upon"
                    )
                    report["commercial_use"] = (
                        "CC BY 4.0 as stated in the ZIP allows commercial use with attribution; "
                        "this is the archive’s claim, not an independent legal opinion"
                    )
        else:
            report["other_json_reports"].append(inspect_json_generic(obj, info.filename))

    for item in report["license_excerpts"]:
        excerpt = item.get("excerpt") or ""
        for line in excerpt.splitlines():
            if "universe.roboflow.com" in line or "data.mendeley.com" in line or line.strip().startswith("http"):
                report["source"] = line.strip()
                break

    if report["license_excerpts"] and report["license"].startswith("unknown"):
        joined = " ".join(item["excerpt"] for item in report["license_excerpts"]).lower()
        report["license"] = "see excerpts in this report — exact text recorded, not inferred"
        if "creative commons" in joined or "cc-by" in joined or "cc by" in joined:
            report["license"] = "Creative Commons mentioned in a bundled file — see excerpts; verify exact variant"
        if "not for commercial" in joined or "non-commercial" in joined or "nc " in joined:
            report["commercial_use"] = "non-commercial language observed — see excerpts"
        if "attribution" in joined:
            report["attribution_requirements"] = "attribution mentioned — see excerpts"

    report["status"] = "AUDITED"
    report["notes"] = [
        "Original ZIP was not modified.",
        "Class meanings were not inferred from the ZIP filename.",
        "Condition-like categories, if present, are not usable as scalp-region masks.",
    ]
    return report


def interpret_suitability(reports: dict[str, dict]) -> dict:
    scalp_reports = [reports["scalp-data"], reports["scalp-Forked.coco"]]
    hair_report = reports["hair-mask-dataset"]

    scalp_literal = False
    scalp_condition_hits = []
    for report in scalp_reports:
        for coco in report.get("coco_reports") or []:
            if coco.get("has_literal_scalp_category"):
                scalp_literal = True
            scalp_condition_hits.extend(coco.get("condition_like_categories_observed") or [])

    hair_literal = False
    hair_mask_files = len(hair_report.get("possible_mask_files") or [])
    for coco in hair_report.get("coco_reports") or []:
        if coco.get("has_literal_hair_category"):
            hair_literal = True
    unused_placeholders = []
    for report in scalp_reports:
        for coco in report.get("coco_reports") or []:
            if coco.get("has_unused_placeholder_scalp_name"):
                unused_placeholders.append(coco.get("file"))

    genuine_scalp_available = False
    if scalp_literal:
        genuine_scalp_status = (
            "USED_LITERAL_SCALP_CATEGORY_PRESENT_BUT_UNVERIFIED — "
            "do not train until visual QC confirms visible-scalp-only masks"
        )
    elif unused_placeholders:
        genuine_scalp_status = (
            "ROBOFLOW_PLACEHOLDER_ONLY — a category named `scalp` exists with "
            "zero annotations. It is not a scalp-region mask."
        )
    else:
        genuine_scalp_status = "NO_LITERAL_SCALP_CATEGORY_FOUND"

    if hair_literal or hair_mask_files:
        genuine_hair_status = (
            "BINARY_HAIR_MASK_FILES_PRESENT — combined hair vs background in this "
            "archive, but domain is dermoscopic skin-lesion photography, not dense "
            "scalp close-ups. Unverified for this project. Sparse hair is a documented limitation."
        )
    else:
        genuine_hair_status = "NO_HAIR_MASK_CANDIDATES_CONFIRMED"

    ready = False
    return {
        "genuine_scalp_masks": genuine_scalp_available,
        "scalp_status": genuine_scalp_status,
        "hair_status": genuine_hair_status,
        "condition_like_categories_observed": sorted(set(scalp_condition_hits)),
        "ready_for_training": ready,
        "training_gate": "NOT_READY_FOR_TRAINING",
        "reason": (
            "Training is blocked until verified 3-class (background/scalp/hair) "
            "masks exist and are approved. Existing condition annotations must not "
            "be unioned or reused as scalp masks."
        ),
    }


def render_markdown(reports: dict[str, dict], suitability: dict) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    provenance = ROOT / "data" / "raw" / "PROVENANCE.md"
    lines = [
        "# Dataset Audit",
        "",
        f"Generated: {now}",
        "",
        "This audit inspects the original ZIP files **without modifying them**.",
        "Class meanings are recorded from annotation files only. Filenames are not used as proof of class identity.",
        "",
    ]
    if provenance.is_file():
        lines += [
            "## Copy provenance",
            "",
            provenance.read_text(encoding="utf-8"),
            "",
        ]
    lines += [
        "",
        "## Training gate",
        "",
        f"**{suitability['training_gate']}**",
        "",
        suitability["reason"],
        "",
        f"- Scalp mask status: {suitability['scalp_status']}",
        f"- Hair mask status: {suitability['hair_status']}",
        f"- Condition-like categories observed: {suitability['condition_like_categories_observed'] or 'none observed in parsed annotations'}",
        "",
        "## Critical reuse rules",
        "",
        "- Do **not** union condition polygons to create a scalp mask.",
        "- Do **not** treat `Clear_scalp` or `Healthy Scalp` as a full scalp-region mask.",
        "- Do **not** infer hidden scalp underneath hair.",
        "- Do **not** label dandruff/flakes as hair or scalp.",
        "- Do **not** merge datasets before this audit is reviewed.",
        "",
    ]

    for key, report in reports.items():
        lines += [f"## Dataset: `{key}`", ""]
        lines.append(f"- Expected path: `{report['expected_path']}`")
        lines.append(f"- Present: `{report['present']}`")
        lines.append(f"- Status: `{report['status']}`")
        if not report["present"]:
            lines.append("- Image count: **0 (ZIP missing)**")
            lines.append("- Annotation format: **unavailable**")
            lines.append("- License: **unknown — archive not present**")
            lines.append("- Source: **unknown — archive not present**")
            lines.append("- Attribution: **unknown**")
            lines.append("- Commercial use: **unknown — do not assume permission**")
            lines.append("")
            continue

        lines.append(f"- Size (bytes): `{report['size_bytes']}`")
        lines.append(f"- SHA-256: `{report['sha256']}`")
        lines.append(f"- Members in ZIP: `{report['file_count']}`")
        lines.append(f"- Photograph count: `{report.get('photograph_count', report['image_count'])}`")
        lines.append(f"- Pixel-mask file count: `{report.get('mask_count', len(report['possible_mask_files']))}`")
        lines.append(f"- Overlay file count: `{report.get('overlay_count', 0)}`")
        lines.append(f"- Image formats (sampled): `{report['image_formats']}`")
        lines.append(f"- Sampled dimensions: `{report['image_dimensions_sampled']}`")
        lines.append(f"- Unreadable sampled images: `{report['unreadable_images'][:20]}`")
        lines.append(f"- Duplicate image basenames: `{report['duplicate_image_basenames'][:20]}`")
        lines.append(f"- Observed split/folder tokens: `{report['splits_observed']}`")
        lines.append(f"- Annotation files: `{report['annotation_files'][:40]}`")
        lines.append(f"- Possible mask files: `{len(report['possible_mask_files'])}` (names sampled: `{report['possible_mask_files'][:20]}`)")
        lines.append(f"- License/readme files: `{report['license_or_readme_files']}`")
        lines.append(f"- License: {report['license']}")
        lines.append(f"- Source: {report['source']}")
        lines.append(f"- Attribution requirements: {report['attribution_requirements']}")
        lines.append(f"- Commercial-use terms: {report['commercial_use']}")
        lines.append("")

        if report["coco_reports"]:
            lines.append("### COCO annotation files")
            lines.append("")
            for coco in report["coco_reports"]:
                lines.append(f"#### `{coco.get('file')}`")
                lines.append("")
                lines.append(f"- Annotation format: COCO")
                lines.append(f"- Images listed in JSON: `{coco['image_count_in_json']}`")
                lines.append(f"- Annotation count: `{coco['annotation_count']}`")
                lines.append(f"- Category names (exact): `{coco['category_names']}`")
                lines.append(f"- Annotation counts by category: `{coco['annotation_counts_by_category']}`")
                lines.append(f"- Segmentation types: `{coco['segmentation_types']}`")
                lines.append(f"- Declared image dimensions: `{coco['image_dimensions_declared']}`")
                lines.append(f"- Missing images vs ZIP: `{coco['missing_images_count']}` (sample `{coco['missing_images_vs_zip'][:10]}`)")
                lines.append(f"- Images without annotations: `{coco['images_without_annotations_count']}`")
                lines.append(f"- Orphan annotations: `{coco['orphan_annotations_count']}`")
                lines.append(f"- Malformed annotations: `{coco['malformed_count']}`")
                lines.append(f"- Used category names: `{coco.get('used_category_names')}`")
                lines.append(f"- Unused categories (zero annotations): `{coco.get('unused_categories')}`")
                lines.append(
                    f"- Literal used `scalp` category: `{coco['has_literal_scalp_category']}` "
                    f"(placeholder-only: `{coco.get('has_unused_placeholder_scalp_name')}`)"
                )
                lines.append(f"- Literal used `hair` category: `{coco['has_literal_hair_category']}`")
                lines.append(f"- Condition-like categories observed: `{coco['condition_like_categories_observed']}`")
                lines.append(f"- COCO licenses field: `{coco['licenses_field']}`")
                lines.append(f"- Info field: `{coco['info']}`")
                lines.append("")
                lines.append(coco["note"])
                lines.append("")
        else:
            lines.append("### Annotation format")
            lines.append("")
            lines.append("No COCO `images/annotations/categories` JSON was parsed from this ZIP.")
            if report["other_json_reports"]:
                lines.append("")
                lines.append("Other JSON files:")
                for item in report["other_json_reports"]:
                    lines.append(f"- `{item}`")
            lines.append("")

        if report["license_excerpts"]:
            lines.append("### License / README excerpts (verbatim, truncated)")
            lines.append("")
            for item in report["license_excerpts"]:
                lines.append(f"#### `{item['file']}`")
                lines.append("")
                lines.append("```")
                lines.append(item["excerpt"])
                lines.append("```")
                lines.append("")

    lines += [
        "## Suitability for this project",
        "",
        "Target classes for **new** annotations:",
        "",
        "- `0` background",
        "- `1` scalp (visible/exposed scalp skin only)",
        "- `2` hair (all visible hair fibers, one combined class)",
        "",
        "If genuine scalp + hair masks are not yet available: **NOT_READY_FOR_TRAINING**.",
        "",
        "### Scalp ZIPs",
        "",
        "Roboflow exports include an unused category named `scalp` with zero annotations.",
        "Used labels are condition abbreviations or condition names. Do not union them into a scalp mask.",
        "The bundled README for `scalp-data` describes dandruff / oiliness / sensitive annotation instructions.",
        "Those are **not** visible-scalp-region masks for this project.",
        "",
        "### Hair ZIP",
        "",
        "Pixel-level binary masks exist under `hair_mask/` (white = hair, black = background in sampled files).",
        "Photographs are 512×512 dermoscopic **skin-lesion** images (ISIC filenames), not dense scalp close-ups.",
        "Sampled hair coverage ranged from well under 1% to tens of percent — sparse hair is common.",
        "No license file is bundled. An external Mendeley listing (DOI 10.17632/j5ywpd2p27) states CC BY 4.0; that claim is **not** inside the ZIP.",
        "Do not assume this dataset will perform well on the target scalp photographs.",
        "",
        "Next step: create 50–100 new verified masks using `docs/ANNOTATION_GUIDE.md`.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    reports = {}
    for key, path in EXPECTED_ZIPS.items():
        print(f"Auditing {key}: {path} (present={path.is_file()})")
        reports[key] = inspect_zip(key, path)

    suitability = interpret_suitability(reports)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "suitability": suitability,
        "datasets": reports,
    }
    audit_json = ROOT / "outputs" / "audit" / "audit.json"
    audit_json.parent.mkdir(parents=True, exist_ok=True)
    audit_json.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    markdown = render_markdown(reports, suitability)
    docs = ROOT / "docs" / "DATASET_AUDIT.md"
    docs.write_text(markdown, encoding="utf-8")
    print(f"Wrote {docs}")
    print(f"Wrote {audit_json}")
    print(suitability["training_gate"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
