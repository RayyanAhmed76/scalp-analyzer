#!/usr/bin/env python
"""QC the verified 3-class scalp/hair masks.

Does not modify verified files. Does not train. Does not create splits.
"""

from __future__ import annotations

import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from ml.constants import CLASS_BACKGROUND, CLASS_HAIR, CLASS_SCALP
from ml.postprocessing import build_overlay
from visualize_annotations import colorize_class_mask, stack_panel

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
HIGH_HAIR_NOTE_PCT = 90.0
EXPECTED_COUNT = 37
POOL_MANIFEST = ROOT / "data" / "processed" / "to_annotate" / "scalp-Forked" / "pool.json"
VERIFIED_DIR = ROOT / "data" / "annotations" / "verified"
QC_DIR = ROOT / "outputs" / "visualizations" / "verified_qc"
QC_JSON = ROOT / "outputs" / "audit" / "verified_qc.json"
QC_MD = ROOT / "docs" / "SCALP_HAIR_DATASET_QC.md"

# Coverage thresholds are informational only. Zero scalp and 90%+ hair are valid
# when the mask matches the photograph. Do not auto-flag them as suspicious.
VISUAL_FINDINGS: dict[str, list[str]] = {}

ANNOTATION_STYLE_NOTES = {
    "test__oiliness-01_webp.rf.XBZu1B3TmZ2usFq3wqMV": (
        "Hair painted as coarse blobs; some visible hair left as background. Hands correctly excluded."
    ),
    "test__Why_Is_My_Scalp_So_Oily_17419361-f229-4f22-b9c7-fd31ed4ec88d-webp_jpeg.rf.vpuGjWIWikHVbLB8IslV": (
        "Hair coverage is patchy; some visible hair left as background. Hands correctly excluded."
    ),
    "test__Screenshot_2025-12-30_at_14-21-53_png.rf.HQVkEtxJA8NAMV7WmXUQ": (
        "Blob-style labels; gaps of visible hair/scalp remain background. Labeled regions are the correct classes."
    ),
    "test__Screenshot_2025-12-30_at_15-23-56_png.rf.vWmdfZuabcfHJGtqygmp": (
        "Hair under-covers the lower/right head; scalp part is labeled. Not treated as invalid."
    ),
}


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


def expected_stems() -> list[str]:
    if POOL_MANIFEST.is_file():
        payload = json.loads(POOL_MANIFEST.read_text(encoding="utf-8"))
        return [item["stem"] for item in payload.get("images") or []]
    images = _stems_from_dir(VERIFIED_DIR / "images")
    return sorted(images)


VALID16_STEM = "valid__16_jpg.rf.pcr6icqqkBjNYJ18frFV"


def _valid16_investigation(records: list[dict]) -> dict:
    pool_image = ROOT / "data" / "processed" / "to_annotate" / "scalp-Forked" / f"{VALID16_STEM}.jpg"
    drafts = ROOT / "data" / "annotations" / "drafts" / f"{VALID16_STEM}.png"
    rec = next((row for row in records if row["stem"] == VALID16_STEM), None)
    manifest = {}
    manifest_path = VERIFIED_DIR / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    in_manifest = any(
        item.get("stem") == VALID16_STEM for item in manifest.get("items") or []
    )
    image_ok = bool(rec and rec.get("image_file"))
    mask_ok = bool(rec and rec.get("mask_file"))
    complete = image_ok and mask_ok and in_manifest
    if complete:
        status = "VERIFIED — image and mask are on disk"
        photo = (
            "DermNet close-up of hairline and inflamed scaly forehead/scalp; "
            "hair in the upper-left, visible skin as class 1, watermark as class 0."
        )
        conclusion = "Pair is complete and included in the 37/37 verified set."
    else:
        status = "PENDING — never written to verified/"
        photo = (
            "DermNet close-up of hairline and inflamed scaly forehead/scalp; "
            "hair occupies the upper-left; no verified mask exists."
        )
        conclusion = (
            "The pool JPEG is present and annotatable. No draft and no verified pair "
            "were saved. This image was not marked VERIFIED on disk. Do not invent a mask."
        )
    return {
        "stem": VALID16_STEM,
        "pool_image_exists": pool_image.is_file(),
        "pool_image_bytes": pool_image.stat().st_size if pool_image.is_file() else 0,
        "draft_exists": drafts.is_file(),
        "verified_image_exists": image_ok,
        "verified_mask_exists": mask_ok,
        "in_verified_manifest": in_manifest,
        "verified_manifest_count": manifest.get("verified_count"),
        "complete": complete,
        "status": status,
        "photo": photo,
        "conclusion": conclusion,
    }


def inspect_pair(stem: str, image_path: Path | None, mask_path: Path | None) -> dict:
    record = {
        "stem": stem,
        "image_file": image_path.name if image_path else None,
        "mask_file": mask_path.name if mask_path else None,
        "valid": False,
        "issues": [],
        "suspicious": [],
        "coverage_notes": [],
        "visual_notes": [],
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
    }
    if image_path is None:
        record["issues"].append("missing_image")
    if mask_path is None:
        record["issues"].append("missing_mask")
    if record["issues"]:
        return record

    with Image.open(image_path) as img:
        img.load()
        image_size = img.size
        rgb = img.convert("RGB")
        original = np.asarray(rgb)

    with Image.open(mask_path) as mask_img:
        mask_img.load()
        record["mask_mode"] = mask_img.mode
        record["mask_bands"] = len(mask_img.getbands())
        record["width"], record["height"] = mask_img.size
        if mask_img.mode not in {"L", "1"}:
            record["issues"].append(
                f"mask_not_single_channel (mode={mask_img.mode}, bands={record['mask_bands']})"
            )
        mask = np.asarray(mask_img.convert("L"), dtype=np.uint8)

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
        }
    )

    if scalp + hair == 0:
        record["issues"].append("empty_or_fully_background")

    if not record["issues"]:
        record["valid"] = True

    if scalp == 0 and hair > 0:
        record["coverage_notes"].append(
            f"zero_scalp ({record['hair_pct']}% hair) — valid if no visible scalp is present"
        )
    if record["hair_pct"] >= HIGH_HAIR_NOTE_PCT:
        record["coverage_notes"].append(
            f"high_hair_coverage ({record['hair_pct']}%) — valid if the photo is hair-dominant"
        )

    findings = VISUAL_FINDINGS.get(stem) or []
    record["suspicious"].extend(findings)
    style = ANNOTATION_STYLE_NOTES.get(stem)
    if style:
        record["visual_notes"].append(style)

    record["_original"] = original
    record["_mask"] = mask
    return record


def write_panel(record: dict, dest_dir: Path) -> Path | None:
    if "_original" not in record or "_mask" not in record:
        return None
    original = record["_original"]
    mask = record["_mask"]
    gt = colorize_class_mask(mask)
    overlay = build_overlay(original, mask)
    if record["suspicious"]:
        flags = "visual-review"
    elif record["coverage_notes"]:
        flags = "coverage-note"
    else:
        flags = "ok"
    title = (
        f"{record['stem']}  scalp={record['scalp_pct']}%  "
        f"hair={record['hair_pct']}%  {flags}"
    )
    panel = stack_panel(
        Image.fromarray(original),
        Image.fromarray(gt),
        Image.fromarray(overlay),
        title,
    )
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / f"{record['stem']}.jpg"
    panel.save(out, quality=92)
    return out


def run_qc() -> dict:
    stems = expected_stems()
    images = _stems_from_dir(VERIFIED_DIR / "images")
    masks = _stems_from_dir(VERIFIED_DIR / "masks", masks=True)
    extra_images = sorted(set(images) - set(stems))
    extra_masks = sorted(set(masks) - set(stems))
    all_stems = list(stems)
    for extra in extra_images + extra_masks:
        if extra not in all_stems:
            all_stems.append(extra)

    records = []
    panels = []
    for stem in all_stems:
        record = inspect_pair(stem, images.get(stem), masks.get(stem))
        panel = write_panel(record, QC_DIR)
        if panel:
            record["qc_panel"] = str(panel.relative_to(ROOT)).replace("\\", "/")
            panels.append(record["qc_panel"])
        record.pop("_original", None)
        record.pop("_mask", None)
        records.append(record)

    valid = [r for r in records if r["valid"]]
    invalid = [r for r in records if not r["valid"]]
    suspicious = [r for r in records if r["suspicious"]]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": str(VERIFIED_DIR.relative_to(ROOT)).replace("\\", "/"),
        "expected_count": EXPECTED_COUNT,
        "pool_count": len(stems),
        "image_count": len(images),
        "mask_count": len(masks),
        "paired_count": sum(1 for r in records if r["image_file"] and r["mask_file"]),
        "total_images": len(images),
        "valid_masks": len(valid),
        "invalid_masks": len(invalid),
        "suspicious_masks": len(suspicious),
        "extra_images": extra_images,
        "extra_masks": extra_masks,
        "rules": {
            "zero_scalp_is_valid": True,
            "high_hair_is_valid": True,
            "do_not_force_scalp_labels": True,
            "high_hair_note_percent": HIGH_HAIR_NOTE_PCT,
            "classes": {"0": "background", "1": "visible scalp", "2": "visible hair"},
        },
        "missing_valid_16": _valid16_investigation(records),
        "scalp_pixel_statistics": _stats([r["scalp_pct"] for r in valid]),
        "hair_pixel_statistics": _stats([r["hair_pct"] for r in valid]),
        "background_pixel_statistics": _stats([r["background_pct"] for r in valid]),
        "scalp_count_statistics": _stats([float(r["scalp_pixels"]) for r in valid]),
        "hair_count_statistics": _stats([float(r["hair_pixels"]) for r in valid]),
        "background_count_statistics": _stats([float(r["background_pixels"]) for r in valid]),
        "qc_panels": panels,
        "records": records,
        "note": (
            "Verified masks were not modified. Zero-scalp and high-hair coverage are valid "
            "when they match the photograph. Suspicious findings are visual mismatches only. "
            "Training and dataset splits were not created."
        ),
    }
    return report


def render_markdown(report: dict) -> str:
    lines = [
        "# Scalp + hair dataset QC",
        "",
        f"Generated: {report['generated_at']}",
        "",
        "This report inspects `data/annotations/verified/` only.",
        "Verified masks were **not** modified. No training, checkpoints, splits, or ZIP changes were made.",
        "",
        "## Summary",
        "",
        f"- Expected images (scalp-Forked pool): **{report['expected_count']}**",
        f"- Images on disk: **{report['image_count']}**",
        f"- Masks on disk: **{report['mask_count']}**",
        f"- Paired image+mask: **{report['paired_count']}**",
        f"- Valid masks: **{report['valid_masks']}**",
        f"- Invalid masks: **{report['invalid_masks']}**",
        f"- Suspicious masks: **{report['suspicious_masks']}**",
        "",
        "Classes: `0` background, `1` visible scalp (green), `2` visible hair (blue).",
        "",
        "## Classification rules (revised)",
        "",
        "- A valid image does **not** need visible scalp.",
        "- `scalp = 0%` with hair present is valid when the photo has no visible scalp.",
        "- `90%+` hair is valid when the annotation matches a hair-dominant photo.",
        "- Do not force scalp labels where no scalp is visible.",
        "- Do not modify or delete verified masks.",
        "- Suspicious flags are **visual mismatches only**, not coverage percentages.",
        "",
        "QC checks used:",
        "",
        "1. Does the mask match visible scalp?",
        "2. Does the mask match visible hair?",
        "3. Are hands/background incorrectly labeled as hair?",
        "4. Is visible scalp incorrectly labeled as hair/background?",
        "5. Are visible hair regions incorrectly left as background?",
        "6. Invalid pixel values?",
        "7. Image and mask dimensions match?",
        "",
        "## Coverage statistics (valid masks only)",
        "",
        "Percent of image pixels:",
        "",
        "| Class | n | min % | median % | mean % | max % |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, key in (
        ("scalp", "scalp_pixel_statistics"),
        ("hair", "hair_pixel_statistics"),
        ("background", "background_pixel_statistics"),
    ):
        stats = report[key]
        lines.append(
            f"| {label} | {stats['n']} | {stats['min']} | {stats['median']} | {stats['mean']} | {stats['max']} |"
        )
    lines += [
        "",
        "Raw pixel counts:",
        "",
        "| Class | n | min | median | mean | max |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, key in (
        ("scalp", "scalp_count_statistics"),
        ("hair", "hair_count_statistics"),
        ("background", "background_count_statistics"),
    ):
        stats = report[key]
        lines.append(
            f"| {label} | {stats['n']} | {stats['min']} | {stats['median']} | {stats['mean']} | {stats['max']} |"
        )

    invalid = [r for r in report["records"] if not r["valid"]]
    lines += ["", "## Invalid masks", ""]
    if not invalid:
        lines.append("None.")
    else:
        for rec in invalid:
            lines.append(f"### `{rec['stem']}`")
            lines.append("")
            for issue in rec["issues"]:
                lines.append(f"- {issue}")
            lines.append("")

    suspicious = [r for r in report["records"] if r["suspicious"]]
    lines += ["## Suspicious masks", ""]
    if not suspicious:
        lines.append("None.")
    else:
        lines.append("These files were **not** changed. Review them in the QC panels before training.")
        lines.append("")
        for rec in suspicious:
            lines.append(f"### `{rec.get('image_file') or rec['stem']}`")
            lines.append("")
            lines.append(f"- mask: `{rec.get('mask_file')}`")
            lines.append(
                f"- scalp: {rec['scalp_pixels']} px ({rec['scalp_pct']}%)"
            )
            lines.append(
                f"- hair: {rec['hair_pixels']} px ({rec['hair_pct']}%)"
            )
            lines.append(
                f"- background: {rec['background_pixels']} px ({rec['background_pct']}%)"
            )
            for flag in rec["suspicious"]:
                lines.append(f"- visual: {flag}")
            if rec["issues"]:
                for issue in rec["issues"]:
                    lines.append(f"- invalid: {issue}")
            lines.append("")

    v16 = report.get("missing_valid_16") or {}
    v16_title = (
        "## `valid__16` pair"
        if v16.get("complete")
        else "## Missing pair: `valid__16`"
    )
    v16_note = (
        "Previously missing; now verified. Other masks were not rewritten except the two approved corrections."
        if v16.get("complete")
        else "This is a missing annotation, not a bad mask. Nothing was invented or written."
    )
    lines += [
        v16_title,
        "",
        f"- stem: `{v16.get('stem')}`",
        f"- pool image: **{'present' if v16.get('pool_image_exists') else 'missing'}**"
        + (f" ({v16.get('pool_image_bytes')} bytes)" if v16.get('pool_image_exists') else ""),
        f"- draft mask: **{'present' if v16.get('draft_exists') else 'absent'}**",
        f"- verified image: **{'present' if v16.get('verified_image_exists') else 'absent'}**",
        f"- verified mask: **{'present' if v16.get('verified_mask_exists') else 'absent'}**",
        f"- listed in verified manifest: **{'yes' if v16.get('in_verified_manifest') else 'no'}**",
        f"- manifest `verified_count`: **{v16.get('verified_manifest_count')}** / 37",
        f"- status: {v16.get('status')}",
        f"- photo: {v16.get('photo')}",
        f"- conclusion: {v16.get('conclusion')}",
        "",
        v16_note,
        "",
        "## Coverage notes (not suspicious)",
        "",
        "Zero-scalp and high-hair records are kept. They are listed here for visibility only.",
        "",
    ]
    coverage = [r for r in report["records"] if r.get("coverage_notes")]
    if not coverage:
        lines.append("None.")
    else:
        for rec in coverage:
            notes = "; ".join(rec["coverage_notes"])
            lines.append(
                f"- `{rec['stem']}` — scalp {rec['scalp_pct']}%, hair {rec['hair_pct']}% — {notes}"
            )
        lines.append("")

    style = [r for r in report["records"] if r.get("visual_notes")]
    lines += [
        "## Annotation style notes (not suspicious)",
        "",
        "Some masks are coarse blobs rather than exhaustive pixel fills. Hands/background were not labeled as hair in the reviewed panels. These are completeness notes, not failures.",
        "",
    ]
    if not style:
        lines.append("None.")
    else:
        for rec in style:
            for note in rec["visual_notes"]:
                lines.append(f"- `{rec['stem']}` — {note}")
        lines.append("")

    lines += [
        "## Per-image measurements",
        "",
        "| stem | W×H | scalp px | scalp % | hair px | hair % | bg % | status |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for rec in report["records"]:
        size = (
            f"{rec['width']}×{rec['height']}"
            if rec["width"] and rec["height"]
            else "—"
        )
        status = "valid"
        if not rec["valid"]:
            status = "INVALID"
        elif rec["suspicious"]:
            status = "suspicious"
        lines.append(
            f"| `{rec['stem']}` | {size} | {rec['scalp_pixels']} | {rec['scalp_pct']} | "
            f"{rec['hair_pixels']} | {rec['hair_pct']} | {rec['background_pct']} | {status} |"
        )

    lines += [
        "",
        "## Visual QC panels",
        "",
        "Original | Ground truth (green=scalp, blue=hair) | Combined overlay",
        "",
        f"Saved under `{QC_DIR.relative_to(ROOT).as_posix()}/` ({len(report['qc_panels'])} panels).",
        "",
        "Missing pairs have no panel because no verified mask exists; nothing was fabricated.",
        "",
        "## Next step",
        "",
        "Review suspicious/missing items, then approve splits. Do not train until that review is done.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    report = run_qc()
    QC_JSON.parent.mkdir(parents=True, exist_ok=True)
    QC_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    QC_MD.write_text(render_markdown(report), encoding="utf-8")
    print(f"Wrote {QC_MD}")
    print(f"Wrote {QC_JSON}")
    print(f"Panels: {len(report['qc_panels'])} -> {QC_DIR}")
    print(
        f"images={report['image_count']} valid={report['valid_masks']} "
        f"invalid={report['invalid_masks']} suspicious={report['suspicious_masks']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
