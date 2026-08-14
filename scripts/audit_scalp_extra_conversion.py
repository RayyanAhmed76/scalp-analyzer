"""Conversion-readiness audit for all 50 scalp_extra pairs.

Tests R1 and R2 independently. Never applies one global rule.
Does not overwrite original masks, ZIPs, verified data, or checkpoints.
Does not add files to train/val/test.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, binary_fill_holes

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.constants import CLASS_HAIR, CLASS_SCALP, HAIR_COLOR_RGB, SCALP_COLOR_RGB

AUDIT = ROOT / "data" / "processed" / "scalp_extra_audit"
CAND_DIR = ROOT / "outputs" / "scalp_extra_conversion_candidates"
VIZ_DIR = ROOT / "outputs" / "visualizations" / "scalp_extra_conversion_review"
JSON_OUT = ROOT / "outputs" / "audit" / "scalp_extra_conversion_audit.json"
DOC_OUT = ROOT / "docs" / "SCALP_EXTRA_CONVERSION_AUDIT.md"

DATASETS = {
    "archive_1_hair_loss_men": "archive (1).zip",
    "archive_2_hair_loss_women": "archive (2).zip",
    "archive_3_bald_people": "archive (3).zip",
}

# Documented R2 hole method: 2D binary_fill_holes on the hair union.
# scipy.ndimage.binary_fill_holes fills 0-regions that are not connected
# to the array border (background connectivity = 1, i.e. 4-connected in 2D).
R2_METHOD = (
    "hair = (mask==128)|(mask==255); "
    "if 128 is absent, hair = (mask==255). "
    "scalp = binary_fill_holes(hair) AND (mask==0). "
    "Exterior zeros stay background. "
    "Zeros are never assumed to be scalp unless enclosed by hair."
)


def _font(size: int = 14):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def discover_pairs() -> list[dict]:
    pairs = []
    for folder, zip_name in DATASETS.items():
        root = AUDIT / folder
        for mask_path in sorted(root.rglob("*.png")):
            if not mask_path.name.lower().startswith("mask_"):
                continue
            image_name = mask_path.name[5:]
            image_path = mask_path.with_name(image_name)
            if not image_path.is_file():
                continue
            rel_img = image_path.relative_to(root).as_posix()
            rel_msk = mask_path.relative_to(root).as_posix()
            view = "front" if "front" in image_path.name.lower() else (
                "top" if "top" in image_path.name.lower() else "unknown"
            )
            gender = None
            if "Female" in rel_img:
                gender = "Female"
            elif "Male" in rel_img:
                gender = "Male"
            pairs.append(
                {
                    "zip": zip_name,
                    "dataset": folder,
                    "image": rel_img,
                    "mask": rel_msk,
                    "image_path": image_path,
                    "mask_path": mask_path,
                    "view": view,
                    "gender": gender,
                }
            )
    return pairs


def region_stats(image: np.ndarray, region: np.ndarray) -> dict:
    total = int(image.shape[0] * image.shape[1])
    count = int(region.sum())
    if count == 0:
        return {"pixels": 0, "pct": 0.0, "mean_rgb": None, "brightness": None}
    pix = image[region].astype(np.float32)
    return {
        "pixels": count,
        "pct": round(100.0 * count / total, 4),
        "mean_rgb": [round(float(v), 1) for v in pix.mean(axis=0).tolist()],
        "brightness": round(float(pix.mean()), 1),
    }


def colorize_levels(gray: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*gray.shape, 3), dtype=np.uint8)
    rgb[gray == 0] = (20, 20, 24)
    rgb[gray == 128] = (16, 185, 129)  # mid shown green-ish in raw panel
    rgb[gray == 255] = (248, 250, 252)
    other = (gray != 0) & (gray != 128) & (gray != 255)
    rgb[other] = (234, 179, 8)
    return rgb


def colorize_class(mask01: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*mask01.shape, 3), dtype=np.uint8)
    rgb[mask01 == CLASS_SCALP] = np.array(SCALP_COLOR_RGB, dtype=np.uint8)
    rgb[mask01 == CLASS_HAIR] = np.array(HAIR_COLOR_RGB, dtype=np.uint8)
    return rgb


def overlay_classes(image: np.ndarray, mask01: np.ndarray) -> np.ndarray:
    out = image.astype(np.float32).copy()
    for cls, color in ((CLASS_SCALP, SCALP_COLOR_RGB), (CLASS_HAIR, HAIR_COLOR_RGB)):
        region = mask01 == cls
        if np.any(region):
            out[region] = out[region] * 0.5 + np.array(color, dtype=np.float32) * 0.5
    return np.clip(out, 0, 255).astype(np.uint8)


def proposed_from_r1(gray: np.ndarray) -> np.ndarray:
    out = np.zeros(gray.shape, dtype=np.uint8)
    out[gray == 128] = CLASS_SCALP
    out[gray == 255] = CLASS_HAIR
    return out


def proposed_from_r2(gray: np.ndarray) -> np.ndarray:
    hair = (gray == 255)
    if np.any(gray == 128):
        hair = hair | (gray == 128)
    filled = binary_fill_holes(hair)
    scalp = filled & (gray == 0)
    out = np.zeros(gray.shape, dtype=np.uint8)
    out[hair] = CLASS_HAIR
    out[scalp] = CLASS_SCALP
    return out


def analyze(pair: dict) -> dict:
    image = np.asarray(Image.open(pair["image_path"]).convert("RGB"))
    raw = Image.open(pair["mask_path"])
    gray = np.asarray(raw.convert("L"), dtype=np.uint8)
    unique, counts = np.unique(gray, return_counts=True)
    unique_list = [int(v) for v in unique.tolist()]
    v0 = gray == 0
    v128 = gray == 128
    v255 = gray == 255
    hair_union = v128 | v255
    filled_union = binary_fill_holes(hair_union)
    enclosed0 = filled_union & v0
    filled_255 = binary_fill_holes(v255)
    enclosed0_255 = filled_255 & v0
    exterior0 = v0 & ~enclosed0

    border_255 = binary_dilation(v255, iterations=1)
    border_0 = binary_dilation(v0, iterations=1)
    aa_ring = v128 & border_255 & border_0
    aa_frac = float(aa_ring.sum() / v128.sum()) if np.any(v128) else 0.0

    s0 = region_stats(image, v0)
    s128 = region_stats(image, v128)
    s255 = region_stats(image, v255)
    s_enc = region_stats(image, enclosed0)
    s_hair = region_stats(image, hair_union)

    b128 = s128["brightness"]
    b255 = s255["brightness"]
    benc = s_enc["brightness"]
    bhair = s_hair["brightness"]

    r1_tests = {
        "has_128_and_255": bool(np.any(v128) and np.any(v255)),
        "pct128_ge_0_3": s128["pct"] >= 0.3,
        "pct128_ge_2": s128["pct"] >= 2.0,
        "128_brighter_than_255_20": (
            b128 is not None and b255 is not None and (b128 - b255) >= 20
        ),
        "128_brighter_than_255_30": (
            b128 is not None and b255 is not None and (b128 - b255) >= 30
        ),
        "128_not_mostly_antialias": aa_frac < 0.65,
        "128_not_darker_than_enclosed0": (
            benc is None or b128 is None or b128 >= (benc - 8)
        ),
    }
    r2_tests = {
        "enclosed0_pct_ge_0_3": s_enc["pct"] >= 0.3,
        "enclosed0_pct_ge_2": s_enc["pct"] >= 2.0,
        "enclosed0_brighter_than_hair_25": (
            benc is not None and bhair is not None and (benc - bhair) >= 25
        ),
        "enclosed0_brighter_than_hair_40": (
            benc is not None and bhair is not None and (benc - bhair) >= 40
        ),
        "128_is_hairlike_vs_hole": (
            (not np.any(v128))
            or (
                b128 is not None
                and benc is not None
                and (benc - b128) >= 20
            )
        ),
    }

    r1_strong = (
        r1_tests["has_128_and_255"]
        and r1_tests["pct128_ge_2"]
        and r1_tests["128_brighter_than_255_30"]
        and r1_tests["128_not_mostly_antialias"]
        and r1_tests["128_not_darker_than_enclosed0"]
        and s_enc["pct"] < 2.0
    )
    r1_weak = (
        r1_tests["has_128_and_255"]
        and r1_tests["pct128_ge_0_3"]
        and r1_tests["128_brighter_than_255_20"]
        and r1_tests["128_not_mostly_antialias"]
        and not r1_strong
    )
    r2_strong = (
        r2_tests["enclosed0_pct_ge_2"]
        and r2_tests["enclosed0_brighter_than_hair_40"]
        and r2_tests["128_is_hairlike_vs_hole"]
    )
    r2_weak = (
        r2_tests["enclosed0_pct_ge_0_3"]
        and r2_tests["enclosed0_brighter_than_hair_25"]
        and r2_tests["128_is_hairlike_vs_hole"]
        and not r2_strong
    )

    # If a bright enclosed-zero island is clearly more skin-like than 128,
    # 128 is not the scalp class — suppress weak R1 so R2 can stand alone.
    if (
        r2_strong
        and benc is not None
        and b128 is not None
        and (benc - b128) >= 25
    ):
        r1_weak = False
        r1_strong = False

    conflict = (r1_strong or r1_weak) and (r2_strong or r2_weak)

    if conflict:
        recipe = "ambiguous"
        action = "REQUIRES_REVIEW"
        confidence = "low"
        reason = "R1 and R2 both have evidence; no silent choice. No proposed conversion written."
        proposed = None
        recipe_used = None
    elif r1_strong:
        recipe = "R1-ready"
        action = "SAFE_TO_CONVERT"
        confidence = "high"
        reason = "128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp."
        proposed = proposed_from_r1(gray)
        recipe_used = "R1"
    elif r2_strong:
        recipe = "R2-candidate"
        action = "SAFE_TO_CONVERT"
        confidence = "high"
        reason = "Enclosed zero island is much brighter than hair union; 128 (if any) tracks hair, not scalp."
        proposed = proposed_from_r2(gray)
        recipe_used = "R2"
    elif r1_weak:
        recipe = "R1-ready"
        action = "REQUIRES_REVIEW"
        confidence = "medium"
        reason = "128 looks like scalp vs 255, but channel is small or brightness margin is modest."
        proposed = proposed_from_r1(gray)
        recipe_used = "R1"
    elif r2_weak:
        recipe = "R2-candidate"
        action = "REQUIRES_REVIEW"
        confidence = "medium"
        reason = "A brighter enclosed-zero island exists, but it is small or the brightness margin is modest."
        proposed = proposed_from_r2(gray)
        recipe_used = "R2"
    else:
        recipe = "unusable"
        action = "NOT_USABLE"
        confidence = "high"
        reason = (
            "No isolated scalp channel: binary hair-vs-rest, contour-only, "
            "or 128 is hairlike with no enclosed zero island."
        )
        proposed = None
        recipe_used = None

    return {
        **{k: pair[k] for k in ("zip", "dataset", "image", "mask", "view", "gender")},
        "mask_mode": raw.mode,
        "unique_values": unique_list,
        "counts": {str(int(k)): int(v) for k, v in zip(unique, counts)},
        "pct": {
            "0": s0["pct"],
            "128": s128["pct"],
            "255": s255["pct"],
            "enclosed0": s_enc["pct"],
            "exterior0": region_stats(image, exterior0)["pct"],
        },
        "brightness": {
            "0": s0["brightness"],
            "128": s128["brightness"],
            "255": s255["brightness"],
            "hair_union": s_hair["brightness"],
            "enclosed0": s_enc["brightness"],
        },
        "aa_frac_128": round(aa_frac, 4),
        "r1_tests": r1_tests,
        "r2_tests": r2_tests,
        "r1_strong": r1_strong,
        "r1_weak": r1_weak,
        "r2_strong": r2_strong,
        "r2_weak": r2_weak,
        "recipe": recipe,
        "recipe_used_for_proposal": recipe_used,
        "scalp_derivable": bool(
            (recipe_used == "R1" and s128["pct"] > 0)
            or (recipe_used == "R2" and s_enc["pct"] > 0)
        ),
        "hair_derivable": bool(s255["pct"] > 0 or (recipe_used == "R2" and s_hair["pct"] > 0)),
        "confidence": confidence,
        "action": action,
        "reason": reason,
        "r2_method": R2_METHOD,
        "proposed": proposed,
        "image_rgb": image,
        "gray": gray,
        "enclosed0": enclosed0,
    }


def resize(img: Image.Image, width: int = 340) -> Image.Image:
    ratio = width / max(img.width, 1)
    return img.resize((width, max(1, int(round(img.height * ratio)))), Image.BILINEAR)


def write_panel(rec: dict) -> str:
    image = rec["image_rgb"]
    gray = rec["gray"]
    proposed = rec["proposed"]
    if proposed is None:
        proposed = np.zeros(gray.shape, dtype=np.uint8)
    scalp_vis = np.zeros_like(image)
    hair_vis = np.zeros_like(image)
    scalp_vis[proposed == CLASS_SCALP] = np.array(SCALP_COLOR_RGB, dtype=np.uint8)
    hair_vis[proposed == CLASS_HAIR] = np.array(HAIR_COLOR_RGB, dtype=np.uint8)
    tiles = [
        (Image.fromarray(image), "original"),
        (Image.fromarray(colorize_levels(gray)), "raw 3-level 0/128/255"),
        (Image.fromarray(scalp_vis), "proposed scalp (green)"),
        (Image.fromarray(hair_vis), "proposed hair (blue)"),
        (Image.fromarray(overlay_classes(image, proposed)), "combined 0/1/2 overlay"),
    ]
    prepared = [(resize(im), cap) for im, cap in tiles]
    w, h = prepared[0][0].size
    title = (
        f"{rec['zip']}  {rec['image']}  |  {rec['action']}  |  {rec['recipe']}  |  "
        f"conf={rec['confidence']}"
    )
    canvas = Image.new("RGB", (w * 5 + 32, h + 78), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), title[:170], fill=(248, 250, 252), font=_font(13))
    draw.text((10, 28), rec["reason"][:170], fill=(203, 213, 225), font=_font(12))
    for i, (im, cap) in enumerate(prepared):
        x = 8 + i * (w + 6)
        draw.rectangle((x, 48, x + w, 70), fill=(30, 41, 59))
        draw.text((x + 6, 52), cap, fill=(226, 232, 240), font=_font(12))
        canvas.paste(im, (x, 74))
    stem = f"{rec['dataset']}__{rec['image'].replace('/', '__')}"
    path = VIZ_DIR / f"{stem}.jpg"
    canvas.save(path, quality=90)
    return str(path.relative_to(ROOT)).replace("\\", "/")


def write_proposed(rec: dict) -> str | None:
    if rec["proposed"] is None:
        return None
    dest = CAND_DIR / rec["dataset"] / rec["image"]
    dest = dest.with_name(Path(rec["image"]).stem + "__proposed_012.png")
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rec["proposed"], mode="L").save(dest)
    return str(dest.relative_to(ROOT)).replace("\\", "/")


def render_doc(rows: list[dict]) -> str:
    n_safe = sum(r["action"] == "SAFE_TO_CONVERT" for r in rows)
    n_rev = sum(r["action"] == "REQUIRES_REVIEW" for r in rows)
    n_no = sum(r["action"] == "NOT_USABLE" for r in rows)
    n_masks = n_safe  # only safe are potential new training masks
    lines = [
        "# Scalp extra conversion-readiness audit",
        "",
        "Generated: 2026-08-13",
        "",
        "All 50 on-disk image/mask pairs were scored. Original ZIPs and masks were not modified.",
        "Proposed 0/1/2 files (if any) are copies under `outputs/scalp_extra_conversion_candidates/` only.",
        "Nothing was added to `data/annotations/verified` or train/val/test.",
        "",
        "R1 and R2 were tested **independently**. If both fired, the pair is `REQUIRES_REVIEW`.",
        "No global conversion rule was applied.",
        "",
        "## Recipes",
        "",
        "### R1",
        "",
        "```",
        "out[mask == 0]   = 0  # background",
        "out[mask == 128] = 1  # visible scalp",
        "out[mask == 255] = 2  # hair",
        "```",
        "",
        "Used only when 128 is a substantial **brighter** class than 255 (skin vs hair)",
        "and 128 is not mostly an anti-aliased 0/255 edge.",
        "",
        "### R2",
        "",
        f"`{R2_METHOD}`",
        "",
        "```",
        "hair  = (mask == 128) | (mask == 255)   # 255 only if 128 absent",
        "scalp = binary_fill_holes(hair) & (mask == 0)",
        "out[hair]  = 2",
        "out[scalp] = 1",
        "# remaining pixels stay 0",
        "```",
        "",
        "`binary_fill_holes` (scipy.ndimage) fills 0-regions that are **not connected",
        "to the image border** (2D, 4-connected background). Exterior zeros are never",
        "treated as scalp.",
        "",
        "R2 is used only when that enclosed-zero island is much brighter than the hair union",
        "and 128 (if present) is hair-like relative to the hole.",
        "",
        "## Totals",
        "",
        f"- SAFE_TO_CONVERT: **{n_safe}**",
        f"- REQUIRES_REVIEW: **{n_rev}**",
        f"- NOT_USABLE: **{n_no}**",
        f"- Potential new scalp+hair masks (SAFE only): **{n_masks}**",
        f"- Pairs audited: **{len(rows)}**",
        "",
        "## Table",
        "",
        "| Image | Mask levels | Recipe | Scalp derivable? | Hair derivable? | Confidence | Action |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        levels = ",".join(str(v) for v in r["unique_values"])
        lines.append(
            f"| `{r['dataset']}/{r['image']}` | `{levels}` | {r['recipe']} | "
            f"{'yes' if r['scalp_derivable'] else 'no'} | "
            f"{'yes' if r['hair_derivable'] else 'no'} | "
            f"{r['confidence']} | **{r['action']}** |"
        )
    lines += [
        "",
        "## Action meanings",
        "",
        "- **SAFE_TO_CONVERT** — one recipe passed strong tests; the other did not. Proposed 0/1/2 written.",
        "- **REQUIRES_REVIEW** — weak evidence, or R1 and R2 both fired. Proposed 0/1/2 written for inspection only.",
        "- **NOT_USABLE** — scalp cannot be isolated without new annotation. No proposed mask.",
        "",
        "REQUIRES_REVIEW files are **not** counted as potential training masks.",
        "",
        "## Visuals",
        "",
        "`outputs/visualizations/scalp_extra_conversion_review/index.html`",
        "",
        "Green = proposed scalp (class 1). Blue = proposed hair (class 2).",
        "",
        "## Do not",
        "",
        "- Do not copy these into `data/train` / `val` / `test` yet.",
        "- Do not overwrite ZIP members or `data/processed/scalp_extra_audit/` masks.",
        "- Do not mix whole-head 1920×1080 photos into the 37 close-up set without a domain decision.",
        "",
    ]
    # per-archive counts
    lines += ["## Per archive", "", "| ZIP | SAFE | REVIEW | NOT_USABLE |", "|---|---:|---:|---:|"]
    for zip_name in ("archive (1).zip", "archive (2).zip", "archive (3).zip"):
        sub = [r for r in rows if r["zip"] == zip_name]
        lines.append(
            f"| `{zip_name}` | "
            f"{sum(r['action']=='SAFE_TO_CONVERT' for r in sub)} | "
            f"{sum(r['action']=='REQUIRES_REVIEW' for r in sub)} | "
            f"{sum(r['action']=='NOT_USABLE' for r in sub)} |"
        )
    lines += ["", "## Pair notes", ""]
    for r in rows:
        if r["action"] == "SAFE_TO_CONVERT":
            lines.append(
                f"- `{r['image']}` ({r['zip']}): **SAFE** via {r['recipe_used_for_proposal']}. {r['reason']}"
            )
    lines.append("")
    lines.append("### REQUIRES_REVIEW")
    lines.append("")
    for r in rows:
        if r["action"] == "REQUIRES_REVIEW":
            lines.append(f"- `{r['dataset']}/{r['image']}`: {r['recipe']}. {r['reason']}")
    lines.append("")
    return "\n".join(lines)


def write_html(rows: list[dict]) -> None:
    order = {"SAFE_TO_CONVERT": 0, "REQUIRES_REVIEW": 1, "NOT_USABLE": 2}
    cards = []
    for rec in sorted(rows, key=lambda r: (order[r["action"]], r["dataset"], r["image"])):
        name = Path(rec["panel"]).name
        cards.append(
            "<article class='card'>"
            f"<h2>{rec['action']} · {rec['recipe']} · {rec['dataset']}/{rec['image']}</h2>"
            f"<p>{rec['reason']}<br>128={rec['pct']['128']}% 255={rec['pct']['255']}% "
            f"enclosed0={rec['pct']['enclosed0']}% · conf={rec['confidence']}</p>"
            f"<img src='{name}' alt='panel'></article>"
        )
    (VIZ_DIR / "index.html").write_text(
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<title>scalp extra conversion review</title>"
        "<style>body{font-family:Segoe UI,sans-serif;background:#0f172a;color:#e2e8f0;padding:24px}"
        ".card{background:#1e293b;margin:16px 0;padding:12px;border-radius:12px}"
        "img{width:100%;border-radius:8px} .note{color:#fbbf24}</style></head><body>"
        "<h1>scalp extra conversion review</h1>"
        "<p class='note'>Green=proposed scalp. Blue=proposed hair. "
        "Original masks were not overwritten. SAFE and REVIEW have proposed 0/1/2 copies; "
        "NOT_USABLE panels show empty proposed classes.</p>"
        + "\n".join(cards)
        + "</body></html>",
        encoding="utf-8",
    )


def main() -> None:
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    (CAND_DIR / "README.txt").write_text(
        "PROPOSED conversions only.\n"
        "Values: 0=background, 1=scalp, 2=hair.\n"
        "These are NOT ground truth until reviewed.\n"
        "Do not copy into data/annotations/verified or data/train.\n"
        "Original ZIP masks were not modified.\n",
        encoding="utf-8",
    )
    pairs = discover_pairs()
    if len(pairs) != 50:
        print(f"WARNING: expected 50 pairs, found {len(pairs)}")
    rows = []
    for pair in pairs:
        rec = analyze(pair)
        rec["panel"] = write_panel(rec)
        rec["proposed_path"] = write_proposed(rec)
        slim = {k: v for k, v in rec.items() if k not in {"image_rgb", "gray", "enclosed0", "proposed"}}
        rows.append(slim)
        rec_for_html = slim
        print(f"{rec['action']:18} {rec['recipe']:16} {rec['dataset']}/{rec['image']}")
        # keep panel path on slim already
        rec.clear()
        rec.update(rec_for_html)
    # write_html needs panel field; rows already have it
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_pairs": len(rows),
        "SAFE_TO_CONVERT": sum(r["action"] == "SAFE_TO_CONVERT" for r in rows),
        "REQUIRES_REVIEW": sum(r["action"] == "REQUIRES_REVIEW" for r in rows),
        "NOT_USABLE": sum(r["action"] == "NOT_USABLE" for r in rows),
        "potential_new_masks_safe_only": sum(r["action"] == "SAFE_TO_CONVERT" for r in rows),
        "r2_method": R2_METHOD,
        "originals_modified": False,
        "added_to_training": False,
        "pairs": rows,
    }
    JSON_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    DOC_OUT.write_text(render_doc(rows), encoding="utf-8")
    write_html(rows)
    print(json.dumps({k: payload[k] for k in payload if k != "pairs"}, indent=2))
    print(f"Wrote {DOC_OUT}")


if __name__ == "__main__":
    main()
