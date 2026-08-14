"""Precise semantic review of selected scalp_extra image/mask pairs.

Does not convert masks. Does not train. Does not modify ZIPs or verified data.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

AUDIT = ROOT / "data" / "processed" / "scalp_extra_audit"
OUT = ROOT / "outputs" / "visualizations" / "scalp_extra_semantics_review"
JSON_OUT = ROOT / "outputs" / "audit" / "scalp_extra_semantics_review.json"

FG_COLOR = (220, 38, 38)  # red = stored foreground
INV_COLOR = (37, 99, 235)  # blue = inverted (stored background)
SELECTED = [
    {
        "archive": "archive (1).zip",
        "dataset": "archive_1_hair_loss_men",
        "image": "1/top.png",
        "mask": "1/mask_top.png",
        "role": "male top, large horseshoe",
    },
    {
        "archive": "archive (1).zip",
        "dataset": "archive_1_hair_loss_men",
        "image": "3/front.png",
        "mask": "3/mask_front.png",
        "role": "male front, bald crown + residual hair",
    },
    {
        "archive": "archive (2).zip",
        "dataset": "archive_2_hair_loss_women",
        "image": "1/top.png",
        "mask": "1/mask_top.png",
        "role": "female top, thinning blonde",
    },
    {
        "archive": "archive (2).zip",
        "dataset": "archive_2_hair_loss_women",
        "image": "2/top.png",
        "mask": "2/mask_top.png",
        "role": "female top, dark hair with part",
    },
    {
        "archive": "archive (3).zip",
        "dataset": "archive_3_bald_people",
        "image": "Male/1/top_1.png",
        "mask": "Male/1/mask_top_1.png",
        "role": "male top, bald crown hole",
    },
    {
        "archive": "archive (3).zip",
        "dataset": "archive_3_bald_people",
        "image": "Male/7/front_7.png",
        "mask": "Male/7/mask_front_7.png",
        "role": "male front, high hairline",
    },
    {
        "archive": "archive (3).zip",
        "dataset": "archive_3_bald_people",
        "image": "Female/16/top_16.png",
        "mask": "Female/16/mask_top_16.png",
        "role": "female top, thinning dark hair",
    },
    {
        "archive": "archive (3).zip",
        "dataset": "archive_3_bald_people",
        "image": "Female/19/top_19.png",
        "mask": "Female/19/mask_top_19.png",
        "role": "female top, central part",
    },
]


def _font(size: int = 15):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def load_pair(dataset: str, image_rel: str, mask_rel: str):
    image = np.asarray(Image.open(AUDIT / dataset / image_rel).convert("RGB"))
    raw_mask = Image.open(AUDIT / dataset / mask_rel)
    raw_rgb = np.asarray(raw_mask.convert("RGB"))
    gray = np.asarray(raw_mask.convert("L"), dtype=np.uint8)
    return image, raw_rgb, gray, raw_mask.mode


def overlay(image: np.ndarray, region: np.ndarray, color) -> np.ndarray:
    out = image.astype(np.float32).copy()
    if np.any(region):
        out[region] = out[region] * 0.42 + np.array(color, dtype=np.float32) * 0.58
    return np.clip(out, 0, 255).astype(np.uint8)


def interior_holes(fg: np.ndarray) -> np.ndarray:
    """Background pixels enclosed by foreground."""
    try:
        from scipy.ndimage import binary_fill_holes

        filled = binary_fill_holes(fg)
        return filled & ~fg
    except Exception:
        pass
    h, w = fg.shape
    bg = ~fg
    exterior = np.zeros((h, w), dtype=bool)
    stack = [(y, x) for y, x in ((0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)) if bg[y, x]]
    for x in range(w):
        if bg[0, x]:
            stack.append((0, x))
        if bg[h - 1, x]:
            stack.append((h - 1, x))
    for y in range(h):
        if bg[y, 0]:
            stack.append((y, 0))
        if bg[y, w - 1]:
            stack.append((y, w - 1))
    while stack:
        y, x = stack.pop()
        if not (0 <= y < h and 0 <= x < w) or exterior[y, x] or not bg[y, x]:
            continue
        exterior[y, x] = True
        stack.extend(((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)))
    return bg & ~exterior


def region_stats(image: np.ndarray, region: np.ndarray) -> dict:
    if not np.any(region):
        return {"pixels": 0, "pct": 0.0, "mean_rgb": None, "mean_brightness": None}
    pix = image[region].astype(np.float32)
    mean = pix.mean(axis=0)
    brightness = pix.mean()
    total = image.shape[0] * image.shape[1]
    return {
        "pixels": int(region.sum()),
        "pct": round(100.0 * region.sum() / total, 4),
        "mean_rgb": [round(float(v), 1) for v in mean.tolist()],
        "mean_brightness": round(float(brightness), 1),
    }


def labeled_fg_bg(image: np.ndarray, fg: np.ndarray) -> np.ndarray:
    """Side-by-side crops: original, FG only, BG only, with captions burned later."""
    fg_only = image.copy()
    fg_only[~fg] = 20
    bg_only = image.copy()
    bg_only[fg] = 20
    return fg_only, bg_only


def resize(img: Image.Image, width: int, nearest: bool = False) -> Image.Image:
    ratio = width / max(img.width, 1)
    height = max(1, int(round(img.height * ratio)))
    return img.resize((width, height), Image.NEAREST if nearest else Image.BILINEAR)


def panel_row(tiles: list[tuple[Image.Image, str]], title: str, width: int = 320) -> Image.Image:
    prepared = []
    for img, caption in tiles:
        prepared.append((resize(img.convert("RGB"), width, nearest="mask" in caption.lower() and "raw" in caption.lower()), caption))
    h = prepared[0][0].height
    n = len(prepared)
    canvas = Image.new("RGB", (width * n + 8 * (n + 1), h + 78), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), title[:160], fill=(248, 250, 252), font=_font(14))
    for i, (img, caption) in enumerate(prepared):
        x = 8 + i * (width + 8)
        draw.rectangle((x, 32, x + width, 58), fill=(30, 41, 59))
        draw.text((x + 6, 36), caption, fill=(226, 232, 240), font=_font(12))
        canvas.paste(img, (x, 62))
    return canvas


def analyze_one(spec: dict) -> dict:
    image, raw_rgb, gray, mode = load_pair(spec["dataset"], spec["image"], spec["mask"])
    unique = [int(v) for v in np.unique(gray).tolist()]
    fg = gray > 127
    inv = ~fg
    holes = interior_holes(fg)
    exterior_bg = inv & ~holes
    fg_only, bg_only = labeled_fg_bg(image, fg)
    raw_show = raw_rgb
    if raw_rgb.mean() < 40:
        # already dark/white; keep as stored
        raw_show = raw_rgb
    tiles_top = [
        (Image.fromarray(image), "1. original"),
        (Image.fromarray(raw_show), "2. raw mask as stored"),
        (Image.fromarray(overlay(image, fg, FG_COLOR)), "3. FG overlay (red)"),
        (Image.fromarray(overlay(image, inv, INV_COLOR)), "4. inverted overlay (blue)"),
        (Image.fromarray(overlay(image, holes, (16, 185, 129))), "hole inside FG (green)"),
    ]
    tiles_bottom = [
        (Image.fromarray(fg_only), "5a. FG pixels only"),
        (Image.fromarray(bg_only), "5b. BG pixels only"),
        (Image.fromarray(overlay(image, exterior_bg, (148, 163, 184))), "exterior BG (gray)"),
        (Image.fromarray(overlay(image, holes, (16, 185, 129))), "enclosed hole (green)"),
        (Image.fromarray(overlay(image, fg, FG_COLOR)), "FG again (red)"),
    ]
    title = f"{spec['archive']}  {spec['image']}  |  {spec['mask']}  |  {spec['role']}"
    top = panel_row(tiles_top, title)
    bottom = panel_row(tiles_bottom, "red=stored FG   blue=stored BG   green=BG enclosed by FG   gray=exterior BG")
    canvas = Image.new("RGB", (top.width, top.height + bottom.height + 8), (15, 23, 42))
    canvas.paste(top, (0, 0))
    canvas.paste(bottom, (0, top.height + 8))
    stem = f"{spec['dataset']}__{spec['image'].replace('/', '__')}"
    out_path = OUT / f"{stem}.jpg"
    canvas.save(out_path, quality=92)

    rec = {
        **spec,
        "panel": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "mask_mode": mode,
        "unique_gray": unique[:12],
        "unique_gray_count": len(unique),
        "size": {"w": int(image.shape[1]), "h": int(image.shape[0])},
        "fg": region_stats(image, fg),
        "bg": region_stats(image, inv),
        "enclosed_hole": region_stats(image, holes),
        "exterior_bg": region_stats(image, exterior_bg),
        "has_enclosed_hole": bool(np.any(holes)),
        "note": "Measurements only. Semantics decided from overlays, not filenames.",
    }
    return rec


def write_html(rows: list[dict]) -> None:
    cards = []
    for row in rows:
        name = Path(row["panel"]).name
        cards.append(
            "<article class='card'>"
            f"<h2>{row['archive']} · {row['image']}</h2>"
            f"<p>{row['role']}<br>FG {row['fg']['pct']}% · enclosed hole {row['enclosed_hole']['pct']}% · "
            f"FG brightness {row['fg']['mean_brightness']} · hole brightness {row['enclosed_hole']['mean_brightness']}</p>"
            f"<img src='{name}' alt='panel'>"
            "</article>"
        )
    (OUT / "index.html").write_text(
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<title>scalp_extra mask semantics review</title>"
        "<style>body{font-family:Segoe UI,sans-serif;background:#0f172a;color:#e2e8f0;padding:24px}"
        ".card{background:#1e293b;margin:18px 0;padding:14px;border-radius:12px}"
        "img{width:100%;border-radius:8px} .note{color:#fbbf24}</style></head><body>"
        "<h1>scalp_extra mask semantics review</h1>"
        "<p class='note'>Red = stored foreground. Blue = inverted/stored background. "
        "Green = background pixels fully enclosed by foreground. "
        "Masks were not converted. Not ground truth for 0/1/2.</p>"
        + "\n".join(cards)
        + "</body></html>",
        encoding="utf-8",
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in SELECTED:
        rec = analyze_one(spec)
        rows.append(rec)
        print(json.dumps({k: rec[k] for k in ("archive", "image", "fg", "enclosed_hole", "has_enclosed_hole")}, indent=2))
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps({"pairs": rows, "converted": False}, indent=2), encoding="utf-8")
    write_html(rows)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
