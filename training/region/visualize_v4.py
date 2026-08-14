"""Region V4 prediction visualization panels (isolated from V2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ml.constants import CLASS_HAIR, CLASS_SCALP, HAIR_COLOR_RGB, SCALP_COLOR_RGB
from ml.inference import predict_class_mask
from ml.postprocessing import build_overlay
from training.region.dataset import discover_pairs
from training.region.visualize_baseline import (
    _font,
    _label,
    _resize,
    class_overlay,
    colorize_class_mask,
)

DEFAULT_SIZE = 768


def build_six_panel(
    original: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    title: str,
) -> Image.Image:
    tiles = [
        (original, "original"),
        (class_overlay(original, gt, CLASS_SCALP, SCALP_COLOR_RGB), "GT scalp"),
        (class_overlay(original, pred, CLASS_SCALP, SCALP_COLOR_RGB), "pred scalp"),
        (class_overlay(original, gt, CLASS_HAIR, HAIR_COLOR_RGB), "GT hair"),
        (class_overlay(original, pred, CLASS_HAIR, HAIR_COLOR_RGB), "pred hair"),
        (build_overlay(original, pred), "combined pred"),
    ]
    images = [_resize(Image.fromarray(arr).convert("RGB")) for arr, _ in tiles]
    w, h = images[0].size
    canvas = Image.new("RGB", (w * 6 + 40, h + 72), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), title[:180], fill=(248, 250, 252), font=_font(14))
    draw.text(
        (10, 28),
        "Green=scalp  Blue=hair  |  REGION V4 experimental  |  not clinical",
        fill=(203, 213, 225),
        font=_font(12),
    )
    for i, (img, caption) in enumerate(zip(images, [t[1] for t in tiles])):
        x = 8 + i * (w + 6)
        canvas.paste(_label(w, caption), (x, 46))
        canvas.paste(img, (x, 74))
    return canvas


def visualize_v4_split(
    model,
    split_dir: Path,
    dest_dir: Path,
    split_name: str,
    size: int = DEFAULT_SIZE,
) -> list[str]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    written = []
    model.eval()
    for image_path, mask_path in discover_pairs(split_dir):
        original = np.asarray(Image.open(image_path).convert("RGB"))
        gt = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
        pred, _ = predict_class_mask(model, original, size=size)
        title = f"V4 {split_name}  {image_path.stem}"
        panel = build_six_panel(original, gt, pred, title)
        out = dest_dir / f"{split_name}__{image_path.stem}.jpg"
        panel.save(out, quality=92)
        written.append(str(out).replace("\\", "/"))
    return written
