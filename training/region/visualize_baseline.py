"""Visualization helpers shared by Region V2 panel builders."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ml.constants import CLASS_HAIR, CLASS_SCALP

PANEL_WIDTH = 320


def _font(size: int = 13):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _resize(image: Image.Image, width: int = PANEL_WIDTH) -> Image.Image:
    w, h = image.size
    if w == width:
        return image
    height = max(1, int(round(h * (width / max(w, 1)))))
    return image.resize((width, height), Image.BILINEAR)


def _label(width: int, text: str) -> Image.Image:
    bar = Image.new("RGB", (width, 24), (30, 41, 59))
    draw = ImageDraw.Draw(bar)
    draw.text((8, 4), text, fill=(226, 232, 240), font=_font(12))
    return bar


def colorize_class_mask(mask: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    rgb[mask == CLASS_SCALP] = (5, 150, 105)
    rgb[mask == CLASS_HAIR] = (37, 99, 235)
    return rgb


def class_overlay(
    original: np.ndarray,
    pred: np.ndarray,
    cls: int,
    color: tuple[int, int, int],
    alpha: float = 0.45,
) -> np.ndarray:
    out = original.copy().astype(np.float32)
    region = pred == cls
    if region.any():
        color_arr = np.array(color, dtype=np.float32)
        out[region] = (1.0 - alpha) * out[region] + alpha * color_arr
    return np.clip(out, 0, 255).astype(np.uint8)


def example_tag(gt: np.ndarray) -> str:
    scalp = int(np.count_nonzero(gt == CLASS_SCALP))
    hair = int(np.count_nonzero(gt == CLASS_HAIR))
    total = max(int(gt.size), 1)
    if scalp == 0:
        return "zero_scalp"
    if 100.0 * hair / total >= 90.0:
        return "high_hair"
    return "scalp_present"
