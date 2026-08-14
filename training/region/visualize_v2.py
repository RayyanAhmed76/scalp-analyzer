"""Region V2 prediction visualization panels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ml.constants import CLASS_HAIR, CLASS_SCALP, HAIR_COLOR_RGB, INFERENCE_SIZE, SCALP_COLOR_RGB
from ml.inference import predict_class_mask
from ml.postprocessing import build_overlay
from training.region.dataset import discover_pairs
from training.region.visualize_baseline import (
    _font,
    _label,
    _resize,
    class_overlay,
    colorize_class_mask,
    example_tag,
)

PANEL_WIDTH = 320


def build_five_panel(
    original: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    title: str,
) -> Image.Image:
    tiles = [
        (original, "original"),
        (colorize_class_mask(gt), "ground truth"),
        (class_overlay(original, pred, CLASS_SCALP, SCALP_COLOR_RGB), "predicted scalp"),
        (class_overlay(original, pred, CLASS_HAIR, HAIR_COLOR_RGB), "predicted hair"),
        (build_overlay(original, pred), "combined prediction"),
    ]
    images = [_resize(Image.fromarray(arr).convert("RGB")) for arr, _ in tiles]
    w, h = images[0].size
    canvas = Image.new("RGB", (w * 5 + 32, h + 72), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), title[:170], fill=(248, 250, 252), font=_font(14))
    draw.text((10, 28), "Green=scalp  Blue=hair  |  not clinical accuracy", fill=(203, 213, 225), font=_font(12))
    for i, (img, caption) in enumerate(zip(images, [t[1] for t in tiles])):
        x = 8 + i * (w + 6)
        canvas.paste(_label(w, caption), (x, 46))
        canvas.paste(img, (x, 74))
    return canvas


def is_extra_stem(stem: str) -> bool:
    return stem.startswith("extra__")


def visualize_v2_split(
    model,
    split_dir: Path,
    dest_dir: Path,
    split_name: str,
    size: int = INFERENCE_SIZE,
) -> list[str]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    written = []
    model.eval()
    for image_path, mask_path in discover_pairs(split_dir):
        original = np.asarray(Image.open(image_path).convert("RGB"))
        gt = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
        pred, _ = predict_class_mask(model, original, size=size)
        domain = "extra" if is_extra_stem(image_path.stem) else "original37"
        tag = example_tag(gt)
        title = f"V2 {split_name}  {image_path.stem}  [{tag}/{domain}]"
        panel = build_five_panel(original, gt, pred, title)
        out = dest_dir / f"{split_name}__{domain}__{tag}__{image_path.stem}.jpg"
        panel.save(out, quality=92)
        written.append(str(out).replace("\\", "/"))
    return written
