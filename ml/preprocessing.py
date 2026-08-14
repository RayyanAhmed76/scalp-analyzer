"""Image preprocessing for inference and training.

Image resize uses bilinear interpolation.
Mask resize uses nearest neighbor.
Aspect ratio is preserved via letterboxing onto a square canvas.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from ml.constants import INFERENCE_SIZE


@dataclass(frozen=True)
class LetterboxMeta:
    canvas: int
    scale: float
    pad_top: int
    pad_left: int
    orig_h: int
    orig_w: int
    resized_h: int
    resized_w: int


def load_rgb_image(path) -> np.ndarray:
    """Load an image as RGB uint8 HWC array. Rejects unreadable files."""
    with Image.open(path) as img:
        img.load()
        rgb = img.convert("RGB")
        return np.asarray(rgb)


def letterbox_image(
    image: np.ndarray,
    size: int = INFERENCE_SIZE,
) -> tuple[np.ndarray, LetterboxMeta]:
    """Resize with aspect ratio preserved, pad to `size x size`.

    Image interpolation: bilinear (PIL Image.BILINEAR).
    """
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    pil = Image.fromarray(image)
    resized = pil.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    pad_left = (size - new_w) // 2
    pad_top = (size - new_h) // 2
    canvas.paste(resized, (pad_left, pad_top))
    meta = LetterboxMeta(
        canvas=size,
        scale=scale,
        pad_top=pad_top,
        pad_left=pad_left,
        orig_h=h,
        orig_w=w,
        resized_h=new_h,
        resized_w=new_w,
    )
    return np.asarray(canvas), meta


def letterbox_mask(
    mask: np.ndarray,
    meta: LetterboxMeta,
) -> np.ndarray:
    """Resize a class-id mask with nearest neighbor onto the same canvas."""
    pil = Image.fromarray(mask.astype(np.uint8), mode="L")
    resized = pil.resize((meta.resized_w, meta.resized_h), Image.NEAREST)
    canvas = Image.new("L", (meta.canvas, meta.canvas), 0)
    canvas.paste(resized, (meta.pad_left, meta.pad_top))
    return np.asarray(canvas, dtype=np.uint8)


def image_to_tensor(image: np.ndarray) -> "torch.Tensor":
    """HWC uint8 RGB -> 1CHW float32 in [0, 1]."""
    import torch

    array = image.astype(np.float32) / 255.0
    chw = np.transpose(array, (2, 0, 1))
    return torch.from_numpy(chw).unsqueeze(0)


def undo_letterbox_mask(mask: np.ndarray, meta: LetterboxMeta) -> np.ndarray:
    """Crop padding and nearest-neighbor resize mask back to original size."""
    y0 = meta.pad_top
    x0 = meta.pad_left
    y1 = y0 + meta.resized_h
    x1 = x0 + meta.resized_w
    cropped = mask[y0:y1, x0:x1]
    pil = Image.fromarray(cropped.astype(np.uint8), mode="L")
    restored = pil.resize((meta.orig_w, meta.orig_h), Image.NEAREST)
    return np.asarray(restored, dtype=np.uint8)
