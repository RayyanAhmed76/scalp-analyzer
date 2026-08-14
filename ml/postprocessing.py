"""Convert class predictions into independent scalp/hair masks and overlays."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from ml.constants import (
    CLASS_HAIR,
    CLASS_SCALP,
    HAIR_COLOR_RGB,
    SCALP_COLOR_RGB,
)


@dataclass
class CoverageStats:
    scalp_pixel_count: int
    hair_pixel_count: int
    total_pixels: int
    scalp_pixel_percentage: float
    hair_pixel_percentage: float


def class_mask_to_binary(class_mask: np.ndarray, class_id: int) -> np.ndarray:
    """Return a 0/255 uint8 mask for a single class."""
    binary = (class_mask == class_id).astype(np.uint8) * 255
    return binary


def coverage_stats(class_mask: np.ndarray) -> CoverageStats:
    """Pixel counts and percentages. These are NOT medical scores."""
    total = int(class_mask.size)
    scalp = int(np.count_nonzero(class_mask == CLASS_SCALP))
    hair = int(np.count_nonzero(class_mask == CLASS_HAIR))
    scalp_pct = (100.0 * scalp / total) if total else 0.0
    hair_pct = (100.0 * hair / total) if total else 0.0
    return CoverageStats(
        scalp_pixel_count=scalp,
        hair_pixel_count=hair,
        total_pixels=total,
        scalp_pixel_percentage=round(scalp_pct, 4),
        hair_pixel_percentage=round(hair_pct, 4),
    )


def colorize_binary_mask(binary_mask: np.ndarray, color_rgb: tuple[int, int, int]) -> np.ndarray:
    """Turn a 0/255 mask into an RGBA overlay layer (alpha = mask)."""
    h, w = binary_mask.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = color_rgb[0]
    rgba[..., 1] = color_rgb[1]
    rgba[..., 2] = color_rgb[2]
    rgba[..., 3] = binary_mask
    return rgba


def build_overlay(
    original_rgb: np.ndarray,
    class_mask: np.ndarray,
    opacity: float = 0.45,
) -> np.ndarray:
    """Convenience RGB overlay. Frontend still uses independent mask files."""
    overlay = original_rgb.astype(np.float32).copy()
    alpha = float(np.clip(opacity, 0.0, 1.0))
    for class_id, color in (
        (CLASS_SCALP, SCALP_COLOR_RGB),
        (CLASS_HAIR, HAIR_COLOR_RGB),
    ):
        region = class_mask == class_id
        if not np.any(region):
            continue
        color_arr = np.array(color, dtype=np.float32)
        overlay[region] = overlay[region] * (1.0 - alpha) + color_arr * alpha
    return np.clip(overlay, 0, 255).astype(np.uint8)


def save_binary_png(path, binary_mask: np.ndarray) -> None:
    Image.fromarray(binary_mask.astype(np.uint8), mode="L").save(path, format="PNG")


def save_class_mask_png(path, class_mask: np.ndarray) -> None:
    Image.fromarray(class_mask.astype(np.uint8), mode="L").save(path, format="PNG")


def save_rgb_jpeg(path, rgb: np.ndarray, quality: int = 92) -> None:
    Image.fromarray(rgb, mode="RGB").save(path, format="JPEG", quality=quality)
