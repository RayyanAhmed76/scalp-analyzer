"""Apply the three approved QC mask corrections. Does not touch other masks."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.postprocessing import build_overlay
from scripts.visualize_annotations import colorize_class_mask

PREVIEW = ROOT / "outputs" / "audit" / "mask_fix_preview"


def _save_preview(stem: str, rgb: np.ndarray, mask: np.ndarray) -> None:
    PREVIEW.mkdir(parents=True, exist_ok=True)
    Image.fromarray(colorize_class_mask(mask)).save(PREVIEW / f"{stem}_new_gt.png")
    Image.fromarray(build_overlay(rgb, mask)).save(PREVIEW / f"{stem}_new_overlay.jpg", quality=92)
    counts = {int(v): int((mask == v).sum()) for v in np.unique(mask)}
    print(stem, mask.shape[1], "x", mask.shape[0], "values", counts)


def annotate_valid16() -> Image.Image:
    path = ROOT / "data" / "processed" / "to_annotate" / "scalp-Forked" / "valid__16_jpg.rf.pcr6icqqkBjNYJ18frFV.jpg"
    rgb = np.asarray(Image.open(path).convert("RGB"))
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    r, g, b = [rgb[:, :, i].astype(np.int16) for i in range(3)]

    mask = np.ones((h, w), dtype=np.uint8)  # default visible skin = scalp

    # Hair mass: darker strands concentrated in the upper-left / top.
    dark = val < 95
    brownish = (r > 40) & (r < 170) & (g < 130) & (b < 120)
    hair_seed = dark | ((val < 130) & brownish & (sat > 25) & (hue < 30))
    # Restrict hair to the upper-left triangle / top band where hair actually is.
    yy, xx = np.mgrid[0:h, 0:w]
    hair_zone = (yy < 270) & (xx < 420 + (270 - yy) * 0.55)
    hair_zone |= (yy < 90)
    hair = ndimage.binary_opening(hair_seed & hair_zone, iterations=1)
    hair = ndimage.binary_closing(hair, iterations=3)
    hair = ndimage.binary_dilation(hair, iterations=2)
    # Keep hair from leaking into the open forehead.
    hair &= (yy < 300) | ((xx < 280) & (yy < 360))
    mask[hair] = 2

    # DermNet watermark: bright, desaturated disk, bottom-left.
    watermark = (val >= 210) & (sat <= 40) & (yy > 300) & (xx < 220)
    watermark = ndimage.binary_closing(watermark, iterations=2)
    watermark = ndimage.binary_dilation(watermark, iterations=3)
    mask[watermark] = 0

    _save_preview("valid16", rgb, mask)
    return Image.fromarray(mask, mode="L")


def correct_train20() -> Image.Image:
    img_path = ROOT / "data" / "annotations" / "verified" / "images" / "train__20_jpg.rf.PiSceikY83khplWXZWKz.jpg"
    mask_path = ROOT / "data" / "annotations" / "verified" / "masks" / "train__20_jpg.rf.PiSceikY83khplWXZWKz.png"
    rgb = np.asarray(Image.open(img_path).convert("RGB"))
    mask = np.asarray(Image.open(mask_path).convert("L")).copy()
    bg_lab, _ = ndimage.label(mask == 0)
    exposed = bg_lab == 3  # interior of parted scalp (currently unlabeled)

    # Surrounding visible scalp becomes class 1; hair (2) and hand (0) stay put.
    mask[exposed] = 1

    # Punch out only the scaly plaque. Surrounding tan scalp stays class 1.
    lesion = np.zeros(mask.shape, dtype=np.uint8)
    cv2.ellipse(lesion, (1060, 825), (200, 85), -6, 0, 360, 1, -1)
    mask[(lesion > 0) & (mask == 1)] = 0

    # Small leftover background pockets of visible skin next to the exposed patch.
    for comp_id in (4, 8):
        pocket = bg_lab == comp_id
        if pocket.any():
            mask[pocket] = 1

    _save_preview("train20", rgb, mask)
    return Image.fromarray(mask, mode="L")


def correct_itchiness() -> Image.Image:
    img_path = ROOT / "data" / "annotations" / "verified" / "images" / "valid__itchiness_png.rf.o36EsfIdQ6EDnWjxlirq.png"
    mask_path = ROOT / "data" / "annotations" / "verified" / "masks" / "valid__itchiness_png.rf.o36EsfIdQ6EDnWjxlirq.png"
    rgb = np.asarray(Image.open(img_path).convert("RGB"))
    mask = np.asarray(Image.open(mask_path).convert("L")).copy()
    h, w = mask.shape
    hair = mask == 2

    nape = np.zeros_like(hair)
    last_left = last_right = None
    for y in range(h):
        row = hair[y]
        padded = np.concatenate([[False], row, [False]])
        diff = np.diff(padded.astype(np.int8))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        if len(starts) >= 2:
            left, right = int(ends[0]), int(starts[-1])
            last_left, last_right = left, right
            if right > left:
                nape[y, left:right] = True
        elif last_left is not None and last_right is not None and last_right > last_left:
            # Continue the nape triangle to the bottom of the frame.
            nape[y, last_left:last_right] = True

    # Do not overwrite hair. Leave ear / outer blur as background.
    mask[nape & (mask == 0)] = 1
    _save_preview("itchiness", rgb, mask)
    return Image.fromarray(mask, mode="L")


def main() -> int:
    preview_only = "--write" not in sys.argv
    records = [
        ("valid__16_jpg.rf.pcr6icqqkBjNYJ18frFV", annotate_valid16()),
        ("train__20_jpg.rf.PiSceikY83khplWXZWKz", correct_train20()),
        ("valid__itchiness_png.rf.o36EsfIdQ6EDnWjxlirq", correct_itchiness()),
    ]
    if preview_only:
        print("Preview only. Re-run with --write to mark VERIFIED.")
        return 0
    import os

    import django

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
    django.setup()
    from analysis.annotator import mark_verified

    for stem, mask_img in records:
        result = mark_verified(stem, mask_img)
        print(
            "VERIFIED",
            result["stem"],
            "scalp",
            result["scalp_pixels"],
            "hair",
            result["hair_pixels"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
