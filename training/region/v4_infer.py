"""Isolated Region V4 inference.

    python -m training.region.v4_infer --image <IMAGE_PATH>

Uses models/checkpoints/v4_best.pt only.
Never falls back to V2 / V1 / V3.
Does not touch Django or the frontend.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.constants import CLASS_HAIR, CLASS_SCALP, HAIR_COLOR_RGB, SCALP_COLOR_RGB
from ml.inference import ModelUnavailableError, run_inference
from ml.postprocessing import save_rgb_jpeg

V4_CHECKPOINT = ROOT / "models" / "checkpoints" / "v4_best.pt"
V4_OUT_ROOT = ROOT / "outputs" / "inference" / "v4"
EXPERIMENT_LABEL = "REGION V4 — EXPERIMENTAL"
FORBIDDEN = {
    "best.pt",
    "final.pt",
    "v2_best.pt",
    "v2_final.pt",
    "v3_best.pt",
    "v3_final.pt",
}
DEFAULT_SIZE = 768

# Formats accepted as-is. Anything else readable by Pillow is converted.
NATIVE_INPUT_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
CONVERTIBLE_SUFFIXES = {
    ".bmp",
    ".tif",
    ".tiff",
    ".gif",
    ".ico",
    ".ppm",
    ".pgm",
    ".pbm",
    ".tga",
}

# Darker, higher-contrast overlay colors for V4 QC only.
# Production V2 keeps the brighter ml.constants palette.
V4_OVERLAY_SCALP_RGB = (0, 45, 20)
V4_OVERLAY_HAIR_RGB = (60, 0, 75)
V4_OVERLAY_OPACITY = 0.82


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Region V4 experimental scalp/hair inference.")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=V4_CHECKPOINT)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--convert-format",
        choices=("png", "webp"),
        default="png",
        help=(
            "When the input is not jpg/jpeg/png/webp, convert it to this format "
            "before inference (default: png)."
        ),
    )
    return parser.parse_args()


def normalize_input_image(
    image_path: Path,
    convert_format: str = "png",
    dest_dir: Path | None = None,
) -> tuple[Path, dict]:
    """Use native formats as-is; convert other readable images to PNG or WebP.

    Returns (path_for_inference, conversion_meta).
    """
    suffix = image_path.suffix.lower()
    meta = {
        "source_path": str(image_path).replace("\\", "/"),
        "source_suffix": suffix or None,
        "converted": False,
        "convert_format": None,
        "normalized_path": str(image_path).replace("\\", "/"),
    }
    if suffix in NATIVE_INPUT_SUFFIXES:
        return image_path, meta

    try:
        with Image.open(image_path) as img:
            img.load()
            rgb = img.convert("RGB")
    except Exception as exc:  # noqa: BLE001 - surface a clear CLI error
        raise SystemExit(
            f"Unsupported or unreadable image: {image_path} "
            f"(suffix={suffix or 'none'}). {exc}"
        ) from exc

    target = convert_format.lower().lstrip(".")
    if target not in {"png", "webp"}:
        raise SystemExit(f"convert_format must be png or webp, got {convert_format!r}")

    out_root = dest_dir or (V4_OUT_ROOT / image_path.stem)
    out_root.mkdir(parents=True, exist_ok=True)
    converted_path = out_root / f"00_converted_input.{target}"
    save_kwargs = {"format": target.upper()}
    if target == "webp":
        save_kwargs["quality"] = 95
        save_kwargs["method"] = 6
    rgb.save(converted_path, **save_kwargs)

    meta.update(
        {
            "converted": True,
            "convert_format": target,
            "normalized_path": str(converted_path).replace("\\", "/"),
            "note": (
                f"Input suffix {suffix or '(none)'} is outside "
                f"{sorted(NATIVE_INPUT_SUFFIXES)}; converted to .{target}."
            ),
        }
    )
    return converted_path, meta


def _font(size: int = 18):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def stamp_experimental(rgb: np.ndarray) -> np.ndarray:
    image = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(image)
    font = _font(18)
    text = EXPERIMENT_LABEL
    pad = 8
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rectangle((0, 0, tw + pad * 2, th + pad * 2), fill=(15, 23, 42))
    draw.text((pad, pad), text, fill=(250, 204, 21), font=font)
    return np.asarray(image)


def build_dark_overlay(
    original_rgb: np.ndarray,
    class_mask: np.ndarray,
    opacity: float = V4_OVERLAY_OPACITY,
) -> np.ndarray:
    overlay = original_rgb.astype(np.float32).copy()
    alpha = float(np.clip(opacity, 0.0, 1.0))
    for class_id, color in (
        (CLASS_SCALP, V4_OVERLAY_SCALP_RGB),
        (CLASS_HAIR, V4_OVERLAY_HAIR_RGB),
    ):
        region = class_mask == class_id
        if not np.any(region):
            continue
        color_arr = np.array(color, dtype=np.float32)
        overlay[region] = overlay[region] * (1.0 - alpha) + color_arr * alpha
    return np.clip(overlay, 0, 255).astype(np.uint8)


def colorize_mask(binary: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    rgb = np.zeros((*binary.shape, 3), dtype=np.uint8)
    rgb[binary > 0] = np.array(color, dtype=np.uint8)
    return rgb


def resolve_v4_checkpoint(path: Path) -> Path:
    if path.name in FORBIDDEN or path.name != "v4_best.pt":
        raise ModelUnavailableError(
            f"Refusing checkpoint {path.name}. Region V4 requires v4_best.pt."
        )
    if not path.is_file():
        raise ModelUnavailableError(f"Region V4 checkpoint not found: {path}")
    return path


def v4_summary(result, checkpoint: Path, image_path: Path, conversion: dict | None = None) -> dict:
    payload = {
        "label": EXPERIMENT_LABEL,
        "checkpoint": str(checkpoint).replace("\\", "/"),
        "checkpoint_name": checkpoint.name,
        "image": str(image_path).replace("\\", "/"),
        "original_width": result.original_width,
        "original_height": result.original_height,
        "predicted_scalp_pixel_count": result.scalp_pixel_count,
        "predicted_scalp_percentage": result.scalp_pixel_percentage,
        "predicted_hair_pixel_count": result.hair_pixel_count,
        "predicted_hair_percentage": result.hair_pixel_percentage,
        "inference_time": round(result.inference_time, 4),
        "inference_resolution": result.inference_resolution,
        "note": (
            "REGION V4 — EXPERIMENTAL. Detected pixel coverage is an image-pixel "
            "measurement only. Not a diagnosis. Not connected to Django production."
        ),
    }
    if conversion:
        payload["input_normalization"] = conversion
    return payload


def save_v4_outputs(
    result,
    out_dir: Path,
    checkpoint: Path,
    image_path: Path,
    conversion: dict | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "original": out_dir / "01_original.jpg",
        "scalp_mask": out_dir / "02_scalp_mask.png",
        "hair_mask": out_dir / "03_hair_mask.png",
        "overlay": out_dir / "04_overlay.jpg",
        "summary": out_dir / "summary.json",
    }
    if conversion and conversion.get("converted"):
        paths["converted_input"] = Path(conversion["normalized_path"])
    Image.fromarray(result.original).save(paths["original"], quality=95)
    Image.fromarray(colorize_mask(result.scalp_mask, SCALP_COLOR_RGB)).save(paths["scalp_mask"])
    Image.fromarray(colorize_mask(result.hair_mask, HAIR_COLOR_RGB)).save(paths["hair_mask"])
    dark_overlay = build_dark_overlay(result.original, result.class_mask)
    stamped = stamp_experimental(dark_overlay)
    save_rgb_jpeg(paths["overlay"], stamped)
    (out_dir / "LABEL.txt").write_text(EXPERIMENT_LABEL + "\n", encoding="utf-8")
    paths["summary"].write_text(
        json.dumps(v4_summary(result, checkpoint, image_path, conversion), indent=2),
        encoding="utf-8",
    )
    return paths


def main() -> None:
    args = parse_args()
    if not args.image.is_file():
        raise SystemExit(f"Image not found: {args.image}")
    checkpoint = resolve_v4_checkpoint(args.checkpoint)
    out_dir = args.output_dir or (V4_OUT_ROOT / args.image.stem)
    image_path, conversion = normalize_input_image(
        args.image,
        convert_format=args.convert_format,
        dest_dir=out_dir,
    )
    if conversion["converted"]:
        print(
            f"Converted {args.image.suffix or '(no extension)'} -> "
            f".{conversion['convert_format']}: {conversion['normalized_path']}",
            flush=True,
        )
    result = run_inference(image_path, checkpoint_path=checkpoint, size=args.size)
    paths = save_v4_outputs(result, out_dir, checkpoint, args.image, conversion)
    print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))


if __name__ == "__main__":
    main()
