"""Isolated Region V2 inference.

    python -m training.region.v2_infer --image <IMAGE_PATH>

Uses models/checkpoints/v2_best.pt only.
Does not fall back to V1 or V3.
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

from ml.constants import HAIR_COLOR_RGB, INFERENCE_SIZE, SCALP_COLOR_RGB
from ml.inference import ModelUnavailableError, run_inference
from ml.postprocessing import save_rgb_jpeg

V2_CHECKPOINT = ROOT / "models" / "checkpoints" / "v2_best.pt"
V2_OUT_ROOT = ROOT / "outputs" / "inference" / "v2"
EXPERIMENT_LABEL = "REGION V2 — EXPERIMENTAL"
FORBIDDEN = {"best.pt", "final.pt", "v3_best.pt", "v3_final.pt"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Region V2 experimental scalp/hair inference."
    )
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=V2_CHECKPOINT)
    parser.add_argument("--size", type=int, default=INFERENCE_SIZE)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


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


def colorize_mask(binary: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    rgb = np.zeros((*binary.shape, 3), dtype=np.uint8)
    rgb[binary > 0] = np.array(color, dtype=np.uint8)
    return rgb


def resolve_v2_checkpoint(path: Path) -> Path:
    if path.name in FORBIDDEN or path.name != "v2_best.pt":
        raise ModelUnavailableError(
            f"Refusing checkpoint {path.name}. Region V2 requires v2_best.pt."
        )
    if not path.is_file():
        raise ModelUnavailableError(f"Region V2 checkpoint not found: {path}")
    return path


def v2_summary(result, checkpoint: Path, image_path: Path) -> dict:
    return {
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
            "REGION V2 — EXPERIMENTAL. Detected pixel coverage is an image-pixel "
            "measurement only. It is not a severity score, diagnosis, or medical assessment."
        ),
    }


def save_v2_outputs(result, output_dir: Path, checkpoint: Path, image_path: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    original = stamp_experimental(result.original)
    scalp_vis = colorize_mask(result.scalp_mask, SCALP_COLOR_RGB)
    hair_vis = colorize_mask(result.hair_mask, HAIR_COLOR_RGB)
    overlay = stamp_experimental(result.overlay)
    paths = {
        "original": output_dir / "01_original.jpg",
        "scalp_mask": output_dir / "02_scalp_mask.png",
        "hair_mask": output_dir / "03_hair_mask.png",
        "overlay": output_dir / "04_overlay.jpg",
        "summary": output_dir / "summary.json",
    }
    save_rgb_jpeg(paths["original"], original)
    Image.fromarray(scalp_vis, mode="RGB").save(paths["scalp_mask"], format="PNG")
    Image.fromarray(hair_vis, mode="RGB").save(paths["hair_mask"], format="PNG")
    save_rgb_jpeg(paths["overlay"], overlay)
    paths["summary"].write_text(
        json.dumps(v2_summary(result, checkpoint, image_path), indent=2),
        encoding="utf-8",
    )
    (output_dir / "LABEL.txt").write_text(EXPERIMENT_LABEL + "\n", encoding="utf-8")
    return paths


def main() -> None:
    args = parse_args()
    if not args.image.is_file():
        print(f"Image not found: {args.image}")
        raise SystemExit(1)
    try:
        checkpoint = resolve_v2_checkpoint(args.checkpoint)
    except ModelUnavailableError as exc:
        print(f"MODEL_UNAVAILABLE: {exc}")
        raise SystemExit(2)
    try:
        result = run_inference(args.image, checkpoint_path=checkpoint, size=args.size)
    except ModelUnavailableError as exc:
        print(f"MODEL_UNAVAILABLE: {exc}")
        raise SystemExit(2)
    out_dir = args.output_dir or (V2_OUT_ROOT / args.image.stem)
    paths = save_v2_outputs(result, out_dir, checkpoint, args.image)
    print(EXPERIMENT_LABEL)
    print(f"checkpoint: {checkpoint}")
    print(f"Wrote {out_dir}")
    for key, path in paths.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
