"""Run 3-class semantic segmentation and write independent mask files.

Does not produce medical diagnoses or severity scores.
Pixel coverage is an image measurement only.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from ml.constants import CLASS_HAIR, CLASS_SCALP, INFERENCE_SIZE
from ml.model import load_checkpoint
from ml.postprocessing import (
    build_overlay,
    class_mask_to_binary,
    coverage_stats,
    save_binary_png,
    save_class_mask_png,
    save_rgb_jpeg,
)
from ml.preprocessing import (
    image_to_tensor,
    letterbox_image,
    load_rgb_image,
    undo_letterbox_mask,
)


class ModelUnavailableError(RuntimeError):
    """Raised when no trained checkpoint exists."""


class InferenceError(RuntimeError):
    """Raised when inference fails after a valid image was accepted."""


@dataclass
class InferenceResult:
    original_width: int
    original_height: int
    inference_resolution: int
    scalp_pixel_count: int
    scalp_pixel_percentage: float
    hair_pixel_count: int
    hair_pixel_percentage: float
    inference_time: float
    class_mask: np.ndarray
    scalp_mask: np.ndarray
    hair_mask: np.ndarray
    overlay: np.ndarray
    original: np.ndarray

    def summary_dict(self) -> dict:
        return {
            "original_width": self.original_width,
            "original_height": self.original_height,
            "inference_resolution": self.inference_resolution,
            "scalp_pixel_count": self.scalp_pixel_count,
            "scalp_pixel_percentage": self.scalp_pixel_percentage,
            "hair_pixel_count": self.hair_pixel_count,
            "hair_pixel_percentage": self.hair_pixel_percentage,
            "inference_time": round(self.inference_time, 4),
            "note": (
                "Pixel coverage is an image-pixel measurement only. "
                "It is not a severity score, diagnosis, or medical assessment."
            ),
        }


_MODEL_CACHE: dict[str, torch.nn.Module] = {}


def resolve_checkpoint(explicit: str | Path | None = None) -> Path:
    """Resolve the active Region V4 checkpoint.

    Default and only production checkpoint is models/checkpoints/v4_best.pt.
    Never falls back to V1/V2/V3 production aliases.
    """
    if explicit:
        path = Path(explicit)
        if path.name in {
            "best.pt",
            "final.pt",
            "v2_best.pt",
            "v2_final.pt",
            "v3_best.pt",
            "v3_final.pt",
        }:
            # Explicit experimental CLIs may still pass v2_best / v4 paths;
            # production default resolution refuses obsolete/non-active names
            # only when they are requested as the *default* path. For explicit
            # paths, allow v2_* for isolated CLI tools, but refuse V1/V3.
            if path.name in {"best.pt", "final.pt", "v3_best.pt", "v3_final.pt"}:
                raise ModelUnavailableError(
                    f"Refusing to load obsolete checkpoint {path.name}. "
                    "Active model is models/checkpoints/v4_best.pt."
                )
        return path
    root = Path(__file__).resolve().parent.parent
    v4_best = root / "models" / "checkpoints" / "v4_best.pt"
    if v4_best.is_file():
        return v4_best
    raise ModelUnavailableError(
        "No trained checkpoint found at models/checkpoints/v4_best.pt."
    )


def get_model(checkpoint_path: str | Path | None = None, device: torch.device | None = None):
    path = resolve_checkpoint(checkpoint_path)
    key = str(path.resolve())
    if key not in _MODEL_CACHE:
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _MODEL_CACHE[key] = load_checkpoint(path, device=device, encoder_weights=None)
    return _MODEL_CACHE[key]


def predict_class_mask(
    model: torch.nn.Module,
    image_rgb: np.ndarray,
    size: int = INFERENCE_SIZE,
) -> tuple[np.ndarray, float]:
    device = next(model.parameters()).device
    letterboxed, meta = letterbox_image(image_rgb, size=size)
    tensor = image_to_tensor(letterboxed).to(device)
    started = time.perf_counter()
    with torch.inference_mode():
        logits = model(tensor)
        pred = torch.argmax(logits, dim=1)[0].detach().cpu().numpy().astype(np.uint8)
    elapsed = time.perf_counter() - started
    restored = undo_letterbox_mask(pred, meta)
    return restored, elapsed


def run_inference(
    image_path: str | Path,
    checkpoint_path: str | Path | None = None,
    size: int = INFERENCE_SIZE,
    model: torch.nn.Module | None = None,
) -> InferenceResult:
    try:
        original = load_rgb_image(image_path)
    except Exception as exc:
        raise InferenceError(f"Could not read image: {image_path}") from exc

    if model is None:
        try:
            model = get_model(checkpoint_path)
        except (ModelUnavailableError, FileNotFoundError) as exc:
            raise ModelUnavailableError(str(exc)) from exc

    try:
        class_mask, elapsed = predict_class_mask(model, original, size=size)
    except Exception as exc:
        raise InferenceError(f"Inference failed: {exc}") from exc

    scalp_mask = class_mask_to_binary(class_mask, CLASS_SCALP)
    hair_mask = class_mask_to_binary(class_mask, CLASS_HAIR)
    stats = coverage_stats(class_mask)
    overlay = build_overlay(original, class_mask)
    return InferenceResult(
        original_width=int(original.shape[1]),
        original_height=int(original.shape[0]),
        inference_resolution=size,
        scalp_pixel_count=stats.scalp_pixel_count,
        scalp_pixel_percentage=stats.scalp_pixel_percentage,
        hair_pixel_count=stats.hair_pixel_count,
        hair_pixel_percentage=stats.hair_pixel_percentage,
        inference_time=elapsed,
        class_mask=class_mask,
        scalp_mask=scalp_mask,
        hair_mask=hair_mask,
        overlay=overlay,
        original=original,
    )


def save_inference_outputs(result: InferenceResult, output_dir: str | Path) -> dict[str, Path]:
    """Write the required inference artifacts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "original": out / "01_original.jpg",
        "class_mask": out / "02_class_mask.png",
        "scalp_mask": out / "03_scalp_mask.png",
        "hair_mask": out / "04_hair_mask.png",
        "overlay": out / "05_overlay.jpg",
        "summary": out / "summary.json",
    }
    save_rgb_jpeg(paths["original"], result.original)
    save_class_mask_png(paths["class_mask"], result.class_mask)
    save_binary_png(paths["scalp_mask"], result.scalp_mask)
    save_binary_png(paths["hair_mask"], result.hair_mask)
    save_rgb_jpeg(paths["overlay"], result.overlay)
    paths["summary"].write_text(
        json.dumps(result.summary_dict(), indent=2),
        encoding="utf-8",
    )
    return paths
