"""Isolated Region V2 inference helpers.

Always loads models/checkpoints/v2_best.pt.
Never falls back to V1 or V3.
"""

from __future__ import annotations

import base64
import io
import tempfile
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from pathlib import Path

import numpy as np
from django.conf import settings
from django.core.files.uploadedfile import UploadedFile
from PIL import Image

from analysis.services import UploadError, validate_image_upload
from ml.constants import HAIR_COLOR_RGB, SCALP_COLOR_RGB
from ml.inference import InferenceError, ModelUnavailableError, run_inference

V2_LABEL = "REGION V2 — EXPERIMENTAL"
FORBIDDEN_CHECKPOINT_NAMES = {"best.pt", "final.pt", "v3_best.pt", "v3_final.pt"}


class V2TimeoutError(InferenceError):
    """Inference exceeded the allowed time."""


def v2_checkpoint_path() -> Path:
    path = Path(
        getattr(
            settings,
            "CHECKPOINT_V2_BEST",
            settings.BASE_DIR / "models" / "checkpoints" / "v2_best.pt",
        )
    )
    if path.name != "v2_best.pt" or path.name in FORBIDDEN_CHECKPOINT_NAMES:
        raise ModelUnavailableError("Region V2 must use models/checkpoints/v2_best.pt.")
    if not path.is_file():
        raise ModelUnavailableError(f"Region V2 checkpoint not found: {path}")
    return path


def _rgba_layer(binary: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    rgba = np.zeros((*binary.shape, 4), dtype=np.uint8)
    region = binary > 0
    rgba[region, 0] = color[0]
    rgba[region, 1] = color[1]
    rgba[region, 2] = color[2]
    rgba[region, 3] = 255
    return rgba


def _png_data_url(array: np.ndarray) -> str:
    buf = io.BytesIO()
    if array.ndim == 2:
        Image.fromarray(array, mode="L").save(buf, format="PNG")
    elif array.shape[-1] == 4:
        Image.fromarray(array, mode="RGBA").save(buf, format="PNG")
    else:
        Image.fromarray(array, mode="RGB").save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _jpeg_data_url(array: np.ndarray, quality: int = 92) -> str:
    buf = io.BytesIO()
    Image.fromarray(array, mode="RGB").save(buf, format="JPEG", quality=quality)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def assert_mask_alignment(original: np.ndarray, scalp: np.ndarray, hair: np.ndarray) -> None:
    oh, ow = original.shape[:2]
    if scalp.shape[:2] != (oh, ow) or hair.shape[:2] != (oh, ow):
        raise InferenceError(
            f"Mask dimensions must match the original image "
            f"{ow}x{oh}; got scalp={scalp.shape[1]}x{scalp.shape[0]} "
            f"hair={hair.shape[1]}x{hair.shape[0]}."
        )


def run_v2_inference_on_path(image_path: Path):
    checkpoint = v2_checkpoint_path()
    timeout = float(getattr(settings, "V2_INFERENCE_TIMEOUT_SECONDS", 120))
    size = int(getattr(settings, "V2_INFERENCE_SIZE", 512))
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            run_inference,
            image_path,
            checkpoint_path=checkpoint,
            size=size,
        )
        try:
            result = future.result(timeout=timeout)
        except FuturesTimeout as exc:
            raise V2TimeoutError("Region V2 inference timed out.") from exc
    assert_mask_alignment(result.original, result.scalp_mask, result.hair_mask)
    return result, checkpoint


def analyze_v2_upload(uploaded: UploadedFile) -> dict:
    """Ephemeral V2 backup inference: never persists user uploads."""
    validate_image_upload(uploaded)
    suffix = Path(getattr(uploaded, "name", "") or "upload.jpg").suffix.lower() or ".jpg"
    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise UploadError({"image": "Unsupported image format. Use JPEG, PNG, or WebP."})
    uploaded.seek(0)
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp_path = Path(tmp.name)
    try:
        tmp.write(uploaded.read())
        tmp.close()
        result, checkpoint = run_v2_inference_on_path(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    return {
        "success": True,
        "model": "region_v2",
        "experimental": True,
        "label": V2_LABEL,
        "checkpoint": "models/checkpoints/v2_best.pt",
        "checkpoint_name": checkpoint.name,
        "persisted_upload": False,
        "image": _jpeg_data_url(result.original),
        "class_mask": _png_data_url(result.class_mask),
        "scalp_mask": _png_data_url(_rgba_layer(result.scalp_mask, SCALP_COLOR_RGB)),
        "hair_mask": _png_data_url(_rgba_layer(result.hair_mask, HAIR_COLOR_RGB)),
        "original_width": result.original_width,
        "original_height": result.original_height,
        "scalp_pixel_count": result.scalp_pixel_count,
        "hair_pixel_count": result.hair_pixel_count,
        "scalp_pixel_percentage": result.scalp_pixel_percentage,
        "hair_pixel_percentage": result.hair_pixel_percentage,
        "inference_time": round(float(result.inference_time), 4),
        "note": (
            "Detected pixel coverage. Experimental computer-vision output. "
            "Not a diagnosis and not medically validated."
        ),
    }
