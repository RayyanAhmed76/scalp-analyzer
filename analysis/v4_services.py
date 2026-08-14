"""Region V4 production inference helpers for Django.

Always loads models/checkpoints/v4_best.pt.
Never falls back to V1 / V2 / V3.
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
from ml.inference import InferenceError, ModelUnavailableError, run_inference

V4_LABEL = "REGION V4 — EXPERIMENTAL"
FORBIDDEN_CHECKPOINT_NAMES = {
    "best.pt",
    "final.pt",
    "v2_best.pt",
    "v2_final.pt",
    "v3_best.pt",
    "v3_final.pt",
}
NATIVE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

# Dark high-contrast overlay colors for the web viewer (matches V4 CLI).
V4_SCALP_RGB = (0, 45, 20)
V4_HAIR_RGB = (60, 0, 75)


class V4TimeoutError(InferenceError):
    """Inference exceeded the allowed time."""


def v4_checkpoint_path() -> Path:
    path = Path(
        getattr(
            settings,
            "CHECKPOINT_V4_BEST",
            settings.BASE_DIR / "models" / "checkpoints" / "v4_best.pt",
        )
    )
    if path.name != "v4_best.pt" or path.name in FORBIDDEN_CHECKPOINT_NAMES:
        raise ModelUnavailableError("Region V4 must use models/checkpoints/v4_best.pt.")
    if not path.is_file():
        raise ModelUnavailableError(f"Region V4 checkpoint not found: {path}")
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


def _materialize_upload(uploaded: UploadedFile) -> tuple[Path, bool, list[Path]]:
    """Write upload to a temp file; convert non-native formats to PNG.

    Returns (path_for_inference, converted, all_temp_paths_to_delete).
    """
    suffix = Path(getattr(uploaded, "name", "") or "upload.jpg").suffix.lower() or ".jpg"
    uploaded.seek(0)
    raw = uploaded.read()
    if not raw:
        raise UploadError({"image": "Empty upload."})

    temps: list[Path] = []
    tmp = tempfile.NamedTemporaryFile(
        suffix=suffix if suffix in NATIVE_SUFFIXES else ".bin",
        delete=False,
    )
    try:
        tmp.write(raw)
        tmp.close()
        src = Path(tmp.name)
        temps.append(src)
        if suffix in NATIVE_SUFFIXES:
            return src, False, temps

        try:
            with Image.open(src) as img:
                img.load()
                rgb = img.convert("RGB")
        except Exception as exc:  # noqa: BLE001
            raise UploadError(
                {"image": f"Unsupported or unreadable image format ({suffix})."}
            ) from exc

        converted = Path(tempfile.NamedTemporaryFile(suffix=".png", delete=False).name)
        temps.append(converted)
        rgb.save(converted, format="PNG")
        return converted, True, temps
    except Exception:
        for path in temps:
            path.unlink(missing_ok=True)
        raise


def run_v4_inference_on_path(image_path: Path):
    checkpoint = v4_checkpoint_path()
    timeout = float(getattr(settings, "V4_INFERENCE_TIMEOUT_SECONDS", 180))
    size = int(getattr(settings, "INFERENCE_SIZE", 768))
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
            raise V4TimeoutError("Region V4 inference timed out.") from exc
    assert_mask_alignment(result.original, result.scalp_mask, result.hair_mask)
    return result, checkpoint


def analyze_v4_upload(uploaded: UploadedFile) -> dict:
    """Ephemeral V4 inference: never persists user uploads to media/data/outputs."""
    validate_image_upload(uploaded)
    temps: list[Path] = []
    converted = False
    try:
        image_path, converted, temps = _materialize_upload(uploaded)
        result, checkpoint = run_v4_inference_on_path(image_path)
    finally:
        for path in temps:
            path.unlink(missing_ok=True)

    return {
        "success": True,
        "model": "region_v4",
        "experimental": True,
        "label": V4_LABEL,
        "checkpoint": "models/checkpoints/v4_best.pt",
        "checkpoint_name": checkpoint.name,
        "input_converted_to_png": converted,
        "persisted_upload": False,
        "image": _jpeg_data_url(result.original),
        "class_mask": _png_data_url(result.class_mask),
        "scalp_mask": _png_data_url(_rgba_layer(result.scalp_mask, V4_SCALP_RGB)),
        "hair_mask": _png_data_url(_rgba_layer(result.hair_mask, V4_HAIR_RGB)),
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
