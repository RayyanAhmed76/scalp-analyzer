"""Upload validation and analysis orchestration.

Never trusts the uploaded filename. Mask arrays are stored as files, not
in the database.
"""

from __future__ import annotations

import io
import uuid
from pathlib import Path

from django.conf import settings
from django.core.exceptions import ValidationError
from django.core.files.base import ContentFile
from django.core.files.uploadedfile import UploadedFile
from PIL import Image, ImageFile, UnidentifiedImageError

from analysis.models import Analysis, AnalysisStatus
from ml.inference import (
    InferenceError,
    ModelUnavailableError,
    run_inference,
    save_inference_outputs,
)
from ml.postprocessing import save_binary_png, save_rgb_jpeg

ImageFile.LOAD_TRUNCATED_IMAGES = False
Image.MAX_IMAGE_PIXELS = getattr(settings, "MAX_IMAGE_PIXELS", 16_000_000)

SAFE_EXTENSIONS = getattr(
    settings,
    "ALLOWED_IMAGE_EXTENSIONS",
    {".jpg", ".jpeg", ".png", ".webp", ".bmp"},
)
SAFE_MIMES = getattr(
    settings,
    "ALLOWED_IMAGE_MIMES",
    {"image/jpeg", "image/jpg", "image/png", "image/webp", "image/bmp"},
)


class UploadError(ValidationError):
    """Raised when an upload fails validation."""


def _guess_extension(filename: str | None) -> str:
    raw = Path(filename or "").suffix.lower()
    if raw == ".jpeg":
        return ".jpg"
    return raw


def validate_image_upload(uploaded: UploadedFile) -> None:
    """Validate MIME, extension, size, and Pillow readability."""
    if uploaded is None:
        raise UploadError({"image": "No image was provided."})

    max_bytes = getattr(settings, "MAX_UPLOAD_BYTES", 10 * 1024 * 1024)
    size = getattr(uploaded, "size", None)
    if size is None:
        raise UploadError({"image": "Could not determine file size."})
    if size <= 0:
        raise UploadError({"image": "The uploaded file is empty."})
    if size > max_bytes:
        raise UploadError(
            {
                "image": (
                    f"Image exceeds the maximum upload size of "
                    f"{max_bytes // (1024 * 1024)} MB."
                )
            }
        )

    extension = _guess_extension(getattr(uploaded, "name", ""))
    if extension not in SAFE_EXTENSIONS:
        raise UploadError(
            {
                "image": (
                    "Unsupported image format. Use JPEG, PNG, WebP, or BMP."
                )
            }
        )

    content_type = (getattr(uploaded, "content_type", "") or "").lower()
    if content_type and content_type not in SAFE_MIMES and content_type != "application/octet-stream":
        raise UploadError({"image": f"Unsupported MIME type: {content_type}."})

    try:
        uploaded.seek(0)
        with Image.open(uploaded) as img:
            img.verify()
        uploaded.seek(0)
        with Image.open(uploaded) as img:
            img.load()
            width, height = img.size
    except UnidentifiedImageError as exc:
        raise UploadError({"image": "File is not a readable image."}) from exc
    except Image.DecompressionBombError as exc:
        raise UploadError({"image": "Image pixel count exceeds the allowed maximum."}) from exc
    except Exception as exc:
        raise UploadError({"image": "File is not a readable image."}) from exc
    finally:
        try:
            uploaded.seek(0)
        except Exception:
            pass

    if width < 16 or height < 16:
        raise UploadError({"image": "Image is too small to analyze."})

    max_pixels = getattr(settings, "MAX_IMAGE_PIXELS", 16_000_000)
    if width * height > max_pixels:
        raise UploadError({"image": "Image pixel count exceeds the allowed maximum."})


def _safe_original_name(uploaded: UploadedFile) -> str:
    ext = _guess_extension(getattr(uploaded, "name", "")) or ".jpg"
    if ext not in SAFE_EXTENSIONS:
        ext = ".jpg"
    return f"original{ext}"


def create_analysis_from_upload(uploaded: UploadedFile) -> Analysis:
    validate_image_upload(uploaded)
    analysis = Analysis(status=AnalysisStatus.PENDING)
    analysis.image.save(_safe_original_name(uploaded), uploaded, save=True)
    return analysis


def _attach_mask_files(analysis: Analysis, result) -> None:
    scalp_buf = io.BytesIO()
    hair_buf = io.BytesIO()
    overlay_buf = io.BytesIO()
    save_binary_png(scalp_buf, result.scalp_mask)
    save_binary_png(hair_buf, result.hair_mask)
    save_rgb_jpeg(overlay_buf, result.overlay)
    analysis.scalp_mask.save("scalp_mask.png", ContentFile(scalp_buf.getvalue()), save=False)
    analysis.hair_mask.save("hair_mask.png", ContentFile(hair_buf.getvalue()), save=False)
    analysis.overlay.save("overlay.jpg", ContentFile(overlay_buf.getvalue()), save=False)


def run_analysis(analysis: Analysis, checkpoint_path: str | None = None) -> Analysis:
    """Run segmentation and store independent scalp/hair mask files.

    Always uses Region V2 (v2_best.pt) unless an explicit non-V1/V3 path is given.
    """
    analysis.status = AnalysisStatus.PROCESSING
    analysis.error_message = ""
    analysis.save(update_fields=["status", "error_message"])

    if checkpoint_path is None:
        checkpoint_path = str(
            getattr(settings, "CHECKPOINT_V2_BEST", settings.BASE_DIR / "models" / "checkpoints" / "v2_best.pt")
        )

    try:
        result = run_inference(analysis.image.path, checkpoint_path=checkpoint_path)
    except ModelUnavailableError as exc:
        analysis.status = AnalysisStatus.FAILED
        analysis.error_message = str(exc)
        analysis.save(update_fields=["status", "error_message"])
        raise
    except InferenceError as exc:
        analysis.status = AnalysisStatus.FAILED
        analysis.error_message = str(exc)
        analysis.save(update_fields=["status", "error_message"])
        raise
    except Exception as exc:
        analysis.status = AnalysisStatus.FAILED
        analysis.error_message = f"Inference failed: {exc}"
        analysis.save(update_fields=["status", "error_message"])
        raise InferenceError(str(exc)) from exc

    analysis.inference_time = result.inference_time
    analysis.original_width = result.original_width
    analysis.original_height = result.original_height
    analysis.scalp_pixel_count = result.scalp_pixel_count
    analysis.hair_pixel_count = result.hair_pixel_count
    analysis.scalp_pixel_coverage = result.scalp_pixel_percentage
    analysis.hair_pixel_coverage = result.hair_pixel_percentage
    _attach_mask_files(analysis, result)
    analysis.status = AnalysisStatus.COMPLETED
    analysis.save()

    # Also write the CLI-style artifact folder for auditability.
    out_dir = Path(settings.BASE_DIR) / "outputs" / "inference" / str(analysis.id)
    save_inference_outputs(result, out_dir)
    return analysis


def analyze_upload(uploaded: UploadedFile, checkpoint_path: str | None = None) -> Analysis:
    analysis = create_analysis_from_upload(uploaded)
    return run_analysis(analysis, checkpoint_path=checkpoint_path)


def unused_uuid() -> uuid.UUID:
    return uuid.uuid4()
