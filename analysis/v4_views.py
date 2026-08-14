"""Region V4 frontend and analyze API (active production path)."""

from __future__ import annotations

from pathlib import Path

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_GET, require_http_methods

from analysis.services import UploadError
from analysis.v4_services import V4TimeoutError, analyze_v4_upload
from ml.inference import InferenceError, ModelUnavailableError

FRONTEND_ASSETS = ("css/style.css", "css/v2.css", "js/v2_analysis.js")


def _error(code: str, message: str, status: int) -> JsonResponse:
    return JsonResponse(
        {"success": False, "error": code, "message": message, "experimental": True, "model": "region_v4"},
        status=status,
    )


def _upload_error_response(exc: UploadError) -> JsonResponse:
    message = "; ".join(
        msg if isinstance(msg, str) else str(msg)
        for msgs in exc.message_dict.values()
        for msg in (msgs if isinstance(msgs, list) else [msgs])
    )
    code = "invalid_image"
    lowered = message.lower()
    if "no image" in lowered:
        code = "missing_image"
    elif "maximum upload size" in lowered or "pixel count" in lowered or "too large" in lowered:
        code = "oversized_image"
    elif "unsupported" in lowered:
        code = "unsupported_format"
    elif "empty" in lowered:
        code = "invalid_image"
    elif "readable" in lowered or "not an image" in lowered:
        code = "corrupted_image"
    return _error(code, message, 400)


def asset_version() -> str:
    """Newest frontend asset mtime, so browsers refetch edited CSS/JS."""
    root = Path(settings.STATICFILES_DIRS[0])
    stamps = [
        int((root / relative).stat().st_mtime)
        for relative in FRONTEND_ASSETS
        if (root / relative).is_file()
    ]
    return str(max(stamps)) if stamps else "0"


@require_GET
@ensure_csrf_cookie
def analysis_page(request):
    active = getattr(settings, "ACTIVE_REGION_MODEL", "v4")
    analyze_api_url = "/api/region/v4/analyze/" if active != "v2" else "/api/region/v2/analyze/"
    return render(
        request,
        "analysis/v2.html",
        {
            "asset_version": asset_version(),
            "analyze_api_url": analyze_api_url,
            "active_region_model": active if active in {"v2", "v4"} else "v4",
        },
    )


@require_http_methods(["POST"])
def v4_analyze_api(request):
    uploaded = request.FILES.get("image")
    if uploaded is None:
        return _error("missing_image", "No image was provided.", 400)
    try:
        payload = analyze_v4_upload(uploaded)
    except UploadError as exc:
        return _upload_error_response(exc)
    except ModelUnavailableError:
        return _error("model_unavailable", "Region V4 model is unavailable.", 503)
    except V4TimeoutError:
        return _error("timeout", "Analysis timed out. Try a smaller image.", 504)
    except InferenceError:
        return _error("inference_failure", "Region V4 could not analyze this image.", 500)
    except Exception:
        return _error("inference_failure", "Region V4 could not analyze this image.", 500)
    return JsonResponse(payload, status=200)
