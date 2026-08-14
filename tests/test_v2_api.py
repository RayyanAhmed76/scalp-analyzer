from __future__ import annotations

import base64
import hashlib
import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client
from PIL import Image

from analysis.v4_services import assert_mask_alignment, v4_checkpoint_path
from analysis.v4_views import asset_version
from ml.constants import CLASS_HAIR, CLASS_SCALP
from ml.inference import InferenceResult, ModelUnavailableError, resolve_checkpoint

V4_BEST = Path("models/checkpoints/v4_best.pt")
V2_SHA = "4702023eca7e9e9aafbdaf82dc334815e4c8a4139454c897ed0dae43c2757f35"
ROOT = Path(__file__).resolve().parents[1]


def _jpeg_bytes(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(array, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _decode_png(data_url: str) -> np.ndarray:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return np.asarray(Image.open(io.BytesIO(raw)))


@pytest.fixture
def jpeg_bytes(rgb_image: np.ndarray) -> bytes:
    return _jpeg_bytes(rgb_image)


@pytest.fixture
def fake_v4_result(rgb_image: np.ndarray, class_mask: np.ndarray) -> InferenceResult:
    scalp = (class_mask == CLASS_SCALP).astype(np.uint8) * 255
    hair = (class_mask == CLASS_HAIR).astype(np.uint8) * 255
    return InferenceResult(
        original_width=rgb_image.shape[1],
        original_height=rgb_image.shape[0],
        inference_resolution=768,
        scalp_pixel_count=int(np.count_nonzero(class_mask == CLASS_SCALP)),
        scalp_pixel_percentage=10.5,
        hair_pixel_count=int(np.count_nonzero(class_mask == CLASS_HAIR)),
        hair_pixel_percentage=20.25,
        inference_time=0.21,
        class_mask=class_mask,
        scalp_mask=scalp,
        hair_mask=hair,
        overlay=rgb_image,
        original=rgb_image,
    )


@pytest.mark.django_db
def test_analysis_page_loads_simple_ui():
    client = Client()
    response = client.get("/analysis/")
    assert response.status_code == 200
    html = response.content.decode()
    assert "Scalp & Hair Analysis" in html
    assert "Upload Image" in html
    assert "Use Camera" in html
    assert "Analyze" in html
    assert "Analyzing scalp..." in html
    assert 'id="toggle-scalp"' in html
    assert 'id="toggle-hair"' in html
    assert 'id="opacity-slider"' in html
    assert 'id="btn-reset-layers"' in html
    assert 'id="btn-clear-overlays"' in html
    assert 'id="btn-another"' in html
    assert "New Image" in html
    assert "Detected pixel coverage" in html
    assert "Experimental computer-vision output. Not a diagnosis and not medically validated." in html
    assert "Edit / Correct Mask" not in html
    assert "Hard examples" not in html
    js = Path("static/js/v2_analysis.js").read_text(encoding="utf-8")
    assert "SCALP_ANALYSIS_API" in js or "ANALYZE_API" in js
    assert "getUserMedia" in js
    assert "correct/start" not in js
    assert 'window.SCALP_ANALYSIS_API = "/api/region/v4/analyze/"' in html
    assert 'window.SCALP_ACTIVE_MODEL = "v4"' in html


@pytest.mark.django_db
def test_home_redirects_to_analysis():
    client = Client()
    response = client.get("/")
    assert response.status_code in {301, 302}
    assert response.url.rstrip("/").endswith("analysis")


@pytest.mark.django_db
def test_correction_routes_removed_but_v2_backup_api_remains():
    client = Client()
    assert client.get("/analysis/hard-examples/").status_code == 404
    assert client.post("/api/region/v2/correct/start/", data="{}", content_type="application/json").status_code == 404
    assert client.get("/annotate/").status_code == 404
    # V2 backup endpoint remains registered for rollback.
    assert client.post("/api/region/v2/analyze/").status_code == 400


@pytest.mark.django_db
def test_v4_missing_image_returns_400():
    client = Client()
    response = client.post("/api/region/v4/analyze/")
    assert response.status_code == 400
    assert response.json()["error"] == "missing_image"


@pytest.mark.django_db
def test_v4_invalid_image_rejected():
    client = Client()
    bogus = SimpleUploadedFile("notes.txt", b"not an image", content_type="text/plain")
    response = client.post("/api/region/v4/analyze/", {"image": bogus})
    assert response.status_code == 400
    assert response.json()["error"] in {"invalid_image", "unsupported_format", "corrupted_image"}


@pytest.mark.django_db
def test_v4_oversized_image_rejected(settings, jpeg_bytes):
    settings.MAX_UPLOAD_BYTES = 100
    client = Client()
    uploaded = SimpleUploadedFile("big.jpg", jpeg_bytes, content_type="image/jpeg")
    response = client.post("/api/region/v4/analyze/", {"image": uploaded})
    assert response.status_code == 400
    assert response.json()["error"] == "oversized_image"


@pytest.mark.django_db
def test_v4_analyze_returns_aligned_masks(jpeg_bytes, fake_v4_result):
    client = Client()
    uploaded = SimpleUploadedFile("scalp.jpg", jpeg_bytes, content_type="image/jpeg")
    with (
        patch("analysis.v4_services.v4_checkpoint_path", return_value=V4_BEST),
        patch("analysis.v4_services.run_inference", return_value=fake_v4_result) as mocked,
    ):
        response = client.post("/api/region/v4/analyze/", {"image": uploaded})
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["model"] == "region_v4"
    assert body["checkpoint_name"] == "v4_best.pt"
    assert "scalp_mask" in body and body["scalp_mask"].startswith("data:image/png")
    assert "hair_mask" in body and body["hair_mask"].startswith("data:image/png")
    assert body["scalp_pixel_percentage"] == 10.5
    assert body["hair_pixel_percentage"] == 20.25
    assert body["persisted_upload"] is False
    assert Path(mocked.call_args.kwargs["checkpoint_path"]).name == "v4_best.pt"
    assert mocked.call_args.kwargs["size"] == 768
    original = np.asarray(Image.open(io.BytesIO(base64.b64decode(body["image"].split(",", 1)[1]))))
    scalp = _decode_png(body["scalp_mask"])
    hair = _decode_png(body["hair_mask"])
    assert scalp.shape[0] == original.shape[0] and scalp.shape[1] == original.shape[1]
    assert hair.shape[0] == original.shape[0] and hair.shape[1] == original.shape[1]


def test_v4_checkpoint_path_rejects_v1_v2_v3(settings, tmp_path):
    settings.CHECKPOINT_V4_BEST = tmp_path / "v2_best.pt"
    (tmp_path / "v2_best.pt").write_bytes(b"x")
    with pytest.raises(ModelUnavailableError):
        v4_checkpoint_path()
    settings.CHECKPOINT_V4_BEST = tmp_path / "v3_best.pt"
    (tmp_path / "v3_best.pt").write_bytes(b"x")
    with pytest.raises(ModelUnavailableError):
        v4_checkpoint_path()


def test_resolve_checkpoint_defaults_to_v4_best():
    path = resolve_checkpoint()
    assert path.name == "v4_best.pt"
    with pytest.raises(ModelUnavailableError):
        resolve_checkpoint(ROOT / "models" / "checkpoints" / "best.pt")
    with pytest.raises(ModelUnavailableError):
        resolve_checkpoint(ROOT / "models" / "checkpoints" / "v3_best.pt")


def test_mask_alignment_rejects_mismatch(rgb_image):
    scalp = np.zeros((10, 10), dtype=np.uint8)
    hair = np.zeros(rgb_image.shape[:2], dtype=np.uint8)
    with pytest.raises(Exception, match="Mask dimensions"):
        assert_mask_alignment(rgb_image, scalp, hair)


def test_v2_checkpoint_sha_still_preserved():
    path = Path("models/checkpoints/v2_best.pt")
    assert path.is_file()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == V2_SHA


def test_v4_checkpoint_present():
    assert V4_BEST.is_file()
    assert not (Path("models/checkpoints") / "v3_best.pt").exists()


def test_hidden_attribute_is_not_overridden_by_css():
    css = Path("static/css/style.css").read_text(encoding="utf-8")
    assert "[hidden] { display: none !important; }" in css


@pytest.mark.django_db
def test_loading_state_starts_hidden():
    client = Client()
    html = client.get("/analysis/").content.decode()
    assert '<div id="loading-state" class="loading-state" hidden style="display: none">' in html
    assert '<section id="result-section" class="v2-result" hidden>' in html


@pytest.mark.django_db
def test_static_assets_are_cache_busted():
    client = Client()
    html = client.get("/analysis/").content.decode()
    version = asset_version()
    assert version != "0"
    for asset in ("css/style.css", "css/v2.css", "js/v2_analysis.js"):
        assert f"/static/{asset}?v={version}" in html


def test_frontend_js_has_layer_controls():
    js = Path("static/js/v2_analysis.js").read_text(encoding="utf-8")
    assert "toggle-scalp" in js
    assert "toggle-hair" in js
    assert "opacity-slider" in js
    assert "btn-reset-layers" in js
    assert "btn-clear-overlays" in js
    assert "btn-another" in js
    assert "ANALYZE_API" in js


@pytest.mark.django_db
def test_v4_temp_upload_deleted_and_not_persisted(jpeg_bytes, fake_v4_result, tmp_path):
    client = Client()
    uploaded = SimpleUploadedFile("scalp.jpg", jpeg_bytes, content_type="image/jpeg")
    created: list[Path] = []

    real_named = __import__("tempfile").NamedTemporaryFile

    def tracking_named(*args, **kwargs):
        kwargs["delete"] = False
        handle = real_named(*args, **kwargs)
        created.append(Path(handle.name))
        return handle

    with (
        patch("analysis.v4_services.tempfile.NamedTemporaryFile", side_effect=tracking_named),
        patch("analysis.v4_services.v4_checkpoint_path", return_value=V4_BEST),
        patch("analysis.v4_services.run_inference", return_value=fake_v4_result),
    ):
        response = client.post("/api/region/v4/analyze/", {"image": uploaded})
    assert response.status_code == 200
    assert response.json()["persisted_upload"] is False
    assert created, "expected at least one temp file to be created"
    for path in created:
        assert not path.exists(), f"temp upload was not deleted: {path}"
    # No permanent copy under media/data/outputs from this API.
    assert not list((ROOT / "media").glob("**/scalp.jpg")) if (ROOT / "media").exists() else True


@pytest.mark.django_db
def test_v2_backup_api_still_loads_v2_only(jpeg_bytes, fake_v4_result):
    """V2 endpoint remains intact and must not silently use V4."""
    fake_v2 = InferenceResult(
        original_width=fake_v4_result.original_width,
        original_height=fake_v4_result.original_height,
        inference_resolution=512,
        scalp_pixel_count=fake_v4_result.scalp_pixel_count,
        scalp_pixel_percentage=11.0,
        hair_pixel_count=fake_v4_result.hair_pixel_count,
        hair_pixel_percentage=22.0,
        inference_time=0.1,
        class_mask=fake_v4_result.class_mask,
        scalp_mask=fake_v4_result.scalp_mask,
        hair_mask=fake_v4_result.hair_mask,
        overlay=fake_v4_result.overlay,
        original=fake_v4_result.original,
    )
    client = Client()
    uploaded = SimpleUploadedFile("scalp.jpg", jpeg_bytes, content_type="image/jpeg")
    with (
        patch("analysis.v2_services.v2_checkpoint_path", return_value=Path("models/checkpoints/v2_best.pt")),
        patch("analysis.v2_services.run_inference", return_value=fake_v2) as mocked,
    ):
        response = client.post("/api/region/v2/analyze/", {"image": uploaded})
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "region_v2"
    assert body["checkpoint_name"] == "v2_best.pt"
    assert Path(mocked.call_args.kwargs["checkpoint_path"]).name == "v2_best.pt"


def test_active_region_model_default_is_v4(settings):
    assert settings.ACTIVE_REGION_MODEL == "v4"
    assert Path(settings.CHECKPOINT_V4_BEST).name == "v4_best.pt"
    assert Path(settings.CHECKPOINT_V2_BEST).name == "v2_best.pt"
    assert Path(settings.CHECKPOINT_V2_BEST).is_file()
