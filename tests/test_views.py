from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client
from PIL import Image

from analysis.services import UploadError, validate_image_upload
from ml.constants import CLASS_HAIR, CLASS_SCALP
from ml.inference import InferenceResult


@pytest.fixture
def jpeg_bytes(rgb_image: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_image, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@pytest.fixture
def fake_result(rgb_image: np.ndarray, class_mask: np.ndarray) -> InferenceResult:
    scalp = (class_mask == CLASS_SCALP).astype(np.uint8) * 255
    hair = (class_mask == CLASS_HAIR).astype(np.uint8) * 255
    return InferenceResult(
        original_width=rgb_image.shape[1],
        original_height=rgb_image.shape[0],
        inference_resolution=768,
        scalp_pixel_count=int(np.count_nonzero(class_mask == CLASS_SCALP)),
        scalp_pixel_percentage=10.0,
        hair_pixel_count=int(np.count_nonzero(class_mask == CLASS_HAIR)),
        hair_pixel_percentage=20.0,
        inference_time=0.12,
        class_mask=class_mask,
        scalp_mask=scalp,
        hair_mask=hair,
        overlay=rgb_image,
        original=rgb_image,
    )


@pytest.mark.django_db
def test_upload_page_contains_camera_and_upload():
    client = Client()
    response = client.get("/analysis/")
    assert response.status_code == 200
    content = response.content.decode()
    assert "Scalp & Hair Analysis" in content
    assert "Upload Image" in content
    assert "Use Camera" in content
    assert "Analyze" in content


@pytest.mark.django_db
def test_legacy_analyze_route_removed():
    client = Client()
    assert client.post("/api/analyze/").status_code == 404
    assert client.post("/api/v1/analyze/").status_code == 404


@pytest.mark.django_db
def test_v4_analyze_with_mock(tmp_path, jpeg_bytes, fake_result, settings):
    settings.MEDIA_ROOT = tmp_path / "media"
    settings.MEDIA_ROOT.mkdir()
    client = Client()
    uploaded = SimpleUploadedFile("scalp.jpg", jpeg_bytes, content_type="image/jpeg")
    with (
        patch("analysis.v4_services.v4_checkpoint_path", return_value=Path("models/checkpoints/v4_best.pt")),
        patch("analysis.v4_services.run_inference", return_value=fake_result),
    ):
        response = client.post("/api/region/v4/analyze/", {"image": uploaded})
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["model"] == "region_v4"
    assert body["scalp_pixel_percentage"] == 10.0
    assert body["hair_pixel_percentage"] == 20.0
    assert "severity" not in body


def test_validate_image_upload_rejects_empty():
    uploaded = SimpleUploadedFile("empty.jpg", b"", content_type="image/jpeg")
    with pytest.raises(UploadError):
        validate_image_upload(uploaded)
