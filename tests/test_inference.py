from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ml.constants import CLASS_HAIR, CLASS_SCALP, NUM_CLASSES
from ml.inference import (
    ModelUnavailableError,
    run_inference,
    save_inference_outputs,
)
from ml.model import build_unet_resnet18
from ml.postprocessing import class_mask_to_binary, coverage_stats
from ml.preprocessing import letterbox_image, undo_letterbox_mask


def _tiny_model():
    model = build_unet_resnet18(encoder_weights=None)
    model.eval()
    return model


def test_inference_returns_independent_masks(tmp_image_path: Path):
    result = run_inference(tmp_image_path, model=_tiny_model(), size=64)
    assert result.class_mask.shape == (result.original_height, result.original_width)
    assert result.scalp_mask.shape == result.class_mask.shape
    assert result.hair_mask.shape == result.class_mask.shape
    assert result.scalp_mask.dtype == np.uint8
    assert set(np.unique(result.scalp_mask)).issubset({0, 255})
    assert set(np.unique(result.hair_mask)).issubset({0, 255})


def test_scalp_and_hair_masks_are_not_the_same_file(tmp_path: Path, tmp_image_path: Path):
    result = run_inference(tmp_image_path, model=_tiny_model(), size=64)
    paths = save_inference_outputs(result, tmp_path / "out")
    assert paths["scalp_mask"].name == "03_scalp_mask.png"
    assert paths["hair_mask"].name == "04_hair_mask.png"
    assert paths["scalp_mask"].read_bytes() != paths["class_mask"].read_bytes()
    scalp = np.asarray(Image.open(paths["scalp_mask"]))
    hair = np.asarray(Image.open(paths["hair_mask"]))
    assert scalp.shape == hair.shape
    # Independent files must exist even if one class is empty.
    assert paths["scalp_mask"].is_file()
    assert paths["hair_mask"].is_file()
    assert paths["overlay"].is_file()
    assert paths["summary"].is_file()


def test_summary_json_fields(tmp_path: Path, tmp_image_path: Path):
    result = run_inference(tmp_image_path, model=_tiny_model(), size=64)
    save_inference_outputs(result, tmp_path / "out")
    summary = result.summary_dict()
    for key in (
        "original_width",
        "original_height",
        "inference_resolution",
        "scalp_pixel_count",
        "scalp_pixel_percentage",
        "hair_pixel_count",
        "hair_pixel_percentage",
        "inference_time",
    ):
        assert key in summary
    assert "severity" not in summary
    assert "diagnosis" not in summary


def test_class_mask_to_binary_and_coverage(class_mask: np.ndarray):
    scalp = class_mask_to_binary(class_mask, CLASS_SCALP)
    hair = class_mask_to_binary(class_mask, CLASS_HAIR)
    stats = coverage_stats(class_mask)
    assert int(scalp.sum() / 255) == stats.scalp_pixel_count
    assert int(hair.sum() / 255) == stats.hair_pixel_count
    assert stats.scalp_pixel_count + stats.hair_pixel_count <= class_mask.size


def test_letterbox_roundtrip_mask(class_mask: np.ndarray, rgb_image: np.ndarray):
    _, meta = letterbox_image(rgb_image, size=48)
    from ml.preprocessing import letterbox_mask

    lb = letterbox_mask(class_mask, meta)
    restored = undo_letterbox_mask(lb, meta)
    assert restored.shape == class_mask.shape
    assert set(np.unique(restored)).issubset({0, CLASS_SCALP, CLASS_HAIR})


def test_missing_checkpoint_raises(tmp_image_path: Path, tmp_path: Path):
    missing = tmp_path / "nope.pt"
    try:
        run_inference(tmp_image_path, checkpoint_path=missing, size=32)
        assert False, "expected ModelUnavailableError"
    except (ModelUnavailableError, FileNotFoundError):
        pass


def test_output_class_count():
    model = _tiny_model()
    y = model(torch.zeros(1, 3, 64, 64))
    assert y.shape[1] == NUM_CLASSES
