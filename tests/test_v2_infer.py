from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ml.constants import CLASS_HAIR, CLASS_SCALP, HAIR_COLOR_RGB, SCALP_COLOR_RGB
from ml.inference import InferenceResult, ModelUnavailableError
from training.region.v2_infer import (
    EXPERIMENT_LABEL,
    V2_CHECKPOINT,
    V2_OUT_ROOT,
    resolve_v2_checkpoint,
    save_v2_outputs,
    v2_summary,
)


def _fake_result() -> InferenceResult:
    original = np.full((20, 30, 3), 80, dtype=np.uint8)
    class_mask = np.zeros((20, 30), dtype=np.uint8)
    class_mask[:8, :10] = CLASS_SCALP
    class_mask[8:, 10:] = CLASS_HAIR
    scalp = np.where(class_mask == CLASS_SCALP, 255, 0).astype(np.uint8)
    hair = np.where(class_mask == CLASS_HAIR, 255, 0).astype(np.uint8)
    overlay = original.copy()
    overlay[class_mask == CLASS_SCALP] = SCALP_COLOR_RGB
    overlay[class_mask == CLASS_HAIR] = HAIR_COLOR_RGB
    return InferenceResult(
        original_width=30,
        original_height=20,
        inference_resolution=512,
        scalp_pixel_count=int((class_mask == CLASS_SCALP).sum()),
        scalp_pixel_percentage=13.3333,
        hair_pixel_count=int((class_mask == CLASS_HAIR).sum()),
        hair_pixel_percentage=40.0,
        inference_time=0.1234,
        class_mask=class_mask,
        scalp_mask=scalp,
        hair_mask=hair,
        overlay=overlay,
        original=original,
    )


def test_v2_default_checkpoint_is_v2_best_only():
    assert V2_CHECKPOINT.name == "v2_best.pt"
    assert str(V2_OUT_ROOT).replace("\\", "/").endswith("outputs/inference/v2")
    with pytest.raises(ModelUnavailableError):
        resolve_v2_checkpoint(Path("models/checkpoints/best.pt"))
    with pytest.raises(ModelUnavailableError):
        resolve_v2_checkpoint(Path("models/checkpoints/v3_best.pt"))


def test_v2_summary_has_required_fields_and_experimental_label(tmp_path: Path):
    result = _fake_result()
    image = tmp_path / "sample.jpg"
    summary = v2_summary(result, V2_CHECKPOINT, image)
    assert summary["label"] == EXPERIMENT_LABEL
    assert summary["checkpoint_name"] == "v2_best.pt"
    assert "REGION V2" in summary["note"]
    assert "severity" not in summary
    assert "diagnosis" not in summary


def test_save_v2_outputs_layout_and_label(tmp_path: Path):
    result = _fake_result()
    image = tmp_path / "holdout.jpg"
    out = tmp_path / "v2" / "holdout"
    paths = save_v2_outputs(result, out, V2_CHECKPOINT, image)
    assert paths["original"].name == "01_original.jpg"
    assert paths["scalp_mask"].name == "02_scalp_mask.png"
    assert paths["hair_mask"].name == "03_hair_mask.png"
    assert paths["overlay"].name == "04_overlay.jpg"
    assert paths["summary"].is_file()
    assert (out / "LABEL.txt").read_text(encoding="utf-8").strip() == EXPERIMENT_LABEL
    payload = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert payload["label"] == EXPERIMENT_LABEL
    scalp = np.asarray(Image.open(paths["scalp_mask"]))
    hair = np.asarray(Image.open(paths["hair_mask"]))
    assert not np.array_equal(scalp, hair)
