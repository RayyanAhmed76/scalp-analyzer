from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.qc_verified_dataset import inspect_pair


def _pair(tmp_path: Path, mask: np.ndarray, name: str = "sample") -> tuple[Path, Path]:
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    images.mkdir(exist_ok=True)
    masks.mkdir(exist_ok=True)
    image_path = images / f"{name}.jpg"
    mask_path = masks / f"{name}.png"
    h, w = mask.shape
    Image.fromarray(np.full((h, w, 3), 120, dtype=np.uint8)).save(image_path)
    Image.fromarray(mask.astype(np.uint8), mode="L").save(mask_path)
    return image_path, mask_path


def test_qc_accepts_valid_three_class_mask(tmp_path: Path):
    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[:8, :] = 1
    mask[8:14, 5:20] = 2
    image_path, mask_path = _pair(tmp_path, mask)
    record = inspect_pair("sample", image_path, mask_path)
    assert record["valid"] is True
    assert record["issues"] == []
    assert record["scalp_pixels"] == int((mask == 1).sum())
    assert record["hair_pixels"] == int((mask == 2).sum())


def test_qc_flags_missing_mask(tmp_path: Path):
    image_path, _ = _pair(tmp_path, np.ones((10, 10), dtype=np.uint8))
    record = inspect_pair("sample", image_path, None)
    assert record["valid"] is False
    assert "missing_mask" in record["issues"]


def test_qc_flags_invalid_values_and_does_not_rewrite(tmp_path: Path):
    mask = np.full((12, 12), 9, dtype=np.uint8)
    image_path, mask_path = _pair(tmp_path, mask)
    before = mask_path.read_bytes()
    record = inspect_pair("sample", image_path, mask_path)
    assert record["valid"] is False
    assert any("invalid_class_values" in issue for issue in record["issues"])
    assert mask_path.read_bytes() == before


def test_qc_zero_scalp_and_high_hair_are_valid(tmp_path: Path):
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[:, :12] = 2
    image_path, mask_path = _pair(tmp_path, mask, "zero_scalp")
    record = inspect_pair("zero_scalp", image_path, mask_path)
    assert record["valid"] is True
    assert record["scalp_pixels"] == 0
    assert record["suspicious"] == []
    assert any("zero_scalp" in note for note in record["coverage_notes"])

    high = np.full((10, 10), 2, dtype=np.uint8)
    high[0, 0] = 1
    image_path, mask_path = _pair(tmp_path, high, "high_hair")
    record = inspect_pair("high_hair", image_path, mask_path)
    assert record["valid"] is True
    assert record["suspicious"] == []
    assert any("high_hair_coverage" in note for note in record["coverage_notes"])


def test_qc_empty_mask_is_invalid(tmp_path: Path):
    empty = np.zeros((8, 8), dtype=np.uint8)
    image_path, mask_path = _pair(tmp_path, empty, "empty")
    record = inspect_pair("empty", image_path, mask_path)
    assert record["valid"] is False
    assert "empty_or_fully_background" in record["issues"]
