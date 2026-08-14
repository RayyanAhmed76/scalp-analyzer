from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ml.constants import CLASS_HAIR, CLASS_SCALP, NUM_CLASSES
from training.region.dataset import (
    READY_FLAG,
    RegionSegmentationDataset,
    class_histogram,
    dataset_is_ready,
    discover_pairs,
)


def test_discover_pairs_matches_images_to_masks(verified_dataset: Path):
    pairs = discover_pairs(verified_dataset)
    assert len(pairs) == 4
    for image_path, mask_path in pairs:
        assert image_path.stem == mask_path.stem
        assert mask_path.suffix == ".png"


def test_annotation_loading_and_class_mapping(verified_dataset: Path):
    ds = RegionSegmentationDataset(verified_dataset, size=64, augment=False)
    item = ds[0]
    mask = item["mask"].numpy()
    assert item["image"].shape == (3, 64, 64)
    assert mask.shape == (64, 64)
    assert set(np.unique(mask)).issubset({0, CLASS_SCALP, CLASS_HAIR})


def test_mask_dimensions_match_letterboxed_image(verified_dataset: Path):
    ds = RegionSegmentationDataset(verified_dataset, size=32, augment=False)
    item = ds[1]
    assert item["image"].shape[-2:] == item["mask"].shape[-2:]


def test_mask_values_are_three_classes(class_mask: np.ndarray):
    hist = class_histogram(class_mask)
    assert hist["scalp"] > 0
    assert hist["hair"] > 0
    assert hist["other"] == 0
    assert hist["background"] + hist["scalp"] + hist["hair"] == class_mask.size


def test_missing_mask_is_not_paired(tmp_path: Path, rgb_image: np.ndarray):
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    Image.fromarray(rgb_image).save(images / "only_image.jpg")
    assert discover_pairs(tmp_path) == []


def test_dataset_ready_flag_required(tmp_path: Path):
    assert dataset_is_ready(tmp_path) is False
    (tmp_path / READY_FLAG).write_text(
        json.dumps({"ready": True, "status": "READY_FOR_TRAINING"}),
        encoding="utf-8",
    )
    assert dataset_is_ready(tmp_path) is True


def test_unexpected_class_ids_rejected(tmp_path: Path, rgb_image: np.ndarray):
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    Image.fromarray(rgb_image).save(images / "bad.jpg")
    bad = np.full((rgb_image.shape[0], rgb_image.shape[1]), 9, dtype=np.uint8)
    Image.fromarray(bad).save(masks / "bad.png")
    ds = RegionSegmentationDataset(tmp_path, size=32, augment=False)
    with pytest.raises(ValueError, match="unexpected class ids"):
        _ = ds[0]


def test_num_classes_contract():
    assert NUM_CLASSES == 3
    assert CLASS_SCALP == 1
    assert CLASS_HAIR == 2
