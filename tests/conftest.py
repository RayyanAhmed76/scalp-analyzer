from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def rgb_image() -> np.ndarray:
    image = np.zeros((64, 80, 3), dtype=np.uint8)
    image[:32, :, :] = (180, 120, 90)
    image[32:, :, :] = (30, 30, 30)
    image[:, 20:24, :] = (10, 10, 10)
    return image


@pytest.fixture
def class_mask() -> np.ndarray:
    mask = np.zeros((64, 80), dtype=np.uint8)
    mask[:32, :] = 1  # scalp
    mask[32:, 10:70] = 2  # hair
    return mask


@pytest.fixture
def tmp_image_path(tmp_path: Path, rgb_image: np.ndarray) -> Path:
    path = tmp_path / "sample.jpg"
    Image.fromarray(rgb_image, mode="RGB").save(path, quality=95)
    return path


@pytest.fixture
def verified_dataset(tmp_path: Path, rgb_image: np.ndarray, class_mask: np.ndarray) -> Path:
    root = tmp_path / "verified"
    images = root / "images"
    masks = root / "masks"
    images.mkdir(parents=True)
    masks.mkdir(parents=True)
    for i in range(4):
        Image.fromarray(rgb_image, mode="RGB").save(images / f"img_{i:02d}.jpg")
        Image.fromarray(class_mask, mode="L").save(masks / f"img_{i:02d}.png")
    return root
