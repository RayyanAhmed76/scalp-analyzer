"""Dataset loader for verified 3-class scalp/hair masks.

Expected layout after prepare_dataset.py:

    data/train/images/*.jpg|png
    data/train/masks/*.png     (uint8 class ids: 0=bg, 1=scalp, 2=hair)
    data/val/...
    data/test/...

Old condition annotations are never loaded here.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from ml.constants import CLASS_HAIR, CLASS_SCALP, INFERENCE_SIZE, NUM_CLASSES
from ml.preprocessing import letterbox_image, letterbox_mask

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
READY_FLAG = "DATASET_READY.json"


def split_root(base_dir: Path, split: str) -> Path:
    return Path(base_dir) / split


def discover_pairs(split_dir: Path) -> list[tuple[Path, Path]]:
    images_dir = split_dir / "images"
    masks_dir = split_dir / "masks"
    if not images_dir.is_dir() or not masks_dir.is_dir():
        return []
    pairs = []
    for image_path in sorted(images_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        mask_path = masks_dir / f"{image_path.stem}.png"
        if mask_path.is_file():
            pairs.append((image_path, mask_path))
    return pairs


def dataset_is_ready(base_dir: Path) -> bool:
    flag = Path(base_dir) / READY_FLAG
    if not flag.is_file():
        return False
    try:
        payload = json.loads(flag.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return bool(payload.get("ready")) and payload.get("status") == "READY_FOR_TRAINING"


def class_histogram(mask: np.ndarray) -> dict[str, int]:
    return {
        "background": int(np.count_nonzero(mask == 0)),
        "scalp": int(np.count_nonzero(mask == CLASS_SCALP)),
        "hair": int(np.count_nonzero(mask == CLASS_HAIR)),
        "other": int(np.count_nonzero((mask != 0) & (mask != CLASS_SCALP) & (mask != CLASS_HAIR))),
    }


class RegionSegmentationDataset(Dataset):
    def __init__(
        self,
        split_dir: str | Path,
        size: int = INFERENCE_SIZE,
        augment: bool = False,
        rng: np.random.Generator | None = None,
    ):
        self.split_dir = Path(split_dir)
        self.size = size
        self.augment = augment
        self.rng = rng or np.random.default_rng(0)
        self.pairs = discover_pairs(self.split_dir)
        if not self.pairs:
            raise FileNotFoundError(
                f"No image/mask pairs found in {self.split_dir}. "
                "Verified 3-class annotations are required."
            )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        import torch

        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as img:
            image = np.asarray(img.convert("RGB"))
        with Image.open(mask_path) as msk:
            mask = np.asarray(msk.convert("L"), dtype=np.uint8)

        if image.shape[:2] != mask.shape[:2]:
            raise ValueError(
                f"Mask size {mask.shape} does not match image {image.shape} "
                f"for {image_path.name}"
            )

        unique = set(np.unique(mask).tolist())
        allowed = {0, CLASS_SCALP, CLASS_HAIR}
        if not unique.issubset(allowed):
            raise ValueError(
                f"Mask {mask_path} contains unexpected class ids: {sorted(unique - allowed)}"
            )

        if self.augment:
            image, mask = _moderate_augment(image, mask, self.rng)

        image_lb, meta = letterbox_image(image, size=self.size)
        mask_lb = letterbox_mask(mask, meta)
        image_t = torch.from_numpy(np.transpose(image_lb.astype(np.float32) / 255.0, (2, 0, 1)))
        mask_t = torch.from_numpy(mask_lb.astype(np.int64))
        return {
            "image": image_t,
            "mask": mask_t,
            "name": image_path.stem,
        }


def _moderate_augment(
    image: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Mild geometric + photometric aug. Spatial ops apply to both identically."""
    from PIL import Image as PILImage
    from PIL import ImageEnhance

    if rng.random() < 0.5:
        image = np.ascontiguousarray(image[:, ::-1])
        mask = np.ascontiguousarray(mask[:, ::-1])

    angle = float(rng.uniform(-12.0, 12.0))
    if abs(angle) > 0.5:
        img_p = PILImage.fromarray(image)
        msk_p = PILImage.fromarray(mask, mode="L")
        img_p = img_p.rotate(angle, resample=PILImage.BILINEAR, fillcolor=(0, 0, 0))
        msk_p = msk_p.rotate(angle, resample=PILImage.NEAREST, fillcolor=0)
        image = np.asarray(img_p)
        mask = np.asarray(msk_p)

    scale = float(rng.uniform(0.9, 1.1))
    if abs(scale - 1.0) > 0.01:
        h, w = image.shape[:2]
        new_w = max(8, int(round(w * scale)))
        new_h = max(8, int(round(h * scale)))
        img_p = PILImage.fromarray(image).resize((new_w, new_h), PILImage.BILINEAR)
        msk_p = PILImage.fromarray(mask, mode="L").resize((new_w, new_h), PILImage.NEAREST)
        image = np.asarray(img_p)
        mask = np.asarray(msk_p)

    img_p = PILImage.fromarray(image)
    brightness = float(rng.uniform(0.9, 1.1))
    contrast = float(rng.uniform(0.9, 1.1))
    color = float(rng.uniform(0.95, 1.05))
    img_p = ImageEnhance.Brightness(img_p).enhance(brightness)
    img_p = ImageEnhance.Contrast(img_p).enhance(contrast)
    img_p = ImageEnhance.Color(img_p).enhance(color)
    return np.asarray(img_p), mask


def estimate_class_weights(split_dir: Path) -> list[float] | None:
    """Return class weights only when imbalance is significant."""
    pairs = discover_pairs(split_dir)
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for _, mask_path in pairs:
        mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
        for cls in range(NUM_CLASSES):
            counts[cls] += int(np.count_nonzero(mask == cls))
    total = counts.sum()
    if total == 0:
        return None
    frequencies = counts / total
    # Significant imbalance: any foreground class < 5% or > 20x another foreground.
    scalp_f, hair_f = frequencies[CLASS_SCALP], frequencies[CLASS_HAIR]
    if min(scalp_f, hair_f) < 0.05 or (
        min(scalp_f, hair_f) > 0 and max(scalp_f, hair_f) / max(min(scalp_f, hair_f), 1e-8) > 20
    ):
        inv = 1.0 / np.clip(frequencies, 1e-6, None)
        weights = inv / inv.sum() * NUM_CLASSES
        return [float(w) for w in weights]
    return None
