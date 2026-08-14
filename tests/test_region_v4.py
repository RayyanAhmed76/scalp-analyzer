"""Tests for Region V4 dataset conversion, split integrity, and isolation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
V4_IMAGES = ROOT / "data" / "region_v4" / "images"
V4_MASKS = ROOT / "data" / "region_v4" / "masks"
V4_PROCESSED = ROOT / "data" / "processed" / "region_v4"
V2_EXPERIMENT = ROOT / "data" / "processed" / "region_v2_experiment"
V2_BEST = ROOT / "models" / "checkpoints" / "v2_best.pt"
V2_SHA = "4702023eca7e9e9aafbdaf82dc334815e4c8a4139454c897ed0dae43c2757f35"


def _stems(folder: Path, suffix: str) -> set[str]:
    return {p.name[: -len(suffix)] if suffix.startswith(".") else p.stem for p in folder.glob(f"*{suffix}")}


@pytest.mark.skipif(not V4_IMAGES.is_dir(), reason="V4 dataset not prepared")
def test_v4_has_exactly_39_pairs():
    images = sorted(V4_IMAGES.glob("*.jpg"))
    masks = sorted(V4_MASKS.glob("*.png"))
    assert len(images) == 39
    assert len(masks) == 39
    assert {p.stem for p in images} == {p.stem for p in masks}


@pytest.mark.skipif(not V4_IMAGES.is_dir(), reason="V4 dataset not prepared")
def test_v4_masks_are_valid_class_maps():
    for image_path in sorted(V4_IMAGES.glob("*.jpg")):
        mask_path = V4_MASKS / f"{image_path.stem}.png"
        image = np.asarray(Image.open(image_path).convert("RGB"))
        mask_img = Image.open(mask_path)
        mask = np.asarray(mask_img)
        assert mask_img.mode == "L"
        assert mask.ndim == 2
        assert image.shape[:2] == mask.shape[:2]
        values = set(int(v) for v in np.unique(mask))
        assert values.issubset({0, 1, 2})
        # single-channel class map => scalp/hair mutually exclusive by construction
        assert not np.any((mask == 1) & (mask == 2))


@pytest.mark.skipif(not V4_PROCESSED.is_dir(), reason="V4 split not prepared")
def test_v4_split_counts_and_no_leakage():
    manifest = json.loads((V4_PROCESSED / "manifest.json").read_text(encoding="utf-8"))
    counts = {k: v["count"] for k, v in manifest["splits"].items()}
    assert counts["train"] + counts["val"] + counts["test"] == 39
    assert counts["train"] >= 20
    assert counts["val"] >= 6
    assert counts["test"] >= 6

    stem_to_split = {}
    for split, payload in manifest["splits"].items():
        for item in payload["items"]:
            stem_to_split[item["stem"]] = split
    for group in manifest["burst_groups"]:
        splits = {stem_to_split[s] for s in group}
        assert len(splits) == 1, f"burst leaked across splits: {group} -> {splits}"


@pytest.mark.skipif(not V4_PROCESSED.is_dir(), reason="V4 split not prepared")
def test_v4_no_v2_dataset_contamination():
    v4_sha = {
        p.stem: __import__("hashlib").sha256(p.read_bytes()).hexdigest()
        for p in V4_IMAGES.glob("*.jpg")
    }
    if not V2_EXPERIMENT.is_dir():
        return
    for split in ("train", "val", "test"):
        img_dir = V2_EXPERIMENT / split / "images"
        if not img_dir.is_dir():
            continue
        for path in img_dir.glob("*"):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            digest = __import__("hashlib").sha256(path.read_bytes()).hexdigest()
            assert digest not in v4_sha.values(), f"V4 image collides with V2: {path.name}"


def test_v2_checkpoint_untouched_by_v4_prep():
    assert V2_BEST.is_file()
    digest = __import__("hashlib").sha256(V2_BEST.read_bytes()).hexdigest()
    assert digest == V2_SHA


def test_v4_infer_refuses_v2_checkpoint():
    from ml.inference import ModelUnavailableError
    from training.region.v4_infer import resolve_v4_checkpoint

    with pytest.raises(ModelUnavailableError):
        resolve_v4_checkpoint(V2_BEST)
    with pytest.raises(ModelUnavailableError):
        resolve_v4_checkpoint(ROOT / "models" / "checkpoints" / "v3_best.pt")


def test_v4_train_paths_isolated():
    from training.region.train_v4 import EXPECTED, V4_BEST, V4_DATA, V4_FINAL, V4_SIZE

    assert V4_BEST.name == "v4_best.pt"
    assert V4_FINAL.name == "v4_final.pt"
    assert V4_BEST.resolve() != V2_BEST.resolve()
    assert str(V4_DATA).replace("\\", "/").endswith("data/processed/region_v4")
    assert EXPECTED == {"train": 24, "val": 6, "test": 9}
    assert V4_SIZE == 768


def test_v4_native_formats_are_not_converted(tmp_path):
    from training.region.v4_infer import normalize_input_image

    for suffix in (".jpg", ".jpeg", ".png", ".webp"):
        src = tmp_path / f"native{suffix}"
        Image.new("RGB", (32, 24), (10, 20, 30)).save(src)
        out, meta = normalize_input_image(src, convert_format="png", dest_dir=tmp_path / "out")
        assert out == src
        assert meta["converted"] is False


def test_v4_converts_bmp_and_tiff_to_png_or_webp(tmp_path):
    from training.region.v4_infer import normalize_input_image

    bmp = tmp_path / "odd.bmp"
    Image.new("RGB", (40, 30), (80, 40, 20)).save(bmp)
    png_path, png_meta = normalize_input_image(bmp, convert_format="png", dest_dir=tmp_path / "png_out")
    assert png_meta["converted"] is True
    assert png_path.suffix == ".png"
    assert png_path.is_file()
    assert Image.open(png_path).size == (40, 30)

    tiff = tmp_path / "odd.tiff"
    Image.new("RGB", (40, 30), (20, 80, 40)).save(tiff)
    webp_path, webp_meta = normalize_input_image(
        tiff, convert_format="webp", dest_dir=tmp_path / "webp_out"
    )
    assert webp_meta["converted"] is True
    assert webp_path.suffix == ".webp"
    assert webp_path.is_file()


@pytest.mark.skipif(
    not (ROOT / "models" / "checkpoints" / "v4_best.pt").is_file(),
    reason="V4 checkpoint not trained yet",
)
def test_v4_checkpoint_loads_and_outputs_three_classes(tmp_path):
    import torch

    from ml.model import load_checkpoint

    model = load_checkpoint(
        ROOT / "models" / "checkpoints" / "v4_best.pt",
        device=torch.device("cpu"),
        encoder_weights=None,
    )
    model.eval()
    with torch.no_grad():
        logits = model(torch.zeros(1, 3, 64, 64))
    assert logits.shape[1] == 3
