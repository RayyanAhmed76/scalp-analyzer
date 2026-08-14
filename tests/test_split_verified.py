from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.split_verified_dataset import (
    SEED,
    TARGET,
    assign_splits,
    average_hash,
    build_splits,
    hamming,
    stratum_of,
)


def _write_pair(root: Path, stem: str, scalp: int, hair: int, *, identical_to: Path | None = None) -> None:
    images = root / "images"
    masks = root / "masks"
    images.mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    image_path = images / f"{stem}.png"
    mask_path = masks / f"{stem}.png"
    if identical_to is not None:
        image_path.write_bytes(identical_to.read_bytes())
        mask = np.asarray(Image.open(root / "masks" / f"{identical_to.stem}.png"))
        Image.fromarray(mask, mode="L").save(mask_path)
        return
    h, w = 48, 64
    digest = hashlib.sha256(stem.encode("utf-8")).digest()
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :] = (digest[0], digest[1], digest[2])
    rgb[:, :8] = (digest[3], digest[4], digest[5])
    rgb[:8, :] = (digest[6], digest[7], digest[8])
    Image.fromarray(rgb).save(image_path)
    mask = np.zeros((h, w), dtype=np.uint8)
    if hair:
        mask[:, w // 3 :] = 2
    if scalp:
        mask[: h // 3, : w // 3] = 1
    Image.fromarray(mask, mode="L").save(mask_path)


def _synthetic_verified(tmp_path: Path) -> Path:
    root = tmp_path / "verified"
    # 4 zero-scalp, 3 high-hair (hair-only right half is 60% — bump hair to fill), 30 scalp-present
    for i in range(4):
        _write_pair(root, f"zero_{i:02d}", scalp=0, hair=1)
        # make hair dominate for zero-scalp
        mask = np.zeros((48, 64), dtype=np.uint8)
        mask[:, 8:] = 2
        Image.fromarray(mask, mode="L").save(root / "masks" / f"zero_{i:02d}.png")
    for i in range(3):
        _write_pair(root, f"high_{i:02d}", scalp=1, hair=1)
        mask = np.zeros((48, 64), dtype=np.uint8)
        mask[:, :] = 2
        mask[:4, :4] = 1
        Image.fromarray(mask, mode="L").save(root / "masks" / f"high_{i:02d}.png")
    for i in range(30):
        _write_pair(root, f"scalp_{i:02d}", scalp=1, hair=1)
    return root


def test_stratum_rules():
    assert stratum_of(0, 60.0) == "zero_scalp"
    assert stratum_of(100, 91.0) == "high_hair"
    assert stratum_of(100, 50.0) == "scalp_present"


def test_ahash_identical_images_have_zero_hamming(tmp_path: Path):
    a = tmp_path / "a.jpg"
    b = tmp_path / "b.jpg"
    Image.fromarray(np.full((32, 32, 3), 80, dtype=np.uint8)).save(a)
    Image.fromarray(np.full((32, 32, 3), 80, dtype=np.uint8)).save(b)
    with Image.open(a) as ia, Image.open(b) as ib:
        assert hamming(average_hash(ia), average_hash(ib)) == 0


def test_assign_splits_is_25_6_6_and_deterministic(tmp_path: Path):
    root = _synthetic_verified(tmp_path)
    from scripts.split_verified_dataset import load_verified_items

    items, _ = load_verified_items(root)
    assert len(items) == 37
    first = assign_splits(items, seed=SEED)
    second = assign_splits(items, seed=SEED)
    assert {name: [i["stem"] for i in subset] for name, subset in first.items()} == {
        name: [i["stem"] for i in subset] for name, subset in second.items()
    }
    assert len(first["train"]) == 25
    assert len(first["val"]) == 6
    assert len(first["test"]) == 6
    all_stems = [i["stem"] for subset in first.values() for i in subset]
    assert len(all_stems) == 37
    assert len(set(all_stems)) == 37


def test_exact_duplicates_stay_in_one_split(tmp_path: Path):
    root = _synthetic_verified(tmp_path)
    source = root / "images" / "scalp_00.png"
    _write_pair(root, "scalp_dup", scalp=1, hair=1, identical_to=source)
    # still 37? we added one — remove last scalp to keep 37
    (root / "images" / "scalp_29.png").unlink()
    (root / "masks" / "scalp_29.png").unlink()
    from scripts.split_verified_dataset import load_verified_items

    items, exact = load_verified_items(root)
    assert exact
    assigned = assign_splits(items, seed=SEED)
    locations = {}
    for split, subset in assigned.items():
        for item in subset:
            locations[item["stem"]] = split
    assert locations["scalp_00"] == locations["scalp_dup"]


def test_build_splits_copies_and_does_not_write_ready_flag(tmp_path: Path):
    verified = _synthetic_verified(tmp_path)
    data_dir = tmp_path / "data"
    before = (verified / "masks" / "scalp_00.png").read_bytes()
    report = build_splits(verified_dir=verified, data_dir=data_dir, seed=SEED)
    assert report["counts"] == TARGET
    assert not (data_dir / "DATASET_READY.json").exists()
    assert (data_dir / "train" / "images").is_dir()
    assert len(list((data_dir / "train" / "images").glob("*.png"))) == 25
    assert len(list((data_dir / "val" / "images").glob("*.png"))) == 6
    assert len(list((data_dir / "test" / "images").glob("*.png"))) == 6
    assert (verified / "masks" / "scalp_00.png").read_bytes() == before
    # originals still present
    assert len(list((verified / "images").glob("*.png"))) == 37
