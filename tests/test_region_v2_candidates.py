from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.prepare_region_v2_candidates import (
    SEED,
    TARGET,
    UnionFind,
    assign_splits,
    assert_no_cross_split_duplicates,
    candidate_stem,
    inspect_candidate,
    safe_pairs_from_audit,
    stratum_targets,
    subject_group,
)


def _write_pair(root: Path, stem: str, *, scalp: int, hair: int, color: tuple[int, int, int] | None = None) -> None:
    images = root / "images"
    masks = root / "masks"
    images.mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    h, w = 48, 64
    digest = hashlib.sha256(stem.encode("utf-8")).digest()
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    if color is None:
        rgb[:, :] = (digest[0], digest[1], digest[2])
        rgb[:, :8] = (digest[3], digest[4], digest[5])
        rgb[:8, :] = (digest[6], digest[7], digest[8])
    else:
        rgb[:, :] = color
    Image.fromarray(rgb).save(images / f"{stem}.png")
    mask = np.zeros((h, w), dtype=np.uint8)
    if hair:
        mask[:, w // 3 :] = 2
    if scalp:
        mask[: h // 3, : w // 3] = 1
    Image.fromarray(mask, mode="L").save(masks / f"{stem}.png")


def test_safe_filter_excludes_review_and_unusable():
    payload = {
        "pairs": [
            {
                "action": "SAFE_TO_CONVERT",
                "recipe_used_for_proposal": "R1",
                "image": "1/front.png",
            },
            {
                "action": "REQUIRES_REVIEW",
                "recipe_used_for_proposal": "R1",
                "image": "1/top.png",
            },
            {
                "action": "NOT_USABLE",
                "recipe_used_for_proposal": None,
                "image": "3/front.png",
            },
            {
                "action": "SAFE_TO_CONVERT",
                "recipe_used_for_proposal": "R2",
                "image": "Male/1/top_1.png",
            },
        ]
    }
    safe = safe_pairs_from_audit(payload)
    assert len(safe) == 2
    assert {p["image"] for p in safe} == {"1/front.png", "Male/1/top_1.png"}


def test_candidate_stem_and_subject_group():
    rec = {
        "dataset": "archive_3_bald_people",
        "image": "Male/1/front_1.png",
    }
    assert candidate_stem(rec) == "extra__a3__Male__1__front_1"
    assert subject_group(rec) == "extra__a3__Male__1"
    top = {"dataset": "archive_3_bald_people", "image": "Male/1/top_1.png"}
    assert subject_group(top) == subject_group(rec)


def test_qc_accepts_valid_012_mask(tmp_path: Path):
    _write_pair(tmp_path, "ok", scalp=1, hair=1)
    record = inspect_candidate(
        "ok", tmp_path / "images" / "ok.png", tmp_path / "masks" / "ok.png"
    )
    assert record["valid"] is True
    assert record["issues"] == []
    assert record["unique_values"] == [0, 1, 2]


def test_qc_rejects_invalid_values_and_empty(tmp_path: Path):
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    Image.fromarray(np.full((12, 12, 3), 80, dtype=np.uint8)).save(images / "bad.png")
    Image.fromarray(np.full((12, 12), 128, dtype=np.uint8), mode="L").save(masks / "bad.png")
    bad = inspect_candidate("bad", images / "bad.png", masks / "bad.png")
    assert bad["valid"] is False
    assert any("invalid_class_values" in issue for issue in bad["issues"])

    Image.fromarray(np.zeros((12, 12), dtype=np.uint8), mode="L").save(masks / "empty.png")
    Image.fromarray(np.full((12, 12, 3), 40, dtype=np.uint8)).save(images / "empty.png")
    empty = inspect_candidate("empty", images / "empty.png", masks / "empty.png")
    assert empty["valid"] is False
    assert "empty_or_fully_background" in empty["issues"]
    assert "missing_scalp_where_expected" in empty["issues"]
    assert "missing_hair_where_expected" in empty["issues"]


def test_qc_rejects_dimension_mismatch(tmp_path: Path):
    images = tmp_path / "images"
    masks = tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    Image.fromarray(np.full((20, 30, 3), 90, dtype=np.uint8)).save(images / "m.png")
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[0, 0] = 1
    mask[0, 1] = 2
    Image.fromarray(mask, mode="L").save(masks / "m.png")
    record = inspect_candidate("m", images / "m.png", masks / "m.png")
    assert record["valid"] is False
    assert any("dimension_mismatch" in issue for issue in record["issues"])


def _item(stem: str, *, source: str, subject: str, sha: str, stratum: str = "scalp_present") -> dict:
    return {
        "stem": stem,
        "source": source,
        "subject_group": subject,
        "sha256": sha,
        "ahash": int(hashlib.sha256(stem.encode("utf-8")).hexdigest()[:16], 16),
        "stratum": stratum,
        "image_file": f"{stem}.png",
        "scalp_pct": 5.0,
        "hair_pct": 40.0,
        "background_pct": 55.0,
    }


def test_assign_splits_is_42_9_9_and_keeps_subject_together():
    items = []
    for i in range(4):
        items.append(
            _item(
                f"zero_{i:02d}",
                source="verified_37",
                subject=f"verified__zero_{i:02d}",
                sha=f"z{i:02d}" + "a" * 62,
                stratum="zero_scalp",
            )
        )
    for i in range(3):
        items.append(
            _item(
                f"high_{i:02d}",
                source="verified_37",
                subject=f"verified__high_{i:02d}",
                sha=f"h{i:02d}" + "b" * 62,
                stratum="high_hair",
            )
        )
    for i in range(30):
        items.append(
            _item(
                f"scalp_{i:02d}",
                source="verified_37",
                subject=f"verified__scalp_{i:02d}",
                sha=f"s{i:02d}" + "c" * 62,
                stratum="scalp_present",
            )
        )
    # 23 extra: 11 subject pairs (22) + 1 singleton = 23, all scalp_present
    for i in range(11):
        items.append(
            _item(
                f"extra_p{i:02d}_front",
                source="extra_safe",
                subject=f"extra__a3__Male__{i}",
                sha=f"ef{i:02d}" + "d" * 61,
            )
        )
        items.append(
            _item(
                f"extra_p{i:02d}_top",
                source="extra_safe",
                subject=f"extra__a3__Male__{i}",
                sha=f"et{i:02d}" + "e" * 61,
            )
        )
    items.append(
        _item(
            "extra_solo",
            source="extra_safe",
            subject="extra__a2__4",
            sha="solo" + "f" * 60,
        )
    )
    assert len(items) == 60
    first = assign_splits(items, seed=SEED)
    second = assign_splits(items, seed=SEED)
    assert {name: [i["stem"] for i in subset] for name, subset in first.items()} == {
        name: [i["stem"] for i in subset] for name, subset in second.items()
    }
    assert len(first["train"]) == 42
    assert len(first["val"]) == 9
    assert len(first["test"]) == 9
    issues = assert_no_cross_split_duplicates(first)
    assert issues == []
    location = {}
    for split, subset in first.items():
        for item in subset:
            location[item["stem"]] = split
    for i in range(11):
        assert location[f"extra_p{i:02d}_front"] == location[f"extra_p{i:02d}_top"]


def test_union_find_merges_pairs():
    uf = UnionFind(["a", "b", "c"])
    uf.union("a", "b")
    assert uf.find("a") == uf.find("b")
    assert uf.find("c") != uf.find("a")


def test_stratum_targets_for_60():
    items = (
        [{"stratum": "zero_scalp"}] * 4
        + [{"stratum": "high_hair"}] * 3
        + [{"stratum": "scalp_present"}] * 53
    )
    quotas = stratum_targets(items)
    assert quotas["zero_scalp"] == {"train": 2, "val": 1, "test": 1}
    assert quotas["high_hair"] == {"train": 1, "val": 1, "test": 1}
    assert quotas["scalp_present"] == {"train": 39, "val": 7, "test": 7}
    assert sum(TARGET.values()) == 60
