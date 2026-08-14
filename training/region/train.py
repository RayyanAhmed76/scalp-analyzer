"""Shared training helpers used by Region V2 training.

V1 training entrypoint was removed. This module keeps only the utilities
still required by train_v2.py.
"""

from __future__ import annotations

import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from ml.constants import CLASS_HAIR, CLASS_SCALP, NUM_CLASSES
from training.region.dataset import discover_pairs


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def save_checkpoint(path: Path, model, epoch: int, metrics: dict, extra: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "state_dict": model.state_dict(),
        "metrics": metrics,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        **extra,
    }
    torch.save(payload, path)
    sidecar = path.with_suffix(".json")
    record = {k: v for k, v in payload.items() if k != "state_dict"}
    sidecar.write_text(json.dumps(record, indent=2), encoding="utf-8")


def epoch_metrics(epoch: int, train_loss: float, val_report) -> dict:
    return {
        "epoch": epoch,
        "training_loss": round(float(train_loss), 6),
        "validation_loss": round(float(val_report.loss), 6),
        "scalp": {
            "dice": round(val_report.scalp.dice, 6),
            "iou": round(val_report.scalp.iou, 6),
            "precision": round(val_report.scalp.precision, 6),
            "recall": round(val_report.scalp.recall, 6),
        },
        "hair": {
            "dice": round(val_report.hair.dice, 6),
            "iou": round(val_report.hair.iou, 6),
            "precision": round(val_report.hair.precision, 6),
            "recall": round(val_report.hair.recall, 6),
        },
        "macro_dice": round(val_report.macro_dice, 6),
        "macro_iou": round(val_report.macro_iou, 6),
    }


def train_frequencies(split_dir: Path) -> dict:
    pairs = discover_pairs(split_dir)
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for _, mask_path in pairs:
        from PIL import Image

        mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
        for cls in range(NUM_CLASSES):
            counts[cls] += int(np.count_nonzero(mask == cls))
    total = int(counts.sum()) or 1
    return {
        "pixels": {
            "background": int(counts[0]),
            "scalp": int(counts[CLASS_SCALP]),
            "hair": int(counts[CLASS_HAIR]),
        },
        "percent": {
            "background": round(100.0 * counts[0] / total, 4),
            "scalp": round(100.0 * counts[CLASS_SCALP] / total, 4),
            "hair": round(100.0 * counts[CLASS_HAIR] / total, 4),
        },
        "total_pixels": total,
    }
