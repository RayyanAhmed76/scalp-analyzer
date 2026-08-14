"""Per-class Dice / IoU / precision / recall. Pixel accuracy is not primary."""

from __future__ import annotations

from dataclasses import dataclass

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ml.constants import CLASS_HAIR, CLASS_NAMES, CLASS_SCALP, INFERENCE_SIZE, NUM_CLASSES


@dataclass
class ClassMetrics:
    name: str
    dice: float
    iou: float
    precision: float
    recall: float


@dataclass
class EvalReport:
    loss: float
    scalp: ClassMetrics
    hair: ClassMetrics
    macro_dice: float
    macro_iou: float

    def as_dict(self) -> dict:
        return {
            "loss": self.loss,
            "scalp": self.scalp.__dict__,
            "hair": self.hair.__dict__,
            "macro_dice": self.macro_dice,
            "macro_iou": self.macro_iou,
        }


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


@torch.no_grad()
def confusion_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    preds = torch.argmax(logits, dim=1)
    num = NUM_CLASSES
    cm = torch.zeros((num, num), dtype=torch.int64, device=logits.device)
    for t in range(num):
        for p in range(num):
            cm[t, p] = torch.bitwise_and(targets == t, preds == p).sum()
    return cm


def metrics_from_confusion(cm: torch.Tensor) -> dict[int, ClassMetrics]:
    cm = cm.cpu()
    out = {}
    for cls in range(NUM_CLASSES):
        tp = cm[cls, cls].item()
        fp = cm[:, cls].sum().item() - tp
        fn = cm[cls, :].sum().item() - tp
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        dice = _safe_div(2 * tp, 2 * tp + fp + fn)
        iou = _safe_div(tp, tp + fp + fn)
        out[cls] = ClassMetrics(
            name=CLASS_NAMES[cls],
            dice=dice,
            iou=iou,
            precision=precision,
            recall=recall,
        )
    return out


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device) -> EvalReport:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    cm = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64, device=device)
    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        logits = model(images)
        loss = criterion(logits, masks)
        total_loss += float(loss.item())
        n_batches += 1
        cm += confusion_from_logits(logits, masks)
    per_class = metrics_from_confusion(cm)
    scalp = per_class[CLASS_SCALP]
    hair = per_class[CLASS_HAIR]
    macro_dice = (scalp.dice + hair.dice) / 2.0
    macro_iou = (scalp.iou + hair.iou) / 2.0
    return EvalReport(
        loss=total_loss / max(n_batches, 1),
        scalp=scalp,
        hair=hair,
        macro_dice=macro_dice,
        macro_iou=macro_iou,
    )


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from ml.model import load_checkpoint
    from training.region.dataset import RegionSegmentationDataset, dataset_is_ready
    from training.region.losses import ComboLoss

    parser = argparse.ArgumentParser(description="Evaluate a scalp/hair checkpoint.")
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--checkpoint", type=Path, default=root / "models" / "checkpoints" / "v2_best.pt")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--size", type=int, default=INFERENCE_SIZE)
    args = parser.parse_args()

    if not dataset_is_ready(args.data_dir):
        print("NOT_READY_FOR_TRAINING")
        raise SystemExit(2)
    if not args.checkpoint.is_file():
        print(f"Checkpoint not found: {args.checkpoint}")
        raise SystemExit(2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint(args.checkpoint, device=device, encoder_weights=None)
    ds = RegionSegmentationDataset(args.data_dir / args.split, size=args.size, augment=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    report = evaluate_loader(model, loader, ComboLoss(), device)
    print(json.dumps(report.as_dict(), indent=2))


if __name__ == "__main__":
    main()
