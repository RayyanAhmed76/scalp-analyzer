"""Train Region V4 on the 39-image close-up scalp/hair experiment.

Isolated from V2:
  - reads only data/processed/region_v4/
  - writes only models/checkpoints/v4_best.pt and v4_final.pt
  - never overwrites v2_best.pt / v2_final.pt
  - never touches Django

Architecture: SMP U-Net + ResNet18 (random init), comparable to V2.
Resolution: 768 (higher than V2's 512 to better preserve thin strands on CPU).
Loss: weighted CE + Dice, with elevated scalp and hair weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.constants import CLASS_HAIR, CLASS_SCALP, NUM_CLASSES
from ml.inference import predict_class_mask
from ml.model import load_checkpoint
from training.region.dataset import RegionSegmentationDataset, discover_pairs, dataset_is_ready
from training.region.evaluate import (
    ClassMetrics,
    confusion_from_logits,
    evaluate_loader,
    metrics_from_confusion,
)
from training.region.losses import ComboLoss
from training.region.model import create_model
from training.region.train import epoch_metrics, save_checkpoint, set_seed, train_frequencies
from training.region.visualize_v4 import visualize_v4_split

TRAIN_SEED = 44
V4_SIZE = 768
V4_DATA = ROOT / "data" / "processed" / "region_v4"
CKPT_DIR = ROOT / "models" / "checkpoints"
V4_BEST = CKPT_DIR / "v4_best.pt"
V4_FINAL = CKPT_DIR / "v4_final.pt"
V2_BEST = CKPT_DIR / "v2_best.pt"
VIZ_DIR = ROOT / "outputs" / "visualizations" / "training_region_v4"
RUN_DIR = ROOT / "outputs" / "training" / "region_v4"
REPORT_PATH = ROOT / "docs" / "TRAINING_REGION_V4.md"

# Burst-aware split counts from prepare_region_v4.py (seed 44)
EXPECTED = {"train": 24, "val": 6, "test": 9}

# Class weights: bg rare/unused, scalp primary target, hair thin minority structure.
DEFAULT_CLASS_WEIGHTS = [0.2, 1.4, 2.2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train scalp/hair U-Net Region V4.")
    parser.add_argument("--data-dir", type=Path, default=V4_DATA)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--size", type=int, default=V4_SIZE)
    parser.add_argument("--seed", type=int, default=TRAIN_SEED)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_v4_ready(data_dir: Path) -> None:
    if data_dir.resolve() != V4_DATA.resolve():
        # Allow override only if the path still looks like region_v4 and is ready.
        if "region_v4" not in str(data_dir).replace("\\", "/"):
            raise SystemExit(f"Refusing non-V4 data dir: {data_dir}")
    if not dataset_is_ready(data_dir):
        raise SystemExit(f"V4 dataset not ready: {data_dir}")
    for name, expected in EXPECTED.items():
        n = len(discover_pairs(data_dir / name))
        if n != expected:
            raise SystemExit(f"V4 {name} has {n} pairs, expected {expected}")
    # Contamination guards
    if (ROOT / "data" / "processed" / "region_v2_experiment") in data_dir.parents or data_dir.name == "region_v2_experiment":
        raise SystemExit("Refusing to train V4 on V2 experiment data")
    for forbidden in (ROOT / "data" / "train", ROOT / "data" / "val", ROOT / "data" / "test"):
        if data_dir.resolve() == forbidden.resolve():
            raise SystemExit(f"Refusing to train V4 on {forbidden}")


def report_from_eval(eval_report) -> dict:
    return {
        "loss": round(eval_report.loss, 6),
        "scalp": {
            "dice": round(eval_report.scalp.dice, 6),
            "iou": round(eval_report.scalp.iou, 6),
            "precision": round(eval_report.scalp.precision, 6),
            "recall": round(eval_report.scalp.recall, 6),
        },
        "hair": {
            "dice": round(eval_report.hair.dice, 6),
            "iou": round(eval_report.hair.iou, 6),
            "precision": round(eval_report.hair.precision, 6),
            "recall": round(eval_report.hair.recall, 6),
        },
        "macro_dice": round(eval_report.macro_dice, 6),
        "macro_iou": round(eval_report.macro_iou, 6),
    }


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def per_image_metrics(model, split_dir: Path, size: int, device) -> list[dict]:
    """Evaluate each image independently at letterboxed `size`."""
    rows = []
    model.eval()
    for image_path, mask_path in discover_pairs(split_dir):
        from PIL import Image

        original = np.asarray(Image.open(image_path).convert("RGB"))
        gt = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
        pred, elapsed = predict_class_mask(model, original, size=size)
        cm = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64)
        for t in range(NUM_CLASSES):
            for p in range(NUM_CLASSES):
                cm[t, p] = int(np.logical_and(gt == t, pred == p).sum())
        per_class = metrics_from_confusion(cm)
        scalp = per_class[CLASS_SCALP]
        hair = per_class[CLASS_HAIR]
        rows.append(
            {
                "stem": image_path.stem,
                "inference_time": round(float(elapsed), 4),
                "scalp": {
                    "dice": round(scalp.dice, 6),
                    "iou": round(scalp.iou, 6),
                    "precision": round(scalp.precision, 6),
                    "recall": round(scalp.recall, 6),
                },
                "hair": {
                    "dice": round(hair.dice, 6),
                    "iou": round(hair.iou, 6),
                    "precision": round(hair.precision, 6),
                    "recall": round(hair.recall, 6),
                },
                "macro_dice": round((scalp.dice + hair.dice) / 2.0, 6),
                "macro_iou": round((scalp.iou + hair.iou) / 2.0, 6),
            }
        )
    return rows


def render_report(summary: dict) -> str:
    val = summary["best_validation"]
    test = summary["test"]
    lines = [
        "# Region V4 training report",
        "",
        f"Generated: {summary['finished_at']}",
        "",
        "> Experimental close-up scalp/hair segmentation on 39 labeled images. **Not** clinical accuracy.",
        "",
        "## Source dataset",
        "",
        "- ZIP: `data/region_v4/source/scalp_hair_39_labeled.zip`",
        "- Exactly **39** images",
        "- Masks: single-channel class IDs from `dataset/masks/*_mask.png` (1=scalp, 2=hair)",
        "- No V2 images, no 37 verified masks, no 500-image hair dataset",
        "",
        "## Class definitions",
        "",
        "- `0` background / excluded",
        "- `1` visible scalp",
        "- `2` individual hair strands",
        "",
        "## Split",
        "",
        f"- train: **{summary['counts']['train']}**",
        f"- validation: **{summary['counts']['val']}**",
        f"- test: **{summary['counts']['test']}**",
        f"- split seed: **{summary['split_seed']}**",
        "- Burst groups from Windows capture timestamps stay within one split (no cross-split leakage).",
        "",
        "## Architecture",
        "",
        "- SMP U-Net + ResNet18 (random encoder init)",
        f"- Training / inference resolution: **{summary['resolution']}**",
        "- Letterbox resize (aspect preserved)",
        "",
        "## Loss",
        "",
        "- 0.5 weighted Cross Entropy + 0.5 Dice",
        f"- CE class weights: `{summary['class_weights']}` = [background, scalp, hair]",
        "",
        "## Training parameters",
        "",
        f"- epochs (max): **{summary['max_epochs']}**",
        f"- early-stop patience: **{summary['patience']}**",
        f"- stopped epoch: **{summary['stopped_epoch']}**",
        f"- best epoch: **{summary['best_epoch']}**",
        f"- batch size: **{summary['batch_size']}**",
        f"- learning rate: **{summary['lr']}**",
        f"- seed: **{summary['train_seed']}**",
        f"- device: **{summary['device']}**",
        f"- duration seconds: **{round(summary['duration_seconds'], 1)}**",
        "",
        "## Best validation",
        "",
        f"- Scalp Dice: **{val['scalp']['dice']}**",
        f"- Hair Dice: **{val['hair']['dice']}**",
        f"- Macro Dice: **{val['macro_dice']}**",
        f"- checkpoint: `{summary['best_checkpoint']}`",
        "",
        "## Held-out test metrics (best checkpoint)",
        "",
        f"- Scalp Dice / IoU / Precision / Recall: "
        f"**{test['scalp']['dice']}** / **{test['scalp']['iou']}** / "
        f"**{test['scalp']['precision']}** / **{test['scalp']['recall']}**",
        f"- Hair Dice / IoU / Precision / Recall: "
        f"**{test['hair']['dice']}** / **{test['hair']['iou']}** / "
        f"**{test['hair']['precision']}** / **{test['hair']['recall']}**",
        f"- Macro Dice: **{test['macro_dice']}**",
        f"- Macro IoU: **{test['macro_iou']}**",
        "",
        "## Per-image test metrics",
        "",
        "| image | scalp Dice | hair Dice | macro Dice |",
        "|---|---:|---:|---:|",
    ]
    for row in summary["per_image_test"]:
        lines.append(
            f"| `{row['stem']}` | {row['scalp']['dice']:.4f} | "
            f"{row['hair']['dice']:.4f} | {row['macro_dice']:.4f} |"
        )
    lines += [
        "",
        "## Checkpoints",
        "",
        f"- `{summary['best_checkpoint']}`",
        f"- `{summary['final_checkpoint']}`",
        f"- V2 SHA-256 before: `{summary['v2_best_sha256_before']}`",
        f"- V2 SHA-256 after: `{summary['v2_best_sha256_after']}`",
        f"- V2 modified: **{summary['v2_best_modified']}**",
        "",
        "## Isolation",
        "",
        "- Django still uses `models/checkpoints/v2_best.pt` only.",
        "- V4 is not connected to `/analysis/` or `/api/region/v2/analyze/`.",
        "- Inference CLI: `python -m training.region.v4_infer --image <PATH>`",
        "",
        "## Limitations",
        "",
        "- Only 39 images from one labeling session / few capture bursts.",
        "- Test set is 9 images from a single later burst — useful for holdout, not broad generalization.",
        "- Background class is unused in these labels (0%).",
        "- Trained on CPU at 768² letterbox; thin strands remain hard.",
        "- Experimental computer-vision output. Not a diagnosis.",
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    assert_v4_ready(args.data_dir)
    if V4_BEST.name != "v4_best.pt" or V4_FINAL.name != "v4_final.pt":
        raise SystemExit("Refusing unexpected V4 checkpoint names")
    if V4_BEST.resolve() == V2_BEST.resolve():
        raise SystemExit("Refusing to overwrite V2 checkpoint path")

    v2_sha_before = sha256_file(V2_BEST)
    set_seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    train_dir = args.data_dir / "train"
    val_dir = args.data_dir / "val"
    test_dir = args.data_dir / "test"
    train_ds = RegionSegmentationDataset(
        train_dir, size=args.size, augment=True, rng=np.random.default_rng(args.seed)
    )
    val_ds = RegionSegmentationDataset(val_dir, size=args.size, augment=False)
    test_ds = RegionSegmentationDataset(test_dir, size=args.size, augment=False)

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    frequencies = train_frequencies(train_dir)
    class_weights = list(DEFAULT_CLASS_WEIGHTS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(encoder_weights=None).to(device)
    criterion = ComboLoss(class_weights=class_weights).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    extra_meta = {
        "kind": "region_v4",
        "seed": args.seed,
        "encoder_weights": None,
        "resolution": args.size,
        "classes": {"0": "background", "1": "scalp", "2": "hair"},
        "data_dir": str(args.data_dir.relative_to(ROOT)).replace("\\", "/"),
        "class_weights": class_weights,
    }

    print(f"Device: {device}")
    print(f"Train {len(train_ds)} | Val {len(val_ds)} | Test {len(test_ds)}")
    print(f"Resolution: {args.size}")
    print(f"Seed: {args.seed}")
    print(f"Class frequencies: {frequencies['percent']}")
    print(f"Class weights: {class_weights}")
    print(f"V2 SHA-256 (must stay unchanged): {v2_sha_before}")
    print("REGION V4 — experimental. Not clinical accuracy.")

    history = []
    best_macro = -1.0
    best_epoch = 0
    best_metrics = {}
    stale = 0
    started = time.perf_counter()
    stopped_epoch = args.epochs

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            running += float(loss.item())
        train_loss = running / max(len(train_loader), 1)
        val_report = evaluate_loader(model, val_loader, criterion, device)
        metrics = epoch_metrics(epoch, train_loss, val_report)
        history.append(metrics)
        print(json.dumps(metrics), flush=True)
        if val_report.macro_dice > best_macro + 1e-8:
            best_macro = val_report.macro_dice
            best_epoch = epoch
            best_metrics = metrics
            stale = 0
            save_checkpoint(V4_BEST, model, epoch, metrics, {**extra_meta, "kind": "v4_best"})
        else:
            stale += 1
        save_checkpoint(V4_FINAL, model, epoch, metrics, {**extra_meta, "kind": "v4_final"})
        if stale >= args.patience:
            stopped_epoch = epoch
            print(f"Early stopping at epoch {epoch} (patience={args.patience})", flush=True)
            break

    duration = time.perf_counter() - started
    best_model = load_checkpoint(V4_BEST, device=device, encoder_weights=None)
    test_report = evaluate_loader(best_model, test_loader, criterion, device)
    test_metrics = report_from_eval(test_report)
    per_image = per_image_metrics(best_model, test_dir, args.size, device)
    print("TEST", json.dumps(test_metrics), flush=True)

    val_visuals = visualize_v4_split(best_model, val_dir, VIZ_DIR / "val", "val", size=args.size)
    test_visuals = visualize_v4_split(best_model, test_dir, VIZ_DIR / "test", "test", size=args.size)

    v2_sha_after = sha256_file(V2_BEST)
    summary = {
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "counts": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "split_seed": 44,
        "train_seed": args.seed,
        "resolution": args.size,
        "max_epochs": args.epochs,
        "patience": args.patience,
        "stopped_epoch": stopped_epoch,
        "best_epoch": best_epoch,
        "device": str(device),
        "batch_size": args.batch_size,
        "lr": args.lr,
        "class_weights": class_weights,
        "train_class_frequencies": frequencies,
        "duration_seconds": duration,
        "best_checkpoint": str(V4_BEST.relative_to(ROOT)).replace("\\", "/"),
        "final_checkpoint": str(V4_FINAL.relative_to(ROOT)).replace("\\", "/"),
        "v4_best_sha256": sha256_file(V4_BEST),
        "v4_final_sha256": sha256_file(V4_FINAL),
        "v2_best_sha256_before": v2_sha_before,
        "v2_best_sha256_after": v2_sha_after,
        "v2_best_modified": v2_sha_before != v2_sha_after,
        "best_validation": best_metrics,
        "test": test_metrics,
        "per_image_test": per_image,
        "history": history,
        "visuals": {
            "val_count": len(val_visuals),
            "test_count": len(test_visuals),
            "val": val_visuals,
            "test": test_visuals,
        },
        "limitation": (
            "39-image experimental close-up set. Burst-grouped split. "
            "Not clinical accuracy. Not wired to Django."
        ),
    }
    if summary["v2_best_modified"]:
        raise SystemExit("V2 checkpoint was modified during V4 training — aborting report")

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (RUN_DIR / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(render_report(summary), encoding="utf-8")
    print(f"Wrote {V4_BEST}")
    print(f"Wrote {V4_FINAL}")
    print(f"Wrote {REPORT_PATH}")
    print("Django production remains models/checkpoints/v2_best.pt.")


if __name__ == "__main__":
    main()
