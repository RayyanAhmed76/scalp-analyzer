"""Train Region V2 baseline on the 60-image experiment split.

Uses the same U-Net+ResNet18 recipe as V1 (random encoder, 512, 0.5 CE + 0.5 Dice).
Writes models/checkpoints/v2_best.pt and v2_final.pt only.
Never overwrites V1 best.pt / final.pt.
Does not modify verified masks, V1 split, Django, frontend, or .env.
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
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.constants import INFERENCE_SIZE, NUM_CLASSES
from ml.model import load_checkpoint
from training.region.dataset import RegionSegmentationDataset, discover_pairs
from training.region.evaluate import evaluate_loader
from training.region.losses import ComboLoss
from training.region.model import create_model
from training.region.train import epoch_metrics, save_checkpoint, set_seed, train_frequencies
from training.region.visualize_v2 import is_extra_stem, visualize_v2_split

TRAIN_SEED = 60
V2_DATA = ROOT / "data" / "processed" / "region_v2_experiment"
CKPT_DIR = ROOT / "models" / "checkpoints"
V2_BEST = CKPT_DIR / "v2_best.pt"
V2_FINAL = CKPT_DIR / "v2_final.pt"
VIZ_DIR = ROOT / "outputs" / "visualizations" / "training_region_v2"
RUN_DIR = ROOT / "outputs" / "training" / "region_v2"
REPORT_PATH = ROOT / "docs" / "TRAINING_REGION_V2.md"
EXPECTED = {"train": 42, "val": 9, "test": 9}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train scalp/hair U-Net Region V2.")
    parser.add_argument("--data-dir", type=Path, default=V2_DATA)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--size", type=int, default=INFERENCE_SIZE)
    parser.add_argument("--seed", type=int, default=TRAIN_SEED)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_v2_split(data_dir: Path) -> None:
    for name, expected in EXPECTED.items():
        n = len(discover_pairs(data_dir / name))
        if n != expected:
            raise SystemExit(f"V2 {name} has {n} pairs, expected {expected}")
    if (data_dir / "train").resolve() == (ROOT / "data" / "train").resolve():
        raise SystemExit("Refusing to train on V1 data/train")


def subset_by_domain(dataset: RegionSegmentationDataset, extra: bool) -> Subset | None:
    indices = [
        i
        for i, (image_path, _) in enumerate(dataset.pairs)
        if is_extra_stem(image_path.stem) is extra
    ]
    if not indices:
        return None
    return Subset(dataset, indices)


def report_from_eval(eval_report) -> dict:
    return {
        "loss": round(eval_report.loss, 6),
        "n_images": None,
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


def evaluate_subset(model, dataset, criterion, device, batch_size: int, extra: bool) -> dict:
    subset = subset_by_domain(dataset, extra=extra)
    domain = "extra" if extra else "original37"
    if subset is None:
        return {
            "domain": domain,
            "n_images": 0,
            "note": "No images of this domain in the split.",
            "scalp": None,
            "hair": None,
            "macro_dice": None,
            "macro_iou": None,
        }
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False)
    metrics = report_from_eval(evaluate_loader(model, loader, criterion, device))
    metrics["domain"] = domain
    metrics["n_images"] = len(subset)
    return metrics


def render_report(summary: dict) -> str:
    val = summary["best_validation"]
    test = summary["test"]
    orig = summary["test_original37"]
    extra = summary["test_extra"]
    freq = summary["train_class_frequencies"]
    v1 = summary.get("v1_comparison") or {}
    lines = [
        "# Region V2 training report",
        "",
        f"Generated: {summary['finished_at']}",
        "",
        "> Small experimental baseline (9 val / 9 test). **Not** clinical accuracy.",
        "",
        "## 1. Dataset composition",
        "",
        "- Combined experiment: **60** images",
        "- 37 original verified target-domain close-ups (copied, not modified)",
        "- 23 SAFE converted extra samples only",
        "- Source layout: `data/processed/region_v2_experiment/`",
        "",
        "## 3. Train / val / test split",
        "",
        f"- train: **{summary['counts']['train']}**",
        f"- validation: **{summary['counts']['val']}**",
        f"- test: **{summary['counts']['test']}**",
        f"- split seed: **{summary['split_seed']}**",
        "",
        "## 4. Model",
        "",
        "- SMP U-Net + ResNet18 (random init)",
        "",
        f"## 11. Best epoch",
        "",
        f"- **{summary['best_epoch']}** (validation macro Dice = {val['macro_dice']})",
        f"- checkpoint: `{summary['best_checkpoint']}`",
        "",
        "## 14. Test metrics (best checkpoint)",
        "",
        f"- Scalp Dice: **{test['scalp']['dice']}**",
        f"- Hair Dice: **{test['hair']['dice']}**",
        f"- Macro Dice: **{test['macro_dice']}**",
        "",
        "## Active application",
        "",
        "- Django uses `models/checkpoints/v2_best.pt` only.",
        "- V1 and V3 checkpoints are not part of this production tree.",
        f"- Historical note: {v1.get('note', '')}",
        "",
    ]
    return "\n".join(lines)


def extra_split_counts(data_dir: Path) -> dict[str, int]:
    out = {}
    for name in EXPECTED:
        pairs = discover_pairs(data_dir / name)
        out[name] = sum(1 for image_path, _ in pairs if is_extra_stem(image_path.stem))
    return out


def main() -> None:
    args = parse_args()
    assert_v2_split(args.data_dir)
    if V2_BEST.name != "v2_best.pt" or V2_FINAL.name != "v2_final.pt":
        raise SystemExit("Refusing unexpected V2 checkpoint names")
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
    class_weights = None  # explicit: no extra weighting for V2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(encoder_weights=None).to(device)
    criterion = ComboLoss(class_weights=class_weights).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    extra_meta = {
        "kind": "region_v2",
        "seed": args.seed,
        "encoder_weights": None,
        "resolution": args.size,
        "classes": {"0": "background", "1": "scalp", "2": "hair"},
        "data_dir": str(args.data_dir.relative_to(ROOT)).replace("\\", "/"),
    }

    print(f"Device: {device}")
    print(f"Train {len(train_ds)} | Val {len(val_ds)} | Test {len(test_ds)}")
    print(f"Seed: {args.seed}")
    print(f"Class frequencies: {frequencies['percent']}")
    print("Class weights: none")
    print(f"Existing v2_best.pt SHA-256: {v2_sha_before}")
    print("This is a small experimental baseline. Not clinical accuracy.")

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
            save_checkpoint(V2_BEST, model, epoch, metrics, {**extra_meta, "kind": "v2_best"})
        else:
            stale += 1
        save_checkpoint(V2_FINAL, model, epoch, metrics, {**extra_meta, "kind": "v2_final"})
        if stale >= args.patience:
            stopped_epoch = epoch
            print(f"Early stopping at epoch {epoch} (patience={args.patience})", flush=True)
            break
    duration = time.perf_counter() - started

    best_model = load_checkpoint(V2_BEST, device=device, encoder_weights=None)
    test_report = evaluate_loader(best_model, test_loader, criterion, device)
    test_metrics = report_from_eval(test_report)
    test_original = evaluate_subset(
        best_model, test_ds, criterion, device, args.batch_size, extra=False
    )
    test_extra = evaluate_subset(
        best_model, test_ds, criterion, device, args.batch_size, extra=True
    )
    print("TEST", json.dumps(test_metrics), flush=True)
    print("TEST_ORIGINAL37", json.dumps(test_original), flush=True)
    print("TEST_EXTRA", json.dumps(test_extra), flush=True)

    val_visuals = visualize_v2_split(best_model, val_dir, VIZ_DIR / "val", "val", size=args.size)
    test_visuals = visualize_v2_split(best_model, test_dir, VIZ_DIR / "test", "test", size=args.size)

    extra_counts = extra_split_counts(args.data_dir)
    summary = {
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "counts": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "extra_counts": extra_counts,
        "split_seed": 60,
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
        "best_checkpoint": str(V2_BEST.relative_to(ROOT)).replace("\\", "/"),
        "final_checkpoint": str(V2_FINAL.relative_to(ROOT)).replace("\\", "/"),
        "v2_best_sha256": sha256_file(V2_BEST),
        "best_validation": best_metrics,
        "test": test_metrics,
        "test_original37": test_original,
        "test_extra": test_extra,
        "v1_comparison": {
            "note": "V1 checkpoints were removed from this V2-only production tree.",
            "v2_scalp_dice": test_metrics["scalp"]["dice"],
            "v2_hair_dice": test_metrics["hair"]["dice"],
            "v2_macro_dice": test_metrics["macro_dice"],
            "v1_scalp_dice": None,
            "v1_hair_dice": None,
            "v1_macro_dice": None,
            "delta_scalp_dice": None,
            "delta_hair_dice": None,
            "delta_macro_dice": None,
        },
        "history": history,
        "visuals": {
            "val_count": len(val_visuals),
            "test_count": len(test_visuals),
            "compare_count": 0,
            "val": val_visuals,
            "test": test_visuals,
            "compare_v1_v2": [],
        },
        "limitation": (
            "Small experimental baseline. Extra images are train-heavy (22/1/0). "
            "Not clinical accuracy."
        ),
        "v1_best_sha256_before": None,
        "v1_best_sha256": None,
        "v1_best_modified": False,
    }
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (RUN_DIR / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(render_report(summary), encoding="utf-8")
    print(f"Wrote {V2_BEST}")
    print(f"Wrote {V2_FINAL}")
    print(f"Wrote {REPORT_PATH}")
    print("Active application checkpoint remains models/checkpoints/v2_best.pt.")


if __name__ == "__main__":
    main()
