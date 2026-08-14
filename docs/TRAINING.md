# Training

Do **not** train during the dataset audit phase.

Do **not** train until verified 3-class masks exist and you explicitly approve training after reviewing the audit.

## Gate

`python -m training.region.train` exits with `NOT_READY_FOR_TRAINING` unless `data/DATASET_READY.json` says `READY_FOR_TRAINING`.

`data/DATASET_READY.json` is written only after the 37-image QC and 25/6/6 split are approved. Re-running the splitter does not unlock training by itself.

Region V1 baseline results: `docs/TRAINING_REGION_V1.md`.

## Region V1 baseline

| Setting | Value |
|---------|--------|
| Architecture | U-Net + ResNet18 |
| Resolution | 512 × 512, aspect ratio preserved |
| Image resize | bilinear |
| Mask resize | nearest neighbor |
| Loss | 0.5 Cross Entropy + 0.5 Dice |
| Class weights | only if analysis shows significant imbalance |
| Augmentation | horizontal flip, small rotation, mild scale, brightness, contrast, mild color |
| Encoder weights | none (random initialization) |
| Epochs | 50, early stopping patience 10 |
| Selection | best validation macro Dice |
| Seed | 37 |

Spatial transforms are applied to image and mask together.

## Command

```bash
python -m training.region.train --epochs 50 --patience 10 --batch-size 4 --size 512 --seed 37
```

## Metrics (not pixel accuracy)

Reported separately for scalp and hair:

- Dice
- IoU
- precision
- recall

Also:

- macro Dice (scalp + hair)
- macro IoU
- training loss
- validation loss
- test loss (`training/region/evaluate.py`)

Background-dominated pixel accuracy is not the primary metric.

## Checkpoints

Saved only once training runs:

- `models/checkpoints/best.pt` — best validation macro Dice
- `models/checkpoints/final.pt` — last epoch
