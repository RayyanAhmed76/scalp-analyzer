# Region V2 training report

Generated: 2026-08-13T15:42:55.798609+00:00

> Small experimental baseline (9 val / 9 test). **Not** clinical accuracy.

## 1. Dataset composition

- Combined experiment: **60** images
- 37 original verified target-domain close-ups (copied, not modified)
- 23 SAFE converted extra samples only
- `REQUIRES_REVIEW` (11) and `NOT_USABLE` (16) were **not** used
- 500-image dermoscopic hair dataset was **not** used
- 319 scalp-data review images were **not** used
- Source layout: `data/processed/region_v2_experiment/`
- Original 37-image V1 dataset and `data/train|val|test` were **not** modified

## 2. Conversion provenance

The 23 extra masks are **converted** 0/1/2 labels from audited 3-level
(0 / 128 / 255) ZIP masks. Recipes were chosen per-image (R1 or R2), not globally.

- R1: `0→background`, `128→scalp`, `255→hair`
- R2: hair = `{128,255}`; scalp = enclosed-zero holes inside hair (`binary_fill_holes`)
- R2 SAFE: `extra__a3__Male__1__top_1`, `extra__a3__Male__9__top_9`
- Remaining 21 SAFE extras: R1
- Extra photos are mostly **1920×1080 whole-head** images, unlike the original close-up domain
- Staging manifest: `data/processed/region_v2_candidates/manifest.json`

## 3. Train / val / test split

- train: **42**
- validation: **9**
- test: **9**
- split seed: **60**
- extra-domain mix: train **22** / val **1** / test **0**

Limitation: extra images are train-heavy (22 / 1 / 0 in the approved split).
The 9-image V2 test set contains **no** extra-domain images, so extra-domain
generalization is not measured on test.

See `docs/REGION_V2_DATASET_SPLIT.md`.

## 4. Model

- SMP U-Net (semantic segmentation, 3 classes)

## 5. Encoder

- ResNet18

## 6. Initialization

- Random encoder weights (`encoder_weights=None`)
- No pretrained download
- Same recipe as Region V1 for comparability

## 7. Resolution

- 512 × 512 letterbox (aspect ratio preserved)
- Image resize: bilinear
- Mask resize: nearest-neighbor

## 8. Loss

- 0.5 Cross Entropy + 0.5 Dice
- Train pixel mix: background 59.8944%, scalp 11.892%, hair 28.2136%
- Class weights: **none**

No additional class weighting was applied for this experiment.

## 9. Augmentation

Same moderate V1 ops (identical spatial transforms on image and mask):

- horizontal flip (p=0.5)
- small rotation (±12°)
- modest scale (0.9–1.1)
- brightness / contrast (0.9–1.1)
- mild color variation (0.95–1.05)

## 10. Epochs

- max epochs: **50**
- early stopping patience: **10** (validation macro Dice)
- stopped at epoch: **26**
- training seed: **60**
- device: **cpu**
- batch size: **4**
- learning rate: **0.0001**

## 11. Best epoch

- **16** (validation macro Dice = 0.650214)
- checkpoint: `models/checkpoints/v2_best.pt`
- final checkpoint: `models/checkpoints/v2_final.pt`
- V1 `models/checkpoints/best.pt` SHA-256 unchanged: `710748b96dddb31bdbe63c64b42e4c83b02819cb28d9ece98c6c36150bf381a8`

## 12. Training duration

- **2078.5 seconds** (34.6 minutes)

## 13. Validation metrics (best checkpoint)

- train loss at best epoch: **0.311229**
- validation loss: **0.404577**

| Class | Dice | IoU | Precision | Recall |
|---|---:|---:|---:|---:|
| scalp | 0.461835 | 0.300251 | 0.369706 | 0.615121 |
| hair | 0.838592 | 0.722048 | 0.900157 | 0.784909 |
| **macro** | **0.650214** | **0.511149** | — | — |

## 14. Test metrics (best checkpoint)

- test loss: **0.459908**
- test images: **9**

TEST SCALP:

- Dice: **0.548414**
- IoU: **0.377804**
- precision: **0.600152**
- recall: **0.504889**

TEST HAIR:

- Dice: **0.81354**
- IoU: **0.685687**
- precision: **0.911134**
- recall: **0.734831**

TEST MACRO:

- Dice: **0.680977**
- IoU: **0.531745**

### A. Original 37-image-domain test samples

- n = **9**

- scalp Dice / IoU / P / R: **0.548414** / 0.377804 / 0.600152 / 0.504889
- hair Dice / IoU / P / R: **0.81354** / 0.685687 / 0.911134 / 0.734831
- macro Dice / IoU: **0.680977** / 0.531745

### B. Extra-domain test samples

- n = **0**

- **None.** The approved V2 split put 0 extra images in test
  (22 extra train / 1 extra val / 0 extra test).
- Extra-domain test metrics are therefore not available.

## 15. V1 vs V2 comparison

V1 numbers below are the published Region V1 test scores on the 6-image V1 test split.
V2 test scores are on the **different** 9-image V2 test split (all original-domain).
Splits are not identical, so this is an experiment-level comparison, not a paired test.

| | V1 test | V2 test | Δ (V2 − V1) |
|---|---:|---:|---:|
| Scalp Dice | 0.255 | 0.548414 | 0.293414 |
| Hair Dice | 0.87 | 0.81354 | -0.05646 |
| Macro Dice | 0.563 | 0.680977 | 0.117977 |

Do not read these deltas as clinical improvement.

## 16. Visual comparison

V2 five-panels (Original | GT | Predicted scalp | Predicted hair | Combined):
`outputs/visualizations/training_region_v2/` (9 val + 9 test).

V1 vs V2 four-panels on original-domain V2 val/test images:
`outputs/visualizations/training_region_v2/compare_v1_v2/` (17).

Scalp = green. Hair = blue.

## 17. Limitations

- 9-image val/test sets are small; metrics are unstable.
- Extra images are 1920×1080 whole-head photos mixed with close-up target-domain shots.
- Extra masks are converted 3-level labels, not newly painted 0/1/2 annotations.
- Extra samples are train-heavy (22/1/0); test cannot measure extra-domain performance.
- Encoder was randomly initialized; no ImageNet pretraining.
- V1 checkpoint was not overwritten and is not replaced in Django.
- V2 is **not** wired into production inference.
- Pixel coverage is an image measurement, not a severity score or diagnosis.

## Protected paths

- V1 best.pt SHA-256 before: `710748b96dddb31bdbe63c64b42e4c83b02819cb28d9ece98c6c36150bf381a8`
- V1 best.pt SHA-256 after: `710748b96dddb31bdbe63c64b42e4c83b02819cb28d9ece98c6c36150bf381a8`
- V1 best.pt modified: **False**
