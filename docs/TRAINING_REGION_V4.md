# Region V4 training report

Generated: 2026-08-14T18:12:39.714912+00:00

> Experimental close-up scalp/hair segmentation on 39 labeled images. **Not** clinical accuracy.

## Source dataset

- ZIP: `data/region_v4/source/scalp_hair_39_labeled.zip`
- Exactly **39** images
- Masks: single-channel class IDs from `dataset/masks/*_mask.png` (1=scalp, 2=hair)
- No V2 images, no 37 verified masks, no 500-image hair dataset

## Class definitions

- `0` background / excluded
- `1` visible scalp
- `2` individual hair strands

## Split

- train: **24**
- validation: **6**
- test: **9**
- split seed: **44**
- Burst groups from Windows capture timestamps stay within one split (no cross-split leakage).

## Architecture

- SMP U-Net + ResNet18 (random encoder init)
- Training / inference resolution: **768**
- Letterbox resize (aspect preserved)

## Loss

- 0.5 weighted Cross Entropy + 0.5 Dice
- CE class weights: `[0.2, 1.4, 2.2]` = [background, scalp, hair]

## Training parameters

- epochs (max): **40**
- early-stop patience: **8**
- stopped epoch: **19**
- best epoch: **11**
- batch size: **1**
- learning rate: **0.0001**
- seed: **44**
- device: **cpu**
- duration seconds: **2982.0**

## Best validation

- Scalp Dice: **0.961044**
- Hair Dice: **0.837254**
- Macro Dice: **0.899149**
- checkpoint: `models/checkpoints/v4_best.pt`

## Held-out test metrics (best checkpoint)

- Scalp Dice / IoU / Precision / Recall: **0.954429** / **0.912831** / **0.937422** / **0.972065**
- Hair Dice / IoU / Precision / Recall: **0.77535** / **0.63312** / **0.836193** / **0.722761**
- Macro Dice: **0.86489**
- Macro IoU: **0.772976**

## Per-image test metrics

| image | scalp Dice | hair Dice | macro Dice |
|---|---:|---:|---:|
| `WIN_20260814_18_47_12_Pro` | 0.9568 | 0.7625 | 0.8597 |
| `WIN_20260814_18_47_17_Pro` | 0.9539 | 0.6054 | 0.7796 |
| `WIN_20260814_18_47_21_Pro` | 0.9304 | 0.4945 | 0.7124 |
| `WIN_20260814_18_47_24_Pro` | 0.9678 | 0.8336 | 0.9007 |
| `WIN_20260814_18_47_25_Pro` | 0.9635 | 0.8065 | 0.8850 |
| `WIN_20260814_18_47_26_Pro` | 0.9550 | 0.8382 | 0.8966 |
| `WIN_20260814_18_47_28_Pro` | 0.9427 | 0.8047 | 0.8737 |
| `WIN_20260814_18_47_29_Pro` | 0.9681 | 0.8607 | 0.9144 |
| `WIN_20260814_18_47_31_Pro` | 0.9641 | 0.8432 | 0.9037 |

## Checkpoints

- `models/checkpoints/v4_best.pt`
- `models/checkpoints/v4_final.pt`
- V2 SHA-256 before: `4702023eca7e9e9aafbdaf82dc334815e4c8a4139454c897ed0dae43c2757f35`
- V2 SHA-256 after: `4702023eca7e9e9aafbdaf82dc334815e4c8a4139454c897ed0dae43c2757f35`
- V2 modified: **False**

## Isolation

- Django still uses `models/checkpoints/v2_best.pt` only.
- V4 is not connected to `/analysis/` or `/api/region/v2/analyze/`.
- Inference CLI: `python -m training.region.v4_infer --image <PATH>`

## Limitations

- Only 39 images from one labeling session / few capture bursts.
- Test set is 9 images from a single later burst — useful for holdout, not broad generalization.
- Background class is unused in these labels (0%).
- Trained on CPU at 768² letterbox; thin strands remain hard.
- Experimental computer-vision output. Not a diagnosis.

