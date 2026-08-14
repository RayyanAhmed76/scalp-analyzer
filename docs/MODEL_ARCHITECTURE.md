# Model architecture

CNN semantic segmentation. Not object detection, not image classification, not an ANN-only MLP, not instance segmentation.

```
Input RGB image
    → letterbox to 512×512 (bilinear, aspect ratio preserved)
    → ResNet18 encoder
    → U-Net decoder
    → 3-class logits at each pixel
```

## Classes

| ID | Name |
|---:|------|
| 0 | background |
| 1 | scalp |
| 2 | hair |

## Implementation

`segmentation_models_pytorch.Unet`

- `encoder_name="resnet18"`
- `encoder_weights=None` by default (no automatic pretrained download)
- `in_channels=3`
- `classes=3`

Code:

- `ml/model.py` — runtime builder / checkpoint load
- `training/region/model.py` — training factory

## What the model does not predict

Dandruff, oiliness, redness, pimples, sebum, disease, hair-loss severity, or per-strand instances.

Those belong to other projects.

## Checkpoints

Created only after training actually starts:

- `models/checkpoints/best.pt`
- `models/checkpoints/final.pt`

Each checkpoint is paired with a `.json` sidecar recording epoch, losses, and per-class Dice / IoU.
