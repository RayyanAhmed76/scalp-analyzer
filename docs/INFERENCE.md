# Inference

```bash
python -m training.region.infer --image path/to/photo.jpg
```

Writes:

```
outputs/inference/<image_name>/
  01_original.jpg
  02_class_mask.png
  03_scalp_mask.png
  04_hair_mask.png
  05_overlay.jpg
  summary.json
```

`03_scalp_mask.png` and `04_hair_mask.png` are independent 0/255 images so the frontend can toggle layers.

## summary.json

- original width / height
- inference resolution
- scalp pixel count and percentage
- hair pixel count and percentage
- inference time (seconds)

These are image-pixel measurements only. They are **not**:

- severity
- diagnosis
- medical assessment

## Model availability

If `models/checkpoints/best.pt` and `final.pt` are missing, the CLI prints `MODEL_UNAVAILABLE` and exits. Django returns HTTP 503 `model_unavailable`.

No pretrained encoder weights are downloaded at inference time.
