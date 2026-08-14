# scalp-region-ai

Independent Django + PyTorch app for **visible scalp** and **visible hair** semantic segmentation.

Active model: **Region V2** (`models/checkpoints/v2_best.pt`).

## What it does

Accept a highly zoomed-in scalp photograph and predict two independent pixel masks:

1. **Scalp** — visible / exposed scalp skin only (green overlay)
2. **Hair** — all visible hair fibers as one combined class (blue overlay)

It does **not** detect dandruff, oiliness, redness, disease, or hair-loss severity. Pixel coverage is an image measurement, not a medical score or diagnosis.

Classes: `0` background, `1` scalp, `2` hair.

Architecture: **U-Net + ResNet18** (`segmentation_models_pytorch`).

## Layout

```
scalp-region-ai/
  analysis/          Django app (V2 page + analyze API)
  ml/                runtime model + inference
  training/region/   V2 train / eval / infer helpers
  models/checkpoints/v2_best.pt
  data/processed/region_v2_experiment/
  templates/analysis/v2.html
  static/            CSS + JS
  tests/
```

## Installation

Python 3.11+. From this directory:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python manage.py migrate
```

## Run Django

```bash
python manage.py runserver
```

Open http://127.0.0.1:8000/analysis/

### Flow

1. **Upload Image** or **Use Camera** → Capture
2. Click **Analyze**
3. View original + scalp/hair overlays
4. Toggle Scalp / Hair, adjust opacity, Reset / Clear, or **New Image**

There is no annotation, correction, or training UI in the user-facing app.

API: `POST /api/region/v2/analyze/` (always uses `v2_best.pt`).

## Inference CLI

```bash
python -m training.region.v2_infer --image path\to\photo.jpg
```

## Tests

```bash
python -m pytest -q
```

## Documentation

- `docs/MODEL_ARCHITECTURE.md`
- `docs/INFERENCE.md`
- `docs/DJANGO_API.md`
- `docs/FRONTEND.md`
- `docs/TRAINING_REGION_V2.md` (historical V2 experiment)
