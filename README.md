# scalp-region-ai

Independent Django + PyTorch app for **visible scalp** and **visible hair** semantic segmentation.

**Production primary:** Region V4 (`models/checkpoints/v4_best.pt`)  
**Rollback backup:** Region V2 (`models/checkpoints/v2_best.pt`) — kept intact

## Run Django

```bash
python manage.py runserver
```

Open http://127.0.0.1:8000/analysis/

- Frontend API (default): `POST /api/region/v4/analyze/`
- V2 backup API: `POST /api/region/v2/analyze/` (not used by UI while `ACTIVE_REGION_MODEL=v4`)

Emergency rollback: set `ACTIVE_REGION_MODEL=v2` and restart the app process.  
Details: `docs/PRODUCTION_REGION_V4.md`

## CLI

```bash
python -m training.region.v4_infer --image path\to\photo.jpg
python -m training.region.v2_infer --image path\to\photo.jpg
```

## Tests

```bash
python -m pytest -q
```
