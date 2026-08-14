# Production: Region V4 primary (V2 backup)

## Active production path

```
/analysis/
    ↓
POST /api/region/v4/analyze/   (when ACTIVE_REGION_MODEL=v4)
    ↓
analysis.v4_services.analyze_v4_upload
    ↓
models/checkpoints/v4_best.pt
```

Settings:

- `ACTIVE_REGION_MODEL=v4` (default)
- `CHECKPOINT_V4_BEST` → `models/checkpoints/v4_best.pt`
- `CHECKPOINT_V2_BEST` → `models/checkpoints/v2_best.pt` (backup only)
- `INFERENCE_SIZE=768` for V4
- `V2_INFERENCE_SIZE=512` for the intact V2 backup path

## Privacy

`POST /api/region/v4/analyze/` writes the upload only to a system temp file, runs inference, returns base64 images in JSON, then deletes the temp file(s) in a `finally` block — including on failure.

It does **not** save user uploads into `data/`, `outputs/`, `media/`, or training datasets.

## Intact V2 backup

These remain available and unmodified:

- Checkpoint: `models/checkpoints/v2_best.pt`
- Service: `analysis/v2_services.py`
- API: `POST /api/region/v2/analyze/`
- CLI: `python -m training.region.v2_infer --image <PATH>`

The primary frontend does **not** call the V2 API while `ACTIVE_REGION_MODEL=v4`.

## Rollback to V2 (no retrain, no checkpoint changes)

1. Set environment variable:

   ```bash
   export ACTIVE_REGION_MODEL=v2
   # Windows PowerShell:
   # $env:ACTIVE_REGION_MODEL="v2"
   ```

2. Restart only the app process (do **not** change Nginx):

   ```bash
   sudo systemctl restart scalp-analyzer
   ```

3. Confirm `/analysis/` injects:

   ```text
   window.SCALP_ANALYSIS_API = "/api/region/v2/analyze/";
   window.SCALP_ACTIVE_MODEL = "v2";
   ```

4. Hard-refresh the browser.

To return to V4:

```bash
export ACTIVE_REGION_MODEL=v4
sudo systemctl restart scalp-analyzer
```

## Deploy checklist (after code pull)

```bash
python manage.py check
python manage.py collectstatic --noinput
sudo systemctl restart scalp-analyzer
sudo systemctl status scalp-analyzer
curl -I http://127.0.0.1/analysis/
```

Public check: `http://13.201.134.68/analysis/`

Do not restart Nginx unless its config changed (it should not for this promotion).
