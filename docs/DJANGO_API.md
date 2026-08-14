# Django API

Independent Django project. Own database (`db.sqlite3` by default). Own media root.

## Endpoint

`POST /api/analyze/`

`multipart/form-data` field: `image=<file>`

### Success (200)

```json
{
  "analysis_id": "uuid",
  "status": "completed",
  "original_image_url": "...",
  "scalp_mask_url": "...",
  "hair_mask_url": "...",
  "overlay_url": "...",
  "scalp_coverage": 12.3,
  "hair_coverage": 40.1,
  "inference_time": 0.25
}
```

`scalp_mask_url` and `hair_mask_url` are separate files. The UI must not rely on a flattened overlay alone.

### Errors

| HTTP | `error` | When |
|-----:|---------|------|
| 400 | `missing_image` | no file |
| 400 | `invalid_image` | unreadable / too small |
| 400 | `unsupported_format` | bad extension or MIME |
| 400 | `oversized_image` | over size or pixel limit |
| 503 | `model_unavailable` | no trained checkpoint |
| 500 | `inference_failure` | model ran but failed |

## Pages

| URL | Purpose |
|-----|---------|
| `GET /` | upload + camera |
| `GET /result/<uuid>/` | independent layer viewer |

## Upload validation

- declared MIME
- file extension
- Pillow verify + load
- maximum bytes (`MAX_UPLOAD_BYTES`, default 10 MB)
- maximum pixels (`MAX_IMAGE_PIXELS`, default 16e6)
- stored under a UUID path; original filename is discarded

## Model

`analysis.Analysis` stores paths to generated files, not dense mask arrays.

Coverage fields are pixel percentages, not medical scores.
