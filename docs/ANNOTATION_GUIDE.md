# Annotation guide

This project needs **new** pixel-level masks. Old scalp-condition labels must not be reused.

## Goal

For each selected close-up scalp photograph, create one 3-class mask:

| Value | Class | Include | Exclude |
|------:|-------|---------|---------|
| 0 | background | out-of-frame, tools, clothing, anything else | — |
| 1 | scalp | visible / exposed scalp skin, including skin seen between hairs | hidden scalp, shadows mistaken for skin, flakes, redness maps, “healthy scalp” stamps |
| 2 | hair | every visible hair fiber, dense or sparse, as **one** combined class | dandruff, sebum, flakes, individual-instance IDs |

This is semantic segmentation, not instance segmentation. Overlapping hairs are still class 2.

## What you must not do

- Do not union dandruff / oiliness / redness / sebum polygons into a scalp mask.
- Do not treat `Clear_scalp` or `Healthy Scalp` as a full-region scalp mask.
- Do not infer scalp that is covered by hair.
- Do not label dandruff as hair.
- Do not label flakes as scalp.
- Do not label shadows as scalp.

If a hair strand crosses visible scalp:

- hair pixels = `2`
- remaining visible skin pixels = `1`

## Phase 1 starting set (current)

Use **only** the 37 photographs in `data/raw/scalp/scalp-Forked.coco.zip`.

Do **not** annotate the 319 `scalp-data` images yet.
Do **not** manually annotate the 500-image hair-mask dataset.
Do **not** convert old COCO condition labels.
Do **not** build train/val/test splits yet.
Do **not** train yet.

Django annotator:

```bash
python manage.py prepare_annotation_pool
python manage.py runserver
```

Open http://127.0.0.1:8000/annotate/

The 37 images appear in the left-hand queue. Paint new scalp/hair masks, then click **Mark VERIFIED**.

Verified files:

```
data/annotations/verified/images/<stem>.<ext>
data/annotations/verified/masks/<stem>.png
data/annotations/verified/manifest.json
```

After this 37-image set is approved, a later expansion may use `scalp-data` (319). That archive stays untouched for now.

## Recommended tools

Use any editor that can export a class-id PNG or a polygon set you can rasterize:

- [CVAT](https://www.cvat.ai/) — brush / polygon, export PNG mask
- [LabelMe](https://github.com/wkentaro/labelme) — polygons named exactly `scalp` and `hair`
- [Label Studio](https://labelstud.io/) — semantic segmentation

Class names in the tool must be literally `scalp` and `hair`.

## Export format for this repo

```
data/annotations/verified/images/<stem>.jpg
data/annotations/verified/masks/<stem>.png
```

Mask PNG:

- mode `L` (8-bit)
- values `{0, 1, 2}` only
- same width and height as the image

## Visual QC before accepting a mask

Open original, mask, and overlay. Confirm:

- visible scalp is green (class 1)
- visible hair is blue (class 2), including thin strands
- dense hair is included, not only sparse fibers
- background is 0
- dandruff is not hair
- shadows are not scalp
- skin artifacts are not hair

```bash
python scripts/visualize_annotations.py
```

Verified 3-class panels are written to `outputs/visualizations/verified_3class/`.

## Splits (only after enough verified masks)

70% train / 15% validation / 15% test.

Near-duplicates and same-session frames stay in the same split where practical.

```bash
python scripts/prepare_dataset.py --build-splits
```

This writes `data/DATASET_READY.json` only when validation passes. Training refuses to start without that flag.
