# Region V4 dataset

Generated: 2026-08-14T17:18:13.435390+00:00

## Source

- ZIP: `data/region_v4/source/scalp_hair_39_labeled.zip`
- ZIP SHA-256: `a05988a1d97ccdd31b4fe83493293debf39597f3e9380f8b993f430905bca9f6`
- Images used: **39** (exactly the ZIP contents)
- No V2 images, no 37 verified masks, no 500-image hair dataset.

## Mask conversion method

The ZIP already contains single-channel class masks at `dataset/masks/*_mask.png`.
Those files use mode `L` with class IDs `1=scalp`, `2=hair` (no `0` in this set).
They appear black in ordinary image viewers because the pixel values are 1 and 2,
not visualization colors. Previews under `dataset/previews/` are QC visuals only
and were **not** used to invent labels.

Conversion steps:
1. Read each ZIP mask as uint8 single-channel.
2. Verify values ⊆ {0,1,2} and dimensions match the original image.
3. Write identical class maps to `data/region_v4/masks/<stem>.png`.
4. Copy originals to `data/region_v4/images/<stem>.jpg`.

## Class definitions

- `0` background / excluded (unused in these 39 masks)
- `1` visible scalp
- `2` individual hair strands

## Validation summary

- total images: **39**
- valid masks: **39**
- invalid masks: **0**
- average scalp %: **80.9303**
- average hair %: **19.0697**
- average background %: **0.0**

## Per-image coverage

| image | size | bg % | scalp % | hair % |
|---|---|---:|---:|---:|
| `WIN_20260814_17_38_15_Pro.jpg` | 1920×1080 | 0.00 | 80.64 | 19.36 |
| `WIN_20260814_17_38_25_Pro.jpg` | 1920×1080 | 0.00 | 82.53 | 17.47 |
| `WIN_20260814_17_38_27_Pro.jpg` | 1920×1080 | 0.00 | 81.94 | 18.06 |
| `WIN_20260814_17_38_28_Pro.jpg` | 1920×1080 | 0.00 | 82.20 | 17.80 |
| `WIN_20260814_17_38_30_Pro.jpg` | 1920×1080 | 0.00 | 80.59 | 19.41 |
| `WIN_20260814_17_38_32_Pro.jpg` | 1920×1080 | 0.00 | 80.13 | 19.87 |
| `WIN_20260814_17_38_33_Pro.jpg` | 1920×1080 | 0.00 | 81.08 | 18.92 |
| `WIN_20260814_17_38_40_Pro.jpg` | 1920×1080 | 0.00 | 80.35 | 19.65 |
| `WIN_20260814_17_38_46_Pro.jpg` | 1920×1080 | 0.00 | 79.30 | 20.70 |
| `WIN_20260814_17_38_50_Pro.jpg` | 1920×1080 | 0.00 | 81.02 | 18.98 |
| `WIN_20260814_17_38_55_Pro.jpg` | 1920×1080 | 0.00 | 80.10 | 19.90 |
| `WIN_20260814_17_39_14_Pro.jpg` | 1920×1080 | 0.00 | 80.32 | 19.68 |
| `WIN_20260814_17_39_17_Pro.jpg` | 1920×1080 | 0.00 | 79.05 | 20.95 |
| `WIN_20260814_17_39_21_Pro.jpg` | 1920×1080 | 0.00 | 80.21 | 19.79 |
| `WIN_20260814_17_39_24_Pro.jpg` | 1920×1080 | 0.00 | 80.99 | 19.01 |
| `WIN_20260814_17_39_25_Pro.jpg` | 1920×1080 | 0.00 | 81.04 | 18.96 |
| `WIN_20260814_17_39_32_Pro.jpg` | 1920×1080 | 0.00 | 80.92 | 19.08 |
| `WIN_20260814_17_39_45_Pro.jpg` | 1920×1080 | 0.00 | 81.26 | 18.74 |
| `WIN_20260814_17_39_50_Pro.jpg` | 1920×1080 | 0.00 | 81.52 | 18.48 |
| `WIN_20260814_17_39_58_Pro.jpg` | 1920×1080 | 0.00 | 81.70 | 18.30 |
| `WIN_20260814_17_40_00_Pro.jpg` | 1920×1080 | 0.00 | 80.33 | 19.67 |
| `WIN_20260814_17_40_03_Pro.jpg` | 1920×1080 | 0.00 | 79.24 | 20.76 |
| `WIN_20260814_17_40_07_Pro.jpg` | 1920×1080 | 0.00 | 80.37 | 19.63 |
| `WIN_20260814_17_40_10_Pro.jpg` | 1920×1080 | 0.00 | 80.70 | 19.30 |
| `WIN_20260814_17_40_17_Pro.jpg` | 1920×1080 | 0.00 | 81.13 | 18.87 |
| `WIN_20260814_17_40_19_Pro.jpg` | 1920×1080 | 0.00 | 81.07 | 18.93 |
| `WIN_20260814_17_40_24_Pro.jpg` | 1920×1080 | 0.00 | 81.32 | 18.68 |
| `WIN_20260814_17_40_25_Pro.jpg` | 1920×1080 | 0.00 | 79.88 | 20.12 |
| `WIN_20260814_17_40_31_Pro.jpg` | 1920×1080 | 0.00 | 80.45 | 19.55 |
| `WIN_20260814_17_40_39_Pro.jpg` | 1920×1080 | 0.00 | 79.01 | 20.99 |
| `WIN_20260814_18_47_12_Pro.jpg` | 1920×1080 | 0.00 | 81.42 | 18.58 |
| `WIN_20260814_18_47_17_Pro.jpg` | 1920×1080 | 0.00 | 85.41 | 14.59 |
| `WIN_20260814_18_47_21_Pro.jpg` | 1920×1080 | 0.00 | 81.78 | 18.22 |
| `WIN_20260814_18_47_24_Pro.jpg` | 1920×1080 | 0.00 | 81.42 | 18.58 |
| `WIN_20260814_18_47_25_Pro.jpg` | 1920×1080 | 0.00 | 81.47 | 18.53 |
| `WIN_20260814_18_47_26_Pro.jpg` | 1920×1080 | 0.00 | 81.09 | 18.91 |
| `WIN_20260814_18_47_28_Pro.jpg` | 1920×1080 | 0.00 | 81.23 | 18.77 |
| `WIN_20260814_18_47_29_Pro.jpg` | 1920×1080 | 0.00 | 81.09 | 18.91 |
| `WIN_20260814_18_47_31_Pro.jpg` | 1920×1080 | 0.00 | 80.97 | 19.03 |

## Capture burst grouping

- Timestamp gap threshold: **8s**
- Number of bursts: **5**
- Split seed: **44**

## Split

- train: **24**
- val: **6**
- test: **9**

Processed layout: `data/processed/region_v4/{train,val,test}/{images,masks}/`

## Safety

- V2 checkpoint and V2 experiment dataset were not modified.
- Django still uses V2 only.

