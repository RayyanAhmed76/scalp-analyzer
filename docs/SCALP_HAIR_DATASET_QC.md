# Scalp + hair dataset QC

Generated: 2026-08-13T12:42:01.210530+00:00

This report inspects `data/annotations/verified/` only.
Verified masks were **not** modified. No training, checkpoints, splits, or ZIP changes were made.

## Summary

- Expected images (scalp-Forked pool): **37**
- Images on disk: **37**
- Masks on disk: **37**
- Paired image+mask: **37**
- Valid masks: **37**
- Invalid masks: **0**
- Suspicious masks: **0**

Classes: `0` background, `1` visible scalp (green), `2` visible hair (blue).

## Classification rules (revised)

- A valid image does **not** need visible scalp.
- `scalp = 0%` with hair present is valid when the photo has no visible scalp.
- `90%+` hair is valid when the annotation matches a hair-dominant photo.
- Do not force scalp labels where no scalp is visible.
- Do not modify or delete verified masks.
- Suspicious flags are **visual mismatches only**, not coverage percentages.

QC checks used:

1. Does the mask match visible scalp?
2. Does the mask match visible hair?
3. Are hands/background incorrectly labeled as hair?
4. Is visible scalp incorrectly labeled as hair/background?
5. Are visible hair regions incorrectly left as background?
6. Invalid pixel values?
7. Image and mask dimensions match?

## Coverage statistics (valid masks only)

Percent of image pixels:

| Class | n | min % | median % | mean % | max % |
|---|---:|---:|---:|---:|---:|
| scalp | 37 | 0.0 | 6.1799 | 10.0667 | 77.1777 |
| hair | 37 | 21.2344 | 58.683 | 61.4426 | 93.9663 |
| background | 37 | 0.5725 | 27.212 | 28.4907 | 62.7619 |

Raw pixel counts:

| Class | n | min | median | mean | max |
|---|---:|---:|---:|---:|---:|
| scalp | 37 | 0.0 | 20023.0 | 64387.7027 | 674177.0 |
| hair | 37 | 35203.0 | 135806.0 | 377249.4054 | 2184842.0 |
| background | 37 | 3000.0 | 56868.0 | 116993.0811 | 777493.0 |

## Invalid masks

None.
## Suspicious masks

None.
## `valid__16` pair

- stem: `valid__16_jpg.rf.pcr6icqqkBjNYJ18frFV`
- pool image: **present** (42957 bytes)
- draft mask: **absent**
- verified image: **present**
- verified mask: **present**
- listed in verified manifest: **yes**
- manifest `verified_count`: **37** / 37
- status: VERIFIED — image and mask are on disk
- photo: DermNet close-up of hairline and inflamed scaly forehead/scalp; hair in the upper-left, visible skin as class 1, watermark as class 0.
- conclusion: Pair is complete and included in the 37/37 verified set.

Previously missing; now verified. Other masks were not rewritten except the two approved corrections.

## Coverage notes (not suspicious)

Zero-scalp and high-hair records are kept. They are listed here for visibility only.

- `train__14_jpeg.rf.AIHyEqTFhtUjTVTrcMnd` — scalp 0.0%, hair 62.6153% — zero_scalp (62.6153% hair) — valid if no visible scalp is present
- `train__23_jpeg.rf.XViWk6V2CEjsxByjyo0q` — scalp 0.0%, hair 84.8683% — zero_scalp (84.8683% hair) — valid if no visible scalp is present
- `train__data-03_webp.rf.P1LAlk5ZXpcAhOmrBiRv` — scalp 4.2548%, hair 91.3673% — high_hair_coverage (91.3673%) — valid if the photo is hair-dominant
- `train__data-04_webp.rf.Llf7mgNQnNL9kQkHjJlU` — scalp 7.8173%, hair 91.6102% — high_hair_coverage (91.6102%) — valid if the photo is hair-dominant
- `train__Screenshot_2025-12-30_at_14-23-14_png.rf.6jU6bTRiew9KjifoVzgo` — scalp 0.0%, hair 43.5257% — zero_scalp (43.5257% hair) — valid if no visible scalp is present
- `valid__data-05_webp.rf.iWZYvSqwpjzCJL0W2N8g` — scalp 3.9914%, hair 93.9663% — high_hair_coverage (93.9663%) — valid if the photo is hair-dominant
- `valid__Screenshot_2025-12-30_at_14-16-00_png.rf.zyR9LbdWDGd8seSqRpJD` — scalp 0.0%, hair 49.3768% — zero_scalp (49.3768% hair) — valid if no visible scalp is present

## Annotation style notes (not suspicious)

Some masks are coarse blobs rather than exhaustive pixel fills. Hands/background were not labeled as hair in the reviewed panels. These are completeness notes, not failures.

- `test__oiliness-01_webp.rf.XBZu1B3TmZ2usFq3wqMV` — Hair painted as coarse blobs; some visible hair left as background. Hands correctly excluded.
- `test__Screenshot_2025-12-30_at_14-21-53_png.rf.HQVkEtxJA8NAMV7WmXUQ` — Blob-style labels; gaps of visible hair/scalp remain background. Labeled regions are the correct classes.
- `test__Screenshot_2025-12-30_at_15-23-56_png.rf.vWmdfZuabcfHJGtqygmp` — Hair under-covers the lower/right head; scalp part is labeled. Not treated as invalid.
- `test__Why_Is_My_Scalp_So_Oily_17419361-f229-4f22-b9c7-fd31ed4ec88d-webp_jpeg.rf.vpuGjWIWikHVbLB8IslV` — Hair coverage is patchy; some visible hair left as background. Hands correctly excluded.

## Per-image measurements

| stem | W×H | scalp px | scalp % | hair px | hair % | bg % | status |
|---|---|---:|---:|---:|---:|---:|---|
| `test__oiliness-01_webp.rf.XBZu1B3TmZ2usFq3wqMV` | 720×450 | 20023 | 6.1799 | 128524 | 39.6679 | 54.1522 | valid |
| `test__Screenshot_2025-12-30_at_14-21-53_png.rf.HQVkEtxJA8NAMV7WmXUQ` | 378×245 | 26978 | 29.1308 | 40431 | 43.6573 | 27.212 | valid |
| `test__Screenshot_2025-12-30_at_15-02-38_png.rf.Fgj0Hwo4tUIdTqTKnpBG` | 361×415 | 12090 | 8.07 | 80857 | 53.9712 | 37.9588 | valid |
| `test__Screenshot_2025-12-30_at_15-23-56_png.rf.vWmdfZuabcfHJGtqygmp` | 247×274 | 3387 | 5.0046 | 35203 | 52.0154 | 42.98 | valid |
| `test__Why_Is_My_Scalp_So_Oily_17419361-f229-4f22-b9c7-fd31ed4ec88d-webp_jpeg.rf.vpuGjWIWikHVbLB8IslV` | 1200×800 | 84951 | 8.8491 | 411008 | 42.8133 | 48.3376 | valid |
| `train__10_webp.rf.rAOdP8IuBREn1hmKOaA5` | 800×560 | 14825 | 3.3092 | 397802 | 88.7951 | 7.8958 | valid |
| `train__12_jpg.rf.0kBuTsUMlf5UmdB3h5nF` | 2121×1414 | 36759 | 1.2257 | 2184842 | 72.8501 | 25.9243 | valid |
| `train__13_jpg.rf.xxWzr0fNAZyFIVLJDPwq` | 1500×1000 | 321427 | 21.4285 | 1050790 | 70.0527 | 8.5189 | valid |
| `train__14_jpeg.rf.AIHyEqTFhtUjTVTrcMnd` | 627×418 | 0 | 0.0 | 164106 | 62.6153 | 37.3847 | valid |
| `train__20_jpg.rf.PiSceikY83khplWXZWKz` | 1500×1052 | 361034 | 22.8792 | 915512 | 58.0172 | 19.1035 | valid |
| `train__23_jpeg.rf.XViWk6V2CEjsxByjyo0q` | 800×449 | 0 | 0.0 | 304847 | 84.8683 | 15.1317 | valid |
| `train__26_jpg.rf.nznujkQOS4KzyobWHWUv` | 768×472 | 57062 | 15.7414 | 172790 | 47.6667 | 36.5919 | valid |
| `train__data-02_png.rf.xB6ecvXchJJPnwKdxyfl` | 397×349 | 19957 | 14.4039 | 105234 | 75.9522 | 9.644 | valid |
| `train__data-03_webp.rf.P1LAlk5ZXpcAhOmrBiRv` | 1377×918 | 53784 | 4.2548 | 1154961 | 91.3673 | 4.3779 | valid |
| `train__data-04_webp.rf.Llf7mgNQnNL9kQkHjJlU` | 936×702 | 51365 | 7.8173 | 601945 | 91.6102 | 0.5725 | valid |
| `train__data-08_webp.rf.NmIZknJFlhS09jucWkJu` | 1110×600 | 50416 | 7.57 | 531200 | 79.7598 | 12.6703 | valid |
| `train__red_jpg.rf.KbcWnNs62Tu18wF2gYDy` | 1200×675 | 66628 | 8.2257 | 593452 | 73.2657 | 18.5086 | valid |
| `train__Screenshot_2025-12-30_at_14-14-07_png.rf.5GixgKyOg9yUGFrPINmG` | 370×243 | 2267 | 2.5214 | 41500 | 46.1573 | 51.3213 | valid |
| `train__Screenshot_2025-12-30_at_14-14-48_png.rf.nUfZ5q2mWQ34h4vRHJHr` | 385×242 | 3983 | 4.275 | 39921 | 42.8475 | 52.8775 | valid |
| `train__Screenshot_2025-12-30_at_14-16-30_png.rf.jrlYKlxsbHWPr8td0o0f` | 350×205 | 6908 | 9.6279 | 61842 | 86.1909 | 4.1812 | valid |
| `train__Screenshot_2025-12-30_at_14-19-00_png.rf.lSQ0cQtO5TkYgGIUoLBW` | 351×261 | 3489 | 3.8085 | 43325 | 47.2924 | 48.8991 | valid |
| `train__Screenshot_2025-12-30_at_14-23-14_png.rf.6jU6bTRiew9KjifoVzgo` | 510×374 | 0 | 0.0 | 83021 | 43.5257 | 56.4743 | valid |
| `train__Screenshot_2025-12-30_at_14-24-58_png.rf.wS7lWJmWJFwyBbeGBPfd` | 555×408 | 12841 | 5.6708 | 135806 | 59.9744 | 34.3548 | valid |
| `train__Screenshot_2025-12-30_at_14-26-00_png.rf.2R1KJDtKaKTXvVDb8hUv` | 784×393 | 29837 | 9.6838 | 234904 | 76.2398 | 14.0764 | valid |
| `train__Screenshot_2025-12-30_at_15-01-54_png.rf.pKlyz5oD1KdfbP9oD5sU` | 357×497 | 3787 | 2.1344 | 72403 | 40.8067 | 57.0589 | valid |
| `train__Screenshot_2025-12-30_at_15-03-27_png.rf.EmTmWs6kHctsMdaVqyKL` | 539×542 | 5370 | 1.8382 | 201196 | 68.8702 | 29.2916 | valid |
| `train__Screenshot_2025-12-30_at_15-04-46_png.rf.a8MhfxLUjYkUFUfuGLkz` | 472×483 | 32481 | 14.2476 | 112053 | 49.1512 | 36.6012 | valid |
| `valid__11_jpg.rf.a0nzYIQGkDfLfacTgFlG` | 612×408 | 4405 | 1.7641 | 88577 | 35.4739 | 62.7619 | valid |
| `valid__16_jpg.rf.pcr6icqqkBjNYJ18frFV` | 640×480 | 237090 | 77.1777 | 65232 | 21.2344 | 1.5879 | valid |
| `valid__17_jpg.rf.qO9xAzwegV7ax4ynbaQB` | 1500×998 | 48312 | 3.2273 | 1201769 | 80.2785 | 16.4943 | valid |
| `valid__18_webp.rf.RLYGB3ji1EEoGZsNF5ka` | 650×442 | 23422 | 8.1525 | 113420 | 39.4779 | 52.3696 | valid |
| `valid__data-05_webp.rf.iWZYvSqwpjzCJL0W2N8g` | 1378×919 | 50547 | 3.9914 | 1189972 | 93.9663 | 2.0423 | valid |
| `valid__itchiness_png.rf.o36EsfIdQ6EDnWjxlirq` | 1824×1064 | 674177 | 34.7382 | 900680 | 46.4092 | 18.8526 | valid |
| `valid__Screenshot_2025-12-30_at_11-53-21_png.rf.lnBGcRBH5YR8lUbcdQgb` | 362×418 | 15131 | 9.9996 | 129444 | 85.5455 | 4.4549 | valid |
| `valid__Screenshot_2025-12-30_at_14-16-00_png.rf.zyR9LbdWDGd8seSqRpJD` | 368×242 | 0 | 0.0 | 43973 | 49.3768 | 50.6232 | valid |
| `valid__Screenshot_2025-12-30_at_15-04-09_png.rf.RUYJhtfkD2DM337p0plK` | 360×371 | 3255 | 2.4371 | 78377 | 58.683 | 38.8799 | valid |
| `valid__Screenshot_2025-12-30_at_15-05-20_png.rf.R7b1hD9RoP03qCpeWARQ` | 611×555 | 44357 | 13.0806 | 247309 | 72.9299 | 13.9895 | valid |

## Visual QC panels

Original | Ground truth (green=scalp, blue=hair) | Combined overlay

Saved under `outputs/visualizations/verified_qc/` (37 panels).

Missing pairs have no panel because no verified mask exists; nothing was fabricated.

## Next step

Review suspicious/missing items, then approve splits. Do not train until that review is done.
