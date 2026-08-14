# Scalp + hair dataset split

Generated: 2026-08-13T12:50:23.035608+00:00

Source: `data/annotations/verified/` (37 QC-approved pairs).
Verified originals were **copied**, not modified.
`data/DATASET_READY.json` was **not** written. Training remains gated.

## Counts

- train: **25**
- validation: **6**
- test: **6**
- total: **37**
- random seed: **37**

Layout:

```
data/train/images + data/train/masks
data/val/images + data/val/masks
data/test/images + data/test/masks
```

## Leakage checks

- Duplicate image content (SHA-256): none.
- Near-duplicate clusters (kept in the same split):
  - `train__26_jpg.rf.nznujkQOS4KzyobWHWUv`, `valid__16_jpg.rf.pcr6icqqkBjNYJ18frFV`
  - `train__Screenshot_2025-12-30_at_14-26-00_png.rf.2R1KJDtKaKTXvVDb8hUv`, `train__data-08_webp.rf.NmIZknJFlhS09jucWkJu`
- Duplicate filenames: none (all verified stems are unique).

## Split limitations

- Only 37 images, so val/test are small (6 each).
- There are 4 zero-scalp images: 2 train / 1 val / 1 test.
- There are 3 high-hair (≥ 90%) images: 1 per split.
- Perfect class-pixel balance is impossible at this size; strata were balanced by image count, not pixel count.
- Labels were not altered to force balance.
- Original Roboflow `train__` / `valid__` / `test__` prefixes are source names only and were not reused as the new split.

## Train (25)

- scalp-present: **22**
- zero-scalp: **2** — `train__14_jpeg.rf.AIHyEqTFhtUjTVTrcMnd`, `valid__Screenshot_2025-12-30_at_14-16-00_png.rf.zyR9LbdWDGd8seSqRpJD`
- high-hair (≥ 90.0%): **1** — `valid__data-05_webp.rf.iWZYvSqwpjzCJL0W2N8g`

Coverage %:

| Class | n | min % | median % | mean % | max % |
|---|---:|---:|---:|---:|---:|
| scalp | 25 | 0.0 | 7.57 | 11.2046 | 77.1777 |
| hair | 25 | 21.2344 | 58.683 | 59.4698 | 93.9663 |
| background | 25 | 1.5879 | 25.9243 | 29.3256 | 62.7619 |

Files:

- `test__Why_Is_My_Scalp_So_Oily_17419361-f229-4f22-b9c7-fd31ed4ec88d-webp_jpeg.rf.vpuGjWIWikHVbLB8IslV.jpg`
- `test__oiliness-01_webp.rf.XBZu1B3TmZ2usFq3wqMV.webp`
- `train__12_jpg.rf.0kBuTsUMlf5UmdB3h5nF.jpg`
- `train__13_jpg.rf.xxWzr0fNAZyFIVLJDPwq.jpg`
- `train__14_jpeg.rf.AIHyEqTFhtUjTVTrcMnd.jpg`
- `train__20_jpg.rf.PiSceikY83khplWXZWKz.jpg`
- `train__26_jpg.rf.nznujkQOS4KzyobWHWUv.jpg`
- `train__Screenshot_2025-12-30_at_14-14-07_png.rf.5GixgKyOg9yUGFrPINmG.png`
- `train__Screenshot_2025-12-30_at_14-16-30_png.rf.jrlYKlxsbHWPr8td0o0f.png`
- `train__Screenshot_2025-12-30_at_14-19-00_png.rf.lSQ0cQtO5TkYgGIUoLBW.png`
- `train__Screenshot_2025-12-30_at_14-24-58_png.rf.wS7lWJmWJFwyBbeGBPfd.png`
- `train__Screenshot_2025-12-30_at_14-26-00_png.rf.2R1KJDtKaKTXvVDb8hUv.png`
- `train__Screenshot_2025-12-30_at_15-01-54_png.rf.pKlyz5oD1KdfbP9oD5sU.png`
- `train__data-08_webp.rf.NmIZknJFlhS09jucWkJu.webp`
- `train__red_jpg.rf.KbcWnNs62Tu18wF2gYDy.jpg`
- `valid__11_jpg.rf.a0nzYIQGkDfLfacTgFlG.jpg`
- `valid__16_jpg.rf.pcr6icqqkBjNYJ18frFV.jpg`
- `valid__17_jpg.rf.qO9xAzwegV7ax4ynbaQB.jpg`
- `valid__18_webp.rf.RLYGB3ji1EEoGZsNF5ka.webp`
- `valid__Screenshot_2025-12-30_at_11-53-21_png.rf.lnBGcRBH5YR8lUbcdQgb.png`
- `valid__Screenshot_2025-12-30_at_14-16-00_png.rf.zyR9LbdWDGd8seSqRpJD.png`
- `valid__Screenshot_2025-12-30_at_15-04-09_png.rf.RUYJhtfkD2DM337p0plK.png`
- `valid__Screenshot_2025-12-30_at_15-05-20_png.rf.R7b1hD9RoP03qCpeWARQ.png`
- `valid__data-05_webp.rf.iWZYvSqwpjzCJL0W2N8g.webp`
- `valid__itchiness_png.rf.o36EsfIdQ6EDnWjxlirq.png`

## Validation (6)

- scalp-present: **4**
- zero-scalp: **1** — `train__23_jpeg.rf.XViWk6V2CEjsxByjyo0q`
- high-hair (≥ 90.0%): **1** — `train__data-04_webp.rf.Llf7mgNQnNL9kQkHjJlU`

Coverage %:

| Class | n | min % | median % | mean % | max % |
|---|---:|---:|---:|---:|---:|
| scalp | 6 | 0.0 | 6.0462 | 9.7966 | 29.1308 |
| hair | 6 | 42.8475 | 67.0097 | 66.8216 | 91.6102 |
| background | 6 | 0.5725 | 21.1718 | 23.3818 | 52.8775 |

Files:

- `test__Screenshot_2025-12-30_at_14-21-53_png.rf.HQVkEtxJA8NAMV7WmXUQ.png`
- `train__10_webp.rf.rAOdP8IuBREn1hmKOaA5.webp`
- `train__23_jpeg.rf.XViWk6V2CEjsxByjyo0q.jpg`
- `train__Screenshot_2025-12-30_at_14-14-48_png.rf.nUfZ5q2mWQ34h4vRHJHr.png`
- `train__Screenshot_2025-12-30_at_15-04-46_png.rf.a8MhfxLUjYkUFUfuGLkz.png`
- `train__data-04_webp.rf.Llf7mgNQnNL9kQkHjJlU.webp`

## Test (6)

- scalp-present: **4**
- zero-scalp: **1** — `train__Screenshot_2025-12-30_at_14-23-14_png.rf.6jU6bTRiew9KjifoVzgo`
- high-hair (≥ 90.0%): **1** — `train__data-03_webp.rf.P1LAlk5ZXpcAhOmrBiRv`

Coverage %:

| Class | n | min % | median % | mean % | max % |
|---|---:|---:|---:|---:|---:|
| scalp | 6 | 0.0 | 4.6297 | 5.5953 | 14.4039 |
| hair | 6 | 43.5257 | 61.4207 | 64.2837 | 91.3673 |
| background | 6 | 4.3779 | 33.6252 | 30.1211 | 56.4743 |

Files:

- `test__Screenshot_2025-12-30_at_15-02-38_png.rf.Fgj0Hwo4tUIdTqTKnpBG.png`
- `test__Screenshot_2025-12-30_at_15-23-56_png.rf.vWmdfZuabcfHJGtqygmp.png`
- `train__Screenshot_2025-12-30_at_14-23-14_png.rf.6jU6bTRiew9KjifoVzgo.png`
- `train__Screenshot_2025-12-30_at_15-03-27_png.rf.EmTmWs6kHctsMdaVqyKL.png`
- `train__data-02_png.rf.xB6ecvXchJJPnwKdxyfl.png`
- `train__data-03_webp.rf.P1LAlk5ZXpcAhOmrBiRv.webp`

## Next step

Review this split. Do not train until explicitly approved.
