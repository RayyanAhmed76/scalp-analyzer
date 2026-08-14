# Region V2 experimental dataset split

Generated: 2026-08-13T15:02:50.415125+00:00

Source: 37 QC-approved verified copies + 23 SAFE extra conversions.
Verified originals were **copied**, not modified.
This split lives under `data/processed/region_v2_experiment/`.
V1 `data/train|val|test` and `data/DATASET_READY.json` were not changed.
Training remains gated for this experiment.

## Counts

- train: **42**
- validation: **9**
- test: **9**
- total: **60**
- random seed: **60**
- stratum counts: `{'scalp_present': 53, 'zero_scalp': 4, 'high_hair': 3}`

## Combined coverage %

| Class | n | min % | median % | mean % | max % |
|---|---:|---:|---:|---:|---:|
| scalp | 60 | 0.0 | 7.4612 | 10.5338 | 77.1777 |
| hair | 60 | 1.5637 | 44.8466 | 44.7019 | 93.9663 |
| background | 60 | 0.5725 | 49.4 | 44.7643 | 95.836 |

## Leakage / integrity

- No exact or near-duplicate crosses a split.
- Extra same-person front/top views stay in one split.

## Split limitations

- Extra images are whole-head 1920×1080 photos; the 37 are close-ups.
- Strata are balanced by image count, not pixel count.
- Labels were not altered to force balance.

## Train (42)

- verified 37 copies: **20**
- extra SAFE: **22**
- scalp-present: **39**
- zero-scalp: **2** — `train__Screenshot_2025-12-30_at_14-23-14_png.rf.6jU6bTRiew9KjifoVzgo`, `valid__Screenshot_2025-12-30_at_14-16-00_png.rf.zyR9LbdWDGd8seSqRpJD`
- high-hair (≥ 90.0%): **1** — `train__data-04_webp.rf.Llf7mgNQnNL9kQkHjJlU`

Coverage %:

| Class | n | min % | median % | mean % | max % |
|---|---:|---:|---:|---:|---:|
| scalp | 42 | 0.0 | 7.7659 | 11.9825 | 77.1777 |
| hair | 42 | 1.5637 | 39.7507 | 36.8622 | 91.6102 |
| background | 42 | 0.5725 | 53.0342 | 51.1553 | 95.836 |

Files:

- `extra__a1__1__front.png`
- `extra__a1__2__front.png`
- `extra__a1__2__top.png`
- `extra__a1__3__top.png`
- `extra__a2__4__top.png`
- `extra__a3__Female__16__top_16.png`
- `extra__a3__Male__10__front_10.png`
- `extra__a3__Male__12__top_12.png`
- `extra__a3__Male__14__front_14.png`
- `extra__a3__Male__15__front_15.png`
- `extra__a3__Male__1__front_1.png`
- `extra__a3__Male__1__top_1.png`
- `extra__a3__Male__2__front_2.png`
- `extra__a3__Male__2__top_2.png`
- `extra__a3__Male__3__top_3.png`
- `extra__a3__Male__4__front_4.png`
- `extra__a3__Male__4__top_4.png`
- `extra__a3__Male__6__front_6.png`
- `extra__a3__Male__8__front_8.png`
- `extra__a3__Male__8__top_8.png`
- `extra__a3__Male__9__front_9.png`
- `extra__a3__Male__9__top_9.png`
- `test__Screenshot_2025-12-30_at_15-02-38_png.rf.Fgj0Hwo4tUIdTqTKnpBG.png`
- `test__Why_Is_My_Scalp_So_Oily_17419361-f229-4f22-b9c7-fd31ed4ec88d-webp_jpeg.rf.vpuGjWIWikHVbLB8IslV.jpg`
- `test__oiliness-01_webp.rf.XBZu1B3TmZ2usFq3wqMV.webp`
- `train__12_jpg.rf.0kBuTsUMlf5UmdB3h5nF.jpg`
- `train__13_jpg.rf.xxWzr0fNAZyFIVLJDPwq.jpg`
- `train__26_jpg.rf.nznujkQOS4KzyobWHWUv.jpg`
- `train__Screenshot_2025-12-30_at_14-14-07_png.rf.5GixgKyOg9yUGFrPINmG.png`
- `train__Screenshot_2025-12-30_at_14-14-48_png.rf.nUfZ5q2mWQ34h4vRHJHr.png`
- `train__Screenshot_2025-12-30_at_14-23-14_png.rf.6jU6bTRiew9KjifoVzgo.png`
- `train__Screenshot_2025-12-30_at_14-24-58_png.rf.wS7lWJmWJFwyBbeGBPfd.png`
- `train__Screenshot_2025-12-30_at_14-26-00_png.rf.2R1KJDtKaKTXvVDb8hUv.png`
- `train__data-02_png.rf.xB6ecvXchJJPnwKdxyfl.png`
- `train__data-04_webp.rf.Llf7mgNQnNL9kQkHjJlU.webp`
- `train__data-08_webp.rf.NmIZknJFlhS09jucWkJu.webp`
- `valid__16_jpg.rf.pcr6icqqkBjNYJ18frFV.jpg`
- `valid__17_jpg.rf.qO9xAzwegV7ax4ynbaQB.jpg`
- `valid__18_webp.rf.RLYGB3ji1EEoGZsNF5ka.webp`
- `valid__Screenshot_2025-12-30_at_14-16-00_png.rf.zyR9LbdWDGd8seSqRpJD.png`
- `valid__Screenshot_2025-12-30_at_15-05-20_png.rf.R7b1hD9RoP03qCpeWARQ.png`
- `valid__itchiness_png.rf.o36EsfIdQ6EDnWjxlirq.png`

## Validation (9)

- verified 37 copies: **8**
- extra SAFE: **1**
- scalp-present: **7**
- zero-scalp: **1** — `train__14_jpeg.rf.AIHyEqTFhtUjTVTrcMnd`
- high-hair (≥ 90.0%): **1** — `valid__data-05_webp.rf.iWZYvSqwpjzCJL0W2N8g`

Coverage %:

| Class | n | min % | median % | mean % | max % |
|---|---:|---:|---:|---:|---:|
| scalp | 9 | 0.0 | 3.8085 | 6.367 | 29.1308 |
| hair | 9 | 13.3217 | 58.683 | 55.2384 | 93.9663 |
| background | 9 | 2.0423 | 37.3847 | 38.3945 | 80.5708 |

Files:

- `extra__a3__Male__11__top_11.png`
- `test__Screenshot_2025-12-30_at_14-21-53_png.rf.HQVkEtxJA8NAMV7WmXUQ.png`
- `train__14_jpeg.rf.AIHyEqTFhtUjTVTrcMnd.jpg`
- `train__Screenshot_2025-12-30_at_14-19-00_png.rf.lSQ0cQtO5TkYgGIUoLBW.png`
- `train__Screenshot_2025-12-30_at_15-03-27_png.rf.EmTmWs6kHctsMdaVqyKL.png`
- `train__red_jpg.rf.KbcWnNs62Tu18wF2gYDy.jpg`
- `valid__11_jpg.rf.a0nzYIQGkDfLfacTgFlG.jpg`
- `valid__Screenshot_2025-12-30_at_15-04-09_png.rf.RUYJhtfkD2DM337p0plK.png`
- `valid__data-05_webp.rf.iWZYvSqwpjzCJL0W2N8g.webp`

## Test (9)

- verified 37 copies: **9**
- extra SAFE: **0**
- scalp-present: **7**
- zero-scalp: **1** — `train__23_jpeg.rf.XViWk6V2CEjsxByjyo0q`
- high-hair (≥ 90.0%): **1** — `train__data-03_webp.rf.P1LAlk5ZXpcAhOmrBiRv`

Coverage %:

| Class | n | min % | median % | mean % | max % |
|---|---:|---:|---:|---:|---:|
| scalp | 9 | 0.0 | 5.0046 | 7.9397 | 22.8792 |
| hair | 9 | 40.8067 | 84.8683 | 70.7508 | 91.3673 |
| background | 9 | 4.1812 | 15.1317 | 21.3095 | 57.0589 |

Files:

- `test__Screenshot_2025-12-30_at_15-23-56_png.rf.vWmdfZuabcfHJGtqygmp.png`
- `train__10_webp.rf.rAOdP8IuBREn1hmKOaA5.webp`
- `train__20_jpg.rf.PiSceikY83khplWXZWKz.jpg`
- `train__23_jpeg.rf.XViWk6V2CEjsxByjyo0q.jpg`
- `train__Screenshot_2025-12-30_at_14-16-30_png.rf.jrlYKlxsbHWPr8td0o0f.png`
- `train__Screenshot_2025-12-30_at_15-01-54_png.rf.pKlyz5oD1KdfbP9oD5sU.png`
- `train__Screenshot_2025-12-30_at_15-04-46_png.rf.a8MhfxLUjYkUFUfuGLkz.png`
- `train__data-03_webp.rf.P1LAlk5ZXpcAhOmrBiRv.webp`
- `valid__Screenshot_2025-12-30_at_11-53-21_png.rf.lnBGcRBH5YR8lUbcdQgb.png`

## Next step

Review this split. Do not train until explicitly approved.
