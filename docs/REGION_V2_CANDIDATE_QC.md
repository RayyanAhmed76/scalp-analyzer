# Region V2 candidate QC

Generated: 2026-08-13T15:02:50.613688+00:00

Imported **only** `SAFE_TO_CONVERT` extra conversions.
`REQUIRES_REVIEW` (11) and `NOT_USABLE` (16) were excluded.

Original ZIPs, `data/annotations/verified/`, V1 `data/train|val|test`,
`models/checkpoints/best.pt`, and `data/DATASET_READY.json` were not modified.

## Import

- Imported SAFE samples: **23**
- Passing QC: **23**
- Rejected by QC: **0**

## QC checks

- image exists, mask exists
- dimensions match
- mask is single-channel
- mask values are only 0 / 1 / 2
- scalp pixels exist (expected for every SAFE sample)
- hair pixels exist (expected for every SAFE sample)
- no empty masks
- no corrupted images

## Imported filenames

- `extra__a1__1__front.png` ← `archive (1).zip` `1/front.png` · R1 · PASS
- `extra__a1__2__front.png` ← `archive (1).zip` `2/front.png` · R1 · PASS
- `extra__a1__2__top.png` ← `archive (1).zip` `2/top.png` · R1 · PASS
- `extra__a1__3__top.png` ← `archive (1).zip` `3/top.png` · R1 · PASS
- `extra__a2__4__top.png` ← `archive (2).zip` `4/top.png` · R1 · PASS
- `extra__a3__Female__16__top_16.png` ← `archive (3).zip` `Female/16/top_16.png` · R1 · PASS
- `extra__a3__Male__1__front_1.png` ← `archive (3).zip` `Male/1/front_1.png` · R1 · PASS
- `extra__a3__Male__1__top_1.png` ← `archive (3).zip` `Male/1/top_1.png` · R2 · PASS
- `extra__a3__Male__10__front_10.png` ← `archive (3).zip` `Male/10/front_10.png` · R1 · PASS
- `extra__a3__Male__11__top_11.png` ← `archive (3).zip` `Male/11/top_11.png` · R1 · PASS
- `extra__a3__Male__12__top_12.png` ← `archive (3).zip` `Male/12/top_12.png` · R1 · PASS
- `extra__a3__Male__14__front_14.png` ← `archive (3).zip` `Male/14/front_14.png` · R1 · PASS
- `extra__a3__Male__15__front_15.png` ← `archive (3).zip` `Male/15/front_15.png` · R1 · PASS
- `extra__a3__Male__2__front_2.png` ← `archive (3).zip` `Male/2/front_2.png` · R1 · PASS
- `extra__a3__Male__2__top_2.png` ← `archive (3).zip` `Male/2/top_2.png` · R1 · PASS
- `extra__a3__Male__3__top_3.png` ← `archive (3).zip` `Male/3/top_3.png` · R1 · PASS
- `extra__a3__Male__4__front_4.png` ← `archive (3).zip` `Male/4/front_4.png` · R1 · PASS
- `extra__a3__Male__4__top_4.png` ← `archive (3).zip` `Male/4/top_4.png` · R1 · PASS
- `extra__a3__Male__6__front_6.png` ← `archive (3).zip` `Male/6/front_6.png` · R1 · PASS
- `extra__a3__Male__8__front_8.png` ← `archive (3).zip` `Male/8/front_8.png` · R1 · PASS
- `extra__a3__Male__8__top_8.png` ← `archive (3).zip` `Male/8/top_8.png` · R1 · PASS
- `extra__a3__Male__9__front_9.png` ← `archive (3).zip` `Male/9/front_9.png` · R1 · PASS
- `extra__a3__Male__9__top_9.png` ← `archive (3).zip` `Male/9/top_9.png` · R2 · PASS

## Candidate coverage %

| Class | n | min % | median % | mean % | max % |
|---|---:|---:|---:|---:|---:|
| scalp | 23 | 2.587 | 7.7072 | 11.2853 | 28.9326 |
| hair | 23 | 1.5637 | 7.4715 | 17.7712 | 46.69 |
| background | 23 | 45.4231 | 72.299 | 70.9435 | 95.836 |

## Duplicate / leakage vs 37 verified and V1 splits

- Exact SHA-256 duplicates vs verified / V1 train / val / test: **none**.
- Near-duplicates vs verified / V1 splits:
  - `extra__a3__Male__8__top_8` ~ `train__data-04_webp.rf.Llf7mgNQnNL9kQkHjJlU` (verified, hamming=6)
  - `extra__a3__Male__8__top_8` ~ `train__data-04_webp.rf.Llf7mgNQnNL9kQkHjJlU` (v1_val, hamming=6)
  - `extra__a3__Male__9__top_9` ~ `train__data-04_webp.rf.Llf7mgNQnNL9kQkHjJlU` (verified, hamming=6)
  - `extra__a3__Male__9__top_9` ~ `train__data-04_webp.rf.Llf7mgNQnNL9kQkHjJlU` (v1_val, hamming=6)
- Exact duplicates within the 23: **none**.
- Near-duplicates within the 23:
  - `extra__a3__Male__6__front_6` ~ `extra__a3__Male__8__front_8` (hamming=5)

Same-person extra views (front+top from one folder) are treated as one subject
group and are kept in the same V2 split even when ahash does not match.

## Visuals

`outputs/visualizations/region_v2_candidates/`

Panel: Original | Scalp (green) | Hair (blue) | Combined overlay.

## Combined experiment

- Final dataset count: **60** (37 verified copies + 23 SAFE extra)
- train: **42**
- val: **9**
- test: **9**
- seed: **60**
- layout: `data/processed/region_v2_experiment/{train,val,test,all}/`

The existing 37 verified masks were **copied**, not edited.
V1 `data/train|val|test` still holds the 25/6/6 Region V1 split.

See `docs/REGION_V2_DATASET_SPLIT.md`.

## Do not

- Do not train yet.
- Do not copy these into `data/train` / `val` / `test` until approved.
- Do not overwrite `models/checkpoints/best.pt`.
