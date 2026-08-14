# Scalp extra conversion-readiness audit

Generated: 2026-08-13

All 50 on-disk image/mask pairs were scored. Original ZIPs and masks were not modified.
Proposed 0/1/2 files (if any) are copies under `outputs/scalp_extra_conversion_candidates/` only.
Nothing was added to `data/annotations/verified` or train/val/test.

R1 and R2 were tested **independently**. If both fired, the pair is `REQUIRES_REVIEW`.
No global conversion rule was applied.

## Recipes

### R1

```
out[mask == 0]   = 0  # background
out[mask == 128] = 1  # visible scalp
out[mask == 255] = 2  # hair
```

Used only when 128 is a substantial **brighter** class than 255 (skin vs hair)
and 128 is not mostly an anti-aliased 0/255 edge.

### R2

`hair = (mask==128)|(mask==255); if 128 is absent, hair = (mask==255). scalp = binary_fill_holes(hair) AND (mask==0). Exterior zeros stay background. Zeros are never assumed to be scalp unless enclosed by hair.`

```
hair  = (mask == 128) | (mask == 255)   # 255 only if 128 absent
scalp = binary_fill_holes(hair) & (mask == 0)
out[hair]  = 2
out[scalp] = 1
# remaining pixels stay 0
```

`binary_fill_holes` (scipy.ndimage) fills 0-regions that are **not connected
to the image border** (2D, 4-connected background). Exterior zeros are never
treated as scalp.

R2 is used only when that enclosed-zero island is much brighter than the hair union
and 128 (if present) is hair-like relative to the hole.

## Totals

- SAFE_TO_CONVERT: **23**
- REQUIRES_REVIEW: **11**
- NOT_USABLE: **16**
- Potential new scalp+hair masks (SAFE only): **23**
- Pairs audited: **50**

## Table

| Image | Mask levels | Recipe | Scalp derivable? | Hair derivable? | Confidence | Action |
|---|---|---|---|---|---|---|
| `archive_1_hair_loss_men/1/front.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_1_hair_loss_men/1/top.png` | `0,128,255` | R1-ready | yes | yes | medium | **REQUIRES_REVIEW** |
| `archive_1_hair_loss_men/2/front.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_1_hair_loss_men/2/top.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_1_hair_loss_men/3/front.png` | `0,255` | unusable | no | yes | high | **NOT_USABLE** |
| `archive_1_hair_loss_men/3/top.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_1_hair_loss_men/4/front.png` | `0,128` | unusable | no | no | high | **NOT_USABLE** |
| `archive_1_hair_loss_men/4/top.png` | `0,128,255` | unusable | no | yes | high | **NOT_USABLE** |
| `archive_1_hair_loss_men/5/front.png` | `0,255` | unusable | no | yes | high | **NOT_USABLE** |
| `archive_1_hair_loss_men/5/top.png` | `0,255` | unusable | no | yes | high | **NOT_USABLE** |
| `archive_2_hair_loss_women/1/top.png` | `0,128,255` | R1-ready | yes | yes | medium | **REQUIRES_REVIEW** |
| `archive_2_hair_loss_women/2/top.png` | `0,128,255` | R1-ready | yes | yes | medium | **REQUIRES_REVIEW** |
| `archive_2_hair_loss_women/3/top.png` | `0,128,255` | unusable | no | yes | high | **NOT_USABLE** |
| `archive_2_hair_loss_women/4/top.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_2_hair_loss_women/5/top.png` | `0,128,255` | R1-ready | yes | yes | medium | **REQUIRES_REVIEW** |
| `archive_3_bald_people/Female/16/top_16.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_3_bald_people/Female/17/top_17.png` | `0,128,255` | R1-ready | yes | yes | medium | **REQUIRES_REVIEW** |
| `archive_3_bald_people/Female/18/top_18.png` | `0,255` | unusable | no | yes | high | **NOT_USABLE** |
| `archive_3_bald_people/Female/19/top_19.png` | `0,128,255` | R1-ready | yes | yes | medium | **REQUIRES_REVIEW** |
| `archive_3_bald_people/Female/20/top_20.png` | `0,255` | unusable | no | yes | high | **NOT_USABLE** |
| `archive_3_bald_people/Male/1/front_1.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_3_bald_people/Male/1/top_1.png` | `0,128,255` | R2-candidate | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_3_bald_people/Male/10/front_10.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_3_bald_people/Male/10/top_10.png` | `0,128,255` | R1-ready | yes | yes | medium | **REQUIRES_REVIEW** |
| `archive_3_bald_people/Male/11/front_11.png` | `0,128,255` | unusable | no | yes | high | **NOT_USABLE** |
| `archive_3_bald_people/Male/11/top_11.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_3_bald_people/Male/12/front_12.png` | `0,255` | unusable | no | yes | high | **NOT_USABLE** |
| `archive_3_bald_people/Male/12/top_12.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_3_bald_people/Male/13/front_13.png` | `0,128,255` | R1-ready | yes | yes | medium | **REQUIRES_REVIEW** |
| `archive_3_bald_people/Male/13/top_13.png` | `0,128,255` | R1-ready | yes | yes | medium | **REQUIRES_REVIEW** |
| `archive_3_bald_people/Male/14/front_14.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_3_bald_people/Male/14/top_14.png` | `0,128,255` | R1-ready | yes | yes | medium | **REQUIRES_REVIEW** |
| `archive_3_bald_people/Male/15/front_15.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_3_bald_people/Male/15/top_15.png` | `0,128,255` | unusable | no | yes | high | **NOT_USABLE** |
| `archive_3_bald_people/Male/2/front_2.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_3_bald_people/Male/2/top_2.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_3_bald_people/Male/3/front_3.png` | `0,255` | unusable | no | yes | high | **NOT_USABLE** |
| `archive_3_bald_people/Male/3/top_3.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_3_bald_people/Male/4/front_4.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_3_bald_people/Male/4/top_4.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_3_bald_people/Male/5/front_5.png` | `0,255` | unusable | no | yes | high | **NOT_USABLE** |
| `archive_3_bald_people/Male/5/top_5.png` | `0,128,255` | unusable | no | yes | high | **NOT_USABLE** |
| `archive_3_bald_people/Male/6/front_6.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_3_bald_people/Male/6/top_6.png` | `0,128,255` | R1-ready | yes | yes | medium | **REQUIRES_REVIEW** |
| `archive_3_bald_people/Male/7/front_7.png` | `0,255` | unusable | no | yes | high | **NOT_USABLE** |
| `archive_3_bald_people/Male/7/top_7.png` | `0,255` | unusable | no | yes | high | **NOT_USABLE** |
| `archive_3_bald_people/Male/8/front_8.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_3_bald_people/Male/8/top_8.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_3_bald_people/Male/9/front_9.png` | `0,128,255` | R1-ready | yes | yes | high | **SAFE_TO_CONVERT** |
| `archive_3_bald_people/Male/9/top_9.png` | `0,128,255` | R2-candidate | yes | yes | high | **SAFE_TO_CONVERT** |

## Action meanings

- **SAFE_TO_CONVERT** — one recipe passed strong tests; the other did not. Proposed 0/1/2 written.
- **REQUIRES_REVIEW** — weak evidence, or R1 and R2 both fired. Proposed 0/1/2 written for inspection only.
- **NOT_USABLE** — scalp cannot be isolated without new annotation. No proposed mask.

REQUIRES_REVIEW files are **not** counted as potential training masks.

## Visuals

`outputs/visualizations/scalp_extra_conversion_review/index.html`

Green = proposed scalp (class 1). Blue = proposed hair (class 2).

## Do not

- Do not copy these into `data/train` / `val` / `test` yet.
- Do not overwrite ZIP members or `data/processed/scalp_extra_audit/` masks.
- Do not mix whole-head 1920×1080 photos into the 37 close-up set without a domain decision.

## Per archive

| ZIP | SAFE | REVIEW | NOT_USABLE |
|---|---:|---:|---:|
| `archive (1).zip` | 4 | 1 | 5 |
| `archive (2).zip` | 1 | 3 | 1 |
| `archive (3).zip` | 18 | 7 | 10 |

## Pair notes

- `1/front.png` (archive (1).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `2/front.png` (archive (1).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `2/top.png` (archive (1).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `3/top.png` (archive (1).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `4/top.png` (archive (2).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `Female/16/top_16.png` (archive (3).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `Male/1/front_1.png` (archive (3).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `Male/1/top_1.png` (archive (3).zip): **SAFE** via R2. Enclosed zero island is much brighter than hair union; 128 (if any) tracks hair, not scalp.
- `Male/10/front_10.png` (archive (3).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `Male/11/top_11.png` (archive (3).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `Male/12/top_12.png` (archive (3).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `Male/14/front_14.png` (archive (3).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `Male/15/front_15.png` (archive (3).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `Male/2/front_2.png` (archive (3).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `Male/2/top_2.png` (archive (3).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `Male/3/top_3.png` (archive (3).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `Male/4/front_4.png` (archive (3).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `Male/4/top_4.png` (archive (3).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `Male/6/front_6.png` (archive (3).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `Male/8/front_8.png` (archive (3).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `Male/8/top_8.png` (archive (3).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `Male/9/front_9.png` (archive (3).zip): **SAFE** via R1. 128 is a substantial brighter class than 255; 0 is not a competing enclosed scalp.
- `Male/9/top_9.png` (archive (3).zip): **SAFE** via R2. Enclosed zero island is much brighter than hair union; 128 (if any) tracks hair, not scalp.

### REQUIRES_REVIEW

- `archive_1_hair_loss_men/1/top.png`: R1-ready. 128 looks like scalp vs 255, but channel is small or brightness margin is modest.
- `archive_2_hair_loss_women/1/top.png`: R1-ready. 128 looks like scalp vs 255, but channel is small or brightness margin is modest.
- `archive_2_hair_loss_women/2/top.png`: R1-ready. 128 looks like scalp vs 255, but channel is small or brightness margin is modest.
- `archive_2_hair_loss_women/5/top.png`: R1-ready. 128 looks like scalp vs 255, but channel is small or brightness margin is modest.
- `archive_3_bald_people/Female/17/top_17.png`: R1-ready. 128 looks like scalp vs 255, but channel is small or brightness margin is modest.
- `archive_3_bald_people/Female/19/top_19.png`: R1-ready. 128 looks like scalp vs 255, but channel is small or brightness margin is modest.
- `archive_3_bald_people/Male/10/top_10.png`: R1-ready. 128 looks like scalp vs 255, but channel is small or brightness margin is modest.
- `archive_3_bald_people/Male/13/front_13.png`: R1-ready. 128 looks like scalp vs 255, but channel is small or brightness margin is modest.
- `archive_3_bald_people/Male/13/top_13.png`: R1-ready. 128 looks like scalp vs 255, but channel is small or brightness margin is modest.
- `archive_3_bald_people/Male/14/top_14.png`: R1-ready. 128 looks like scalp vs 255, but channel is small or brightness margin is modest.
- `archive_3_bald_people/Male/6/top_6.png`: R1-ready. 128 looks like scalp vs 255, but channel is small or brightness margin is modest.
