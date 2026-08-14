# Scalp extra dataset audit

Generated: 2026-08-13

This audit inspects the three ZIP files in `data/raw/scalp_extra/` **without modifying them**.

Copies were extracted only to `data/processed/scalp_extra_audit/`.

**Not done:** training, splits, checkpoints, 0/1/2 conversion, pseudo-labels, or any change to the 37 verified scalp/hair masks.

Machine-readable inventory: `outputs/audit/scalp_extra_audit.json`  
Visual gallery: `outputs/visualizations/scalp_extra_audit/index.html`

Filenames are **not** treated as proof of class identity. Mask meaning is taken from the original | mask | overlay relationship.

---

## Summary table

| ZIP | Images | Masks | Pairs | Mask type | Scalp mask? | Hair mask? | Usable? |
|---|---:|---:|---:|---|---|---|---|
| `archive (1).zip` | 10 | 10 | 10 | near-binary RGB (0 / ~128 / 255) | **No** | Coarse remaining-hair region (1 front mask is contour-only) | **No** for 0/1/2 |
| `archive (2).zip` | 5 | 5 | 5 | near-binary RGB | **No** | **No** — whole hair-bearing crown ROI (hair + visible scalp lumped) | **No** for 0/1/2 |
| `archive (3).zip` | 35 | 35 | 35 | near-binary RGB | **No** | Male: coarse remaining-hair. Female: whole-head ROI | **No** for 0/1/2 |

| Total | Count |
|---|---:|
| Image/mask pairs on disk | **50** |
| Usable genuine scalp-region (class 1) pairs | **0** |
| Unusable as project labels | **50** |
| Pairs that convert cleanly to `0/1/2` | **0** |
| Pairs requiring additional manual annotation to become `0/1/2` | **50** |

---

## 1. Extract / inventory

Original ZIPs were left in place. Extracted copies:

| ZIP | Bytes | SHA-256 | Extract folder |
|---|---:|---|---|
| `archive (1).zip` | 22,369,965 | `794f6306ac922a70e91520c90bdc2a18ecc9357162568c5c0d100f1a3262a89b` | `data/processed/scalp_extra_audit/archive_1_hair_loss_men` |
| `archive (2).zip` | 13,030,920 | `8fcc086aebfe77cc39eda2cda7c6ea894d043bfa797382ddf30c65d72da16388` | `data/processed/scalp_extra_audit/archive_2_hair_loss_women` |
| `archive (3).zip` | 81,448,411 | `ea9d0701974e0b67df2b1cd3b956fa24199763a0f2b2c58ed434c1705ef38905` | `data/processed/scalp_extra_audit/archive_3_bald_people` |

Pairing rule used on disk: `mask_<name>` ↔ `<name>` in the same folder.

### `archive (1).zip` — Hair Loss in Men

- Structure: `1/` … `5/`, each with `front.png`, `mask_front.png`, `top.png`, `mask_top.png`
- CSV: `Hair Loss in Men Segmentation Dataset.csv` (ID + four paths)
- Female/Male folders: none
- Unmatched images/masks on disk: none
- CSV vs ZIP: CSV matches the 10 pairs that are present

### `archive (2).zip` — Hair Loss in Women

- Structure: `1/` … `5/`, each with **only** `top.png` + `mask_top.png`
- CSV: `Hair Loss in Women Segmentation Dataset.csv` lists front **and** top for each ID
- Female/Male folders: none
- Unmatched images/masks on disk: none
- CSV vs ZIP: CSV lists 5 missing front images and 5 missing front masks (`N/front.png`, `N/mask_front.png`). Those files are not in the archive.

### `archive (3).zip` — bald_people

- Structure:
  - `Female/16` … `Female/20` — `top_N.png` + `mask_top_N.png` only (5 subjects)
  - `Male/1` … `Male/15` — `front_N.png`, `mask_front_N.png`, `top_N.png`, `mask_top_N.png` (15 subjects)
- CSV: `bald_people.csv` columns `link,type,gender`
- Female/Male categories: **yes**
- Unmatched images/masks on disk: none
- CSV vs ZIP: CSV lists female front images/masks (`female/16/front_16.png` etc.) that are **not** in the ZIP (5 images + 5 masks missing)

---

## 2. What each mask actually represents

Determined from overlays, not from filenames.

Vendor/marketing pages for similar UniData / UniqueData products sometimes say the masks mark **bald scalp**. **That is not what these sample masks do.**

### Male front + top (archive 1; archive 3 Male)

Foreground = **remaining hair / hair-bearing region**.

- Top-down overlays cover the horseshoe of hair on the sides and back.
- The bald crown / visible scalp is the **hole** (background), not the foreground.
- Front overlays cover thinning hair patches and side hair. Large forehead/scalp skin is usually unmasked.
- One failure case: `archive (1).zip` subject `4/front.png` — foreground is a **thin head-contour line** (~1.6% of pixels), not a filled region.

This is **B. hair** at a coarse region level, **not**:

- A. visible scalp
- C. entire scalp/head region (the bald interior is excluded)
- D. lesion/condition
- fiber-accurate hair segmentation

### Female top (archive 2; archive 3 Female)

Foreground = **entire hair-bearing crown / head silhouette**.

- One solid blob covering hair **and** the visible scalp in the part.
- Forehead / background / clothing usually excluded.
- Does **not** separate scalp from hair.

This is **C. entire scalp/head region** (ROI), not A or B as separate classes.

### Not observed

- No multi-class 0/1/2 masks
- No lesion/condition masks
- No dermoscopic close-up masks

---

## 3. Visual QC

Every on-disk pair has a panel:

Original | Mask (white = foreground) | Overlay (red = foreground)

Saved under `outputs/visualizations/scalp_extra_audit/` (50 panels + `index.html`).

Browse `outputs/visualizations/scalp_extra_audit/index.html`.

Representative evidence:

- Male hair-not-scalp: `archive_1_hair_loss_men__1__top.png.jpg`, `archive_3_bald_people__Male__1__top_1.png.jpg`
- Male front remaining-hair: `archive_1_hair_loss_men__3__front.png.jpg`
- Male contour-only failure: `archive_1_hair_loss_men__4__front.png.jpg`
- Female head ROI: `archive_2_hair_loss_women__2__top.png.jpg`, `archive_3_bald_people__Female__19__top_19.png.jpg`

---

## 4. Mask analysis

All 50 masks:

- Resolution: **1920 × 1080** (matches the paired photo)
- Channels: **3 (RGB)**, PIL mode `RGB`
- Unique gray values after luminance: typically `{0, 255}` or `{0, 128, 255}`
- Kind: binary or near-binary with anti-aliased edges (one archive-1 front mask has a few extra gray levels)
- **Not multi-class**
- Masks were **not converted**

Foreground % (white > 127):

| ZIP | min fg% | max fg% | mean fg% |
|---|---:|---:|---:|
| archive (1) | 1.58 | 45.34 | 18.12 |
| archive (2) | 29.07 | 52.44 | 43.69 |
| archive (3) | 4.50 | 64.81 | 32.79 |

Low male front percentages match small hair patches / contour lines. Higher female percentages match filled crown ROIs.

---

## 5. Image analysis

All 50 photographs:

| Property | Value |
|---|---|
| Resolution | 1920 × 1080 |
| Format | PNG |
| Aspect ratio | 16:9 (1.7778) |
| Frame | whole-head / upper-head, not a tight scalp crop |

Target input for this project: a **highly zoomed-in scalp photograph** labeled `0=background, 1=visible scalp, 2=visible hair`.

These extras are **different**:

- Front: forehead + hairline + upper head, often indoor rooms in the background
- Top: bird’s-eye crown of the whole head
- Visible scalp: often yes (pattern baldness / thinning part)
- Visible hair: yes
- Different viewing angle: yes (front vs top)
- Resembles intended input: **no** — not the close-up camera domain used in the 37 verified images

The photographs could still be annotated from scratch later. The **provided masks are not those labels**.

---

## 6. Can these masks help this project?

### Archive (1) — men, 10 pairs

1. Genuine scalp-region masks? **No**
2. Full visible scalp? **No** (scalp is mostly the unmasked hole)
3. Only partial regions? **Yes** (remaining hair; one contour-only)
4. Include hair? **Yes** (coarse)
5. Include skin outside the scalp? Mask usually excludes forehead/background; photos include both
6. Suitable to convert to 0/1/2? **Not without new annotation.** Inverting the bald hole is unsafe: the hole is the same class as the room/background, and thinning scalp inside “hair” is not separated.
7. Use directly? **No**
8. Require conversion? Conversion would be a new labeling job, not a remap
9. Require additional manual annotation? **Yes, all 10**

### Archive (2) — women, 5 pairs

1. Genuine scalp-region masks? **No**
2. Full visible scalp? Only as part of a mixed ROI
3. Partial? **No** — one filled crown blob
4. Include hair? **Yes, mixed with scalp**
5. Include skin outside the scalp? Usually no (forehead excluded)
6. Convert to 0/1/2? **No** — foreground is scalp+hair together
7. Use directly? **No**
8. Require conversion? Would still need per-pixel scalp vs hair
9. Require additional manual annotation? **Yes, all 5**

### Archive (3) — bald_people, 35 pairs

Same split as above:

- 15 male × 2 views: same as archive (1) — coarse remaining-hair, not bald-scalp
- 5 female top views: same as archive (2) — head/hair ROI

Hugging Face card text for `UniqueData/bald-people-segmentation-dataset` says masks “delineate the bald scalp.” **Visual overlays on this sample contradict that for male images.** Female images are a mixed ROI, not a bald-only mask.

1–9: **not usable as 0/1/2 labels; all 35 need manual re-annotation if these photos are ever used.**

Do not treat these as skin-lesion masks either. They are hair-loss **region** masks, still the wrong classes for this project.

---

## 7. License / source

**Inside the three ZIPs there is no LICENSE, README, DOI, or commercial-use statement.** Only pairing CSVs.

Do not guess a license from that absence.

External pages that match the CSV titles / folder layout (not packaged in the ZIP):

| ZIP | Matching public listing | What that listing says |
|---|---|---|
| archive (1) | [UniDataPro/men-hair-loss-dataset](https://huggingface.co/datasets/UniDataPro/men-hair-loss-dataset), [Unidata product page](https://unidata.pro/datasets/hair-loss-in-men-segmentation-dataset/) | Sample/preview of a larger paid set (~775 people, 4 files each). HF card has been tagged `cc-by-nd-4.0` on search results; Unidata describes a dual model (free sample vs paid full set). |
| archive (2) | [UniDataPro/women-hair-loss-dataset](https://huggingface.co/datasets/UniDataPro/women-hair-loss-dataset), [ud-medical/hair-loss-segmentation-dataset](https://huggingface.co/datasets/ud-medical/hair-loss-segmentation-dataset) | 5-person sample; full set described as paid. CSV in this ZIP lists fronts that are not included. |
| archive (3) | [UniqueData/bald-people-segmentation-dataset](https://huggingface.co/datasets/UniqueData/bald-people-segmentation-dataset) | Sample with Female/Male folders + `bald_people.csv`. Vendor text claims bald-scalp masks; this sample’s overlays do not match that claim for men. |

Attribution / commercial use: **not stated inside the archives.** External Unidata pages describe commercial/paid full datasets. ND-style tags, if they apply, would restrict derivatives. Confirm with the provider before any training use.

These look like **5-person / 20-person previews**, not the full products.

---

## 8. Duplicate check

Compared SHA-256 and 8×8 average-hash (hamming ≤ 6) against:

- 37 verified images
- 37 `scalp-Forked.coco` photographs
- 319 `scalp-data` photographs

**Exact SHA-256 duplicates: none.**

Average-hash hits (not byte-identical; likely false positives at this hash size / different resolutions):

| Extra image | Hit | Hamming | Visual note |
|---|---|---:|---|
| `Female/19/top_19.png` | `scalp-data` `S_507_…` | 1 | Different domain (whole-head salon photo vs close-up). Treat as ahash collision unless a human confirms otherwise. |
| `Female/19/top_19.png` | verified `train__red_…` and forked `red_…` | 6 | Weak; different images. |
| `Male/10/front_10.png` | two `scalp-data` files | 6 | Weak. |
| `Male/4/front_4.png` | `scalp-data` `D_143_…` | 5 | Weak. |
| `Male/8/top_8.png`, `Male/9/top_9.png` | verified/forked `data-04_…` | 6 | Weak; extra is 1920×1080 head, `data-04` is a dense-hair close-up. |

Nothing was added to training. No near-duplicate is strong enough to treat as the same photo.

---

## 9. Conclusions

### `archive (1).zip`

5-person male hair-loss sample. Masks are coarse **remaining-hair** regions (plus one contour-only front). They are not visible-scalp masks and are not 3-class. **Do not convert automatically. Do not train on them as scalp labels.**

### `archive (2).zip`

5-person female top-view sample. Masks are **hair+scalp crown ROIs**. Front files listed in the CSV are missing. **Not usable as 0/1/2.**

### `archive (3).zip`

15 male (front+top) + 5 female (top only). Same two mask styles as archives 1 and 2. Vendor “bald scalp” wording is not supported by the overlays. **Not usable as 0/1/2.**

### Project decision

Keep these archives out of `data/annotations/verified`, `data/train|val|test`, and Region V1 training until (if ever) someone **manually** draws class 1 / class 2 on photos that are accepted as in-domain.

The 37 verified target-domain masks remain the only approved 0/1/2 set.

---

## What was not changed

- `data/raw/scalp_extra/*.zip` (read-only)
- `data/annotations/verified/`
- `data/train/`, `data/val/`, `data/test/`
- `models/checkpoints/`
- Django, frontend, `.env`
- No training, no pseudo-labels, no 0/1/2 conversion
