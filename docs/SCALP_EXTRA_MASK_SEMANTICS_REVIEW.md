# Scalp extra mask semantics review

Generated: 2026-08-13

Re-investigation of the three `data/raw/scalp_extra/` archives after they were described as scalp-masking data.

This review does **not** discard the datasets. It also does **not** convert masks, train, or add anything to the 37-image verified set.

Original ZIPs were not modified. Panels: `outputs/visualizations/scalp_extra_semantics_review/`

**Important correction to the first audit:** those overlays treated every pixel `> 127` as one foreground. Many masks actually store **three** gray values (`0`, `128`, `255`). Thresholding at 127 merged two different classes and hid the scalp channel.

---

## Selected pairs

| Archive | Pair | Why selected |
|---|---|---|
| (1) men | `1/top.png` | large 3-level top mask |
| (1) men | `3/front.png` | binary front, obvious bald crown |
| (2) women | `1/top.png` | thinning blonde top |
| (2) women | `2/top.png` | dark hair + part |
| (3) male | `Male/1/top_1.png` | closed crown hole |
| (3) male | `Male/7/front_7.png` | binary front, high hairline |
| (3) female | `Female/16/top_16.png` | 3-level, 9% mid-gray |
| (3) female | `Female/19/top_19.png` | 3-level, thin mid-gray part |

Each pair has:

1. original
2. raw mask as stored
3. stored-foreground overlay
4. inverted overlay
5. FG-only / BG-only

plus a second panel that colors **exact** gray levels: `0` / `128` / `255`.

Open `outputs/visualizations/scalp_extra_semantics_review/index.html` and the `levels__*.jpg` files.

---

## Hypothesis tests (from pixels, not names)

Legend used below:

- **A** foreground = scalp
- **B** foreground = hair
- **C** foreground = scalp + hair / head ROI
- **D** remaining hair after some removal
- **E** another region

“Foreground” is **not** a single bit. Where the raw mask has three values, each value is tested.

### Archive (1) — `1/top.png`

Raw unique grays: `0` (60.1%), `128` (23.7%), `255` (16.3%).

| Value | Overlay covers | Brightness of those photo pixels |
|---|---|---:|
| 255 (red) | remaining hair on sides/back | 103.9 (dark) |
| 128 (green) | visible bald / thinning scalp on the crown | 159.0 (skin-like) |
| 0 | room + shoulders | 164.9 |

- A for the whole “foreground”? **No**
- A for gray `128`? **Yes** — this is visible scalp
- B for gray `255`? **Yes** — this is hair
- C? **No** — scalp and hair are already split
- D? **No**
- E? **No**

This pair is already a 3-class mask in `{0,128,255}`.

### Archive (1) — `3/front.png`

Raw unique grays: `0`, `255` only.

- `255` overlay = residual hair patches only (brightness 95)
- `0` = bald crown + forehead + room together
- A **No** · B **Yes** (`255` = hair) · C **No** · D **No**
- Enclosed hole: **none**. Scalp is not a closed island; it opens into the face and room.

### Archive (2) — `1/top.png` and `2/top.png`

Both are 3-level. Mid-gray is tiny (`128` ≈ 0.65%).

- `255` overlay = hair (excludes the part)
- `128` overlay = the **visible scalp along the part line** (green tracks the part)
- `0` = exterior background, and any scalp not drawn as 128

- A for `128`? **Yes, but only the labeled part**, not every pixel of visible scalp
- B for `255`? **Yes**
- C? **No** (not a single mixed ROI once 128 is separated)
- The first audit’s “female = mixed ROI” conclusion was an artifact of merging 128 into 255

### Archive (3) male — `Male/1/top_1.png`

Raw: `0` 55.8%, `128` 17.1%, `255` 27.1%.

This encoding is **not** the same as archive (1) top / female 16.

- `255` (red) = denser hair on the rim
- `128` (green) = **thinning hair** between rim and crown (not bare scalp)
- `0` = **bald crown and the room** (same value)

- A for stored FG (`>127`)? **No**
- B for `255` and for `128`? **Yes** (two hair densities)
- Visible scalp sits in `0`, but so does the floor
- Enclosed `0` inside the hair ring **does** match the bald patch (hole brightness 200 vs hair 43)

### Archive (3) male — `Male/7/front_7.png`

Binary `0` / `255`.

- `255` = hair
- `0` = scalp + face + room
- No mid-gray, no enclosed hole
- A **No** · B **Yes** · C **No**

### Archive (3) female — `Female/16/top_16.png`

Raw: `0` 45.4%, `128` 9.1%, `255` 45.4%.

- `255` = hair
- `128` = visible scalp along the part / thinning (brightness 177, skin-like)
- `0` = exterior only

Same mapping as archive (1) `1/top.png`: **128 = scalp, 255 = hair, 0 = background.**

### Archive (3) female — `Female/19/top_19.png`

Same three values, but `128` is only 0.93% — the oval of the part.

- `255` = hair
- `128` = labeled visible scalp in the part
- `0` = exterior
- Scalp that is visible through hair *outside* that oval is not in 128

---

## Answers

### 1. Does any mask directly represent visible scalp?

**Yes, as gray value 128**, on some 3-level masks.

Confirmed on:

- archive (1) `1/top.png`
- archive (2) `2/top.png` (part line only)
- archive (3) `Female/16/top_16.png`
- archive (3) `Female/19/top_19.png` (part oval only)

It is **not** the white (`255`) class. Treating the whole mask as a binary “scalp mask” is wrong.

### 2. Does any mask represent a complete scalp/head ROI?

**No inspected pair** is a single filled head silhouette that mixes scalp+hair as one class, once 128 and 255 are read separately.

Binary masks (`255` vs `0`) are hair-vs-everything, not a head ROI.

### 3. Does any mask represent hair?

**Yes.** White `255` is hair on every inspected pair.

On archive (3) `Male/1/top_1.png`, `128` is also hair (thinning), not scalp.

### 4. Can scalp theoretically be derived from the available masks?

**Sometimes, with different recipes. There is no one formula for all 50 pairs.**

Two incompatible recipes both appear in this dump:

| Recipe | Scalp | Hair | Background | Verified on |
|---|---|---|---|---|
| **R1 remap** | `mask == 128` | `mask == 255` | `mask == 0` | (1) `1/top`; (2) part line; (3) Female 16 / 19 |
| **R2 hole-fill** | `0` pixels enclosed by `(128\|255)` | `128 or 255` | remaining `0` | (3) `Male/1/top_1` |

Applying R1 to the male top would label **thinning hair as scalp**.  
Applying R2 to Female 16 would ignore the already-correct 128 scalp channel.

Front views generally **cannot** derive scalp: bald skin is the same `0` as face and room, and the hair region does not enclose it.

### 5. Exact operation to produce 0 / 1 / 2

**Do not run this yet.** For documentation only.

If a pair has been verified as R1:

```
out[mask == 0]   = 0   # background
out[mask == 128] = 1   # visible scalp
out[mask == 255] = 2   # hair
```

If a pair has been verified as R2:

```
hair = (mask == 128) | (mask == 255)
scalp = binary_fill_holes(hair) & ~hair
out[hair]  = 2
out[scalp] = 1
# remaining pixels stay 0
```

No other automatic rule is justified from the inspected pixels.

### 6. How many images could potentially be converted without manual annotation?

**Zero under a single global rule.**

Census of all 50 on-disk pairs:

| Kind | Count |
|---|---:|
| 3-level `{0,128,255}` | 39 |
| binary `{0,255}` | 10 |
| `{0,128}` only (archive 1 `4/front`, contour) | 1 |

Without drawing new masks, conversion is only possible **after each pair is assigned R1, R2, or unusable**.

Inspected and recipe-ready (8):

| Pair | Recipe | Caveat |
|---|---|---|
| (1) `1/top` | R1 | looks complete on this photo |
| (1) `3/front` | none | scalp fused with room |
| (2) `1/top`, `2/top` | R1 | 128 is a thin part; other visible scalp may be unlabeled |
| (3) `Male/1/top_1` | R2 | 128 is thinning hair, not scalp |
| (3) `Male/7/front_7` | none | binary hair vs rest |
| (3) `Female/16/top_16` | R1 | strongest female 3-class example |
| (3) `Female/19/top_19` | R1 | 128 only the part oval |

Upper bound if every remaining 3-level **top** view matched one of those recipes: on the order of the 30 top views, not the 20 fronts. That bound is **not** a convert-now count. Male vs female inside archive (3) already disagree on what 128 means.

### 7. Which images cannot be reliably converted?

Cannot convert without new annotation:

- **All front views** (20) — scalp opens into face/room; several are binary hair-only; archive (1) `4/front` is a contour line (`0`/`128` only, 1.58% FG)
- **Binary tops** with no 128: archive (1) `5/top`; archive (3) `Male/7/top_7`; archive (3) `Female/18`, `Female/20`
- **Any 3-level pair whose 128 has not been checked** — 128 is scalp on some images and thinning hair on others
- Photos that are whole-head 1920×1080, even if class IDs remap, are still **out of the zoomed-in target domain** (separate issue from mask math)

---

## All-50 gray-level census (no conversion)

Front vs top:

- Archive (1): 5 front + 5 top. Three fronts / one top are binary or contour.
- Archive (2): 5 top only (CSV fronts are missing from the ZIP). All five have a small 128 band (0.48–2.98%).
- Archive (3): 15 male front + 15 male top + 5 female top. Female 18 and 20 are binary. Several male fronts are binary.

Full table is in the investigation notes from `scripts/review_scalp_extra_semantics.py` plus the census run; masks were not rewritten.

---

## What this means for the project

The datasets **should not be discarded**. Several top-view masks already contain a scalp channel (`128`) or a recoverable bald hole.

They also **must not be bulk-converted**. The same number 128 means visible scalp in one pair and thinning hair in another.

Recommended next step (not done here): classify every remaining pair as R1 / R2 / unusable from a 0/128/255 overlay, then convert only the consistent subset — still as extra data, not mixed into the 37 verified close-ups without a separate domain decision.

---

## Files written

- `docs/SCALP_EXTRA_MASK_SEMANTICS_REVIEW.md` (this file)
- `outputs/visualizations/scalp_extra_semantics_review/*.jpg`
- `outputs/visualizations/scalp_extra_semantics_review/index.html`
- `outputs/audit/scalp_extra_semantics_review.json`

Not modified: original ZIPs, `data/annotations/verified/`, train/val/test, checkpoints, Django, frontend, `.env`.
