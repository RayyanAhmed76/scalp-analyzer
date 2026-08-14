# Dataset Audit

Generated: 2026-08-13 09:19 UTC

This audit inspects the original ZIP files **without modifying them**.
Class meanings are recorded from annotation files only. Filenames are not used as proof of class identity.

## Copy provenance

# Raw ZIP provenance

The original download files were **copied**, not moved or edited.

| Project path | Copied from (original filename unchanged on disk) |
|--------------|---------------------------------------------------|
| `data/raw/scalp/scalp-Forked.coco.zip` | `D:\chrome downloads\scalp-Forked.coco.zip` |
| `data/raw/scalp/scalp-data.zip` | `D:\chrome downloads\scalp-data-Forked on 8-12-2026.coco.zip` |
| `data/raw/hair/hair-mask-dataset.zip` | `D:\chrome downloads\A skin lesion hair mask dataset with fine-grained annotations.zip` |

The download-folder originals were left untouched.

The `scalp-data.zip` filename in this repo is the project’s expected slot. It is **not** proof that the archive is a “scalp-region” dataset. The audit must read annotation category names from inside the ZIP.

The hair archive title mentions skin-lesion hair masks. That is a domain clue for QC, not a class-definition. Inspect the actual masks before any training use.



## Training gate

**NOT_READY_FOR_TRAINING**

Training is blocked until verified 3-class (background/scalp/hair) masks exist and are approved. Existing condition annotations must not be unioned or reused as scalp masks.

- Scalp mask status: ROBOFLOW_PLACEHOLDER_ONLY — a category named `scalp` exists with zero annotations. It is not a scalp-region mask.
- Hair mask status: BINARY_HAIR_MASK_FILES_PRESENT — combined hair vs background in this archive, but domain is dermoscopic skin-lesion photography, not dense scalp close-ups. Unverified for this project. Sparse hair is a documented limitation.
- Condition-like categories observed: ['Clear_scalp', 'Healthy Scalp', 'Pimples', 'Redness', 'White_flakes', 'Yellow_sebum']

## Critical reuse rules

- Do **not** union condition polygons to create a scalp mask.
- Do **not** treat `Clear_scalp` or `Healthy Scalp` as a full scalp-region mask.
- Do **not** infer hidden scalp underneath hair.
- Do **not** label dandruff/flakes as hair or scalp.
- Do **not** merge datasets before this audit is reviewed.

## Dataset: `scalp-data`

- Expected path: `D:\hairscalp\scalp-region-ai\data\raw\scalp\scalp-data.zip`
- Present: `True`
- Status: `AUDITED`
- Size (bytes): `16660529`
- SHA-256: `b7c288d9935821bb2a2b3160016bbda06df87d1fa8f185eb705e953fac4710df`
- Members in ZIP: `322`
- Photograph count: `319`
- Pixel-mask file count: `0`
- Overlay file count: `0`
- Image formats (sampled): `{'JPEG': 40}`
- Sampled dimensions: `[{'width': 900, 'height': 650, 'sampled_count': 40}]`
- Unreadable sampled images: `[]`
- Duplicate image basenames: `[]`
- Observed split/folder tokens: `['train']`
- Annotation files: `['train/_annotations.coco.json', 'README.roboflow.txt', 'README.dataset.txt']`
- Possible mask files: `0` (names sampled: `[]`)
- License/readme files: `['README.roboflow.txt', 'README.dataset.txt']`
- License: [{"id": 1, "url": "https://creativecommons.org/licenses/by/4.0/", "name": "CC BY 4.0"}]
- Source: https://universe.roboflow.com/webdevv/scalp-data-1d5ku
- Attribution requirements: CC BY 4.0 stated in the COCO licenses field — attribution required if relied upon
- Commercial-use terms: CC BY 4.0 as stated in the ZIP allows commercial use with attribution; this is the archive’s claim, not an independent legal opinion

### COCO annotation files

#### `train/_annotations.coco.json`

- Annotation format: COCO
- Images listed in JSON: `319`
- Annotation count: `1695`
- Category names (exact): `['scalp', 'd', 'ds', 'o', 's']`
- Annotation counts by category: `{'o': 275, 'd': 1097, 'ds': 250, 's': 73}`
- Segmentation types: `{'polygon': 1695, 'has_bbox': 1695}`
- Declared image dimensions: `[(900, 650)]`
- Missing images vs ZIP: `0` (sample `[]`)
- Images without annotations: `70`
- Orphan annotations: `0`
- Malformed annotations: `0`
- Used category names: `['o', 'd', 'ds', 's']`
- Unused categories (zero annotations): `['scalp']`
- Literal used `scalp` category: `False` (placeholder-only: `True`)
- Literal used `hair` category: `False`
- Condition-like categories observed: `[]`
- COCO licenses field: `[{'id': 1, 'url': 'https://creativecommons.org/licenses/by/4.0/', 'name': 'CC BY 4.0'}]`
- Info field: `{'year': '2026', 'version': 'dataset', 'description': 'Exported from roboflow.com', 'contributor': '', 'url': 'https://public.roboflow.com/object-detection/undefined', 'date_created': '2026-08-12T09:26:20+00:00'}`

Category names are recorded exactly as written. Condition-like names are NOT treated as scalp-region masks. Clear_scalp / Healthy Scalp / similar labels are not full scalp masks.

### License / README excerpts (verbatim, truncated)

#### `README.roboflow.txt`

```
scalp-data - vdataset scalp-data-1d5ku
==============================

This dataset was exported via roboflow.com on August 12, 2026 at 9:26 AM GMT

Roboflow is an end-to-end computer vision platform that helps you
* collaborate with your team on computer vision projects
* collect & organize images
* understand and search unstructured image data
* annotate, and create datasets
* export, train, and deploy computer vision models
* use active learning to improve your dataset over time

For state of the art Computer Vision training notebooks you can use with this dataset,
visit https://github.com/roboflow/notebooks

To find over 100k other datasets and pre-trained models, visit https://universe.roboflow.com

The dataset includes 319 images.
Scalp are annotated in COCO format.

No pre-processing or augmentation was applied.
```

#### `README.dataset.txt`

```
# scalp-data > scalp-data-1d5ku
https://universe.roboflow.com/webdevv/scalp-data-1d5ku

Provided by a Roboflow user
License: CC BY 4.0

First do annotations for only 3 classes:

**1. Dandruff:** closed shaped objects, bright white, non-uniform with rest of the scalp, that look like speck of dust, annotate dandruff on both scalp and the big ones on hair strands

**2. Oiliness:** shiny big patches on scalp/only on scalp
 
**3. Senstive:** any red/orange/brown/scar patches
 
**4. Null Image:**  Images with no objects will be marked null
```

## Dataset: `scalp-Forked.coco`

- Expected path: `D:\hairscalp\scalp-region-ai\data\raw\scalp\scalp-Forked.coco.zip`
- Present: `True`
- Status: `AUDITED`
- Size (bytes): `9330855`
- SHA-256: `391caf390ee7c54251f7bf6556f3a56cceec429370cc2b1b3212c3cfe0604098`
- Members in ZIP: `42`
- Photograph count: `37`
- Pixel-mask file count: `0`
- Overlay file count: `0`
- Image formats (sampled): `{'PNG': 19, 'JPEG': 11, 'WEBP': 7}`
- Sampled dimensions: `[{'width': 247, 'height': 274, 'sampled_count': 1}, {'width': 378, 'height': 245, 'sampled_count': 1}, {'width': 2121, 'height': 1414, 'sampled_count': 1}, {'width': 1200, 'height': 800, 'sampled_count': 1}, {'width': 361, 'height': 415, 'sampled_count': 1}, {'width': 720, 'height': 450, 'sampled_count': 1}, {'width': 784, 'height': 393, 'sampled_count': 1}, {'width': 397, 'height': 349, 'sampled_count': 1}, {'width': 510, 'height': 374, 'sampled_count': 1}, {'width': 539, 'height': 542, 'sampled_count': 1}, {'width': 1200, 'height': 675, 'sampled_count': 1}, {'width': 1110, 'height': 600, 'sampled_count': 1}, {'width': 936, 'height': 702, 'sampled_count': 1}, {'width': 360, 'height': 371, 'sampled_count': 1}, {'width': 1377, 'height': 918, 'sampled_count': 1}, {'width': 1500, 'height': 1000, 'sampled_count': 1}, {'width': 351, 'height': 261, 'sampled_count': 1}, {'width': 1500, 'height': 1052, 'sampled_count': 1}, {'width': 350, 'height': 205, 'sampled_count': 1}, {'width': 362, 'height': 418, 'sampled_count': 1}]`
- Unreadable sampled images: `[]`
- Duplicate image basenames: `[]`
- Observed split/folder tokens: `['test', 'train', 'valid']`
- Annotation files: `['test/_annotations.coco.json', 'train/_annotations.coco.json', 'valid/_annotations.coco.json', 'README.roboflow.txt', 'README.dataset.txt']`
- Possible mask files: `0` (names sampled: `[]`)
- License/readme files: `['README.roboflow.txt', 'README.dataset.txt']`
- License: [{"id": 1, "url": "https://creativecommons.org/licenses/by/4.0/", "name": "CC BY 4.0"}]
- Source: https://universe.roboflow.com/webdevv/scalp-bo6xy-lohcq
- Attribution requirements: CC BY 4.0 stated in the COCO licenses field — attribution required if relied upon
- Commercial-use terms: CC BY 4.0 as stated in the ZIP allows commercial use with attribution; this is the archive’s claim, not an independent legal opinion

### COCO annotation files

#### `test/_annotations.coco.json`

- Annotation format: COCO
- Images listed in JSON: `5`
- Annotation count: `12`
- Category names (exact): `['scalp', 'Clear_scalp', 'Dry_surface', 'Healthy Scalp', 'Oily', 'Pimples', 'Redness', 'Shiny_surface', 'Skin_trouble', 'White_flakes', 'Yellow_sebum']`
- Annotation counts by category: `{'Healthy Scalp': 2, 'Clear_scalp': 2, 'Yellow_sebum': 4, 'Oily': 2, 'Shiny_surface': 2}`
- Segmentation types: `{'polygon': 12, 'has_bbox': 12}`
- Declared image dimensions: `[(247, 274), (361, 415), (378, 245), (720, 450), (1200, 800)]`
- Missing images vs ZIP: `0` (sample `[]`)
- Images without annotations: `0`
- Orphan annotations: `0`
- Malformed annotations: `0`
- Used category names: `['Healthy Scalp', 'Clear_scalp', 'Yellow_sebum', 'Oily', 'Shiny_surface']`
- Unused categories (zero annotations): `['scalp', 'Dry_surface', 'Pimples', 'Redness', 'Skin_trouble', 'White_flakes']`
- Literal used `scalp` category: `False` (placeholder-only: `True`)
- Literal used `hair` category: `False`
- Condition-like categories observed: `['Clear_scalp', 'Healthy Scalp', 'Pimples', 'Redness', 'White_flakes', 'Yellow_sebum']`
- COCO licenses field: `[{'id': 1, 'url': 'https://creativecommons.org/licenses/by/4.0/', 'name': 'CC BY 4.0'}]`
- Info field: `{'year': '2026', 'version': 'dataset', 'description': 'Exported from roboflow.com', 'contributor': '', 'url': 'https://public.roboflow.com/object-detection/undefined', 'date_created': '2026-08-12T09:33:50+00:00'}`

Category names are recorded exactly as written. Condition-like names are NOT treated as scalp-region masks. Clear_scalp / Healthy Scalp / similar labels are not full scalp masks.

#### `train/_annotations.coco.json`

- Annotation format: COCO
- Images listed in JSON: `22`
- Annotation count: `49`
- Category names (exact): `['scalp', 'Clear_scalp', 'Dry_surface', 'Healthy Scalp', 'Oily', 'Pimples', 'Redness', 'Shiny_surface', 'Skin_trouble', 'White_flakes', 'Yellow_sebum']`
- Annotation counts by category: `{'Oily': 3, 'White_flakes': 19, 'Dry_surface': 3, 'Redness': 5, 'Healthy Scalp': 3, 'Clear_scalp': 3, 'Shiny_surface': 4, 'Pimples': 8, 'Skin_trouble': 1}`
- Segmentation types: `{'polygon': 49, 'has_bbox': 49}`
- Declared image dimensions: `[(350, 205), (351, 261), (357, 497), (370, 243), (385, 242), (397, 349), (472, 483), (510, 374), (539, 542), (555, 408), (627, 418), (768, 472), (784, 393), (800, 449), (800, 560), (936, 702), (1110, 600), (1200, 675), (1377, 918), (1500, 1000), (1500, 1052), (2121, 1414)]`
- Missing images vs ZIP: `0` (sample `[]`)
- Images without annotations: `0`
- Orphan annotations: `0`
- Malformed annotations: `0`
- Used category names: `['Oily', 'White_flakes', 'Dry_surface', 'Redness', 'Healthy Scalp', 'Clear_scalp', 'Shiny_surface', 'Pimples', 'Skin_trouble']`
- Unused categories (zero annotations): `['scalp', 'Yellow_sebum']`
- Literal used `scalp` category: `False` (placeholder-only: `True`)
- Literal used `hair` category: `False`
- Condition-like categories observed: `['Clear_scalp', 'Healthy Scalp', 'Pimples', 'Redness', 'White_flakes', 'Yellow_sebum']`
- COCO licenses field: `[{'id': 1, 'url': 'https://creativecommons.org/licenses/by/4.0/', 'name': 'CC BY 4.0'}]`
- Info field: `{'year': '2026', 'version': 'dataset', 'description': 'Exported from roboflow.com', 'contributor': '', 'url': 'https://public.roboflow.com/object-detection/undefined', 'date_created': '2026-08-12T09:33:50+00:00'}`

Category names are recorded exactly as written. Condition-like names are NOT treated as scalp-region masks. Clear_scalp / Healthy Scalp / similar labels are not full scalp masks.

#### `valid/_annotations.coco.json`

- Annotation format: COCO
- Images listed in JSON: `10`
- Annotation count: `26`
- Category names (exact): `['scalp', 'Clear_scalp', 'Dry_surface', 'Healthy Scalp', 'Oily', 'Pimples', 'Redness', 'Shiny_surface', 'Skin_trouble', 'White_flakes', 'Yellow_sebum']`
- Annotation counts by category: `{'Healthy Scalp': 2, 'Clear_scalp': 2, 'White_flakes': 10, 'Redness': 5, 'Yellow_sebum': 1, 'Dry_surface': 4, 'Skin_trouble': 1, 'Pimples': 1}`
- Segmentation types: `{'polygon': 26, 'has_bbox': 26}`
- Declared image dimensions: `[(360, 371), (362, 418), (368, 242), (611, 555), (612, 408), (640, 480), (650, 442), (1378, 919), (1500, 998), (1824, 1064)]`
- Missing images vs ZIP: `0` (sample `[]`)
- Images without annotations: `0`
- Orphan annotations: `0`
- Malformed annotations: `0`
- Used category names: `['Healthy Scalp', 'Clear_scalp', 'White_flakes', 'Redness', 'Yellow_sebum', 'Dry_surface', 'Skin_trouble', 'Pimples']`
- Unused categories (zero annotations): `['scalp', 'Oily', 'Shiny_surface']`
- Literal used `scalp` category: `False` (placeholder-only: `True`)
- Literal used `hair` category: `False`
- Condition-like categories observed: `['Clear_scalp', 'Healthy Scalp', 'Pimples', 'Redness', 'White_flakes', 'Yellow_sebum']`
- COCO licenses field: `[{'id': 1, 'url': 'https://creativecommons.org/licenses/by/4.0/', 'name': 'CC BY 4.0'}]`
- Info field: `{'year': '2026', 'version': 'dataset', 'description': 'Exported from roboflow.com', 'contributor': '', 'url': 'https://public.roboflow.com/object-detection/undefined', 'date_created': '2026-08-12T09:33:50+00:00'}`

Category names are recorded exactly as written. Condition-like names are NOT treated as scalp-region masks. Clear_scalp / Healthy Scalp / similar labels are not full scalp masks.

### License / README excerpts (verbatim, truncated)

#### `README.roboflow.txt`

```
scalp - vdataset scalp-bo6xy-lohcq
==============================

This dataset was exported via roboflow.com on August 12, 2026 at 9:33 AM GMT

Roboflow is an end-to-end computer vision platform that helps you
* collaborate with your team on computer vision projects
* collect & organize images
* understand and search unstructured image data
* annotate, and create datasets
* export, train, and deploy computer vision models
* use active learning to improve your dataset over time

For state of the art Computer Vision training notebooks you can use with this dataset,
visit https://github.com/roboflow/notebooks

To find over 100k other datasets and pre-trained models, visit https://universe.roboflow.com

The dataset includes 37 images.
Scalp are annotated in COCO format.

No pre-processing or augmentation was applied.
```

#### `README.dataset.txt`

```
# scalp > scalp-bo6xy-lohcq
https://universe.roboflow.com/webdevv/scalp-bo6xy-lohcq

Provided by a Roboflow user
License: CC BY 4.0
```

## Dataset: `hair-mask-dataset`

- Expected path: `D:\hairscalp\scalp-region-ai\data\raw\hair\hair-mask-dataset.zip`
- Present: `True`
- Status: `AUDITED`
- Size (bytes): `444270971`
- SHA-256: `3516674e2527b7dd3c0ddc9c65b7b2018dc63eea3e062785cddcb8769da735f5`
- Members in ZIP: `1507`
- Photograph count: `500`
- Pixel-mask file count: `500`
- Overlay file count: `500`
- Image formats (sampled): `{'PNG': 40}`
- Sampled dimensions: `[{'width': 512, 'height': 512, 'sampled_count': 40}]`
- Unreadable sampled images: `[]`
- Duplicate image basenames: `[]`
- Observed split/folder tokens: `[]`
- Annotation files: `[]`
- Possible mask files: `500` (names sampled: `['A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000004.png', 'A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000022.png', 'A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000032.png', 'A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000042.png', 'A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000043.png', 'A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000046.png', 'A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000059.png', 'A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000069.png', 'A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000071.png', 'A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000074.png', 'A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000094.png', 'A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000098.png', 'A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000095.png', 'A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000100.png', 'A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000101.png', 'A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000102.png', 'A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000103.png', 'A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000112.png', 'A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000115.png', 'A skin lesion hair mask dataset with fine-grained annotations/hair_mask/ISIC_0000113.png']`)
- License/readme files: `['A skin lesion hair mask dataset with fine-grained annotations/additional_materials/unet/readme']`
- License: see excerpts in this report — exact text recorded, not inferred
- Source: unknown — not documented inside this ZIP yet
- Attribution requirements: unknown
- Commercial-use terms: unknown — do not assume free-to-download means commercial-use

### Annotation format

No COCO `images/annotations/categories` JSON was parsed from this ZIP.

### License / README excerpts (verbatim, truncated)

#### `A skin lesion hair mask dataset with fine-grained annotations/additional_materials/unet/readme`

```
unet for helping with mask generation process
```

## Suitability for this project

Target classes for **new** annotations:

- `0` background
- `1` scalp (visible/exposed scalp skin only)
- `2` hair (all visible hair fibers, one combined class)

If genuine scalp + hair masks are not yet available: **NOT_READY_FOR_TRAINING**.

### Scalp ZIPs

Roboflow exports include an unused category named `scalp` with zero annotations.
Used labels are condition abbreviations or condition names. Do not union them into a scalp mask.
The bundled README for `scalp-data` describes dandruff / oiliness / sensitive annotation instructions.
Those are **not** visible-scalp-region masks for this project.

### Hair ZIP

Pixel-level binary masks exist under `hair_mask/` (white = hair, black = background in sampled files).
Photographs are 512×512 dermoscopic **skin-lesion** images (ISIC filenames), not dense scalp close-ups.
Sampled hair coverage ranged from well under 1% to tens of percent — sparse hair is common.
No license file is bundled. An external Mendeley listing (DOI 10.17632/j5ywpd2p27) states CC BY 4.0; that claim is **not** inside the ZIP.
Do not assume this dataset will perform well on the target scalp photographs.

Next step: create 50–100 new verified masks using `docs/ANNOTATION_GUIDE.md`.
