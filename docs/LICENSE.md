# Licenses

## This project

Application code in this repository is original to **scalp-region-ai**. It does not copy Django application logic from `scalp-ai`.

Record a project license here when you choose one. Until then, treat the code as all-rights-reserved unless the owner states otherwise.

## Datasets

Exact dataset licenses are recorded from the ZIP contents during audit. **Do not assume** that “free to download” means free for commercial use.

See `docs/DATASET_AUDIT.md` for the current findings. If a ZIP is missing, its license is **unknown**.

Snapshot after the first audit (re-run the script after replacing ZIPs):

### scalp-data.zip (Roboflow export)

- Source stated in ZIP: `https://universe.roboflow.com/webdevv/scalp-data-1d5ku`
- License stated in ZIP README + COCO `licenses` field: **CC BY 4.0**
- Attribution: required under CC BY 4.0 if that statement is relied on
- Commercial use: CC BY 4.0 allows commercial use **with attribution**; this is the ZIP’s stated term, not an independent legal opinion
- Content: condition polygons (`d`, `ds`, `o`, `s`). The category named `scalp` has **zero annotations** (Roboflow placeholder). **Not usable as scalp-region masks.**

### scalp-Forked.coco.zip (Roboflow export)

- Source stated in ZIP: `https://universe.roboflow.com/webdevv/scalp-bo6xy-lohcq`
- License stated in ZIP README + COCO `licenses` field: **CC BY 4.0**
- Attribution: required under CC BY 4.0 if that statement is relied on
- Commercial use: same caveat as above
- Content: condition classes including `Clear_scalp`, `Healthy Scalp`, `White_flakes`, `Yellow_sebum`, `Redness`, `Pimples`. **Not usable as scalp-region or hair masks.**

### hair-mask-dataset.zip

- ZIP internal name: `A skin lesion hair mask dataset with fine-grained annotations`
- License **inside the ZIP**: not present (only a U-Net helper readme)
- External publisher page (Mendeley Data DOI `10.17632/j5ywpd2p27`, not bundled): lists **CC BY 4.0**; source images described as ISIC 2018 CC0
- Attribution: if the Mendeley CC BY 4.0 listing is used, attribution to Sk Imran Hossain / the dataset paper is required
- Commercial use: **uncertain from the ZIP alone**; do not treat the archive as licensed until the Mendeley/paper terms are accepted
- Domain: 500 dermoscopic **skin-lesion** photographs + binary hair masks. Not dense scalp close-ups. Sparse hair is common. Do not assume it will transfer to this project’s target photos.

Fields recorded per dataset, when present:

- source
- license text / SPDX-like name if stated
- attribution requirements
- commercial-use permission **only if explicitly documented**
- remaining uncertainty

## Third-party libraries

Installed Python packages keep their own licenses (Django, PyTorch, segmentation_models_pytorch, Pillow, NumPy, OpenCV, etc.). Review those licenses before any commercial distribution.
