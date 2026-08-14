#!/usr/bin/env python
"""Create original / ground-truth / overlay QC panels.

Colors:
    SCALP candidates that are *verified new 3-class masks* = GREEN
    HAIR candidates that are *verified new 3-class masks* = BLUE

Source condition annotations are rendered in MAGENTA and labeled
SOURCE ANNOTATION — NOT A SCALP/HAIR MASK.

Never fabricates masks. If a ZIP has no usable annotations, writes a
skip record instead of inventing overlays.
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.constants import CLASS_HAIR, CLASS_SCALP, HAIR_COLOR_RGB, SCALP_COLOR_RGB
from ml.postprocessing import build_overlay

OUT_DIR = ROOT / "outputs" / "visualizations"
SOURCE_COLOR = (192, 38, 211)  # magenta — source/condition, not scalp/hair
MAX_PANEL_WIDTH = 480


def _font(size: int = 18):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _resize_to_width(image: Image.Image, width: int) -> Image.Image:
    if image.width <= width:
        return image
    ratio = width / image.width
    return image.resize((width, max(1, int(image.height * ratio))), Image.BILINEAR)


def _label_bar(width: int, text: str, color=(15, 23, 42)) -> Image.Image:
    bar = Image.new("RGB", (width, 36), color)
    draw = ImageDraw.Draw(bar)
    draw.text((10, 8), text, fill=(248, 250, 252), font=_font(16))
    return bar


def stack_panel(original: Image.Image, gt: Image.Image, overlay: Image.Image, title: str) -> Image.Image:
    original = _resize_to_width(original.convert("RGB"), MAX_PANEL_WIDTH)
    gt = _resize_to_width(gt.convert("RGB"), MAX_PANEL_WIDTH)
    overlay = _resize_to_width(overlay.convert("RGB"), MAX_PANEL_WIDTH)
    w = original.width
    gt = gt.resize(original.size, Image.NEAREST)
    overlay = overlay.resize(original.size, Image.BILINEAR)
    title_bar = _label_bar(w * 3 + 20, title)
    canvas = Image.new("RGB", (w * 3 + 20, original.height + 72), (248, 250, 252))
    canvas.paste(title_bar, (0, 0))
    y = 36
    for i, (img, caption) in enumerate(
        ((original, "original"), (gt, "ground truth"), (overlay, "overlay"))
    ):
        x = 10 + i * w
        canvas.paste(_label_bar(w, caption, (30, 41, 59)), (x, y))
        canvas.paste(img, (x, y + 36))
    return canvas


def colorize_class_mask(mask: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    rgb[mask == CLASS_SCALP] = np.array(SCALP_COLOR_RGB, dtype=np.uint8)
    rgb[mask == CLASS_HAIR] = np.array(HAIR_COLOR_RGB, dtype=np.uint8)
    return rgb


def overlay_binary(original: np.ndarray, binary: np.ndarray, color) -> np.ndarray:
    out = original.astype(np.float32).copy()
    region = binary > 0
    if np.any(region):
        color_arr = np.array(color, dtype=np.float32)
        out[region] = out[region] * 0.55 + color_arr * 0.45
    return np.clip(out, 0, 255).astype(np.uint8)


def visualize_verified_masks(limit: int = 12) -> list[Path]:
    """Visualize new 3-class masks from data/annotations or data/train."""
    written = []
    search_roots = [
        ROOT / "data" / "annotations" / "verified",
        ROOT / "data" / "train",
        ROOT / "data" / "val",
        ROOT / "data" / "test",
    ]
    pairs = []
    for root in search_roots:
        images_dir = root / "images" if (root / "images").is_dir() else root
        masks_dir = root / "masks"
        if not masks_dir.is_dir():
            continue
        for mask_path in sorted(masks_dir.glob("*.png")):
            for ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                image_path = images_dir / f"{mask_path.stem}{ext}"
                if image_path.is_file():
                    pairs.append((image_path, mask_path, root.name))
                    break
    dest = OUT_DIR / "verified_3class"
    dest.mkdir(parents=True, exist_ok=True)
    for image_path, mask_path, split in pairs[:limit]:
        image = np.asarray(Image.open(image_path).convert("RGB"))
        mask = np.asarray(Image.open(mask_path).convert("L"))
        if image.shape[:2] != mask.shape[:2]:
            mask_img = Image.fromarray(mask).resize((image.shape[1], image.shape[0]), Image.NEAREST)
            mask = np.asarray(mask_img)
        gt = colorize_class_mask(mask)
        overlay = build_overlay(image, mask)
        panel = stack_panel(
            Image.fromarray(image),
            Image.fromarray(gt),
            Image.fromarray(overlay),
            f"VERIFIED 3-CLASS  {split}/{image_path.name}  green=scalp  blue=hair",
        )
        out = dest / f"{split}_{image_path.stem}.jpg"
        panel.save(out, quality=92)
        written.append(out)
    return written


def _coco_from_zip(zip_path: Path):
    if not zip_path.is_file():
        return []
    found = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".json"):
                continue
            try:
                obj = json.loads(zf.read(info.filename).decode("utf-8"))
            except Exception:
                continue
            if isinstance(obj, dict) and {"images", "annotations", "categories"} <= set(obj):
                found.append((zf, info.filename, obj))
                return found
    return found


def visualize_source_coco(zip_path: Path, dest_name: str, limit: int = 8) -> list[Path]:
    """Render source COCO polygons in MAGENTA. Not claimed as scalp/hair."""
    written = []
    if not zip_path.is_file():
        return written
    dest = OUT_DIR / dest_name
    dest.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        coco = None
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".json"):
                continue
            try:
                obj = json.loads(zf.read(info.filename).decode("utf-8"))
            except Exception:
                continue
            if isinstance(obj, dict) and {"images", "annotations", "categories"} <= set(obj):
                coco = obj
                break
        if coco is None:
            (dest / "SKIPPED.txt").write_text(
                "No COCO annotations found in this ZIP. No visualization fabricated.\n",
                encoding="utf-8",
            )
            return written

        cats = {c.get("id"): c.get("name") for c in coco.get("categories") or []}
        images = {im.get("id"): im for im in coco.get("images") or []}
        anns_by_image = {}
        for ann in coco.get("annotations") or []:
            anns_by_image.setdefault(ann.get("image_id"), []).append(ann)

        zip_index = {Path(name).name.lower(): name for name in zf.namelist()}
        count = 0
        for image_id, image_info in images.items():
            if count >= limit:
                break
            file_name = image_info.get("file_name") or ""
            member = zip_index.get(Path(file_name).name.lower())
            if not member:
                continue
            try:
                raw = zf.read(member)
                original = Image.open(io.BytesIO(raw)).convert("RGB")
            except Exception:
                continue
            gt = Image.new("RGB", original.size, (0, 0, 0))
            draw_gt = ImageDraw.Draw(gt)
            overlay = original.copy()
            draw_ov = ImageDraw.Draw(overlay, "RGBA")
            labels = []
            for ann in anns_by_image.get(image_id, []):
                label = str(cats.get(ann.get("category_id"), "unknown"))
                labels.append(label)
                seg = ann.get("segmentation")
                polygons = []
                if isinstance(seg, list):
                    for item in seg:
                        if isinstance(item, list) and len(item) >= 6:
                            pts = list(zip(item[0::2], item[1::2]))
                            polygons.append(pts)
                for pts in polygons:
                    draw_gt.polygon(pts, fill=SOURCE_COLOR)
                    draw_ov.polygon(pts, fill=(*SOURCE_COLOR, 110))
            unique_labels = ", ".join(sorted(set(labels))) or "no annotations"
            panel = stack_panel(
                original,
                gt,
                overlay,
                f"SOURCE ONLY  {Path(file_name).name}  [{unique_labels}]  MAGENTA=source, NOT scalp/hair",
            )
            out = dest / f"{Path(file_name).stem}.jpg"
            panel.save(out, quality=92)
            written.append(out)
            count += 1

        readme = dest / "README.txt"
        readme.write_text(
            "These panels show ORIGINAL DATASET ANNOTATIONS.\n"
            "Magenta regions are source labels. They are NOT scalp or hair masks "
            "for this project unless independently verified.\n"
            "Do not train on these overlays.\n",
            encoding="utf-8",
        )
    return written


def visualize_possible_hair_masks(zip_path: Path, dest_name: str, limit: int = 8) -> list[Path]:
    """If the hair ZIP contains image+mask pairs, visualize them as HAIR candidates."""
    written = []
    if not zip_path.is_file():
        return written
    dest = OUT_DIR / dest_name
    dest.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n.replace("\\", "/") for n in zf.namelist() if not n.endswith("/")]
        images = [
            n
            for n in names
            if Path(n).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            and "/dermoscopic_image/" in n.replace("\\", "/")
        ]
        if not images:
            images = [
                n
                for n in names
                if Path(n).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
                and "/hair_mask/" not in n.replace("\\", "/")
                and "/overlay/" not in n.replace("\\", "/")
            ]
        mask_like = [
            n
            for n in names
            if "/hair_mask/" in n.replace("\\", "/")
            and Path(n).suffix.lower() in {".png", ".tif", ".tiff"}
        ]
        if not mask_like:
            (dest / "SKIPPED.txt").write_text(
                "No filename-identified mask files found. "
                "This is not proof that hair masks are absent; check COCO/JSON too.\n"
                "No visualization was fabricated.\n",
                encoding="utf-8",
            )
            return written

        image_index = {Path(n).stem.lower().replace("_mask", "").replace("-mask", ""): n for n in images}
        count = 0
        for mask_name in mask_like:
            if count >= limit:
                break
            key = Path(mask_name).stem.lower().replace("_mask", "").replace("-mask", "")
            image_name = image_index.get(key)
            if not image_name:
                continue
            try:
                original = Image.open(io.BytesIO(zf.read(image_name))).convert("RGB")
                mask_img = Image.open(io.BytesIO(zf.read(mask_name))).convert("L")
            except Exception:
                continue
            if mask_img.size != original.size:
                mask_img = mask_img.resize(original.size, Image.NEAREST)
            mask = np.asarray(mask_img)
            binary = (mask > 0).astype(np.uint8) * 255
            gt = np.zeros((*binary.shape, 3), dtype=np.uint8)
            gt[binary > 0] = np.array(HAIR_COLOR_RGB, dtype=np.uint8)
            overlay = overlay_binary(np.asarray(original), binary, HAIR_COLOR_RGB)
            panel = stack_panel(
                original,
                Image.fromarray(gt),
                Image.fromarray(overlay),
                f"HAIR CANDIDATE  {Path(image_name).name}  blue=nonzero mask pixels (UNVERIFIED)",
            )
            out = dest / f"{Path(image_name).stem}.jpg"
            panel.save(out, quality=92)
            written.append(out)
            count += 1
        (dest / "README.txt").write_text(
            "Blue pixels are nonzero values from files whose names contain 'mask'.\n"
            "This does NOT prove the class is hair, that all fibers are included, "
            "or that the domain matches dense scalp photographs.\n",
            encoding="utf-8",
        )
    return written


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    written += visualize_verified_masks()
    written += visualize_source_coco(
        ROOT / "data" / "raw" / "scalp" / "scalp-data.zip",
        "scalp-data_source",
    )
    written += visualize_source_coco(
        ROOT / "data" / "raw" / "scalp" / "scalp-Forked.coco.zip",
        "scalp-Forked_source",
    )
    written += visualize_possible_hair_masks(
        ROOT / "data" / "raw" / "hair" / "hair-mask-dataset.zip",
        "hair-mask-dataset_candidates",
    )
    index = OUT_DIR / "INDEX.txt"
    lines = [
        "QC visualization index",
        "SCALP (verified 3-class) = GREEN",
        "HAIR (verified 3-class) = BLUE",
        "Source/condition annotations = MAGENTA (NOT scalp/hair)",
        "",
    ]
    if written:
        lines += [str(path.relative_to(ROOT)) for path in written]
    else:
        lines.append("No visualizations were generated. ZIPs or verified masks are missing.")
    index.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(index.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
