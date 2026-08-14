"""Audit the three scalp_extra ZIP datasets.

Extracts copies to data/processed/scalp_extra_audit/ only.
Does not modify original ZIPs, verified 37-image data, splits, or checkpoints.
Does not convert masks to 0/1/2. Does not train.
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import shutil
import sys
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.split_verified_dataset import average_hash, hamming

SRC_DIR = ROOT / "data" / "raw" / "scalp_extra"
AUDIT_DIR = ROOT / "data" / "processed" / "scalp_extra_audit"
VIZ_DIR = ROOT / "outputs" / "visualizations" / "scalp_extra_audit"
JSON_OUT = ROOT / "outputs" / "audit" / "scalp_extra_audit.json"
DOC_OUT = ROOT / "docs" / "SCALP_EXTRA_DATASET_AUDIT.md"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
NEAR_DUP = 6
OVERLAY_COLOR = (220, 38, 38)

ZIP_MAP = {
    "archive (1).zip": "archive_1_hair_loss_men",
    "archive (2).zip": "archive_2_hair_loss_women",
    "archive (3).zip": "archive_3_bald_people",
}


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _font(size: int = 16):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def is_mask_name(name: str) -> bool:
    return name.lower().startswith("mask_")


def paired_image_name(mask_name: str) -> str:
    if mask_name.lower().startswith("mask_"):
        return mask_name[5:]
    return mask_name


def list_media(folder: Path) -> list[Path]:
    return sorted(
        p
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def extract_zips() -> dict[str, dict]:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {}
    for zip_name, folder in ZIP_MAP.items():
        zpath = SRC_DIR / zip_name
        dest = AUDIT_DIR / folder
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            members = [i for i in zf.infolist() if not i.is_dir()]
            zf.extractall(dest)
        meta[folder] = {
            "zip_filename": zip_name,
            "zip_path": str(zpath.relative_to(ROOT)).replace("\\", "/"),
            "zip_bytes": zpath.stat().st_size,
            "zip_sha256": sha256_file(zpath),
            "extract_dir": str(dest.relative_to(ROOT)).replace("\\", "/"),
            "zip_members": len(members),
        }
    return meta


def analyze_mask(path: Path) -> dict:
    with Image.open(path) as img:
        img.load()
        mode = img.mode
        width, height = img.size
        arr = np.asarray(img)
        gray = np.asarray(img.convert("L"), dtype=np.uint8)
    channels = 1 if arr.ndim == 2 else int(arr.shape[2])
    unique_gray = [int(v) for v in np.unique(gray).tolist()]
    fg = gray > 127
    fg_count = int(fg.sum())
    total = int(gray.size)
    n_unique = len(unique_gray)
    if n_unique <= 2 and set(unique_gray).issubset({0, 1, 254, 255}):
        mask_kind = "binary"
    elif n_unique <= 4 and min(unique_gray) == 0 and max(unique_gray) == 255:
        mask_kind = "near-binary (anti-aliased edges)"
    elif n_unique <= 16:
        mask_kind = "few-level grayscale"
    elif mode in {"RGB", "RGBA"} and n_unique > 16:
        mask_kind = "RGB / color"
    else:
        mask_kind = "grayscale"
    return {
        "width": width,
        "height": height,
        "channels": channels,
        "pil_mode": mode,
        "unique_gray_values": unique_gray if n_unique <= 16 else unique_gray[:8] + ["..."],
        "unique_gray_count": n_unique,
        "foreground_pixel_count": fg_count,
        "foreground_pct": round(100.0 * fg_count / total, 4),
        "background_pct": round(100.0 * (total - fg_count) / total, 4),
        "mask_kind": mask_kind,
        "multiclass": n_unique > 4 and not (min(unique_gray) == 0 and max(unique_gray) == 255 and n_unique <= 4),
    }


def analyze_image(path: Path) -> dict:
    with Image.open(path) as img:
        img.load()
        width, height = img.size
        fmt = img.format or path.suffix.lstrip(".").upper()
        mode = img.mode
        rgb = img.convert("RGB")
        ahash = average_hash(rgb)
        raw = path.read_bytes()
    aspect = round(width / height, 4) if height else None
    landscape = width > height
    # Heuristic only — visual QC is authoritative.
    close_up = width >= 1200 and min(width, height) / max(width, height) > 0.85
    return {
        "width": width,
        "height": height,
        "format": fmt,
        "mode": mode,
        "aspect_ratio": aspect,
        "orientation": "landscape" if landscape else ("portrait" if height > width else "square"),
        "likely_whole_head_frame": bool(landscape and abs((width / height) - (16 / 9)) < 0.08),
        "likely_zoom_closeup": bool(close_up),
        "sha256": sha256_bytes(raw),
        "ahash": ahash,
    }


def pair_folder(folder: Path) -> dict:
    media = list_media(folder)
    images = [p for p in media if not is_mask_name(p.name)]
    masks = [p for p in media if is_mask_name(p.name)]
    image_by_name: dict[str, Path] = {}
    for path in images:
        image_by_name[f"{path.parent / path.name}"] = path
        image_by_name[path.name] = path
    pairs = []
    unmatched_masks = []
    used_images = set()
    for mask_path in masks:
        wanted = paired_image_name(mask_path.name)
        candidate = mask_path.with_name(wanted)
        if candidate.is_file():
            pairs.append((candidate, mask_path))
            used_images.add(candidate.resolve())
        else:
            unmatched_masks.append(str(mask_path.relative_to(folder)).replace("\\", "/"))
    unmatched_images = [
        str(p.relative_to(folder)).replace("\\", "/")
        for p in images
        if p.resolve() not in used_images
    ]
    return {
        "images": images,
        "masks": masks,
        "pairs": pairs,
        "unmatched_images": unmatched_images,
        "unmatched_masks": unmatched_masks,
    }


def tree_summary(folder: Path) -> dict:
    dirs = sorted({str(p.relative_to(folder)).replace("\\", "/") for p in folder.rglob("*") if p.is_dir()})
    genders = []
    if (folder / "Female").is_dir():
        genders.append("Female")
    if (folder / "Male").is_dir():
        genders.append("Male")
    subjects = []
    for child in sorted(folder.iterdir()):
        if child.is_dir():
            subjects.append(child.name)
    return {"directories": dirs, "top_level": subjects, "gender_folders": genders}


def read_text_files(folder: Path) -> list[dict]:
    docs = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        name = path.name.lower()
        if suffix not in {".csv", ".txt", ".md", ".json", ".yml", ".yaml", ".xml"} and "readme" not in name and "license" not in name:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        docs.append(
            {
                "file": str(path.relative_to(folder)).replace("\\", "/"),
                "bytes": path.stat().st_size,
                "text": text[:4000],
            }
        )
    return docs


def make_panel(image: np.ndarray, mask_gray: np.ndarray, title: str) -> Image.Image:
    fg = mask_gray > 127
    mask_vis = np.zeros((*mask_gray.shape, 3), dtype=np.uint8)
    mask_vis[fg] = (255, 255, 255)
    overlay = image.astype(np.float32).copy()
    if np.any(fg):
        overlay[fg] = overlay[fg] * 0.45 + np.array(OVERLAY_COLOR, dtype=np.float32) * 0.55
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    tiles = [
        (Image.fromarray(image), "original"),
        (Image.fromarray(mask_vis), "mask (white=foreground)"),
        (Image.fromarray(overlay), "overlay (red=mask foreground)"),
    ]
    w = 420
    resized = []
    for img, caption in tiles:
        ratio = w / max(img.width, 1)
        h = max(1, int(round(img.height * ratio)))
        resized.append((img.resize((w, h), Image.BILINEAR if caption != "mask (white=foreground)" else Image.NEAREST), caption))
    h = resized[0][0].height
    canvas = Image.new("RGB", (w * 3 + 24, h + 68), (15, 23, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), title[:140], fill=(248, 250, 252), font=_font(14))
    for i, (img, caption) in enumerate(resized):
        x = 8 + i * (w + 4)
        draw.rectangle((x, 32, x + w, 54), fill=(30, 41, 59))
        draw.text((x + 8, 36), caption, fill=(226, 232, 240), font=_font(13))
        canvas.paste(img, (x, 56))
    return canvas


def write_html(rows: list[dict], dest: Path) -> None:
    cards = []
    for row in rows:
        cards.append(
            "<article class='card'>"
            f"<h2>{html.escape(row['dataset'])} · {html.escape(row['pair_id'])}</h2>"
            f"<p>view={html.escape(str(row.get('view')))} · gender={html.escape(str(row.get('gender') or 'n/a'))} · "
            f"mask {row['mask']['mask_kind']} · fg {row['mask']['foreground_pct']}%</p>"
            "<div class='grid'>"
            f"<img src='{html.escape(row['panel_rel'])}' alt='panel'>"
            "</div></article>"
        )
    dest.write_text(
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<title>scalp_extra dataset audit</title>"
        "<style>body{font-family:Segoe UI,sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:24px}"
        "h1{margin-top:0}.note{color:#fbbf24;max-width:1100px}"
        ".card{background:#1e293b;margin:16px 0;padding:12px;border-radius:12px}"
        "img{width:100%;border-radius:8px}</style></head><body>"
        "<h1>scalp_extra audit — original | mask | overlay</h1>"
        "<p class='note'>Red overlay = mask foreground as stored. These are source masks, "
        "not project class 0/1/2 labels. Filenames are not proof of class identity.</p>"
        + "\n".join(cards)
        + "</body></html>",
        encoding="utf-8",
    )


def collect_reference_hashes() -> dict[str, list[dict]]:
    refs: dict[str, list[dict]] = {"verified_37": [], "scalp_forked_37": [], "scalp_data_319": []}

    verified = ROOT / "data" / "annotations" / "verified" / "images"
    if verified.is_dir():
        for path in sorted(verified.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTS:
                continue
            raw = path.read_bytes()
            with Image.open(io.BytesIO(raw)) as img:
                ahash = average_hash(img.convert("RGB"))
            refs["verified_37"].append({"name": path.name, "sha256": sha256_bytes(raw), "ahash": ahash})

    for zip_path, key, limit_note in (
        (ROOT / "data" / "raw" / "scalp" / "scalp-Forked.coco.zip", "scalp_forked_37", None),
        (ROOT / "data" / "raw" / "scalp" / "scalp-data.zip", "scalp_data_319", None),
    ):
        if not zip_path.is_file():
            continue
        with zipfile.ZipFile(zip_path) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                suffix = Path(info.filename).suffix.lower()
                if suffix not in IMAGE_EXTS:
                    continue
                leaf = Path(info.filename).name.lower()
                parent = Path(info.filename).parent.name.lower()
                if parent in {"hair_mask", "masks", "mask"} or "mask" in leaf:
                    continue
                raw = zf.read(info.filename)
                try:
                    with Image.open(io.BytesIO(raw)) as img:
                        ahash = average_hash(img.convert("RGB"))
                except Exception:
                    continue
                refs[key].append(
                    {"name": Path(info.filename).name, "inner": info.filename, "sha256": sha256_bytes(raw), "ahash": ahash}
                )
    return refs


def find_duplicates(image_rec: dict, refs: dict[str, list[dict]]) -> list[dict]:
    hits = []
    for corpus, items in refs.items():
        for item in items:
            if item["sha256"] == image_rec["sha256"]:
                hits.append({"corpus": corpus, "match": "exact_sha256", "other": item["name"], "hamming": 0})
                continue
            dist = hamming(image_rec["ahash"], item["ahash"])
            if dist <= NEAR_DUP:
                hits.append({"corpus": corpus, "match": "ahash", "other": item["name"], "hamming": dist})
    return hits


def infer_view(name: str) -> str | None:
    lower = name.lower()
    if "front" in lower:
        return "front"
    if "top" in lower:
        return "top"
    return None


def infer_gender(rel: str) -> str | None:
    parts = rel.replace("\\", "/").split("/")
    for part in parts:
        if part.lower() == "female":
            return "Female"
        if part.lower() == "male":
            return "Male"
    return None


def main() -> None:
    if not SRC_DIR.is_dir():
        print(f"Missing {SRC_DIR}")
        raise SystemExit(2)
    zip_meta = extract_zips()
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    print("Collecting reference hashes...")
    refs = collect_reference_hashes()
    print(
        "refs",
        {k: len(v) for k, v in refs.items()},
    )

    datasets = []
    html_rows = []
    all_dupes = []

    for folder_name, zmeta in zip_meta.items():
        folder = AUDIT_DIR / folder_name
        inventory = pair_folder(folder)
        docs = read_text_files(folder)
        tree = tree_summary(folder)
        pair_records = []
        for image_path, mask_path in inventory["pairs"]:
            rel_img = str(image_path.relative_to(folder)).replace("\\", "/")
            rel_msk = str(mask_path.relative_to(folder)).replace("\\", "/")
            image_stats = analyze_image(image_path)
            mask_stats = analyze_mask(mask_path)
            rgb = np.asarray(Image.open(image_path).convert("RGB"))
            mask_gray = np.asarray(Image.open(mask_path).convert("L"))
            if mask_gray.shape[:2] != rgb.shape[:2]:
                mask_gray = np.asarray(
                    Image.fromarray(mask_gray).resize((rgb.shape[1], rgb.shape[0]), Image.NEAREST)
                )
            pair_id = rel_img.replace("/", "__").replace("\\", "__")
            panel = make_panel(rgb, mask_gray, f"{folder_name}  {rel_img}  |  {rel_msk}")
            panel_name = f"{folder_name}__{pair_id}.jpg"
            panel_path = VIZ_DIR / panel_name
            panel.save(panel_path, quality=90)
            dups = find_duplicates(image_stats, refs)
            if dups:
                all_dupes.append({"dataset": folder_name, "image": rel_img, "hits": dups})
            rec = {
                "pair_id": pair_id,
                "image": rel_img,
                "mask": rel_msk,
                "view": infer_view(image_path.name),
                "gender": infer_gender(rel_img),
                "image_stats": image_stats,
                "mask": mask_stats,
                "size_match": list(mask_gray.shape[:2]) == list(rgb.shape[:2]),
                "duplicates": dups,
                "panel": str(panel_path.relative_to(ROOT)).replace("\\", "/"),
            }
            # flatten mask key clash — fix below
            rec["mask_file"] = rel_msk
            rec["mask_stats"] = mask_stats
            pair_records.append(rec)
            html_rows.append(
                {
                    "dataset": folder_name,
                    "pair_id": pair_id,
                    "view": rec["view"],
                    "gender": rec["gender"],
                    "mask": mask_stats,
                    "panel_rel": panel_name,
                }
            )
            print(f"panel {panel_name}")

        datasets.append(
            {
                **zmeta,
                "folder": folder_name,
                "image_count": len(inventory["images"]),
                "mask_count": len(inventory["masks"]),
                "pair_count": len(inventory["pairs"]),
                "unmatched_images": inventory["unmatched_images"],
                "unmatched_masks": inventory["unmatched_masks"],
                "structure": tree,
                "docs_in_archive": docs,
                "license_in_archive": any("license" in d["file"].lower() for d in docs),
                "pairs": [
                    {
                        "pair_id": r["pair_id"],
                        "image": r["image"],
                        "mask_file": r["mask_file"],
                        "view": r["view"],
                        "gender": r["gender"],
                        "image": r["image_stats"] | {"path": r["image"]},
                        "mask": r["mask_stats"] | {"path": r["mask_file"]},
                        "duplicates": r["duplicates"],
                        "panel": r["panel"],
                    }
                    for r in pair_records
                ],
            }
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "scalp_extra audit only; masks not converted; not added to training",
        "original_zips_modified": False,
        "verified_37_modified": False,
        "reference_counts": {k: len(v) for k, v in refs.items()},
        "duplicate_hits": all_dupes,
        "datasets": datasets,
    }
    JSON_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_html(html_rows, VIZ_DIR / "index.html")
    (AUDIT_DIR / "EXTRACT_MANIFEST.json").write_text(
        json.dumps({"extracted_at": payload["generated_at"], "zips": zip_meta, "note": "copies only; original ZIPs untouched"}, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {JSON_OUT}")
    print(f"Wrote {VIZ_DIR / 'index.html'}")
    print(f"pairs={sum(d['pair_count'] for d in datasets)} dup_hits={len(all_dupes)}")


if __name__ == "__main__":
    main()
