"""Run Region V1 best.pt on all 319 scalp-data photos for visual review.

Read-only on the ZIP. Does not train, does not write masks into the
dataset, does not overwrite the checkpoint, and does not treat
predictions as ground truth.
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.constants import (
    CLASS_HAIR,
    CLASS_SCALP,
    HAIR_COLOR_RGB,
    INFERENCE_SIZE,
    SCALP_COLOR_RGB,
)
from ml.inference import get_model, predict_class_mask
from ml.postprocessing import (
    build_overlay,
    class_mask_to_binary,
    coverage_stats,
    save_rgb_jpeg,
)

ZIP_PATH = ROOT / "data" / "raw" / "scalp" / "scalp-data.zip"
CHECKPOINT = ROOT / "models" / "checkpoints" / "best.pt"
OUT_DIR = ROOT / "outputs" / "inference" / "scalp_data_319_review"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
EXPECTED_COUNT = 319


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_zip_photos(zip_path: Path) -> list[str]:
    photos = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            path = Path(name)
            if path.suffix.lower() not in IMAGE_EXTS:
                continue
            leaf = path.name.lower()
            parent = path.parent.name.lower()
            if parent in {"hair_mask", "masks", "mask", "gt", "groundtruth", "overlay", "overlays"}:
                continue
            if leaf.endswith("_mask.png") or leaf.endswith("-mask.png"):
                continue
            photos.append(name)
    photos.sort()
    return photos


def load_zip_rgb(zf: zipfile.ZipFile, inner_path: str) -> np.ndarray:
    raw = zf.read(inner_path)
    with Image.open(io.BytesIO(raw)) as img:
        img.load()
        return np.asarray(img.convert("RGB"))


def colorize_prediction(binary_mask: np.ndarray, color) -> np.ndarray:
    rgb = np.zeros((*binary_mask.shape, 3), dtype=np.uint8)
    rgb[binary_mask > 0] = np.array(color, dtype=np.uint8)
    return rgb


def safe_stem(inner_path: str) -> str:
    stem = Path(inner_path).name
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in stem)


def write_readme(dest: Path) -> None:
    dest.write_text(
        "PREDICTION REVIEW ONLY\n"
        "======================\n"
        "These files are model predictions from Region V1 best.pt on the\n"
        "319-image scalp-data ZIP. They are NOT ground truth.\n"
        "Do not add them to the training set.\n"
        "Do not modify the 37 verified masks.\n"
        "Colors: scalp = green, hair = blue.\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "rank",
        "filename",
        "zip_inner_path",
        "scalp_predicted_pixel_pct",
        "hair_predicted_pixel_pct",
        "inference_time",
        "original",
        "scalp_mask",
        "hair_mask",
        "overlay",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_html(path: Path, rows: list[dict]) -> None:
    cards = []
    for row in rows:
        cards.append(
            "<article class='card'>"
            f"<h2>#{row['rank']:03d} · scalp {row['scalp_predicted_pixel_pct']:.2f}% · "
            f"hair {row['hair_predicted_pixel_pct']:.2f}%</h2>"
            f"<p class='name'>{html.escape(row['filename'])}</p>"
            "<div class='grid'>"
            f"<figure><img src='{html.escape(row['original'])}' alt='original'>"
            "<figcaption>original</figcaption></figure>"
            f"<figure><img src='{html.escape(row['scalp_mask'])}' alt='scalp'>"
            "<figcaption>predicted scalp (green)</figcaption></figure>"
            f"<figure><img src='{html.escape(row['hair_mask'])}' alt='hair'>"
            "<figcaption>predicted hair (blue)</figcaption></figure>"
            f"<figure><img src='{html.escape(row['overlay'])}' alt='overlay'>"
            "<figcaption>combined overlay</figcaption></figure>"
            "</div></article>"
        )
    path.write_text(
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<title>scalp-data 319 prediction review</title>"
        "<style>"
        "body{font-family:Segoe UI,sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:24px}"
        "h1{margin:0 0 8px} .note{color:#fbbf24;max-width:900px}"
        ".card{background:#1e293b;margin:18px 0;padding:16px;border-radius:12px}"
        ".grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}"
        "img{width:100%;height:180px;object-fit:cover;background:#020617;border-radius:8px}"
        "figcaption{font-size:12px;color:#94a3b8} .name{word-break:break-all;color:#cbd5e1}"
        "</style></head><body>"
        "<h1>scalp-data 319 prediction review</h1>"
        "<p class='note'>Predictions only. Ranked by predicted scalp pixel %. "
        "Not ground truth. Not clinical accuracy. Checkpoint: models/checkpoints/best.pt. "
        "Scalp = green, hair = blue.</p>"
        + "\n".join(cards)
        + "</body></html>",
        encoding="utf-8",
    )


def main() -> None:
    if not ZIP_PATH.is_file():
        print(f"Missing ZIP: {ZIP_PATH}")
        raise SystemExit(2)
    if not CHECKPOINT.is_file():
        print(f"Missing checkpoint: {CHECKPOINT}")
        raise SystemExit(2)

    before_hash = sha256_file(CHECKPOINT)
    photos = list_zip_photos(ZIP_PATH)
    if len(photos) != EXPECTED_COUNT:
        print(f"Expected {EXPECTED_COUNT} photos, found {len(photos)}")
        raise SystemExit(2)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    items_dir = OUT_DIR / "items"
    items_dir.mkdir(exist_ok=True)
    write_readme(OUT_DIR / "README.txt")

    model = get_model(CHECKPOINT)
    model.eval()
    records = []
    started = datetime.now(timezone.utc)

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for index, inner in enumerate(photos, start=1):
            original = load_zip_rgb(zf, inner)
            class_mask, elapsed = predict_class_mask(model, original, size=INFERENCE_SIZE)
            scalp_bin = class_mask_to_binary(class_mask, CLASS_SCALP)
            hair_bin = class_mask_to_binary(class_mask, CLASS_HAIR)
            stats = coverage_stats(class_mask)
            overlay = build_overlay(original, class_mask)
            stem = safe_stem(inner)
            item_dir = items_dir / stem
            item_dir.mkdir(exist_ok=True)
            original_rel = f"items/{stem}/01_original.jpg"
            scalp_rel = f"items/{stem}/02_scalp_mask.png"
            hair_rel = f"items/{stem}/03_hair_mask.png"
            overlay_rel = f"items/{stem}/04_overlay.jpg"
            save_rgb_jpeg(item_dir / "01_original.jpg", original)
            Image.fromarray(colorize_prediction(scalp_bin, SCALP_COLOR_RGB)).save(
                item_dir / "02_scalp_mask.png"
            )
            Image.fromarray(colorize_prediction(hair_bin, HAIR_COLOR_RGB)).save(
                item_dir / "03_hair_mask.png"
            )
            save_rgb_jpeg(item_dir / "04_overlay.jpg", overlay)
            records.append(
                {
                    "filename": Path(inner).name,
                    "zip_inner_path": inner,
                    "scalp_predicted_pixel_pct": round(stats.scalp_pixel_percentage, 4),
                    "hair_predicted_pixel_pct": round(stats.hair_pixel_percentage, 4),
                    "scalp_pixel_count": stats.scalp_pixel_count,
                    "hair_pixel_count": stats.hair_pixel_count,
                    "inference_time": round(elapsed, 4),
                    "original": original_rel,
                    "scalp_mask": scalp_rel,
                    "hair_mask": hair_rel,
                    "overlay": overlay_rel,
                    "note": "prediction only; not ground truth",
                }
            )
            if index == 1 or index % 25 == 0 or index == len(photos):
                print(f"{index}/{len(photos)} {Path(inner).name}")

    records.sort(key=lambda row: (-row["scalp_predicted_pixel_pct"], row["filename"]))
    for rank, row in enumerate(records, start=1):
        row["rank"] = rank

    after_hash = sha256_file(CHECKPOINT)
    if after_hash != before_hash:
        print("ERROR: checkpoint hash changed; aborting.")
        raise SystemExit(3)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "started_at": started.isoformat(),
        "purpose": "prediction/review only; not ground truth; not added to training",
        "source_zip": str(ZIP_PATH.relative_to(ROOT)).replace("\\", "/"),
        "image_count": len(records),
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": after_hash,
        "checkpoint_overwritten": False,
        "resolution": INFERENCE_SIZE,
        "colors": {"scalp": "green", "hair": "blue"},
        "ranked_by": "scalp_predicted_pixel_pct descending",
        "limitation": (
            "These are Region V1 predictions on an out-of-training-set archive. "
            "They are not labels, not clinical accuracy, and must not be copied "
            "into data/annotations/verified or the train/val/test split."
        ),
        "images": records,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(OUT_DIR / "ranked_by_scalp.csv", records)
    write_html(OUT_DIR / "index.html", records)
    print(f"Wrote {OUT_DIR}")
    print(f"Images: {len(records)}")
    print(f"Highest predicted scalp %: {records[0]['filename']} {records[0]['scalp_predicted_pixel_pct']}")
    print(f"Checkpoint unchanged: {after_hash}")


if __name__ == "__main__":
    main()
