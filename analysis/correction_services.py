"""Human-in-the-loop mask correction storage.

V2 predictions are NOT ground truth.
Only a user-verified corrected 0/1/2 mask is eligible for future V3 training.

Never writes to data/train, data/val, data/test, or data/annotations/verified.
Never loads or writes model checkpoints.
"""

from __future__ import annotations

import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from django.conf import settings
from PIL import Image, UnidentifiedImageError

from analysis.correction_mask import (
    MaskValidationError,
    assert_mask_matches_image,
    class_mask_from_layers,
    coverage_from_mask,
)
from analysis.services import UploadError
from analysis.v2_services import _decode_data_url

STATUS_DRAFT = "DRAFT"
STATUS_VERIFIED = "VERIFIED"
STATUS_DISCARDED = "DISCARDED"
STATUS_CORRECTING = "CORRECTING"

ALLOWED_STATUSES = {STATUS_DRAFT, STATUS_VERIFIED, STATUS_DISCARDED}
PROTECTED_RELATIVE = (
    Path("data") / "train",
    Path("data") / "val",
    Path("data") / "test",
    Path("data") / "annotations" / "verified",
)


def hard_examples_root() -> Path:
    return Path(getattr(settings, "HARD_EXAMPLES_DIR", settings.BASE_DIR / "data" / "hard_examples"))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_id(value: str | uuid.UUID) -> uuid.UUID:
    try:
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))
    except (ValueError, TypeError) as exc:
        raise UploadError({"image": "Invalid example id."}) from exc


def _ensure_under(root: Path, path: Path) -> Path:
    resolved_root = root.resolve()
    resolved = path.resolve()
    try:
        resolved.relative_to(resolved_root)
    except ValueError as exc:
        raise UploadError({"image": "Invalid storage path."}) from exc
    return resolved


def _assert_not_protected(path: Path) -> None:
    resolved = path.resolve()
    base = Path(settings.BASE_DIR).resolve()
    for rel in PROTECTED_RELATIVE:
        protected = (base / rel).resolve()
        try:
            resolved.relative_to(protected)
        except ValueError:
            continue
        raise UploadError({"image": "Refusing to write into training or verified V1 datasets."})


def session_dir(example_id: str | uuid.UUID) -> Path:
    uid = _parse_id(example_id)
    root = hard_examples_root()
    dest = _ensure_under(root, root / "sessions" / str(uid))
    _assert_not_protected(dest)
    return dest


def _load_json(path: Path) -> dict:
    if not path.is_file():
        return {
            "label": "hard_examples",
            "auto_populated": False,
            "ground_truth": False,
            "items": [],
            "note": (
                "Only VERIFIED corrected 0/1/2 masks are eligible for future V3 training. "
                "V2 predictions are not ground truth. Do not merge into data/train|val|test "
                "until an explicit V3 dataset command is run."
            ),
        }
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> None:
    _assert_not_protected(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def manifest_path() -> Path:
    return hard_examples_root() / "manifest.json"


def _upsert_manifest(record: dict) -> dict:
    path = manifest_path()
    payload = _load_json(path)
    items = [row for row in payload.get("items") or [] if row.get("id") != record["id"]]
    items.append(record)
    items.sort(key=lambda row: row.get("updated_at") or row.get("created_at") or "", reverse=True)
    payload["items"] = items
    payload["updated_at"] = _now()
    payload["verified_count"] = sum(1 for row in items if row.get("status") == STATUS_VERIFIED)
    _write_json(path, payload)
    return record


def load_record(example_id: str | uuid.UUID) -> dict:
    uid = str(_parse_id(example_id))
    for row in _load_json(manifest_path()).get("items") or []:
        if row.get("id") == uid:
            return row
    meta = session_dir(uid) / "meta.json"
    if meta.is_file():
        return json.loads(meta.read_text(encoding="utf-8"))
    raise UploadError({"image": "Correction example not found."})


def _read_class_mask(path: Path) -> np.ndarray:
    if not path.is_file():
        raise UploadError({"image": "Mask file is missing."})
    try:
        arr = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as exc:
        raise UploadError({"image": "Mask file is corrupted."}) from exc
    return arr


def _save_class_mask_png(path: Path, mask: np.ndarray) -> None:
    _assert_not_protected(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask, mode="L").save(path, format="PNG")


def _decode_optional_class_mask(payload: dict, width: int, height: int) -> np.ndarray | None:
    raw_value = payload.get("class_mask")
    if not raw_value:
        return None
    raw = _decode_data_url(raw_value, "class_mask")
    try:
        arr = np.asarray(Image.open(io.BytesIO(raw)).convert("L"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as exc:
        raise UploadError({"image": "Could not read the class mask."}) from exc
    try:
        return assert_mask_matches_image(arr, width, height)
    except MaskValidationError as exc:
        raise UploadError({"image": str(exc)}) from exc


def _decode_layer(payload: dict, key: str, width: int, height: int) -> np.ndarray:
    raw = _decode_data_url(payload.get(key), key)
    try:
        image = Image.open(io.BytesIO(raw))
    except (UnidentifiedImageError, OSError) as exc:
        raise UploadError({"image": f"Could not read {key}."}) from exc
    arr = np.asarray(image.convert("RGBA") if image.mode == "RGBA" else image.convert("L"))
    if arr.shape[0] != height or arr.shape[1] != width:
        raise UploadError({"image": f"{key} dimensions must match the original image."})
    return arr


def parse_mask_bytes(raw: bytes, width: int, height: int) -> np.ndarray:
    expected = width * height
    if len(raw) != expected:
        raise UploadError(
            {"image": f"Mask byte length {len(raw)} does not match {width}x{height}."}
        )
    mask = np.frombuffer(raw, dtype=np.uint8).reshape((height, width)).copy()
    try:
        return assert_mask_matches_image(mask, width, height)
    except MaskValidationError as exc:
        raise UploadError({"image": str(exc)}) from exc


def _public_record(record: dict) -> dict:
    status = record.get("status") or STATUS_DRAFT
    return {
        "success": True,
        "id": record["id"],
        "status": status,
        "review_status": "Verified" if status == STATUS_VERIFIED else (
            "Correcting" if status == STATUS_DRAFT else "Discarded"
        ),
        "verified": status == STATUS_VERIFIED,
        "eligible_for_v3": bool(record.get("eligible_for_v3")) and status == STATUS_VERIFIED,
        "ground_truth": status == STATUS_VERIFIED,
        "model": "region_v2",
        "model_version": record.get("model_version") or "v2_best",
        "created_at": record.get("created_at"),
        "updated_at": record.get("updated_at"),
        "original_width": record.get("original_width"),
        "original_height": record.get("original_height"),
        "scalp_percentage": record.get("scalp_percentage"),
        "hair_percentage": record.get("hair_percentage"),
        "background_percentage": record.get("background_percentage"),
        "image": record.get("image"),
        "corrected_mask": record.get("corrected_mask"),
        "original_prediction": record.get("original_prediction"),
        "editor_url": f"/analysis/correct/{record['id']}/",
        "image_url": f"/api/region/v2/correct/{record['id']}/image/",
        "note": record.get("note"),
    }


def create_correction_session(payload: dict) -> dict:
    image_bytes = _decode_data_url(payload.get("image"), "image")
    try:
        original = np.asarray(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
    except (UnidentifiedImageError, OSError) as exc:
        raise UploadError({"image": "Could not read the original image."}) from exc
    height, width = original.shape[:2]
    stated_w = int(payload.get("original_width") or width)
    stated_h = int(payload.get("original_height") or height)
    if stated_w != width or stated_h != height:
        raise UploadError({"image": "Reported image dimensions do not match the file."})

    class_mask = _decode_optional_class_mask(payload, width, height)
    if class_mask is None:
        scalp = _decode_layer(payload, "scalp_mask", width, height)
        hair = _decode_layer(payload, "hair_mask", width, height)
        try:
            class_mask = class_mask_from_layers(scalp, hair, width, height)
        except MaskValidationError as exc:
            raise UploadError({"image": str(exc)}) from exc

    example_id = str(uuid.uuid4())
    dest = session_dir(example_id)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "original.jpg").write_bytes(image_bytes)
    _save_class_mask_png(dest / "prediction.png", class_mask)
    _save_class_mask_png(dest / "working.png", class_mask)
    coverage = coverage_from_mask(class_mask)
    record = {
        "id": example_id,
        "status": STATUS_DRAFT,
        "verified": False,
        "eligible_for_v3": False,
        "ground_truth": False,
        "model": "region_v2",
        "model_version": "v2_best",
        "created_at": _now(),
        "updated_at": _now(),
        "original_width": width,
        "original_height": height,
        "scalp_percentage": coverage["scalp_percentage"],
        "hair_percentage": coverage["hair_percentage"],
        "background_percentage": coverage["background_percentage"],
        "image": None,
        "corrected_mask": None,
        "original_prediction": None,
        "note": (
            "DRAFT / Correcting. V2 prediction is the starting point only. "
            "Not ground truth until Save Verified Example."
        ),
    }
    (dest / "meta.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    _upsert_manifest(record)
    public = _public_record(record)
    public["editor_url"] = f"/analysis/correct/{example_id}/"
    return public


def session_payload(example_id: str | uuid.UUID) -> dict:
    record = load_record(example_id)
    dest = session_dir(example_id)
    original = dest / "original.jpg"
    working = dest / "working.png"
    prediction = dest / "prediction.png"
    if not original.is_file() or not working.is_file() or not prediction.is_file():
        raise UploadError({"image": "Correction session files are missing."})
    public = _public_record(record)
    public.update(
        {
            "image_url": f"/api/region/v2/correct/{record['id']}/image/",
            "prediction_raw_url": f"/api/region/v2/correct/{record['id']}/prediction.bin/",
            "mask_raw_url": f"/api/region/v2/correct/{record['id']}/mask.bin/",
            "can_edit": record.get("status") != STATUS_DISCARDED,
        }
    )
    return public


def read_working_mask(example_id: str | uuid.UUID) -> np.ndarray:
    record = load_record(example_id)
    dest = session_dir(example_id)
    mask = _read_class_mask(dest / "working.png")
    return assert_mask_matches_image(
        mask, int(record["original_width"]), int(record["original_height"])
    )


def read_prediction_mask(example_id: str | uuid.UUID) -> np.ndarray:
    record = load_record(example_id)
    dest = session_dir(example_id)
    mask = _read_class_mask(dest / "prediction.png")
    return assert_mask_matches_image(
        mask, int(record["original_width"]), int(record["original_height"])
    )


def original_image_path(example_id: str | uuid.UUID) -> Path:
    path = session_dir(example_id) / "original.jpg"
    if not path.is_file():
        raise UploadError({"image": "Original image is missing."})
    return path


def _write_working(example_id: uuid.UUID, mask: np.ndarray, status: str, extra: dict | None = None) -> dict:
    dest = session_dir(example_id)
    record = load_record(example_id)
    if record.get("status") == STATUS_DISCARDED and status != STATUS_DISCARDED:
        raise UploadError({"image": "Discarded examples cannot be edited."})
    _save_class_mask_png(dest / "working.png", mask)
    coverage = coverage_from_mask(mask)
    record.update(coverage)
    record["status"] = status
    record["updated_at"] = _now()
    record["verified"] = status == STATUS_VERIFIED
    record["eligible_for_v3"] = status == STATUS_VERIFIED
    record["ground_truth"] = status == STATUS_VERIFIED
    if extra:
        record.update(extra)
    (dest / "meta.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    _upsert_manifest(record)
    return _public_record(record)


def save_draft(example_id: str | uuid.UUID, mask: np.ndarray) -> dict:
    record = load_record(example_id)
    mask = assert_mask_matches_image(
        mask, int(record["original_width"]), int(record["original_height"])
    )
    public = _write_working(
        _parse_id(example_id),
        mask,
        STATUS_DRAFT,
        extra={
            "note": "DRAFT. Not training data. Not ground truth.",
        },
    )
    return public


def verify_example(example_id: str | uuid.UUID, mask: np.ndarray) -> dict:
    record = load_record(example_id)
    uid = _parse_id(example_id)
    width = int(record["original_width"])
    height = int(record["original_height"])
    mask = assert_mask_matches_image(mask, width, height)
    dest = session_dir(uid)
    original = dest / "original.jpg"
    prediction = dest / "prediction.png"
    if not original.is_file():
        raise UploadError({"image": "Original image is missing."})
    if not prediction.is_file():
        raise UploadError({"image": "Original V2 prediction is missing."})
    try:
        Image.open(original).verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise UploadError({"image": "Original image is corrupted."}) from exc

    root = hard_examples_root()
    images_dir = _ensure_under(root, root / "images")
    masks_dir = _ensure_under(root, root / "masks")
    preds_dir = _ensure_under(root, root / "predictions")
    for folder in (images_dir, masks_dir, preds_dir):
        folder.mkdir(parents=True, exist_ok=True)
        _assert_not_protected(folder)

    image_rel = f"images/example_{uid}.jpg"
    mask_rel = f"masks/example_{uid}.png"
    pred_rel = f"predictions/example_{uid}.png"
    image_dest = _ensure_under(root, root / image_rel)
    mask_dest = _ensure_under(root, root / mask_rel)
    pred_dest = _ensure_under(root, root / pred_rel)
    image_dest.write_bytes(original.read_bytes())
    _save_class_mask_png(mask_dest, mask)
    pred_dest.write_bytes(prediction.read_bytes())

    saved_mask = _read_class_mask(mask_dest)
    assert_mask_matches_image(saved_mask, width, height)
    saved_pred = _read_class_mask(pred_dest)
    assert_mask_matches_image(saved_pred, width, height)
    if not np.array_equal(saved_pred, _read_class_mask(prediction)):
        raise UploadError({"image": "Could not preserve the original V2 prediction."})

    public = _write_working(
        uid,
        mask,
        STATUS_VERIFIED,
        extra={
            "image": image_rel,
            "corrected_mask": mask_rel,
            "original_prediction": pred_rel,
            "verified_at": _now(),
            "note": (
                "VERIFIED hard example. Corrected mask is the training label. "
                "Original V2 prediction is stored separately and is not ground truth. "
                "Do not merge into data/train|val|test until an explicit V3 command."
            ),
        },
    )
    return public


def discard_example(example_id: str | uuid.UUID) -> dict:
    record = load_record(example_id)
    uid = _parse_id(example_id)
    root = hard_examples_root()
    for rel in (
        record.get("image"),
        record.get("corrected_mask"),
        record.get("original_prediction"),
    ):
        if not rel:
            continue
        path = _ensure_under(root, root / rel)
        if path.is_file():
            path.unlink()
    dest = session_dir(uid)
    working = dest / "working.png"
    if working.is_file():
        prediction = dest / "prediction.png"
        if prediction.is_file():
            working.write_bytes(prediction.read_bytes())
    public = _write_working(
        uid,
        read_prediction_mask(uid) if (dest / "prediction.png").is_file() else np.zeros(
            (int(record["original_height"]), int(record["original_width"])), dtype=np.uint8
        ),
        STATUS_DISCARDED,
        extra={
            "image": None,
            "corrected_mask": None,
            "original_prediction": None,
            "eligible_for_v3": False,
            "verified": False,
            "ground_truth": False,
            "discarded_at": _now(),
            "note": "DISCARDED. Not training data.",
        },
    )
    return public


def list_hard_examples() -> list[dict]:
    items = _load_json(manifest_path()).get("items") or []
    return [_public_record(row) for row in items]


def training_dirs_snapshot() -> dict[str, set[str]]:
    base = Path(settings.BASE_DIR)
    snapshot = {}
    for rel in ("data/train", "data/val", "data/test", "data/annotations/verified"):
        folder = base / rel
        names = set()
        if folder.is_dir():
            names = {p.name for p in folder.rglob("*") if p.is_file()}
        snapshot[rel] = names
    return snapshot
