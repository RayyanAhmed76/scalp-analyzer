"""CLI inference:

    python -m training.region.infer --image <IMAGE_PATH>

Writes:

    outputs/inference/<image_name>/
        01_original.jpg
        02_class_mask.png
        03_scalp_mask.png
        04_hair_mask.png
        05_overlay.jpg
        summary.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.constants import INFERENCE_SIZE
from ml.inference import (
    ModelUnavailableError,
    run_inference,
    save_inference_outputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run scalp/hair segmentation on one image.")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--size", type=int, default=INFERENCE_SIZE)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image.is_file():
        print(f"Image not found: {args.image}")
        raise SystemExit(1)
    try:
        result = run_inference(args.image, checkpoint_path=args.checkpoint, size=args.size)
    except ModelUnavailableError as exc:
        print(f"MODEL_UNAVAILABLE: {exc}")
        raise SystemExit(2)
    out_dir = args.output_dir or (ROOT / "outputs" / "inference" / args.image.stem)
    paths = save_inference_outputs(result, out_dir)
    print(f"Wrote {out_dir}")
    for key, path in paths.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
