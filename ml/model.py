"""U-Net + ResNet18 semantic segmentation model.

This is a CNN-based semantic segmentation model (not detection, not
classification, not instance segmentation).

Pretrained encoder weights are NEVER downloaded automatically.
Pass encoder_weights explicitly only when training with an approved flag.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from ml.constants import ENCODER_NAME, NUM_CLASSES


def build_unet_resnet18(
    encoder_weights: str | None = None,
    in_channels: int = 3,
    classes: int = NUM_CLASSES,
) -> nn.Module:
    """Build U-Net with a ResNet18 encoder.

    Args:
        encoder_weights: SMP encoder weights name, or None (default).
            None avoids any automatic weight download.
        in_channels: Number of input channels.
        classes: Number of output classes (background, scalp, hair).
    """
    import segmentation_models_pytorch as smp

    model = smp.Unet(
        encoder_name=ENCODER_NAME,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
    )
    return model


def load_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | None = None,
    encoder_weights: str | None = None,
) -> nn.Module:
    """Load a trained checkpoint. Raises FileNotFoundError if missing."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. "
            "Training has not produced a checkpoint yet."
        )
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_unet_resnet18(encoder_weights=encoder_weights)
    payload = torch.load(path, map_location=device, weights_only=False)
    state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model
