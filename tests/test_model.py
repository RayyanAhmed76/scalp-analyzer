from __future__ import annotations

import torch

from ml.constants import NUM_CLASSES
from ml.model import build_unet_resnet18
from training.region.losses import ComboLoss


def test_unet_resnet18_output_dimensions():
    model = build_unet_resnet18(encoder_weights=None)
    model.eval()
    x = torch.zeros(2, 3, 64, 64)
    with torch.inference_mode():
        y = model(x)
    assert y.shape == (2, NUM_CLASSES, 64, 64)


def test_model_does_not_require_pretrained_weights():
    model = build_unet_resnet18(encoder_weights=None)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params > 0


def test_combo_loss_is_finite():
    model = build_unet_resnet18(encoder_weights=None)
    model.eval()
    with torch.inference_mode():
        logits = model(torch.zeros(1, 3, 64, 64))
    targets = torch.zeros(1, 64, 64, dtype=torch.long)
    targets[:, :32, :] = 1
    targets[:, 32:, :32] = 2
    loss = ComboLoss()(logits, targets)
    assert torch.isfinite(loss)
    assert loss.ndim == 0
