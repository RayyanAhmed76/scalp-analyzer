"""0.5 Cross Entropy + 0.5 Dice loss for 3-class segmentation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.constants import NUM_CLASSES


def dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = NUM_CLASSES,
    smooth: float = 1.0,
    ignore_background: bool = False,
) -> torch.Tensor:
    probs = F.softmax(logits, dim=1)
    one_hot = F.one_hot(targets.clamp(min=0), num_classes=num_classes)
    one_hot = one_hot.permute(0, 3, 1, 2).float()
    start = 1 if ignore_background else 0
    dims = (0, 2, 3)
    intersection = torch.sum(probs[:, start:] * one_hot[:, start:], dim=dims)
    cardinality = torch.sum(probs[:, start:] + one_hot[:, start:], dim=dims)
    dice = (2.0 * intersection + smooth) / (cardinality + smooth)
    return 1.0 - dice.mean()


class ComboLoss(nn.Module):
    def __init__(
        self,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        class_weights: list[float] | None = None,
    ):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        weight = torch.tensor(class_weights, dtype=torch.float32) if class_weights else None
        self.register_buffer("ce_class_weights", weight if weight is not None else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        weight = self.ce_class_weights
        if weight is not None:
            weight = weight.to(logits.device)
        ce = F.cross_entropy(logits, targets, weight=weight)
        dice = dice_loss(logits, targets)
        return self.ce_weight * ce + self.dice_weight * dice
