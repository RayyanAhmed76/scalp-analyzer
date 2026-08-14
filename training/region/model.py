"""Training-time model factory. Does not download encoder weights by default."""

from ml.model import build_unet_resnet18


def create_model(encoder_weights: str | None = None):
    return build_unet_resnet18(encoder_weights=encoder_weights)
