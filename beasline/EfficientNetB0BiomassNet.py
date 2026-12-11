"""EfficientNet-B0 baseline for constrained biomass regression."""

from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from .common import ConstrainedBiomassRegressor, imagenet_weights


class EfficientNetB0BiomassNet(ConstrainedBiomassRegressor):
    def __init__(
        self,
        pretrained_backbone: bool = False,
        hidden_channels: int = 512,
        dropout: float = 0.3,
    ) -> None:
        backbone = efficientnet_b0(
            weights=imagenet_weights(pretrained_backbone, EfficientNet_B0_Weights)
        )
        feature_channels = backbone.classifier[-1].in_features
        backbone.classifier = nn.Identity()
        super().__init__(backbone, feature_channels, hidden_channels, dropout)
