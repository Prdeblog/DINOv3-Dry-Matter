"""MobileNetV3-Large baseline for constrained biomass regression."""

from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from .common import ConstrainedBiomassRegressor, imagenet_weights


class MobileNetV3BiomassNet(ConstrainedBiomassRegressor):
    def __init__(
        self,
        pretrained_backbone: bool = False,
        hidden_channels: int = 512,
        dropout: float = 0.3,
    ) -> None:
        backbone = mobilenet_v3_large(
            weights=imagenet_weights(pretrained_backbone, MobileNet_V3_Large_Weights)
        )
        feature_channels = backbone.classifier[0].in_features
        backbone.classifier = nn.Identity()
        super().__init__(backbone, feature_channels, hidden_channels, dropout)
