"""VGG-16 baseline for constrained biomass regression."""

from torch import nn
from torchvision.models import VGG16_BN_Weights, vgg16_bn

from .common import ConstrainedBiomassRegressor, imagenet_weights


class VGG16BiomassNet(ConstrainedBiomassRegressor):
    def __init__(
        self,
        pretrained_backbone: bool = False,
        hidden_channels: int = 512,
        dropout: float = 0.3,
    ) -> None:
        backbone = vgg16_bn(
            weights=imagenet_weights(pretrained_backbone, VGG16_BN_Weights)
        )
        feature_extractor = nn.Sequential(
            backbone.features,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
        )
        super().__init__(feature_extractor, 512, hidden_channels, dropout)
