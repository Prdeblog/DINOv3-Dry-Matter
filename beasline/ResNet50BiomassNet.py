"""ResNet-50 baseline for constrained biomass regression."""

from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from .common import ConstrainedBiomassRegressor, imagenet_weights


class ResNet50BiomassNet(ConstrainedBiomassRegressor):
    def __init__(
        self,
        pretrained_backbone: bool = False,
        hidden_channels: int = 512,
        dropout: float = 0.3,
    ) -> None:
        backbone = resnet50(weights=imagenet_weights(pretrained_backbone, ResNet50_Weights))
        feature_channels = backbone.fc.in_features
        backbone.fc = nn.Identity()
        super().__init__(backbone, feature_channels, hidden_channels, dropout)
