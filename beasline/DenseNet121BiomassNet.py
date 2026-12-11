"""DenseNet-121 baseline for constrained biomass regression."""

from torch import nn
from torchvision.models import DenseNet121_Weights, densenet121

from .common import ConstrainedBiomassRegressor, imagenet_weights


class DenseNet121BiomassNet(ConstrainedBiomassRegressor):
    def __init__(
        self,
        pretrained_backbone: bool = False,
        hidden_channels: int = 512,
        dropout: float = 0.3,
    ) -> None:
        backbone = densenet121(
            weights=imagenet_weights(pretrained_backbone, DenseNet121_Weights)
        )
        feature_channels = backbone.classifier.in_features
        backbone.classifier = nn.Identity()
        super().__init__(backbone, feature_channels, hidden_channels, dropout)
