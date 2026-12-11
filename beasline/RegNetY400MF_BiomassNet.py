"""RegNetY-400MF baseline for constrained biomass regression."""

from torch import nn
from torchvision.models import RegNet_Y_400MF_Weights, regnet_y_400mf

from .common import ConstrainedBiomassRegressor, imagenet_weights


class RegNetY400MF_BiomassNet(ConstrainedBiomassRegressor):
    def __init__(
        self,
        pretrained_backbone: bool = False,
        hidden_channels: int = 512,
        dropout: float = 0.3,
    ) -> None:
        backbone = regnet_y_400mf(
            weights=imagenet_weights(pretrained_backbone, RegNet_Y_400MF_Weights)
        )
        feature_channels = backbone.fc.in_features
        backbone.fc = nn.Identity()
        super().__init__(backbone, feature_channels, hidden_channels, dropout)
