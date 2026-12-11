"""Swin-T baseline for constrained biomass regression."""

from torch import nn
from torchvision.models import Swin_T_Weights, swin_t

from .common import ConstrainedBiomassRegressor, imagenet_weights


class SwinTinyBiomassNet(ConstrainedBiomassRegressor):
    def __init__(
        self,
        pretrained_backbone: bool = False,
        hidden_channels: int = 512,
        dropout: float = 0.3,
    ) -> None:
        backbone = swin_t(weights=imagenet_weights(pretrained_backbone, Swin_T_Weights))
        feature_channels = backbone.head.in_features
        backbone.head = nn.Identity()
        super().__init__(backbone, feature_channels, hidden_channels, dropout)
