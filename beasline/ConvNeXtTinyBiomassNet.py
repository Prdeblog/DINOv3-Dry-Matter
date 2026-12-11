"""ConvNeXt-Tiny baseline for constrained biomass regression."""

from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from .common import ConstrainedBiomassRegressor, imagenet_weights


class ConvNeXtTinyBiomassNet(ConstrainedBiomassRegressor):
    def __init__(
        self,
        pretrained_backbone: bool = False,
        hidden_channels: int = 512,
        dropout: float = 0.3,
    ) -> None:
        backbone = convnext_tiny(
            weights=imagenet_weights(pretrained_backbone, ConvNeXt_Tiny_Weights)
        )
        feature_channels = backbone.classifier[-1].in_features
        feature_extractor = nn.Sequential(
            backbone.features,
            backbone.avgpool,
            nn.Flatten(1),
        )
        super().__init__(feature_extractor, feature_channels, hidden_channels, dropout)
