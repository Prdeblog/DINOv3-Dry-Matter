"""Shared regression head for the CNN/Transformer biomass baselines."""

from typing import Any

import torch
from torch import Tensor, nn


class ConstrainedBiomassRegressor(nn.Module):
    """Turn an image feature vector into five physically consistent targets.

    The learned outputs are the four disjoint components ``grass``,
    ``white_clover``, ``red_clover`` and ``weeds``.  Total clover is derived
    from the two clover components, matching ``FrozenDINOv3BiomassNet``.
    """

    target_names = ("grass", "clover", "white_clover", "red_clover", "weeds")

    def __init__(
        self,
        feature_extractor: nn.Module,
        feature_channels: int,
        hidden_channels: int = 512,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if hidden_channels <= 0:
            raise ValueError("hidden_channels must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.feature_extractor = feature_extractor
        self._feature_extractor_frozen = False
        self.regression_head = nn.Sequential(
            nn.Linear(feature_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 4),
        )

    def freeze_feature_extractor(self) -> None:
        """Freeze the backbone and keep its normalization statistics fixed."""

        self._feature_extractor_frozen = True
        for parameter in self.feature_extractor.parameters():
            parameter.requires_grad_(False)
        self.feature_extractor.eval()

    def train(self, mode: bool = True) -> "ConstrainedBiomassRegressor":
        super().train(mode)
        if self._feature_extractor_frozen:
            self.feature_extractor.eval()
        return self

    def forward(self, images: Tensor) -> Tensor:
        features = self.feature_extractor(images)
        if features.ndim != 2:
            features = features.flatten(1)
        components = self.regression_head(features).softmax(dim=1)
        grass, white_clover, red_clover, weeds = components.unbind(dim=1)
        return torch.stack(
            (grass, white_clover + red_clover, white_clover, red_clover, weeds),
            dim=1,
        )


def imagenet_weights(enabled: bool, weights: Any) -> object:
    """Return torchvision's current default ImageNet weights when requested."""

    return weights.DEFAULT if enabled else None
