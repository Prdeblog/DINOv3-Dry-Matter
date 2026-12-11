"""True one-, two-, and three-branch DINOv3 feature-selection ablations."""

from typing import Sequence

import torch
from torch import Tensor, nn

from .DINOv3BiomassNet import FrozenDINOv3BiomassNet, FrozenDINOv3Encoder


UNION_LAYERS = (8, 16, 24)
# Slots retain the current full model's modules/projection widths.
EXPERIMENTS = {
    "E1": (("low", 8),),
    "E2": (("mid", 16),),
    "E3": (("high", 24),),
    "E4": (("high", 24),),
    "E5": (("low", 8), ("mid", 16)),
    "E6": (("low", 8), ("mid", 16), ("high", 24)),
}
PROJECTION_CHANNELS = {"low": 64, "mid": 128, "high": 256}


class SelectedBlockEncoder(FrozenDINOv3Encoder):
    """Extend the original encoder to return any nonempty distinct block set."""

    def __init__(self, selected_layers: Sequence[int], **kwargs):
        # Preserve the original encoder implementation and checkpoint names.
        super().__init__(feature_layers=(8, 16, 24), **kwargs)
        selected = tuple(int(i) for i in selected_layers)
        depth = int(self.backbone.config.num_hidden_layers)
        if not selected or len(selected) != len(set(selected)) or min(selected) < 1 or max(selected) > depth:
            raise ValueError("Select distinct block indices within the encoder depth")
        self.feature_layers = selected


class FeatureLayerBiomassNet(FrozenDINOv3BiomassNet):
    """Keep only the branches selected by an E1-E6 experiment.

    Missing branches contribute no parameters or descriptors. The first
    regression layer is resized to the actual concatenated descriptor width.
    E6 has exactly the current full-model architecture and state-dict shapes.
    """

    def __init__(self, experiment: str, union_layers=UNION_LAYERS, **kwargs):
        if experiment not in EXPERIMENTS:
            raise ValueError(f"Unknown feature-layer experiment: {experiment}")
        kwargs.pop("feature_layers", None)
        super().__init__(feature_layers=(8, 16, 24), **kwargs)
        self.experiment = experiment
        self.selected_branches = EXPERIMENTS[experiment]
        self.union_layers = tuple(union_layers)
        self.feature_positions = tuple(self.union_layers.index(block) for _, block in self.selected_branches)
        self.encoder = SelectedBlockEncoder(
            selected_layers=tuple(block for _, block in self.selected_branches),
            backbone=self.encoder.backbone, model_name=self.encoder.model_name)
        active = {slot for slot, _ in self.selected_branches}
        for slot in ("low", "mid", "high"):
            if slot not in active:
                if slot != "high":
                    setattr(self, f"{slot}_context", nn.Identity())
                setattr(self, f"{slot}_attention", nn.Identity())
                setattr(self, f"{slot}_descriptor", nn.Identity())
        descriptor_width = 2 * sum(PROJECTION_CHANNELS[slot] for slot, _ in self.selected_branches)
        if descriptor_width != self.regression_head[0].in_features:
            self.regression_head[0] = nn.Linear(descriptor_width, self.regression_head[0].out_features)
        self.descriptor_width = descriptor_width

    def _predict_selected(self, features) -> Tensor:
        descriptors = []
        for (slot, _), feature in zip(self.selected_branches, features):
            if slot != "high":
                feature = getattr(self, f"{slot}_context")(feature)
            feature = getattr(self, f"{slot}_attention")(feature)
            descriptors.append(getattr(self, f"{slot}_descriptor")(feature))
        components = self.regression_head(torch.cat(descriptors, dim=1)).softmax(dim=1)
        grass, white, red, weeds = components.unbind(dim=1)
        return torch.stack((grass, white + red, white, red, weeds), dim=1)

    def forward(self, images: Tensor) -> Tensor:
        return self._predict_selected(self.encoder(images))

    def forward_from_features(self, *union_features: Tensor) -> Tensor:
        if len(union_features) != len(self.union_layers):
            raise ValueError("Expected the complete tuple of union-layer feature maps")
        return self._predict_selected(tuple(union_features[i] for i in self.feature_positions))
