"""Compare three supervised components with four latent composition outputs."""

import torch
from torch import Tensor, nn

from .DINOv3BiomassNet import FrozenDINOv3BiomassNet


OUTPUT_VARIANTS = {"three_output": 3, "four_output": 4}
SUPERVISED_TARGETS = ("grass", "clover", "weeds")


class CompositionOutputBiomassNet(FrozenDINOv3BiomassNet):
    """Identical full backbone/refinement, with a 3- or 4-logit final layer.

    Both variants return only the three supervised components G, C, W.
    Four-logit probabilities are aggregated as C = WC + RC before loss.
    """

    target_names = SUPERVISED_TARGETS

    def __init__(self, output_dimensions: int, **kwargs):
        if output_dimensions not in (3, 4):
            raise ValueError("Choose three or four composition logits")
        if tuple(kwargs.get("feature_layers", (8, 16, 24))) != (8, 16, 24):
            raise ValueError("This experiment fixes feature blocks to 8, 16 and 24")
        kwargs.pop("use_mscale", None)
        kwargs.pop("use_dpa", None)
        super().__init__(use_mscale=True, use_dpa=True, **kwargs)
        self.output_dimensions = output_dimensions
        if output_dimensions == 3:
            self.regression_head[-1] = nn.Linear(self.regression_head[-1].in_features, 3)

    def component_probabilities_from_features(self, low: Tensor, mid: Tensor, high: Tensor) -> Tensor:
        low = self.low_attention(self.low_context(low))
        mid = self.mid_attention(self.mid_context(mid))
        high = self.high_attention(high)
        descriptor = torch.cat((self.low_descriptor(low), self.mid_descriptor(mid),
                                self.high_descriptor(high)), dim=1)
        return self.regression_head(descriptor).softmax(dim=1)

    def aggregate_components(self, components: Tensor) -> Tensor:
        if self.output_dimensions == 3:
            return components
        grass, white, red, weeds = components.unbind(dim=1)
        return torch.stack((grass, white + red, weeds), dim=1)

    def forward_from_features(self, low: Tensor, mid: Tensor, high: Tensor) -> Tensor:
        return self.aggregate_components(self.component_probabilities_from_features(low, mid, high))
