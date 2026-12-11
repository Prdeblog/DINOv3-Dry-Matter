"""DINOv3 baseline with no attention, official CBAM, or the project DPA."""

from .DINOv3BiomassNet import FrozenDINOv3BiomassNet
from third_party.cbam.cbam import CBAM


ATTENTION_VARIANTS = {"baseline": "None", "cbam": "Standard CBAM", "dpa": "Proposed DPA"}


class AttentionComparisonBiomassNet(FrozenDINOv3BiomassNet):
    """Change only the attention on blocks 8/16/24; all Mscale paths are off."""

    def __init__(self, attention: str, **kwargs):
        if attention not in ATTENTION_VARIANTS:
            raise ValueError(f"Unknown attention variant: {attention}")
        kwargs.pop("use_mscale", None)
        kwargs.pop("use_dpa", None)
        if tuple(kwargs.get("feature_layers", (8, 16, 24))) != (8, 16, 24):
            raise ValueError("This experiment fixes feature blocks to 8, 16 and 24")
        super().__init__(use_mscale=False, use_dpa=attention == "dpa", **kwargs)
        self.attention_variant = attention
        if attention == "cbam":
            channels = self.encoder.hidden_size
            self.low_attention = CBAM(channels, reduction_ratio=16, pool_types=["avg", "max"], no_spatial=False)
            self.mid_attention = CBAM(channels, reduction_ratio=16, pool_types=["avg", "max"], no_spatial=False)
            self.high_attention = CBAM(channels, reduction_ratio=16, pool_types=["avg", "max"], no_spatial=False)
