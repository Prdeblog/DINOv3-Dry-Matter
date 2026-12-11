"""The three attention variants used by the paired comparison."""

from modelbase.DINOv3BiomassNet import FrozenDINOv3BiomassNet
from cbam_reference import CBAM

ATTENTION_VARIANTS = {"baseline": "None", "cbam": "Standard CBAM", "dpa": "Proposed DPA"}


class AttentionComparisonBiomassNet(FrozenDINOv3BiomassNet):
    def __init__(self, attention, **kwargs):
        if attention not in ATTENTION_VARIANTS:
            raise ValueError(f"Unknown attention variant: {attention}")
        if tuple(kwargs.get("feature_layers", (8, 16, 24))) != (8, 16, 24):
            raise ValueError("This experiment fixes feature layers to 8, 16 and 24")
        kwargs.pop("use_mscale", None)
        kwargs.pop("use_dpa", None)
        kwargs.setdefault("feature_layers", (8, 16, 24))
        super().__init__(use_mscale=False, use_dpa=attention == "dpa", **kwargs)
        self.attention_variant = attention
        if attention == "cbam":
            channels = self.encoder.hidden_size
            for name in ("low_attention", "mid_attention", "high_attention"):
                setattr(self, name, CBAM(channels, reduction_ratio=16,
                                        pool_types=["avg", "max"], no_spatial=False))
