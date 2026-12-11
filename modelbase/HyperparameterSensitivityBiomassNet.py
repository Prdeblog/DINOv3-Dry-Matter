"""Single-seed DPA-width, Mscale-kernel and loss sensitivity variants."""

import torch.nn as nn

from .DINOv3BiomassNet import FrozenDINOv3BiomassNet
from .DualPoolAttention import DualPoolingAttention


SENSITIVITY_VARIANTS = {
    "dpa32": {"dpa_width": 32, "mscale_kernels": [3, 5], "loss": "mse"},
    "dpa128": {"dpa_width": 128, "mscale_kernels": [3, 5], "loss": "mse"},
    "kernels33": {"dpa_width": 64, "mscale_kernels": [3, 3], "loss": "mse"},
    "kernels37": {"dpa_width": 64, "mscale_kernels": [3, 7], "loss": "mse"},
    "mae": {"dpa_width": 64, "mscale_kernels": [3, 5], "loss": "mae"},
    "smooth_l1": {"dpa_width": 64, "mscale_kernels": [3, 5], "loss": "smooth_l1"},
    "reference": {"dpa_width": 64, "mscale_kernels": [3, 5], "loss": "mse"},
}


class HyperparameterSensitivityBiomassNet(FrozenDINOv3BiomassNet):
    """Preserve the original full model and replace only requested sublayers."""

    def __init__(self, dpa_width=64, mscale_kernels=(3, 5), **kwargs):
        if tuple(kwargs.get("feature_layers", (8, 16, 24))) != (8, 16, 24):
            raise ValueError("This experiment fixes feature blocks to 8/16/24")
        kernels = tuple(int(k) for k in mscale_kernels)
        if len(kernels) != 2 or any(k < 1 or k % 2 == 0 for k in kernels):
            raise ValueError("Mscale requires two positive odd kernel sizes")
        kwargs.pop("use_mscale", None)
        kwargs.pop("use_dpa", None)
        super().__init__(use_mscale=True, use_dpa=True, **kwargs)
        channels = self.encoder.hidden_size
        if dpa_width < 8 or channels % dpa_width:
            raise ValueError("DPA width must divide encoder channels and be at least 8")
        if dpa_width != self.low_attention.shared_channel_mlp[0].out_channels:
            for slot in ("low", "mid", "high"):
                setattr(self, slot + "_attention", DualPoolingAttention(channels, reduction_ratio=channels // dpa_width))
        for slot in ("low", "mid"):
            context = getattr(self, slot + "_context")
            for prefix, original_kernel, requested_kernel in (("conv3", 3, kernels[0]), ("conv5", 5, kernels[1])):
                if requested_kernel == original_kernel:
                    continue
                for stage in (1, 2):
                    layer = getattr(context, f"{prefix}_stage{stage}")
                    old = layer[0]
                    # Historical conv3/conv5 names identify the two independent
                    # branches; their actual kernel sizes are recorded below.
                    layer[0] = nn.Conv2d(old.in_channels, old.out_channels, requested_kernel,
                        padding=requested_kernel // 2, groups=old.groups, bias=False)
        self.dpa_width = int(dpa_width)
        self.mscale_kernels = kernels
