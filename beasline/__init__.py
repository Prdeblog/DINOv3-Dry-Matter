"""Eight torchvision baselines with the DINOv3 biomass output contract."""

from typing import Dict, Type

from torch import nn

from .ConvNeXtTinyBiomassNet import ConvNeXtTinyBiomassNet
from .DenseNet121BiomassNet import DenseNet121BiomassNet
from .EfficientNetB0BiomassNet import EfficientNetB0BiomassNet
from .MobileNetV3BiomassNet import MobileNetV3BiomassNet
from .RegNetY400MF_BiomassNet import RegNetY400MF_BiomassNet
from .ResNet50BiomassNet import ResNet50BiomassNet
from .SwinTinyBiomassNet import SwinTinyBiomassNet
from .VGG16BiomassNet import VGG16BiomassNet


BASELINE_MODELS: Dict[str, Type[nn.Module]] = {
    "vgg16": VGG16BiomassNet,
    "resnet50": ResNet50BiomassNet,
    "densenet121": DenseNet121BiomassNet,
    "efficientnet_b0": EfficientNetB0BiomassNet,
    "mobilenet_v3_large": MobileNetV3BiomassNet,
    "convnext_tiny": ConvNeXtTinyBiomassNet,
    "regnet_y_400mf": RegNetY400MF_BiomassNet,
    "swin_t": SwinTinyBiomassNet,
}

__all__ = [
    "BASELINE_MODELS",
    "VGG16BiomassNet",
    "ResNet50BiomassNet",
    "DenseNet121BiomassNet",
    "EfficientNetB0BiomassNet",
    "MobileNetV3BiomassNet",
    "ConvNeXtTinyBiomassNet",
    "RegNetY400MF_BiomassNet",
    "SwinTinyBiomassNet",
]
