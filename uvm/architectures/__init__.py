"""Custom UVM neural network architectures."""

from __future__ import annotations

from uvm.architectures.backbone import (
    BACKBONE_PRESETS,
    BACKBONE_REGISTRY,
    BackboneComplexityReport,
    BackboneRegistry,
    UVMBackbone,
    UVMBackboneConfig,
    build_backbone,
)
from uvm.architectures.mnist_cnn import UVMMnistCNN
from uvm.architectures.neck import UVMPANNeck, UVMPANNeckConfig

__all__ = [
    "BACKBONE_PRESETS",
    "BACKBONE_REGISTRY",
    "BackboneComplexityReport",
    "BackboneRegistry",
    "UVMBackbone",
    "UVMBackboneConfig",
    "UVMMnistCNN",
    "UVMPANNeck",
    "UVMPANNeckConfig",
    "build_backbone",
]
