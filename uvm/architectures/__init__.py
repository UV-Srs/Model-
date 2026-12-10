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
from uvm.architectures.classifier import (
    CLASSIFIER_PRESETS,
    SUPPORTED_CLASSIFIER_DTYPES,
    UVMClassifier,
    UVMClassifierConfig,
    build_classifier,
)
from uvm.architectures.detector import (
    DETECTOR_PRESETS,
    DETECTOR_STRIDES,
    SUPPORTED_DETECTOR_DTYPES,
    FCOSDetectionOutput,
    UVMFCOSDetector,
    UVMFCOSDetectorConfig,
    build_fcos_detector,
)
from uvm.architectures.mnist_cnn import UVMMnistCNN
from uvm.architectures.neck import UVMPANNeck, UVMPANNeckConfig

__all__ = [
    "BACKBONE_PRESETS",
    "BACKBONE_REGISTRY",
    "BackboneComplexityReport",
    "BackboneRegistry",
    "CLASSIFIER_PRESETS",
    "DETECTOR_PRESETS",
    "DETECTOR_STRIDES",
    "FCOSDetectionOutput",
    "SUPPORTED_CLASSIFIER_DTYPES",
    "SUPPORTED_DETECTOR_DTYPES",
    "UVMBackbone",
    "UVMBackboneConfig",
    "UVMClassifier",
    "UVMClassifierConfig",
    "UVMFCOSDetector",
    "UVMFCOSDetectorConfig",
    "UVMMnistCNN",
    "UVMPANNeck",
    "UVMPANNeckConfig",
    "build_backbone",
    "build_classifier",
    "build_fcos_detector",
]
