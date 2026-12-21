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
from uvm.architectures.counter import (
    COUNTER_PRESETS,
    SUPPORTED_COUNTER_DTYPES,
    CountingOutput,
    UVMCounter,
    UVMCounterConfig,
    build_counter,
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
from uvm.architectures.regressor import (
    REGRESSOR_PRESETS,
    SUPPORTED_REGRESSOR_DTYPES,
    UVMRegressor,
    UVMRegressorConfig,
    build_regressor,
)
from uvm.architectures.segmenter import (
    SEGMENTER_PRESETS,
    SUPPORTED_SEGMENTER_DTYPES,
    UVMFPNSegDecoder,
    UVMSegmenter,
    UVMSegmenterConfig,
    build_segmenter,
)

__all__ = [
    "BACKBONE_PRESETS",
    "BACKBONE_REGISTRY",
    "BackboneComplexityReport",
    "BackboneRegistry",
    "CLASSIFIER_PRESETS",
    "COUNTER_PRESETS",
    "CountingOutput",
    "DETECTOR_PRESETS",
    "DETECTOR_STRIDES",
    "FCOSDetectionOutput",
    "REGRESSOR_PRESETS",
    "SEGMENTER_PRESETS",
    "SUPPORTED_CLASSIFIER_DTYPES",
    "SUPPORTED_COUNTER_DTYPES",
    "SUPPORTED_DETECTOR_DTYPES",
    "SUPPORTED_REGRESSOR_DTYPES",
    "SUPPORTED_SEGMENTER_DTYPES",
    "UVMBackbone",
    "UVMBackboneConfig",
    "UVMClassifier",
    "UVMClassifierConfig",
    "UVMCounter",
    "UVMCounterConfig",
    "UVMFCOSDetector",
    "UVMFCOSDetectorConfig",
    "UVMFPNSegDecoder",
    "UVMMnistCNN",
    "UVMPANNeck",
    "UVMPANNeckConfig",
    "UVMRegressor",
    "UVMRegressorConfig",
    "UVMSegmenter",
    "UVMSegmenterConfig",
    "build_backbone",
    "build_classifier",
    "build_counter",
    "build_fcos_detector",
    "build_regressor",
    "build_segmenter",
]
