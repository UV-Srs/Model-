"""Standalone inference engine for UVM Deploy v0.1."""

from __future__ import annotations

from uvm.inference.contracts import (
    SUPPORTED_INFERENCE_BACKENDS,
    ClassificationInferenceOutput,
    CountingPrediction,
    DetectionInferenceOutput,
    DetectionSampleInferenceOutput,
    InferenceBackendKind,
    InferenceConfig,
    LoadedBundleMetadata,
    RegressionPrediction,
    SegmentationPrediction,
    TargetNormalization,
)
from uvm.inference.loader import (
    SUPPORTED_DEPLOY_ARCHITECTURES,
    build_architecture_from_config,
    load_and_validate_bundle,
    load_native_inference_model,
    load_onnx_inference_session,
)
from uvm.inference.postprocessing import (
    postprocess_classification,
    postprocess_counting,
    postprocess_fcos_detection,
    postprocess_regression,
    postprocess_segmentation,
)
from uvm.inference.predictor import DeployedPredictor
from uvm.inference.preprocessing import (
    PreprocessedInferenceBatch,
    prepare_inference_inputs,
)

__all__ = [
    "SUPPORTED_DEPLOY_ARCHITECTURES",
    "SUPPORTED_INFERENCE_BACKENDS",
    "ClassificationInferenceOutput",
    "CountingPrediction",
    "DeployedPredictor",
    "DetectionInferenceOutput",
    "DetectionSampleInferenceOutput",
    "InferenceBackendKind",
    "InferenceConfig",
    "LoadedBundleMetadata",
    "PreprocessedInferenceBatch",
    "RegressionPrediction",
    "SegmentationPrediction",
    "TargetNormalization",
    "build_architecture_from_config",
    "load_and_validate_bundle",
    "load_native_inference_model",
    "load_onnx_inference_session",
    "postprocess_classification",
    "postprocess_counting",
    "postprocess_fcos_detection",
    "postprocess_regression",
    "postprocess_segmentation",
    "prepare_inference_inputs",
]
