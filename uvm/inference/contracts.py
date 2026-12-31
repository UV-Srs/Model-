"""Immutable contracts for UVM Deploy v0.1 standalone inference.

Purpose:
    Define validated inference configuration, loaded bundle metadata, and
    structured classification/detection prediction outputs without importing
    ``uvm.training``, ``uvm.data``, or ``uvm.instances``.

Public Interfaces:
    - ``InferenceBackendKind``
    - ``SUPPORTED_INFERENCE_BACKENDS``
    - ``InferenceConfig``
    - ``LoadedBundleMetadata``
    - ``ClassificationInferenceOutput``
    - ``DetectionSampleInferenceOutput``
    - ``DetectionInferenceOutput``

Dependencies:
    ``collections.abc``, ``dataclasses``, ``types``, ``typing``, ``torch``,
    ``uvm.core.*``, ``uvm.export.contracts``, ``uvm.vision.core``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import torch

from uvm.core.exceptions import UVMConfigError
from uvm.core.schema import (
    ClassVocabulary,
    OutputSchema,
    validate_finite_float,
    validate_positive_int,
)
from uvm.export.contracts import ExportReport
from uvm.tasks import (
    CountingPrediction,
    RegressionPrediction,
    SegmentationPrediction,
    TargetNormalization,
)
from uvm.vision.core import VisionInputSpec

InferenceBackendKind = Literal["pt", "safetensors", "onnx"]
SUPPORTED_INFERENCE_BACKENDS: tuple[InferenceBackendKind, ...] = ("pt", "safetensors", "onnx")


@dataclass(frozen=True)
class InferenceConfig:
    """Validated configuration for standalone ``DeployedPredictor`` execution."""

    backend: InferenceBackendKind = "pt"
    device: str | None = None
    score_threshold: float = 0.05
    iou_threshold: float = 0.5
    pre_nms_topk: int = 1000
    max_detections: int = 100
    target_size_hw: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.backend, str) or self.backend not in SUPPORTED_INFERENCE_BACKENDS:
            raise UVMConfigError(
                f"InferenceConfig.backend must be one of {SUPPORTED_INFERENCE_BACKENDS}, "
                f"got {self.backend!r}."
            )
        score_th = validate_finite_float(
            self.score_threshold, "InferenceConfig.score_threshold", min_value=0.0
        )
        if score_th > 1.0:
            raise UVMConfigError(
                f"InferenceConfig.score_threshold must be in [0.0, 1.0], got {score_th}."
            )
        iou_th = validate_finite_float(
            self.iou_threshold, "InferenceConfig.iou_threshold", min_value=0.0
        )
        if iou_th > 1.0:
            raise UVMConfigError(
                f"InferenceConfig.iou_threshold must be in [0.0, 1.0], got {iou_th}."
            )
        topk = validate_positive_int(self.pre_nms_topk, "InferenceConfig.pre_nms_topk")
        max_det = validate_positive_int(self.max_detections, "InferenceConfig.max_detections")

        cleaned_hw: tuple[int, int] | None = None
        if self.target_size_hw is not None:
            if (
                isinstance(self.target_size_hw, (str, bytes))
                or not isinstance(self.target_size_hw, Sequence)
                or len(self.target_size_hw) != 2
            ):
                raise UVMConfigError("InferenceConfig.target_size_hw must be (H, W) or None.")
            h_val = validate_positive_int(
                self.target_size_hw[0], "InferenceConfig.target_size_hw[0]"
            )
            w_val = validate_positive_int(
                self.target_size_hw[1], "InferenceConfig.target_size_hw[1]"
            )
            cleaned_hw = (h_val, w_val)

        object.__setattr__(self, "score_threshold", score_th)
        object.__setattr__(self, "iou_threshold", iou_th)
        object.__setattr__(self, "pre_nms_topk", topk)
        object.__setattr__(self, "max_detections", max_det)
        object.__setattr__(self, "target_size_hw", cleaned_hw)


@dataclass(frozen=True)
class LoadedBundleMetadata:
    """Validated metadata extracted from an exported deployment bundle."""

    export_report: ExportReport
    model_config: Mapping[str, Any]
    architecture_config: Mapping[str, Any]
    output_schema: OutputSchema
    vocabulary: ClassVocabulary | None
    input_spec: VisionInputSpec | None
    preprocessing_config: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "model_config", MappingProxyType(dict(self.model_config))
        )
        object.__setattr__(
            self, "architecture_config", MappingProxyType(dict(self.architecture_config))
        )
        object.__setattr__(
            self, "preprocessing_config", MappingProxyType(dict(self.preprocessing_config))
        )


@dataclass(frozen=True)
class ClassificationInferenceOutput:
    """Structured classification prediction output with decoded class labels."""

    logits: torch.Tensor
    probabilities: torch.Tensor
    predicted_class_ids: torch.Tensor
    predicted_labels: tuple[str, ...]
    vocabulary: ClassVocabulary | None = None


@dataclass(frozen=True)
class DetectionSampleInferenceOutput:
    """Single-image object detection prediction in original image pixel coordinates."""

    boxes: torch.Tensor
    scores: torch.Tensor
    labels: torch.Tensor
    label_names: tuple[str, ...]
    image_size: tuple[int, int]


@dataclass(frozen=True)
class DetectionInferenceOutput:
    """Batched object detection predictions decoded in original image coordinates."""

    predictions: tuple[DetectionSampleInferenceOutput, ...]
    vocabulary: ClassVocabulary | None = None

    def __len__(self) -> int:
        return len(self.predictions)

    def __getitem__(self, index: int) -> DetectionSampleInferenceOutput:
        return self.predictions[index]


__all__ = [
    "SUPPORTED_INFERENCE_BACKENDS",
    "ClassificationInferenceOutput",
    "CountingPrediction",
    "DetectionInferenceOutput",
    "DetectionSampleInferenceOutput",
    "InferenceBackendKind",
    "InferenceConfig",
    "LoadedBundleMetadata",
    "RegressionPrediction",
    "SegmentationPrediction",
    "TargetNormalization",
]
