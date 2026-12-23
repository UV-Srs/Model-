"""Vision Adapters: clean extension contracts for future vision dataset adapters.

Purpose:
    Define minimal, strict protocols and validated sample containers linking
    future dataset format parsers (e.g., classification directories, COCO, YOLO,
    Pascal VOC — intentionally deferred) to ``uvm.vision`` inputs and annotations.

Public Interfaces:
    - ``AdaptedClassificationSample``
    - ``AdaptedDetectionSample``
    - ``VisionDatasetAdapterProtocol``
    - ``ClassificationDatasetAdapterProtocol``
    - ``DetectionDatasetAdapterProtocol``
    - ``validate_classification_adapter_sample``
    - ``validate_detection_adapter_sample``

Dependencies:
    ``dataclasses``, ``typing``, ``uvm.core.*``, ``uvm.vision.core``,
    ``uvm.vision.inputs``, ``uvm.vision.annotations``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

from uvm.core.device import devices_match, ensure_same_device
from uvm.core.exceptions import UVMConfigError, UVMDataValidationError, UVMShapeError
from uvm.core.schema import ClassVocabulary, validate_non_negative_int, validate_positive_int
from uvm.core.validation import assert_finite
from uvm.vision.annotations import DetectionAnnotation
from uvm.vision.core import VisionInputSpec
from uvm.vision.inputs import VisionImage


@dataclass(frozen=True)
class AdaptedClassificationSample:
    """Validated single-image classification sample returned by dataset adapters."""

    image: VisionImage
    label: int

    def __post_init__(self) -> None:
        if not isinstance(self.image, VisionImage):
            raise UVMConfigError(
                f"AdaptedClassificationSample.image must be VisionImage, "
                f"got {type(self.image).__name__}."
            )
        self.image.validate()
        cleaned_label = validate_non_negative_int(
            self.label, "AdaptedClassificationSample.label"
        )
        object.__setattr__(self, "label", cleaned_label)


@dataclass(frozen=True)
class AdaptedDetectionSample:
    """Validated single-image detection sample returned by dataset adapters."""

    image: VisionImage
    annotation: DetectionAnnotation

    def __post_init__(self) -> None:
        if not isinstance(self.image, VisionImage):
            raise UVMConfigError(
                "AdaptedDetectionSample.image must be VisionImage, "
                f"got {type(self.image).__name__}."
            )
        if not isinstance(self.annotation, DetectionAnnotation):
            raise UVMConfigError(
                "AdaptedDetectionSample.annotation must be DetectionAnnotation, "
                f"got {type(self.annotation).__name__}."
            )
        self.image.validate()
        self.annotation.validate()
        if self.image.spatial_size != self.annotation.image_size:
            raise UVMShapeError(
                f"AdaptedDetectionSample image spatial_size={self.image.spatial_size} "
                f"mismatches annotation.image_size={self.annotation.image_size}."
            )
        if not devices_match(self.image.device, self.annotation.device):
            ensure_same_device(self.image.tensor, self.annotation.boxes.boxes)


@runtime_checkable
class VisionDatasetAdapterProtocol(Protocol):
    """Base structural contract for future UVM vision dataset adapters."""

    @property
    def adapter_name(self) -> str:
        """Return stable adapter identifier (e.g. 'coco_detection')."""

    @property
    def input_spec(self) -> VisionInputSpec:
        """Return expected ``VisionInputSpec`` produced after collation."""

    @property
    def vocabulary(self) -> ClassVocabulary:
        """Return canonical ``ClassVocabulary`` shared across all emitted samples."""

    def __len__(self) -> int:
        """Return number of samples exposed by this dataset adapter."""


@runtime_checkable
class ClassificationDatasetAdapterProtocol(VisionDatasetAdapterProtocol, Protocol):
    """Extension contract for single-label vision classification dataset adapters."""

    def get_sample(self, index: int) -> AdaptedClassificationSample:
        """Load and return a validated ``AdaptedClassificationSample`` at ``index``."""


@runtime_checkable
class DetectionDatasetAdapterProtocol(VisionDatasetAdapterProtocol, Protocol):
    """Extension contract for object-detection dataset adapters."""

    def get_sample(self, index: int) -> AdaptedDetectionSample:
        """Load and return a validated ``AdaptedDetectionSample`` at ``index``."""


def validate_classification_adapter_sample(
    sample: AdaptedClassificationSample,
    *,
    input_spec: VisionInputSpec,
    vocabulary: ClassVocabulary,
) -> None:
    """Verify an adapted classification sample satisfies ``input_spec`` and ``vocabulary``."""
    if not isinstance(sample, AdaptedClassificationSample):
        raise UVMConfigError(
            f"Expected AdaptedClassificationSample, got {type(sample).__name__}."
        )
    if not isinstance(input_spec, VisionInputSpec):
        raise UVMConfigError(f"Expected VisionInputSpec, got {type(input_spec).__name__}.")
    if not isinstance(vocabulary, ClassVocabulary):
        raise UVMConfigError(f"Expected ClassVocabulary, got {type(vocabulary).__name__}.")
    batch = sample.image.to_batch()
    # Align single-sample batch layout check explicitly against input_spec
    input_spec.validate_batch(batch)
    if sample.label >= vocabulary.num_classes:
        raise UVMDataValidationError(
            f"AdaptedClassificationSample label {sample.label} exceeds "
            f"ClassVocabulary num_classes={vocabulary.num_classes}."
        )


def validate_detection_adapter_sample(
    sample: AdaptedDetectionSample,
    *,
    input_spec: VisionInputSpec,
    vocabulary: ClassVocabulary,
) -> None:
    """Verify an adapted detection sample satisfies ``input_spec`` and ``vocabulary``."""
    if not isinstance(sample, AdaptedDetectionSample):
        raise UVMConfigError(
            f"Expected AdaptedDetectionSample, got {type(sample).__name__}."
        )
    if not isinstance(input_spec, VisionInputSpec):
        raise UVMConfigError(f"Expected VisionInputSpec, got {type(input_spec).__name__}.")
    if not isinstance(vocabulary, ClassVocabulary):
        raise UVMConfigError(f"Expected ClassVocabulary, got {type(vocabulary).__name__}.")
    input_spec.validate_batch(sample.image.to_batch())
    sample.annotation.validate_against_vocabulary(vocabulary)


@dataclass(frozen=True)
class SegmentationMask:
    """Validated 2D pixel-level semantic segmentation mask ``(H, W)`` in ``int64``."""

    tensor: torch.Tensor
    num_classes: int
    ignore_index: int = 255

    def __post_init__(self) -> None:
        if not isinstance(self.tensor, torch.Tensor):
            raise UVMConfigError(
                f"SegmentationMask.tensor must be torch.Tensor, got {type(self.tensor).__name__}."
            )
        if self.tensor.is_floating_point() or self.tensor.dtype == torch.bool:
            raise UVMDataValidationError(
                f"SegmentationMask.tensor must have integer dtype, got {self.tensor.dtype}."
            )
        if self.tensor.ndim != 2 or self.tensor.shape[0] < 1 or self.tensor.shape[1] < 1:
            raise UVMShapeError(
                f"SegmentationMask.tensor must be non-empty 2D (H, W), "
                f"got {tuple(self.tensor.shape)}."
            )
        k = validate_positive_int(self.num_classes, "SegmentationMask.num_classes")
        if k < 2:
            raise UVMConfigError(f"SegmentationMask.num_classes must be >= 2, got {k}.")
        if isinstance(self.ignore_index, bool) or not isinstance(self.ignore_index, int):
            raise UVMConfigError(
                f"SegmentationMask.ignore_index must be an int, got {self.ignore_index!r}."
            )
        if 0 <= self.ignore_index < k:
            raise UVMConfigError(
                f"SegmentationMask.ignore_index={self.ignore_index} cannot overlap [0, {k})."
            )
        mask_i64 = (
            self.tensor.to(dtype=torch.int64) if self.tensor.dtype != torch.int64 else self.tensor
        )
        valid_px = mask_i64 != self.ignore_index
        if bool(valid_px.any().item()):
            vals = mask_i64[valid_px]
            min_v = int(vals.min().item())
            max_v = int(vals.max().item())
            if min_v < 0 or max_v >= k:
                raise UVMDataValidationError(
                    f"SegmentationMask pixel values outside [0, {k}) "
                    f"(excluding ignore_index={self.ignore_index}): [{min_v}, {max_v}]."
                )
        object.__setattr__(self, "tensor", mask_i64)
        object.__setattr__(self, "num_classes", k)

    @property
    def spatial_size(self) -> tuple[int, int]:
        return (int(self.tensor.shape[0]), int(self.tensor.shape[1]))

    @property
    def device(self) -> torch.device:
        return self.tensor.device

    def validate(self) -> None:
        self.__post_init__()


@dataclass(frozen=True)
class AdaptedSegmentationSample:
    """Validated single-image semantic segmentation sample returned by dataset adapters."""

    image: VisionImage
    mask: SegmentationMask

    def __post_init__(self) -> None:
        if not isinstance(self.image, VisionImage):
            raise UVMConfigError(
                "AdaptedSegmentationSample.image must be VisionImage, "
                f"got {type(self.image).__name__}."
            )
        if not isinstance(self.mask, SegmentationMask):
            raise UVMConfigError(
                "AdaptedSegmentationSample.mask must be SegmentationMask, "
                f"got {type(self.mask).__name__}."
            )
        self.image.validate()
        self.mask.validate()
        if self.image.spatial_size != self.mask.spatial_size:
            raise UVMShapeError(
                f"AdaptedSegmentationSample image spatial_size={self.image.spatial_size} "
                f"mismatches mask.spatial_size={self.mask.spatial_size}."
            )
        if not devices_match(self.image.device, self.mask.device):
            ensure_same_device(self.image.tensor, self.mask.tensor)


@dataclass(frozen=True)
class AdaptedRegressionSample:
    """Validated single-image continuous regression sample returned by dataset adapters."""

    image: VisionImage
    targets: torch.Tensor
    valid_mask: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.image, VisionImage):
            raise UVMConfigError(
                "AdaptedRegressionSample.image must be VisionImage, "
                f"got {type(self.image).__name__}."
            )
        self.image.validate()
        if not isinstance(self.targets, torch.Tensor) or not self.targets.is_floating_point():
            raise UVMDataValidationError(
                "AdaptedRegressionSample.targets must be a floating-point torch.Tensor."
            )
        if self.targets.ndim != 1 or self.targets.shape[0] < 1:
            raise UVMShapeError(
                f"AdaptedRegressionSample.targets must be non-empty 1D (D,), "
                f"got {tuple(self.targets.shape)}."
            )
        if self.valid_mask is not None:
            if (
                not isinstance(self.valid_mask, torch.Tensor)
                or self.valid_mask.dtype != torch.bool
            ):
                raise UVMDataValidationError(
                    "AdaptedRegressionSample.valid_mask must be a bool torch.Tensor or None."
                )
            if self.valid_mask.shape != self.targets.shape:
                raise UVMShapeError(
                    f"AdaptedRegressionSample.valid_mask shape {tuple(self.valid_mask.shape)} "
                    f"mismatches targets {tuple(self.targets.shape)}."
                )
            if not devices_match(self.targets.device, self.valid_mask.device):
                ensure_same_device(self.targets, self.valid_mask)
            if bool(self.valid_mask.any().item()):
                assert_finite(self.targets[self.valid_mask], name="regression_targets")
            safe_targets = torch.where(self.valid_mask, self.targets, 0.0)
            object.__setattr__(self, "targets", safe_targets)
        else:
            assert_finite(self.targets, name="regression_targets")

    @property
    def target_dim(self) -> int:
        return int(self.targets.shape[0])


@dataclass(frozen=True)
class AdaptedCountingSample:
    """Validated single-image direct object-counting sample returned by dataset adapters."""

    image: VisionImage
    count: float

    def __post_init__(self) -> None:
        if not isinstance(self.image, VisionImage):
            raise UVMConfigError(
                "AdaptedCountingSample.image must be VisionImage, "
                f"got {type(self.image).__name__}."
            )
        self.image.validate()
        if isinstance(self.count, bool) or not isinstance(self.count, (int, float)):
            raise UVMDataValidationError(
                f"AdaptedCountingSample.count must be numeric (not bool), got {self.count!r}."
            )
        c_val = float(self.count)
        if not math.isfinite(c_val) or c_val < 0.0:
            raise UVMDataValidationError(
                f"AdaptedCountingSample.count must be finite and >= 0, got {self.count!r}."
            )
        object.__setattr__(self, "count", c_val)


@runtime_checkable
class SegmentationDatasetAdapterProtocol(VisionDatasetAdapterProtocol, Protocol):
    """Extension contract for semantic segmentation dataset adapters."""

    @property
    def ignore_index(self) -> int: ...

    def get_sample(self, index: int) -> AdaptedSegmentationSample: ...


@runtime_checkable
class RegressionDatasetAdapterProtocol(Protocol):
    """Structural contract for continuous regression dataset adapters."""

    @property
    def adapter_name(self) -> str: ...

    @property
    def input_spec(self) -> VisionInputSpec: ...

    @property
    def vocabulary(self) -> ClassVocabulary | None: ...

    @property
    def target_names(self) -> tuple[str, ...]: ...

    @property
    def units(self) -> Mapping[str, str]: ...

    def __len__(self) -> int: ...

    def get_sample(self, index: int) -> AdaptedRegressionSample: ...


@runtime_checkable
class CountingDatasetAdapterProtocol(Protocol):
    """Structural contract for direct object-counting dataset adapters."""

    @property
    def adapter_name(self) -> str: ...

    @property
    def input_spec(self) -> VisionInputSpec: ...

    @property
    def vocabulary(self) -> ClassVocabulary | None: ...

    @property
    def unit(self) -> str: ...

    def __len__(self) -> int: ...

    def get_sample(self, index: int) -> AdaptedCountingSample: ...


def validate_segmentation_adapter_sample(
    sample: AdaptedSegmentationSample,
    *,
    input_spec: VisionInputSpec,
    vocabulary: ClassVocabulary,
) -> None:
    """Verify an adapted segmentation sample satisfies ``input_spec`` and ``vocabulary``."""
    if not isinstance(sample, AdaptedSegmentationSample):
        raise UVMConfigError(
            f"Expected AdaptedSegmentationSample, got {type(sample).__name__}."
        )
    if not isinstance(input_spec, VisionInputSpec):
        raise UVMConfigError(f"Expected VisionInputSpec, got {type(input_spec).__name__}.")
    if not isinstance(vocabulary, ClassVocabulary):
        raise UVMConfigError(f"Expected ClassVocabulary, got {type(vocabulary).__name__}.")
    input_spec.validate_batch(sample.image.to_batch())
    if sample.mask.num_classes != vocabulary.num_classes:
        raise UVMDataValidationError(
            f"AdaptedSegmentationSample mask num_classes={sample.mask.num_classes} "
            f"mismatches ClassVocabulary num_classes={vocabulary.num_classes}."
        )


def validate_regression_adapter_sample(
    sample: AdaptedRegressionSample,
    *,
    input_spec: VisionInputSpec,
    expected_target_dim: int,
) -> None:
    """Verify an adapted regression sample satisfies ``input_spec`` and ``expected_target_dim``."""
    if not isinstance(sample, AdaptedRegressionSample):
        raise UVMConfigError(f"Expected AdaptedRegressionSample, got {type(sample).__name__}.")
    if not isinstance(input_spec, VisionInputSpec):
        raise UVMConfigError(f"Expected VisionInputSpec, got {type(input_spec).__name__}.")
    dim = validate_positive_int(expected_target_dim, "expected_target_dim")
    input_spec.validate_batch(sample.image.to_batch())
    if sample.target_dim != dim:
        raise UVMShapeError(
            f"AdaptedRegressionSample target_dim={sample.target_dim} mismatches expected {dim}."
        )


def validate_counting_adapter_sample(
    sample: AdaptedCountingSample,
    *,
    input_spec: VisionInputSpec,
) -> None:
    """Verify an adapted counting sample satisfies ``input_spec``."""
    if not isinstance(sample, AdaptedCountingSample):
        raise UVMConfigError(f"Expected AdaptedCountingSample, got {type(sample).__name__}.")
    if not isinstance(input_spec, VisionInputSpec):
        raise UVMConfigError(f"Expected VisionInputSpec, got {type(input_spec).__name__}.")
    input_spec.validate_batch(sample.image.to_batch())
