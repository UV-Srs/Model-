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

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from uvm.core.device import devices_match, ensure_same_device
from uvm.core.exceptions import UVMConfigError, UVMDataValidationError, UVMShapeError
from uvm.core.schema import ClassVocabulary, validate_non_negative_int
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
