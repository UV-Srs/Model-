"""Independent image classification task contracts compatible with UVM Core & IMI."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch

from uvm.core.device import devices_match, ensure_same_device, move_to_device, resolve_device
from uvm.core.exceptions import UVMConfigError, UVMDataValidationError, UVMShapeError
from uvm.core.module import UVMModule
from uvm.core.schema import ClassVocabulary, OutputSchema, validate_positive_int
from uvm.core.validation import assert_finite
from uvm.tasks.base import (
    VisionTaskProtocol,
    merge_vision_schema_metadata,
    validate_vision_schema_header,
)
from uvm.vision.core import (
    SUPPORTED_FLOAT_DTYPES,
    SUPPORTED_LABEL_DTYPES,
    VisionInputSpec,
    validate_strided_tensor,
)
from uvm.vision.inputs import VisionImageBatch

VISION_CLASSIFICATION_TASK_TYPE: str = "classification"


def _validate_cls_labels_tensor(
    labels: torch.Tensor,
    *,
    batch_size: int,
    expected_device: torch.device,
    num_classes: int | None,
) -> None:
    validate_strided_tensor(labels, label="VisionClassificationBatch.labels")
    if labels.dtype == torch.bool or labels.dtype not in SUPPORTED_LABEL_DTYPES:
        raise UVMDataValidationError(
            f"VisionClassificationBatch.labels must use an integer dtype, got {labels.dtype}."
        )
    if labels.ndim != 1 or int(labels.shape[0]) != batch_size:
        raise UVMShapeError(
            f"VisionClassificationBatch.labels must have 1D shape ({batch_size},), "
            f"got {tuple(labels.shape)}."
        )
    ensure_same_device(labels, torch.empty((), device=expected_device))
    min_lbl = int(labels.min().item())
    if min_lbl < 0:
        raise UVMDataValidationError(
            f"Classification labels must be non-negative (>= 0), got {min_lbl}."
        )
    if num_classes is not None:
        nc = validate_positive_int(num_classes, "VisionClassificationBatch.num_classes")
        max_lbl = int(labels.max().item())
        if max_lbl >= nc:
            raise UVMDataValidationError(
                f"Classification label {max_lbl} out of range for num_classes={nc}."
            )


@dataclass(frozen=True)
class VisionClassificationBatch:
    """Validated batch pairing a ``VisionImageBatch`` with 1D integer class targets."""

    images: VisionImageBatch
    labels: torch.Tensor
    num_classes: int | None = None

    def _validate_state(self) -> int | None:
        if not isinstance(self.images, VisionImageBatch):
            raise UVMConfigError(
                f"VisionClassificationBatch.images must be VisionImageBatch, "
                f"got {type(self.images).__name__}."
            )
        self.images.validate()
        nc = (
            validate_positive_int(self.num_classes, "VisionClassificationBatch.num_classes")
            if self.num_classes is not None
            else None
        )
        _validate_cls_labels_tensor(
            self.labels,
            batch_size=self.images.batch_size,
            expected_device=self.images.device,
            num_classes=nc,
        )
        return nc

    def validate(self) -> None:
        """Re-verify image batch and label tensor invariants (e.g., after mutations)."""
        self._validate_state()

    def __post_init__(self) -> None:
        nc = self._validate_state()
        cleaned = (
            self.labels.clone()
            if self.labels.dtype == torch.int64
            else self.labels.to(torch.int64)
        )
        object.__setattr__(self, "labels", cleaned)
        object.__setattr__(self, "num_classes", nc)

    @property
    def batch_size(self) -> int:
        return self.images.batch_size

    @property
    def device(self) -> torch.device:
        return self.images.device

    def validate_against_vocabulary(self, vocabulary: ClassVocabulary) -> None:
        """Ensure image batch, declared class count, and all labels match ``vocabulary``."""
        if not isinstance(vocabulary, ClassVocabulary):
            raise UVMConfigError(
                f"vocabulary must be ClassVocabulary, got {type(vocabulary).__name__}."
            )
        self.validate()
        if self.num_classes is not None and self.num_classes != vocabulary.num_classes:
            raise UVMDataValidationError(
                f"VisionClassificationBatch.num_classes={self.num_classes} is incompatible with "
                f"ClassVocabulary num_classes={vocabulary.num_classes}."
            )
        max_lbl = int(self.labels.max().item())
        if max_lbl >= vocabulary.num_classes:
            raise UVMDataValidationError(
                f"Classification label {max_lbl} exceeds ClassVocabulary "
                f"num_classes={vocabulary.num_classes}."
            )

    def to(self, device: str | torch.device | None) -> VisionClassificationBatch:
        """Transfer images and labels together onto canonical ``device``."""
        self.validate()
        target = resolve_device(device)
        if devices_match(self.device, target):
            return self
        return VisionClassificationBatch(
            images=self.images.to(target),
            labels=move_to_device(self.labels, target),
            num_classes=self.num_classes,
        )


def build_vision_classification_schema(
    vocabulary: ClassVocabulary,
    *,
    input_spec: VisionInputSpec | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> OutputSchema:
    """Construct a hashed classification ``OutputSchema`` compatible with legacy & vision tasks."""
    if not isinstance(vocabulary, ClassVocabulary):
        raise UVMConfigError(
            f"vocabulary must be ClassVocabulary, got {type(vocabulary).__name__}."
        )
    merged_meta = merge_vision_schema_metadata(metadata, input_spec=input_spec)
    return OutputSchema(
        task_type=VISION_CLASSIFICATION_TASK_TYPE,
        output_kind="categorical",
        fields=("logits",),
        vocabulary=vocabulary,
        units={},
        schema_version=1,
        metadata=merged_meta,
    )


def validate_vision_classification_schema(schema: OutputSchema) -> None:
    """Verify an ``OutputSchema`` satisfies UVM vision classification requirements."""
    validate_vision_schema_header(
        schema,
        expected_task_type=VISION_CLASSIFICATION_TASK_TYPE,
        expected_output_kind="categorical",
        expected_fields=("logits",),
        task_label="Vision classification",
    )
    if schema.units:
        raise UVMConfigError(
            f"Vision classification requires empty units, got {dict(schema.units)!r}."
        )


def validate_classification_logits(
    logits: torch.Tensor,
    *,
    expected_batch_size: int,
    expected_num_classes: int,
    expected_device: torch.device | None = None,
) -> torch.Tensor:
    """Validate classification logits shape ``(N, num_classes)``, dtype, finiteness, and device."""
    dev = validate_strided_tensor(logits, label="classification_logits")
    if logits.dtype not in SUPPORTED_FLOAT_DTYPES:
        raise UVMDataValidationError(
            f"classification_logits must be floating-point, got {logits.dtype}."
        )
    bs = validate_positive_int(expected_batch_size, "expected_batch_size")
    nc = validate_positive_int(expected_num_classes, "expected_num_classes")
    if logits.ndim != 2 or int(logits.shape[0]) != bs or int(logits.shape[1]) != nc:
        raise UVMShapeError(
            f"classification_logits shape {tuple(logits.shape)} incompatible with expected "
            f"({bs}, {nc})."
        )
    if expected_device is not None and not devices_match(dev, expected_device):
        ensure_same_device(logits, torch.empty((), device=expected_device))
    return assert_finite(logits, name="classification_logits")


@runtime_checkable
class VisionClassificationTaskProtocol(VisionTaskProtocol, Protocol):
    """Minimum structural contract for future UVM vision classification tasks."""

    def predict_logits(self, model: UVMModule, images: VisionImageBatch) -> torch.Tensor:
        """Run forward inference returning ``(N, num_classes)`` logits on ``images.device``."""
