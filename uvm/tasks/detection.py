"""Independent object-detection task contracts compatible with UVM Core & IMI."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch

from uvm.core.device import devices_match, ensure_same_device, resolve_device
from uvm.core.exceptions import UVMConfigError, UVMDataValidationError, UVMShapeError
from uvm.core.schema import ClassVocabulary, OutputSchema
from uvm.core.validation import assert_finite
from uvm.tasks.base import (
    VisionTaskProtocol,
    merge_vision_schema_metadata,
    validate_vision_schema_header,
)
from uvm.vision.annotations import (
    BoundingBoxes,
    DetectionBatch,
    convert_box_format,
    validate_box_tensor,
)
from uvm.vision.core import (
    SUPPORTED_FLOAT_DTYPES,
    SUPPORTED_LABEL_DTYPES,
    BoxFormat,
    CoordinateSystem,
    VisionInputSpec,
    parse_box_format,
    parse_coordinate_system,
    validate_image_size,
    validate_strided_tensor,
)
from uvm.vision.inputs import VisionImageBatch

VISION_DETECTION_TASK_TYPE: str = "detection"
VISION_DETECTION_FIELDS: tuple[str, ...] = ("boxes", "scores", "labels")


@dataclass(frozen=True)
class VisionDetectionBatch:
    """Validated batch pairing a ``VisionImageBatch`` with ``DetectionBatch`` targets."""

    images: VisionImageBatch
    targets: DetectionBatch

    def _validate_state(self) -> None:
        if not isinstance(self.images, VisionImageBatch):
            raise UVMConfigError(
                f"VisionDetectionBatch.images must be VisionImageBatch, "
                f"got {type(self.images).__name__}."
            )
        if not isinstance(self.targets, DetectionBatch):
            raise UVMConfigError(
                f"VisionDetectionBatch.targets must be DetectionBatch, "
                f"got {type(self.targets).__name__}."
            )
        self.targets.validate_against_image_batch(self.images)

    def validate(self) -> None:
        """Re-verify image batch, bounding-box geometry, labels, and alignment."""
        self._validate_state()

    def __post_init__(self) -> None:
        self._validate_state()

    @property
    def batch_size(self) -> int:
        return self.images.batch_size

    @property
    def device(self) -> torch.device:
        return self.images.device

    def validate_against_vocabulary(self, vocabulary: ClassVocabulary) -> None:
        """Validate image alignment and every target annotation against ``vocabulary``."""
        self.validate()
        self.targets.validate_against_vocabulary(vocabulary)

    def to(self, device: str | torch.device | None) -> VisionDetectionBatch:
        """Transfer images and detection targets together onto canonical ``device``."""
        self.validate()
        target = resolve_device(device)
        if devices_match(self.device, target):
            return self
        return VisionDetectionBatch(
            images=self.images.to(target),
            targets=self.targets.to(target),
        )


def build_vision_detection_schema(
    vocabulary: ClassVocabulary,
    *,
    coordinate_system: CoordinateSystem | str = CoordinateSystem.ABSOLUTE,
    box_format: BoxFormat | str = BoxFormat.XYXY,
    input_spec: VisionInputSpec | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> OutputSchema:
    """Construct a hashed object-detection ``OutputSchema`` with explicit coordinate units."""
    if not isinstance(vocabulary, ClassVocabulary):
        raise UVMConfigError(
            f"vocabulary must be ClassVocabulary, got {type(vocabulary).__name__}."
        )
    parsed_coord = parse_coordinate_system(coordinate_system)
    parsed_fmt = parse_box_format(box_format)
    box_units = "pixels" if parsed_coord == CoordinateSystem.ABSOLUTE else "normalized"
    merged_meta = merge_vision_schema_metadata(
        metadata,
        input_spec=input_spec,
        extra={
            "box_format": parsed_fmt.value,
            "coordinate_system": parsed_coord.value,
        },
    )
    return OutputSchema(
        task_type=VISION_DETECTION_TASK_TYPE,
        output_kind="bounding_boxes",
        fields=VISION_DETECTION_FIELDS,
        vocabulary=vocabulary,
        units={"boxes": box_units},
        schema_version=1,
        metadata=merged_meta,
    )


def validate_vision_detection_schema(schema: OutputSchema) -> None:
    """Verify an ``OutputSchema`` satisfies UVM vision object-detection requirements."""
    validate_vision_schema_header(
        schema,
        expected_task_type=VISION_DETECTION_TASK_TYPE,
        expected_output_kind="bounding_boxes",
        expected_fields=VISION_DETECTION_FIELDS,
        task_label="Vision detection",
    )
    box_units = schema.units.get("boxes")
    if box_units not in {"pixels", "normalized"}:
        raise UVMConfigError(
            f"Vision detection OutputSchema.units['boxes'] must be 'pixels' or 'normalized', "
            f"got {box_units!r}."
        )
    if "coordinate_system" not in schema.metadata:
        raise UVMConfigError(
            "Vision detection OutputSchema.metadata requires 'coordinate_system'."
        )
    meta_coord = parse_coordinate_system(schema.metadata["coordinate_system"])
    expected_units = "pixels" if meta_coord == CoordinateSystem.ABSOLUTE else "normalized"
    if box_units != expected_units:
        raise UVMConfigError(
            f"OutputSchema units['boxes']={box_units!r} conflicts with metadata "
            f"coordinate_system={meta_coord.value!r}."
        )
    if "box_format" not in schema.metadata:
        raise UVMConfigError("Vision detection OutputSchema.metadata requires 'box_format'.")
    parse_box_format(schema.metadata["box_format"])


def parse_detection_schema_box_contract(
    schema: OutputSchema,
) -> tuple[BoxFormat, CoordinateSystem]:
    """Validate detection ``schema`` and return its declared ``(box_format, coordinate_system)``."""
    validate_vision_detection_schema(schema)
    return (
        parse_box_format(schema.metadata["box_format"]),
        parse_coordinate_system(schema.metadata["coordinate_system"]),
    )


def _resolve_box_contract(
    *,
    output_schema: OutputSchema | None,
    box_format: BoxFormat | str | None,
    coordinate_system: CoordinateSystem | str | None,
) -> tuple[BoxFormat, CoordinateSystem]:
    schema_fmt: BoxFormat | None = None
    schema_coord: CoordinateSystem | None = None
    if output_schema is not None:
        schema_fmt, schema_coord = parse_detection_schema_box_contract(output_schema)
    arg_fmt = None if box_format is None else parse_box_format(box_format)
    arg_coord = None if coordinate_system is None else parse_coordinate_system(coordinate_system)

    if schema_fmt is not None and arg_fmt is not None and arg_fmt != schema_fmt:
        raise UVMConfigError(
            f"Declared box_format={arg_fmt.value!r} conflicts with OutputSchema "
            f"box_format={schema_fmt.value!r}."
        )
    if schema_coord is not None and arg_coord is not None and arg_coord != schema_coord:
        raise UVMConfigError(
            f"Declared coordinate_system={arg_coord.value!r} conflicts with OutputSchema "
            f"coordinate_system={schema_coord.value!r}."
        )

    resolved_fmt = arg_fmt if arg_fmt is not None else schema_fmt
    resolved_coord = arg_coord if arg_coord is not None else schema_coord
    if resolved_fmt is None:
        raise UVMConfigError(
            "box_format (or detection output_schema) is required when validating raw box tensors."
        )
    if resolved_coord is None:
        raise UVMConfigError(
            "coordinate_system (or detection output_schema) is required when validating "
            "raw box tensors."
        )
    return resolved_fmt, resolved_coord


def canonicalize_detection_boxes(
    boxes: torch.Tensor,
    *,
    box_format: BoxFormat | str | None = None,
    coordinate_system: CoordinateSystem | str | None = None,
    output_schema: OutputSchema | None = None,
    image_size: tuple[int, int] | None = None,
    tolerance: float = 0.0,
) -> torch.Tensor:
    """Validate raw detection boxes in their declared contract and convert to canonical ``XYXY``."""
    resolved_fmt, resolved_coord = _resolve_box_contract(
        output_schema=output_schema,
        box_format=box_format,
        coordinate_system=coordinate_system,
    )
    validate_box_tensor(
        boxes,
        box_format=resolved_fmt,
        coordinate_system=resolved_coord,
        image_size=image_size,
        tolerance=tolerance,
        label="detection_boxes",
    )
    return convert_box_format(boxes, src_format=resolved_fmt, dst_format=BoxFormat.XYXY)


def format_detection_boxes(
    boxes: BoundingBoxes,
    *,
    output_schema: OutputSchema,
) -> torch.Tensor:
    """Convert canonical ``XYXY`` ``BoundingBoxes`` into the external ``output_schema`` format."""
    if not isinstance(boxes, BoundingBoxes):
        raise UVMConfigError(f"boxes must be BoundingBoxes, got {type(boxes).__name__}.")
    boxes.validate()
    target_fmt, target_coord = parse_detection_schema_box_contract(output_schema)
    if boxes.coordinate_system != target_coord:
        raise UVMConfigError(
            f"BoundingBoxes coordinate_system={boxes.coordinate_system.value!r} conflicts with "
            f"OutputSchema coordinate_system={target_coord.value!r}; convert coordinates "
            "explicitly before formatting."
        )
    return convert_box_format(boxes.boxes, src_format=BoxFormat.XYXY, dst_format=target_fmt)


def validate_detection_outputs(
    *,
    boxes: BoundingBoxes | torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    vocabulary: ClassVocabulary,
    output_schema: OutputSchema | None = None,
    box_format: BoxFormat | str | None = None,
    coordinate_system: CoordinateSystem | str | None = None,
    image_size: tuple[int, int] | None = None,
    tolerance: float = 0.0,
) -> None:
    """Validate detection prediction tensors against schema, box contract, and vocabulary."""
    if not isinstance(vocabulary, ClassVocabulary):
        raise UVMConfigError(
            f"vocabulary must be ClassVocabulary, got {type(vocabulary).__name__}."
        )
    schema_fmt: BoxFormat | None = None
    schema_coord: CoordinateSystem | None = None
    if output_schema is not None:
        schema_fmt, schema_coord = parse_detection_schema_box_contract(output_schema)
        if output_schema.vocabulary != vocabulary:
            raise UVMConfigError(
                "OutputSchema vocabulary conflicts with supplied detection vocabulary."
            )

    if isinstance(boxes, BoundingBoxes):
        boxes.validate()
        if box_format is not None and parse_box_format(box_format) != BoxFormat.XYXY:
            raise UVMConfigError(
                f"BoundingBoxes canonically uses box_format='xyxy', got "
                f"{parse_box_format(box_format).value!r}."
            )
        if schema_fmt is not None and schema_fmt != BoxFormat.XYXY:
            raise UVMConfigError(
                f"BoundingBoxes uses canonical 'xyxy' format, conflicting with OutputSchema "
                f"box_format={schema_fmt.value!r}."
            )
        if schema_coord is not None and boxes.coordinate_system != schema_coord:
            raise UVMConfigError(
                f"BoundingBoxes coordinate_system={boxes.coordinate_system.value!r} conflicts "
                f"with OutputSchema coordinate_system={schema_coord.value!r}."
            )
        if (
            coordinate_system is not None
            and parse_coordinate_system(coordinate_system) != boxes.coordinate_system
        ):
            raise UVMConfigError(
                f"Declared coordinate_system={parse_coordinate_system(coordinate_system).value!r} "
                f"conflicts with BoundingBoxes coordinate_system={boxes.coordinate_system.value!r}."
            )
        if image_size is not None and validate_image_size(image_size) != boxes.image_size:
            raise UVMShapeError(
                f"BoundingBoxes image_size={boxes.image_size} does not match expected "
                f"image_size={validate_image_size(image_size)}."
            )
        box_tensor = boxes.boxes
        num_det = boxes.num_boxes
    elif isinstance(boxes, torch.Tensor):
        resolved_fmt, resolved_coord = _resolve_box_contract(
            output_schema=output_schema,
            box_format=box_format,
            coordinate_system=coordinate_system,
        )
        validate_box_tensor(
            boxes,
            box_format=resolved_fmt,
            coordinate_system=resolved_coord,
            image_size=image_size,
            tolerance=tolerance,
            label="detection_boxes",
        )
        box_tensor = boxes
        num_det = int(boxes.shape[0])
    else:
        raise UVMConfigError(
            f"boxes must be BoundingBoxes or torch.Tensor, got {type(boxes).__name__}."
        )

    validate_strided_tensor(scores, label="detection_scores")
    validate_strided_tensor(labels, label="detection_labels")
    if scores.dtype not in SUPPORTED_FLOAT_DTYPES:
        raise UVMDataValidationError(
            f"detection_scores must be floating-point, got {scores.dtype}."
        )
    if scores.ndim != 1 or int(scores.shape[0]) != num_det:
        raise UVMShapeError(
            f"detection_scores must have 1D shape ({num_det},), got {tuple(scores.shape)}."
        )
    if labels.dtype == torch.bool or labels.dtype not in SUPPORTED_LABEL_DTYPES:
        raise UVMDataValidationError(
            f"detection_labels must use an integer dtype, got {labels.dtype}."
        )
    if labels.ndim != 1 or int(labels.shape[0]) != num_det:
        raise UVMShapeError(
            f"detection_labels must have 1D shape ({num_det},), got {tuple(labels.shape)}."
        )
    ensure_same_device(box_tensor, scores, labels)
    if num_det > 0:
        assert_finite(scores, name="detection_scores")
        with torch.no_grad():
            min_score = float(scores.min().item())
            max_score = float(scores.max().item())
            if min_score < 0.0 or max_score > 1.0:
                raise UVMDataValidationError(
                    f"detection_scores [{min_score:.6g}, {max_score:.6g}] "
                    "must lie within [0.0, 1.0]."
                )
            min_lbl = int(labels.min().item())
            max_lbl = int(labels.max().item())
            if min_lbl < 0 or max_lbl >= vocabulary.num_classes:
                raise UVMDataValidationError(
                    f"detection_labels range [{min_lbl}, {max_lbl}] invalid for "
                    f"num_classes={vocabulary.num_classes}."
                )


@runtime_checkable
class VisionDetectionTaskProtocol(VisionTaskProtocol, Protocol):
    """Minimum structural contract for future UVM object-detection tasks."""

    @property
    def box_format(self) -> BoxFormat:
        """Return the output bounding-box parameterization declared by this task."""

    @property
    def coordinate_system(self) -> CoordinateSystem:
        """Return the output bounding-box coordinate frame declared by this task."""

    def validate_predictions(
        self,
        *,
        boxes: BoundingBoxes | torch.Tensor,
        scores: torch.Tensor,
        labels: torch.Tensor,
        image_size: tuple[int, int] | None = None,
        tolerance: float = 0.0,
    ) -> None:
        """Validate decoded detection predictions against this task's authoritative contract.

        Concrete detection task implementations MUST invoke this method at the boundary
        where they produce or consume decoded predictions, delegating to
        ``validate_detection_outputs()`` using the task's authoritative ``output_schema``,
        ``vocabulary``, ``box_format``, ``coordinate_system``, and optional ``image_size``.
        """
        ...
