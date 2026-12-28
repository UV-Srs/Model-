"""Independent object-detection task contracts compatible with UVM Core & IMI."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import torch

from uvm.core.contracts import TaskEvalResult, TaskStepResult
from uvm.core.device import (
    devices_match,
    ensure_module_device,
    ensure_same_device,
    resolve_device,
)
from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMDeviceError,
    UVMShapeError,
)
from uvm.core.module import UVMModule
from uvm.core.reproducibility import ScopedRNGContext
from uvm.core.schema import ClassVocabulary, OutputSchema, validate_positive_int
from uvm.core.specs import ModelSpec
from uvm.core.validation import assert_finite
from uvm.ops.fcos import assign_fcos_targets, decode_fcos_boxes, generate_grid_points
from uvm.ops.losses import (
    binary_cross_entropy_with_logits,
    giou_loss,
    sigmoid_focal_loss,
)
from uvm.ops.nms import non_max_suppression
from uvm.tasks.base import (
    VisionTaskProtocol,
    merge_vision_schema_metadata,
    validate_vision_schema_header,
)
from uvm.vision.annotations import (
    BoundingBoxes,
    DetectionAnnotation,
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
from uvm.vision.inputs import VisionImage, VisionImageBatch
from uvm.vision.metrics import (
    DetectionEvaluationConfig,
    DetectionMetrics,
    compute_detection_metrics,
)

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
    """Minimum structural contract for UVM object-detection tasks."""

    @property
    def num_classes(self) -> int:
        """Return the number of target classes declared by this task."""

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


DEFAULT_FCOS_STRIDE_RANGES: tuple[tuple[float, float], ...] = (
    (0.0, 64.0),
    (64.0, 128.0),
    (128.0, float("inf")),
)


@runtime_checkable
class FCOSRawOutputProtocol(Protocol):
    """Structural contract for anchor-free FCOS detector raw tensor outputs."""

    @property
    def cls_logits(self) -> torch.Tensor:
        """Per-point class logits of shape ``(N, A, num_classes)``."""

    @property
    def reg_preds(self) -> torch.Tensor:
        """Per-point non-negative ``(l, t, r, b)`` pixel distances ``(N, A, 4)``."""

    @property
    def ctr_logits(self) -> torch.Tensor:
        """Per-point centerness logits of shape ``(N, A)``."""

    @property
    def feature_shapes(self) -> Sequence[tuple[int, int]]:
        """Per-level ``(H_l, W_l)`` spatial dimensions in canonical level order."""

    @property
    def strides(self) -> Sequence[int | float]:
        """Per-level pixel strides matching ``feature_shapes``."""


@dataclass(frozen=True, slots=True)
class FCOSLossConfig:
    """Validated immutable configuration for FCOS target assignment and multi-task loss."""

    stride_ranges: tuple[tuple[float, float], ...] = DEFAULT_FCOS_STRIDE_RANGES
    center_sampling_radius: float | None = 1.5
    focal_alpha: float | None = 0.25
    focal_gamma: float = 2.0
    cls_loss_weight: float = 1.0
    reg_loss_weight: float = 1.0
    ctr_loss_weight: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.stride_ranges, (str, bytes)) or not isinstance(
            self.stride_ranges, Sequence
        ):
            raise UVMConfigError("FCOSLossConfig.stride_ranges must be a non-empty tuple.")
        if len(self.stride_ranges) == 0:
            raise UVMConfigError("FCOSLossConfig.stride_ranges cannot be empty.")
        cleaned_ranges: list[tuple[float, float]] = []
        for idx, pair in enumerate(self.stride_ranges):
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise UVMConfigError(f"stride_ranges[{idx}] must be a 2-tuple, got {pair!r}.")
            low, high = pair
            if (
                isinstance(low, bool)
                or isinstance(high, bool)
                or not isinstance(low, (int, float))
                or not isinstance(high, (int, float))
            ):
                raise UVMConfigError(
                    f"stride_ranges[{idx}] bounds must be numeric, got {pair!r}."
                )
            low_f, high_f = float(low), float(high)
            if not math.isfinite(low_f) or low_f < 0.0:
                raise UVMConfigError(
                    f"stride_ranges[{idx}] lower bound must be finite >= 0, got {low!r}."
                )
            if math.isnan(high_f) or high_f <= low_f:
                raise UVMConfigError(
                    f"stride_ranges[{idx}] requires upper > lower, got {pair!r}."
                )
            cleaned_ranges.append((low_f, high_f))

        if self.center_sampling_radius is not None:
            r = self.center_sampling_radius
            if isinstance(r, bool) or not isinstance(r, (int, float)):
                raise UVMConfigError(
                    f"center_sampling_radius must be None or finite float > 0, got {r!r}."
                )
            rf = float(r)
            if not math.isfinite(rf) or rf <= 0.0:
                raise UVMConfigError(
                    f"center_sampling_radius must be finite > 0, got {r!r}."
                )
            object.__setattr__(self, "center_sampling_radius", rf)

        if self.focal_alpha is not None:
            a = self.focal_alpha
            if isinstance(a, bool) or not isinstance(a, (int, float)):
                raise UVMConfigError(
                    f"focal_alpha must be None or finite float in [0, 1], got {a!r}."
                )
            af = float(a)
            if not math.isfinite(af) or af < 0.0 or af > 1.0:
                raise UVMConfigError(f"focal_alpha must be in [0, 1], got {a!r}.")
            object.__setattr__(self, "focal_alpha", af)

        if isinstance(self.focal_gamma, bool) or not isinstance(self.focal_gamma, (int, float)):
            raise UVMConfigError(
                f"focal_gamma must be finite float >= 0, got {self.focal_gamma!r}."
            )
        gf = float(self.focal_gamma)
        if not math.isfinite(gf) or gf < 0.0:
            raise UVMConfigError(f"focal_gamma must be finite >= 0, got {self.focal_gamma!r}.")

        for w_name, raw_w in (
            ("cls_loss_weight", self.cls_loss_weight),
            ("reg_loss_weight", self.reg_loss_weight),
            ("ctr_loss_weight", self.ctr_loss_weight),
        ):
            if isinstance(raw_w, bool) or not isinstance(raw_w, (int, float)):
                raise UVMConfigError(f"{w_name} must be finite float >= 0, got {raw_w!r}.")
            wf = float(raw_w)
            if not math.isfinite(wf) or wf < 0.0:
                raise UVMConfigError(f"{w_name} must be finite >= 0, got {raw_w!r}.")
            object.__setattr__(self, w_name, wf)

        object.__setattr__(self, "stride_ranges", tuple(cleaned_ranges))
        object.__setattr__(self, "focal_gamma", gf)


@dataclass(frozen=True, slots=True)
class FCOSInferenceConfig:
    """Validated immutable configuration for FCOS decoding, score calibration, and NMS."""

    score_threshold: float = 0.05
    iou_threshold: float = 0.5
    pre_nms_topk: int | None = 1000
    max_detections: int | None = 100
    centerness_score_mode: Literal["geometric_mean", "product"] = "geometric_mean"

    def __post_init__(self) -> None:
        if isinstance(self.score_threshold, bool) or not isinstance(
            self.score_threshold, (int, float)
        ):
            raise UVMConfigError(
                f"score_threshold must be finite in [0, 1], got {self.score_threshold!r}."
            )
        st = float(self.score_threshold)
        if not math.isfinite(st) or st < 0.0 or st > 1.0:
            raise UVMConfigError(
                f"score_threshold must be in [0, 1], got {self.score_threshold!r}."
            )

        if isinstance(self.iou_threshold, bool) or not isinstance(
            self.iou_threshold, (int, float)
        ):
            raise UVMConfigError(
                f"iou_threshold must be finite in [0, 1], got {self.iou_threshold!r}."
            )
        it = float(self.iou_threshold)
        if not math.isfinite(it) or it < 0.0 or it > 1.0:
            raise UVMConfigError(f"iou_threshold must be in [0, 1], got {self.iou_threshold!r}.")

        if self.pre_nms_topk is not None:
            validate_positive_int(self.pre_nms_topk, "FCOSInferenceConfig.pre_nms_topk")
        if self.max_detections is not None:
            validate_positive_int(self.max_detections, "FCOSInferenceConfig.max_detections")
        if self.centerness_score_mode not in {"geometric_mean", "product"}:
            raise UVMConfigError(
                "centerness_score_mode must be 'geometric_mean' or 'product', "
                f"got {self.centerness_score_mode!r}."
            )
        object.__setattr__(self, "score_threshold", st)
        object.__setattr__(self, "iou_threshold", it)


@dataclass(frozen=True, slots=True)
class VisionDetectionSamplePrediction:
    """Validated per-image detection prediction in canonical ``XYXY`` representation."""

    boxes: BoundingBoxes
    scores: torch.Tensor
    labels: torch.Tensor
    vocabulary: ClassVocabulary

    def __post_init__(self) -> None:
        if not isinstance(self.vocabulary, ClassVocabulary):
            raise UVMConfigError(
                f"vocabulary must be ClassVocabulary, got {type(self.vocabulary).__name__}."
            )
        validate_detection_outputs(
            boxes=self.boxes,
            scores=self.scores,
            labels=self.labels,
            vocabulary=self.vocabulary,
        )

    @property
    def num_detections(self) -> int:
        return self.boxes.num_boxes

    @property
    def image_size(self) -> tuple[int, int]:
        return self.boxes.image_size

    @property
    def device(self) -> torch.device:
        return self.boxes.device

    @property
    def predicted_names(self) -> tuple[str, ...]:
        """Return predicted class labels in detection score order."""
        return tuple(self.vocabulary.label_for(int(idx)) for idx in self.labels.tolist())

    def to_annotation(self) -> DetectionAnnotation:
        """Convert this prediction into an immutable ``DetectionAnnotation``."""
        canon_boxes = self.boxes if self.boxes.is_absolute else self.boxes.to_absolute()
        return DetectionAnnotation(
            boxes=canon_boxes,
            labels=self.labels,
            num_classes=self.vocabulary.num_classes,
        )

    def to_schema_boxes(self, output_schema: OutputSchema) -> torch.Tensor:
        """Format canonical ``XYXY`` boxes into ``output_schema``'s declared box format."""
        return format_detection_boxes(self.boxes, output_schema=output_schema)


@dataclass(frozen=True, slots=True)
class DetectionPrediction:
    """Validated batched object-detection predictions preserving per-image geometry."""

    predictions: tuple[VisionDetectionSamplePrediction, ...]
    box_format: BoxFormat
    coordinate_system: CoordinateSystem
    vocabulary: ClassVocabulary

    def __post_init__(self) -> None:
        if isinstance(self.predictions, (str, bytes)) or not isinstance(
            self.predictions, Sequence
        ):
            raise UVMConfigError("DetectionPrediction.predictions must be a non-empty sequence.")
        if len(self.predictions) == 0:
            raise UVMDataValidationError("DetectionPrediction.predictions cannot be empty.")
        if not isinstance(self.vocabulary, ClassVocabulary):
            raise UVMConfigError("DetectionPrediction.vocabulary must be ClassVocabulary.")
        fmt = parse_box_format(self.box_format)
        coord = parse_coordinate_system(self.coordinate_system)
        cleaned: list[VisionDetectionSamplePrediction] = []
        for idx, pred in enumerate(self.predictions):
            if not isinstance(pred, VisionDetectionSamplePrediction):
                raise UVMConfigError(
                    f"predictions[{idx}] must be VisionDetectionSamplePrediction, "
                    f"got {type(pred).__name__}."
                )
            if pred.vocabulary != self.vocabulary:
                raise UVMConfigError(
                    f"predictions[{idx}] vocabulary mismatches DetectionPrediction vocabulary."
                )
            if pred.boxes.coordinate_system != coord:
                raise UVMConfigError(
                    f"predictions[{idx}] coordinate_system={pred.boxes.coordinate_system.value!r} "
                    f"mismatches {coord.value!r}."
                )
            cleaned.append(pred)
        object.__setattr__(self, "predictions", tuple(cleaned))
        object.__setattr__(self, "box_format", fmt)
        object.__setattr__(self, "coordinate_system", coord)

    @property
    def batch_size(self) -> int:
        return len(self.predictions)

    def __len__(self) -> int:
        return len(self.predictions)

    def __getitem__(self, index: int) -> VisionDetectionSamplePrediction:
        return self.predictions[index]

    def to_formatted_tensors(
        self, output_schema: OutputSchema
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...]:
        """Return per-image ``(boxes, scores, labels)`` formatted for ``output_schema``."""
        return tuple(
            (pred.to_schema_boxes(output_schema), pred.scores, pred.labels)
            for pred in self.predictions
        )


def _extract_metadata_bool_flags(
    ann: DetectionAnnotation,
    *,
    key: str,
    device: torch.device,
) -> torch.Tensor:
    num_obj = ann.num_objects
    if key not in ann.metadata:
        return torch.zeros((num_obj,), dtype=torch.bool, device=device)
    raw = ann.metadata[key]
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) != num_obj:
        raise UVMDataValidationError(
            f"DetectionAnnotation.metadata[{key!r}] must have length {num_obj}."
        )
    vals: list[bool] = []
    for idx, item in enumerate(raw):
        if type(item) is not bool:
            raise UVMDataValidationError(
                f"DetectionAnnotation.metadata[{key!r}][{idx}] must be bool, got {item!r}."
            )
        vals.append(item)
    return torch.tensor(vals, dtype=torch.bool, device=device)


def _extract_detection_batch_fields(
    batch: Any,
) -> tuple[
    VisionImageBatch,
    DetectionBatch,
    tuple[tuple[int, int, int, int], ...] | None,
    tuple[torch.Tensor, ...],
    tuple[torch.Tensor, ...],
    tuple[torch.Tensor, ...],
]:
    if not hasattr(batch, "images") or not hasattr(batch, "targets"):
        raise UVMConfigError(
            "Detection batch must provide '.images' and '.targets' attributes, "
            f"got {type(batch).__name__}."
        )
    images = batch.images
    targets = batch.targets
    if not isinstance(images, VisionImageBatch):
        raise UVMConfigError(
            f"Detection batch .images must be VisionImageBatch, got {type(images).__name__}."
        )
    if not isinstance(targets, DetectionBatch):
        raise UVMConfigError(
            f"Detection batch .targets must be DetectionBatch, got {type(targets).__name__}."
        )
    validate_fn = getattr(batch, "validate", None)
    if callable(validate_fn):
        validate_fn()
    else:
        targets.validate_against_image_batch(images)

    b = images.batch_size
    h_c, w_c = images.spatial_size
    raw_regions = getattr(batch, "valid_regions", None)
    valid_regions: tuple[tuple[int, int, int, int], ...] | None = None
    if raw_regions is not None:
        if len(raw_regions) != b:
            raise UVMShapeError(
                f"valid_regions length ({len(raw_regions)}) mismatches batch_size ({b})."
            )
        checked_regions: list[tuple[int, int, int, int]] = []
        for idx, reg in enumerate(raw_regions):
            if len(reg) != 4 or any(isinstance(v, bool) or not isinstance(v, int) for v in reg):
                raise UVMConfigError(f"valid_regions[{idx}] must be 4 ints, got {reg!r}.")
            vx0, vy0, vx1, vy1 = reg
            if not (0 <= vx0 < vx1 <= w_c and 0 <= vy0 < vy1 <= h_c):
                raise UVMShapeError(
                    f"valid_regions[{idx}]={reg} out of canvas bounds {(h_c, w_c)}."
                )
            checked_regions.append((vx0, vy0, vx1, vy1))
        valid_regions = tuple(checked_regions)

    raw_diff = getattr(batch, "gt_is_difficult", None)
    raw_crowd = getattr(batch, "gt_is_crowd", None)
    raw_ignored = getattr(batch, "gt_is_ignored", None)
    if raw_diff is not None and raw_crowd is not None and raw_ignored is not None:
        gt_is_diff = tuple(raw_diff)
        gt_is_crowd = tuple(raw_crowd)
        gt_is_ignored = tuple(raw_ignored)
    else:
        diff_list: list[torch.Tensor] = []
        crowd_list: list[torch.Tensor] = []
        ign_list: list[torch.Tensor] = []
        for idx, ann in enumerate(targets.annotations):
            d_t = _extract_metadata_bool_flags(
                ann, key="is_difficult", device=images.device
            )
            c_t = _extract_metadata_bool_flags(ann, key="is_crowd", device=images.device)
            if bool(torch.any(d_t & c_t).item()):
                raise UVMDataValidationError(
                    f"Detection sample {idx} cannot mark the same object both difficult and crowd."
                )
            diff_list.append(d_t)
            crowd_list.append(c_t)
            ign_list.append(d_t | c_t)
        gt_is_diff = tuple(diff_list)
        gt_is_crowd = tuple(crowd_list)
        gt_is_ignored = tuple(ign_list)

    return images, targets, valid_regions, gt_is_diff, gt_is_crowd, gt_is_ignored


def _validate_fcos_raw_output(
    raw_out: Any,
    *,
    expected_batch_size: int,
    expected_num_classes: int,
    expected_num_levels: int,
    expected_device: torch.device,
    expected_dtype: torch.dtype,
) -> FCOSRawOutputProtocol:
    if not isinstance(raw_out, FCOSRawOutputProtocol):
        raise UVMConfigError(
            "FCOS detection model must return an object satisfying FCOSRawOutputProtocol "
            f"(cls_logits, reg_preds, ctr_logits, feature_shapes, strides), "
            f"got {type(raw_out).__name__}."
        )
    cls_logits = raw_out.cls_logits
    reg_preds = raw_out.reg_preds
    ctr_logits = raw_out.ctr_logits
    for name, t in (
        ("cls_logits", cls_logits),
        ("reg_preds", reg_preds),
        ("ctr_logits", ctr_logits),
    ):
        dev = validate_strided_tensor(t, label=f"FCOS output {name}")
        if t.dtype not in SUPPORTED_FLOAT_DTYPES:
            raise UVMDataValidationError(
                f"FCOS output {name} must be floating-point, got {t.dtype}."
            )
        if not devices_match(dev, expected_device):
            ensure_same_device(t, torch.empty((), device=expected_device))
        if t.dtype != expected_dtype:
            raise UVMConfigError(
                f"FCOS output {name} dtype ({t.dtype}) mismatches expected dtype "
                f"({expected_dtype})."
            )
        assert_finite(t, name=f"fcos.{name}")

    feat_shapes = raw_out.feature_shapes
    strides = raw_out.strides
    if len(feat_shapes) != expected_num_levels or len(strides) != expected_num_levels:
        raise UVMShapeError(
            f"FCOS output expected {expected_num_levels} feature levels, "
            f"got feature_shapes={len(feat_shapes)} and strides={len(strides)}."
        )
    expected_points = 0
    for lvl_idx, pair in enumerate(feat_shapes):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise UVMShapeError(
                f"FCOS feature_shapes[{lvl_idx}] must be (H, W) tuple, got {pair!r}."
            )
        h_l, w_l = pair
        if isinstance(h_l, bool) or isinstance(w_l, bool) or h_l < 1 or w_l < 1:
            raise UVMShapeError(
                f"FCOS feature_shapes[{lvl_idx}] must contain ints >= 1, got {pair!r}."
            )
        expected_points += int(h_l) * int(w_l)

    if cls_logits.shape != (expected_batch_size, expected_points, expected_num_classes):
        raise UVMShapeError(
            f"FCOS cls_logits shape {tuple(cls_logits.shape)} mismatches expected "
            f"{(expected_batch_size, expected_points, expected_num_classes)}."
        )
    if reg_preds.shape != (expected_batch_size, expected_points, 4):
        raise UVMShapeError(
            f"FCOS reg_preds shape {tuple(reg_preds.shape)} mismatches expected "
            f"{(expected_batch_size, expected_points, 4)}."
        )
    if ctr_logits.shape != (expected_batch_size, expected_points):
        raise UVMShapeError(
            f"FCOS ctr_logits shape {tuple(ctr_logits.shape)} mismatches expected "
            f"{(expected_batch_size, expected_points)}."
        )
    if bool(torch.any(reg_preds < 0.0).item()):
        raise UVMDataValidationError("FCOS reg_preds cannot contain negative values.")
    return raw_out


class VisionFCOSDetectionTask:
    """Concrete UVM Vision FCOS object-detection runtime compatible with Core & IMI."""

    task_name: str = VISION_DETECTION_TASK_TYPE

    def __init__(
        self,
        *,
        vocabulary: ClassVocabulary,
        input_spec: VisionInputSpec | None,
        requires_input_spec: bool = True,
        box_format: BoxFormat | str = BoxFormat.XYXY,
        coordinate_system: CoordinateSystem | str = CoordinateSystem.ABSOLUTE,
        output_schema: OutputSchema | None = None,
        loss_config: FCOSLossConfig | None = None,
        inference_config: FCOSInferenceConfig | None = None,
        evaluation_config: DetectionEvaluationConfig | None = None,
        rng_context: ScopedRNGContext | None = None,
    ) -> None:
        if not isinstance(vocabulary, ClassVocabulary):
            raise UVMConfigError(
                f"vocabulary must be ClassVocabulary, got {type(vocabulary).__name__}."
            )
        if input_spec is not None and not isinstance(input_spec, VisionInputSpec):
            raise UVMConfigError(
                f"input_spec must be VisionInputSpec or None, got {type(input_spec).__name__}."
            )
        if not isinstance(requires_input_spec, bool):
            raise UVMConfigError(
                f"requires_input_spec must be bool, got {type(requires_input_spec).__name__}."
            )
        if requires_input_spec and input_spec is None:
            raise UVMConfigError(
                "VisionFCOSDetectionTask requires an explicit VisionInputSpec when "
                "requires_input_spec=True."
            )

        parsed_fmt = parse_box_format(box_format)
        parsed_coord = parse_coordinate_system(coordinate_system)
        resolved_loss_cfg = FCOSLossConfig() if loss_config is None else loss_config
        resolved_inf_cfg = (
            FCOSInferenceConfig() if inference_config is None else inference_config
        )
        resolved_eval_cfg = (
            DetectionEvaluationConfig.coco_style()
            if evaluation_config is None
            else evaluation_config
        )
        if not isinstance(resolved_loss_cfg, FCOSLossConfig):
            raise UVMConfigError("loss_config must be FCOSLossConfig or None.")
        if not isinstance(resolved_inf_cfg, FCOSInferenceConfig):
            raise UVMConfigError("inference_config must be FCOSInferenceConfig or None.")
        if not isinstance(resolved_eval_cfg, DetectionEvaluationConfig):
            raise UVMConfigError("evaluation_config must be DetectionEvaluationConfig or None.")

        self._vocab = vocabulary
        self._input_spec = input_spec
        self._requires_input_spec = requires_input_spec
        self._box_format = parsed_fmt
        self._coordinate_system = parsed_coord
        self._loss_config = resolved_loss_cfg
        self._inference_config = resolved_inf_cfg
        self._evaluation_config = resolved_eval_cfg

        schema = (
            build_vision_detection_schema(
                vocabulary,
                coordinate_system=parsed_coord,
                box_format=parsed_fmt,
                input_spec=input_spec,
            )
            if output_schema is None
            else output_schema
        )
        self.validate_output_schema(schema)
        self._output_schema = schema
        self._rng_context: ScopedRNGContext | None = None
        if rng_context is not None:
            self.bind_rng_context(rng_context)

    @property
    def vocabulary(self) -> ClassVocabulary:
        return self._vocab

    @property
    def output_schema(self) -> OutputSchema:
        return self._output_schema

    @property
    def rng_context(self) -> ScopedRNGContext | None:
        return self._rng_context

    @property
    def input_spec(self) -> VisionInputSpec | None:
        return self._input_spec

    @property
    def requires_input_spec(self) -> bool:
        return self._requires_input_spec

    @property
    def num_classes(self) -> int:
        return self._vocab.num_classes

    @property
    def box_format(self) -> BoxFormat:
        return self._box_format

    @property
    def coordinate_system(self) -> CoordinateSystem:
        return self._coordinate_system

    @property
    def loss_config(self) -> FCOSLossConfig:
        return self._loss_config

    @property
    def inference_config(self) -> FCOSInferenceConfig:
        return self._inference_config

    @property
    def evaluation_config(self) -> DetectionEvaluationConfig:
        return self._evaluation_config

    def bind_rng_context(self, rng_context: ScopedRNGContext | None) -> None:
        if rng_context is not None and not isinstance(rng_context, ScopedRNGContext):
            raise UVMConfigError(
                f"rng_context must be ScopedRNGContext or None, got {type(rng_context).__name__}."
            )
        self._rng_context = rng_context

    def validate_output_schema(self, schema: OutputSchema) -> None:
        schema_fmt, schema_coord = parse_detection_schema_box_contract(schema)
        if schema.vocabulary != self._vocab:
            raise UVMConfigError("Task vocabulary mismatches OutputSchema vocabulary.")
        if schema_fmt != self._box_format:
            raise UVMConfigError(
                f"Task box_format={self._box_format.value!r} mismatches OutputSchema "
                f"box_format={schema_fmt.value!r}."
            )
        if schema_coord != self._coordinate_system:
            raise UVMConfigError(
                f"Task coordinate_system={self._coordinate_system.value!r} mismatches "
                f"OutputSchema coordinate_system={schema_coord.value!r}."
            )

    def validate_model_spec(self, model_spec: ModelSpec) -> None:
        from uvm.tasks.vision import validate_vision_task_model_spec

        validate_vision_task_model_spec(self, model_spec)
        if "num_classes" in model_spec.architecture_config:
            arch_nc = model_spec.architecture_config["num_classes"]
            if arch_nc != self._vocab.num_classes:
                raise UVMConfigError(
                    f"ModelSpec architecture_config['num_classes']={arch_nc!r} mismatches "
                    f"task num_classes={self._vocab.num_classes}."
                )

    def validate_input_batch(self, images: VisionImageBatch) -> None:
        if not isinstance(images, VisionImageBatch):
            raise UVMConfigError(
                f"Expected VisionImageBatch, got {type(images).__name__}."
            )
        images.validate()
        if self._input_spec is not None:
            self._input_spec.validate_batch(images)

    def validate_predictions(
        self,
        *,
        boxes: BoundingBoxes | torch.Tensor,
        scores: torch.Tensor,
        labels: torch.Tensor,
        image_size: tuple[int, int] | None = None,
        tolerance: float = 0.0,
    ) -> None:
        """Validate decoded detection predictions against this task's authoritative contract."""
        validate_detection_outputs(
            boxes=boxes,
            scores=scores,
            labels=labels,
            vocabulary=self._vocab,
            output_schema=self._output_schema,
            box_format=self._box_format,
            coordinate_system=self._coordinate_system,
            image_size=image_size,
            tolerance=tolerance,
        )

    def move_batch_to_device(self, batch: Any, device: torch.device) -> Any:
        _extract_detection_batch_fields(batch)
        target = resolve_device(device)
        to_fn = getattr(batch, "to", None)
        if callable(to_fn):
            moved = to_fn(target)
            _extract_detection_batch_fields(moved)
            return moved
        raise UVMConfigError(
            f"Detection batch {type(batch).__name__} must implement .to(device)."
        )

    def _forward_validated(
        self,
        model: UVMModule,
        images: VisionImageBatch,
    ) -> FCOSRawOutputProtocol:
        self.validate_input_batch(images)
        if not isinstance(model, UVMModule):
            raise UVMConfigError(f"Expected UVMModule, got {type(model).__name__}.")
        nchw = images.to_nchw()
        ref_param = next(model.parameters(), None)
        if ref_param is not None:
            if not devices_match(nchw.tensor.device, ref_param.device):
                raise UVMDeviceError(
                    f"Input tensor device ({nchw.tensor.device}) does not match model device "
                    f"({ref_param.device})."
                )
            if nchw.tensor.dtype != ref_param.dtype:
                raise UVMConfigError(
                    f"Input tensor dtype ({nchw.tensor.dtype}) does not match model dtype "
                    f"({ref_param.dtype})."
                )
        raw_out = model(nchw.tensor)
        return _validate_fcos_raw_output(
            raw_out,
            expected_batch_size=images.batch_size,
            expected_num_classes=self._vocab.num_classes,
            expected_num_levels=len(self._loss_config.stride_ranges),
            expected_device=nchw.device,
            expected_dtype=nchw.dtype,
        )

    def _compute_batch_loss(
        self,
        raw_out: FCOSRawOutputProtocol,
        targets: DetectionBatch,
        *,
        valid_regions: tuple[tuple[int, int, int, int], ...] | None,
        gt_is_ignored: tuple[torch.Tensor, ...],
        image_size: tuple[int, int],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        cls_logits = raw_out.cls_logits
        reg_preds = raw_out.reg_preds
        ctr_logits = raw_out.ctr_logits
        device = cls_logits.device
        batch_n = int(cls_logits.shape[0])

        points, point_strides = generate_grid_points(
            raw_out.feature_shapes,
            raw_out.strides,
            device=device,
            dtype=torch.float32,
        )

        cls_tgt_list: list[torch.Tensor] = []
        reg_tgt_list: list[torch.Tensor] = []
        ctr_tgt_list: list[torch.Tensor] = []
        pos_mask_list: list[torch.Tensor] = []
        cls_valid_list: list[torch.Tensor] = []

        for idx in range(batch_n):
            ann = targets.annotations[idx]
            gt_boxes = ann.boxes
            if gt_boxes.coordinate_system == CoordinateSystem.NORMALIZED:
                gt_boxes = gt_boxes.to_absolute()
            gt_boxes_px = gt_boxes.boxes.to(device=device, dtype=torch.float32)

            cls_t, reg_t, ctr_t, pos_m, ign_m, _ = assign_fcos_targets(
                points,
                point_strides,
                self._loss_config.stride_ranges,
                gt_boxes_px,
                ann.labels.to(device=device),
                num_classes=self._vocab.num_classes,
                gt_is_ignored=gt_is_ignored[idx].to(device=device),
                center_sampling_radius=self._loss_config.center_sampling_radius,
            )

            if valid_regions is not None:
                vx0, vy0, vx1, vy1 = valid_regions[idx]
                valid_pts = (
                    (points[:, 0] >= float(vx0))
                    & (points[:, 0] < float(vx1))
                    & (points[:, 1] >= float(vy0))
                    & (points[:, 1] < float(vy1))
                )
                pos_m = pos_m & valid_pts
                ign_m = ign_m | (~valid_pts)
                if bool(torch.any(~pos_m).item()):
                    cls_t = torch.where(pos_m.unsqueeze(-1), cls_t, torch.zeros_like(cls_t))
                    reg_t = torch.where(pos_m.unsqueeze(-1), reg_t, torch.zeros_like(reg_t))
                    ctr_t = torch.where(pos_m, ctr_t, torch.zeros_like(ctr_t))

            cls_tgt_list.append(cls_t)
            reg_tgt_list.append(reg_t)
            ctr_tgt_list.append(ctr_t)
            pos_mask_list.append(pos_m)
            cls_valid_list.append(~ign_m)

        cls_targets_b = torch.stack(cls_tgt_list, dim=0)
        reg_targets_b = torch.stack(reg_tgt_list, dim=0)
        ctr_targets_b = torch.stack(ctr_tgt_list, dim=0)
        pos_mask_b = torch.stack(pos_mask_list, dim=0)
        cls_valid_b = torch.stack(cls_valid_list, dim=0)

        total_pos = int(pos_mask_b.sum().item())
        normalizer = float(max(total_pos, 1))

        loss_cls = sigmoid_focal_loss(
            cls_logits,
            cls_targets_b.to(dtype=cls_logits.dtype),
            alpha=self._loss_config.focal_alpha,
            gamma=self._loss_config.focal_gamma,
            reduction="sum",
            valid_mask=cls_valid_b.unsqueeze(-1),
            normalizer=normalizer,
        )

        if total_pos > 0:
            points_b = points.unsqueeze(0).expand(batch_n, -1, -1)
            pts_pos = points_b[pos_mask_b]
            reg_pos = reg_preds[pos_mask_b].to(dtype=torch.float32)
            pred_boxes_pos = decode_fcos_boxes(pts_pos, reg_pos)
            tgt_boxes_pos = decode_fcos_boxes(pts_pos, reg_targets_b[pos_mask_b])
            loss_reg = giou_loss(pred_boxes_pos, tgt_boxes_pos, reduction="sum") / normalizer
            loss_ctr = (
                binary_cross_entropy_with_logits(
                    ctr_logits[pos_mask_b],
                    ctr_targets_b[pos_mask_b].to(dtype=ctr_logits.dtype),
                    reduction="sum",
                )
                / normalizer
            )
        else:
            loss_reg = (0.0 * reg_preds.sum()).to(dtype=loss_cls.dtype)
            loss_ctr = (0.0 * ctr_logits.sum()).to(dtype=loss_cls.dtype)

        total_loss = (
            self._loss_config.cls_loss_weight * loss_cls
            + self._loss_config.reg_loss_weight * loss_reg
            + self._loss_config.ctr_loss_weight * loss_ctr
        )
        assert_finite(total_loss, name="fcos_total_loss")
        _ = image_size
        metrics_map = {
            "loss_cls": float(loss_cls.detach().item()),
            "loss_reg": float(loss_reg.detach().item()),
            "loss_ctr": float(loss_ctr.detach().item()),
            "pos_count": float(total_pos),
        }
        return total_loss, metrics_map

    def _decode_raw_predictions(
        self,
        raw_out: FCOSRawOutputProtocol,
        *,
        image_size: tuple[int, int],
        valid_regions: tuple[tuple[int, int, int, int], ...] | None,
    ) -> DetectionPrediction:
        cls_logits = raw_out.cls_logits
        reg_preds = raw_out.reg_preds
        ctr_logits = raw_out.ctr_logits
        batch_n = int(cls_logits.shape[0])
        h_img, w_img = image_size
        device = cls_logits.device

        points, _ = generate_grid_points(
            raw_out.feature_shapes,
            raw_out.strides,
            device=device,
            dtype=torch.float32,
        )

        inf_cfg = self._inference_config
        sample_preds: list[VisionDetectionSamplePrediction] = []
        for idx in range(batch_n):
            cls_probs = torch.sigmoid(cls_logits[idx].to(dtype=torch.float32))
            ctr_probs = torch.sigmoid(ctr_logits[idx].to(dtype=torch.float32)).unsqueeze(-1)
            if inf_cfg.centerness_score_mode == "geometric_mean":
                scores_ac = torch.sqrt(torch.clamp(cls_probs * ctr_probs, min=0.0, max=1.0))
            else:
                scores_ac = torch.clamp(cls_probs * ctr_probs, min=0.0, max=1.0)

            decoded_px = decode_fcos_boxes(points, reg_preds[idx].to(dtype=torch.float32))
            if valid_regions is not None:
                vx0, vy0, vx1, vy1 = valid_regions[idx]
                xmin_b, ymin_b, xmax_b, ymax_b = (
                    float(vx0),
                    float(vy0),
                    float(vx1),
                    float(vy1),
                )
            else:
                xmin_b, ymin_b, xmax_b, ymax_b = 0.0, 0.0, float(w_img), float(h_img)

            keep_mask = scores_ac >= inf_cfg.score_threshold
            pair_indices = torch.nonzero(keep_mask, as_tuple=False)
            if pair_indices.shape[0] > 0:
                pt_idx = pair_indices[:, 0]
                cls_idx = pair_indices[:, 1].to(dtype=torch.int64)
                cand_boxes = decoded_px[pt_idx].clone()
                cand_boxes[:, 0] = torch.clamp(cand_boxes[:, 0], min=xmin_b, max=xmax_b)
                cand_boxes[:, 1] = torch.clamp(cand_boxes[:, 1], min=ymin_b, max=ymax_b)
                cand_boxes[:, 2] = torch.clamp(cand_boxes[:, 2], min=xmin_b, max=xmax_b)
                cand_boxes[:, 3] = torch.clamp(cand_boxes[:, 3], min=ymin_b, max=ymax_b)
                cand_scores = scores_ac[pt_idx, cls_idx]

                valid_ext = (cand_boxes[:, 2] > cand_boxes[:, 0]) & (
                    cand_boxes[:, 3] > cand_boxes[:, 1]
                )
                cand_boxes = cand_boxes[valid_ext]
                cand_scores = cand_scores[valid_ext]
                cand_labels = cls_idx[valid_ext]
            else:
                cand_boxes = torch.empty((0, 4), dtype=torch.float32, device=device)
                cand_scores = torch.empty((0,), dtype=torch.float32, device=device)
                cand_labels = torch.empty((0,), dtype=torch.int64, device=device)

            if cand_boxes.shape[0] > 0:
                kept = non_max_suppression(
                    cand_boxes,
                    cand_scores,
                    cand_labels,
                    iou_threshold=inf_cfg.iou_threshold,
                    score_threshold=0.0,
                    pre_nms_topk=inf_cfg.pre_nms_topk,
                    max_detections=inf_cfg.max_detections,
                    class_aware=True,
                )
                kept_boxes = cand_boxes[kept]
                kept_scores = cand_scores[kept]
                kept_labels = cand_labels[kept]
            else:
                kept_boxes = cand_boxes
                kept_scores = cand_scores
                kept_labels = cand_labels

            abs_bb = BoundingBoxes(
                kept_boxes,
                image_size=image_size,
                coordinate_system=CoordinateSystem.ABSOLUTE,
                tolerance=1e-5,
            )
            out_bb = (
                abs_bb.to_normalized()
                if self._coordinate_system == CoordinateSystem.NORMALIZED
                else abs_bb
            )
            schema_boxes: BoundingBoxes | torch.Tensor = (
                out_bb
                if self._box_format == BoxFormat.XYXY
                else format_detection_boxes(out_bb, output_schema=self._output_schema)
            )
            self.validate_predictions(
                boxes=schema_boxes,
                scores=kept_scores,
                labels=kept_labels,
                image_size=image_size,
                tolerance=1e-4,
            )
            sample_preds.append(
                VisionDetectionSamplePrediction(
                    boxes=out_bb,
                    scores=kept_scores,
                    labels=kept_labels,
                    vocabulary=self._vocab,
                )
            )

        return DetectionPrediction(
            predictions=tuple(sample_preds),
            box_format=self._box_format,
            coordinate_system=self._coordinate_system,
            vocabulary=self._vocab,
        )

    def predict(
        self,
        model: UVMModule,
        inputs: VisionImage | VisionImageBatch,
        *,
        valid_regions: Sequence[tuple[int, int, int, int]] | None = None,
    ) -> DetectionPrediction:
        """Run eval/no_grad FCOS inference on a ``VisionImage`` or ``VisionImageBatch``."""
        if isinstance(inputs, VisionImage):
            images = inputs.to_batch()
        elif isinstance(inputs, VisionImageBatch):
            images = inputs
        else:
            raise UVMConfigError(
                f"VisionFCOSDetectionTask.predict() expects VisionImage or VisionImageBatch, "
                f"got {type(inputs).__name__}."
            )
        if not isinstance(model, UVMModule):
            raise UVMConfigError(f"Expected UVMModule, got {type(model).__name__}.")

        checked_regions: tuple[tuple[int, int, int, int], ...] | None = None
        if valid_regions is not None:
            if len(valid_regions) != images.batch_size:
                raise UVMShapeError(
                    f"valid_regions length ({len(valid_regions)}) mismatches "
                    f"batch_size ({images.batch_size})."
                )
            h_c, w_c = images.spatial_size
            reg_list: list[tuple[int, int, int, int]] = []
            for idx, reg in enumerate(valid_regions):
                if len(reg) != 4 or any(isinstance(v, bool) or not isinstance(v, int) for v in reg):
                    raise UVMConfigError(f"valid_regions[{idx}] must be 4 ints, got {reg!r}.")
                vx0, vy0, vx1, vy1 = reg
                if not (0 <= vx0 < vx1 <= w_c and 0 <= vy0 < vy1 <= h_c):
                    raise UVMShapeError(
                        f"valid_regions[{idx}]={reg} out of canvas bounds {(h_c, w_c)}."
                    )
                reg_list.append((vx0, vy0, vx1, vy1))
            checked_regions = tuple(reg_list)

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                raw_out = self._forward_validated(model, images)
                return self._decode_raw_predictions(
                    raw_out,
                    image_size=images.spatial_size,
                    valid_regions=checked_regions,
                )
        finally:
            model.train(was_training)

    def train_step(self, model: UVMModule, batch: Any) -> TaskStepResult:
        """Run FCOS forward pass, target assignment, and multi-task loss calculation."""
        images, targets, valid_regions, _, _, gt_is_ignored = _extract_detection_batch_fields(
            batch
        )
        targets.validate_against_vocabulary(self._vocab)
        raw_out = self._forward_validated(model, images)
        total_loss, step_metrics = self._compute_batch_loss(
            raw_out,
            targets,
            valid_regions=valid_regions,
            gt_is_ignored=gt_is_ignored,
            image_size=images.spatial_size,
        )
        return TaskStepResult(
            loss=total_loss,
            batch_size=images.batch_size,
            primary_metric=None,
            metrics=step_metrics,
            loss_reduction="mean",
        )

    def evaluate(
        self,
        model: UVMModule,
        dataloader: Iterable[Any],
        device: torch.device,
    ) -> TaskEvalResult:
        """Evaluate ``model`` across ``dataloader`` and compute detection mAP & Mean IoU."""
        if not isinstance(model, UVMModule):
            raise UVMConfigError(f"Expected UVMModule, got {type(model).__name__}.")
        target_device = ensure_module_device(model, device)
        was_training = model.training
        model.eval()

        total_loss = 0.0
        total_images = 0
        pred_boxes_all: list[torch.Tensor] = []
        pred_scores_all: list[torch.Tensor] = []
        pred_labels_all: list[torch.Tensor] = []
        gt_boxes_all: list[torch.Tensor] = []
        gt_labels_all: list[torch.Tensor] = []
        gt_diff_all: list[torch.Tensor] = []
        gt_crowd_all: list[torch.Tensor] = []

        try:
            with torch.no_grad():
                for raw_batch in dataloader:
                    batch = self.move_batch_to_device(raw_batch, target_device)
                    images, targets, valid_regions, gt_diff, gt_crowd, gt_ign = (
                        _extract_detection_batch_fields(batch)
                    )
                    targets.validate_against_vocabulary(self._vocab)
                    raw_out = self._forward_validated(model, images)
                    batch_loss, _ = self._compute_batch_loss(
                        raw_out,
                        targets,
                        valid_regions=valid_regions,
                        gt_is_ignored=gt_ign,
                        image_size=images.spatial_size,
                    )
                    total_loss += float(batch_loss.item()) * images.batch_size
                    total_images += images.batch_size

                    decoded = self._decode_raw_predictions(
                        raw_out,
                        image_size=images.spatial_size,
                        valid_regions=valid_regions,
                    )
                    for idx in range(images.batch_size):
                        pred_item = decoded[idx]
                        p_bb = pred_item.boxes
                        if p_bb.coordinate_system == CoordinateSystem.NORMALIZED:
                            p_bb = p_bb.to_absolute()
                        pred_boxes_all.append(p_bb.boxes.to(dtype=torch.float32))
                        pred_scores_all.append(pred_item.scores.to(dtype=torch.float32))
                        pred_labels_all.append(pred_item.labels.to(dtype=torch.int64))

                        ann = targets.annotations[idx]
                        g_bb = ann.boxes
                        if g_bb.coordinate_system == CoordinateSystem.NORMALIZED:
                            g_bb = g_bb.to_absolute()
                        gt_boxes_all.append(g_bb.boxes.to(dtype=torch.float32))
                        gt_labels_all.append(ann.labels.to(dtype=torch.int64))
                        gt_diff_all.append(gt_diff[idx].to(device=target_device))
                        gt_crowd_all.append(gt_crowd[idx].to(device=target_device))
        finally:
            model.train(was_training)

        if total_images == 0:
            raise UVMDataValidationError(
                "Cannot evaluate VisionFCOSDetectionTask on 0 samples."
            )

        det_metrics: DetectionMetrics = compute_detection_metrics(
            pred_boxes_all,
            pred_scores_all,
            pred_labels_all,
            gt_boxes_all,
            gt_labels_all,
            num_classes=self._vocab.num_classes,
            config=self._evaluation_config,
            gt_is_difficult=gt_diff_all,
            gt_is_crowd=gt_crowd_all,
        )
        mean_loss = total_loss / float(total_images)
        eval_metrics: dict[str, float] = {
            "map": det_metrics.map,
            "mean_iou": det_metrics.mean_iou,
            "mean_iou_num_tp": float(det_metrics.mean_iou_num_tp),
        }
        if det_metrics.map_50 is not None:
            eval_metrics["map_50"] = det_metrics.map_50

        return TaskEvalResult(
            loss=mean_loss,
            primary_metric_name="map",
            primary_metric_value=det_metrics.map,
            metrics=eval_metrics,
            details=det_metrics,
        )
