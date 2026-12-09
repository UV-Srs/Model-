"""Vision Annotations: bounding-box math, detection annotations, and batch contracts.

Canonical Internal Convention:
    ``DetectionAnnotation`` records canonically store bounding boxes in
    ``BoxFormat.XYXY`` (``[x_min, y_min, x_max, y_max]``) and
    ``CoordinateSystem.ABSOLUTE`` (pixel coordinates on an ``(height, width)``
    canvas with ``0 <= x_min < x_max <= width`` and ``0 <= y_min < y_max <= height``).

    Intermediate geometric arithmetic executes in ``torch.float64`` working precision
    to prevent low-precision overflow or rounding drift, then casts back to the caller's
    original ``dtype`` while preserving device placement and active autograd graphs.

Public Interfaces:
    - ``convert_box_format``, ``normalize_boxes``, ``denormalize_boxes``
    - ``BoundingBoxes``
    - ``DetectionAnnotation``
    - ``DetectionBatch``

Dependencies:
    ``collections.abc``, ``dataclasses``, ``typing``, ``torch``,
    ``uvm.core.*``, ``uvm.vision.core``, ``uvm.vision.inputs``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from uvm.core.device import (
    devices_match,
    ensure_same_device,
    move_to_device,
    normalize_device,
    resolve_device,
)
from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMShapeError,
)
from uvm.core.schema import (
    ClassVocabulary,
    freeze_mapping,
    unfreeze_to_json,
    validate_finite_float,
    validate_positive_int,
)
from uvm.core.validation import assert_finite
from uvm.vision.core import (
    DTYPE_BY_NAME,
    SUPPORTED_FLOAT_DTYPES,
    SUPPORTED_LABEL_DTYPES,
    BoxFormat,
    CoordinateSystem,
    empty_metadata,
    parse_box_format,
    parse_coordinate_system,
    resolve_metadata_arg,
    validate_image_size,
    validate_strided_tensor,
)
from uvm.vision.inputs import VisionImageBatch


def _conversion_tolerance(dtype: torch.dtype) -> float:
    """Return justified IEEE-754 roundtrip tolerance for bounding-box arithmetic."""
    if dtype == torch.float64:
        return 1e-12
    if dtype == torch.float32:
        return 1e-6
    return 1e-3  # float16 / bfloat16


def _validate_raw_box_tensor(boxes: torch.Tensor, *, label: str = "boxes") -> torch.device:
    device = validate_strided_tensor(boxes, label=label)
    if boxes.ndim != 2 or int(boxes.shape[1]) != 4:
        raise UVMShapeError(f"{label} must have shape (M, 4), got {tuple(boxes.shape)}.")
    if boxes.dtype not in SUPPORTED_FLOAT_DTYPES:
        raise UVMDataValidationError(
            f"{label} must have a floating-point dtype "
            f"{[str(dt) for dt in SUPPORTED_FLOAT_DTYPES]}, got {boxes.dtype}."
        )
    if boxes.shape[0] > 0:
        assert_finite(boxes, name=label)
    return device


def _extract_xyxy_and_validate_extents(
    boxes: torch.Tensor,
    *,
    box_format: BoxFormat,
    label: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Promote to ``float64`` working precision, validate extents > 0, and return XYXY edges."""
    work = boxes if boxes.dtype == torch.float64 else boxes.to(torch.float64)
    c0, c1, c2, c3 = work.unbind(dim=-1)
    with torch.no_grad():
        if box_format == BoxFormat.XYXY:
            if not bool(torch.all(c2 > c0).item()) or not bool(torch.all(c3 > c1).item()):
                raise UVMDataValidationError(
                    f"{label} contains degenerate or inverted XYXY boxes "
                    "(requires x_max > x_min and y_max > y_min)."
                )
        else:
            if not bool(torch.all(c2 > 0.0).item()) or not bool(torch.all(c3 > 0.0).item()):
                raise UVMDataValidationError(
                    f"{label} contains non-positive width or height in "
                    f"{box_format.value.upper()} boxes."
                )

    if box_format == BoxFormat.XYXY:
        return c0, c1, c2, c3
    if box_format == BoxFormat.XYWH:
        return c0, c1, c0 + c2, c1 + c3
    half_w = 0.5 * c2
    half_h = 0.5 * c3
    return c0 - half_w, c1 - half_h, c0 + half_w, c1 + half_h


def _validate_box_geometry(
    boxes: torch.Tensor,
    *,
    image_size: tuple[int, int] | None,
    box_format: BoxFormat,
    coordinate_system: CoordinateSystem | None,
    tolerance: float,
    label: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Validate tolerance, box extents, and canvas/coordinate bounds without clamping."""
    tol = validate_finite_float(tolerance, "tolerance", min_value=0.0, strictly_greater=False)
    parsed_size = None if image_size is None else validate_image_size(image_size)
    if parsed_size is not None and coordinate_system is None:
        raise UVMConfigError("coordinate_system is required when image_size is specified.")
    if boxes.shape[0] == 0:
        return None
    x_min, y_min, x_max, y_max = _extract_xyxy_and_validate_extents(
        boxes, box_format=box_format, label=label
    )
    if coordinate_system is not None:
        if coordinate_system == CoordinateSystem.NORMALIZED:
            max_x = 1.0
            max_y = 1.0
            bounds_desc = "[0, 1.0] x [0, 1.0]"
            check_upper = True
        else:
            check_upper = parsed_size is not None
            if parsed_size is not None:
                h_img, w_img = parsed_size
                max_x = float(w_img)
                max_y = float(h_img)
                bounds_desc = f"[0, {max_x}] x [0, {max_y}]"
            else:
                max_x = float("inf")
                max_y = float("inf")
                bounds_desc = "[0, inf) x [0, inf)"
        with torch.no_grad():
            lower_ok = bool(torch.all(x_min >= -tol).item()) and bool(
                torch.all(y_min >= -tol).item()
            )
            upper_ok = True
            if check_upper:
                upper_ok = bool(torch.all(x_max <= max_x + tol).item()) and bool(
                    torch.all(y_max <= max_y + tol).item()
                )
            if not lower_ok or not upper_ok:
                raise UVMDataValidationError(
                    f"{label} ({box_format.value}, {coordinate_system.value}) contains boxes "
                    f"outside valid canvas bounds {bounds_desc} (tolerance={tol})."
                )
    return x_min, y_min, x_max, y_max


def validate_box_tensor(
    boxes: torch.Tensor,
    *,
    box_format: BoxFormat | str,
    coordinate_system: CoordinateSystem | str | None = None,
    image_size: tuple[int, int] | None = None,
    tolerance: float = 0.0,
    label: str = "boxes",
) -> None:
    """Validate raw ``(M, 4)`` box tensor finiteness, positive extents, and bounds."""
    _validate_raw_box_tensor(boxes, label=label)
    parsed_fmt = parse_box_format(box_format)
    parsed_coord = (
        None if coordinate_system is None else parse_coordinate_system(coordinate_system)
    )
    parsed_size = None if image_size is None else validate_image_size(image_size)
    _validate_box_geometry(
        boxes,
        image_size=parsed_size,
        box_format=parsed_fmt,
        coordinate_system=parsed_coord,
        tolerance=tolerance,
        label=label,
    )


def _apply_coordinate_scale(
    boxes: torch.Tensor,
    *,
    image_size: tuple[int, int],
    src_coords: CoordinateSystem,
) -> torch.Tensor:
    """Scale boxes in ``float64`` working precision and cast back to ``boxes.dtype``."""
    if boxes.shape[0] == 0:
        return boxes.clone()
    work = boxes if boxes.dtype == torch.float64 else boxes.to(torch.float64)
    h_img, w_img = image_size
    scale = torch.tensor(
        [float(w_img), float(h_img), float(w_img), float(h_img)],
        dtype=torch.float64,
        device=boxes.device,
    )
    scaled = work / scale if src_coords == CoordinateSystem.ABSOLUTE else work * scale
    return scaled if boxes.dtype == torch.float64 else scaled.to(boxes.dtype)


def _scale_boxes(
    boxes: torch.Tensor,
    *,
    image_size: tuple[int, int],
    box_format: BoxFormat | str,
    src_coords: CoordinateSystem,
    tolerance: float,
    label: str,
) -> torch.Tensor:
    _validate_raw_box_tensor(boxes, label=label)
    parsed_fmt = parse_box_format(box_format)
    parsed_size = validate_image_size(image_size)
    _validate_box_geometry(
        boxes,
        image_size=parsed_size,
        box_format=parsed_fmt,
        coordinate_system=src_coords,
        tolerance=tolerance,
        label=label,
    )
    return _apply_coordinate_scale(boxes, image_size=parsed_size, src_coords=src_coords)


def convert_box_format(
    boxes: torch.Tensor,
    *,
    src_format: BoxFormat | str,
    dst_format: BoxFormat | str,
) -> torch.Tensor:
    """Explicitly convert bounding boxes between ``xyxy``, ``xywh``, and ``cxcywh``."""
    _validate_raw_box_tensor(boxes, label="convert_box_format.boxes")
    src = parse_box_format(src_format)
    dst = parse_box_format(dst_format)
    edges = _validate_box_geometry(
        boxes,
        image_size=None,
        box_format=src,
        coordinate_system=None,
        tolerance=0.0,
        label="convert_box_format.boxes",
    )
    if src == dst or edges is None:
        return boxes.clone()

    x1, y1, x2, y2 = edges
    if dst == BoxFormat.XYXY:
        out = torch.stack((x1, y1, x2, y2), dim=-1)
    else:
        w = x2 - x1
        h = y2 - y1
        if dst == BoxFormat.XYWH:
            out = torch.stack((x1, y1, w, h), dim=-1)
        else:
            cx = x1 + 0.5 * w
            cy = y1 + 0.5 * h
            out = torch.stack((cx, cy, w, h), dim=-1)
    return out if boxes.dtype == torch.float64 else out.to(boxes.dtype)


def normalize_boxes(
    boxes: torch.Tensor,
    *,
    image_size: tuple[int, int],
    box_format: BoxFormat | str = BoxFormat.XYXY,
    tolerance: float = 0.0,
) -> torch.Tensor:
    """Explicitly normalize pixel-coordinate boxes ``(M, 4)`` into ``[0.0, 1.0]`` range."""
    return _scale_boxes(
        boxes,
        image_size=image_size,
        box_format=box_format,
        src_coords=CoordinateSystem.ABSOLUTE,
        tolerance=tolerance,
        label="normalize_boxes.boxes",
    )


def denormalize_boxes(
    boxes: torch.Tensor,
    *,
    image_size: tuple[int, int],
    box_format: BoxFormat | str = BoxFormat.XYXY,
    tolerance: float = 0.0,
) -> torch.Tensor:
    """Explicitly convert normalized ``[0.0, 1.0]`` boxes ``(M, 4)`` to pixel coordinates."""
    return _scale_boxes(
        boxes,
        image_size=image_size,
        box_format=box_format,
        src_coords=CoordinateSystem.NORMALIZED,
        tolerance=tolerance,
        label="denormalize_boxes.boxes",
    )


@dataclass(frozen=True)
class BoundingBoxes:
    """Validated bounding-box collection stored canonically in ``BoxFormat.XYXY``.

    Clones the input tensor at construction so caller mutations cannot bypass
    construction validation, and provides ``validate()`` (invoked automatically at
    public transformation and serialization boundaries) to catch subsequent in-place
    mutations to ``self.boxes``.
    """

    boxes: torch.Tensor
    image_size: tuple[int, int]
    coordinate_system: CoordinateSystem = CoordinateSystem.ABSOLUTE
    box_format: BoxFormat = BoxFormat.XYXY
    tolerance: float = field(default=0.0, repr=False, compare=False)

    def _validate_and_parse(self) -> tuple[tuple[int, int], CoordinateSystem]:
        _validate_raw_box_tensor(self.boxes, label="BoundingBoxes.boxes")
        parsed_size = validate_image_size(self.image_size)
        parsed_coord = parse_coordinate_system(self.coordinate_system)
        parsed_fmt = parse_box_format(self.box_format)
        if parsed_fmt != BoxFormat.XYXY:
            raise UVMConfigError(
                "BoundingBoxes stores canonical XYXY boxes; use BoundingBoxes.from_tensor(...) "
                f"for explicit conversion from {parsed_fmt.value!r}."
            )
        _validate_box_geometry(
            self.boxes,
            image_size=parsed_size,
            box_format=BoxFormat.XYXY,
            coordinate_system=parsed_coord,
            tolerance=self.tolerance,
            label="BoundingBoxes.boxes",
        )
        return parsed_size, parsed_coord

    def validate(self) -> None:
        """Re-verify shape, dtype, finiteness, positive extents, and canvas bounds."""
        self._validate_and_parse()

    def __post_init__(self) -> None:
        parsed_size, parsed_coord = self._validate_and_parse()
        object.__setattr__(self, "boxes", self.boxes.clone())
        object.__setattr__(self, "image_size", parsed_size)
        object.__setattr__(self, "coordinate_system", parsed_coord)
        object.__setattr__(self, "box_format", BoxFormat.XYXY)

    @classmethod
    def from_tensor(
        cls,
        boxes: torch.Tensor,
        *,
        image_size: tuple[int, int],
        box_format: BoxFormat | str = BoxFormat.XYXY,
        coordinate_system: CoordinateSystem | str = CoordinateSystem.ABSOLUTE,
        tolerance: float = 0.0,
    ) -> BoundingBoxes:
        """Validate boxes in ``box_format`` and convert explicitly into canonical ``XYXY``."""
        _validate_raw_box_tensor(boxes, label="BoundingBoxes.from_tensor.boxes")
        parsed_size = validate_image_size(image_size)
        parsed_fmt = parse_box_format(box_format)
        parsed_coord = parse_coordinate_system(coordinate_system)
        if parsed_fmt == BoxFormat.XYXY:
            return cls(
                boxes=boxes,
                image_size=parsed_size,
                coordinate_system=parsed_coord,
                box_format=BoxFormat.XYXY,
                tolerance=tolerance,
            )
        edges = _validate_box_geometry(
            boxes,
            image_size=parsed_size,
            box_format=parsed_fmt,
            coordinate_system=parsed_coord,
            tolerance=tolerance,
            label="BoundingBoxes.from_tensor.boxes",
        )
        if edges is None:
            xyxy = torch.zeros_like(boxes)
        else:
            stacked = torch.stack(edges, dim=-1)
            xyxy = stacked if boxes.dtype == torch.float64 else stacked.to(boxes.dtype)
        scale_tol = 1.0 if parsed_coord == CoordinateSystem.NORMALIZED else float(max(parsed_size))
        eff_tol = max(tolerance, _conversion_tolerance(boxes.dtype) * scale_tol)
        return cls(
            boxes=xyxy,
            image_size=parsed_size,
            coordinate_system=parsed_coord,
            box_format=BoxFormat.XYXY,
            tolerance=eff_tol,
        )

    @classmethod
    def empty(
        cls,
        *,
        image_size: tuple[int, int],
        coordinate_system: CoordinateSystem | str = CoordinateSystem.ABSOLUTE,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device | None = "cpu",
    ) -> BoundingBoxes:
        """Construct an empty ``(0, 4)`` ``BoundingBoxes`` container."""
        if dtype not in SUPPORTED_FLOAT_DTYPES:
            raise UVMConfigError(
                "BoundingBoxes dtype must be floating-point "
                f"{[str(d) for d in SUPPORTED_FLOAT_DTYPES]}, got {dtype}."
            )
        target_dev = resolve_device(device)
        return cls(
            boxes=torch.zeros((0, 4), dtype=dtype, device=target_dev),
            image_size=image_size,
            coordinate_system=parse_coordinate_system(coordinate_system),
        )

    @property
    def num_boxes(self) -> int:
        return int(self.boxes.shape[0])

    @property
    def is_empty(self) -> bool:
        return self.num_boxes == 0

    @property
    def height(self) -> int:
        return self.image_size[0]

    @property
    def width(self) -> int:
        return self.image_size[1]

    @property
    def dtype(self) -> torch.dtype:
        return self.boxes.dtype

    @property
    def device(self) -> torch.device:
        return normalize_device(self.boxes.device)

    @property
    def is_normalized(self) -> bool:
        return self.coordinate_system == CoordinateSystem.NORMALIZED

    @property
    def is_absolute(self) -> bool:
        return self.coordinate_system == CoordinateSystem.ABSOLUTE

    def __len__(self) -> int:
        return self.num_boxes

    def widths(self) -> torch.Tensor:
        """Return 1D tensor of box widths in the active ``coordinate_system``."""
        self.validate()
        return self.boxes[:, 2] - self.boxes[:, 0]

    def heights(self) -> torch.Tensor:
        """Return 1D tensor of box heights in the active ``coordinate_system``."""
        self.validate()
        return self.boxes[:, 3] - self.boxes[:, 1]

    def areas(self) -> torch.Tensor:
        """Return 1D tensor of box areas in the active ``coordinate_system``."""
        self.validate()
        return (self.boxes[:, 2] - self.boxes[:, 0]) * (self.boxes[:, 3] - self.boxes[:, 1])

    def to_normalized(self) -> BoundingBoxes:
        """Return an explicit ``CoordinateSystem.NORMALIZED`` copy."""
        self.validate()
        if self.is_normalized:
            return self
        norm_tensor = _apply_coordinate_scale(
            self.boxes, image_size=self.image_size, src_coords=CoordinateSystem.ABSOLUTE
        )
        conv_tol = max(
            self.tolerance / float(min(self.image_size)), _conversion_tolerance(self.dtype)
        )
        return BoundingBoxes(
            boxes=norm_tensor,
            image_size=self.image_size,
            coordinate_system=CoordinateSystem.NORMALIZED,
            tolerance=conv_tol,
        )

    def to_absolute(self) -> BoundingBoxes:
        """Return an explicit ``CoordinateSystem.ABSOLUTE`` copy."""
        self.validate()
        if self.is_absolute:
            return self
        abs_tensor = _apply_coordinate_scale(
            self.boxes, image_size=self.image_size, src_coords=CoordinateSystem.NORMALIZED
        )
        conv_tol = max(self.tolerance, _conversion_tolerance(self.dtype)) * max(self.image_size)
        return BoundingBoxes(
            boxes=abs_tensor,
            image_size=self.image_size,
            coordinate_system=CoordinateSystem.ABSOLUTE,
            tolerance=conv_tol,
        )

    def to_format(
        self,
        dst_format: BoxFormat | str,
        *,
        coordinate_system: CoordinateSystem | str | None = None,
    ) -> torch.Tensor:
        """Export boxes explicitly to ``dst_format`` and optional ``coordinate_system``."""
        self.validate()
        dst_fmt = parse_box_format(dst_format)
        target_coords = (
            self.coordinate_system
            if coordinate_system is None
            else parse_coordinate_system(coordinate_system)
        )
        if target_coords == self.coordinate_system:
            base = self
        elif target_coords == CoordinateSystem.NORMALIZED:
            base = self.to_normalized()
        else:
            base = self.to_absolute()
        return convert_box_format(base.boxes, src_format=BoxFormat.XYXY, dst_format=dst_fmt)

    def to(self, device: str | torch.device | None) -> BoundingBoxes:
        """Transfer bounding-box tensor cleanly onto canonical ``device``."""
        self.validate()
        target = resolve_device(device)
        if devices_match(self.device, target):
            return self
        return BoundingBoxes(
            boxes=move_to_device(self.boxes, target),
            image_size=self.image_size,
            coordinate_system=self.coordinate_system,
            tolerance=self.tolerance,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize canonical boxes and coordinate metadata to JSON-safe primitives."""
        self.validate()
        return {
            "boxes": [[float(x) for x in row] for row in self.boxes.detach().cpu().tolist()],
            "image_size": [self.height, self.width],
            "coordinate_system": self.coordinate_system.value,
            "box_format": self.box_format.value,
            "dtype": str(self.dtype),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        device: str | torch.device | None = "cpu",
    ) -> BoundingBoxes:
        """Deserialize and validate a ``BoundingBoxes`` mapping."""
        if not isinstance(data, Mapping):
            raise UVMConfigError(
                f"BoundingBoxes.from_dict expects a Mapping, got {type(data).__name__}."
            )
        allowed = {"boxes", "image_size", "coordinate_system", "box_format", "dtype"}
        unknown = set(data.keys()) - allowed
        if unknown:
            raise UVMConfigError(f"Unknown keys in BoundingBoxes payload: {sorted(unknown)!r}.")
        for req in ("boxes", "image_size", "coordinate_system"):
            if req not in data:
                raise UVMConfigError(f"BoundingBoxes payload missing required key {req!r}.")
        dtype_str = data.get("dtype", "torch.float32")
        if not isinstance(dtype_str, str) or dtype_str not in DTYPE_BY_NAME:
            raise UVMConfigError(f"Unsupported serialized BoundingBoxes dtype {dtype_str!r}.")
        raw_boxes = data["boxes"]
        if isinstance(raw_boxes, (str, bytes)) or not isinstance(raw_boxes, Sequence):
            raise UVMConfigError("BoundingBoxes payload 'boxes' must be a list of 4-float lists.")
        target_dev = resolve_device(device)
        if len(raw_boxes) == 0:
            tensor = torch.zeros((0, 4), dtype=DTYPE_BY_NAME[dtype_str], device=target_dev)
        else:
            tensor = torch.tensor(raw_boxes, dtype=DTYPE_BY_NAME[dtype_str], device=target_dev)
        return cls.from_tensor(
            tensor,
            image_size=tuple(data["image_size"]),
            box_format=data.get("box_format", BoxFormat.XYXY),
            coordinate_system=data["coordinate_system"],
        )


def _validate_labels_tensor(
    labels: torch.Tensor,
    *,
    num_objects: int,
    expected_device: torch.device,
    num_classes: int | None,
) -> None:
    validate_strided_tensor(labels, label="labels")
    if labels.dtype == torch.bool or labels.dtype not in SUPPORTED_LABEL_DTYPES:
        raise UVMDataValidationError(
            f"labels must use an integer dtype {[str(d) for d in SUPPORTED_LABEL_DTYPES]}, "
            f"got {labels.dtype}."
        )
    if labels.ndim != 1 or int(labels.shape[0]) != num_objects:
        raise UVMShapeError(
            f"labels must have 1D shape ({num_objects},) matching boxes, got {tuple(labels.shape)}."
        )
    ensure_same_device(labels, torch.empty((), device=expected_device))
    max_classes = (
        validate_positive_int(num_classes, "num_classes") if num_classes is not None else None
    )
    if num_objects > 0:
        min_lbl = int(labels.min().item())
        if min_lbl < 0:
            raise UVMDataValidationError(
                f"Detection labels must be non-negative (>= 0), got min label {min_lbl}."
            )
        if max_classes is not None:
            max_lbl = int(labels.max().item())
            if max_lbl >= max_classes:
                raise UVMDataValidationError(
                    f"Detection label {max_lbl} out of range for num_classes={max_classes}."
                )


def _validate_and_normalize_labels(
    labels: torch.Tensor,
    *,
    num_objects: int,
    expected_device: torch.device,
    num_classes: int | None,
) -> torch.Tensor:
    _validate_labels_tensor(
        labels,
        num_objects=num_objects,
        expected_device=expected_device,
        num_classes=num_classes,
    )
    return labels.clone() if labels.dtype == torch.int64 else labels.to(torch.int64)


@dataclass(frozen=True)
class DetectionAnnotation:
    """Canonical per-image object-detection ground truth (``XYXY`` + ``ABSOLUTE``)."""

    boxes: BoundingBoxes
    labels: torch.Tensor
    image_id: str | int | None = None
    num_classes: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=empty_metadata)

    def __post_init__(self) -> None:
        if not isinstance(self.boxes, BoundingBoxes):
            raise UVMConfigError(
                f"DetectionAnnotation.boxes must be BoundingBoxes, got {type(self.boxes).__name__}."
            )
        self.boxes.validate()
        if not self.boxes.is_absolute or self.boxes.box_format != BoxFormat.XYXY:
            raise UVMDataValidationError(
                "DetectionAnnotation requires canonical BoundingBoxes in (XYXY, ABSOLUTE); "
                f"got ({self.boxes.box_format.value}, {self.boxes.coordinate_system.value}). "
                "Call boxes.to_absolute() or DetectionAnnotation.from_tensors(...) explicitly."
            )
        if self.image_id is not None:
            if isinstance(self.image_id, bool) or not isinstance(self.image_id, (str, int)):
                raise UVMConfigError(
                    f"DetectionAnnotation.image_id must be str, int, or None, "
                    f"got {type(self.image_id).__name__}."
                )
            if isinstance(self.image_id, str) and not self.image_id.strip():
                raise UVMConfigError("DetectionAnnotation.image_id cannot be an empty string.")
        nc = (
            validate_positive_int(self.num_classes, "DetectionAnnotation.num_classes")
            if self.num_classes is not None
            else None
        )
        cleaned_labels = _validate_and_normalize_labels(
            self.labels,
            num_objects=self.boxes.num_boxes,
            expected_device=self.boxes.device,
            num_classes=nc,
        )
        frozen_meta = freeze_mapping(self.metadata, "DetectionAnnotation.metadata")
        object.__setattr__(self, "labels", cleaned_labels)
        object.__setattr__(self, "num_classes", nc)
        object.__setattr__(self, "metadata", frozen_meta)

    @classmethod
    def from_tensors(
        cls,
        boxes: torch.Tensor,
        labels: torch.Tensor,
        *,
        image_size: tuple[int, int],
        box_format: BoxFormat | str = BoxFormat.XYXY,
        coordinate_system: CoordinateSystem | str = CoordinateSystem.ABSOLUTE,
        image_id: str | int | None = None,
        num_classes: int | None = None,
        metadata: Mapping[str, Any] | None = None,
        tolerance: float = 0.0,
    ) -> DetectionAnnotation:
        """Build canonical ``DetectionAnnotation`` converting explicitly to ``XYXY/ABSOLUTE``."""
        bb = BoundingBoxes.from_tensor(
            boxes,
            image_size=image_size,
            box_format=box_format,
            coordinate_system=coordinate_system,
            tolerance=tolerance,
        )
        canonical_bb = bb if bb.is_absolute else bb.to_absolute()
        return cls(
            boxes=canonical_bb,
            labels=labels,
            image_id=image_id,
            num_classes=num_classes,
            metadata=resolve_metadata_arg(metadata),
        )

    @classmethod
    def empty(
        cls,
        *,
        image_size: tuple[int, int],
        dtype: torch.dtype = torch.float32,
        device: str | torch.device | None = "cpu",
        image_id: str | int | None = None,
        num_classes: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> DetectionAnnotation:
        """Create a validated empty-object detection annotation for a negative image."""
        target_dev = resolve_device(device)
        return cls(
            boxes=BoundingBoxes.empty(
                image_size=image_size,
                coordinate_system=CoordinateSystem.ABSOLUTE,
                dtype=dtype,
                device=target_dev,
            ),
            labels=torch.zeros((0,), dtype=torch.int64, device=target_dev),
            image_id=image_id,
            num_classes=num_classes,
            metadata=resolve_metadata_arg(metadata),
        )

    @property
    def image_size(self) -> tuple[int, int]:
        return self.boxes.image_size

    @property
    def height(self) -> int:
        return self.boxes.height

    @property
    def width(self) -> int:
        return self.boxes.width

    @property
    def num_objects(self) -> int:
        return self.boxes.num_boxes

    @property
    def is_empty(self) -> bool:
        return self.boxes.is_empty

    @property
    def dtype(self) -> torch.dtype:
        return self.boxes.dtype

    @property
    def device(self) -> torch.device:
        return self.boxes.device

    def __len__(self) -> int:
        return self.num_objects

    def validate(self) -> None:
        """Re-verify canonical ``BoundingBoxes`` and label invariants."""
        self.boxes.validate()
        if not self.boxes.is_absolute or self.boxes.box_format != BoxFormat.XYXY:
            raise UVMDataValidationError(
                "DetectionAnnotation requires canonical BoundingBoxes in (XYXY, ABSOLUTE); "
                f"got ({self.boxes.box_format.value}, {self.boxes.coordinate_system.value})."
            )
        _validate_labels_tensor(
            self.labels,
            num_objects=self.boxes.num_boxes,
            expected_device=self.boxes.device,
            num_classes=self.num_classes,
        )

    def to_normalized_boxes(self) -> BoundingBoxes:
        """Return bounding boxes explicitly normalized to ``[0.0, 1.0]`` ``XYXY``."""
        self.validate()
        return self.boxes.to_normalized()

    def export_boxes(
        self,
        *,
        box_format: BoxFormat | str = BoxFormat.XYXY,
        coordinate_system: CoordinateSystem | str = CoordinateSystem.ABSOLUTE,
    ) -> torch.Tensor:
        """Export canonical boxes in explicit ``box_format`` and ``coordinate_system``."""
        self.validate()
        return self.boxes.to_format(box_format, coordinate_system=coordinate_system)

    def validate_against_vocabulary(self, vocabulary: ClassVocabulary) -> None:
        """Verify class count, box geometry, and every object label against ``vocabulary``."""
        if not isinstance(vocabulary, ClassVocabulary):
            raise UVMConfigError(
                f"vocabulary must be ClassVocabulary, got {type(vocabulary).__name__}."
            )
        self.validate()
        if self.num_classes is not None and self.num_classes != vocabulary.num_classes:
            raise UVMDataValidationError(
                f"DetectionAnnotation.num_classes={self.num_classes} is incompatible with "
                f"ClassVocabulary num_classes={vocabulary.num_classes}."
            )
        if not self.is_empty:
            max_lbl = int(self.labels.max().item())
            if max_lbl >= vocabulary.num_classes:
                raise UVMDataValidationError(
                    f"DetectionAnnotation label {max_lbl} exceeds ClassVocabulary "
                    f"num_classes={vocabulary.num_classes}."
                )

    def to(self, device: str | torch.device | None) -> DetectionAnnotation:
        """Transfer boxes and labels cleanly onto canonical ``device``."""
        self.validate()
        target = resolve_device(device)
        if devices_match(self.device, target):
            return self
        return DetectionAnnotation(
            boxes=self.boxes.to(target),
            labels=move_to_device(self.labels, target),
            image_id=self.image_id,
            num_classes=self.num_classes,
            metadata=self.metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize annotation record cleanly into JSON-safe primitives."""
        self.validate()
        return {
            "boxes": self.boxes.to_dict(),
            "labels": [int(v) for v in self.labels.detach().cpu().tolist()],
            "image_id": self.image_id,
            "num_classes": self.num_classes,
            "metadata": unfreeze_to_json(self.metadata, "DetectionAnnotation.metadata"),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        device: str | torch.device | None = "cpu",
    ) -> DetectionAnnotation:
        """Deserialize and validate a ``DetectionAnnotation`` mapping."""
        if not isinstance(data, Mapping):
            raise UVMConfigError(
                f"DetectionAnnotation.from_dict expects a Mapping, got {type(data).__name__}."
            )
        allowed = {"boxes", "labels", "image_id", "num_classes", "metadata"}
        unknown = set(data.keys()) - allowed
        if unknown:
            raise UVMConfigError(
                f"Unknown keys in DetectionAnnotation payload: {sorted(unknown)!r}."
            )
        if "boxes" not in data or "labels" not in data:
            raise UVMConfigError("DetectionAnnotation payload requires 'boxes' and 'labels'.")
        bb = BoundingBoxes.from_dict(data["boxes"], device=device)
        if not bb.is_absolute:
            bb = bb.to_absolute()
        raw_labels = data["labels"]
        if isinstance(raw_labels, (str, bytes)) or not isinstance(raw_labels, Sequence):
            raise UVMConfigError("DetectionAnnotation payload 'labels' must be a sequence of ints.")
        for idx, lbl in enumerate(raw_labels):
            if isinstance(lbl, bool) or not isinstance(lbl, int):
                raise UVMDataValidationError(
                    f"DetectionAnnotation payload labels[{idx}] must be int, got {lbl!r}."
                )
        labels_t = torch.tensor(list(raw_labels), dtype=torch.int64, device=bb.device)
        return cls(
            boxes=bb,
            labels=labels_t,
            image_id=data.get("image_id"),
            num_classes=data.get("num_classes"),
            metadata=resolve_metadata_arg(data.get("metadata")),
        )


@dataclass(frozen=True)
class DetectionBatch:
    """Validated per-batch sequence of ``DetectionAnnotation`` targets on one device."""

    annotations: tuple[DetectionAnnotation, ...]

    def __post_init__(self) -> None:
        if isinstance(self.annotations, (str, bytes)) or not isinstance(
            self.annotations, Sequence
        ):
            raise UVMConfigError(
                "DetectionBatch.annotations must be a non-empty sequence of "
                f"DetectionAnnotation, got {type(self.annotations).__name__}."
            )
        if len(self.annotations) == 0:
            raise UVMDataValidationError(
                "DetectionBatch.annotations must contain at least one annotation."
            )
        cleaned: list[DetectionAnnotation] = []
        first_dev: torch.device | None = None
        for idx, ann in enumerate(self.annotations):
            if not isinstance(ann, DetectionAnnotation):
                raise UVMConfigError(
                    f"DetectionBatch.annotations[{idx}] must be DetectionAnnotation, "
                    f"got {type(ann).__name__}."
                )
            ann.validate()
            if first_dev is None:
                first_dev = ann.device
            elif not devices_match(ann.device, first_dev):
                ensure_same_device(self.annotations[0].boxes.boxes, ann.boxes.boxes)
            cleaned.append(ann)
        object.__setattr__(self, "annotations", tuple(cleaned))

    @classmethod
    def from_annotations(cls, annotations: Sequence[DetectionAnnotation]) -> DetectionBatch:
        """Collate a non-empty sequence of ``DetectionAnnotation`` items into ``DetectionBatch``."""
        return cls(annotations=tuple(annotations))

    @property
    def batch_size(self) -> int:
        return len(self.annotations)

    @property
    def device(self) -> torch.device:
        return self.annotations[0].device

    @property
    def total_objects(self) -> int:
        return sum(ann.num_objects for ann in self.annotations)

    @property
    def num_objects_per_image(self) -> tuple[int, ...]:
        return tuple(ann.num_objects for ann in self.annotations)

    @property
    def image_sizes(self) -> tuple[tuple[int, int], ...]:
        return tuple(ann.image_size for ann in self.annotations)

    def __len__(self) -> int:
        return self.batch_size

    def validate_against_image_batch(self, image_batch: VisionImageBatch) -> None:
        """Verify batch size, per-image canvas dimensions, and canonical device alignment."""
        if not isinstance(image_batch, VisionImageBatch):
            raise UVMConfigError(
                f"Expected VisionImageBatch, got {type(image_batch).__name__}."
            )
        image_batch.validate()
        if self.batch_size != image_batch.batch_size:
            raise UVMShapeError(
                f"DetectionBatch size ({self.batch_size}) mismatches "
                f"VisionImageBatch.batch_size ({image_batch.batch_size})."
            )
        if not devices_match(self.device, image_batch.device):
            ensure_same_device(self.annotations[0].boxes.boxes, image_batch.tensor)
        for idx, ann in enumerate(self.annotations):
            ann.validate()
            if ann.image_size != image_batch.spatial_size:
                raise UVMShapeError(
                    f"Annotation {idx} image_size={ann.image_size} mismatches "
                    f"VisionImageBatch spatial_size={image_batch.spatial_size}."
                )

    def validate_against_vocabulary(self, vocabulary: ClassVocabulary) -> None:
        """Validate every annotation's class count and label indices against ``vocabulary``."""
        if not isinstance(vocabulary, ClassVocabulary):
            raise UVMConfigError(
                f"vocabulary must be ClassVocabulary, got {type(vocabulary).__name__}."
            )
        for ann in self.annotations:
            ann.validate_against_vocabulary(vocabulary)

    def to(self, device: str | torch.device | None) -> DetectionBatch:
        """Transfer every annotation cleanly onto canonical ``device``."""
        for ann in self.annotations:
            ann.validate()
        target = resolve_device(device)
        if devices_match(self.device, target):
            return self
        return DetectionBatch(annotations=tuple(ann.to(target) for ann in self.annotations))

    def to_dict(self) -> dict[str, Any]:
        """Serialize batch annotations cleanly into JSON-safe primitives."""
        return {"annotations": [ann.to_dict() for ann in self.annotations]}

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        device: str | torch.device | None = "cpu",
    ) -> DetectionBatch:
        """Deserialize and validate a ``DetectionBatch`` mapping."""
        if not isinstance(data, Mapping):
            raise UVMConfigError(
                f"DetectionBatch.from_dict expects a Mapping, got {type(data).__name__}."
            )
        allowed = {"annotations"}
        unknown = set(data.keys()) - allowed
        if unknown:
            raise UVMConfigError(f"Unknown keys in DetectionBatch payload: {sorted(unknown)!r}.")
        if "annotations" not in data:
            raise UVMConfigError("DetectionBatch payload missing required key 'annotations'.")
        raw_list = data["annotations"]
        if isinstance(raw_list, (str, bytes)) or not isinstance(raw_list, Sequence):
            raise UVMConfigError("DetectionBatch payload 'annotations' must be a sequence.")
        return cls(
            annotations=tuple(
                DetectionAnnotation.from_dict(item, device=device) for item in raw_list
            )
        )
