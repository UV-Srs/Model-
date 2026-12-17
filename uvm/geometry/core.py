"""Core geometric primitives, physical units, and coordinate frames for UVM Geometry."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import torch

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError, UVMShapeError
from uvm.core.schema import validate_finite_float, validate_non_empty_str, validate_positive_int
from uvm.core.validation import assert_finite

PIXEL_CONVENTION: str = "corner_origin_pixel_center"

_UNIT_TO_METERS: dict[str, float] = {
    "mm": 1e-3,
    "cm": 1e-2,
    "m": 1.0,
    "inch": 0.0254,
}


class PhysicalUnit(StrEnum):
    """Supported physical length units (explicitly separate from pixel coordinates)."""

    MM = "mm"
    CM = "cm"
    M = "m"
    INCH = "inch"


class CoordinateSpace(StrEnum):
    """Explicit 2D coordinate space for geometric primitives."""

    IMAGE_PIXEL = "image_pixel"
    PHYSICAL_PLANE = "physical_plane"


def parse_physical_unit(value: PhysicalUnit | str) -> PhysicalUnit:
    """Parse and validate a ``PhysicalUnit`` enum or string."""
    if isinstance(value, PhysicalUnit):
        return value
    if not isinstance(value, str):
        raise UVMConfigError(
            f"PhysicalUnit must be PhysicalUnit or str, got {type(value).__name__}."
        )
    normalized = value.strip().lower()
    try:
        return PhysicalUnit(normalized)
    except ValueError as exc:
        raise UVMConfigError(
            f"Unsupported physical unit {value!r}; expected one of "
            f"{tuple(u.value for u in PhysicalUnit)}."
        ) from exc


def parse_coordinate_space(value: CoordinateSpace | str) -> CoordinateSpace:
    """Parse and validate a ``CoordinateSpace`` enum or string."""
    if isinstance(value, CoordinateSpace):
        return value
    if not isinstance(value, str):
        raise UVMConfigError(
            f"CoordinateSpace must be CoordinateSpace or str, got {type(value).__name__}."
        )
    normalized = value.strip().lower()
    try:
        return CoordinateSpace(normalized)
    except ValueError as exc:
        raise UVMConfigError(
            f"Unsupported coordinate space {value!r}; expected one of "
            f"{tuple(s.value for s in CoordinateSpace)}."
        ) from exc


def convert_physical_length(
    value: float,
    from_unit: PhysicalUnit | str,
    to_unit: PhysicalUnit | str,
) -> float:
    """Convert a finite scalar length/coordinate between two ``PhysicalUnit`` values."""
    fval = validate_finite_float(value, "length")
    src = parse_physical_unit(from_unit)
    dst = parse_physical_unit(to_unit)
    if src == dst:
        return fval
    meters = fval * _UNIT_TO_METERS[src.value]
    return meters / _UNIT_TO_METERS[dst.value]


def validate_image_size_hw(image_size_hw: Any, *, label: str = "image_size_hw") -> tuple[int, int]:
    """Validate an ``(H, W)`` image dimension pair of positive integers."""
    if isinstance(image_size_hw, (str, bytes)) or not isinstance(image_size_hw, (tuple, list)):
        raise UVMConfigError(f"{label} must be a (H, W) pair, got {type(image_size_hw).__name__}.")
    if len(image_size_hw) != 2:
        raise UVMConfigError(f"{label} must have length 2, got {len(image_size_hw)}.")
    h = validate_positive_int(image_size_hw[0], f"{label}[0]")
    w = validate_positive_int(image_size_hw[1], f"{label}[1]")
    return (h, w)


def pixel_index_to_center(row: int, col: int) -> tuple[float, float]:
    """Convert 0-based integer ``(row, col)`` index to ``IMAGE_PIXEL`` ``(x, y)`` center.

    Convention (``corner_origin_pixel_center``):
        Origin ``(0.0, 0.0)`` is the top-left corner of pixel ``[0, 0]``;
        pixel ``(row, col)`` spans ``[col, col + 1] x [row, row + 1]`` with center
        ``(col + 0.5, row + 0.5)``.
    """
    if isinstance(row, bool) or not isinstance(row, int):
        raise UVMConfigError(f"row must be an int, got {row!r}.")
    if isinstance(col, bool) or not isinstance(col, int):
        raise UVMConfigError(f"col must be an int, got {col!r}.")
    return (float(col) + 0.5, float(row) + 0.5)


def pixel_indices_to_centers(row_col: torch.Tensor) -> torch.Tensor:
    """Convert ``(N, 2)`` ``(row, col)`` indices to ``(N, 2)`` ``float64`` ``(x, y)`` centers."""
    if not isinstance(row_col, torch.Tensor):
        raise UVMShapeError(f"row_col must be a torch.Tensor, got {type(row_col).__name__}.")
    if row_col.ndim != 2 or row_col.shape[1] != 2:
        raise UVMShapeError(
            f"row_col must have shape (N, 2), got {tuple(row_col.shape)}."
        )
    if row_col.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise UVMDataValidationError(
            f"row_col must have integer dtype, got {row_col.dtype}."
        )
    xy = row_col[:, [1, 0]].to(dtype=torch.float64)
    return xy + 0.5


def center_to_pixel_index(x: float, y: float) -> tuple[int, int]:
    """Map an ``IMAGE_PIXEL`` ``(x, y)`` coordinate to its containing ``(row, col)`` index."""
    fx = validate_finite_float(x, "x")
    fy = validate_finite_float(y, "y")
    return (math.floor(fy), math.floor(fx))


@dataclass(frozen=True, slots=True)
class CoordinateFrame:
    """Explicit 2D coordinate frame preventing accidental cross-frame or cross-plane mixing."""

    space: CoordinateSpace
    unit: PhysicalUnit | None = None
    plane_id: str | None = None
    calibration_hash: str | None = None
    image_size_hw: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        parsed_space = parse_coordinate_space(self.space)
        if parsed_space == CoordinateSpace.IMAGE_PIXEL:
            if self.unit is not None:
                raise UVMConfigError("IMAGE_PIXEL frame must have unit=None.")
            if self.plane_id is not None:
                raise UVMConfigError("IMAGE_PIXEL frame must have plane_id=None.")
            if self.calibration_hash is not None:
                raise UVMConfigError("IMAGE_PIXEL frame must have calibration_hash=None.")
            parsed_hw = (
                validate_image_size_hw(self.image_size_hw, label="CoordinateFrame.image_size_hw")
                if self.image_size_hw is not None
                else None
            )
            object.__setattr__(self, "space", parsed_space)
            object.__setattr__(self, "unit", None)
            object.__setattr__(self, "plane_id", None)
            object.__setattr__(self, "calibration_hash", None)
            object.__setattr__(self, "image_size_hw", parsed_hw)
            return

        # CoordinateSpace.PHYSICAL_PLANE
        if self.unit is None:
            raise UVMConfigError("PHYSICAL_PLANE frame requires an explicit PhysicalUnit.")
        parsed_unit = parse_physical_unit(self.unit)
        cleaned_plane = validate_non_empty_str(self.plane_id, "CoordinateFrame.plane_id")
        if self.image_size_hw is not None:
            raise UVMConfigError("PHYSICAL_PLANE frame must have image_size_hw=None.")
        cleaned_hash: str | None = None
        if self.calibration_hash is not None:
            cleaned_hash = validate_non_empty_str(
                self.calibration_hash, "CoordinateFrame.calibration_hash"
            )
        object.__setattr__(self, "space", parsed_space)
        object.__setattr__(self, "unit", parsed_unit)
        object.__setattr__(self, "plane_id", cleaned_plane)
        object.__setattr__(self, "calibration_hash", cleaned_hash)
        object.__setattr__(self, "image_size_hw", None)

    @classmethod
    def image_pixel(cls, image_size_hw: tuple[int, int] | None = None) -> CoordinateFrame:
        """Construct an ``IMAGE_PIXEL`` frame with optional ``(H, W)`` image bounds."""
        return cls(space=CoordinateSpace.IMAGE_PIXEL, image_size_hw=image_size_hw)

    @classmethod
    def physical_plane(
        cls,
        unit: PhysicalUnit | str,
        plane_id: str,
        *,
        calibration_hash: str | None = None,
    ) -> CoordinateFrame:
        """Construct a ``PHYSICAL_PLANE`` frame bound to a unit, plane ID, and calibration."""
        return cls(
            space=CoordinateSpace.PHYSICAL_PLANE,
            unit=parse_physical_unit(unit),
            plane_id=plane_id,
            calibration_hash=calibration_hash,
        )

    def require_compatible(self, other: CoordinateFrame, *, context: str = "geometry") -> None:
        """Raise ``UVMDataValidationError`` if ``other`` is not frame-compatible with ``self``."""
        if not isinstance(other, CoordinateFrame):
            raise UVMConfigError(
                f"{context}: expected CoordinateFrame, got {type(other).__name__}."
            )
        if self.space != other.space:
            raise UVMDataValidationError(
                f"{context}: incompatible coordinate spaces "
                f"{self.space.value!r} vs {other.space.value!r}."
            )
        if self.space == CoordinateSpace.IMAGE_PIXEL:
            if (
                self.image_size_hw is not None
                and other.image_size_hw is not None
                and self.image_size_hw != other.image_size_hw
            ):
                raise UVMDataValidationError(
                    f"{context}: incompatible IMAGE_PIXEL dimensions "
                    f"{self.image_size_hw} vs {other.image_size_hw}."
                )
            return

        if self.unit != other.unit:
            raise UVMDataValidationError(
                f"{context}: incompatible physical units "
                f"{self.unit.value if self.unit else None!r} vs "
                f"{other.unit.value if other.unit else None!r}."
            )
        if self.plane_id != other.plane_id:
            raise UVMDataValidationError(
                f"{context}: incompatible plane_id {self.plane_id!r} vs {other.plane_id!r}."
            )
        if (
            self.calibration_hash is not None
            and other.calibration_hash is not None
            and self.calibration_hash != other.calibration_hash
        ):
            raise UVMDataValidationError(
                f"{context}: calibration_hash mismatch "
                f"{self.calibration_hash!r} vs {other.calibration_hash!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize frame metadata to JSON-compatible primitives."""
        return {
            "space": self.space.value,
            "unit": self.unit.value if self.unit is not None else None,
            "plane_id": self.plane_id,
            "calibration_hash": self.calibration_hash,
            "image_size_hw": list(self.image_size_hw) if self.image_size_hw is not None else None,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CoordinateFrame:
        """Deserialize and validate a ``CoordinateFrame`` mapping."""
        if not isinstance(payload, Mapping):
            raise UVMConfigError(
                f"CoordinateFrame payload must be a Mapping, got {type(payload).__name__}."
            )
        raw_hw = payload.get("image_size_hw")
        hw_tuple = (
            validate_image_size_hw(raw_hw, label="CoordinateFrame.image_size_hw")
            if raw_hw is not None
            else None
        )
        return cls(
            space=parse_coordinate_space(payload["space"]),
            unit=parse_physical_unit(payload["unit"]) if payload.get("unit") is not None else None,
            plane_id=payload.get("plane_id"),
            calibration_hash=payload.get("calibration_hash"),
            image_size_hw=hw_tuple,
        )


def _validate_frame(frame: CoordinateFrame, label: str) -> CoordinateFrame:
    if not isinstance(frame, CoordinateFrame):
        raise UVMConfigError(f"{label} must be CoordinateFrame, got {type(frame).__name__}.")
    return frame


def _validate_points_tensor(
    points: torch.Tensor,
    *,
    min_points: int,
    label: str,
) -> torch.Tensor:
    if not isinstance(points, torch.Tensor):
        raise UVMShapeError(f"{label} must be a torch.Tensor, got {type(points).__name__}.")
    if points.ndim != 2 or points.shape[1] != 2:
        raise UVMShapeError(f"{label} must have shape (N, 2), got {tuple(points.shape)}.")
    if points.shape[0] < min_points:
        raise UVMDataValidationError(
            f"{label} requires at least {min_points} points, got {points.shape[0]}."
        )
    if not points.is_floating_point():
        raise UVMDataValidationError(
            f"{label} must have a floating-point dtype, got {points.dtype}."
        )
    assert_finite(points, name=label)
    return points


@dataclass(frozen=True, slots=True)
class Point2D:
    """Validated 2D point bound to an explicit ``CoordinateFrame``."""

    x: float
    y: float
    frame: CoordinateFrame

    def __post_init__(self) -> None:
        fx = validate_finite_float(self.x, "Point2D.x")
        fy = validate_finite_float(self.y, "Point2D.y")
        validated_frame = _validate_frame(self.frame, "Point2D.frame")
        object.__setattr__(self, "x", fx)
        object.__setattr__(self, "y", fy)
        object.__setattr__(self, "frame", validated_frame)

    def as_tensor(self, *, dtype: torch.dtype = torch.float64) -> torch.Tensor:
        """Return ``(2,)`` tensor ``[x, y]``."""
        return torch.tensor([self.x, self.y], dtype=dtype)

    def distance_to(self, other: Point2D) -> float:
        """Compute Euclidean distance to ``other`` after verifying frame compatibility."""
        if not isinstance(other, Point2D):
            raise UVMConfigError(f"Expected Point2D, got {type(other).__name__}.")
        self.frame.require_compatible(other.frame, context="Point2D.distance_to")
        return math.hypot(self.x - other.x, self.y - other.y)


@dataclass(frozen=True, slots=True)
class Line2D:
    """Normalized 2D line ``a*x + b*y + c = 0`` with ``a^2 + b^2 = 1``."""

    a: float
    b: float
    c: float
    frame: CoordinateFrame

    def __post_init__(self) -> None:
        fa = validate_finite_float(self.a, "Line2D.a")
        fb = validate_finite_float(self.b, "Line2D.b")
        fc = validate_finite_float(self.c, "Line2D.c")
        validated_frame = _validate_frame(self.frame, "Line2D.frame")
        norm = math.hypot(fa, fb)
        if norm <= 1e-15:
            raise UVMDataValidationError("Line2D normal vector (a, b) cannot be zero.")
        na, nb, nc = fa / norm, fb / norm, fc / norm
        # Canonical sign: a > 0, or a == 0 and b > 0.
        if na < 0.0 or (na == 0.0 and nb < 0.0):
            na, nb, nc = -na, -nb, -nc
        object.__setattr__(self, "a", na)
        object.__setattr__(self, "b", nb)
        object.__setattr__(self, "c", nc)
        object.__setattr__(self, "frame", validated_frame)

    def signed_distance(self, point: Point2D) -> float:
        """Return signed orthogonal distance from ``point`` to this line."""
        if not isinstance(point, Point2D):
            raise UVMConfigError(f"Expected Point2D, got {type(point).__name__}.")
        self.frame.require_compatible(point.frame, context="Line2D.signed_distance")
        return self.a * point.x + self.b * point.y + self.c

    def distance(self, point: Point2D) -> float:
        """Return unsigned orthogonal distance from ``point`` to this line."""
        return abs(self.signed_distance(point))


@dataclass(frozen=True, slots=True)
class Circle2D:
    """Validated 2D circle bound to an explicit ``CoordinateFrame``."""

    center_x: float
    center_y: float
    radius: float
    frame: CoordinateFrame

    def __post_init__(self) -> None:
        cx = validate_finite_float(self.center_x, "Circle2D.center_x")
        cy = validate_finite_float(self.center_y, "Circle2D.center_y")
        r = validate_finite_float(
            self.radius, "Circle2D.radius", min_value=0.0, strictly_greater=True
        )
        validated_frame = _validate_frame(self.frame, "Circle2D.frame")
        object.__setattr__(self, "center_x", cx)
        object.__setattr__(self, "center_y", cy)
        object.__setattr__(self, "radius", r)
        object.__setattr__(self, "frame", validated_frame)

    @property
    def center(self) -> Point2D:
        return Point2D(self.center_x, self.center_y, self.frame)

    @property
    def diameter(self) -> float:
        return 2.0 * self.radius

    @property
    def circumference(self) -> float:
        return 2.0 * math.pi * self.radius

    @property
    def area(self) -> float:
        return math.pi * self.radius * self.radius


@dataclass(frozen=True, slots=True)
class Ellipse2D:
    """Validated 2D ellipse bound to an explicit ``CoordinateFrame``."""

    center_x: float
    center_y: float
    semi_major: float
    semi_minor: float
    angle_rad: float
    frame: CoordinateFrame

    def __post_init__(self) -> None:
        cx = validate_finite_float(self.center_x, "Ellipse2D.center_x")
        cy = validate_finite_float(self.center_y, "Ellipse2D.center_y")
        a = validate_finite_float(
            self.semi_major, "Ellipse2D.semi_major", min_value=0.0, strictly_greater=True
        )
        b = validate_finite_float(
            self.semi_minor, "Ellipse2D.semi_minor", min_value=0.0, strictly_greater=True
        )
        if b > a:
            raise UVMDataValidationError(
                f"Ellipse2D semi_minor ({b}) cannot exceed semi_major ({a})."
            )
        ang = validate_finite_float(self.angle_rad, "Ellipse2D.angle_rad")
        validated_frame = _validate_frame(self.frame, "Ellipse2D.frame")
        object.__setattr__(self, "center_x", cx)
        object.__setattr__(self, "center_y", cy)
        object.__setattr__(self, "semi_major", a)
        object.__setattr__(self, "semi_minor", b)
        object.__setattr__(self, "angle_rad", ang)
        object.__setattr__(self, "frame", validated_frame)

    @property
    def center(self) -> Point2D:
        return Point2D(self.center_x, self.center_y, self.frame)

    @property
    def area(self) -> float:
        return math.pi * self.semi_major * self.semi_minor


@dataclass(frozen=True, slots=True)
class Contour2D:
    """Ordered 2D contour of ``(N, 2)`` coordinates in an explicit ``CoordinateFrame``."""

    _points: torch.Tensor
    closed: bool
    frame: CoordinateFrame

    def __init__(
        self,
        points: torch.Tensor,
        closed: bool,
        frame: CoordinateFrame,
    ) -> None:
        if not isinstance(closed, bool):
            raise UVMConfigError(
                f"Contour2D.closed must be bool, got {type(closed).__name__}."
            )
        validated_frame = _validate_frame(frame, "Contour2D.frame")
        min_pts = 3 if closed else 2
        validated_pts = _validate_points_tensor(
            points, min_points=min_pts, label="Contour2D.points"
        )
        # Clone and detach to prevent external in-place tensor mutation from breaking invariants.
        object.__setattr__(self, "_points", validated_pts.detach().clone())
        object.__setattr__(self, "closed", closed)
        object.__setattr__(self, "frame", validated_frame)

    @property
    def points(self) -> torch.Tensor:
        """Return a defensive copy of the ``(N, 2)`` contour coordinates."""
        return self._points.clone()

    @property
    def num_points(self) -> int:
        return int(self._points.shape[0])

    def arc_length(self) -> float:
        """Compute total polyline arc length (including closing segment if ``closed=True``)."""
        pts = self._points.to(dtype=torch.float64)
        diffs = pts[1:] - pts[:-1]
        length = float(torch.linalg.vector_norm(diffs, dim=1).sum().item())
        if self.closed:
            length += float(torch.linalg.vector_norm(pts[0] - pts[-1]).item())
        return length


@dataclass(frozen=True, slots=True)
class Polygon2D:
    """Closed 2D polygon with non-zero area bound to an explicit ``CoordinateFrame``."""

    _vertices: torch.Tensor
    frame: CoordinateFrame

    def __init__(self, vertices: torch.Tensor, frame: CoordinateFrame) -> None:
        validated_frame = _validate_frame(frame, "Polygon2D.frame")
        validated_verts = _validate_points_tensor(
            vertices, min_points=3, label="Polygon2D.vertices"
        )
        owned_verts = validated_verts.detach().clone()
        pts64 = owned_verts.to(dtype=torch.float64)
        area_val = _shoelace_signed_area(pts64)
        span_x = float((pts64[:, 0].max() - pts64[:, 0].min()).item())
        span_y = float((pts64[:, 1].max() - pts64[:, 1].min()).item())
        diag_sq = span_x * span_x + span_y * span_y
        if diag_sq == 0.0 or abs(area_val) <= 1e-12 * diag_sq:
            raise UVMDataValidationError(
                "Polygon2D vertices are degenerate (near-zero area relative to bounding scale)."
            )
        object.__setattr__(self, "_vertices", owned_verts)
        object.__setattr__(self, "frame", validated_frame)

    @property
    def vertices(self) -> torch.Tensor:
        """Return a defensive copy of the ``(N, 2)`` polygon vertices."""
        return self._vertices.clone()

    @property
    def num_vertices(self) -> int:
        return int(self._vertices.shape[0])

    def signed_area(self) -> float:
        """Compute signed area via the ``float64`` shoelace formula."""
        return _shoelace_signed_area(self._vertices)

    def area(self) -> float:
        """Compute non-negative polygon area in ``frame`` squared units."""
        return abs(self.signed_area())

    def perimeter(self) -> float:
        """Compute closed polygon perimeter."""
        return Contour2D(points=self._vertices, closed=True, frame=self.frame).arc_length()

    def to_contour(self) -> Contour2D:
        """Convert this polygon to a closed ``Contour2D``."""
        return Contour2D(points=self._vertices, closed=True, frame=self.frame)


def _shoelace_signed_area(vertices: torch.Tensor) -> float:
    pts = vertices.to(dtype=torch.float64)
    x = pts[:, 0]
    y = pts[:, 1]
    x_next = torch.roll(x, shifts=-1, dims=0)
    y_next = torch.roll(y, shifts=-1, dims=0)
    return 0.5 * float((x * y_next - x_next * y).sum().item())
