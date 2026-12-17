"""Calibrated geometric measurement, uncertainty propagation, and tolerance evaluation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

import torch

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.schema import validate_finite_float
from uvm.geometry.calibration import (
    CameraCalibration,
    PlanarCalibration,
    PlanePose,
    ScaleCalibration,
)
from uvm.geometry.core import (
    Circle2D,
    CoordinateFrame,
    CoordinateSpace,
    Ellipse2D,
    Line2D,
    PhysicalUnit,
    Point2D,
    convert_physical_length,
    parse_physical_unit,
)
from uvm.geometry.fitting import (
    CircleFitResult,
    EllipseFitResult,
    FitParameterCovariance,
    FitStatus,
    LineFitResult,
)

_ANGLE_BOUNDARY_EPS: float = 1e-12


class MeasurementDimension(StrEnum):
    """Explicit quantity dimension preventing pixel/physical/angle unit mixing."""

    PIXEL_LENGTH = "pixel_length"
    PHYSICAL_LENGTH = "physical_length"
    ANGLE_RAD = "angle_rad"


class MeasurementStatus(StrEnum):
    """Validity and reliability status of a geometric measurement."""

    VALID = "valid"
    UNRELIABLE = "unreliable"
    INVALID = "invalid"


class ToleranceDecision(StrEnum):
    """Product acceptance decision separated from measurement validity."""

    PASS = "pass"
    FAIL = "fail"
    INDETERMINATE = "indeterminate"


@dataclass(frozen=True, slots=True)
class ScaleCalibrationUncertainty:
    """Standard uncertainties for ``ScaleCalibration`` (``None`` = unavailable, ``0.0`` = zero).

    Note:
        Only ``ScaleCalibration`` uncertainty is modeled in Geometry v0.1. Supplying this
        contract with ``PlanarCalibration`` or ``PlanePose`` is explicitly rejected.
    """

    scale_x_std: float | None = None
    scale_y_std: float | None = None
    assumes_independent_of_fit: bool = True
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        sx = (
            validate_finite_float(
                self.scale_x_std,
                "ScaleCalibrationUncertainty.scale_x_std",
                min_value=0.0,
                strictly_greater=False,
            )
            if self.scale_x_std is not None
            else None
        )
        sy = (
            validate_finite_float(
                self.scale_y_std,
                "ScaleCalibrationUncertainty.scale_y_std",
                min_value=0.0,
                strictly_greater=False,
            )
            if self.scale_y_std is not None
            else None
        )
        if not isinstance(self.assumes_independent_of_fit, bool) or (
            not self.assumes_independent_of_fit
        ):
            raise UVMConfigError(
                "ScaleCalibrationUncertainty.assumes_independent_of_fit must be True "
                "(correlated calibration-fit covariance is not modeled in v0.1)."
            )
        object.__setattr__(self, "scale_x_std", sx)
        object.__setattr__(self, "scale_y_std", sy)
        object.__setattr__(self, "notes", tuple(str(n) for n in self.notes))


@dataclass(frozen=True, slots=True)
class ConfidenceSpec:
    """Expanded-uncertainty multiplier and descriptive confidence-level metadata."""

    coverage_factor: float = 1.96
    confidence_level: float | None = 0.95

    def __post_init__(self) -> None:
        k = validate_finite_float(
            self.coverage_factor,
            "ConfidenceSpec.coverage_factor",
            min_value=0.0,
            strictly_greater=True,
        )
        if self.confidence_level is not None:
            cl = validate_finite_float(
                self.confidence_level,
                "ConfidenceSpec.confidence_level",
                min_value=0.0,
                strictly_greater=True,
            )
            if cl >= 1.0:
                raise UVMConfigError(
                    f"ConfidenceSpec.confidence_level must be in (0, 1), got {cl!r}."
                )
            object.__setattr__(self, "confidence_level", cl)
        object.__setattr__(self, "coverage_factor", k)


@dataclass(frozen=True, slots=True)
class PropagatedUncertainty:
    """Propagated uncertainty; ``None`` on ``MeasurementResult`` means unavailable, not zero."""

    std_error: float
    dimension: MeasurementDimension
    unit: PhysicalUnit | None
    expanded_uncertainty: float | None
    coverage_factor: float | None
    confidence_level: float | None
    is_statistically_valid: bool
    sources: tuple[str, ...]
    limitations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ToleranceSpec:
    """Tolerance specification with descriptive nominal and explicit dimension/unit."""

    nominal: float
    lower_limit: float
    upper_limit: float
    dimension: MeasurementDimension
    unit: PhysicalUnit | None = None
    lower_inclusive: bool = True
    upper_inclusive: bool = True
    decision_policy: Literal["nominal_only", "guard_band"] = "nominal_only"

    def __post_init__(self) -> None:
        nom = validate_finite_float(self.nominal, "ToleranceSpec.nominal")
        low = validate_finite_float(self.lower_limit, "ToleranceSpec.lower_limit")
        high = validate_finite_float(self.upper_limit, "ToleranceSpec.upper_limit")
        if low > high:
            raise UVMConfigError(
                f"ToleranceSpec.lower_limit ({low}) cannot exceed upper_limit ({high})."
            )
        if nom < low or nom > high:
            raise UVMConfigError(
                f"ToleranceSpec.nominal ({nom}) must lie within [{low}, {high}]."
            )
        if not isinstance(self.dimension, MeasurementDimension):
            try:
                dim = MeasurementDimension(str(self.dimension).strip().lower())
            except ValueError as exc:
                raise UVMConfigError(
                    f"Unsupported MeasurementDimension {self.dimension!r}."
                ) from exc
        else:
            dim = self.dimension

        if dim == MeasurementDimension.PHYSICAL_LENGTH:
            if self.unit is None:
                raise UVMConfigError("PHYSICAL_LENGTH ToleranceSpec requires a PhysicalUnit.")
            parsed_unit: PhysicalUnit | None = parse_physical_unit(self.unit)
        else:
            if self.unit is not None:
                raise UVMConfigError(
                    f"{dim.value} ToleranceSpec must have unit=None, got {self.unit!r}."
                )
            parsed_unit = None

        if not isinstance(self.lower_inclusive, bool) or not isinstance(
            self.upper_inclusive, bool
        ):
            raise UVMConfigError("lower_inclusive and upper_inclusive must be bool.")
        if self.decision_policy not in ("nominal_only", "guard_band"):
            raise UVMConfigError(
                f"decision_policy must be 'nominal_only' or 'guard_band', "
                f"got {self.decision_policy!r}."
            )
        object.__setattr__(self, "nominal", nom)
        object.__setattr__(self, "lower_limit", low)
        object.__setattr__(self, "upper_limit", high)
        object.__setattr__(self, "dimension", dim)
        object.__setattr__(self, "unit", parsed_unit)


@dataclass(frozen=True, slots=True)
class MeasurementResult:
    """Validated geometric measurement with explicit dimension, status, and uncertainty."""

    name: str
    value: float | None
    dimension: MeasurementDimension
    coordinate_space: CoordinateSpace | None
    unit: PhysicalUnit | None
    frame: CoordinateFrame | None
    status: MeasurementStatus
    uncertainty: PropagatedUncertainty | None
    diagnostics: Mapping[str, Any]
    status_reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CircleMeasurements:
    """Derived circle measurements sharing a consistent ``CoordinateFrame``."""

    center: Point2D
    radius: MeasurementResult
    diameter: MeasurementResult
    circumference: MeasurementResult


@dataclass(frozen=True, slots=True)
class EllipseMeasurements:
    """Derived ellipse measurements in the ellipse's input ``CoordinateFrame``."""

    center: Point2D
    major_diameter: MeasurementResult
    minor_diameter: MeasurementResult
    angle_rad: MeasurementResult


@dataclass(frozen=True, slots=True)
class ToleranceEvaluation:
    """Outcome of evaluating a ``MeasurementResult`` against a ``ToleranceSpec``."""

    decision: ToleranceDecision
    measurement: MeasurementResult
    tolerance: ToleranceSpec
    lower_margin: float | None
    upper_margin: float | None
    deviation_from_nominal: float | None
    reason: str


def _resolve_confidence(confidence: ConfidenceSpec | None) -> ConfidenceSpec:
    if confidence is None:
        return ConfidenceSpec()
    if not isinstance(confidence, ConfidenceSpec):
        raise UVMConfigError(
            f"confidence must be ConfidenceSpec or None, got {type(confidence).__name__}."
        )
    return confidence


def _dimension_for_frame(frame: CoordinateFrame) -> MeasurementDimension:
    if frame.space == CoordinateSpace.IMAGE_PIXEL:
        return MeasurementDimension.PIXEL_LENGTH
    return MeasurementDimension.PHYSICAL_LENGTH


def _validate_target_unit(
    target_unit: PhysicalUnit | None,
    *,
    dimension: MeasurementDimension,
    context: str,
) -> PhysicalUnit | None:
    if target_unit is None:
        return None
    if dimension != MeasurementDimension.PHYSICAL_LENGTH:
        raise UVMConfigError(
            f"{context}: target_unit is only valid for PHYSICAL_LENGTH measurements, "
            f"not {dimension.value}."
        )
    return parse_physical_unit(target_unit)


def _scale_physical_value(
    value: float,
    src_unit: PhysicalUnit,
    dst_unit: PhysicalUnit | None,
) -> tuple[float, PhysicalUnit, float]:
    if dst_unit is None or dst_unit == src_unit:
        return value, src_unit, 1.0
    factor = convert_physical_length(1.0, src_unit, dst_unit)
    return value * factor, dst_unit, factor


def _validate_fit_cov_tensor(
    cov: FitParameterCovariance | None,
    expected_names: tuple[str, ...],
) -> tuple[torch.Tensor | None, tuple[str, ...]]:
    if cov is None:
        return None, ("fit_covariance_unavailable",)
    if cov.parameter_names != expected_names:
        return None, (f"unexpected_covariance_parameterization:{cov.parameter_names}",)
    if cov.degrees_of_freedom < 1:
        return None, ("insufficient_degrees_of_freedom",)
    mat = torch.tensor(cov.covariance, dtype=torch.float64)
    p = len(expected_names)
    if mat.shape != (p, p) or not bool(torch.isfinite(mat).all().item()):
        return None, ("invalid_covariance_matrix",)
    return mat, ()


def _make_uncertainty(
    std_error: float,
    *,
    dimension: MeasurementDimension,
    unit: PhysicalUnit | None,
    conf: ConfidenceSpec,
    is_valid: bool,
    sources: tuple[str, ...],
    limitations: tuple[str, ...],
) -> PropagatedUncertainty:
    expanded = conf.coverage_factor * std_error if is_valid else None
    return PropagatedUncertainty(
        std_error=std_error,
        dimension=dimension,
        unit=unit,
        expanded_uncertainty=expanded,
        coverage_factor=conf.coverage_factor if is_valid else None,
        confidence_level=conf.confidence_level if is_valid else None,
        is_statistically_valid=is_valid,
        sources=sources,
        limitations=limitations,
    )


def measure_point_distance(
    p1: Point2D,
    p2: Point2D,
    *,
    calibration: ScaleCalibration | PlanarCalibration | PlanePose | None = None,
    camera: CameraCalibration | None = None,
    calibration_uncertainty: ScaleCalibrationUncertainty | None = None,
    confidence: ConfidenceSpec | None = None,
    target_unit: PhysicalUnit | None = None,
) -> MeasurementResult:
    """Measure Euclidean distance between two ``Point2D`` primitives.

    Limitation:
        ``Point2D`` primitives do not carry positional covariance, so ``uncertainty`` is
        always ``None`` (unavailable)—calibration uncertainty alone is never presented as
        complete point-distance uncertainty.
    """
    if not isinstance(p1, Point2D) or not isinstance(p2, Point2D):
        raise UVMConfigError("measure_point_distance requires two Point2D instances.")
    _resolve_confidence(confidence)
    p1.frame.require_compatible(p2.frame, context="measure_point_distance")

    if calibration_uncertainty is not None:
        if not isinstance(calibration_uncertainty, ScaleCalibrationUncertainty):
            raise UVMConfigError("calibration_uncertainty must be ScaleCalibrationUncertainty.")
        if not isinstance(calibration, ScaleCalibration):
            raise UVMConfigError(
                "ScaleCalibrationUncertainty is only valid with ScaleCalibration."
            )

    if calibration is None:
        if camera is not None:
            raise UVMConfigError("camera cannot be supplied without PlanePose calibration.")
        dim = _dimension_for_frame(p1.frame)
        out_unit = _validate_target_unit(
            target_unit, dimension=dim, context="measure_point_distance"
        )
        dist = p1.distance_to(p2)
        if dim == MeasurementDimension.PHYSICAL_LENGTH:
            assert p1.frame.unit is not None
            dist, final_unit, _ = _scale_physical_value(dist, p1.frame.unit, out_unit)
        else:
            final_unit = None
        return MeasurementResult(
            name="point_distance",
            value=dist,
            dimension=dim,
            coordinate_space=p1.frame.space,
            unit=final_unit,
            frame=p1.frame,
            status=MeasurementStatus.VALID,
            uncertainty=None,
            diagnostics={
                "uncertainty_note": (
                    "Point2D positional covariance unavailable; uncertainty is not computed."
                )
            },
        )

    # Calibrated physical measurement from IMAGE_PIXEL points.
    if p1.frame.space != CoordinateSpace.IMAGE_PIXEL:
        raise UVMDataValidationError(
            "measure_point_distance with calibration requires IMAGE_PIXEL input points."
        )
    if p1.frame.image_size_hw is None or p2.frame.image_size_hw is None:
        raise UVMDataValidationError(
            "measure_point_distance with calibration requires image_size_hw on input frames."
        )

    if isinstance(calibration, PlanePose):
        if camera is None or not isinstance(camera, CameraCalibration):
            raise UVMConfigError(
                "measure_point_distance with PlanePose requires a CameraCalibration."
            )
        pts_px = torch.stack([p1.as_tensor(), p2.as_tensor()], dim=0)
        pts_phys = calibration.pixel_to_physical(
            camera, pts_px, image_size_hw=p1.frame.image_size_hw
        )
        phys_frame = calibration.physical_frame(camera)
        phys_p1 = Point2D(float(pts_phys[0, 0].item()), float(pts_phys[0, 1].item()), phys_frame)
        phys_p2 = Point2D(float(pts_phys[1, 0].item()), float(pts_phys[1, 1].item()), phys_frame)
    elif isinstance(calibration, (ScaleCalibration, PlanarCalibration)):
        if camera is not None:
            raise UVMConfigError(
                f"camera should not be passed separately with {type(calibration).__name__}."
            )
        phys_p1 = calibration.pixel_to_physical(p1)
        phys_p2 = calibration.pixel_to_physical(p2)
        phys_frame = calibration.physical_frame()
    else:
        raise UVMConfigError(
            f"Unsupported calibration type {type(calibration).__name__}."
        )

    assert phys_frame.unit is not None
    out_unit = _validate_target_unit(
        target_unit,
        dimension=MeasurementDimension.PHYSICAL_LENGTH,
        context="measure_point_distance",
    )
    dist = phys_p1.distance_to(phys_p2)
    dist, final_unit, _ = _scale_physical_value(dist, phys_frame.unit, out_unit)
    return MeasurementResult(
        name="point_distance",
        value=dist,
        dimension=MeasurementDimension.PHYSICAL_LENGTH,
        coordinate_space=CoordinateSpace.PHYSICAL_PLANE,
        unit=final_unit,
        frame=phys_frame,
        status=MeasurementStatus.VALID,
        uncertainty=None,
        diagnostics={
            "uncertainty_note": (
                "Point2D positional covariance unavailable; calibration uncertainty alone is "
                "incomplete and not reported as total uncertainty."
            )
        },
    )


def _unwrap_line(
    obj: Line2D | LineFitResult, *, label: str
) -> tuple[Line2D | None, FitParameterCovariance | None, str | None]:
    if isinstance(obj, Line2D):
        return obj, None, None
    if isinstance(obj, LineFitResult):
        if obj.status != FitStatus.VALID or obj.line is None:
            return None, None, obj.failure_reason or "LineFitResult is INVALID."
        return obj.line, obj.covariance, None
    raise UVMConfigError(f"{label} must be Line2D or LineFitResult, got {type(obj).__name__}.")


def measure_line_angle(
    l1: Line2D | LineFitResult,
    l2: Line2D | LineFitResult,
    *,
    confidence: ConfidenceSpec | None = None,
) -> MeasurementResult:
    """Measure undirected acute angle ``acos(abs(cos(theta2 - theta1)))`` in ``[0, pi/2]`` rad."""
    conf = _resolve_confidence(confidence)
    line1, cov1, err1 = _unwrap_line(l1, label="l1")
    line2, cov2, err2 = _unwrap_line(l2, label="l2")
    if line1 is None or line2 is None:
        return MeasurementResult(
            name="line_angle",
            value=None,
            dimension=MeasurementDimension.ANGLE_RAD,
            coordinate_space=None,
            unit=None,
            frame=None,
            status=MeasurementStatus.INVALID,
            uncertainty=None,
            diagnostics={},
            status_reasons=tuple(r for r in (err1, err2) if r is not None),
        )

    line1.frame.require_compatible(line2.frame, context="measure_line_angle")
    dot_abs = min(1.0, max(0.0, abs(line1.a * line2.a + line1.b * line2.b)))
    angle_rad = math.acos(dot_abs)

    uncertainty: PropagatedUncertainty | None = None
    if l1 is l2:
        uncertainty = _make_uncertainty(
            0.0,
            dimension=MeasurementDimension.ANGLE_RAD,
            unit=None,
            conf=conf,
            is_valid=True,
            sources=("identical_line_object",),
            limitations=(),
        )
    else:
        mat1, r1 = _validate_fit_cov_tensor(cov1, ("theta_rad", "rho"))
        mat2, r2 = _validate_fit_cov_tensor(cov2, ("theta_rad", "rho"))
        if mat1 is not None and mat2 is not None:
            var_sum = float(mat1[0, 0].item()) + float(mat2[0, 0].item())
            if var_sum >= -1e-15:
                std_err = math.sqrt(max(0.0, var_sum))
                at_boundary = (
                    dot_abs >= 1.0 - _ANGLE_BOUNDARY_EPS or dot_abs <= _ANGLE_BOUNDARY_EPS
                )
                lims: list[str] = ["assumes_independent_line_fits"]
                if at_boundary:
                    lims.append("non_differentiable_undirected_angle_boundary")
                uncertainty = _make_uncertainty(
                    std_err,
                    dimension=MeasurementDimension.ANGLE_RAD,
                    unit=None,
                    conf=conf,
                    is_valid=not at_boundary,
                    sources=("fit_covariance",),
                    limitations=tuple(lims),
                )
        elif cov1 is not None or cov2 is not None:
            # One or both covariances unavailable/invalid -> unavailable (None).
            uncertainty = None

    return MeasurementResult(
        name="line_angle",
        value=angle_rad,
        dimension=MeasurementDimension.ANGLE_RAD,
        coordinate_space=None,
        unit=None,
        frame=None,
        status=MeasurementStatus.VALID,
        uncertainty=uncertainty,
        diagnostics={
            "dot_abs": dot_abs,
            "cross_covariance_note": "Shared-data cross-covariance is not modeled.",
        },
    )


def measure_line_distance(
    l1: Line2D | LineFitResult,
    l2: Line2D | LineFitResult,
    *,
    parallel_angle_tol_rad: float = 1e-6,
    confidence: ConfidenceSpec | None = None,
    target_unit: PhysicalUnit | None = None,
) -> MeasurementResult:
    """Measure minimum distance between two 2D lines (0 if intersecting, gap if parallel)."""
    conf = _resolve_confidence(confidence)
    tol_ang = validate_finite_float(
        parallel_angle_tol_rad,
        "parallel_angle_tol_rad",
        min_value=0.0,
        strictly_greater=True,
    )
    line1, cov1, err1 = _unwrap_line(l1, label="l1")
    line2, cov2, err2 = _unwrap_line(l2, label="l2")
    if line1 is None or line2 is None:
        return MeasurementResult(
            name="line_distance",
            value=None,
            dimension=MeasurementDimension.PIXEL_LENGTH,
            coordinate_space=None,
            unit=None,
            frame=None,
            status=MeasurementStatus.INVALID,
            uncertainty=None,
            diagnostics={},
            status_reasons=tuple(r for r in (err1, err2) if r is not None),
        )

    line1.frame.require_compatible(line2.frame, context="measure_line_distance")
    dim = _dimension_for_frame(line1.frame)
    out_unit = _validate_target_unit(target_unit, dimension=dim, context="measure_line_distance")

    dot = line1.a * line2.a + line1.b * line2.b
    angle = math.acos(min(1.0, max(0.0, abs(dot))))
    is_parallel = angle <= tol_ang
    if not is_parallel:
        final_unit = (
            (out_unit if out_unit is not None else line1.frame.unit)
            if dim == MeasurementDimension.PHYSICAL_LENGTH
            else None
        )
        return MeasurementResult(
            name="line_distance",
            value=0.0,
            dimension=dim,
            coordinate_space=line1.frame.space,
            unit=final_unit,
            frame=line1.frame,
            status=MeasurementStatus.VALID,
            uncertainty=None,
            diagnostics={"is_parallel": False, "angle_rad": angle},
        )

    sign = 1.0 if dot >= 0.0 else -1.0
    dist_raw = abs(line2.c - sign * line1.c)
    if dim == MeasurementDimension.PHYSICAL_LENGTH:
        assert line1.frame.unit is not None
        dist, final_unit, scale_factor = _scale_physical_value(
            dist_raw, line1.frame.unit, out_unit
        )
    else:
        dist, final_unit, scale_factor = dist_raw, None, 1.0

    uncertainty: PropagatedUncertainty | None = None
    if l1 is l2:
        uncertainty = _make_uncertainty(
            0.0,
            dimension=dim,
            unit=final_unit,
            conf=conf,
            is_valid=True,
            sources=("identical_line_object",),
            limitations=(),
        )
    else:
        mat1, _ = _validate_fit_cov_tensor(cov1, ("theta_rad", "rho"))
        mat2, _ = _validate_fit_cov_tensor(cov2, ("theta_rad", "rho"))
        if mat1 is not None and mat2 is not None:
            var_rho = (float(mat1[1, 1].item()) + float(mat2[1, 1].item())) * (scale_factor**2)
            if var_rho >= -1e-15:
                std_err = math.sqrt(max(0.0, var_rho))
                uncertainty = _make_uncertainty(
                    std_err,
                    dimension=dim,
                    unit=final_unit,
                    conf=conf,
                    is_valid=True,
                    sources=("fit_covariance",),
                    limitations=("assumes_independent_parallel_line_fits",),
                )

    return MeasurementResult(
        name="line_distance",
        value=dist,
        dimension=dim,
        coordinate_space=line1.frame.space,
        unit=final_unit,
        frame=line1.frame,
        status=MeasurementStatus.VALID,
        uncertainty=uncertainty,
        diagnostics={"is_parallel": True, "angle_rad": angle},
    )


def measure_circle(
    circle_or_fit: Circle2D | CircleFitResult,
    *,
    calibration: ScaleCalibration | None = None,
    calibration_uncertainty: ScaleCalibrationUncertainty | None = None,
    confidence: ConfidenceSpec | None = None,
    min_angular_coverage_rad: float = 0.5 * math.pi,
    min_inlier_ratio: float = 0.5,
    target_unit: PhysicalUnit | None = None,
) -> CircleMeasurements:
    """Measure circle center, radius, diameter, and circumference with uncertainty propagation."""
    conf = _resolve_confidence(confidence)
    min_cov = validate_finite_float(
        min_angular_coverage_rad,
        "min_angular_coverage_rad",
        min_value=0.0,
        strictly_greater=False,
    )
    min_inl = validate_finite_float(
        min_inlier_ratio, "min_inlier_ratio", min_value=0.0, strictly_greater=False
    )

    if isinstance(circle_or_fit, Circle2D):
        circle: Circle2D | None = circle_or_fit
        fit_cov: FitParameterCovariance | None = None
        fit_diag = None
        invalid_reason: str | None = None
    elif isinstance(circle_or_fit, CircleFitResult):
        circle = circle_or_fit.circle if circle_or_fit.status == FitStatus.VALID else None
        fit_cov = circle_or_fit.covariance
        fit_diag = circle_or_fit.diagnostics
        invalid_reason = circle_or_fit.failure_reason or "CircleFitResult is INVALID."
    else:
        raise UVMConfigError(
            f"circle_or_fit must be Circle2D or CircleFitResult, "
            f"got {type(circle_or_fit).__name__}."
        )

    if calibration_uncertainty is not None:
        if not isinstance(calibration_uncertainty, ScaleCalibrationUncertainty):
            raise UVMConfigError("calibration_uncertainty must be ScaleCalibrationUncertainty.")
        if calibration is None:
            raise UVMConfigError(
                "ScaleCalibrationUncertainty requires a ScaleCalibration instance."
            )

    if calibration is not None and not isinstance(calibration, ScaleCalibration):
        raise UVMConfigError(
            "Direct circle calibration only supports isotropic ScaleCalibration; "
            "for PlanarCalibration or PlanePose, transform points to PHYSICAL_PLANE before fitting."
        )

    if circle is None:
        if calibration is not None:
            inv_dim = MeasurementDimension.PHYSICAL_LENGTH
            inv_space: CoordinateSpace | None = CoordinateSpace.PHYSICAL_PLANE
            inv_unit = (
                _validate_target_unit(target_unit, dimension=inv_dim, context="measure_circle")
                or calibration.unit
            )
            phys_frame = calibration.physical_frame()
            inv_frame: CoordinateFrame | None = phys_frame
            center_fallback = Point2D(0.0, 0.0, phys_frame)
        else:
            inv_dim = MeasurementDimension.PIXEL_LENGTH
            _validate_target_unit(target_unit, dimension=inv_dim, context="measure_circle")
            inv_space = None
            inv_unit = None
            inv_frame = None
            center_fallback = Point2D(0.0, 0.0, CoordinateFrame.image_pixel())
        reasons = (invalid_reason or "Circle fit invalid.",)
        inv_r = MeasurementResult(
            name="circle_radius",
            value=None,
            dimension=inv_dim,
            coordinate_space=inv_space,
            unit=inv_unit,
            frame=inv_frame,
            status=MeasurementStatus.INVALID,
            uncertainty=None,
            diagnostics={},
            status_reasons=reasons,
        )
        inv_d = MeasurementResult(
            name="circle_diameter",
            value=None,
            dimension=inv_dim,
            coordinate_space=inv_space,
            unit=inv_unit,
            frame=inv_frame,
            status=MeasurementStatus.INVALID,
            uncertainty=None,
            diagnostics={},
            status_reasons=reasons,
        )
        inv_c = MeasurementResult(
            name="circle_circumference",
            value=None,
            dimension=inv_dim,
            coordinate_space=inv_space,
            unit=inv_unit,
            frame=inv_frame,
            status=MeasurementStatus.INVALID,
            uncertainty=None,
            diagnostics={},
            status_reasons=reasons,
        )
        return CircleMeasurements(
            center=center_fallback,
            radius=inv_r,
            diameter=inv_d,
            circumference=inv_c,
        )

    # Determine output frame, scale, and status.
    status_reasons: list[str] = []
    status = MeasurementStatus.VALID
    if fit_diag is not None:
        if fit_diag.angular_coverage_rad is not None and fit_diag.angular_coverage_rad < min_cov:
            status = MeasurementStatus.UNRELIABLE
            status_reasons.append(
                f"angular_coverage_rad ({fit_diag.angular_coverage_rad:.3f}) < {min_cov:.3f}"
            )
        if fit_diag.inlier_ratio < min_inl:
            status = MeasurementStatus.UNRELIABLE
            status_reasons.append(f"inlier_ratio ({fit_diag.inlier_ratio:.3f}) < {min_inl:.3f}")

    if calibration is not None:
        if not math.isclose(calibration.scale_x, calibration.scale_y, rel_tol=1e-9, abs_tol=1e-12):
            raise UVMConfigError(
                "Direct pixel-circle calibration requires isotropic ScaleCalibration "
                f"(scale_x={calibration.scale_x} != scale_y={calibration.scale_y}); "
                "transform points to PHYSICAL_PLANE and fit directly instead."
            )
        center_out = calibration.pixel_to_physical(circle.center)
        out_frame = calibration.physical_frame()
        dim = MeasurementDimension.PHYSICAL_LENGTH
        out_unit_req = _validate_target_unit(
            target_unit, dimension=dim, context="measure_circle"
        )
        raw_r = circle.radius * calibration.scale_x
        r_val, final_unit, unit_factor = _scale_physical_value(
            raw_r, calibration.unit, out_unit_req
        )
        cal_scale = calibration.scale_x * unit_factor
    else:
        center_out = circle.center
        out_frame = circle.frame
        dim = _dimension_for_frame(out_frame)
        out_unit_req = _validate_target_unit(
            target_unit, dimension=dim, context="measure_circle"
        )
        if dim == MeasurementDimension.PHYSICAL_LENGTH:
            assert out_frame.unit is not None
            r_val, final_unit, unit_factor = _scale_physical_value(
                circle.radius, out_frame.unit, out_unit_req
            )
            cal_scale = unit_factor
        else:
            r_val, final_unit, cal_scale = circle.radius, None, 1.0

    # Uncertainty propagation.
    cov_mat, cov_reasons = _validate_fit_cov_tensor(fit_cov, ("center_x", "center_y", "radius"))
    sigma_r_fit: float | None = None
    if cov_mat is not None:
        var_r = float(cov_mat[2, 2].item())
        if var_r >= -1e-15:
            sigma_r_fit = math.sqrt(max(0.0, var_r))

    def _build_scalar_uncertainty(mult: float) -> PropagatedUncertainty | None:
        if sigma_r_fit is None:
            return None
        if calibration is not None:
            if (
                calibration_uncertainty is None
                or calibration_uncertainty.scale_x_std is None
                or calibration_uncertainty.scale_y_std is None
            ):
                # Missing calibration uncertainty -> physical uncertainty unavailable (not zero).
                return None
            if not math.isclose(
                calibration_uncertainty.scale_x_std,
                calibration_uncertainty.scale_y_std,
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                raise UVMConfigError(
                    "Isotropic ScaleCalibration requires scale_x_std == scale_y_std."
                )
            sigma_s = calibration_uncertainty.scale_x_std * unit_factor
            std_err = math.hypot(mult * cal_scale * sigma_r_fit, mult * circle.radius * sigma_s)
            sources: tuple[str, ...] = ("fit_covariance", "scale_calibration")
            lims: list[str] = ["assumes_independent_fit_and_calibration_scale"]
        else:
            std_err = mult * cal_scale * sigma_r_fit
            sources = ("fit_covariance",)
            lims = []

        cov_is_approx = bool(fit_cov is not None and fit_cov.is_approximate)
        is_stat_valid = status == MeasurementStatus.VALID and not cov_is_approx
        if not is_stat_valid:
            lims.extend(status_reasons)
        if cov_is_approx:
            assert fit_cov is not None
            lims.append(fit_cov.approximation_reason or "irls_approximate_covariance")
        lims.extend(cov_reasons)
        return _make_uncertainty(
            std_err,
            dimension=dim,
            unit=final_unit,
            conf=conf,
            is_valid=is_stat_valid,
            sources=sources,
            limitations=tuple(lims),
        )

    diag_map: dict[str, Any] = {}
    if fit_diag is not None:
        diag_map["angular_coverage_rad"] = fit_diag.angular_coverage_rad
        diag_map["inlier_ratio"] = fit_diag.inlier_ratio
        diag_map["residual_rms"] = fit_diag.residual_rms

    r_res = MeasurementResult(
        name="circle_radius",
        value=r_val,
        dimension=dim,
        coordinate_space=out_frame.space,
        unit=final_unit,
        frame=out_frame,
        status=status,
        uncertainty=_build_scalar_uncertainty(1.0),
        diagnostics=dict(diag_map),
        status_reasons=tuple(status_reasons),
    )
    d_res = MeasurementResult(
        name="circle_diameter",
        value=2.0 * r_val,
        dimension=dim,
        coordinate_space=out_frame.space,
        unit=final_unit,
        frame=out_frame,
        status=status,
        uncertainty=_build_scalar_uncertainty(2.0),
        diagnostics=dict(diag_map),
        status_reasons=tuple(status_reasons),
    )
    c_res = MeasurementResult(
        name="circle_circumference",
        value=2.0 * math.pi * r_val,
        dimension=dim,
        coordinate_space=out_frame.space,
        unit=final_unit,
        frame=out_frame,
        status=status,
        uncertainty=_build_scalar_uncertainty(2.0 * math.pi),
        diagnostics=dict(diag_map),
        status_reasons=tuple(status_reasons),
    )
    return CircleMeasurements(center=center_out, radius=r_res, diameter=d_res, circumference=c_res)


def measure_ellipse(
    ellipse_or_fit: Ellipse2D | EllipseFitResult,
    *,
    confidence: ConfidenceSpec | None = None,
    min_angular_coverage_rad: float = 0.5 * math.pi,
    min_inlier_ratio: float = 0.5,
    target_unit: PhysicalUnit | None = None,
) -> EllipseMeasurements:
    """Measure ellipse major/minor diameters and orientation in its input ``CoordinateFrame``."""
    _resolve_confidence(confidence)
    min_cov = validate_finite_float(
        min_angular_coverage_rad,
        "min_angular_coverage_rad",
        min_value=0.0,
        strictly_greater=False,
    )
    min_inl = validate_finite_float(
        min_inlier_ratio, "min_inlier_ratio", min_value=0.0, strictly_greater=False
    )

    if isinstance(ellipse_or_fit, Ellipse2D):
        ell: Ellipse2D | None = ellipse_or_fit
        fit_diag = None
        invalid_reason: str | None = None
    elif isinstance(ellipse_or_fit, EllipseFitResult):
        ell = ellipse_or_fit.ellipse if ellipse_or_fit.status == FitStatus.VALID else None
        fit_diag = ellipse_or_fit.diagnostics
        invalid_reason = ellipse_or_fit.failure_reason or "EllipseFitResult is INVALID."
    else:
        raise UVMConfigError(
            f"ellipse_or_fit must be Ellipse2D or EllipseFitResult, "
            f"got {type(ellipse_or_fit).__name__}."
        )

    if ell is None:
        dummy_frame = CoordinateFrame.image_pixel()
        reasons = (invalid_reason or "Ellipse fit invalid.",)
        inv_len = MeasurementResult(
            name="ellipse_major_diameter",
            value=None,
            dimension=MeasurementDimension.PIXEL_LENGTH,
            coordinate_space=None,
            unit=None,
            frame=None,
            status=MeasurementStatus.INVALID,
            uncertainty=None,
            diagnostics={},
            status_reasons=reasons,
        )
        inv_min = MeasurementResult(
            name="ellipse_minor_diameter",
            value=None,
            dimension=MeasurementDimension.PIXEL_LENGTH,
            coordinate_space=None,
            unit=None,
            frame=None,
            status=MeasurementStatus.INVALID,
            uncertainty=None,
            diagnostics={},
            status_reasons=reasons,
        )
        inv_ang = MeasurementResult(
            name="ellipse_angle_rad",
            value=None,
            dimension=MeasurementDimension.ANGLE_RAD,
            coordinate_space=None,
            unit=None,
            frame=None,
            status=MeasurementStatus.INVALID,
            uncertainty=None,
            diagnostics={},
            status_reasons=reasons,
        )
        return EllipseMeasurements(
            center=Point2D(0.0, 0.0, dummy_frame),
            major_diameter=inv_len,
            minor_diameter=inv_min,
            angle_rad=inv_ang,
        )

    status = MeasurementStatus.VALID
    status_reasons: list[str] = []
    if fit_diag is not None:
        if fit_diag.angular_coverage_rad is not None and fit_diag.angular_coverage_rad < min_cov:
            status = MeasurementStatus.UNRELIABLE
            status_reasons.append(
                f"angular_coverage_rad ({fit_diag.angular_coverage_rad:.3f}) < {min_cov:.3f}"
            )
        if fit_diag.inlier_ratio < min_inl:
            status = MeasurementStatus.UNRELIABLE
            status_reasons.append(f"inlier_ratio ({fit_diag.inlier_ratio:.3f}) < {min_inl:.3f}")

    dim = _dimension_for_frame(ell.frame)
    out_unit_req = _validate_target_unit(target_unit, dimension=dim, context="measure_ellipse")
    if dim == MeasurementDimension.PHYSICAL_LENGTH:
        assert ell.frame.unit is not None
        maj_val, final_unit, factor = _scale_physical_value(
            2.0 * ell.semi_major, ell.frame.unit, out_unit_req
        )
        min_val = 2.0 * ell.semi_minor * factor
    else:
        maj_val, min_val, final_unit = 2.0 * ell.semi_major, 2.0 * ell.semi_minor, None

    diag_map: dict[str, Any] = {"covariance_note": "Ellipse covariance unavailable in v0.1."}
    if fit_diag is not None:
        diag_map["angular_coverage_rad"] = fit_diag.angular_coverage_rad
        diag_map["inlier_ratio"] = fit_diag.inlier_ratio
        diag_map["residual_rms"] = fit_diag.residual_rms

    maj_res = MeasurementResult(
        name="ellipse_major_diameter",
        value=maj_val,
        dimension=dim,
        coordinate_space=ell.frame.space,
        unit=final_unit,
        frame=ell.frame,
        status=status,
        uncertainty=None,
        diagnostics=dict(diag_map),
        status_reasons=tuple(status_reasons),
    )
    min_res = MeasurementResult(
        name="ellipse_minor_diameter",
        value=min_val,
        dimension=dim,
        coordinate_space=ell.frame.space,
        unit=final_unit,
        frame=ell.frame,
        status=status,
        uncertainty=None,
        diagnostics=dict(diag_map),
        status_reasons=tuple(status_reasons),
    )
    ang_res = MeasurementResult(
        name="ellipse_angle_rad",
        value=ell.angle_rad,
        dimension=MeasurementDimension.ANGLE_RAD,
        coordinate_space=None,
        unit=None,
        frame=None,
        status=status,
        uncertainty=None,
        diagnostics=dict(diag_map),
        status_reasons=tuple(status_reasons),
    )
    return EllipseMeasurements(
        center=ell.center, major_diameter=maj_res, minor_diameter=min_res, angle_rad=ang_res
    )


def evaluate_tolerance(
    measurement: MeasurementResult,
    tolerance: ToleranceSpec,
) -> ToleranceEvaluation:
    """Evaluate a ``MeasurementResult`` against a compatible ``ToleranceSpec``."""
    if not isinstance(measurement, MeasurementResult):
        raise UVMConfigError(
            f"measurement must be MeasurementResult, got {type(measurement).__name__}."
        )
    if not isinstance(tolerance, ToleranceSpec):
        raise UVMConfigError(
            f"tolerance must be ToleranceSpec, got {type(tolerance).__name__}."
        )
    if measurement.status == MeasurementStatus.INVALID or measurement.value is None:
        return ToleranceEvaluation(
            decision=ToleranceDecision.INDETERMINATE,
            measurement=measurement,
            tolerance=tolerance,
            lower_margin=None,
            upper_margin=None,
            deviation_from_nominal=None,
            reason=f"Measurement status is {measurement.status.value!r}.",
        )
    if measurement.dimension != tolerance.dimension:
        raise UVMDataValidationError(
            f"Dimension mismatch: measurement is {measurement.dimension.value!r}, "
            f"tolerance is {tolerance.dimension.value!r}."
        )
    if measurement.status != MeasurementStatus.VALID:
        return ToleranceEvaluation(
            decision=ToleranceDecision.INDETERMINATE,
            measurement=measurement,
            tolerance=tolerance,
            lower_margin=None,
            upper_margin=None,
            deviation_from_nominal=None,
            reason=f"Measurement status is {measurement.status.value!r}.",
        )

    value = measurement.value
    exp_u: float | None = (
        measurement.uncertainty.expanded_uncertainty
        if measurement.uncertainty is not None and measurement.uncertainty.is_statistically_valid
        else None
    )

    if measurement.dimension == MeasurementDimension.PHYSICAL_LENGTH:
        assert measurement.unit is not None and tolerance.unit is not None
        value, _, factor = _scale_physical_value(value, measurement.unit, tolerance.unit)
        if exp_u is not None:
            exp_u = exp_u * factor

    low = tolerance.lower_limit
    high = tolerance.upper_limit
    lower_margin = value - low
    upper_margin = high - value
    dev_nominal = value - tolerance.nominal

    if tolerance.decision_policy == "nominal_only":
        low_ok = value >= low if tolerance.lower_inclusive else value > low
        high_ok = value <= high if tolerance.upper_inclusive else value < high
        decision = ToleranceDecision.PASS if (low_ok and high_ok) else ToleranceDecision.FAIL
        reason = "Nominal value within tolerance." if decision == ToleranceDecision.PASS else (
            "Nominal value outside tolerance."
        )
        return ToleranceEvaluation(
            decision=decision,
            measurement=measurement,
            tolerance=tolerance,
            lower_margin=lower_margin,
            upper_margin=upper_margin,
            deviation_from_nominal=dev_nominal,
            reason=reason,
        )

    # decision_policy == "guard_band"
    if exp_u is None:
        return ToleranceEvaluation(
            decision=ToleranceDecision.INDETERMINATE,
            measurement=measurement,
            tolerance=tolerance,
            lower_margin=lower_margin,
            upper_margin=upper_margin,
            deviation_from_nominal=dev_nominal,
            reason="Guard-band policy requires statistically valid expanded uncertainty.",
        )

    lo_band = value - exp_u
    hi_band = value + exp_u
    in_low = lo_band >= low if tolerance.lower_inclusive else lo_band > low
    in_high = hi_band <= high if tolerance.upper_inclusive else hi_band < high
    if in_low and in_high:
        return ToleranceEvaluation(
            decision=ToleranceDecision.PASS,
            measurement=measurement,
            tolerance=tolerance,
            lower_margin=lower_margin,
            upper_margin=upper_margin,
            deviation_from_nominal=dev_nominal,
            reason="Expanded uncertainty interval lies within tolerance bounds.",
        )

    out_low = hi_band < low if tolerance.lower_inclusive else hi_band <= low
    out_high = lo_band > high if tolerance.upper_inclusive else lo_band >= high
    if out_low or out_high:
        return ToleranceEvaluation(
            decision=ToleranceDecision.FAIL,
            measurement=measurement,
            tolerance=tolerance,
            lower_margin=lower_margin,
            upper_margin=upper_margin,
            deviation_from_nominal=dev_nominal,
            reason="Expanded uncertainty interval lies completely outside tolerance bounds.",
        )

    return ToleranceEvaluation(
        decision=ToleranceDecision.INDETERMINATE,
        measurement=measurement,
        tolerance=tolerance,
        lower_margin=lower_margin,
        upper_margin=upper_margin,
        deviation_from_nominal=dev_nominal,
        reason="Expanded uncertainty interval straddles or touches an exclusive boundary.",
    )
