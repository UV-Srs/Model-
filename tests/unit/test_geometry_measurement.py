"""Unit tests for UVM Geometry v0.1 Stage G3 (Measurement, Uncertainty, Tolerance)."""

from __future__ import annotations

import math

import pytest
import torch

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.geometry import (
    CameraCalibration,
    Circle2D,
    ConfidenceSpec,
    CoordinateFrame,
    CoordinateSpace,
    Ellipse2D,
    FitStatus,
    Line2D,
    MeasurementDimension,
    MeasurementStatus,
    PhysicalUnit,
    PlanarCalibration,
    PlanePose,
    Point2D,
    RANSACConfig,
    ScaleCalibration,
    ScaleCalibrationUncertainty,
    ToleranceDecision,
    ToleranceSpec,
    evaluate_tolerance,
    fit_circle_geometric,
    fit_circle_ransac,
    fit_line_ols,
    measure_circle,
    measure_ellipse,
    measure_line_angle,
    measure_line_distance,
    measure_point_distance,
)


@pytest.mark.unit
def test_measure_point_distance_calibrations_and_unavailable_uncertainty() -> None:
    px_frame = CoordinateFrame.image_pixel((480, 640))
    p1 = Point2D(320.0, 240.0, px_frame)
    p2 = Point2D(420.0, 240.0, px_frame)

    # Pixel space: uncertainty=None; target_unit rejected.
    px_dist = measure_point_distance(p1, p2)
    assert px_dist.status == MeasurementStatus.VALID
    assert px_dist.dimension == MeasurementDimension.PIXEL_LENGTH
    assert px_dist.unit is None
    assert px_dist.value == pytest.approx(100.0)
    assert px_dist.uncertainty is None
    with pytest.raises(UVMConfigError):
        measure_point_distance(p1, p2, target_unit=PhysicalUnit.MM)

    # ScaleCalibration: physical distance in cm; uncertainty remains None (no Point2D cov).
    scale_cal = ScaleCalibration(
        plane_id="p",
        unit=PhysicalUnit.MM,
        scale_x=0.1,
        scale_y=0.1,
        image_size_hw=(480, 640),
    )
    sc_dist = measure_point_distance(
        p1,
        p2,
        calibration=scale_cal,
        calibration_uncertainty=ScaleCalibrationUncertainty(0.001, 0.001),
        target_unit=PhysicalUnit.CM,
    )
    assert sc_dist.dimension == MeasurementDimension.PHYSICAL_LENGTH
    assert sc_dist.unit == PhysicalUnit.CM
    assert sc_dist.value == pytest.approx(1.0)
    assert sc_dist.uncertainty is None

    # PlanarCalibration and PlanePose + CameraCalibration.
    planar_cal = PlanarCalibration(
        plane_id="p",
        unit=PhysicalUnit.MM,
        homography_px_to_plane=((0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 1.0)),
        image_size_hw=(480, 640),
    )
    pl_dist = measure_point_distance(p1, p2, calibration=planar_cal)
    assert pl_dist.value == pytest.approx(10.0)
    assert pl_dist.uncertainty is None

    cam = CameraCalibration(fx=1000.0, fy=1000.0, cx=320.0, cy=240.0, image_size_hw=(480, 640))
    pose = PlanePose(
        plane_id="p",
        unit=PhysicalUnit.MM,
        rotation_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        translation_vector=(0.0, 0.0, 500.0),
    )
    pose_dist = measure_point_distance(p1, p2, calibration=pose, camera=cam)
    assert pose_dist.value == pytest.approx(50.0)
    assert pose_dist.uncertainty is None

    # Reject ScaleCalibrationUncertainty with PlanarCalibration / PlanePose.
    with pytest.raises(UVMConfigError):
        measure_point_distance(
            p1,
            p2,
            calibration=planar_cal,
            calibration_uncertainty=ScaleCalibrationUncertainty(0.01, 0.01),
        )
    with pytest.raises(UVMConfigError):
        measure_point_distance(
            p1,
            p2,
            calibration=pose,
            camera=cam,
            calibration_uncertainty=ScaleCalibrationUncertainty(0.01, 0.01),
        )


@pytest.mark.unit
def test_measure_line_angle_and_distance_covariance() -> None:
    frame = CoordinateFrame.physical_plane(PhysicalUnit.MM, "bench", calibration_hash="a" * 64)
    xs = torch.linspace(0.0, 10.0, 21, dtype=torch.float64)
    noise = torch.sin(xs * 3.0) * 0.02
    fit1 = fit_line_ols(torch.stack([xs, noise], dim=1), frame=frame)
    fit2 = fit_line_ols(torch.stack([xs, xs + 2.0 + noise], dim=1), frame=frame)
    assert fit1.status == FitStatus.VALID and fit2.status == FitStatus.VALID

    # Self-angle is 0.0 with 0.0 uncertainty (not double-counted).
    self_ang = measure_line_angle(fit1, fit1)
    assert self_ang.dimension == MeasurementDimension.ANGLE_RAD
    assert self_ang.unit is None
    assert self_ang.value == pytest.approx(0.0)
    assert self_ang.uncertainty is not None
    assert self_ang.uncertainty.std_error == 0.0

    # Independent lines: acos(abs(cos(theta2 - theta1))) in [0, pi/2] + quadrature std_error.
    ang = measure_line_angle(fit1, fit2)
    assert ang.value is not None
    assert 0.0 <= ang.value <= 0.5 * math.pi
    assert ang.value == pytest.approx(0.25 * math.pi, abs=0.01)
    assert ang.uncertainty is not None
    assert fit1.covariance is not None and fit2.covariance is not None
    exp_std = math.sqrt(fit1.covariance.covariance[0][0] + fit2.covariance.covariance[0][0])
    assert ang.uncertainty.std_error == pytest.approx(exp_std, rel=1e-12)
    assert ang.uncertainty.is_statistically_valid is True

    # Line2D without fit covariance -> uncertainty=None.
    l_plain1 = Line2D(1.0, 0.0, 0.0, frame)
    l_plain2 = Line2D(1.0, 0.0, -5.0, frame)
    assert measure_line_angle(l_plain1, l_plain2).uncertainty is None
    par_dist = measure_line_distance(l_plain1, l_plain2, target_unit=PhysicalUnit.CM)
    assert par_dist.value == pytest.approx(0.5)
    assert par_dist.unit == PhysicalUnit.CM

    # Parallel fitted lines propagate rho covariance.
    fit_p1 = fit_line_ols(torch.stack([xs, noise], dim=1), frame=frame)
    fit_p2 = fit_line_ols(torch.stack([xs, 4.0 + noise], dim=1), frame=frame)
    par_fit_dist = measure_line_distance(fit_p1, fit_p2)
    assert par_fit_dist.value == pytest.approx(4.0, abs=1e-3)
    assert par_fit_dist.uncertainty is not None
    assert par_fit_dist.uncertainty.std_error > 0.0


@pytest.mark.unit
def test_measure_circle_uncertainty_calibration_and_ellipse() -> None:
    px_frame = CoordinateFrame.image_pixel((256, 256))
    ang = torch.linspace(0.0, 2.0 * math.pi, 49, dtype=torch.float64)[:-1]
    noise = torch.cos(ang * 5.0) * 0.05
    pts = torch.stack(
        [128.0 + (40.0 + noise) * torch.cos(ang), 128.0 + (40.0 + noise) * torch.sin(ang)], dim=1
    )
    fit = fit_circle_geometric(pts, frame=px_frame, robust_loss="none")
    assert fit.status == FitStatus.VALID and fit.covariance is not None

    scale_cal = ScaleCalibration(
        plane_id="ring_plane",
        unit=PhysicalUnit.MM,
        scale_x=0.25,
        scale_y=0.25,
        image_size_hw=(256, 256),
    )

    # Missing calibration_uncertainty -> physical uncertainty is None (not zero!).
    m_no_cal_u = measure_circle(fit, calibration=scale_cal)
    assert m_no_cal_u.center.frame == scale_cal.physical_frame()
    assert m_no_cal_u.diameter.dimension == MeasurementDimension.PHYSICAL_LENGTH
    assert m_no_cal_u.diameter.unit == PhysicalUnit.MM
    assert m_no_cal_u.diameter.value == pytest.approx(20.0, abs=0.05)
    assert m_no_cal_u.diameter.uncertainty is None

    # With ScaleCalibrationUncertainty -> exact quadrature propagation (verified analytically).
    cal_u = ScaleCalibrationUncertainty(scale_x_std=0.002, scale_y_std=0.002)
    m_with_u = measure_circle(
        fit,
        calibration=scale_cal,
        calibration_uncertainty=cal_u,
        confidence=ConfidenceSpec(coverage_factor=2.0, confidence_level=0.95),
        target_unit=PhysicalUnit.CM,
    )
    assert m_with_u.diameter.unit == PhysicalUnit.CM
    assert m_with_u.diameter.uncertainty is not None
    assert m_with_u.diameter.uncertainty.is_statistically_valid is True
    sigma_r_px = math.sqrt(fit.covariance.covariance[2][2])
    r_px = fit.circle.radius  # type: ignore[union-attr]
    # 1 mm = 0.1 cm -> cal_scale = 0.025 cm/px, sigma_s = 0.0002 cm/px.
    expected_std_cm = math.hypot(2.0 * 0.025 * sigma_r_px, 2.0 * r_px * 0.0002)
    assert m_with_u.diameter.uncertainty.std_error == pytest.approx(expected_std_cm, rel=1e-12)
    assert m_with_u.diameter.uncertainty.expanded_uncertainty == pytest.approx(
        2.0 * expected_std_cm, rel=1e-12
    )

    # Anisotropic ScaleCalibration rejected for direct pixel-circle scaling.
    aniso = ScaleCalibration(
        plane_id="aniso",
        unit=PhysicalUnit.MM,
        scale_x=0.2,
        scale_y=0.3,
        image_size_hw=(256, 256),
    )
    with pytest.raises(UVMConfigError):
        measure_circle(fit, calibration=aniso)

    # Low angular coverage -> UNRELIABLE, is_statistically_valid=False, expanded_uncertainty=None.
    arc_ang = torch.linspace(0.0, 0.25 * math.pi, 20, dtype=torch.float64)
    arc_pts = torch.stack(
        [
            100.0 + (40.0 + noise[:20]) * torch.cos(arc_ang),
            100.0 + (40.0 + noise[:20]) * torch.sin(arc_ang),
        ],
        dim=1,
    )
    arc_fit = fit_circle_geometric(arc_pts, frame=px_frame, robust_loss="none")
    arc_meas = measure_circle(arc_fit, min_angular_coverage_rad=0.5 * math.pi)
    assert arc_meas.diameter.status == MeasurementStatus.UNRELIABLE
    assert arc_meas.diameter.uncertainty is not None
    assert arc_meas.diameter.uncertainty.is_statistically_valid is False
    assert arc_meas.diameter.uncertainty.expanded_uncertainty is None

    # EllipseMeasurements checks.
    ell = Ellipse2D(50.0, 60.0, 20.0, 10.0, 0.3, px_frame)
    em = measure_ellipse(ell)
    assert em.major_diameter.value == pytest.approx(40.0)
    assert em.minor_diameter.value == pytest.approx(20.0)
    assert em.angle_rad.dimension == MeasurementDimension.ANGLE_RAD
    assert em.angle_rad.value == pytest.approx(0.3)
    assert em.major_diameter.uncertainty is None


@pytest.mark.unit
def test_evaluate_tolerance_policies_and_boundaries() -> None:
    frame = CoordinateFrame.physical_plane(PhysicalUnit.MM, "bore", calibration_hash="d" * 64)
    ang = torch.linspace(0.0, 2.0 * math.pi, 49, dtype=torch.float64)[:-1]
    noise = torch.sin(ang * 3.0) * 0.01
    pts = torch.stack([(10.0 + noise) * torch.cos(ang), (10.0 + noise) * torch.sin(ang)], dim=1)
    fit = fit_circle_geometric(pts, frame=frame, robust_loss="none")
    meas = measure_circle(fit, confidence=ConfidenceSpec(coverage_factor=2.0)).diameter
    assert meas.value is not None and meas.uncertainty is not None
    assert meas.uncertainty.expanded_uncertainty is not None
    v = meas.value
    u = meas.uncertainty.expanded_uncertainty

    # Guard-band: strictly inside -> PASS; straddling -> INDETERMINATE; outside -> FAIL.
    tol_pass = ToleranceSpec(
        nominal=v,
        lower_limit=v - u - 0.5,
        upper_limit=v + u + 0.5,
        dimension=MeasurementDimension.PHYSICAL_LENGTH,
        unit=PhysicalUnit.MM,
        decision_policy="guard_band",
    )
    assert evaluate_tolerance(meas, tol_pass).decision == ToleranceDecision.PASS

    tol_straddle = ToleranceSpec(
        nominal=v,
        lower_limit=v - 0.5 * u,
        upper_limit=v + 2.0 * u,
        dimension=MeasurementDimension.PHYSICAL_LENGTH,
        unit=PhysicalUnit.MM,
        decision_policy="guard_band",
    )
    assert evaluate_tolerance(meas, tol_straddle).decision == ToleranceDecision.INDETERMINATE

    tol_fail = ToleranceSpec(
        nominal=v + 2.0 * u + 1.0,
        lower_limit=v + u + 0.5,
        upper_limit=v + 3.0 * u + 2.0,
        dimension=MeasurementDimension.PHYSICAL_LENGTH,
        unit=PhysicalUnit.MM,
        decision_policy="guard_band",
    )
    assert evaluate_tolerance(meas, tol_fail).decision == ToleranceDecision.FAIL

    # Exact touching: inclusive -> PASS, exclusive -> INDETERMINATE.
    tol_touch_inc = ToleranceSpec(
        nominal=v,
        lower_limit=v - u,
        upper_limit=v + u + 1.0,
        dimension=MeasurementDimension.PHYSICAL_LENGTH,
        unit=PhysicalUnit.MM,
        lower_inclusive=True,
        decision_policy="guard_band",
    )
    assert evaluate_tolerance(meas, tol_touch_inc).decision == ToleranceDecision.PASS

    tol_touch_exc = ToleranceSpec(
        nominal=v,
        lower_limit=v - u,
        upper_limit=v + u + 1.0,
        dimension=MeasurementDimension.PHYSICAL_LENGTH,
        unit=PhysicalUnit.MM,
        lower_inclusive=False,
        decision_policy="guard_band",
    )
    assert evaluate_tolerance(meas, tol_touch_exc).decision == ToleranceDecision.INDETERMINATE

    # UNRELIABLE and INVALID measurements always yield INDETERMINATE.
    unreliable_meas = measure_circle(Circle2D(0.0, 0.0, 10.0, frame))
    # Force UNRELIABLE via fit with tiny arc:
    arc_fit = fit_circle_geometric(pts[:6], frame=frame, robust_loss="none")
    arc_d = measure_circle(arc_fit, min_angular_coverage_rad=math.pi).diameter
    assert arc_d.status == MeasurementStatus.UNRELIABLE
    assert evaluate_tolerance(arc_d, tol_pass).decision == ToleranceDecision.INDETERMINATE

    inv_d = measure_circle(fit_circle_geometric(pts[:2], frame=frame)).diameter
    assert inv_d.status == MeasurementStatus.INVALID
    assert evaluate_tolerance(inv_d, tol_pass).decision == ToleranceDecision.INDETERMINATE
    assert unreliable_meas.diameter.status == MeasurementStatus.VALID

    # Dimension mismatch rejected; invalid nominal rejected.
    with pytest.raises(UVMDataValidationError):
        evaluate_tolerance(
            meas,
            ToleranceSpec(
                nominal=1.0,
                lower_limit=0.0,
                upper_limit=2.0,
                dimension=MeasurementDimension.ANGLE_RAD,
            ),
        )
    with pytest.raises(UVMConfigError):
        ToleranceSpec(
            nominal=5.0,
            lower_limit=0.0,
            upper_limit=2.0,
            dimension=MeasurementDimension.PIXEL_LENGTH,
        )


@pytest.mark.unit
def test_m1_robust_irls_covariance_provenance_and_ransac_refit() -> None:
    frame = CoordinateFrame.image_pixel((200, 200))
    angles = torch.linspace(0.0, 2.0 * math.pi, 33, dtype=torch.float64)[:-1]
    xs = 100.0 + 30.0 * torch.cos(angles)
    ys = 90.0 + 30.0 * torch.sin(angles)
    # Add small deterministic noise so covariance is non-zero.
    xs = xs + 0.05 * torch.sin(3.0 * angles)
    ys = ys + 0.05 * torch.cos(5.0 * angles)
    pts = torch.stack([xs, ys], dim=1)

    ols_fit = fit_circle_geometric(pts, frame=frame, robust_loss="none")
    assert ols_fit.covariance is not None
    assert ols_fit.covariance.is_approximate is False
    assert ols_fit.covariance.approximation_reason is None
    ols_meas = measure_circle(ols_fit)
    assert ols_meas.diameter.uncertainty is not None
    assert ols_meas.diameter.uncertainty.is_statistically_valid is True
    assert ols_meas.diameter.uncertainty.expanded_uncertainty is not None
    assert "irls_approximate_covariance" not in ols_meas.diameter.uncertainty.limitations

    for loss_name in ("huber", "cauchy"):
        irls_fit = fit_circle_geometric(pts, frame=frame, robust_loss=loss_name)
        assert irls_fit.covariance is not None
        assert irls_fit.covariance.is_approximate is True
        assert irls_fit.covariance.approximation_reason == "irls_approximate_covariance"

        irls_meas = measure_circle(irls_fit)
        for comp in (
            irls_meas.radius,
            irls_meas.diameter,
            irls_meas.circumference,
        ):
            assert comp.uncertainty is not None
            assert comp.uncertainty.std_error > 0.0
            assert comp.uncertainty.is_statistically_valid is False
            assert comp.uncertainty.expanded_uncertainty is None
            assert "irls_approximate_covariance" in comp.uncertainty.limitations

    # RANSAC with OLS geometric refit on inliers remains statistically valid.
    pts_with_outlier = torch.cat([pts, torch.tensor([[10.0, 10.0]], dtype=torch.float64)], dim=0)
    ransac_fit = fit_circle_ransac(
        pts_with_outlier,
        frame=frame,
        config=RANSACConfig(inlier_threshold=1.0, frame=frame, seed=42),
        refine_geometric=True,
    )
    assert ransac_fit.covariance is not None
    assert ransac_fit.covariance.is_approximate is False
    ransac_meas = measure_circle(ransac_fit)
    assert ransac_meas.diameter.uncertainty is not None
    assert ransac_meas.diameter.uncertainty.is_statistically_valid is True
    assert ransac_meas.diameter.uncertainty.expanded_uncertainty is not None


@pytest.mark.unit
def test_l1_invalid_circle_measurement_preserves_calibrated_metadata() -> None:
    px_frame = CoordinateFrame.image_pixel((200, 200))
    scale_cal = ScaleCalibration(
        plane_id="p",
        unit=PhysicalUnit.MM,
        scale_x=0.5,
        scale_y=0.5,
        image_size_hw=(200, 200),
    )
    invalid_fit = fit_circle_geometric(
        torch.tensor([[10.0, 10.0], [20.0, 20.0]], dtype=torch.float64),
        frame=px_frame,
    )
    assert invalid_fit.status == FitStatus.INVALID
    assert invalid_fit.circle is None

    res = measure_circle(invalid_fit, calibration=scale_cal, target_unit=PhysicalUnit.CM)
    expected_frame = scale_cal.physical_frame()
    assert res.center.frame == expected_frame
    for comp in (res.radius, res.diameter, res.circumference):
        assert comp.status == MeasurementStatus.INVALID
        assert comp.value is None
        assert comp.uncertainty is None
        assert comp.dimension == MeasurementDimension.PHYSICAL_LENGTH
        assert comp.coordinate_space == CoordinateSpace.PHYSICAL_PLANE
        assert comp.unit == PhysicalUnit.CM
        assert comp.frame == expected_frame
