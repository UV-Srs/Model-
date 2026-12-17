"""Unit and AST boundary tests for UVM Geometry v0.1 Stage G2 (Edges & Fitting)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMNumericalError,
    UVMShapeError,
)
from uvm.geometry import (
    Contour2D,
    CoordinateFrame,
    EdgeExtractionConfig,
    FitStatus,
    PhysicalUnit,
    Point2D,
    RANSACConfig,
    extract_contours,
    extract_edges,
    fit_circle_geometric,
    fit_circle_ransac,
    fit_circle_taubin,
    fit_ellipse_fitzgibbon,
    fit_line_ols,
    fit_line_ransac,
)


def _synthetic_disk_image(
    h: int,
    w: int,
    cx: float,
    cy: float,
    radius: float,
    *,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    ys = torch.arange(h, dtype=torch.float64).unsqueeze(1) + 0.5
    xs = torch.arange(w, dtype=torch.float64).unsqueeze(0) + 0.5
    dist = torch.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
    # Smooth 1.2-px antialiased transition across the circle boundary.
    img = torch.sigmoid((radius - dist) / 0.5)
    return img.to(dtype=dtype)


@pytest.mark.unit
def test_extract_edges_subpixel_roi_flat_and_validation() -> None:
    h, w = 96, 112
    true_cx, true_cy, true_r = 56.3, 47.7, 24.4
    for dtype in (torch.float32, torch.float64):
        img = _synthetic_disk_image(h, w, true_cx, true_cy, true_r, dtype=dtype)
        res = extract_edges(
            img,
            EdgeExtractionConfig(
                gaussian_sigma=1.0,
                low_threshold=0.08,
                high_threshold=0.20,
                subpixel=True,
            ),
        )
        assert res.frame == CoordinateFrame.image_pixel((h, w))
        assert res.points.dtype == torch.float64
        assert res.points.shape[0] > 40
        fit = fit_circle_taubin(res.points, frame=res.frame)
        assert fit.status == FitStatus.VALID
        assert fit.circle is not None
        assert abs(fit.circle.center_x - true_cx) < 0.15
        assert abs(fit.circle.center_y - true_cy) < 0.15
        assert abs(fit.circle.radius - true_r) < 0.15

    # ROI extraction preserves full-image coordinate frame.
    img64 = _synthetic_disk_image(h, w, true_cx, true_cy, true_r, dtype=torch.float64)
    roi = (30.0, 20.0, 85.0, 75.0)
    roi_res = extract_edges(img64, roi_xyxy=roi)
    assert roi_res.frame == CoordinateFrame.image_pixel((h, w))
    assert roi_res.points.shape[0] > 30
    assert bool((roi_res.points[:, 0] >= roi[0]).all().item())
    assert bool((roi_res.points[:, 0] <= roi[2]).all().item())
    assert bool((roi_res.points[:, 1] >= roi[1]).all().item())
    assert bool((roi_res.points[:, 1] <= roi[3]).all().item())

    # Flat image produces zero edges even when low_threshold=0.0.
    flat = torch.full((32, 32), 0.5, dtype=torch.float32)
    flat_res = extract_edges(
        flat, EdgeExtractionConfig(gaussian_sigma=1.0, low_threshold=0.0, high_threshold=0.01)
    )
    assert flat_res.points.shape == (0, 2)
    assert not bool(flat_res.edge_mask.any().item())

    # Validation errors.
    with pytest.raises(UVMConfigError):
        EdgeExtractionConfig(gaussian_sigma=-0.1)
    with pytest.raises(UVMConfigError):
        EdgeExtractionConfig(low_threshold=0.3, high_threshold=0.2)
    with pytest.raises(UVMShapeError):
        extract_edges(torch.zeros((2, 3, 32, 32)))
    with pytest.raises(UVMNumericalError):
        bad = flat.clone()
        bad[4, 4] = float("nan")
        extract_edges(bad)
    with pytest.raises(UVMDataValidationError):
        extract_edges(flat, roi_xyxy=(20.0, 20.0, 10.0, 25.0))


@pytest.mark.unit
def test_extract_contours_pixel_center_and_determinism() -> None:
    mask = torch.zeros((24, 28), dtype=torch.bool)
    # Disconnected closed square outline (5x5 perimeter = 16 pixels).
    mask[3, 4:9] = True
    mask[7, 4:9] = True
    mask[3:8, 4] = True
    mask[3:8, 8] = True
    # Disconnected open diagonal branch (6 pixels).
    for k in range(6):
        mask[14 + k, 14 + k] = True

    c1 = extract_contours(mask, min_points=5)
    c2 = extract_contours(mask, min_points=5)
    assert len(c1) == 2
    assert len(c2) == 2
    assert c1[0].closed is True
    assert c1[1].closed is False
    assert torch.equal(c1[0].points, c2[0].points)
    assert torch.equal(c1[1].points, c2[1].points)
    # Pixel-center convention check: all coordinates end in .5.
    frac = c1[0].points - torch.floor(c1[0].points)
    assert torch.allclose(frac, torch.full_like(frac, 0.5))

    closed_only = extract_contours(mask, min_points=5, closed_only=True)
    assert len(closed_only) == 1
    assert closed_only[0].closed is True
    assert extract_contours(torch.zeros((12, 12), dtype=torch.bool)) == ()


@pytest.mark.unit
def test_line_fitting_ols_and_ransac() -> None:
    frame = CoordinateFrame.physical_plane(PhysicalUnit.MM, "edge", calibration_hash="a" * 64)
    xs = torch.linspace(0.0, 20.0, 21, dtype=torch.float64)
    ys = 2.0 * xs - 3.0
    pts = torch.stack([xs, ys], dim=1)

    ols = fit_line_ols(pts, frame=frame)
    assert ols.status == FitStatus.VALID
    assert ols.line is not None
    assert ols.diagnostics is not None
    assert ols.diagnostics.residual_rms < 1e-12
    assert ols.covariance is not None
    assert ols.covariance.parameter_names == ("theta_rad", "rho")
    assert ols.covariance.degrees_of_freedom == 19

    # Minimal 2-point line fit: valid line, DOF=0 so covariance=None.
    two_pts = fit_line_ols(pts[:2], frame=frame)
    assert two_pts.status == FitStatus.VALID
    assert two_pts.covariance is None
    assert two_pts.covariance_unavailable_reason is not None

    # RANSAC with gross outliers.
    outliers = torch.tensor(
        [[2.0, 50.0], [5.0, -40.0], [10.0, 80.0], [12.0, -30.0], [18.0, 90.0]],
        dtype=torch.float64,
    )
    corrupted = torch.cat([pts, outliers], dim=0)
    cfg = RANSACConfig(inlier_threshold=0.05, frame=frame, max_iterations=200, seed=42)
    r1 = fit_line_ransac(corrupted, cfg)
    r2 = fit_line_ransac(corrupted, cfg)
    assert r1.status == FitStatus.VALID
    assert r1.line is not None
    assert r2.line == r1.line
    assert r1.diagnostics is not None
    assert r1.diagnostics.inlier_count == 21
    assert r1.line.distance(Point2D(0.0, -3.0, frame)) < 1e-9

    # Coincident points -> INVALID.
    coincident = torch.tensor([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]], dtype=torch.float64)
    assert fit_line_ols(coincident, frame=frame).status == FitStatus.INVALID


@pytest.mark.unit
def test_circle_fitting_taubin_geometric_ransac_and_partial_arc() -> None:
    frame_m = CoordinateFrame.physical_plane(PhysicalUnit.M, "pipe", calibration_hash="b" * 64)
    # Small physical scale (radius = 0.0002 m = 0.2 mm).
    ang = torch.linspace(0.0, 2.0 * math.pi, 61, dtype=torch.float64)[:-1]
    cx, cy, r = 0.0012, -0.0007, 0.0002
    pts = torch.stack([cx + r * torch.cos(ang), cy + r * torch.sin(ang)], dim=1)

    t_res = fit_circle_taubin(Contour2D(pts, closed=True, frame=frame_m))
    assert t_res.status == FitStatus.VALID
    assert t_res.circle is not None
    assert abs(t_res.circle.center_x - cx) < 1e-12
    assert abs(t_res.circle.center_y - cy) < 1e-12
    assert abs(t_res.circle.radius - r) < 1e-12
    assert t_res.diagnostics is not None
    assert t_res.diagnostics.angular_coverage_rad == pytest.approx(
        2.0 * math.pi * 59.0 / 60.0, abs=0.05
    )

    # Partial arc (~60 deg) vs full ring coverage.
    arc_ang = torch.linspace(0.0, math.pi / 3.0, 25, dtype=torch.float64)
    arc_pts = torch.stack(
        [100.0 + 50.0 * torch.cos(arc_ang), 200.0 + 50.0 * torch.sin(arc_ang)], dim=1
    )
    px_frame = CoordinateFrame.image_pixel((400, 400))
    arc_fit = fit_circle_geometric(arc_pts, frame=px_frame, robust_loss="huber")
    assert arc_fit.status == FitStatus.VALID
    assert arc_fit.diagnostics is not None
    assert arc_fit.diagnostics.angular_coverage_rad == pytest.approx(math.pi / 3.0, abs=1e-3)

    # Exact 3-point fit: valid circle, DOF=0 -> covariance=None.
    three = pts[[0, 20, 40]]
    three_fit = fit_circle_taubin(three, frame=frame_m)
    assert three_fit.status == FitStatus.VALID
    assert three_fit.covariance is None
    assert three_fit.covariance_unavailable_reason is not None

    # Large coordinate scale + 35% outliers -> deterministic RANSAC recovery.
    big_frame = CoordinateFrame.image_pixel((20000, 20000))
    big_ang = torch.linspace(0.0, 2.0 * math.pi, 41, dtype=torch.float64)[:-1]
    big_pts = torch.stack(
        [10000.0 + 120.0 * torch.cos(big_ang), 12000.0 + 120.0 * torch.sin(big_ang)], dim=1
    )
    rng = np.random.Generator(np.random.PCG64(7))
    outliers = torch.tensor(
        rng.uniform(low=9500.0, high=12500.0, size=(20, 2)), dtype=torch.float64
    )
    mixed = torch.cat([big_pts, outliers], dim=0)
    r_cfg = RANSACConfig(inlier_threshold=1.0, frame=big_frame, max_iterations=300, seed=11)
    c_ransac1 = fit_circle_ransac(mixed, r_cfg)
    c_ransac2 = fit_circle_ransac(mixed, r_cfg)
    assert c_ransac1.status == FitStatus.VALID
    assert c_ransac1.circle is not None
    assert c_ransac2.circle == c_ransac1.circle
    assert abs(c_ransac1.circle.center_x - 10000.0) < 1e-6
    assert abs(c_ransac1.circle.radius - 120.0) < 1e-6

    # Frame mismatch rejected loudly.
    with pytest.raises(UVMDataValidationError):
        fit_circle_ransac(mixed, RANSACConfig(inlier_threshold=1.0, frame=frame_m), frame=big_frame)

    # Collinear points -> FitStatus.INVALID (never infinite radius).
    collinear = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=torch.float64)
    assert fit_circle_taubin(collinear, frame=px_frame).status == FitStatus.INVALID
    assert fit_circle_geometric(collinear, frame=px_frame).status == FitStatus.INVALID


@pytest.mark.unit
def test_ellipse_fitting_fitzgibbon_canonical_and_degenerate() -> None:
    frame = CoordinateFrame.image_pixel((256, 256))
    t = torch.linspace(0.0, 2.0 * math.pi, 73, dtype=torch.float64)[:-1]
    cx, cy, a, b, ang = 128.5, 96.2, 42.0, 18.0, 0.45
    cos_a, sin_a = math.cos(ang), math.sin(ang)
    x_loc = a * torch.cos(t)
    y_loc = b * torch.sin(t)
    pts = torch.stack(
        [cx + cos_a * x_loc - sin_a * y_loc, cy + sin_a * x_loc + cos_a * y_loc], dim=1
    )

    res = fit_ellipse_fitzgibbon(pts, frame=frame)
    assert res.status == FitStatus.VALID
    assert res.ellipse is not None
    assert res.ellipse.semi_major >= res.ellipse.semi_minor > 0.0
    assert abs(res.ellipse.center_x - cx) < 1e-8
    assert abs(res.ellipse.center_y - cy) < 1e-8
    assert abs(res.ellipse.semi_major - a) < 1e-8
    assert abs(res.ellipse.semi_minor - b) < 1e-8
    assert abs(res.ellipse.angle_rad - ang) < 1e-8
    assert res.covariance is None
    assert res.covariance_unavailable_reason is not None

    # Near-circular orientation ambiguity resolves deterministically to 0.0.
    circ_pts = torch.stack([50.0 + 20.0 * torch.cos(t), 60.0 + 20.0 * torch.sin(t)], dim=1)
    circ_ell = fit_ellipse_fitzgibbon(circ_pts, frame=frame)
    assert circ_ell.status == FitStatus.VALID
    assert circ_ell.ellipse is not None
    assert circ_ell.ellipse.angle_rad == 0.0

    # Collinear points -> FitStatus.INVALID.
    collinear = torch.tensor(
        [[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]], dtype=torch.float64
    )
    assert fit_ellipse_fitzgibbon(collinear, frame=frame).status == FitStatus.INVALID


@pytest.mark.unit
def test_geometry_g2_dependency_boundaries() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    forbidden = (
        "uvm.vision",
        "uvm.tasks",
        "uvm.ops",
        "uvm.architectures",
        "uvm.training",
        "uvm.evaluation",
        "uvm.instances",
        "uvm.data",
        "torch.nn",
        "cv2",
        "scipy",
    )
    for py_file in (repo_root / "uvm" / "geometry").glob("*.py"):
        if py_file.name == "vision_bridge.py":
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                mods = [node.module]
            for mod in mods:
                for bad in forbidden:
                    assert not mod.startswith(bad), (
                        f"uvm/geometry/{py_file.name} illegally imports {mod}"
                    )


@pytest.mark.cuda
@pytest.mark.unit
def test_extract_edges_cuda_smoke() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable on host")
    img = _synthetic_disk_image(64, 64, 32.5, 32.5, 16.0, dtype=torch.float32).cuda()
    res = extract_edges(img)
    assert res.points.device.type == "cuda"
    assert res.points.shape[0] > 20
