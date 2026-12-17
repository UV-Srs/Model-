"""Unit and AST boundary tests for UVM Geometry v0.1 Stage G1 (Core & Calibration)."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch

from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMNumericalError,
    UVMShapeError,
)
from uvm.geometry import (
    PIXEL_CONVENTION,
    CameraCalibration,
    Circle2D,
    Contour2D,
    CoordinateFrame,
    Ellipse2D,
    Line2D,
    PhysicalUnit,
    PlanarCalibration,
    PlanePose,
    Point2D,
    Polygon2D,
    ScaleCalibration,
    center_to_pixel_index,
    convert_physical_length,
    pixel_index_to_center,
    pixel_indices_to_centers,
)


@pytest.mark.unit
def test_pixel_center_convention_and_physical_units() -> None:
    assert PIXEL_CONVENTION == "corner_origin_pixel_center"
    assert pixel_index_to_center(0, 0) == (0.5, 0.5)
    assert pixel_index_to_center(3, 7) == (7.5, 3.5)
    assert center_to_pixel_index(7.5, 3.5) == (3, 7)
    assert center_to_pixel_index(0.99, 0.01) == (0, 0)

    centers = pixel_indices_to_centers(torch.tensor([[0, 0], [2, 5]], dtype=torch.int64))
    assert centers.dtype == torch.float64
    assert torch.allclose(centers, torch.tensor([[0.5, 0.5], [5.5, 2.5]], dtype=torch.float64))

    with pytest.raises(UVMDataValidationError):
        pixel_indices_to_centers(torch.tensor([[0.0, 0.0]], dtype=torch.float32))

    assert convert_physical_length(25.4, PhysicalUnit.MM, PhysicalUnit.INCH) == pytest.approx(1.0)
    assert convert_physical_length(1.5, PhysicalUnit.M, PhysicalUnit.CM) == pytest.approx(150.0)
    with pytest.raises(UVMConfigError):
        convert_physical_length(1.0, "pixel", PhysicalUnit.MM)


@pytest.mark.unit
def test_coordinate_frame_serialization_compatibility_and_primitives() -> None:
    px_frame = CoordinateFrame.image_pixel(image_size_hw=(120, 160))
    px_other_size = CoordinateFrame.image_pixel(image_size_hw=(240, 320))
    mm_frame = CoordinateFrame.physical_plane(
        PhysicalUnit.MM, "pipe_face", calibration_hash="a" * 64
    )
    cm_frame = CoordinateFrame.physical_plane(
        PhysicalUnit.CM, "pipe_face", calibration_hash="a" * 64
    )
    other_plane = CoordinateFrame.physical_plane(
        PhysicalUnit.MM, "flange", calibration_hash="a" * 64
    )
    other_calib = CoordinateFrame.physical_plane(
        PhysicalUnit.MM, "pipe_face", calibration_hash="b" * 64
    )

    assert CoordinateFrame.from_dict(px_frame.to_dict()) == px_frame
    assert CoordinateFrame.from_dict(mm_frame.to_dict()) == mm_frame

    p1 = Point2D(0.0, 0.0, mm_frame)
    p2 = Point2D(3.0, 4.0, mm_frame)
    assert p1.distance_to(p2) == pytest.approx(5.0)

    for bad_frame in (px_frame, cm_frame, other_plane, other_calib):
        with pytest.raises(UVMDataValidationError):
            p1.distance_to(Point2D(1.0, 1.0, bad_frame))

    with pytest.raises(UVMDataValidationError):
        px_frame.require_compatible(px_other_size)

    # Non-finite primitive rejections.
    with pytest.raises(UVMConfigError):
        Point2D(float("nan"), 0.0, mm_frame)
    with pytest.raises(UVMConfigError):
        Point2D(0.0, float("inf"), mm_frame)

    # Line2D canonical sign flip and signed distance.
    line = Line2D(0.0, -2.0, 6.0, mm_frame)
    assert line.a == pytest.approx(0.0)
    assert line.b == pytest.approx(1.0)
    assert line.c == pytest.approx(-3.0)
    assert line.distance(Point2D(5.0, 7.0, mm_frame)) == pytest.approx(4.0)
    with pytest.raises(UVMDataValidationError):
        Line2D(0.0, 0.0, 1.0, mm_frame)

    # Circle2D and Ellipse2D.
    circ = Circle2D(10.0, 20.0, 5.0, mm_frame)
    assert circ.diameter == pytest.approx(10.0)
    assert circ.circumference == pytest.approx(10.0 * math.pi)
    assert circ.area == pytest.approx(25.0 * math.pi)
    with pytest.raises(UVMConfigError):
        Circle2D(0.0, 0.0, 0.0, mm_frame)

    ell = Ellipse2D(0.0, 0.0, 4.0, 2.0, 0.5, mm_frame)
    assert ell.area == pytest.approx(8.0 * math.pi)
    with pytest.raises(UVMDataValidationError):
        Ellipse2D(0.0, 0.0, 2.0, 4.0, 0.0, mm_frame)

    # Contour2D open vs closed arc_length & non-finite rejection.
    c_pts = torch.tensor([[0.0, 0.0], [3.0, 0.0], [3.0, 4.0]], dtype=torch.float64)
    c_open = Contour2D(c_pts, closed=False, frame=mm_frame)
    c_closed = Contour2D(c_pts, closed=True, frame=mm_frame)
    assert c_open.arc_length() == pytest.approx(7.0)
    assert c_closed.arc_length() == pytest.approx(12.0)
    with pytest.raises(UVMNumericalError):
        Contour2D(
            torch.tensor([[0.0, 0.0], [float("nan"), 1.0]], dtype=torch.float64),
            closed=False,
            frame=mm_frame,
        )
    with pytest.raises(UVMShapeError):
        Contour2D(torch.tensor([1.0, 2.0]), closed=False, frame=px_frame)


@pytest.mark.unit
def test_contour_and_polygon_immutability_and_scale_aware_degeneracy() -> None:
    m_frame = CoordinateFrame.physical_plane(
        PhysicalUnit.M, "micro_plane", calibration_hash="c" * 64
    )

    # M4: mutating caller tensor or exposed property tensor must not mutate primitive state.
    src_pts = torch.tensor([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]], dtype=torch.float32)
    contour = Contour2D(src_pts, closed=True, frame=m_frame)
    poly = Polygon2D(src_pts, frame=m_frame)

    src_pts[0, 0] = float("nan")
    exposed_c = contour.points
    exposed_c[1, 1] = 999.0
    exposed_p = poly.vertices
    exposed_p[2, 0] = -500.0

    assert contour.points.dtype == torch.float32
    assert poly.vertices.dtype == torch.float32
    assert contour.arc_length() == pytest.approx(8.0)
    assert poly.area() == pytest.approx(4.0)

    # L1: 1 um x 1 um polygon in meters (area = 1e-12) must NOT be rejected as degenerate.
    tiny_verts = torch.tensor(
        [[0.0, 0.0], [1e-6, 0.0], [1e-6, 1e-6], [0.0, 1e-6]], dtype=torch.float64
    )
    tiny_poly = Polygon2D(tiny_verts, frame=m_frame)
    assert tiny_poly.area() == pytest.approx(1e-12)

    # Genuinely collinear and near-collinear large polygons must be rejected.
    collinear = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=torch.float64)
    with pytest.raises(UVMDataValidationError):
        Polygon2D(collinear, m_frame)
    near_collinear_large = torch.tensor(
        [[0.0, 0.0], [1e6, 0.0], [5e5, 1e-10]], dtype=torch.float64
    )
    with pytest.raises(UVMDataValidationError):
        Polygon2D(near_collinear_large, m_frame)


@pytest.mark.unit
def test_camera_calibration_damped_newton_domain_and_singularity() -> None:
    # Strong barrel distortion.
    barrel_cam = CameraCalibration(
        fx=800.0,
        fy=805.0,
        cx=320.0,
        cy=240.0,
        image_size_hw=(480, 640),
        k1=-0.38,
        k2=0.08,
        p1=0.001,
        p2=-0.0015,
        k3=0.01,
    )
    pts_px = torch.tensor(
        [[320.5, 240.5], [100.25, 80.75], [580.0, 420.0], [45.0, 410.0]],
        dtype=torch.float64,
    )
    undist_px = barrel_cam.undistort_pixels(pts_px, image_size_hw=(480, 640))
    reproj_px = barrel_cam.distort_pixels(undist_px, image_size_hw=(480, 640))
    assert torch.allclose(reproj_px, pts_px, atol=1e-10, rtol=1e-12)

    # Strong pincushion distortion: distorted radius > 2.0 while undistorted radius <= 2.0!
    pin_cam = CameraCalibration(
        fx=400.0,
        fy=400.0,
        cx=320.0,
        cy=240.0,
        image_size_hw=(480, 640),
        k1=0.55,
        max_distortion_radius=2.0,
    )
    true_norm = torch.tensor([[1.1, 1.1]], dtype=torch.float64)  # r_n ~ 1.556 <= 2.0, r_d ~ 3.63
    pin_px = pin_cam.distort_from_normalized(true_norm)
    recovered_norm = pin_cam.undistort_to_normalized(pin_px, image_size_hw=(480, 640))
    assert torch.allclose(recovered_norm, true_norm, atol=1e-10, rtol=1e-12)

    # M1: image_size_hw mismatch rejected.
    with pytest.raises(UVMDataValidationError):
        barrel_cam.undistort_pixels(pts_px, image_size_hw=(240, 320))
    with pytest.raises(UVMDataValidationError):
        barrel_cam.distort_pixels(pts_px, image_size_hw=(240, 320))

    # Domain guard on both forward and inverse paths.
    with pytest.raises(UVMNumericalError):
        barrel_cam.distort_from_normalized(torch.tensor([[3.0, 3.0]], dtype=torch.float64))
    with pytest.raises(UVMNumericalError):
        pin_cam.undistort_to_normalized(
            torch.tensor([[4000.0, 4000.0]], dtype=torch.float64),
            image_size_hw=(480, 640),
        )

    # Radial fold / non-invertible distortion: k1=-1.0 maxes out at x_d = 2/(3*sqrt(3)) ~ 0.3849;
    # target_xd = 0.45 has no inner root and triggers UVMNumericalError.
    fold_cam = CameraCalibration(
        fx=400.0,
        fy=400.0,
        cx=320.0,
        cy=240.0,
        image_size_hw=(480, 640),
        k1=-1.0,
    )
    fold_px = torch.tensor([[320.0 + 400.0 * 0.45, 240.0]], dtype=torch.float64)
    with pytest.raises(UVMNumericalError):
        fold_cam.undistort_to_normalized(fold_px, image_size_hw=(480, 640))

    # Non-convergence guard & non-finite input guard.
    tight_cam = CameraCalibration(
        fx=800.0,
        fy=800.0,
        cx=320.0,
        cy=240.0,
        image_size_hw=(480, 640),
        k1=-0.25,
        undistort_max_iters=1,
        undistort_tol_px=1e-15,
    )
    with pytest.raises(UVMNumericalError):
        tight_cam.undistort_to_normalized(
            torch.tensor([[50.0, 50.0]], dtype=torch.float64), image_size_hw=(480, 640)
        )
    with pytest.raises(UVMConfigError):
        CameraCalibration(fx=800.0, fy=800.0, cx=float("nan"), cy=240.0, image_size_hw=(480, 640))

    # Serialization and hash integrity.
    payload = barrel_cam.to_dict()
    assert CameraCalibration.from_dict(payload) == barrel_cam
    tampered = dict(payload)
    tampered["k1"] = 0.0
    with pytest.raises(UVMConfigError, match="hash mismatch"):
        CameraCalibration.from_dict(tampered)


@pytest.mark.unit
def test_scale_planar_and_plane_pose_calibrations() -> None:
    cam = CameraCalibration(
        fx=1000.0,
        fy=1000.0,
        cx=320.0,
        cy=240.0,
        image_size_hw=(480, 640),
        k1=-0.12,
        k2=0.02,
    )

    # 1. Anisotropic ScaleCalibration + M1 image_size_hw enforcement.
    scale_cal = ScaleCalibration(
        plane_id="pipe_end",
        unit=PhysicalUnit.MM,
        scale_x=0.05,
        scale_y=0.08,
        image_size_hw=(480, 640),
        origin_px=(320.0, 240.0),
        camera_calibration=cam,
    )
    px_poly = Polygon2D(
        torch.tensor(
            [[220.5, 190.5], [420.5, 190.5], [420.5, 290.5], [220.5, 290.5]],
            dtype=torch.float64,
        ),
        scale_cal.pixel_frame(),
    )
    phys_poly = scale_cal.pixel_to_physical(px_poly)
    assert phys_poly.frame == scale_cal.physical_frame()
    back_poly = scale_cal.physical_to_pixel(phys_poly)
    assert torch.allclose(back_poly.vertices, px_poly.vertices, atol=1e-9, rtol=1e-12)

    # M1: Reject IMAGE_PIXEL primitive with image_size_hw=None and raw tensor without image_size_hw.
    with pytest.raises(UVMDataValidationError):
        scale_cal.pixel_to_physical(Point2D(10.0, 10.0, CoordinateFrame.image_pixel()))
    with pytest.raises(UVMConfigError):
        scale_cal.pixel_to_physical(
            torch.tensor([[10.0, 10.0]], dtype=torch.float64), image_size_hw=None  # type: ignore[arg-type]
        )
    with pytest.raises(UVMDataValidationError):
        scale_cal.pixel_to_physical(
            Point2D(10.0, 10.0, CoordinateFrame.image_pixel(image_size_hw=(240, 320)))
        )

    scale_payload = scale_cal.to_dict()
    assert ScaleCalibration.from_dict(scale_payload) == scale_cal
    tampered_scale = dict(scale_payload)
    tampered_scale["scale_x"] = 0.06
    with pytest.raises(UVMConfigError, match="hash mismatch"):
        ScaleCalibration.from_dict(tampered_scale)

    # 2. PlanarCalibration (homography) + horizon guard + tampered hash.
    h_mat = ((0.1, 0.02, -30.0), (-0.01, 0.12, -25.0), (1e-4, -5e-5, 1.0))
    planar_cal = PlanarCalibration(
        plane_id="conveyor",
        unit=PhysicalUnit.MM,
        homography_px_to_plane=h_mat,
        image_size_hw=(480, 640),
        camera_calibration=cam,
    )
    pts = torch.tensor([[120.5, 140.5], [450.5, 350.5]], dtype=torch.float64)
    phys_pts = planar_cal.pixel_to_physical(pts, image_size_hw=(480, 640))
    round_pts = planar_cal.physical_to_pixel(phys_pts)
    assert torch.allclose(round_pts, pts, atol=1e-9, rtol=1e-12)

    planar_payload = planar_cal.to_dict()
    assert PlanarCalibration.from_dict(planar_payload) == planar_cal
    tampered_planar = dict(planar_payload)
    tampered_planar["plane_id"] = "other"
    with pytest.raises(UVMConfigError, match="hash mismatch"):
        PlanarCalibration.from_dict(tampered_planar)

    # Horizon guard: row 2 = (1, 0, -100) gives w = 0 at x = 100.
    horizon_cal = PlanarCalibration(
        plane_id="horizon",
        unit=PhysicalUnit.MM,
        homography_px_to_plane=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, -100.0)),
        image_size_hw=(480, 640),
    )
    with pytest.raises(UVMNumericalError, match="horizon"):
        horizon_cal.pixel_to_physical(
            torch.tensor([[100.0, 50.0]], dtype=torch.float64), image_size_hw=(480, 640)
        )

    # 3. PlanePose with X/Y tilt + cheirality (behind camera) + tampered hash.
    ax, ay = 0.25, -0.15
    rx = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, math.cos(ax), -math.sin(ax)], [0.0, math.sin(ax), math.cos(ax)]],
        dtype=torch.float64,
    )
    ry = torch.tensor(
        [[math.cos(ay), 0.0, math.sin(ay)], [0.0, 1.0, 0.0], [-math.sin(ay), 0.0, math.cos(ay)]],
        dtype=torch.float64,
    )
    r_tilted = ry @ rx
    pose = PlanePose(
        plane_id="tilted_plane",
        unit=PhysicalUnit.MM,
        rotation_matrix=r_tilted,
        translation_vector=(-25.0, 10.0, 500.0),
    )
    pose_phys = pose.pixel_to_physical(cam, pts, image_size_hw=(480, 640))
    pose_back = pose.physical_to_pixel(cam, pose_phys)
    assert torch.allclose(pose_back, pts, atol=1e-9, rtol=1e-12)
    assert pose.physical_frame(cam).plane_id == "tilted_plane"

    pose_payload = pose.to_dict()
    assert PlanePose.from_dict(pose_payload) == pose
    tampered_pose = dict(pose_payload)
    tampered_pose["translation_vector"] = [0.0, 0.0, 500.0]
    with pytest.raises(UVMConfigError, match="hash mismatch"):
        PlanePose.from_dict(tampered_pose)

    # Behind-camera plane rejected in both pixel_to_physical and physical_to_pixel.
    behind_pose = PlanePose(
        plane_id="behind",
        unit=PhysicalUnit.MM,
        rotation_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        translation_vector=(0.0, 0.0, -500.0),
    )
    with pytest.raises(UVMNumericalError, match="behind camera"):
        behind_pose.pixel_to_physical(cam, pts, image_size_hw=(480, 640))
    with pytest.raises(UVMNumericalError, match="behind camera"):
        behind_pose.physical_to_pixel(cam, torch.tensor([[0.0, 0.0]], dtype=torch.float64))


@pytest.mark.unit
def test_geometry_g1_dependency_boundaries() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    forbidden_in_g1 = (
        "uvm.vision",
        "uvm.tasks",
        "uvm.architectures",
        "uvm.training",
        "uvm.evaluation",
        "uvm.instances",
        "uvm.data",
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
                for bad in forbidden_in_g1:
                    assert not mod.startswith(bad), (
                        f"uvm/geometry/{py_file.name} illegally imports {mod}"
                    )

    for pkg in ("core", "instances"):
        for py_file in (repo_root / "uvm" / pkg).glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("uvm.geometry")
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    assert not node.module.startswith("uvm.geometry")
