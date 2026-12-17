"""Integration and AST boundary tests for UVM Geometry v0.1 Stage G3 & Vision bridge."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from uvm.core.exceptions import UVMConfigError
from uvm.core.schema import ClassVocabulary
from uvm.geometry import (
    ConfidenceSpec,
    MeasurementDimension,
    MeasurementStatus,
    PhysicalUnit,
    RANSACConfig,
    ScaleCalibration,
    ScaleCalibrationUncertainty,
    ToleranceDecision,
    ToleranceSpec,
    evaluate_tolerance,
    extract_edges,
    fit_circle_ransac,
    measure_circle,
)
from uvm.geometry.vision_bridge import (
    bounding_boxes_to_rois,
    detection_sample_to_rois,
    mask_to_contours,
    vision_image_batch_to_luminance,
    vision_image_to_luminance,
)
from uvm.vision import (
    BoundingBoxes,
    BoxFormat,
    ChannelSemantics,
    CoordinateSystem,
    ImageLayout,
    ImageNormalization,
    PixelRangePolicy,
    VisionImage,
    VisionImageBatch,
)


class _StubSamplePrediction:
    def __init__(
        self,
        boxes: BoundingBoxes,
        scores: torch.Tensor,
        labels: torch.Tensor,
        vocabulary: ClassVocabulary,
    ) -> None:
        self.boxes = boxes
        self.scores = scores
        self.labels = labels
        self.vocabulary = vocabulary


@pytest.mark.integration
def test_vision_bridge_luminance_rois_and_end_to_end_ring_measurement() -> None:
    h, w = 128, 128
    ys = torch.arange(h, dtype=torch.float32).unsqueeze(1) + 0.5
    xs = torch.arange(w, dtype=torch.float32).unsqueeze(0) + 0.5
    cx, cy, true_r = 64.25, 63.75, 28.5
    ring_intensity = torch.sigmoid((true_r - torch.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)) / 0.5)
    rgb = ring_intensity.unsqueeze(0).repeat(3, 1, 1)

    v_img = VisionImage(
        tensor=rgb,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.CHW,
    )
    lum, frame = vision_image_to_luminance(v_img)
    assert lum.shape == (h, w)
    assert frame.image_size_hw == (h, w)

    # Batch conversion + HWC grayscale + MULTISPECTRAL rejection.
    v_batch = VisionImageBatch(
        tensor=rgb.unsqueeze(0),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )
    batch_out = vision_image_batch_to_luminance(v_batch)
    assert len(batch_out) == 1
    assert torch.allclose(batch_out[0][0], lum)

    ms_img = VisionImage(
        tensor=torch.zeros((5, 16, 16), dtype=torch.float32),
        channel_semantics=ChannelSemantics.MULTISPECTRAL,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.CHW,
    )
    with pytest.raises(UVMConfigError):
        vision_image_to_luminance(ms_img)

    # Detection -> GeometryROI -> extract_edges -> fit_circle_ransac -> measure -> tolerance.
    vocab = ClassVocabulary(("circular_target", "other"))
    boxes = BoundingBoxes(
        boxes=torch.tensor(
            [[20.0, 20.0, 108.0, 108.0], [2.0, 2.0, 14.0, 14.0]], dtype=torch.float32
        ),
        box_format=BoxFormat.XYXY,
        coordinate_system=CoordinateSystem.ABSOLUTE,
        image_size=(h, w),
    )
    pred = _StubSamplePrediction(
        boxes=boxes,
        scores=torch.tensor([0.95, 0.30], dtype=torch.float32),
        labels=torch.tensor([0, 1], dtype=torch.int64),
        vocabulary=vocab,
    )
    rois = detection_sample_to_rois(pred, class_names=("circular_target",), min_score=0.5)
    assert len(rois) == 1
    assert rois[0].label_name == "circular_target"
    assert rois[0].frame == frame

    edges = extract_edges(lum, roi_xyxy=rois[0].roi_xyxy)
    assert edges.frame == frame
    fit = fit_circle_ransac(
        edges.points,
        RANSACConfig(inlier_threshold=0.5, frame=frame, seed=0),
        frame=frame,
    )
    cal = ScaleCalibration(
        plane_id="inspection_plane",
        unit=PhysicalUnit.MM,
        scale_x=0.5,
        scale_y=0.5,
        image_size_hw=(h, w),
    )
    cal_u = ScaleCalibrationUncertainty(scale_x_std=0.001, scale_y_std=0.001)
    meas = measure_circle(
        fit,
        calibration=cal,
        calibration_uncertainty=cal_u,
        confidence=ConfidenceSpec(coverage_factor=1.96),
    )
    assert meas.diameter.status == MeasurementStatus.VALID
    assert meas.center.frame == cal.physical_frame()
    assert meas.diameter.value == pytest.approx(2.0 * true_r * 0.5, abs=0.25)

    tol = ToleranceSpec(
        nominal=28.5,
        lower_limit=27.5,
        upper_limit=29.5,
        dimension=MeasurementDimension.PHYSICAL_LENGTH,
        unit=PhysicalUnit.MM,
        decision_policy="guard_band",
    )
    eval_res = evaluate_tolerance(meas.diameter, tol)
    assert eval_res.decision == ToleranceDecision.PASS

    # bounding_boxes_to_rois preserves normalized -> absolute conversion.
    norm_boxes = boxes.to_normalized()
    abs_rois = bounding_boxes_to_rois(norm_boxes)
    assert abs_rois[0].roi_xyxy == pytest.approx((20.0, 20.0, 108.0, 108.0))


@pytest.mark.integration
def test_mask_to_contours_and_g3_dependency_boundaries() -> None:
    # Filled annular mask: extract_boundary_edges=False gets outer; True gets outer & inner.
    h, w = 64, 64
    ys = torch.arange(h, dtype=torch.float32).unsqueeze(1) + 0.5
    xs = torch.arange(w, dtype=torch.float32).unsqueeze(0) + 0.5
    r = torch.sqrt((xs - 32.0) ** 2 + (ys - 32.0) ** 2)
    annulus = (r >= 10.0) & (r <= 22.0)

    outer_only = mask_to_contours(annulus, min_points=10, extract_boundary_edges=False)
    assert len(outer_only) == 1
    both_rings = mask_to_contours(annulus, min_points=10, extract_boundary_edges=True)
    assert len(both_rings) == 2
    all_pts = torch.cat([c.points for c in both_rings], dim=0)
    radii = torch.sqrt((all_pts[:, 0] - 32.0) ** 2 + (all_pts[:, 1] - 32.0) ** 2)
    assert float(radii.min().item()) < 11.5
    assert float(radii.max().item()) > 20.5

    # AST dependency boundaries.
    repo_root = Path(__file__).resolve().parents[2]
    core_geom_files = (
        "core.py",
        "calibration.py",
        "edges.py",
        "fitting.py",
        "measurement.py",
        "__init__.py",
    )
    for fname in core_geom_files:
        py_file = repo_root / "uvm" / "geometry" / fname
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                mods = [node.module]
            for mod in mods:
                assert not mod.startswith("uvm.vision"), f"{fname} illegally imports {mod}"
                assert not mod.startswith("uvm.tasks"), f"{fname} illegally imports {mod}"
                assert "vision_bridge" not in mod, f"{fname} illegally imports {mod}"

    bridge_file = repo_root / "uvm" / "geometry" / "vision_bridge.py"
    bridge_tree = ast.parse(bridge_file.read_text(encoding="utf-8"), filename=str(bridge_file))
    for node in ast.walk(bridge_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("uvm.tasks")
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith("uvm.tasks")

    for pkg in ("core", "instances", "vision", "tasks"):
        for py_file in (repo_root / "uvm" / pkg).glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("uvm.geometry")
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    assert not node.module.startswith("uvm.geometry")


@pytest.mark.integration
def test_vision_image_to_luminance_rejects_normalized_float() -> None:
    norm = ImageNormalization(
        mean=(0.5, 0.5, 0.5),
        std=(0.25, 0.25, 0.25),
        source_range=PixelRangePolicy.FLOAT_0_1,
    )
    raw = torch.full((3, 16, 16), 0.75, dtype=torch.float32)
    norm_tensor = (raw - 0.5) / 0.25
    norm_img = VisionImage(
        tensor=norm_tensor,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
        layout=ImageLayout.CHW,
        normalization=norm,
    )

    with pytest.raises(UVMConfigError, match="NORMALIZED_FLOAT"):
        vision_image_to_luminance(norm_img)

    denorm_img = norm_img.denormalize()
    lum, frame = vision_image_to_luminance(denorm_img)
    assert frame.image_size_hw == (16, 16)
    assert lum.shape == (16, 16)
    assert lum.dtype == torch.float32
    expected_lum = 0.75 * (0.2989 + 0.5870 + 0.1140)
    assert torch.allclose(lum, torch.full((16, 16), expected_lum, dtype=torch.float32), atol=1e-6)
