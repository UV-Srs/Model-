"""Unit, numerical-reference, gradient, and boundary tests for Stage v0.2-A vision ops & layers."""

from __future__ import annotations

import math

import pytest
import torch

from uvm.core import (
    UVMConfigError,
    UVMDataValidationError,
    UVMNumericalError,
    UVMShapeError,
)
from uvm.layers import AdaptiveAvgPool2d, Sigmoid, SiLU, build_activation
from uvm.ops import (
    adaptive_avg_pool2d,
    assign_fcos_targets,
    box_area,
    box_ioa,
    box_iou,
    centerness_targets,
    decode_fcos_boxes,
    encode_fcos_targets,
    generalized_box_iou,
    generate_grid_points,
    non_max_suppression,
    sigmoid,
    silu,
)


def _python_reference_nms(
    boxes: list[list[float]],
    scores: list[float],
    labels: list[int] | None,
    *,
    iou_thresh: float,
    score_thresh: float,
    class_aware: bool,
) -> list[int]:
    cands = [i for i, s in enumerate(scores) if s >= score_thresh]
    cands.sort(key=lambda idx: (-scores[idx], idx))
    kept: list[int] = []
    for idx in cands:
        bx1, by1, bx2, by2 = boxes[idx]
        keep_it = True
        for k in kept:
            if class_aware and labels is not None and labels[idx] != labels[k]:
                continue
            kx1, ky1, kx2, ky2 = boxes[k]
            ix1, iy1 = max(bx1, kx1), max(by1, ky1)
            ix2, iy2 = min(bx2, kx2), min(by2, ky2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_b = (bx2 - bx1) * (by2 - by1)
            area_k = (kx2 - kx1) * (ky2 - ky1)
            iou = inter / max(area_b + area_k - inter, 1e-7)
            if iou > iou_thresh:
                keep_it = False
                break
        if keep_it:
            kept.append(idx)
    return kept


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_sigmoid_and_silu_reference_and_layers(
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    vals = [-12.0, -1.5, 0.0, 1.5, 12.0]
    x = torch.tensor(vals, dtype=dtype, device=device)
    sig_ref = [1.0 / (1.0 + math.exp(-v)) for v in vals]
    silu_ref = [v * (1.0 / (1.0 + math.exp(-v))) for v in vals]

    sig_out = sigmoid(x)
    silu_out = silu(x)
    sig_layer = Sigmoid()
    silu_layer = SiLU()
    built = build_activation("sigmoid")

    assert sig_out.dtype == dtype and sig_out.device == device
    assert silu_out.dtype == dtype and silu_out.device == device
    assert isinstance(built, Sigmoid)

    tol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-6
    assert torch.allclose(sig_out.float().cpu(), torch.tensor(sig_ref), atol=tol, rtol=tol)
    assert torch.allclose(silu_out.float().cpu(), torch.tensor(silu_ref), atol=tol, rtol=tol)
    assert torch.allclose(sig_layer(x), sig_out)
    assert torch.allclose(silu_layer(x), silu_out)
    # Identity: sigmoid(-x) == 1 - sigmoid(x)
    assert torch.allclose(sigmoid(-x), 1.0 - sig_out, atol=tol, rtol=tol)


@pytest.mark.unit
def test_sigmoid_invalid_inputs() -> None:
    with pytest.raises(UVMConfigError):
        sigmoid(torch.tensor([1, 2], dtype=torch.int64))
    with pytest.raises(UVMConfigError):
        sigmoid([1.0])  # type: ignore[arg-type]


@pytest.mark.grad
def test_sigmoid_silu_and_adaptive_pool_float64_gradcheck() -> None:
    x = torch.randn(2, 3, 5, 7, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: sigmoid(t), (x,), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(lambda t: silu(t), (x,), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(
        lambda t: adaptive_avg_pool2d(t, (3, 4)), (x,), eps=1e-6, atol=1e-4
    )


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_adaptive_avg_pool2d_reference_and_layer(
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    x = torch.arange(1 * 2 * 5 * 7, dtype=dtype, device=device).reshape(1, 2, 5, 7) / 10.0
    layer = AdaptiveAvgPool2d((3, 4))
    out = adaptive_avg_pool2d(x, (3, 4))
    assert out.shape == (1, 2, 3, 4)
    assert out.dtype == dtype and out.device == device
    assert torch.allclose(layer(x), out)

    # Pure Python interval-binning reference check
    x_cpu = x.float().cpu()
    ref = torch.empty((1, 2, 3, 4), dtype=torch.float32)
    for ih in range(3):
        hs, he = (ih * 5) // 3, math.ceil(((ih + 1) * 5) / 3)
        for jw in range(4):
            ws, we = (jw * 7) // 4, math.ceil(((jw + 1) * 7) / 4)
            ref[:, :, ih, jw] = x_cpu[:, :, hs:he, ws:we].mean(dim=(-2, -1))
    tol = 2e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-6
    assert torch.allclose(out.float().cpu(), ref, atol=tol, rtol=tol)

    # Global Average Pooling (1, 1) & identity (5, 7)
    gap = adaptive_avg_pool2d(x, 1)
    assert gap.shape == (1, 2, 1, 1)
    ident = adaptive_avg_pool2d(x, (5, 7))
    assert torch.equal(ident, x) and ident is not x
    assert torch.allclose(
        gap.float().cpu(), x_cpu.mean(dim=(-2, -1), keepdim=True), atol=tol, rtol=tol
    )

    with pytest.raises(UVMShapeError):
        adaptive_avg_pool2d(torch.randn(2, 3, 4, device=device), (1, 1))
    with pytest.raises(UVMConfigError):
        AdaptiveAvgPool2d(0)


@pytest.mark.unit
def test_box_geometry_analytical_references_and_precision(device: torch.device) -> None:
    b1 = torch.tensor(
        [[0.0, 0.0, 2.0, 2.0], [0.0, 0.0, 1.0, 1.0]], dtype=torch.float64, device=device
    )
    b2 = torch.tensor(
        [[1.0, 1.0, 3.0, 3.0], [2.0, 2.0, 3.0, 3.0]], dtype=torch.float64, device=device
    )

    areas = box_area(b1)
    assert areas.dtype == torch.float64
    assert torch.allclose(areas.cpu(), torch.tensor([4.0, 1.0], dtype=torch.float64))

    iou = box_iou(b1, b2)
    ioa = box_ioa(b1, b2)
    giou = generalized_box_iou(b1, b2)

    assert iou.dtype == torch.float64
    assert math.isclose(float(iou[0, 0].item()), 1.0 / 7.0, rel_tol=1e-7)
    assert math.isclose(float(iou[1, 1].item()), 0.0, abs_tol=1e-7)
    assert math.isclose(float(ioa[0, 0].item()), 1.0 / 4.0, rel_tol=1e-7)
    assert math.isclose(float(giou[0, 0].item()), (1.0 / 7.0) - (2.0 / 9.0), rel_tol=1e-7)
    assert math.isclose(float(giou[1, 1].item()), -7.0 / 9.0, rel_tol=1e-7)

    # Identical boxes -> IoU = 1.0, GIoU = 1.0
    assert math.isclose(float(box_iou(b1[:1], b1[:1])[0, 0].item()), 1.0, rel_tol=1e-7)
    assert math.isclose(float(generalized_box_iou(b1[:1], b1[:1])[0, 0].item()), 1.0, rel_tol=1e-7)

    # float16 / bfloat16 large pixel boxes (1024 x 1024 > 65504) must promote without overflow
    for low_dtype in (torch.float16, torch.bfloat16):
        large = torch.tensor([[0.0, 0.0, 1024.0, 1024.0]], dtype=low_dtype, device=device)
        large_area = box_area(large)
        assert large_area.dtype == torch.float32
        assert torch.isfinite(large_area).all()
        assert math.isclose(float(large_area[0].item()), 1024.0 * 1024.0, rel_tol=1e-5)

    # Empty box tensors
    empty = torch.empty((0, 4), dtype=torch.float32, device=device)
    assert box_area(empty).shape == (0,)
    assert box_iou(empty, b1.float()).shape == (0, 2)
    assert box_ioa(b1.float(), empty).shape == (2, 0)
    assert generalized_box_iou(empty, empty).shape == (0, 0)

    # Validation errors & non-mutation
    b1_copy = b1.clone()
    _ = box_iou(b1, b2)
    assert torch.equal(b1, b1_copy)
    with pytest.raises(UVMDataValidationError):
        box_area(torch.tensor([[2.0, 0.0, 1.0, 2.0]], device=device))
    with pytest.raises(UVMNumericalError):
        box_iou(torch.tensor([[0.0, 0.0, float("nan"), 1.0]], device=device), b2.float())


@pytest.mark.unit
def test_box_ops_scale_invariance_zero_area_and_autograd(device: torch.device) -> None:
    # Identical normal vs identical very small boxes ([0, 0, 1e-4, 1e-4]) must give 1.0
    normal = torch.tensor([[0.0, 0.0, 10.0, 10.0]], dtype=torch.float32, device=device)
    small = torch.tensor(
        [[0.0, 0.0, 1e-4, 1e-4]], dtype=torch.float32, device=device, requires_grad=True
    )
    small_target = torch.tensor([[0.0, 0.0, 1e-4, 1e-4]], dtype=torch.float32, device=device)
    small_snap = small_target.clone()

    assert math.isclose(float(box_iou(normal, normal)[0, 0].item()), 1.0, rel_tol=1e-7)
    assert math.isclose(float(generalized_box_iou(normal, normal)[0, 0].item()), 1.0, rel_tol=1e-7)
    assert math.isclose(float(box_iou(small, small_target)[0, 0].item()), 1.0, rel_tol=1e-7)
    assert math.isclose(float(box_ioa(small, small_target)[0, 0].item()), 1.0, rel_tol=1e-7)
    giou_small = generalized_box_iou(small, small_target)[0, 0]
    assert math.isclose(float(giou_small.item()), 1.0, rel_tol=1e-7)
    giou_small.backward()
    assert small.grad is not None and torch.isfinite(small.grad).all()
    assert torch.equal(small_target, small_snap)

    # Partially overlapping very small boxes ([0,0,2e-4,2e-4] vs [1e-4,1e-4,3e-4,3e-4])
    sb1 = torch.tensor([[0.0, 0.0, 2e-4, 2e-4]], dtype=torch.float64, device=device)
    sb2 = torch.tensor([[1e-4, 1e-4, 3e-4, 3e-4]], dtype=torch.float64, device=device)
    assert math.isclose(float(box_iou(sb1, sb2)[0, 0].item()), 1.0 / 7.0, rel_tol=1e-7)
    assert math.isclose(float(box_ioa(sb1, sb2)[0, 0].item()), 0.25, rel_tol=1e-7)
    assert math.isclose(
        float(generalized_box_iou(sb1, sb2)[0, 0].item()), (1.0 / 7.0) - (2.0 / 9.0), rel_tol=1e-7
    )

    # Zero-area boxes remain finite with safe gradients (no NaN)
    z0 = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device, requires_grad=True
    )
    z1 = torch.tensor([[1.0, 1.0, 1.0, 1.0]], dtype=torch.float32, device=device)
    assert math.isclose(float(box_iou(z0, z0)[0, 0].item()), 0.0, abs_tol=1e-7)
    assert math.isclose(float(box_ioa(z0, z1)[0, 0].item()), 0.0, abs_tol=1e-7)
    assert math.isclose(float(generalized_box_iou(z0, z0)[0, 0].item()), 0.0, abs_tol=1e-7)
    g_zero_disj = generalized_box_iou(z0, z1)[0, 0]
    assert math.isclose(float(g_zero_disj.item()), -1.0, rel_tol=1e-7)
    g_zero_disj.backward()
    assert z0.grad is not None and torch.isfinite(z0.grad).all()


@pytest.mark.unit
def test_fcos_points_encode_decode_centerness_and_boundaries(device: torch.device) -> None:
    pts, strides = generate_grid_points(
        [(2, 2), (1, 1)], strides=(8, 16), device=device, dtype=torch.float32
    )
    # Canonical (level, y, x) order: s=8 -> (4,4)..(12,12); s=16 -> (8,8)
    expected_pts = torch.tensor(
        [[4.0, 4.0], [12.0, 4.0], [4.0, 12.0], [12.0, 12.0], [8.0, 8.0]],
        device=device,
    )
    assert torch.allclose(pts, expected_pts)
    assert torch.equal(strides.cpu(), torch.tensor([8.0, 8.0, 8.0, 8.0, 16.0]))

    # Encode/decode exact round-trip
    boxes = torch.tensor(
        [
            [0.0, 0.0, 10.0, 12.0],
            [2.0, 1.0, 20.0, 10.0],
            [1.0, 3.0, 12.0, 22.0],
            [4.0, 5.0, 16.0, 20.0],
            [0.0, 0.0, 16.0, 16.0],
        ],
        device=device,
    )
    ltrb = encode_fcos_targets(pts, boxes)
    assert torch.allclose(ltrb[0].cpu(), torch.tensor([4.0, 4.0, 6.0, 8.0]))
    restored = decode_fcos_boxes(pts, ltrb)
    assert torch.allclose(restored, boxes)

    # Analytical centerness check: symmetric = 1.0, asymmetric = 0.25, boundary edge = 0.0
    ctr_in = torch.tensor(
        [[5.0, 5.0, 5.0, 5.0], [1.0, 2.0, 4.0, 8.0], [0.0, 2.0, 4.0, 8.0]],
        dtype=torch.float64,
        device=device,
    )
    ctr = centerness_targets(ctr_in)
    assert torch.allclose(
        ctr.cpu(), torch.tensor([1.0, 0.25, 0.0], dtype=torch.float64), atol=1e-6
    )

    # Scale-invariant very small positive distances & zero denominators across dtypes
    for c_dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        scale = 1e-4 if c_dtype == torch.float16 else 1e-6
        small_equal = torch.full((1, 4), scale, dtype=c_dtype, device=device, requires_grad=True)
        out_eq = centerness_targets(small_equal)
        assert out_eq.dtype == c_dtype
        tol = 1e-2 if c_dtype in (torch.float16, torch.bfloat16) else 1e-6
        assert math.isclose(float(out_eq.item()), 1.0, rel_tol=tol)
        out_eq.sum().backward()
        assert small_equal.grad is not None and torch.isfinite(small_equal.grad).all()

    small_asym = torch.tensor(
        [[1e-6, 2e-6, 4e-6, 8e-6], [0.0, 0.0, 1e-6, 1e-6], [0.0, 0.0, 0.0, 0.0]],
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )
    out_asym = centerness_targets(small_asym)
    assert out_asym.dtype == torch.float64
    assert torch.allclose(
        out_asym.detach().cpu(), torch.tensor([0.25, 0.0, 0.0], dtype=torch.float64)
    )
    out_asym.sum().backward()
    assert small_asym.grad is not None and torch.isfinite(small_asym.grad).all()

    with pytest.raises(UVMDataValidationError):
        centerness_targets(torch.tensor([-0.1, 1.0, 2.0, 2.0], device=device))


@pytest.mark.unit
def test_assign_fcos_targets_ranges_ties_ignore_and_empty(device: torch.device) -> None:
    pts, strides = generate_grid_points(
        [(2, 2), (2, 2)], strides=(8, 16), device=device, dtype=torch.float32
    )
    # Level 0 points (s=8): (4,4), (12,4), (4,12), (12,12), range [0, 64)
    # Level 1 points (s=16): (8,8), (24,8), (8,24), (24,24), range [64, inf)
    ranges = ((0.0, 64.0), (64.0, float("inf")))

    # GT0: [-60, -60, 68, 68] -> at (4,4) max_dist=64.0: excluded from [0,64), included in [64,inf)
    gt_boxes = torch.tensor([[-60.0, -60.0, 68.0, 68.0]], device=device)
    gt_labels = torch.tensor([1], dtype=torch.int64, device=device)
    cls_t, reg_t, ctr_t, pos_mask, ign_mask, matched_gt = assign_fcos_targets(
        pts,
        strides,
        ranges,
        gt_boxes,
        gt_labels,
        num_classes=3,
        center_sampling_radius=None,
    )
    assert not bool(pos_mask[:4].any().item())  # excluded from P3 at boundary max_dist == 64.0
    assert bool(pos_mask[4:].all().item())  # all P4 points inside [-60, 68]^2 with dist >= 64
    assert torch.all(cls_t[4:, 1] == 1.0)
    assert not bool(ign_mask.any().item())
    assert torch.all(matched_gt[pos_mask] == 0)
    assert torch.all(matched_gt[~pos_mask] == -1)

    # Box boundary exclusion (l == 0 -> excluded) & center sampling exclusion
    gt_boundary = torch.tensor([[4.0, 0.0, 20.0, 20.0]], device=device)  # p=(4,4) has l=0
    _, _, _, pos_b, _, _ = assign_fcos_targets(
        pts[:4],
        strides[:4],
        ((0.0, 64.0),),
        gt_boundary,
        torch.tensor([0], device=device),
        num_classes=2,
        center_sampling_radius=None,
    )
    assert not bool(pos_b[0].item()) and not bool(pos_b[2].item())  # x=4 boundary excluded
    assert bool(pos_b[1].item()) and bool(pos_b[3].item())  # x=12 strictly interior

    # Center sampling radius cuts far interior points while computing regression to FULL box
    gt_wide = torch.tensor([[0.0, 0.0, 40.0, 40.0]], device=device)  # center (20, 20)
    # With radius=0.5, s=8 -> radius_px=4 -> sampling box (16, 24)^2 -> (12, 12) is outside!
    _, reg_cs, _, pos_cs, _, _ = assign_fcos_targets(
        pts[:4],
        strides[:4],
        ((0.0, 64.0),),
        gt_wide,
        torch.tensor([0], device=device),
        num_classes=2,
        center_sampling_radius=0.5,
    )
    assert not bool(pos_cs.any().item())
    _, reg_full, _, pos_full, _, _ = assign_fcos_targets(
        pts[:4],
        strides[:4],
        ((0.0, 64.0),),
        gt_wide,
        torch.tensor([0], device=device),
        num_classes=2,
        center_sampling_radius=2.5,
    )
    assert bool(pos_full[3].item())
    # Reg target at (12, 12) measures distance to FULL box [0, 0, 40, 40] -> (12, 12, 28, 28)
    assert torch.allclose(reg_full[3].cpu(), torch.tensor([12.0, 12.0, 28.0, 28.0]))

    # Equal-area deterministic lowest-GT tie-break vs smaller-area preference
    box_tie_a = torch.tensor([0.0, 0.0, 16.0, 16.0], device=device)
    box_tie_b = torch.tensor([0.0, 0.0, 16.0, 16.0], device=device)
    box_small = torch.tensor([1.0, 1.0, 10.0, 10.0], device=device)
    _, _, _, _, _, m_tie = assign_fcos_targets(
        pts[:1], strides[:1], ((0.0, 64.0),),
        torch.stack([box_tie_a, box_tie_b]),
        torch.tensor([0, 1], device=device),
        num_classes=2,
        center_sampling_radius=None,
    )
    assert int(m_tie[0].item()) == 0
    _, _, _, _, _, m_small = assign_fcos_targets(
        pts[:1], strides[:1], ((0.0, 64.0),),
        torch.stack([box_tie_a, box_small]),
        torch.tensor([0, 1], device=device),
        num_classes=2,
        center_sampling_radius=None,
    )
    assert int(m_small[0].item()) == 1

    # Unified gt_is_ignored: overlapping ordinary positive takes precedence; ignored-only masked
    ordinary_small = torch.tensor([0.0, 0.0, 6.0, 6.0], device=device)    # covers (4,4)
    ignored_crowd = torch.tensor([0.0, 0.0, 14.0, 14.0], device=device)   # covers all 4 pts
    _, _, _, pos_ig, ign_ig, m_ig = assign_fcos_targets(
        pts[:4], strides[:4], ((0.0, 64.0),),
        torch.stack([ordinary_small, ignored_crowd]),
        torch.tensor([1, 2], device=device),
        num_classes=3,
        gt_is_ignored=torch.tensor([False, True], device=device),
        center_sampling_radius=None,
    )
    assert pos_ig[0].item() and not ign_ig[0].item()  # ordinary positive wins at (4,4)
    assert m_ig[0].item() == 0
    assert (not pos_ig[1:].any().item()) and bool(ign_ig[1:].all().item())

    # Empty GT and GT too small to contain any grid center
    _, _, _, pos_empty, ign_empty, m_empty = assign_fcos_targets(
        pts,
        strides,
        ranges,
        torch.empty((0, 4), device=device),
        torch.empty((0,), dtype=torch.int64, device=device),
        num_classes=2,
    )
    assert not bool(pos_empty.any().item())
    assert not bool(ign_empty.any().item())
    assert torch.all(m_empty == -1)

    tiny_between_pts = torch.tensor([[6.0, 6.0, 7.0, 7.0]], device=device)
    _, _, _, pos_tiny, _, _ = assign_fcos_targets(
        pts, strides, ranges, tiny_between_pts, torch.tensor([0], device=device), num_classes=2
    )
    assert not bool(pos_tiny.any().item())


@pytest.mark.unit
def test_non_max_suppression_contract_and_determinism(device: torch.device) -> None:
    boxes_list = [
        [0.0, 0.0, 10.0, 10.0],    # 0: cls 0, score 0.90
        [0.5, 0.5, 10.5, 10.5],    # 1: cls 1, score 0.85 -> survives class_aware
        [10.0, 10.0, 20.0, 20.0],  # 2: cls 0, score 0.80 -> disjoint
        [0.0, 0.0, 9.8, 9.8],      # 3: cls 0, score 0.80 -> suppressed by 0
        [10.0, 10.0, 20.0, 20.0],  # 4: cls 0, score 0.80 -> tie with 2; idx 2 wins
    ]
    scores_list = [0.90, 0.85, 0.80, 0.80, 0.80]
    labels_list = [0, 1, 0, 0, 0]

    boxes = torch.tensor(boxes_list, dtype=torch.float32, device=device)
    scores = torch.tensor(scores_list, dtype=torch.float32, device=device)
    labels = torch.tensor(labels_list, dtype=torch.int64, device=device)
    boxes_snapshot = boxes.clone()

    keep_aware = non_max_suppression(boxes, scores, labels, iou_threshold=0.5, class_aware=True)
    ref_aware = _python_reference_nms(
        boxes_list, scores_list, labels_list, iou_thresh=0.5, score_thresh=0.0, class_aware=True
    )
    # Global descending order across classes: [0, 1, 2], never class-grouped [0, 2, 1]
    assert keep_aware.dtype == torch.int64 and keep_aware.device == device
    assert keep_aware.tolist() == ref_aware == [0, 1, 2]
    assert torch.equal(boxes, boxes_snapshot)

    keep_agnostic = non_max_suppression(boxes, scores, None, iou_threshold=0.5, class_aware=False)
    ref_agnostic = _python_reference_nms(
        boxes_list, scores_list, None, iou_thresh=0.5, score_thresh=0.0, class_aware=False
    )
    assert keep_agnostic.tolist() == ref_agnostic == [0, 2]

    # Exact score_threshold retention & exact IoU == iou_threshold (0.5) retention
    exact_boxes = torch.tensor([[0.0, 0.0, 2.0, 2.0], [1.0, 0.0, 2.0, 2.0]], device=device)
    exact_scores = torch.tensor([0.7, 0.5], device=device)
    exact_labels = torch.tensor([0, 0], device=device)
    assert non_max_suppression(
        exact_boxes, exact_scores, exact_labels, iou_threshold=0.5, score_threshold=0.5
    ).tolist() == [0, 1]

    # Non-mutating clip_bounds BEFORE IoU: unclipped IoU=0.30, clipped IoU=0.60 > 0.5
    clip_b = torch.tensor([[0.0, 0.0, 10.0, 10.0], [4.0, 0.0, 20.0, 10.0]], device=device)
    clip_s = torch.tensor([0.9, 0.8], device=device)
    clip_l = torch.tensor([0, 0], device=device)
    clip_snap = clip_b.clone()
    # Unclipped IoU = (6*10)/(100+160-60) = 60/200 = 0.30 (kept at iou_thresh=0.5)
    assert non_max_suppression(clip_b, clip_s, clip_l, iou_threshold=0.5).tolist() == [0, 1]
    # Clipped to H=10, W=10 -> box 1 becomes [4,0,10,10], IoU = 60/100 = 0.60 > 0.5 -> suppressed!
    assert non_max_suppression(
        clip_b, clip_s, clip_l, iou_threshold=0.5, clip_bounds=(10.0, 10.0)
    ).tolist() == [0]
    assert torch.equal(clip_b, clip_snap)

    # Global pre_nms_topk and max_detections
    assert non_max_suppression(
        boxes, scores, labels, pre_nms_topk=2, class_aware=True
    ).tolist() == [0, 1]
    assert non_max_suppression(
        boxes, scores, labels, max_detections=2, class_aware=True
    ).tolist() == [0, 1]

    # Intra-device determinism
    assert torch.equal(
        non_max_suppression(boxes, scores, labels),
        non_max_suppression(boxes, scores, labels),
    )

    # Empty & invalid arguments
    empty_b = torch.empty((0, 4), device=device)
    empty_s = torch.empty((0,), device=device)
    empty_l = torch.empty((0,), dtype=torch.int64, device=device)
    assert non_max_suppression(empty_b, empty_s, empty_l).shape == (0,)
    assert (
        non_max_suppression(
            boxes, torch.full((5,), 0.05, device=device), labels, score_threshold=0.5
        ).shape
        == (0,)
    )

    with pytest.raises(UVMConfigError):
        non_max_suppression(boxes, scores, labels, iou_threshold=1.5)
    with pytest.raises(UVMConfigError):
        non_max_suppression(boxes, scores, labels, score_threshold=-0.1)
    with pytest.raises(UVMConfigError):
        non_max_suppression(boxes, scores, labels, pre_nms_topk=0)
    with pytest.raises(UVMConfigError):
        non_max_suppression(boxes, scores, None, class_aware=True)
    with pytest.raises(UVMNumericalError):
        non_max_suppression(
            boxes,
            torch.tensor([0.9, float("nan"), 0.5, 0.4, 0.3], device=device),
            labels,
        )


@pytest.mark.cuda
def test_nms_cpu_cuda_parity_away_from_boundary() -> None:
    torch.manual_seed(0)
    boxes = torch.cat(
        [
            torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 9.0, 9.0], [50.0, 50.0, 60.0, 60.0]]),
            torch.tensor([[51.0, 51.0, 61.0, 61.0], [20.0, 20.0, 30.0, 30.0]]),
        ]
    )
    scores = torch.tensor([0.95, 0.90, 0.85, 0.80, 0.80])
    labels = torch.tensor([0, 0, 1, 1, 2], dtype=torch.int64)

    cpu_keep = non_max_suppression(boxes, scores, labels, iou_threshold=0.5)
    cuda_keep = non_max_suppression(boxes.cuda(), scores.cuda(), labels.cuda(), iou_threshold=0.5)
    assert torch.equal(cpu_keep, cuda_keep.cpu())
