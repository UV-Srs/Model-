"""Stateless FCOS-style anchor-free grid, encoding, decoding, and target-assignment ops.

Purpose & Math:
    - ``generate_grid_points``: pixel-space centers ``((x + 0.5) * s, (y + 0.5) * s)``
      in canonical level-major, row-major ``(level, y, x)`` order.
    - ``encode_fcos_targets`` / ``decode_fcos_boxes``: exact ``(l, t, r, b)`` distances
      from pixel points to ``xyxy`` boxes and inverse box reconstruction.
    - ``centerness_targets``: normalized ``sqrt(min/max)`` ratios along x and y axes.
    - ``assign_fcos_targets``: deterministic FCOS assignment with per-level stride
      ranges ``[m_low, m_high)``, optional center sampling, deterministic minimum-area
      lowest-GT-index tie-breaking, and unified ``gt_is_ignored`` ignore-masking.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from uvm.core.device import ensure_same_device, resolve_device
from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMShapeError,
)
from uvm.core.validation import assert_finite
from uvm.ops.boxes import safe_divide_positive, validate_xyxy_boxes


def generate_grid_points(
    feature_shapes: Sequence[tuple[int, int]],
    strides: Sequence[int | float] = (8, 16, 32),
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate concatenated pixel-space grid coordinates ``(A, 2)`` and strides ``(A,)``."""
    if not feature_shapes:
        raise UVMConfigError("feature_shapes must be a non-empty sequence of (H, W) pairs.")
    if len(feature_shapes) != len(strides):
        raise UVMConfigError(
            f"feature_shapes length ({len(feature_shapes)}) must match strides "
            f"length ({len(strides)})."
        )
    if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise UVMConfigError(f"dtype must be a supported floating-point dtype, got {dtype}.")

    resolved_device = resolve_device(device)
    point_chunks: list[torch.Tensor] = []
    stride_chunks: list[torch.Tensor] = []

    for level_idx, (shape_pair, raw_stride) in enumerate(zip(feature_shapes, strides, strict=True)):
        if not isinstance(shape_pair, tuple) or len(shape_pair) != 2:
            raise UVMConfigError(
                f"feature_shapes[{level_idx}] must be a (H, W) tuple, got {shape_pair!r}."
            )
        h, w = shape_pair
        if (
            isinstance(h, bool)
            or isinstance(w, bool)
            or not isinstance(h, int)
            or not isinstance(w, int)
            or h < 1
            or w < 1
        ):
            raise UVMShapeError(
                f"feature_shapes[{level_idx}] must contain integers >= 1, got {shape_pair!r}."
            )
        if isinstance(raw_stride, bool) or not isinstance(raw_stride, (int, float)):
            raise UVMConfigError(
                f"strides[{level_idx}] must be finite and > 0, got {raw_stride!r}."
            )
        stride = float(raw_stride)
        if not math.isfinite(stride) or stride <= 0.0:
            raise UVMConfigError(
                f"strides[{level_idx}] must be finite and > 0, got {raw_stride!r}."
            )

        ys = (torch.arange(h, device=resolved_device, dtype=torch.float32) + 0.5) * stride
        xs = (torch.arange(w, device=resolved_device, dtype=torch.float32) + 0.5) * stride
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        lvl_points = torch.stack((grid_x.reshape(-1), grid_y.reshape(-1)), dim=-1).to(dtype=dtype)
        lvl_strides = torch.full(
            (h * w,), stride, device=resolved_device, dtype=dtype
        )
        point_chunks.append(lvl_points)
        stride_chunks.append(lvl_strides)

    return torch.cat(point_chunks, dim=0), torch.cat(stride_chunks, dim=0)


def _validate_points_and_targets(
    points: torch.Tensor,
    tensor: torch.Tensor,
    *,
    points_name: str = "points",
    tensor_name: str,
    trailing_dim: int,
) -> None:
    if not isinstance(points, torch.Tensor) or not isinstance(tensor, torch.Tensor):
        raise UVMConfigError(f"{points_name} and {tensor_name} must be torch.Tensor inputs.")
    if not points.is_floating_point() or not tensor.is_floating_point():
        raise UVMConfigError(
            f"{points_name} and {tensor_name} require floating-point tensors, "
            f"got {points.dtype} and {tensor.dtype}."
        )
    if points.ndim < 2 or points.shape[-1] != 2:
        raise UVMShapeError(
            f"{points_name} must have shape (..., A, 2), got {tuple(points.shape)}."
        )
    if tensor.ndim < 2 or tensor.shape[-1] != trailing_dim:
        raise UVMShapeError(
            f"{tensor_name} must have shape (..., A, {trailing_dim}), got {tuple(tensor.shape)}."
        )
    if points.shape[-2] != tensor.shape[-2]:
        raise UVMShapeError(
            f"Point count mismatch between {points_name} {tuple(points.shape)} and "
            f"{tensor_name} {tuple(tensor.shape)}."
        )
    if points.ndim > 2 and points.shape[:-1] != tensor.shape[:-1]:
        raise UVMShapeError(
            f"Batch shape mismatch between {points_name} {tuple(points.shape)} and "
            f"{tensor_name} {tuple(tensor.shape)}."
        )
    ensure_same_device(points, tensor)
    assert_finite(points, name=points_name)
    assert_finite(tensor, name=tensor_name)


def encode_fcos_targets(points: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Encode aligned ``xyxy`` boxes relative to pixel points as ``(l, t, r, b)`` offsets."""
    _validate_points_and_targets(points, boxes, tensor_name="boxes", trailing_dim=4)
    validate_xyxy_boxes(boxes, name="boxes", require_2d=False)
    px = points[..., 0]
    py = points[..., 1]
    left = px - boxes[..., 0]
    top = py - boxes[..., 1]
    right = boxes[..., 2] - px
    bottom = boxes[..., 3] - py
    return torch.stack((left, top, right, bottom), dim=-1)


def decode_fcos_boxes(points: torch.Tensor, ltrb: torch.Tensor) -> torch.Tensor:
    """Decode ``(l, t, r, b)`` distances relative to ``points`` back into ``xyxy`` boxes."""
    _validate_points_and_targets(points, ltrb, tensor_name="ltrb", trailing_dim=4)
    px = points[..., 0]
    py = points[..., 1]
    x1 = px - ltrb[..., 0]
    y1 = py - ltrb[..., 1]
    x2 = px + ltrb[..., 2]
    y2 = py + ltrb[..., 3]
    return torch.stack((x1, y1, x2, y2), dim=-1)


def centerness_targets(ltrb: torch.Tensor, *, eps: float = 1e-7) -> torch.Tensor:
    """Compute exact FCOS centerness targets in ``[0, 1]`` for non-negative ``(l, t, r, b)``."""
    if not isinstance(ltrb, torch.Tensor):
        raise UVMConfigError(f"ltrb must be a torch.Tensor, got {type(ltrb).__name__}.")
    if not ltrb.is_floating_point():
        raise UVMConfigError(f"ltrb requires a floating-point tensor, got {ltrb.dtype}.")
    if ltrb.ndim < 1 or ltrb.shape[-1] != 4:
        raise UVMShapeError(f"ltrb must have shape (..., 4), got {tuple(ltrb.shape)}.")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise UVMConfigError(f"eps must be finite and > 0, got {eps!r}.")
    eps_val = float(eps)
    if not math.isfinite(eps_val) or eps_val <= 0.0:
        raise UVMConfigError(f"eps must be finite and > 0, got {eps!r}.")

    assert_finite(ltrb, name="ltrb")
    if ltrb.numel() > 0 and bool(torch.any(ltrb < 0.0).item()):
        raise UVMDataValidationError(
            "centerness_targets() requires non-negative (l, t, r, b) distances."
        )

    orig_dtype = ltrb.dtype
    compute_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
    dists = ltrb.to(dtype=compute_dtype)
    if dists.shape[-2 if dists.ndim >= 2 else 0] == 0:
        return torch.empty(dists.shape[:-1], dtype=orig_dtype, device=dists.device)

    lr_min = torch.minimum(dists[..., 0], dists[..., 2])
    lr_max = torch.maximum(dists[..., 0], dists[..., 2])
    tb_min = torch.minimum(dists[..., 1], dists[..., 3])
    tb_max = torch.maximum(dists[..., 1], dists[..., 3])
    lr_ratio = safe_divide_positive(lr_min, lr_max)
    tb_ratio = safe_divide_positive(tb_min, tb_max)
    ratio = torch.clamp(lr_ratio * tb_ratio, min=0.0, max=1.0)
    pos_ratio = ratio > 0.0
    safe_ratio = torch.where(pos_ratio, ratio, torch.ones_like(ratio))
    ctr = torch.where(pos_ratio, torch.sqrt(safe_ratio), torch.zeros_like(ratio))
    return ctr.to(dtype=orig_dtype)


def _validate_stride_ranges(
    stride_ranges: Sequence[tuple[float, float]],
    num_points: int,
) -> list[tuple[float, float]]:
    if not stride_ranges:
        raise UVMConfigError("stride_ranges must be non-empty.")
    validated: list[tuple[float, float]] = []
    for idx, pair in enumerate(stride_ranges):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise UVMConfigError(f"stride_ranges[{idx}] must be a 2-tuple, got {pair!r}.")
        low, high = pair
        if (
            isinstance(low, bool)
            or isinstance(high, bool)
            or not isinstance(low, (int, float))
            or not isinstance(high, (int, float))
        ):
            raise UVMConfigError(f"stride_ranges[{idx}] bounds must be numeric, got {pair!r}.")
        low_f, high_f = float(low), float(high)
        if not math.isfinite(low_f) or low_f < 0.0:
            raise UVMConfigError(
                f"stride_ranges[{idx}] lower bound must be finite >= 0, got {low!r}."
            )
        if math.isnan(high_f) or high_f <= low_f:
            raise UVMConfigError(f"stride_ranges[{idx}] requires upper > lower, got {pair!r}.")
        validated.append((low_f, high_f))
    if len(validated) != num_points and num_points == 0:
        raise UVMShapeError("points cannot be empty for assign_fcos_targets().")
    return validated


def assign_fcos_targets(
    points: torch.Tensor,
    point_strides: torch.Tensor,
    stride_ranges: Sequence[tuple[float, float]],
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    *,
    num_classes: int,
    gt_is_ignored: torch.Tensor | None = None,
    center_sampling_radius: float | None = 1.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assign single-image FCOS training targets deterministically with optional ignore masking.

    Args:
        points: Grid point centers ``(A, 2)`` in pixel coordinates ``(x, y)``.
        point_strides: Per-point stride ``(A,)`` matching the unique strides defined by
            ``stride_ranges`` ordering.
        stride_ranges: Sequence of ``(m_low, m_high)`` distance intervals, inclusive on
            ``m_low`` and exclusive on ``m_high``. Must match unique stride count in order.
        gt_boxes: Ground-truth boxes ``(M, 4)`` in ``xyxy`` pixel coordinates.
        gt_labels: Integer ground-truth class indices ``(M,)`` in ``[0, num_classes)``.
        num_classes: Total positive foreground class count ``>= 1``.
        gt_is_ignored: Optional boolean mask ``(M,)`` marking difficult/crowd ignored GTs.
        center_sampling_radius: Optional radius factor ``> 0`` multiplied by point stride.

    Returns:
        Tuple ``(cls_targets, reg_targets, ctr_targets, pos_mask, ignore_mask,
        matched_gt_indices)``:
        - ``cls_targets``: ``(A, num_classes)`` floating multi-class binary matrix
        - ``reg_targets``: ``(A, 4)`` floating ``(l, t, r, b)`` offsets (zeros on non-positives)
        - ``ctr_targets``: ``(A,)`` floating centerness targets (zeros on non-positives)
        - ``pos_mask``: ``(A,)`` boolean positive mask
        - ``ignore_mask``: ``(A,)`` boolean ignored-region mask (disjoint from ``pos_mask``)
        - ``matched_gt_indices``: ``(A,)`` ``int64`` assigned GT indices or ``-1``
    """
    if not isinstance(points, torch.Tensor) or not isinstance(point_strides, torch.Tensor):
        raise UVMConfigError("points and point_strides must be torch.Tensor inputs.")
    if not points.is_floating_point() or not point_strides.is_floating_point():
        raise UVMConfigError("points and point_strides must be floating-point tensors.")
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] == 0:
        raise UVMShapeError(
            f"points must have shape (A, 2) with A >= 1, got {tuple(points.shape)}."
        )
    num_points = points.shape[0]
    if point_strides.ndim != 1 or point_strides.shape[0] != num_points:
        raise UVMShapeError(
            f"point_strides must have shape ({num_points},), got {tuple(point_strides.shape)}."
        )
    ensure_same_device(points, point_strides)
    assert_finite(points, name="points")
    assert_finite(point_strides, name="point_strides")
    if bool(torch.any(point_strides <= 0.0).item()):
        raise UVMConfigError("point_strides entries must all be > 0.")

    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 1:
        raise UVMConfigError(f"num_classes must be an int >= 1, got {num_classes!r}.")
    if center_sampling_radius is not None:
        if isinstance(center_sampling_radius, bool) or not isinstance(
            center_sampling_radius, (int, float)
        ):
            raise UVMConfigError(
                "center_sampling_radius must be None or finite float > 0, "
                f"got {center_sampling_radius!r}."
            )
        radius_val = float(center_sampling_radius)
        if not math.isfinite(radius_val) or radius_val <= 0.0:
            raise UVMConfigError(
                f"center_sampling_radius must be finite and > 0, got {center_sampling_radius!r}."
            )
    else:
        radius_val = None

    ranges = _validate_stride_ranges(stride_ranges, num_points)
    unique_strides = torch.unique_consecutive(point_strides)
    if unique_strides.numel() != len(ranges):
        raise UVMConfigError(
            f"Number of stride_ranges ({len(ranges)}) must match consecutive level count "
            f"({unique_strides.numel()}) in point_strides."
        )

    validate_xyxy_boxes(gt_boxes, name="gt_boxes", require_2d=True)
    ensure_same_device(points, gt_boxes)
    num_gts = gt_boxes.shape[0]

    if not isinstance(gt_labels, torch.Tensor):
        raise UVMConfigError(f"gt_labels must be a torch.Tensor, got {type(gt_labels).__name__}.")
    if gt_labels.is_floating_point() or gt_labels.dtype == torch.bool:
        raise UVMConfigError(f"gt_labels requires an integer dtype, got {gt_labels.dtype}.")
    if gt_labels.ndim != 1 or gt_labels.shape[0] != num_gts:
        raise UVMShapeError(
            f"gt_labels must have shape ({num_gts},), got {tuple(gt_labels.shape)}."
        )
    ensure_same_device(points, gt_labels)

    if num_gts > 0:
        min_lbl = int(gt_labels.min().item())
        max_lbl = int(gt_labels.max().item())
        if min_lbl < 0 or max_lbl >= num_classes:
            raise UVMDataValidationError(
                f"gt_labels must be in [0, {num_classes}), observed [{min_lbl}, {max_lbl}]."
            )

    if gt_is_ignored is None:
        ignored_gt = torch.zeros((num_gts,), dtype=torch.bool, device=points.device)
    else:
        if not isinstance(gt_is_ignored, torch.Tensor):
            raise UVMConfigError(
                f"gt_is_ignored must be a torch.Tensor or None, got {type(gt_is_ignored).__name__}."
            )
        if gt_is_ignored.dtype != torch.bool:
            raise UVMConfigError(
                f"gt_is_ignored must have dtype torch.bool, got {gt_is_ignored.dtype}."
            )
        if gt_is_ignored.ndim != 1 or gt_is_ignored.shape[0] != num_gts:
            raise UVMShapeError(
                f"gt_is_ignored must have shape ({num_gts},), got {tuple(gt_is_ignored.shape)}."
            )
        ensure_same_device(points, gt_is_ignored)
        ignored_gt = gt_is_ignored

    out_dtype = points.dtype
    cls_targets = torch.zeros((num_points, num_classes), dtype=out_dtype, device=points.device)
    reg_targets = torch.zeros((num_points, 4), dtype=out_dtype, device=points.device)
    ctr_targets = torch.zeros((num_points,), dtype=out_dtype, device=points.device)
    pos_mask = torch.zeros((num_points,), dtype=torch.bool, device=points.device)
    ignore_mask = torch.zeros((num_points,), dtype=torch.bool, device=points.device)
    matched_gt_indices = torch.full((num_points,), -1, dtype=torch.int64, device=points.device)

    if num_gts == 0:
        return cls_targets, reg_targets, ctr_targets, pos_mask, ignore_mask, matched_gt_indices

    compute_dtype = torch.float32 if out_dtype in (torch.float16, torch.bfloat16) else out_dtype
    pts = points.to(dtype=compute_dtype)
    strides_c = point_strides.to(dtype=compute_dtype)
    boxes = gt_boxes.to(dtype=compute_dtype)

    px = pts[:, 0:1]
    py = pts[:, 1:2]
    left = px - boxes[None, :, 0]
    top = py - boxes[None, :, 1]
    right = boxes[None, :, 2] - px
    bottom = boxes[None, :, 3] - py
    ltrb_all = torch.stack((left, top, right, bottom), dim=-1)  # (A, M, 4)

    inside_full = (left > 0.0) & (top > 0.0) & (right > 0.0) & (bottom > 0.0)

    # Map each point to its per-level distance bounds [low, high).
    point_low = torch.empty((num_points,), dtype=compute_dtype, device=points.device)
    point_high = torch.empty((num_points,), dtype=compute_dtype, device=points.device)
    for level_stride, (low_b, high_b) in zip(unique_strides, ranges, strict=True):
        lvl_mask = point_strides == level_stride
        point_low[lvl_mask] = low_b
        point_high[lvl_mask] = high_b

    max_dist = torch.amax(ltrb_all, dim=-1)  # (A, M)
    in_range = (max_dist >= point_low[:, None]) & (max_dist < point_high[:, None])

    if radius_val is not None:
        cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
        cy = 0.5 * (boxes[:, 1] + boxes[:, 3])
        rad = strides_c[:, None] * radius_val
        x1_s = torch.maximum(boxes[None, :, 0], cx[None, :] - rad)
        y1_s = torch.maximum(boxes[None, :, 1], cy[None, :] - rad)
        x2_s = torch.minimum(boxes[None, :, 2], cx[None, :] + rad)
        y2_s = torch.minimum(boxes[None, :, 3], cy[None, :] + rad)
        eligible_spatial = (px > x1_s) & (py > y1_s) & (px < x2_s) & (py < y2_s)
    else:
        eligible_spatial = inside_full

    ordinary_mask = ~ignored_gt
    if bool(torch.any(ordinary_mask).item()):
        cand_pos = eligible_spatial & in_range & ordinary_mask[None, :]
        has_pos = torch.any(cand_pos, dim=1)
        if bool(torch.any(has_pos).item()):
            gt_areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])  # (M,)
            areas_grid = gt_areas[None, :].expand(num_points, num_gts)
            inf_fill = torch.full_like(areas_grid, float("inf"))
            masked_areas = torch.where(cand_pos, areas_grid, inf_fill)
            min_areas = torch.amin(masked_areas, dim=1, keepdim=True)
            is_min = cand_pos & (masked_areas == min_areas)
            # Deterministic equal-area tie-breaking: unique positive priority M - k
            # guarantees lowest GT index k wins without backend-dependent argmin ties.
            gt_priority = torch.arange(
                num_gts, 0, -1, dtype=torch.int64, device=points.device
            )[None, :]
            tie_scores = torch.where(is_min, gt_priority, torch.zeros_like(gt_priority))
            best_gt = torch.argmax(tie_scores, dim=1)

            pos_idx = torch.nonzero(has_pos, as_tuple=False).squeeze(1)
            chosen_gt = best_gt[pos_idx]
            chosen_ltrb = ltrb_all[pos_idx, chosen_gt].to(dtype=out_dtype)

            pos_mask[pos_idx] = True
            matched_gt_indices[pos_idx] = chosen_gt
            reg_targets[pos_idx] = chosen_ltrb
            ctr_targets[pos_idx] = centerness_targets(chosen_ltrb)
            cls_targets[pos_idx, gt_labels[chosen_gt].to(dtype=torch.int64)] = 1.0

    # Ignored GT points: any non-positive point strictly inside an ignored GT across levels.
    if bool(torch.any(ignored_gt).item()):
        inside_ignored = torch.any(inside_full & ignored_gt[None, :], dim=1)
        ignore_mask = (~pos_mask) & inside_ignored

    return cls_targets, reg_targets, ctr_targets, pos_mask, ignore_mask, matched_gt_indices


__all__ = [
    "assign_fcos_targets",
    "centerness_targets",
    "decode_fcos_boxes",
    "encode_fcos_targets",
    "generate_grid_points",
]
