"""Stateless bounding-box geometry and pairwise overlap operations.

Purpose & Math:
    Provide validated, differentiable bounding-box area and pairwise overlap
    computations in canonical ``xyxy`` pixel/coordinate space:
    - ``box_area(boxes)``: ``(x2 - x1) * (y2 - y1)``
    - ``box_iou(boxes1, boxes2)``: intersection over union
    - ``box_ioa(boxes1, boxes2)``: intersection over ``boxes1`` area
    - ``generalized_box_iou(boxes1, boxes2)``: ``IoU - (area_C - union) / area_C``

Tensor Shapes:
    - ``box_area``: ``(..., 4) -> (...)``
    - ``box_iou``, ``box_ioa``, ``generalized_box_iou``:
      ``(N, 4), (M, 4) -> (N, M)``

Precision & Validation:
    ``float16`` and ``bfloat16`` box inputs promote to ``float32`` internally before
    area multiplications to avoid half-precision overflow (e.g. ``1024 * 1024 > 65504``),
    returning ``float32`` outputs. ``float32`` preserves ``float32`` and ``float64``
    preserves ``float64``. Caller tensors are never mutated.
"""

from __future__ import annotations

import math

import torch

from uvm.core.device import ensure_same_device
from uvm.core.exceptions import UVMConfigError, UVMDataValidationError, UVMShapeError
from uvm.core.validation import assert_finite


def _promote_box_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return dtype


def _validate_positive_eps(eps: float) -> float:
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise UVMConfigError(f"eps must be a finite float > 0, got {eps!r}.")
    eps_val = float(eps)
    if not math.isfinite(eps_val) or eps_val <= 0.0:
        raise UVMConfigError(f"eps must be finite and > 0, got {eps!r}.")
    return eps_val


def safe_divide_positive(numer: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
    """Compute scale-invariant ``numer / denom`` for ``denom > 0``, returning ``0.0`` otherwise."""
    valid = denom > 0.0
    safe_denom = torch.where(valid, denom, torch.ones_like(denom))
    return torch.where(valid, numer / safe_denom, torch.zeros_like(numer))


def validate_xyxy_boxes(
    boxes: torch.Tensor,
    *,
    name: str = "boxes",
    require_2d: bool = False,
) -> None:
    """Validate finite, non-inverted ``xyxy`` bounding-box tensor shapes and dtypes."""
    if not isinstance(boxes, torch.Tensor):
        raise UVMConfigError(f"{name} must be a torch.Tensor, got {type(boxes).__name__}.")
    if not boxes.is_floating_point():
        raise UVMConfigError(
            f"{name} requires a floating-point tensor, got {boxes.dtype}."
        )
    if require_2d:
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise UVMShapeError(
                f"{name} must have shape (N, 4), got {tuple(boxes.shape)}."
            )
    elif boxes.ndim < 1 or boxes.shape[-1] != 4:
        raise UVMShapeError(
            f"{name} must have shape (..., 4), got {tuple(boxes.shape)}."
        )

    assert_finite(boxes, name=name)
    if boxes.numel() > 0 and (
        bool(torch.any(boxes[..., 2] < boxes[..., 0]).item())
        or bool(torch.any(boxes[..., 3] < boxes[..., 1]).item())
    ):
        raise UVMDataValidationError(
            f"{name} contains inverted coordinates with x2 < x1 or y2 < y1."
        )


def _pairwise_overlap_components(
    boxes1: torch.Tensor,
    boxes2: torch.Tensor,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.dtype,
]:
    validate_xyxy_boxes(boxes1, name="boxes1", require_2d=True)
    validate_xyxy_boxes(boxes2, name="boxes2", require_2d=True)
    ensure_same_device(boxes1, boxes2)

    compute_dtype = _promote_box_dtype(torch.promote_types(boxes1.dtype, boxes2.dtype))
    b1 = boxes1.to(dtype=compute_dtype)
    b2 = boxes2.to(dtype=compute_dtype)

    area1 = (b1[:, 2] - b1[:, 0]) * (b1[:, 3] - b1[:, 1])
    area2 = (b2[:, 2] - b2[:, 0]) * (b2[:, 3] - b2[:, 1])

    lt = torch.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = torch.minimum(b1[:, None, 2:], b2[None, :, 2:])
    wh = torch.clamp_min(rb - lt, 0.0)
    inter = wh[..., 0] * wh[..., 1]
    union = torch.clamp_min(area1[:, None] + area2[None, :] - inter, 0.0)
    return b1, b2, area1, area2, inter, union, compute_dtype


def box_area(boxes: torch.Tensor) -> torch.Tensor:
    """Compute bounding-box areas ``(x2 - x1) * (y2 - y1)`` for ``xyxy`` boxes."""
    validate_xyxy_boxes(boxes, name="boxes", require_2d=False)
    compute_dtype = _promote_box_dtype(boxes.dtype)
    b = boxes.to(dtype=compute_dtype)
    return (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])


def box_iou(
    boxes1: torch.Tensor,
    boxes2: torch.Tensor,
    *,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute pairwise Intersection-over-Union ``(N, M)`` between ``xyxy`` box sets."""
    _validate_positive_eps(eps)
    _, _, _, _, inter, union, compute_dtype = _pairwise_overlap_components(boxes1, boxes2)
    if boxes1.shape[0] == 0 or boxes2.shape[0] == 0:
        return torch.empty(
            (boxes1.shape[0], boxes2.shape[0]), dtype=compute_dtype, device=boxes1.device
        )
    return safe_divide_positive(inter, union)


def box_ioa(
    boxes1: torch.Tensor,
    boxes2: torch.Tensor,
    *,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute pairwise Intersection-over-``boxes1``-Area ``(N, M)`` (e.g. detection vs crowd)."""
    _validate_positive_eps(eps)
    _, _, area1, _, inter, _, compute_dtype = _pairwise_overlap_components(boxes1, boxes2)
    if boxes1.shape[0] == 0 or boxes2.shape[0] == 0:
        return torch.empty(
            (boxes1.shape[0], boxes2.shape[0]), dtype=compute_dtype, device=boxes1.device
        )
    return safe_divide_positive(inter, area1[:, None])


def generalized_box_iou(
    boxes1: torch.Tensor,
    boxes2: torch.Tensor,
    *,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute pairwise Generalized IoU ``(N, M)`` in ``[-1, 1]`` for ``xyxy`` boxes."""
    _validate_positive_eps(eps)
    b1, b2, _, _, inter, union, compute_dtype = _pairwise_overlap_components(boxes1, boxes2)
    if boxes1.shape[0] == 0 or boxes2.shape[0] == 0:
        return torch.empty(
            (boxes1.shape[0], boxes2.shape[0]), dtype=compute_dtype, device=boxes1.device
        )

    iou = safe_divide_positive(inter, union)
    enc_lt = torch.minimum(b1[:, None, :2], b2[None, :, :2])
    enc_rb = torch.maximum(b1[:, None, 2:], b2[None, :, 2:])
    enc_wh = torch.clamp_min(enc_rb - enc_lt, 0.0)
    enc_area = enc_wh[..., 0] * enc_wh[..., 1]
    enclosing_slack = torch.clamp_min(enc_area - union, 0.0)
    return iou - safe_divide_positive(enclosing_slack, enc_area)


__all__ = [
    "box_area",
    "box_ioa",
    "box_iou",
    "generalized_box_iou",
    "safe_divide_positive",
    "validate_xyxy_boxes",
]
