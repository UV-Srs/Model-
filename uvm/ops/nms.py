"""Stateless deterministic Non-Maximum Suppression (NMS) operation.

Purpose & Contract:
    Greedy descending-score suppression over ``xyxy`` boxes preserving caller provenance:
    1. Validate tensors, thresholds, bounds, and finiteness upfront.
    2. Optionally clip a working copy of ``boxes`` to ``clip_bounds`` prior to area/IoU checks.
    3. Filter candidates with ``scores >= score_threshold`` preserving ascending original order.
    4. Globally sort candidates by descending score with ties broken stably by ascending
       original candidate index, then apply optional global ``pre_nms_topk``.
    5. Run sequential greedy suppression (``IoU > iou_threshold`` and matching label when
       ``class_aware=True``) in ``float32+`` without grouping results by class.
    6. Stop cleanly at optional global ``max_detections``.

Determinism Limitations:
    Strictly deterministic within CPU execution and strictly deterministic within CUDA
    execution for fixed inputs. Cross-device (CPU vs. CUDA) bit-for-bit parity holds away
    from suppression/score boundaries, but inputs with IoUs within floating-point ULP
    tolerance of ``iou_threshold`` are not guaranteed identical across different hardware.
"""

from __future__ import annotations

import math

import torch

from uvm.core.device import ensure_same_device
from uvm.core.exceptions import UVMConfigError, UVMDataValidationError, UVMShapeError
from uvm.core.validation import assert_finite
from uvm.ops.boxes import box_iou, validate_xyxy_boxes


def _validate_positive_optional_int(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise UVMConfigError(f"{name} must be None or an integer >= 1, got {value!r}.")
    return value


def _validate_clip_bounds(
    clip_bounds: tuple[float, float] | tuple[float, float, float, float] | None,
) -> tuple[float, float, float, float] | None:
    if clip_bounds is None:
        return None
    if not isinstance(clip_bounds, tuple):
        raise UVMConfigError(
            f"clip_bounds must be None, (H, W), or (xmin, ymin, xmax, ymax), got {clip_bounds!r}."
        )
    if len(clip_bounds) == 2:
        h, w = clip_bounds
        if (
            isinstance(h, bool)
            or isinstance(w, bool)
            or not isinstance(h, (int, float))
            or not isinstance(w, (int, float))
        ):
            raise UVMConfigError(f"clip_bounds (H, W) must contain numbers, got {clip_bounds!r}.")
        hf, wf = float(h), float(w)
        if not (math.isfinite(hf) and math.isfinite(wf)) or hf < 0.0 or wf < 0.0:
            raise UVMConfigError(
                f"clip_bounds (H, W) must be finite and >= 0, got {clip_bounds!r}."
            )
        return (0.0, 0.0, wf, hf)
    if len(clip_bounds) == 4:
        vals: list[float] = []
        for coord in clip_bounds:
            if isinstance(coord, bool) or not isinstance(coord, (int, float)):
                raise UVMConfigError(
                    "clip_bounds (xmin, ymin, xmax, ymax) must contain numbers, "
                    f"got {clip_bounds!r}."
                )
            fval = float(coord)
            if not math.isfinite(fval):
                raise UVMConfigError(
                    f"clip_bounds coordinates must be finite, got {clip_bounds!r}."
                )
            vals.append(fval)
        xmin, ymin, xmax, ymax = vals
        if xmax < xmin or ymax < ymin:
            raise UVMDataValidationError(
                f"clip_bounds requires xmax >= xmin and ymax >= ymin, got {clip_bounds!r}."
            )
        return (xmin, ymin, xmax, ymax)
    raise UVMConfigError(
        f"clip_bounds must have length 2 or 4 when provided, got {len(clip_bounds)}."
    )


def non_max_suppression(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.0,
    pre_nms_topk: int | None = None,
    max_detections: int | None = None,
    class_aware: bool = True,
    clip_bounds: tuple[float, float] | tuple[float, float, float, float] | None = None,
) -> torch.Tensor:
    """Perform greedy Non-Maximum Suppression and return kept indices in global score order.

    Args:
        boxes: Bounding boxes ``(M, 4)`` in ``xyxy`` format.
        scores: Detection scores ``(M,)``.
        labels: Optional integer class IDs ``(M,)``; required when ``class_aware=True``.
        iou_threshold: IoU suppression threshold in ``[0.0, 1.0]``.
        score_threshold: Minimum score filter in ``[0.0, inf)``.
        pre_nms_topk: Optional global candidate limit before IoU suppression.
        max_detections: Optional global maximum kept detections returned.
        class_aware: When ``True``, suppress only pairs sharing the same class label.
        clip_bounds: Optional ``(H, W)`` or ``(xmin, ymin, xmax, ymax)`` bounds applied
            non-mutatingly before IoU computation and suppression.

    Returns:
        1D ``torch.int64`` tensor of kept original candidate indices ``(K,)`` on
        ``boxes.device``, ordered globally by descending score with score ties broken
        by ascending original index.
    """
    validate_xyxy_boxes(boxes, name="boxes", require_2d=True)
    if not isinstance(scores, torch.Tensor):
        raise UVMConfigError(f"scores must be a torch.Tensor, got {type(scores).__name__}.")
    if not scores.is_floating_point():
        raise UVMConfigError(f"scores requires a floating-point tensor, got {scores.dtype}.")
    if scores.ndim != 1 or scores.shape[0] != boxes.shape[0]:
        raise UVMShapeError(
            f"scores must have shape ({boxes.shape[0]},), got {tuple(scores.shape)}."
        )
    ensure_same_device(boxes, scores)
    assert_finite(scores, name="scores")

    if not isinstance(class_aware, bool):
        raise UVMConfigError(f"class_aware must be a bool, got {class_aware!r}.")
    if class_aware and labels is None:
        raise UVMConfigError("labels must be provided when class_aware=True.")

    if labels is not None:
        if not isinstance(labels, torch.Tensor):
            raise UVMConfigError(f"labels must be a torch.Tensor, got {type(labels).__name__}.")
        if labels.is_floating_point() or labels.dtype == torch.bool:
            raise UVMConfigError(f"labels requires an integer dtype, got {labels.dtype}.")
        if labels.ndim != 1 or labels.shape[0] != boxes.shape[0]:
            raise UVMShapeError(
                f"labels must have shape ({boxes.shape[0]},), got {tuple(labels.shape)}."
            )
        ensure_same_device(boxes, labels)

    if isinstance(iou_threshold, bool) or not isinstance(iou_threshold, (int, float)):
        raise UVMConfigError(f"iou_threshold must be a float in [0, 1], got {iou_threshold!r}.")
    iou_thresh = float(iou_threshold)
    if not math.isfinite(iou_thresh) or iou_thresh < 0.0 or iou_thresh > 1.0:
        raise UVMConfigError(f"iou_threshold must be finite and in [0, 1], got {iou_threshold!r}.")

    if isinstance(score_threshold, bool) or not isinstance(score_threshold, (int, float)):
        raise UVMConfigError(
            f"score_threshold must be a finite float >= 0, got {score_threshold!r}."
        )
    score_thresh = float(score_threshold)
    if not math.isfinite(score_thresh) or score_thresh < 0.0:
        raise UVMConfigError(
            f"score_threshold must be finite and >= 0, got {score_threshold!r}."
        )

    topk = _validate_positive_optional_int(pre_nms_topk, "pre_nms_topk")
    max_det = _validate_positive_optional_int(max_detections, "max_detections")
    bounds = _validate_clip_bounds(clip_bounds)

    if boxes.shape[0] == 0:
        return torch.empty((0,), dtype=torch.int64, device=boxes.device)

    work_boxes = boxes
    if bounds is not None:
        xmin, ymin, xmax, ymax = bounds
        work_boxes = boxes.clone()
        work_boxes[:, 0] = torch.clamp(work_boxes[:, 0], min=xmin, max=xmax)
        work_boxes[:, 1] = torch.clamp(work_boxes[:, 1], min=ymin, max=ymax)
        work_boxes[:, 2] = torch.clamp(work_boxes[:, 2], min=xmin, max=xmax)
        work_boxes[:, 3] = torch.clamp(work_boxes[:, 3], min=ymin, max=ymax)

    cand_idx = torch.nonzero(scores >= score_thresh, as_tuple=False).squeeze(1)
    if cand_idx.numel() == 0:
        return torch.empty((0,), dtype=torch.int64, device=boxes.device)

    # cand_idx is ascending; stable=True preserves ascending orig_idx on ties.
    cand_scores = scores[cand_idx]
    sort_order = torch.argsort(cand_scores, descending=True, stable=True)
    ordered_idx = cand_idx[sort_order]
    if topk is not None and ordered_idx.shape[0] > topk:
        ordered_idx = ordered_idx[:topk]

    kept: list[torch.Tensor] = []
    remaining = ordered_idx
    while remaining.numel() > 0:
        current = remaining[0]
        kept.append(current)
        if max_det is not None and len(kept) >= max_det:
            break
        if remaining.numel() == 1:
            break

        rest = remaining[1:]
        ious = box_iou(work_boxes[current : current + 1], work_boxes[rest]).squeeze(0)
        suppressed = ious > iou_thresh
        if class_aware:
            assert labels is not None
            suppressed = suppressed & (labels[rest] == labels[current])
        remaining = rest[~suppressed]

    return torch.stack(kept).to(dtype=torch.int64)


__all__ = ["non_max_suppression"]
