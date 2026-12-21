"""Stateless numerically stabilized loss operations.

Purpose & Math:
    Compute log-sum-exp stabilized ``log_softmax``, multi-class ``cross_entropy_loss``,
    overflow-safe ``binary_cross_entropy_with_logits``, ``sigmoid_focal_loss``, and
    ``giou_loss`` with upfront finite checks (``assert_finite``).

Precision Contract (Vision v0.2 Losses):
    - ``float16`` / ``bfloat16`` inputs promote calculations and reductions to
      ``float32`` and return ``float32`` loss outputs while preserving autograd
      gradients back to original low-precision inputs.
    - ``float32`` preserves ``float32``; ``float64`` preserves ``float64``.

Public Interfaces:
    ``log_softmax``, ``cross_entropy_loss``, ``binary_cross_entropy_with_logits``,
    ``sigmoid_focal_loss``, ``giou_loss``, and re-exported ``assert_finite``.
"""

from __future__ import annotations

import math

import torch

from uvm.core.device import ensure_same_device
from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMNumericalError,
    UVMShapeError,
)
from uvm.core.validation import assert_finite
from uvm.ops.boxes import safe_divide_positive, validate_xyxy_boxes


def log_softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Compute numerically stable log-softmax using the log-sum-exp identity.

    Args:
        logits: Floating-point input tensor.
        dim: Dimension along which log-softmax is computed.

    Returns:
        Tensor of log-probabilities with identical shape to ``logits``.

    Raises:
        UVMConfigError: If ``logits`` is not a floating-point tensor or ``dim`` is invalid.
        UVMShapeError: If ``logits`` is 0-D or ``dim`` is out of bounds.
        UVMNumericalError: If ``logits`` contains NaN or Inf values.
    """
    if not isinstance(logits, torch.Tensor):
        raise UVMConfigError(f"log_softmax() expects a torch.Tensor, got {type(logits).__name__}.")
    if not logits.is_floating_point():
        raise UVMConfigError(
            f"log_softmax() requires a floating-point tensor, got {logits.dtype}."
        )
    if logits.ndim == 0:
        raise UVMShapeError("log_softmax() cannot operate on a 0-D scalar tensor.")
    if isinstance(dim, bool) or not isinstance(dim, int):
        raise UVMConfigError(f"dim must be an int, got {dim!r}.")
    norm_dim = dim if dim >= 0 else logits.ndim + dim
    if not (0 <= norm_dim < logits.ndim):
        raise UVMShapeError(f"dim {dim} out of range for shape {tuple(logits.shape)}.")
    if logits.shape[norm_dim] == 0:
        raise UVMShapeError(f"log_softmax() cannot reduce empty dimension {norm_dim}.")

    assert_finite(logits, name="logits")
    max_val = logits.amax(dim=norm_dim, keepdim=True)
    shifted = logits - max_val
    log_sum_exp = torch.log(torch.sum(torch.exp(shifted), dim=norm_dim, keepdim=True))
    return shifted - log_sum_exp


def cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute multi-class cross-entropy loss from raw unnormalized logits.

    Args:
        logits: Unnormalized class scores of shape ``(N, C)`` with ``N >= 1, C >= 1``.
        targets: Integer ground-truth class indices of shape ``(N,)`` with ``0 <= y < C``.
        reduction: Loss reduction mode (``"mean"``, ``"sum"``, or ``"none"``).

    Returns:
        Scalar loss for ``"mean"``/``"sum"``, or 1D tensor of shape ``(N,)`` for ``"none"``.
        ``float16``/``bfloat16`` inputs are calculated and reduced in ``float32`` and return
        ``float32`` outputs; ``float32`` and ``float64`` preserve their dtypes.

    Raises:
        UVMConfigError: If dtypes or ``reduction`` mode are invalid.
        UVMShapeError: If ``logits`` or ``targets`` shapes do not match ``(N, C)`` and ``(N,)``.
        UVMDataValidationError: If target class indices are outside ``[0, C)``.
        UVMNumericalError: If logits or computed loss values contain NaN or Inf.
    """
    if not isinstance(logits, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise UVMConfigError("cross_entropy_loss() expects torch.Tensor inputs.")
    if not logits.is_floating_point():
        raise UVMConfigError(
            f"cross_entropy_loss() requires floating-point logits, got {logits.dtype}."
        )
    if targets.is_floating_point() or targets.dtype == torch.bool:
        raise UVMConfigError(
            f"cross_entropy_loss() requires integer targets, got {targets.dtype}."
        )
    if logits.ndim != 2:
        raise UVMShapeError(
            f"cross_entropy_loss() expects 2D logits (N, C), got {tuple(logits.shape)}."
        )
    if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
        raise UVMShapeError(
            f"cross_entropy_loss() targets shape mismatch: expected ({logits.shape[0]},), "
            f"got {tuple(targets.shape)}."
        )
    if logits.shape[0] == 0 or logits.shape[1] == 0:
        raise UVMShapeError(
            f"cross_entropy_loss() requires non-empty batch and classes, got {tuple(logits.shape)}."
        )
    if reduction not in {"mean", "sum", "none"}:
        raise UVMConfigError(
            f"Unsupported reduction {reduction!r}; expected 'mean', 'sum', or 'none'."
        )

    ensure_same_device(logits, targets)
    num_classes = logits.shape[1]
    min_target = int(targets.min().item())
    max_target = int(targets.max().item())
    if min_target < 0 or max_target >= num_classes:
        raise UVMDataValidationError(
            f"Target class index out of range [0, {num_classes}): "
            f"observed min={min_target}, max={max_target}."
        )

    compute_dtype = _loss_compute_dtype(logits.dtype)
    log_probs = log_softmax(logits.to(dtype=compute_dtype), dim=1)
    nll = -torch.gather(log_probs, dim=1, index=targets.long().unsqueeze(1)).squeeze(1)

    if reduction == "none":
        return assert_finite(nll, name="cross_entropy_loss")
    if reduction == "sum":
        return assert_finite(nll.sum(), name="cross_entropy_loss")
    return assert_finite(nll.mean(), name="cross_entropy_loss")


def _loss_compute_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return dtype


def _broadcast_mask_shape(
    target_shape: tuple[int, ...],
    mask_shape: tuple[int, ...],
) -> tuple[int, ...] | None:
    if len(mask_shape) > len(target_shape):
        return None
    padded = (1,) * (len(target_shape) - len(mask_shape)) + mask_shape
    out: list[int] = []
    for t_dim, m_dim in zip(target_shape, padded, strict=True):
        if m_dim == t_dim or m_dim == 1:
            out.append(t_dim)
        else:
            return None
    return tuple(out)


def _validate_bce_or_focal_inputs(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor | None,
    reduction: str,
    op_name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.dtype]:
    if not isinstance(logits, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise UVMConfigError(f"{op_name}() expects torch.Tensor inputs.")
    if not logits.is_floating_point():
        raise UVMConfigError(
            f"{op_name}() requires floating-point logits, got {logits.dtype}."
        )
    if not targets.is_floating_point():
        raise UVMConfigError(
            f"{op_name}() requires floating-point targets in [0, 1], got {targets.dtype}."
        )
    if logits.shape != targets.shape:
        raise UVMShapeError(
            f"{op_name}() shape mismatch: logits {tuple(logits.shape)} vs "
            f"targets {tuple(targets.shape)}."
        )
    if logits.numel() == 0:
        raise UVMShapeError(f"{op_name}() cannot operate on empty tensors.")
    if reduction not in {"none", "mean", "sum"}:
        raise UVMConfigError(
            f"Unsupported reduction {reduction!r}; expected 'mean', 'sum', or 'none'."
        )

    ensure_same_device(logits, targets)
    assert_finite(logits, name="logits")
    assert_finite(targets, name="targets")

    min_t = float(targets.min().item())
    max_t = float(targets.max().item())
    if min_t < 0.0 or max_t > 1.0:
        raise UVMDataValidationError(
            f"{op_name}() requires targets in [0, 1], observed min={min_t}, max={max_t}."
        )

    expanded_mask: torch.Tensor | None = None
    if valid_mask is not None:
        if not isinstance(valid_mask, torch.Tensor):
            raise UVMConfigError(
                f"valid_mask must be a torch.Tensor or None, got {type(valid_mask).__name__}."
            )
        if valid_mask.dtype != torch.bool:
            raise UVMConfigError(
                f"valid_mask requires dtype torch.bool, got {valid_mask.dtype}."
            )
        ensure_same_device(logits, valid_mask)
        target_shape = tuple(int(dim) for dim in logits.shape)
        mask_shape = tuple(int(dim) for dim in valid_mask.shape)
        if _broadcast_mask_shape(target_shape, mask_shape) != target_shape:
            raise UVMShapeError(
                f"valid_mask shape {tuple(valid_mask.shape)} is not broadcastable to "
                f"logits shape {tuple(logits.shape)}."
            )
        expanded_mask = valid_mask.expand(logits.shape)

    out_dtype = _loss_compute_dtype(torch.promote_types(logits.dtype, targets.dtype))
    return logits.to(dtype=out_dtype), targets.to(dtype=out_dtype), expanded_mask, out_dtype


def binary_cross_entropy_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    reduction: str = "mean",
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute numerically stable binary cross-entropy loss from raw logits."""
    z, y, mask, out_dtype = _validate_bce_or_focal_inputs(
        logits, targets, valid_mask, reduction, "binary_cross_entropy_with_logits"
    )
    loss = torch.clamp_min(z, 0.0) - z * y + torch.log1p(torch.exp(-torch.abs(z)))
    if mask is not None:
        zero_elem = torch.zeros_like(loss)
        loss = torch.where(mask, loss, zero_elem)
        valid_count = int(mask.sum().item())
        if valid_count == 0:
            if reduction == "none":
                return (0.0 * z).to(dtype=out_dtype)
            return (0.0 * z.sum()).to(dtype=out_dtype)
    else:
        valid_count = loss.numel()

    if reduction == "none":
        return assert_finite(loss, name="binary_cross_entropy_with_logits")
    if reduction == "sum":
        return assert_finite(loss.sum(), name="binary_cross_entropy_with_logits")
    return assert_finite(loss.sum() / float(valid_count), name="binary_cross_entropy_with_logits")


def _validate_focal_normalizer(
    normalizer: float | int | torch.Tensor | None,
    logits: torch.Tensor,
    compute_dtype: torch.dtype,
) -> float | torch.Tensor | None:
    if normalizer is None:
        return None
    if isinstance(normalizer, torch.Tensor):
        if normalizer.ndim != 0:
            raise UVMShapeError(
                f"normalizer tensor must be 0-D scalar, got shape {tuple(normalizer.shape)}."
            )
        if normalizer.dtype == torch.bool:
            raise UVMConfigError("normalizer cannot have dtype torch.bool.")
        ensure_same_device(logits, normalizer)
        norm_scalar = normalizer.to(dtype=compute_dtype)
        assert_finite(norm_scalar, name="normalizer")
        if float(norm_scalar.item()) < 1.0:
            raise UVMConfigError(
                f"normalizer must be >= 1.0, got {float(norm_scalar.item())!r}."
            )
        return norm_scalar

    if isinstance(normalizer, bool) or not isinstance(normalizer, (int, float)):
        raise UVMConfigError(
            f"normalizer must be a float/int/0-D Tensor >= 1.0, got {normalizer!r}."
        )
    norm_val = float(normalizer)
    if not math.isfinite(norm_val):
        raise UVMNumericalError(f"normalizer must be finite, got {normalizer!r}.")
    if norm_val < 1.0:
        raise UVMConfigError(f"normalizer must be >= 1.0, got {normalizer!r}.")
    return norm_val


def sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    alpha: float | None = 0.25,
    gamma: float = 2.0,
    reduction: str = "mean",
    valid_mask: torch.Tensor | None = None,
    normalizer: float | int | torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute RetinaNet/FCOS sigmoid focal loss with ignore-mask and normalizer support."""
    z, y, mask, out_dtype = _validate_bce_or_focal_inputs(
        logits, targets, valid_mask, reduction, "sigmoid_focal_loss"
    )
    if alpha is not None:
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            raise UVMConfigError(f"alpha must be None or a float in [0, 1], got {alpha!r}.")
        alpha_val: float | None = float(alpha)
        assert alpha_val is not None
        if not math.isfinite(alpha_val) or alpha_val < 0.0 or alpha_val > 1.0:
            raise UVMConfigError(f"alpha must be finite and in [0, 1], got {alpha!r}.")
    else:
        alpha_val = None

    if isinstance(gamma, bool) or not isinstance(gamma, (int, float)):
        raise UVMConfigError(f"gamma must be a finite float >= 0, got {gamma!r}.")
    gamma_val = float(gamma)
    if not math.isfinite(gamma_val) or gamma_val < 0.0:
        raise UVMConfigError(f"gamma must be finite and >= 0, got {gamma!r}.")

    norm_val = _validate_focal_normalizer(normalizer, logits, out_dtype)
    if norm_val is not None and reduction != "sum":
        raise UVMConfigError(
            f"normalizer is only supported with reduction='sum', got reduction={reduction!r}."
        )

    bce = torch.clamp_min(z, 0.0) - z * y + torch.log1p(torch.exp(-torch.abs(z)))
    p = torch.sigmoid(z)
    p_t = y * p + (1.0 - y) * (1.0 - p)
    modulating = torch.clamp_min(1.0 - p_t, 0.0).pow(gamma_val)
    if alpha_val is not None:
        alpha_t = y * alpha_val + (1.0 - y) * (1.0 - alpha_val)
        loss = alpha_t * modulating * bce
    else:
        loss = modulating * bce

    if mask is not None:
        loss = torch.where(mask, loss, torch.zeros_like(loss))
        valid_count = int(mask.sum().item())
        if valid_count == 0:
            if reduction == "none":
                return (0.0 * z).to(dtype=out_dtype)
            return (0.0 * z.sum()).to(dtype=out_dtype)
    else:
        valid_count = loss.numel()

    if reduction == "none":
        return assert_finite(loss, name="sigmoid_focal_loss")
    if reduction == "sum":
        total = loss.sum()
        if norm_val is not None:
            total = total / norm_val
        return assert_finite(total, name="sigmoid_focal_loss")
    return assert_finite(loss.sum() / float(valid_count), name="sigmoid_focal_loss")


def giou_loss(
    pred_boxes: torch.Tensor,
    target_boxes: torch.Tensor,
    *,
    reduction: str = "mean",
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute Generalized IoU loss ``1.0 - GIoU`` for aligned ``xyxy`` boxes."""
    validate_xyxy_boxes(pred_boxes, name="pred_boxes", require_2d=False)
    validate_xyxy_boxes(target_boxes, name="target_boxes", require_2d=False)
    if pred_boxes.shape != target_boxes.shape:
        raise UVMShapeError(
            f"giou_loss() shape mismatch: pred_boxes {tuple(pred_boxes.shape)} vs "
            f"target_boxes {tuple(target_boxes.shape)}."
        )
    if reduction not in {"none", "mean", "sum"}:
        raise UVMConfigError(
            f"Unsupported reduction {reduction!r}; expected 'mean', 'sum', or 'none'."
        )
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise UVMConfigError(f"eps must be finite and > 0, got {eps!r}.")
    eps_val = float(eps)
    if not math.isfinite(eps_val) or eps_val <= 0.0:
        raise UVMConfigError(f"eps must be finite and > 0, got {eps!r}.")

    ensure_same_device(pred_boxes, target_boxes)
    out_dtype = _loss_compute_dtype(torch.promote_types(pred_boxes.dtype, target_boxes.dtype))
    p = pred_boxes.to(dtype=out_dtype)
    g = target_boxes.to(dtype=out_dtype)

    if p.numel() == 0:
        if reduction == "none":
            return torch.empty(p.shape[:-1], dtype=out_dtype, device=p.device)
        return (0.0 * p.sum()).to(dtype=out_dtype)

    area_p = (p[..., 2] - p[..., 0]) * (p[..., 3] - p[..., 1])
    area_g = (g[..., 2] - g[..., 0]) * (g[..., 3] - g[..., 1])

    inter_lt = torch.maximum(p[..., :2], g[..., :2])
    inter_rb = torch.minimum(p[..., 2:], g[..., 2:])
    inter_wh = torch.clamp_min(inter_rb - inter_lt, 0.0)
    inter = inter_wh[..., 0] * inter_wh[..., 1]
    union = torch.clamp_min(area_p + area_g - inter, 0.0)

    enc_lt = torch.minimum(p[..., :2], g[..., :2])
    enc_rb = torch.maximum(p[..., 2:], g[..., 2:])
    enc_wh = torch.clamp_min(enc_rb - enc_lt, 0.0)
    enc_area = enc_wh[..., 0] * enc_wh[..., 1]

    iou = safe_divide_positive(inter, union)
    enclosing_slack = torch.clamp_min(enc_area - union, 0.0)
    giou = iou - safe_divide_positive(enclosing_slack, enc_area)
    loss = 1.0 - giou

    if reduction == "none":
        return assert_finite(loss, name="giou_loss")
    if reduction == "sum":
        return assert_finite(loss.sum(), name="giou_loss")
    return assert_finite(loss.mean(), name="giou_loss")


def _prepare_masked_regression_tensors(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None,
    *,
    op_name: str,
    reduction: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.dtype]:
    if not isinstance(preds, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise UVMConfigError(f"{op_name}() expects torch.Tensor preds and targets.")
    if not preds.is_floating_point() or not targets.is_floating_point():
        raise UVMConfigError(
            f"{op_name}() requires floating-point tensors, got {preds.dtype} and {targets.dtype}."
        )
    if preds.shape != targets.shape:
        raise UVMShapeError(
            f"{op_name}() preds shape {tuple(preds.shape)} mismatches "
            f"targets {tuple(targets.shape)}."
        )
    if preds.numel() == 0:
        raise UVMShapeError(f"{op_name}() cannot operate on empty tensors {tuple(preds.shape)}.")
    if reduction not in {"mean", "sum", "none"}:
        raise UVMConfigError(
            f"Unsupported reduction {reduction!r}; expected 'mean', 'sum', or 'none'."
        )
    ensure_same_device(preds, targets)
    compute_dtype = _loss_compute_dtype(torch.promote_types(preds.dtype, targets.dtype))

    mask_bool: torch.Tensor | None = None
    if mask is not None:
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
            raise UVMConfigError(f"{op_name}() mask must be a bool torch.Tensor or None.")
        ensure_same_device(preds, mask)
        b_shape = _broadcast_mask_shape(tuple(preds.shape), tuple(mask.shape))
        if b_shape is None:
            raise UVMShapeError(
                f"{op_name}() mask shape {tuple(mask.shape)} is not broadcastable to "
                f"{tuple(preds.shape)}."
            )
        mask_bool = mask.reshape(b_shape).expand_as(preds)
        if bool(mask_bool.any().item()):
            assert_finite(preds[mask_bool], name=f"{op_name}.preds")
            assert_finite(targets[mask_bool], name=f"{op_name}.targets")
        p_work = torch.where(mask_bool, preds.to(dtype=compute_dtype), 0.0)
        t_work = torch.where(mask_bool, targets.to(dtype=compute_dtype), 0.0)
    else:
        assert_finite(preds, name=f"{op_name}.preds")
        assert_finite(targets, name=f"{op_name}.targets")
        p_work = preds.to(dtype=compute_dtype)
        t_work = targets.to(dtype=compute_dtype)
    return p_work, t_work, mask_bool, compute_dtype


def _reduce_masked_loss(
    elem_loss: torch.Tensor,
    mask_bool: torch.Tensor | None,
    *,
    reduction: str,
    op_name: str,
) -> torch.Tensor:
    if mask_bool is not None:
        masked = torch.where(mask_bool, elem_loss, 0.0)
        if reduction == "none":
            return assert_finite(masked, name=op_name)
        if reduction == "sum":
            return assert_finite(masked.sum(), name=op_name)
        valid_count = int(mask_bool.sum().item())
        if valid_count == 0:
            return assert_finite(masked.sum() * 0.0, name=op_name)
        return assert_finite(masked.sum() / float(valid_count), name=op_name)
    if reduction == "none":
        return assert_finite(elem_loss, name=op_name)
    if reduction == "sum":
        return assert_finite(elem_loss.sum(), name=op_name)
    return assert_finite(elem_loss.mean(), name=op_name)


def mse_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute Mean Squared Error loss with optional boolean validity mask."""
    p_work, t_work, mask_bool, _ = _prepare_masked_regression_tensors(
        preds, targets, mask, op_name="mse_loss", reduction=reduction
    )
    diff = p_work - t_work
    return _reduce_masked_loss(diff * diff, mask_bool, reduction=reduction, op_name="mse_loss")


def l1_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute L1 (Mean Absolute Error) loss with optional boolean validity mask."""
    p_work, t_work, mask_bool, _ = _prepare_masked_regression_tensors(
        preds, targets, mask, op_name="l1_loss", reduction=reduction
    )
    return _reduce_masked_loss(
        torch.abs(p_work - t_work), mask_bool, reduction=reduction, op_name="l1_loss"
    )


def huber_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    *,
    delta: float = 1.0,
    mask: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute Huber (Smooth L1) loss with threshold ``delta > 0`` and optional mask."""
    if isinstance(delta, bool) or not isinstance(delta, (int, float)):
        raise UVMConfigError(f"huber_loss() delta must be finite float > 0, got {delta!r}.")
    delta_f = float(delta)
    if not math.isfinite(delta_f) or delta_f <= 0.0:
        raise UVMConfigError(f"huber_loss() delta must be finite float > 0, got {delta!r}.")
    p_work, t_work, mask_bool, _ = _prepare_masked_regression_tensors(
        preds, targets, mask, op_name="huber_loss", reduction=reduction
    )
    abs_err = torch.abs(p_work - t_work)
    quad = 0.5 * abs_err * abs_err
    lin = delta_f * (abs_err - 0.5 * delta_f)
    elem = torch.where(abs_err <= delta_f, quad, lin)
    return _reduce_masked_loss(elem, mask_bool, reduction=reduction, op_name="huber_loss")


def _validate_segmentation_inputs(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int,
    op_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(logits, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise UVMConfigError(f"{op_name}() expects torch.Tensor logits and targets.")
    if not logits.is_floating_point():
        raise UVMConfigError(
            f"{op_name}() requires floating-point logits, got {logits.dtype}."
        )
    if targets.is_floating_point() or targets.dtype == torch.bool:
        raise UVMConfigError(
            f"{op_name}() requires integer targets, got {targets.dtype}."
        )
    if logits.ndim != 4:
        raise UVMShapeError(
            f"{op_name}() expects 4D logits (N, C, H, W), got {tuple(logits.shape)}."
        )
    n, c, h, w = logits.shape
    if n == 0 or c == 0 or h == 0 or w == 0:
        raise UVMShapeError(
            f"{op_name}() requires non-empty (N, C, H, W), got {tuple(logits.shape)}."
        )
    if targets.ndim != 3 or tuple(targets.shape) != (n, h, w):
        raise UVMShapeError(
            f"{op_name}() targets shape mismatch: expected {(n, h, w)}, got {tuple(targets.shape)}."
        )
    if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
        raise UVMConfigError(f"{op_name}() ignore_index must be an int, got {ignore_index!r}.")
    if 0 <= ignore_index < c:
        raise UVMConfigError(
            f"{op_name}() ignore_index={ignore_index} cannot overlap valid class range [0, {c})."
        )
    ensure_same_device(logits, targets)
    valid_mask = targets != ignore_index
    if bool(valid_mask.any().item()):
        valid_vals = targets[valid_mask]
        min_v = int(valid_vals.min().item())
        max_v = int(valid_vals.max().item())
        if min_v < 0 or max_v >= c:
            raise UVMDataValidationError(
                f"{op_name}() target class index out of range [0, {c}) "
                f"(excluding ignore_index={ignore_index}): observed min={min_v}, max={max_v}."
            )
    return valid_mask, targets.long()


def pixel_cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = 255,
    class_weights: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute pixel-wise multi-class cross-entropy over ``(N, C, H, W)`` logits."""
    if reduction not in {"mean", "sum", "none"}:
        raise UVMConfigError(
            f"Unsupported reduction {reduction!r}; expected 'mean', 'sum', or 'none'."
        )
    valid_mask, targets_long = _validate_segmentation_inputs(
        logits, targets, ignore_index=ignore_index, op_name="pixel_cross_entropy_loss"
    )
    compute_dtype = _loss_compute_dtype(logits.dtype)
    log_probs = log_softmax(logits.to(dtype=compute_dtype), dim=1)

    safe_targets = torch.where(valid_mask, targets_long, 0)
    nll = -torch.gather(log_probs, dim=1, index=safe_targets.unsqueeze(1)).squeeze(1)

    if class_weights is not None:
        if not isinstance(class_weights, torch.Tensor) or not class_weights.is_floating_point():
            raise UVMConfigError("class_weights must be a floating-point torch.Tensor or None.")
        ensure_same_device(logits, class_weights)
        if class_weights.ndim != 1 or class_weights.shape[0] != logits.shape[1]:
            raise UVMShapeError(
                f"class_weights shape mismatch: expected ({logits.shape[1]},), "
                f"got {tuple(class_weights.shape)}."
            )
        assert_finite(class_weights, name="class_weights")
        if bool((class_weights < 0).any().item()):
            raise UVMDataValidationError("class_weights must be non-negative.")
        w_work = class_weights.to(dtype=compute_dtype)
        pix_w = torch.where(valid_mask, w_work[safe_targets], 0.0)
        weighted_nll = nll * pix_w
        if reduction == "none":
            return assert_finite(weighted_nll, name="pixel_cross_entropy_loss")
        if reduction == "sum":
            return assert_finite(weighted_nll.sum(), name="pixel_cross_entropy_loss")
        denom = pix_w.sum()
        if float(denom.item()) <= 0.0:
            return assert_finite(weighted_nll.sum() * 0.0, name="pixel_cross_entropy_loss")
        return assert_finite(weighted_nll.sum() / denom, name="pixel_cross_entropy_loss")

    masked_nll = torch.where(valid_mask, nll, 0.0)
    if reduction == "none":
        return assert_finite(masked_nll, name="pixel_cross_entropy_loss")
    if reduction == "sum":
        return assert_finite(masked_nll.sum(), name="pixel_cross_entropy_loss")
    valid_count = int(valid_mask.sum().item())
    if valid_count == 0:
        return assert_finite(masked_nll.sum() * 0.0, name="pixel_cross_entropy_loss")
    return assert_finite(masked_nll.sum() / float(valid_count), name="pixel_cross_entropy_loss")


def dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = 255,
    include_absent_classes: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute multi-class soft Dice loss with ignore-index and absent-class policy."""
    if not isinstance(include_absent_classes, bool):
        raise UVMConfigError("include_absent_classes must be a bool.")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise UVMConfigError(f"eps must be a finite float > 0, got {eps!r}.")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f <= 0.0:
        raise UVMConfigError(f"eps must be a finite float > 0, got {eps!r}.")

    valid_mask, targets_long = _validate_segmentation_inputs(
        logits, targets, ignore_index=ignore_index, op_name="dice_loss"
    )
    compute_dtype = _loss_compute_dtype(logits.dtype)
    probs = torch.exp(log_softmax(logits.to(dtype=compute_dtype), dim=1))

    valid_count = int(valid_mask.sum().item())
    if valid_count == 0:
        return assert_finite(probs.sum() * 0.0, name="dice_loss")

    safe_targets = torch.where(valid_mask, targets_long, 0)
    one_hot = torch.zeros_like(probs)
    one_hot.scatter_(1, safe_targets.unsqueeze(1), 1.0)
    mask_f = valid_mask.unsqueeze(1).to(dtype=compute_dtype)

    p_masked = probs * mask_f
    g_masked = one_hot * mask_f
    intersection = (p_masked * g_masked).sum(dim=(0, 2, 3))
    p_sum = p_masked.sum(dim=(0, 2, 3))
    g_sum = g_masked.sum(dim=(0, 2, 3))

    dice_per_class = (2.0 * intersection + eps_f) / (p_sum + g_sum + eps_f)
    if include_absent_classes:
        loss_val = 1.0 - dice_per_class.mean()
        return assert_finite(loss_val, name="dice_loss")

    present = g_sum > 0.0
    if not bool(present.any().item()):
        return assert_finite(probs.sum() * 0.0, name="dice_loss")
    loss_val = 1.0 - dice_per_class[present].mean()
    return assert_finite(loss_val, name="dice_loss")


__all__ = [
    "assert_finite",
    "binary_cross_entropy_with_logits",
    "cross_entropy_loss",
    "dice_loss",
    "giou_loss",
    "huber_loss",
    "l1_loss",
    "log_softmax",
    "mse_loss",
    "pixel_cross_entropy_loss",
    "sigmoid_focal_loss",
]
