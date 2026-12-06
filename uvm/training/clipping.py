"""Gradient clipping utilities with finite guards and diagnostic statistics.

Purpose & Math:
    Bound parameter gradient magnitudes in-place before optimizer updates without
    calling ``torch.nn.utils.clip_grad_*``:
    - ``clip_grad_norm_`` scales all present gradients uniformly when their global
      $L_p$ norm exceeds ``max_norm``.
    - ``clip_grad_value_`` clamps every gradient element into ``[-clip_value, clip_value]``.

Public Interfaces:
    ``GradNormStats``, ``GradValueStats``, ``clip_grad_norm_``, ``clip_grad_value_``.

Dependencies:
    ``math``, ``dataclasses``, ``collections.abc``, ``torch``, ``uvm.core.*``.

Error Conditions:
    Raises ``UVMConfigError`` on invalid thresholds, norm types, or parameter objects;
    raises ``UVMNumericalError`` when non-finite gradients are encountered and
    ``error_if_nonfinite=True``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch

from uvm.core.exceptions import UVMConfigError, UVMNumericalError
from uvm.core.module import UVMModule
from uvm.core.parameter import UVMParameter


@dataclass(frozen=True)
class GradNormStats:
    """Statistics returned by ``clip_grad_norm_``."""

    total_norm: float
    clipped_norm: float
    max_norm: float
    clip_coef: float
    clipped: bool
    num_parameters_with_grad: int
    num_parameters_skipped: int
    has_nonfinite: bool


@dataclass(frozen=True)
class GradValueStats:
    """Statistics returned by ``clip_grad_value_``."""

    clip_value: float
    max_abs_before: float
    max_abs_after: float
    num_clipped_elements: int
    total_elements: int
    clipped: bool
    num_parameters_with_grad: int
    num_parameters_skipped: int
    has_nonfinite: bool


def _collect_gradients(
    parameters: UVMModule | Iterable[UVMParameter],
) -> tuple[list[torch.Tensor], int]:
    if isinstance(parameters, UVMModule):
        param_iter: Iterable[UVMParameter] = parameters.parameters()
    else:
        param_iter = parameters

    grads: list[torch.Tensor] = []
    skipped = 0
    for idx, param in enumerate(param_iter):
        if not isinstance(param, UVMParameter):
            raise UVMConfigError(
                f"Gradient clipping expected UVMParameter items, got {type(param).__name__} "
                f"at index {idx}."
            )
        if not param.requires_grad or param.grad is None:
            skipped += 1
            continue
        grads.append(param.grad)
    return grads, skipped


def _validate_non_negative_threshold(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UVMConfigError(f"{name} must be a finite float >= 0, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise UVMConfigError(f"{name} must be finite and >= 0, got {value!r}.")
    return fval


def _validate_norm_type(norm_type: float) -> float:
    if isinstance(norm_type, bool) or not isinstance(norm_type, (int, float)):
        raise UVMConfigError(f"norm_type must be positive float or inf, got {norm_type!r}.")
    pval = float(norm_type)
    if math.isnan(pval) or pval <= 0.0:
        raise UVMConfigError(f"norm_type must be > 0 (or inf), got {norm_type!r}.")
    return pval


def _compute_global_norm(grads: list[torch.Tensor], norm_type: float) -> float:
    """Compute global norm cleanly without extra per-tensor GPU syncs when same-device."""
    first_device = grads[0].device
    same_device = all(g.device == first_device for g in grads)
    if math.isinf(norm_type):
        per_tensor = [g.detach().abs().max().to(dtype=torch.float64) for g in grads]
        if same_device:
            return float(torch.stack(per_tensor).max().item())
        return max(float(v.item()) for v in per_tensor)

    per_tensor = [
        torch.linalg.vector_norm(g.detach().to(dtype=torch.float64), ord=norm_type)
        for g in grads
    ]
    if same_device:
        return float(torch.linalg.vector_norm(torch.stack(per_tensor), ord=norm_type).item())
    cpu_norms = torch.tensor([float(v.item()) for v in per_tensor], dtype=torch.float64)
    return float(torch.linalg.vector_norm(cpu_norms, ord=norm_type).item())


def clip_grad_norm_(
    parameters: UVMModule | Iterable[UVMParameter],
    max_norm: float,
    norm_type: float = 2.0,
    *,
    error_if_nonfinite: bool = True,
) -> GradNormStats:
    """Clip gradients globally so their total ``norm_type`` norm is at most ``max_norm``.

    Args:
        parameters: ``UVMModule`` or iterable of ``UVMParameter``.
        max_norm: Maximum allowed global gradient norm (finite ``>= 0``).
        norm_type: Norm order (``> 0`` or ``float("inf")``).
        error_if_nonfinite: When ``True`` (default), raises ``UVMNumericalError``
            immediately if any gradient contains ``NaN`` or ``Inf`` before clipping.

    Returns:
        ``GradNormStats`` describing pre/post-clip norms and skipped parameter counts.
    """
    max_norm_val = _validate_non_negative_threshold(max_norm, "max_norm")
    p_val = _validate_norm_type(norm_type)
    if not isinstance(error_if_nonfinite, bool):
        raise UVMConfigError(
            f"error_if_nonfinite must be a bool, got {type(error_if_nonfinite).__name__}."
        )

    grads, skipped = _collect_gradients(parameters)
    if not grads:
        return GradNormStats(
            total_norm=0.0,
            clipped_norm=0.0,
            max_norm=max_norm_val,
            clip_coef=1.0,
            clipped=False,
            num_parameters_with_grad=0,
            num_parameters_skipped=skipped,
            has_nonfinite=False,
        )

    has_nonfinite = False
    for idx, grad in enumerate(grads):
        if not bool(torch.all(torch.isfinite(grad))):
            has_nonfinite = True
            if error_if_nonfinite:
                raise UVMNumericalError(
                    f"Non-finite gradient (NaN or Inf) detected during clip_grad_norm_ "
                    f"at active grad index {idx} (shape={tuple(grad.shape)})."
                )

    total_norm = _compute_global_norm(grads, p_val)
    if has_nonfinite or not math.isfinite(total_norm):
        return GradNormStats(
            total_norm=total_norm,
            clipped_norm=total_norm,
            max_norm=max_norm_val,
            clip_coef=1.0,
            clipped=False,
            num_parameters_with_grad=len(grads),
            num_parameters_skipped=skipped,
            has_nonfinite=True,
        )

    if total_norm > max_norm_val:
        clip_coef = max_norm_val / total_norm
        with torch.no_grad():
            for grad in grads:
                grad.mul_(clip_coef)
        clipped_norm = max_norm_val
        clipped = True
    else:
        clip_coef = 1.0
        clipped_norm = total_norm
        clipped = False

    return GradNormStats(
        total_norm=total_norm,
        clipped_norm=clipped_norm,
        max_norm=max_norm_val,
        clip_coef=clip_coef,
        clipped=clipped,
        num_parameters_with_grad=len(grads),
        num_parameters_skipped=skipped,
        has_nonfinite=False,
    )


def clip_grad_value_(
    parameters: UVMModule | Iterable[UVMParameter],
    clip_value: float,
    *,
    error_if_nonfinite: bool = True,
) -> GradValueStats:
    """Clamp all gradient elements in-place to ``[-clip_value, clip_value]``."""
    clip_val = _validate_non_negative_threshold(clip_value, "clip_value")
    if not isinstance(error_if_nonfinite, bool):
        raise UVMConfigError(
            f"error_if_nonfinite must be a bool, got {type(error_if_nonfinite).__name__}."
        )

    grads, skipped = _collect_gradients(parameters)
    if not grads:
        return GradValueStats(
            clip_value=clip_val,
            max_abs_before=0.0,
            max_abs_after=0.0,
            num_clipped_elements=0,
            total_elements=0,
            clipped=False,
            num_parameters_with_grad=0,
            num_parameters_skipped=skipped,
            has_nonfinite=False,
        )

    has_nonfinite = False
    for idx, grad in enumerate(grads):
        if not bool(torch.all(torch.isfinite(grad))):
            has_nonfinite = True
            if error_if_nonfinite:
                raise UVMNumericalError(
                    f"Non-finite gradient (NaN or Inf) detected during clip_grad_value_ "
                    f"at active grad index {idx} (shape={tuple(grad.shape)})."
                )

    if has_nonfinite:
        total_elems = sum(int(g.numel()) for g in grads)
        return GradValueStats(
            clip_value=clip_val,
            max_abs_before=float("nan"),
            max_abs_after=float("nan"),
            num_clipped_elements=0,
            total_elements=total_elems,
            clipped=False,
            num_parameters_with_grad=len(grads),
            num_parameters_skipped=skipped,
            has_nonfinite=True,
        )

    total_elems = 0
    num_clipped = 0
    max_before = 0.0
    max_after = 0.0
    with torch.no_grad():
        for grad in grads:
            abs_g = grad.detach().abs()
            tensor_max = float(abs_g.max().item())
            if tensor_max > max_before:
                max_before = tensor_max
            exceed_count = int((abs_g > clip_val).sum().item())
            num_clipped += exceed_count
            total_elems += int(grad.numel())
            if exceed_count > 0:
                grad.clamp_(min=-clip_val, max=clip_val)
            after_max = float(grad.detach().abs().max().item())
            if after_max > max_after:
                max_after = after_max

    return GradValueStats(
        clip_value=clip_val,
        max_abs_before=max_before,
        max_abs_after=max_after,
        num_clipped_elements=num_clipped,
        total_elements=total_elems,
        clipped=num_clipped > 0,
        num_parameters_with_grad=len(grads),
        num_parameters_skipped=skipped,
        has_nonfinite=False,
    )
