"""Stateless affine linear transformation operations.

Purpose & Math:
    Compute ``y = x @ weight.T + bias`` with explicit rank, feature-dimension,
    and cross-tensor device validation.

Tensor Shapes:
    - ``x``: ``(..., in_features)`` with ``ndim >= 2``
    - ``weight``: ``(out_features, in_features)``
    - ``bias``: ``(out_features,)`` or ``None``
    - Output: ``(..., out_features)``

Public Interfaces:
    ``linear(x, weight, bias=None) -> torch.Tensor``

Dependencies:
    ``torch``, ``uvm.core.device``, ``uvm.core.exceptions``.

Error Conditions:
    Raises ``UVMConfigError``, ``UVMShapeError``, or ``UVMDeviceError``.

Known Limitations:
    Uses ``torch.matmul`` and ``torch.autograd`` for backward computation in ``v0.1.0``.
"""

from __future__ import annotations

import torch

from uvm.core.device import ensure_same_device
from uvm.core.exceptions import UVMConfigError, UVMShapeError


def linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute affine linear transformation ``y = x @ weight.T + bias``.

    Args:
        x: Input tensor of shape ``(..., in_features)`` with ``x.ndim >= 2``.
        weight: Weight matrix of shape ``(out_features, in_features)``.
        bias: Optional bias vector of shape ``(out_features,)``.

    Returns:
        Output tensor of shape ``(..., out_features)``.

    Raises:
        UVMConfigError: If tensor types or dtypes are incompatible.
        UVMShapeError: If tensor ranks or inner dimensions do not match.
    """
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise UVMConfigError("linear() requires torch.Tensor inputs for x and weight.")
    if not x.is_floating_point() or not weight.is_floating_point():
        raise UVMConfigError(
            f"linear() requires floating-point tensors, got x={x.dtype}, weight={weight.dtype}."
        )
    if x.ndim < 2:
        raise UVMShapeError(f"linear() expects x.ndim >= 2, got shape {tuple(x.shape)}.")
    if weight.ndim != 2:
        raise UVMShapeError(f"linear() expects 2D weight, got shape {tuple(weight.shape)}.")
    if x.shape[-1] != weight.shape[1]:
        raise UVMShapeError(
            f"linear() feature mismatch: x last dim {x.shape[-1]} != weight in_features "
            f"{weight.shape[1]}."
        )

    tensors = [x, weight]
    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            raise UVMConfigError("linear() bias must be a torch.Tensor or None.")
        if bias.ndim != 1 or bias.shape[0] != weight.shape[0]:
            raise UVMShapeError(
                f"linear() bias shape mismatch: expected ({weight.shape[0]},), "
                f"got {tuple(bias.shape)}."
            )
        tensors.append(bias)

    ensure_same_device(*tensors)
    output = torch.matmul(x, weight.t())
    if bias is not None:
        output = output + bias
    return output
