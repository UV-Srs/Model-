"""Stateless activation operations.

Purpose & Math:
    Compute elementwise ``ReLU(x) = max(0, x)`` via ``torch.clamp_min``.

Tensor Shapes:
    Arbitrary floating-point tensor shape ``(*) -> (*)``.

Public Interfaces:
    ``relu(x) -> torch.Tensor``

Dependencies:
    ``torch``, ``uvm.core.exceptions``.

Error Conditions:
    Raises ``UVMConfigError`` if ``x`` is not a floating-point ``torch.Tensor``.
"""

from __future__ import annotations

import torch

from uvm.core.exceptions import UVMConfigError


def relu(x: torch.Tensor) -> torch.Tensor:
    """Compute elementwise Rectified Linear Unit ``max(0, x)``.

    Args:
        x: Floating-point input tensor of arbitrary shape.

    Returns:
        Tensor of the same shape, dtype, and device as ``x``.

    Raises:
        UVMConfigError: If ``x`` is not a floating-point ``torch.Tensor``.
    """
    if not isinstance(x, torch.Tensor):
        raise UVMConfigError(f"relu() expects a torch.Tensor, got {type(x).__name__}.")
    if not x.is_floating_point():
        raise UVMConfigError(f"relu() expects a floating-point tensor, got {x.dtype}.")
    return torch.clamp_min(x, 0)
