"""Stateless activation operations.

Purpose & Math:
    Compute elementwise non-linear activations using elementary PyTorch tensor
    operations without calling ``torch.nn.*`` or ``torch.nn.functional.*``:
    - ``relu(x) = max(0, x)``
    - ``leaky_relu(x, negative_slope=0.01) = max(0, x) + negative_slope * min(0, x)``
    - ``silu(x) = x * sigmoid(x)``
    - ``sigmoid(x) = 1 / (1 + exp(-x))``
    - ``gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))``

Tensor Shapes:
    Arbitrary floating-point tensor shape ``(*) -> (*)``.

Public Interfaces:
    ``relu``, ``leaky_relu``, ``sigmoid``, ``silu``, ``gelu``, ``softplus``.

Dependencies:
    ``math``, ``torch``, ``uvm.core.exceptions``.

Error Conditions:
    Raises ``UVMConfigError`` if ``x`` is not a floating-point ``torch.Tensor`` or
    activation hyperparameters are invalid.
"""

from __future__ import annotations

import math

import torch

from uvm.core.exceptions import UVMConfigError


def _validate_floating_tensor(x: torch.Tensor, op_name: str) -> None:
    if not isinstance(x, torch.Tensor):
        raise UVMConfigError(f"{op_name}() expects a torch.Tensor, got {type(x).__name__}.")
    if not x.is_floating_point():
        raise UVMConfigError(
            f"{op_name}() expects a floating-point tensor, got {x.dtype}."
        )


def relu(x: torch.Tensor) -> torch.Tensor:
    """Compute elementwise Rectified Linear Unit ``max(0, x)``."""
    _validate_floating_tensor(x, "relu")
    return torch.clamp_min(x, 0)


def leaky_relu(x: torch.Tensor, negative_slope: float = 0.01) -> torch.Tensor:
    """Compute elementwise LeakyReLU: ``x`` if ``x >= 0`` else ``negative_slope * x``."""
    _validate_floating_tensor(x, "leaky_relu")
    if isinstance(negative_slope, bool) or not isinstance(negative_slope, (int, float)):
        raise UVMConfigError(
            f"negative_slope must be a finite float, got {negative_slope!r}."
        )
    slope = float(negative_slope)
    if not math.isfinite(slope):
        raise UVMConfigError(f"negative_slope must be finite, got {negative_slope!r}.")
    return torch.clamp_min(x, 0) + slope * torch.clamp_max(x, 0)


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Compute elementwise logistic sigmoid: ``1 / (1 + exp(-x))``."""
    _validate_floating_tensor(x, "sigmoid")
    return torch.sigmoid(x)


def silu(x: torch.Tensor) -> torch.Tensor:
    """Compute elementwise Sigmoid Linear Unit (SiLU / Swish): ``x * sigmoid(x)``."""
    _validate_floating_tensor(x, "silu")
    return x * torch.sigmoid(x)


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Compute exact GELU: ``0.5 * x * (1 + erf(x / sqrt(2)))``."""
    _validate_floating_tensor(x, "gelu")
    return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))


def softplus(x: torch.Tensor, beta: float = 1.0, threshold: float = 20.0) -> torch.Tensor:
    """Compute numerically stable Softplus ``(1 / beta) * log(1 + exp(beta * x))``."""
    _validate_floating_tensor(x, "softplus")
    if (
        isinstance(beta, bool)
        or not isinstance(beta, (int, float))
        or not math.isfinite(float(beta))
        or float(beta) <= 0.0
    ):
        raise UVMConfigError(f"beta must be a finite float > 0, got {beta!r}.")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(float(threshold))
        or float(threshold) <= 0.0
    ):
        raise UVMConfigError(f"threshold must be a finite float > 0, got {threshold!r}.")
    b = float(beta)
    t = float(threshold)
    work = x.to(dtype=torch.float32) if x.dtype in (torch.float16, torch.bfloat16) else x
    scaled = work * b
    safe_scaled = torch.clamp_max(scaled, t)
    soft = torch.log1p(torch.exp(safe_scaled)) / b
    out = torch.where(scaled > t, work, soft)
    return out.to(dtype=x.dtype) if out.dtype != x.dtype else out
