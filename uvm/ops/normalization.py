"""Stateless normalization operations (BatchNorm2d and LayerNorm).

Purpose & Math:
    Provide differentiable tensor-level 2D batch normalization and general
    layer normalization without delegating to ``torch.nn.*`` or
    ``torch.nn.functional.*``.

    - **BatchNorm2d** over ``(N, C, H, W)`` reduces mean and biased variance across
      ``(N, H, W)`` during training (updating running buffers with Bessel-corrected
      variance when running statistics are tracked) and uses stored running
      statistics during evaluation.
    - **LayerNorm** reduces mean and biased variance across the trailing
      ``normalized_shape`` dimensions per sample.

Tensor Shapes:
    - ``batch_norm2d``: ``(N, C, H, W) -> (N, C, H, W)``
    - ``layer_norm``: ``(*, *normalized_shape) -> (*, *normalized_shape)``

Public Interfaces:
    ``batch_norm2d``, ``layer_norm``, ``normalize_shape_arg``.

Dependencies:
    ``math``, ``torch``, ``uvm.core.device``, ``uvm.core.exceptions``.

Error Conditions:
    Raises ``UVMConfigError`` for invalid tensor types, dtypes, hyperparameters, or
    half-specified running statistics; ``UVMShapeError`` for incompatible shapes;
    and ``UVMDeviceError`` for cross-device tensors.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from uvm.core.device import ensure_same_device
from uvm.core.exceptions import UVMConfigError, UVMShapeError


def _validate_positive_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UVMConfigError(f"{name} must be a numeric float, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise UVMConfigError(f"{name} must be finite and > 0, got {value!r}.")
    return fval


def _validate_momentum(value: float, name: str = "momentum") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UVMConfigError(f"{name} must be a numeric float in [0, 1], got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
        raise UVMConfigError(f"{name} must be finite and in [0, 1], got {value!r}.")
    return fval


def normalize_shape_arg(normalized_shape: int | Sequence[int]) -> tuple[int, ...]:
    """Validate and canonicalize ``normalized_shape`` into a non-empty tuple of ints."""
    if isinstance(normalized_shape, bool):
        raise UVMConfigError("normalized_shape cannot be a bool.")
    dims: tuple[int, ...]
    if isinstance(normalized_shape, int):
        dims = (normalized_shape,)
    elif isinstance(normalized_shape, Sequence) and not isinstance(
        normalized_shape, (str, bytes)
    ):
        dims_list: list[int] = []
        for idx, item in enumerate(normalized_shape):
            if isinstance(item, bool) or not isinstance(item, int):
                raise UVMConfigError(
                    f"normalized_shape[{idx}] must be an int, got {item!r}."
                )
            dims_list.append(item)
        dims = tuple(dims_list)
    else:
        raise UVMConfigError(
            f"normalized_shape must be an int or Sequence[int], got {normalized_shape!r}."
        )

    if not dims:
        raise UVMConfigError("normalized_shape cannot be empty.")
    for idx, dim in enumerate(dims):
        if dim <= 0:
            raise UVMConfigError(
                f"normalized_shape[{idx}] must be positive, got {dim}."
            )
    return dims


def batch_norm2d(
    x: torch.Tensor,
    running_mean: torch.Tensor | None = None,
    running_var: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    training: bool = True,
    momentum: float = 0.1,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Apply 2D batch normalization over an ``(N, C, H, W)`` floating-point tensor."""
    if not isinstance(x, torch.Tensor):
        raise UVMConfigError(
            f"batch_norm2d() expects a torch.Tensor for x, got {type(x).__name__}."
        )
    if not x.is_floating_point():
        raise UVMConfigError(
            f"batch_norm2d() expects a floating-point tensor, got {x.dtype}."
        )
    if x.ndim != 4:
        raise UVMShapeError(
            f"batch_norm2d() expects 4D input (N, C, H, W), got {tuple(x.shape)}."
        )
    if not isinstance(training, bool):
        raise UVMConfigError(f"training must be a bool, got {type(training).__name__}.")

    eps_val = _validate_positive_float(eps, "eps")
    mom_val = _validate_momentum(momentum, "momentum")

    batch_size, num_channels, height, width = x.shape
    if batch_size <= 0 or num_channels <= 0 or height <= 0 or width <= 0:
        raise UVMShapeError(
            f"batch_norm2d() requires non-empty dimensions, got {tuple(x.shape)}."
        )

    if (running_mean is None) != (running_var is None):
        raise UVMConfigError(
            "running_mean and running_var must either both be provided or both be None."
        )

    tensors: list[torch.Tensor] = [x]
    for name, param in (
        ("running_mean", running_mean),
        ("running_var", running_var),
        ("weight", weight),
        ("bias", bias),
    ):
        if param is None:
            continue
        if not isinstance(param, torch.Tensor):
            raise UVMConfigError(f"batch_norm2d() {name} must be a torch.Tensor or None.")
        if not param.is_floating_point():
            raise UVMConfigError(
                f"batch_norm2d() {name} must be floating-point, got {param.dtype}."
            )
        if param.ndim != 1 or param.shape[0] != num_channels:
            raise UVMShapeError(
                f"batch_norm2d() {name} shape mismatch: expected ({num_channels},), "
                f"got {tuple(param.shape)}."
            )
        tensors.append(param)

    ensure_same_device(*tensors)

    has_running = running_mean is not None and running_var is not None
    num_elements = batch_size * height * width
    if training and has_running and num_elements <= 1:
        raise UVMShapeError(
            "batch_norm2d() requires N * H * W > 1 during training when tracking running stats."
        )

    needs_fp32 = x.dtype in {torch.float16, torch.bfloat16}
    x_calc = x.to(dtype=torch.float32) if needs_fp32 else x

    if training or not has_running:
        mean = x_calc.mean(dim=(0, 2, 3), keepdim=False)
        var = x_calc.var(dim=(0, 2, 3), unbiased=False, keepdim=False)
        if training and has_running:
            assert running_mean is not None and running_var is not None
            unbiased_var = var * (float(num_elements) / float(num_elements - 1))
            with torch.no_grad():
                running_mean.mul_(1.0 - mom_val).add_(
                    mean.detach().to(dtype=running_mean.dtype),
                    alpha=mom_val,
                )
                running_var.mul_(1.0 - mom_val).add_(
                    unbiased_var.detach().to(dtype=running_var.dtype),
                    alpha=mom_val,
                )
    else:
        assert running_mean is not None and running_var is not None
        mean = running_mean.to(dtype=x_calc.dtype)
        var = running_var.to(dtype=x_calc.dtype)

    inv_std = torch.rsqrt(var + eps_val)
    normalized = (x_calc - mean.view(1, num_channels, 1, 1)) * inv_std.view(1, num_channels, 1, 1)

    if weight is not None:
        w = weight.to(dtype=x_calc.dtype) if weight.dtype != x_calc.dtype else weight
        normalized = normalized * w.view(1, num_channels, 1, 1)
    if bias is not None:
        b = bias.to(dtype=x_calc.dtype) if bias.dtype != x_calc.dtype else bias
        normalized = normalized + b.view(1, num_channels, 1, 1)

    return normalized.to(dtype=x.dtype) if normalized.dtype != x.dtype else normalized


def layer_norm(
    x: torch.Tensor,
    normalized_shape: int | Sequence[int],
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Apply Layer Normalization across trailing ``normalized_shape`` dimensions."""
    if not isinstance(x, torch.Tensor):
        raise UVMConfigError(f"layer_norm() expects a torch.Tensor for x, got {type(x).__name__}.")
    if not x.is_floating_point():
        raise UVMConfigError(
            f"layer_norm() expects a floating-point tensor, got {x.dtype}."
        )

    norm_shape = normalize_shape_arg(normalized_shape)
    eps_val = _validate_positive_float(eps, "eps")

    if x.ndim < len(norm_shape) or tuple(x.shape[-len(norm_shape) :]) != norm_shape:
        raise UVMShapeError(
            f"layer_norm() expected input ending in shape {norm_shape}, "
            f"got {tuple(x.shape)}."
        )

    tensors: list[torch.Tensor] = [x]
    for name, param in (("weight", weight), ("bias", bias)):
        if param is None:
            continue
        if not isinstance(param, torch.Tensor):
            raise UVMConfigError(f"layer_norm() {name} must be a torch.Tensor or None.")
        if not param.is_floating_point():
            raise UVMConfigError(
                f"layer_norm() {name} must be floating-point, got {param.dtype}."
            )
        if tuple(param.shape) != norm_shape:
            raise UVMShapeError(
                f"layer_norm() {name} shape mismatch: expected {norm_shape}, "
                f"got {tuple(param.shape)}."
            )
        tensors.append(param)

    ensure_same_device(*tensors)

    needs_fp32 = x.dtype in {torch.float16, torch.bfloat16}
    x_calc = x.to(dtype=torch.float32) if needs_fp32 else x

    dims = tuple(range(x_calc.ndim - len(norm_shape), x_calc.ndim))
    mean = x_calc.mean(dim=dims, keepdim=True)
    var = x_calc.var(dim=dims, unbiased=False, keepdim=True)
    normalized = (x_calc - mean) * torch.rsqrt(var + eps_val)

    if weight is not None:
        w = weight.to(dtype=x_calc.dtype) if weight.dtype != x_calc.dtype else weight
        normalized = normalized * w
    if bias is not None:
        b = bias.to(dtype=x_calc.dtype) if bias.dtype != x_calc.dtype else bias
        normalized = normalized + b

    return normalized.to(dtype=x.dtype) if normalized.dtype != x.dtype else normalized
