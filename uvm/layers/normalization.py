"""Custom normalization layer modules implemented on UVMModule and UVMParameter.

Purpose & Shapes:
    Provide stateful ``BatchNorm2d`` and ``LayerNorm`` modules without wrapping
    ``torch.nn.BatchNorm2d`` or ``torch.nn.LayerNorm``.

    - ``BatchNorm2d``: ``(N, C, H, W) -> (N, C, H, W)``
    - ``LayerNorm``: ``(*, *normalized_shape) -> (*, *normalized_shape)``

Public Interfaces:
    ``BatchNorm2d``, ``LayerNorm``.

Dependencies:
    ``math``, ``collections.abc``, ``torch``, ``uvm.core.*``, ``uvm.layers.init``,
    ``uvm.ops.normalization``.

Error Conditions:
    Raises ``UVMConfigError`` on invalid hyperparameters or ``UVMShapeError`` on
    shape mismatches.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from uvm.core.device import resolve_device
from uvm.core.exceptions import UVMConfigError
from uvm.core.module import UVMModule
from uvm.core.parameter import UVMParameter
from uvm.layers.init import ones_, zeros_
from uvm.ops.normalization import batch_norm2d, layer_norm, normalize_shape_arg


class BatchNorm2d(UVMModule):
    """Applies 2D Batch Normalization over a 4D input tensor ``(N, C, H, W)``.

    Shape:
        - Input: ``(N, num_features, H, W)``
        - Output: ``(N, num_features, H, W)``
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float | None = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if isinstance(num_features, bool) or not isinstance(num_features, int) or num_features <= 0:
            raise UVMConfigError(
                f"num_features must be a positive int, got {num_features!r}."
            )
        if isinstance(eps, bool) or not isinstance(eps, (int, float)):
            raise UVMConfigError(f"eps must be a positive float, got {eps!r}.")
        eps_val = float(eps)
        if not math.isfinite(eps_val) or eps_val <= 0.0:
            raise UVMConfigError(f"eps must be finite and > 0, got {eps!r}.")

        mom_val: float | None
        if momentum is None:
            mom_val = None
        else:
            if isinstance(momentum, bool) or not isinstance(momentum, (int, float)):
                raise UVMConfigError(
                    f"momentum must be a float in [0, 1] or None, got {momentum!r}."
                )
            mom_val = float(momentum)
            if not math.isfinite(mom_val) or not (0.0 <= mom_val <= 1.0):
                raise UVMConfigError(f"momentum must be finite and in [0, 1], got {momentum!r}.")

        if not isinstance(affine, bool):
            raise UVMConfigError(f"affine must be a bool, got {type(affine).__name__}.")
        if not isinstance(track_running_stats, bool):
            raise UVMConfigError(
                f"track_running_stats must be a bool, got {type(track_running_stats).__name__}."
            )

        self.num_features = num_features
        self.eps = eps_val
        self.momentum = mom_val
        self.affine = affine
        self.track_running_stats = track_running_stats

        target_device = resolve_device(device) if device is not None else torch.device("cpu")
        target_dtype = dtype if dtype is not None else torch.float32
        if not target_dtype.is_floating_point:
            raise UVMConfigError(
                f"BatchNorm2d requires a floating-point dtype, got {target_dtype}."
            )

        if affine:
            self.weight: UVMParameter | None = UVMParameter(
                torch.empty((num_features,), device=target_device, dtype=target_dtype)
            )
            self.bias: UVMParameter | None = UVMParameter(
                torch.empty((num_features,), device=target_device, dtype=target_dtype)
            )
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

        if track_running_stats:
            self.register_buffer(
                "running_mean",
                torch.zeros((num_features,), device=target_device, dtype=target_dtype),
            )
            self.register_buffer(
                "running_var",
                torch.ones((num_features,), device=target_device, dtype=target_dtype),
            )
            self.register_buffer(
                "num_batches_tracked",
                torch.zeros((), device=target_device, dtype=torch.int64),
            )
        else:
            self.register_buffer("running_mean", None)
            self.register_buffer("running_var", None)
            self.register_buffer("num_batches_tracked", None)

        self.reset_parameters()

    def reset_running_stats(self) -> None:
        """Reset tracked running mean, variance, and batch counter."""
        if self.track_running_stats:
            if self.running_mean is not None:
                self.running_mean.zero_()
            if self.running_var is not None:
                self.running_var.fill_(1.0)
            if self.num_batches_tracked is not None:
                self.num_batches_tracked.zero_()

    def reset_parameters(self) -> None:
        """Reset running stats and initialize affine parameters (gamma=1, beta=0)."""
        self.reset_running_stats()
        if self.affine:
            if self.weight is not None:
                ones_(self.weight)
            if self.bias is not None:
                zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply 2D batch normalization using batch or running statistics."""
        exp_avg_factor: float = 0.0 if self.momentum is None else self.momentum
        if self.training and self.track_running_stats and self.num_batches_tracked is not None:
            with torch.no_grad():
                self.num_batches_tracked.add_(1)
            if self.momentum is None:
                exp_avg_factor = 1.0 / float(self.num_batches_tracked.item())

        weight_tensor = self.weight.data if self.weight is not None else None
        bias_tensor = self.bias.data if self.bias is not None else None
        return batch_norm2d(
            x,
            running_mean=self.running_mean if self.track_running_stats else None,
            running_var=self.running_var if self.track_running_stats else None,
            weight=weight_tensor,
            bias=bias_tensor,
            training=self.training,
            momentum=exp_avg_factor,
            eps=self.eps,
        )

    def __repr__(self) -> str:
        return (
            f"BatchNorm2d({self.num_features}, eps={self.eps}, momentum={self.momentum}, "
            f"affine={self.affine}, track_running_stats={self.track_running_stats})"
        )


class LayerNorm(UVMModule):
    """Applies Layer Normalization across the trailing ``normalized_shape`` dimensions.

    Shape:
        - Input: ``(*, *normalized_shape)``
        - Output: ``(*, *normalized_shape)``
    """

    def __init__(
        self,
        normalized_shape: int | Sequence[int],
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        bias: bool = True,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.normalized_shape = normalize_shape_arg(normalized_shape)

        if isinstance(eps, bool) or not isinstance(eps, (int, float)):
            raise UVMConfigError(f"eps must be a positive float, got {eps!r}.")
        eps_val = float(eps)
        if not math.isfinite(eps_val) or eps_val <= 0.0:
            raise UVMConfigError(f"eps must be finite and > 0, got {eps!r}.")
        if not isinstance(elementwise_affine, bool):
            raise UVMConfigError(
                f"elementwise_affine must be a bool, got {type(elementwise_affine).__name__}."
            )
        if not isinstance(bias, bool):
            raise UVMConfigError(f"bias must be a bool, got {type(bias).__name__}.")

        self.eps = eps_val
        self.elementwise_affine = elementwise_affine

        target_device = resolve_device(device) if device is not None else torch.device("cpu")
        target_dtype = dtype if dtype is not None else torch.float32
        if not target_dtype.is_floating_point:
            raise UVMConfigError(f"LayerNorm requires a floating-point dtype, got {target_dtype}.")

        if elementwise_affine:
            self.weight: UVMParameter | None = UVMParameter(
                torch.empty(self.normalized_shape, device=target_device, dtype=target_dtype)
            )
            if bias:
                self.bias: UVMParameter | None = UVMParameter(
                    torch.empty(self.normalized_shape, device=target_device, dtype=target_dtype)
                )
            else:
                self.register_parameter("bias", None)
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize optional affine scale to ones and bias to zeros."""
        if self.weight is not None:
            ones_(self.weight)
        if self.bias is not None:
            zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply layer normalization over ``self.normalized_shape``."""
        weight_tensor = self.weight.data if self.weight is not None else None
        bias_tensor = self.bias.data if self.bias is not None else None
        return layer_norm(
            x,
            normalized_shape=self.normalized_shape,
            weight=weight_tensor,
            bias=bias_tensor,
            eps=self.eps,
        )

    def __repr__(self) -> str:
        return (
            f"LayerNorm({self.normalized_shape}, eps={self.eps}, "
            f"elementwise_affine={self.elementwise_affine})"
        )
