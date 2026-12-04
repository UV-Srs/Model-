"""Custom affine Linear layer implemented on UVMModule and UVMParameter.

Purpose & Shapes:
    Stateful ``UVMModule`` computing ``y = x @ W^T + b`` from ``(..., in_features)``
    to ``(..., out_features)`` with Kaiming-uniform weight initialization.

Public Interfaces:
    ``Linear(in_features, out_features, bias=True, device=None, dtype=None)``

Dependencies:
    ``math``, ``torch``, ``uvm.core.*``, ``uvm.layers.init``, ``uvm.ops.linear``.

Error Conditions:
    Raises ``UVMConfigError`` on non-positive feature counts and ``UVMShapeError`` on
    mismatched input dimensions.
"""

from __future__ import annotations

import math

import torch

from uvm.core.device import resolve_device
from uvm.core.exceptions import UVMConfigError
from uvm.core.module import UVMModule
from uvm.core.parameter import UVMParameter
from uvm.layers.init import calculate_fan_in_and_fan_out, kaiming_uniform_, uniform_
from uvm.ops.linear import linear


class Linear(UVMModule):
    """Applies an affine linear transformation: ``y = x @ W^T + b``.

    Shape:
        - Input: ``(..., in_features)`` with ``ndim >= 2``
        - Output: ``(..., out_features)``
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if isinstance(in_features, bool) or not isinstance(in_features, int) or in_features <= 0:
            raise UVMConfigError(f"in_features must be a positive int, got {in_features!r}.")
        if isinstance(out_features, bool) or not isinstance(out_features, int) or out_features <= 0:
            raise UVMConfigError(f"out_features must be a positive int, got {out_features!r}.")

        self.in_features = in_features
        self.out_features = out_features
        target_device = resolve_device(device) if device is not None else torch.device("cpu")
        target_dtype = dtype if dtype is not None else torch.float32

        self.weight = UVMParameter(
            torch.empty((out_features, in_features), device=target_device, dtype=target_dtype)
        )
        if bias:
            self.bias: UVMParameter | None = UVMParameter(
                torch.empty((out_features,), device=target_device, dtype=target_dtype)
            )
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize weights with Kaiming uniform and bias uniformly by fan-in."""
        kaiming_uniform_(self.weight, a=math.sqrt(5.0))
        if self.bias is not None:
            fan_in, _ = calculate_fan_in_and_fan_out(self.weight.data)
            bound = 1.0 / math.sqrt(float(fan_in))
            uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute affine linear output for input ``x``."""
        bias_tensor = self.bias.data if self.bias is not None else None
        return linear(x, self.weight.data, bias_tensor)

    def __repr__(self) -> str:
        return (
            f"Linear(in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None})"
        )
