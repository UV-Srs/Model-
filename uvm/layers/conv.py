"""Custom 2D convolutional layer implemented on UVMModule and UVMParameter.

Purpose & Shapes:
    Stateful ``UVMModule`` mapping ``(N, C_in, H, W)`` to ``(N, C_out, H_out, W_out)``
    using UVM's ``conv2d`` op and Kaiming-uniform parameter initialization.

Public Interfaces:
    ``Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1,
    groups=1, bias=True, device=None, dtype=None)``

Dependencies:
    ``math``, ``torch``, ``uvm.core.*``, ``uvm.layers.init``, ``uvm.ops.conv``.

Error Conditions:
    Raises ``UVMConfigError`` or ``UVMShapeError`` on invalid channel counts, group
    divisibility mismatches, or incompatible input dimensions.
"""

from __future__ import annotations

import math

import torch

from uvm.core.device import resolve_device
from uvm.core.exceptions import UVMConfigError, UVMShapeError
from uvm.core.module import UVMModule
from uvm.core.parameter import UVMParameter
from uvm.core.validation import parse_pair
from uvm.layers.init import calculate_fan_in_and_fan_out, kaiming_uniform_, uniform_
from uvm.ops.conv import conv2d


class Conv2d(UVMModule):
    """Applies a 2D convolution over an input tensor of shape ``(N, C_in, H, W)``.

    Shape:
        - Input: ``(N, C_in, H, W)``
        - Output: ``(N, C_out, H_out, W_out)``
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        bias: bool = True,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if isinstance(in_channels, bool) or not isinstance(in_channels, int) or in_channels <= 0:
            raise UVMConfigError(f"in_channels must be a positive int, got {in_channels!r}.")
        if isinstance(out_channels, bool) or not isinstance(out_channels, int) or out_channels <= 0:
            raise UVMConfigError(f"out_channels must be a positive int, got {out_channels!r}.")
        if isinstance(groups, bool) or not isinstance(groups, int) or groups <= 0:
            raise UVMConfigError(f"groups must be a positive int, got {groups!r}.")
        if in_channels % groups != 0:
            raise UVMShapeError(
                f"in_channels ({in_channels}) must be divisible by groups ({groups})."
            )
        if out_channels % groups != 0:
            raise UVMShapeError(
                f"out_channels ({out_channels}) must be divisible by groups ({groups})."
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = parse_pair(kernel_size, "kernel_size", minimum=1)
        self.stride = parse_pair(stride, "stride", minimum=1)
        self.padding = parse_pair(padding, "padding", minimum=0)
        self.dilation = parse_pair(dilation, "dilation", minimum=1)
        self.groups = groups

        target_device = resolve_device(device) if device is not None else torch.device("cpu")
        target_dtype = dtype if dtype is not None else torch.float32

        k_h, k_w = self.kernel_size
        self.weight = UVMParameter(
            torch.empty(
                (out_channels, in_channels // groups, k_h, k_w),
                device=target_device,
                dtype=target_dtype,
            )
        )
        if bias:
            self.bias: UVMParameter | None = UVMParameter(
                torch.empty((out_channels,), device=target_device, dtype=target_dtype)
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
        """Apply 2D convolution to input ``x``."""
        bias_tensor = self.bias.data if self.bias is not None else None
        return conv2d(
            x,
            self.weight.data,
            bias=bias_tensor,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )

    def __repr__(self) -> str:
        return (
            f"Conv2d({self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
            f"stride={self.stride}, padding={self.padding}, dilation={self.dilation}, "
            f"groups={self.groups}, bias={self.bias is not None})"
        )
