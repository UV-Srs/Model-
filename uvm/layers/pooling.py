"""Spatial pooling layer modules.

Purpose:
    Provide 2D spatial pooling ``UVMModule`` implementations backed by ``uvm.ops.pooling``.

Public Interfaces:
    - ``MaxPool2d(kernel_size, stride=None, padding=0)``
    - ``AdaptiveAvgPool2d(output_size)``

Dependencies:
    ``torch``, ``uvm.core.exceptions``, ``uvm.core.module``, ``uvm.core.validation``,
    ``uvm.ops.pooling``.
"""

from __future__ import annotations

import torch

from uvm.core.exceptions import UVMConfigError
from uvm.core.module import UVMModule
from uvm.core.validation import parse_pair
from uvm.ops.pooling import adaptive_avg_pool2d, max_pool2d


class MaxPool2d(UVMModule):
    """Applies 2D max pooling over an input tensor of shape ``(N, C, H, W)``.

    Shape:
        - Input: ``(N, C, H, W)``
        - Output: ``(N, C, H_out, W_out)``
    """

    def __init__(
        self,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] = 0,
    ) -> None:
        super().__init__()
        self.kernel_size = parse_pair(kernel_size, "kernel_size", minimum=1)
        self.stride = (
            self.kernel_size
            if stride is None
            else parse_pair(stride, "stride", minimum=1)
        )
        self.padding = parse_pair(padding, "padding", minimum=0)
        k_h, k_w = self.kernel_size
        p_h, p_w = self.padding
        if p_h > k_h // 2 or p_w > k_w // 2:
            raise UVMConfigError(
                f"MaxPool2d padding {self.padding} must be at most half of "
                f"kernel_size {self.kernel_size}."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply 2D max pooling to ``x``."""
        return max_pool2d(
            x,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
        )

    def __repr__(self) -> str:
        return (
            f"MaxPool2d(kernel_size={self.kernel_size}, stride={self.stride}, "
            f"padding={self.padding})"
        )


class AdaptiveAvgPool2d(UVMModule):
    """Applies 2D adaptive average pooling to produce fixed spatial size ``output_size``.

    Shape:
        - Input: ``(N, C, H, W)``
        - Output: ``(N, C, H_out, W_out)``
    """

    def __init__(self, output_size: int | tuple[int, int]) -> None:
        super().__init__()
        self.output_size = parse_pair(output_size, "output_size", minimum=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply 2D adaptive average pooling to ``x``."""
        return adaptive_avg_pool2d(x, output_size=self.output_size)

    def __repr__(self) -> str:
        return f"AdaptiveAvgPool2d(output_size={self.output_size})"
