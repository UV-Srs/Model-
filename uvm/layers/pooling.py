"""Shape-flattening and spatial pooling layers."""

from __future__ import annotations

import torch

from uvm.core.exceptions import UVMConfigError
from uvm.core.module import UVMModule
from uvm.ops._validation import parse_pair
from uvm.ops.pooling import max_pool2d
from uvm.ops.shape import flatten


class Flatten(UVMModule):
    """Flattens contiguous tensor dimensions from ``start_dim`` to ``end_dim``.

    Shape:
        - Input: ``(N, *dims)``
        - Output: ``(N, prod(dims))`` for default ``start_dim=1, end_dim=-1``
    """

    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:
        super().__init__()
        if isinstance(start_dim, bool) or not isinstance(start_dim, int):
            raise UVMConfigError(f"start_dim must be an int, got {start_dim!r}.")
        if isinstance(end_dim, bool) or not isinstance(end_dim, int):
            raise UVMConfigError(f"end_dim must be an int, got {end_dim!r}.")
        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Flatten dimensions of ``x``."""
        return flatten(x, start_dim=self.start_dim, end_dim=self.end_dim)

    def __repr__(self) -> str:
        return f"Flatten(start_dim={self.start_dim}, end_dim={self.end_dim})"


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
