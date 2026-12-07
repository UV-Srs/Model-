"""Shape-transformation layer modules.

Purpose:
    Provide stateful/composable ``UVMModule`` wrappers for tensor shape operations.

Public Interfaces:
    - ``Flatten(start_dim=1, end_dim=-1)``
    - ``UpsampleNearest2d(scale_factor=2)``

Dependencies:
    ``torch``, ``uvm.core.exceptions``, ``uvm.core.module``, ``uvm.core.validation``,
    ``uvm.ops.shape``.
"""

from __future__ import annotations

import torch

from uvm.core.exceptions import UVMConfigError
from uvm.core.module import UVMModule
from uvm.core.validation import parse_pair
from uvm.ops.shape import flatten, upsample_nearest2d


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


class UpsampleNearest2d(UVMModule):
    """Nearest-neighbor 2D spatial upsampling layer backed by ``upsample_nearest2d``.

    Shape:
        - Input: ``(N, C, H, W)``
        - Output: ``(N, C, H * s_h, W * s_w)``
    """

    def __init__(self, scale_factor: int | tuple[int, int] = 2) -> None:
        super().__init__()
        self.scale_factor: tuple[int, int] = parse_pair(scale_factor, "scale_factor", minimum=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Upsample ``x`` using integer nearest-neighbor replication."""
        return upsample_nearest2d(x, scale_factor=self.scale_factor)

    def __repr__(self) -> str:
        return f"UpsampleNearest2d(scale_factor={self.scale_factor})"
