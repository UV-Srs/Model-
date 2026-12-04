"""Shape-transformation layer modules.

Purpose:
    Provide stateful/composable ``UVMModule`` wrappers for tensor shape operations.

Public Interfaces:
    - ``Flatten(start_dim=1, end_dim=-1)``

Dependencies:
    ``torch``, ``uvm.core.exceptions``, ``uvm.core.module``, ``uvm.ops.shape``.
"""

from __future__ import annotations

import torch

from uvm.core.exceptions import UVMConfigError
from uvm.core.module import UVMModule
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
