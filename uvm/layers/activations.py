"""Custom activation layer modules.

Purpose & Shapes:
    Provide stateful/composable ``UVMModule`` activation wrappers (``(*) -> (*)``).

Public Interfaces:
    ``ReLU()``

Dependencies:
    ``torch``, ``uvm.core.module``, ``uvm.ops.activations``.
"""

from __future__ import annotations

import torch

from uvm.core.module import UVMModule
from uvm.ops.activations import relu


class ReLU(UVMModule):
    """Elementwise Rectified Linear Unit activation layer: ``max(0, x)``.

    Shape:
        - Input: ``(*)`` arbitrary floating-point tensor
        - Output: ``(*)`` identical shape
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply elementwise ReLU to ``x``."""
        return relu(x)
