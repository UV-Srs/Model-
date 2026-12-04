"""Loss layer modules implemented on UVMModule.

Purpose & Shapes:
    Wrap stateless loss operations as ``UVMModule`` callables; maps logits ``(N, C)``
    and integer targets ``(N,)`` to scalar or per-sample losses.

Public Interfaces:
    ``CrossEntropyLoss(reduction="mean")``

Dependencies:
    ``torch``, ``uvm.core.exceptions``, ``uvm.core.module``, ``uvm.ops.losses``.

Error Conditions:
    Raises ``UVMConfigError`` on unsupported reduction modes.
"""

from __future__ import annotations

import torch

from uvm.core.exceptions import UVMConfigError
from uvm.core.module import UVMModule
from uvm.ops.losses import cross_entropy_loss


class CrossEntropyLoss(UVMModule):
    """Multi-class cross-entropy loss over raw logits and integer class targets.

    Shape:
        - Logits: ``(N, C)``
        - Targets: ``(N,)`` with integer values in ``[0, C)``
        - Output: scalar if ``reduction in ("mean", "sum")``, else ``(N,)``
    """

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise UVMConfigError(
                f"Unsupported reduction {reduction!r}; expected 'mean', 'sum', or 'none'."
            )
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute cross-entropy loss for ``logits`` against ``targets``."""
        return cross_entropy_loss(logits, targets, reduction=self.reduction)

    def __repr__(self) -> str:
        return f"CrossEntropyLoss(reduction={self.reduction!r})"
