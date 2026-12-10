"""Loss layer modules implemented on UVMModule.

Purpose & Shapes:
    Wrap stateless loss operations as ``UVMModule`` callables; maps logits ``(N, C)``
    and integer targets ``(N,)`` to scalar or per-sample losses.

Public Interfaces:
    ``CrossEntropyLoss(reduction="mean")``,
    ``BCEWithLogitsLoss(reduction="mean")``,
    ``FocalLoss(alpha=0.25, gamma=2.0, reduction="mean")``,
    ``GIoULoss(reduction="mean", eps=1e-7)``.

Dependencies:
    ``math``, ``torch``, ``uvm.core.exceptions``, ``uvm.core.module``, ``uvm.ops.losses``.

Error Conditions:
    Raises ``UVMConfigError`` on unsupported hyperparameters or reduction modes.
"""

from __future__ import annotations

import math

import torch

from uvm.core.exceptions import UVMConfigError
from uvm.core.module import UVMModule
from uvm.ops.losses import (
    binary_cross_entropy_with_logits,
    cross_entropy_loss,
    giou_loss,
    sigmoid_focal_loss,
)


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


class BCEWithLogitsLoss(UVMModule):
    """Numerically stable binary cross-entropy loss module with optional ignore masking."""

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise UVMConfigError(
                f"Unsupported reduction {reduction!r}; expected 'mean', 'sum', or 'none'."
            )
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute binary cross-entropy loss for ``logits`` against ``targets``."""
        return binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction=self.reduction,
            valid_mask=valid_mask,
        )

    def __repr__(self) -> str:
        return f"BCEWithLogitsLoss(reduction={self.reduction!r})"


class FocalLoss(UVMModule):
    """Sigmoid focal loss module delegating to ``uvm.ops.losses.sigmoid_focal_loss``."""

    def __init__(
        self,
        alpha: float | None = 0.25,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if alpha is not None:
            if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
                raise UVMConfigError(f"alpha must be None or a float in [0, 1], got {alpha!r}.")
            alpha_val: float | None = float(alpha)
            assert alpha_val is not None
            if not math.isfinite(alpha_val) or alpha_val < 0.0 or alpha_val > 1.0:
                raise UVMConfigError(f"alpha must be finite and in [0, 1], got {alpha!r}.")
        else:
            alpha_val = None

        if isinstance(gamma, bool) or not isinstance(gamma, (int, float)):
            raise UVMConfigError(f"gamma must be a finite float >= 0, got {gamma!r}.")
        gamma_val = float(gamma)
        if not math.isfinite(gamma_val) or gamma_val < 0.0:
            raise UVMConfigError(f"gamma must be finite and >= 0, got {gamma!r}.")

        if reduction not in {"mean", "sum", "none"}:
            raise UVMConfigError(
                f"Unsupported reduction {reduction!r}; expected 'mean', 'sum', or 'none'."
            )

        self.alpha = alpha_val
        self.gamma = gamma_val
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        normalizer: float | int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute sigmoid focal loss for ``logits`` against ``targets``."""
        return sigmoid_focal_loss(
            logits,
            targets,
            alpha=self.alpha,
            gamma=self.gamma,
            reduction=self.reduction,
            valid_mask=valid_mask,
            normalizer=normalizer,
        )

    def __repr__(self) -> str:
        return (
            f"FocalLoss(alpha={self.alpha!r}, gamma={self.gamma!r}, "
            f"reduction={self.reduction!r})"
        )


class GIoULoss(UVMModule):
    """Generalized IoU loss module delegating to ``uvm.ops.losses.giou_loss``."""

    def __init__(self, reduction: str = "mean", eps: float = 1e-7) -> None:
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise UVMConfigError(
                f"Unsupported reduction {reduction!r}; expected 'mean', 'sum', or 'none'."
            )
        if isinstance(eps, bool) or not isinstance(eps, (int, float)):
            raise UVMConfigError(f"eps must be finite and > 0, got {eps!r}.")
        eps_val = float(eps)
        if not math.isfinite(eps_val) or eps_val <= 0.0:
            raise UVMConfigError(f"eps must be finite and > 0, got {eps!r}.")

        self.reduction = reduction
        self.eps = eps_val

    def forward(
        self,
        pred_boxes: torch.Tensor,
        target_boxes: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Generalized IoU loss for aligned ``xyxy`` boxes."""
        return giou_loss(
            pred_boxes,
            target_boxes,
            reduction=self.reduction,
            eps=self.eps,
        )

    def __repr__(self) -> str:
        return f"GIoULoss(reduction={self.reduction!r}, eps={self.eps!r})"
