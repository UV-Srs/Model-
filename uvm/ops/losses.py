"""Stateless numerically stabilized loss operations.

Purpose & Math:
    Compute log-sum-exp stabilized ``log_softmax`` and multi-class ``cross_entropy_loss``
    with upfront finite-value checks (``assert_finite``).

Tensor Shapes:
    - ``logits``: ``(N, C)`` (``cross_entropy_loss``) or ``(*)`` (``log_softmax``)
    - ``targets``: ``(N,)`` integer class indices in ``[0, C)``
    - Output: scalar (``"mean"``/``"sum"``) or ``(N,)`` (``"none"``)

Public Interfaces:
    ``log_softmax``, ``cross_entropy_loss``, and re-exported ``assert_finite``.

Dependencies:
    ``torch``, ``uvm.core.device``, ``uvm.core.exceptions``, ``uvm.core.validation``.

Error Conditions:
    Raises ``UVMConfigError``, ``UVMShapeError``, ``UVMDataValidationError``,
    ``UVMDeviceError``, or ``UVMNumericalError``.
"""

from __future__ import annotations

import torch

from uvm.core.device import ensure_same_device
from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMShapeError,
)
from uvm.core.validation import assert_finite


def log_softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Compute numerically stable log-softmax using the log-sum-exp identity.

    Args:
        logits: Floating-point input tensor.
        dim: Dimension along which log-softmax is computed.

    Returns:
        Tensor of log-probabilities with identical shape to ``logits``.

    Raises:
        UVMConfigError: If ``logits`` is not a floating-point tensor or ``dim`` is invalid.
        UVMShapeError: If ``logits`` is 0-D or ``dim`` is out of bounds.
        UVMNumericalError: If ``logits`` contains NaN or Inf values.
    """
    if not isinstance(logits, torch.Tensor):
        raise UVMConfigError(f"log_softmax() expects a torch.Tensor, got {type(logits).__name__}.")
    if not logits.is_floating_point():
        raise UVMConfigError(
            f"log_softmax() requires a floating-point tensor, got {logits.dtype}."
        )
    if logits.ndim == 0:
        raise UVMShapeError("log_softmax() cannot operate on a 0-D scalar tensor.")
    if isinstance(dim, bool) or not isinstance(dim, int):
        raise UVMConfigError(f"dim must be an int, got {dim!r}.")
    norm_dim = dim if dim >= 0 else logits.ndim + dim
    if not (0 <= norm_dim < logits.ndim):
        raise UVMShapeError(f"dim {dim} out of range for shape {tuple(logits.shape)}.")
    if logits.shape[norm_dim] == 0:
        raise UVMShapeError(f"log_softmax() cannot reduce empty dimension {norm_dim}.")

    assert_finite(logits, name="logits")
    max_val = logits.amax(dim=norm_dim, keepdim=True)
    shifted = logits - max_val
    log_sum_exp = torch.log(torch.sum(torch.exp(shifted), dim=norm_dim, keepdim=True))
    return shifted - log_sum_exp


def cross_entropy_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute multi-class cross-entropy loss from raw unnormalized logits.

    Args:
        logits: Unnormalized class scores of shape ``(N, C)`` with ``N >= 1, C >= 1``.
        targets: Integer ground-truth class indices of shape ``(N,)`` with ``0 <= y < C``.
        reduction: Loss reduction mode (``"mean"``, ``"sum"``, or ``"none"``).

    Returns:
        Scalar loss for ``"mean"``/``"sum"``, or 1D tensor of shape ``(N,)`` for ``"none"``.

    Raises:
        UVMConfigError: If dtypes or ``reduction`` mode are invalid.
        UVMShapeError: If ``logits`` or ``targets`` shapes do not match ``(N, C)`` and ``(N,)``.
        UVMDataValidationError: If target class indices are outside ``[0, C)``.
        UVMNumericalError: If logits or computed loss values contain NaN or Inf.
    """
    if not isinstance(logits, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise UVMConfigError("cross_entropy_loss() expects torch.Tensor inputs.")
    if not logits.is_floating_point():
        raise UVMConfigError(
            f"cross_entropy_loss() requires floating-point logits, got {logits.dtype}."
        )
    if targets.is_floating_point() or targets.dtype == torch.bool:
        raise UVMConfigError(
            f"cross_entropy_loss() requires integer targets, got {targets.dtype}."
        )
    if logits.ndim != 2:
        raise UVMShapeError(
            f"cross_entropy_loss() expects 2D logits (N, C), got {tuple(logits.shape)}."
        )
    if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
        raise UVMShapeError(
            f"cross_entropy_loss() targets shape mismatch: expected ({logits.shape[0]},), "
            f"got {tuple(targets.shape)}."
        )
    if logits.shape[0] == 0 or logits.shape[1] == 0:
        raise UVMShapeError(
            f"cross_entropy_loss() requires non-empty batch and classes, got {tuple(logits.shape)}."
        )
    if reduction not in {"mean", "sum", "none"}:
        raise UVMConfigError(
            f"Unsupported reduction {reduction!r}; expected 'mean', 'sum', or 'none'."
        )

    ensure_same_device(logits, targets)
    num_classes = logits.shape[1]
    min_target = int(targets.min().item())
    max_target = int(targets.max().item())
    if min_target < 0 or max_target >= num_classes:
        raise UVMDataValidationError(
            f"Target class index out of range [0, {num_classes}): "
            f"observed min={min_target}, max={max_target}."
        )

    log_probs = log_softmax(logits, dim=1)
    nll = -torch.gather(log_probs, dim=1, index=targets.long().unsqueeze(1)).squeeze(1)

    if reduction == "none":
        return assert_finite(nll, name="cross_entropy_loss")
    if reduction == "sum":
        return assert_finite(nll.sum(), name="cross_entropy_loss")
    return assert_finite(nll.mean(), name="cross_entropy_loss")


__all__ = ["assert_finite", "cross_entropy_loss", "log_softmax"]
