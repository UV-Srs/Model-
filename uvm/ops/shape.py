"""Stateless tensor shape manipulation operations.

Purpose:
    Flatten contiguous tensor dimensions with explicit rank and bound checks.

Tensor Shapes:
    ``(*) -> (*flattened)`` for ``x.ndim >= 1``.

Public Interfaces:
    ``flatten(x, start_dim=1, end_dim=-1) -> torch.Tensor``

Dependencies:
    ``torch``, ``uvm.core.exceptions``.

Error Conditions:
    Raises ``UVMConfigError`` for non-tensors and ``UVMShapeError`` for 0-D tensors or
    invalid dimension indices.
"""

from __future__ import annotations

import torch

from uvm.core.exceptions import UVMConfigError, UVMShapeError


def flatten(x: torch.Tensor, start_dim: int = 1, end_dim: int = -1) -> torch.Tensor:
    """Flatten contiguous dimensions from ``start_dim`` through ``end_dim``.

    Args:
        x: Input tensor with ``x.ndim >= 1``.
        start_dim: First dimension index to flatten (inclusive).
        end_dim: Last dimension index to flatten (inclusive).

    Returns:
        Flattened view or tensor.

    Raises:
        UVMConfigError: If ``x`` is not a ``torch.Tensor``.
        UVMShapeError: If tensor rank or dimension indices are invalid.
    """
    if not isinstance(x, torch.Tensor):
        raise UVMConfigError(f"flatten() expects a torch.Tensor, got {type(x).__name__}.")
    if x.ndim == 0:
        raise UVMShapeError("flatten() cannot flatten a 0-D scalar tensor.")

    norm_start = start_dim if start_dim >= 0 else x.ndim + start_dim
    norm_end = end_dim if end_dim >= 0 else x.ndim + end_dim
    if not (0 <= norm_start < x.ndim) or not (0 <= norm_end < x.ndim):
        raise UVMShapeError(
            f"flatten() dim bounds out of range for shape {tuple(x.shape)}: "
            f"start_dim={start_dim}, end_dim={end_dim}."
        )
    if norm_start > norm_end:
        raise UVMShapeError(
            f"flatten() start_dim ({start_dim}) must be <= end_dim ({end_dim}) "
            f"for shape {tuple(x.shape)}."
        )
    return torch.flatten(x, start_dim=norm_start, end_dim=norm_end)
