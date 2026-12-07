"""Stateless tensor shape manipulation operations.

Purpose:
    Flatten contiguous tensor dimensions or apply nearest-neighbor 2D spatial
    upsampling using pure PyTorch tensor operations (never calling
    ``torch.nn.functional.interpolate``).

Tensor Shapes:
    - ``flatten``: ``(*) -> (*flattened)`` for ``x.ndim >= 1``.
    - ``upsample_nearest2d``: ``(N, C, H, W) -> (N, C, H * s_h, W * s_w)``.

Public Interfaces:
    - ``flatten(x, start_dim=1, end_dim=-1) -> torch.Tensor``
    - ``upsample_nearest2d(x, scale_factor=2) -> torch.Tensor``

Dependencies:
    ``torch``, ``uvm.core.exceptions``, ``uvm.core.validation``.

Error Conditions:
    Raises ``UVMConfigError`` for non-tensors or invalid scale factors, and
    ``UVMShapeError`` for invalid tensor ranks, empty spatial dimensions, or
    invalid dimension indices.
"""

from __future__ import annotations

import torch

from uvm.core.exceptions import UVMConfigError, UVMShapeError
from uvm.core.validation import parse_pair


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


def upsample_nearest2d(
    x: torch.Tensor,
    scale_factor: int | tuple[int, int] = 2,
) -> torch.Tensor:
    """Upsample a 4D NCHW tensor by integer factors using ``repeat_interleave``.

    Args:
        x: Input tensor of shape ``(N, C, H, W)`` with ``H >= 1, W >= 1``.
        scale_factor: Positive integer scale factor or ``(scale_h, scale_w)`` pair.

    Returns:
        Nearest-neighbor upsampled tensor of shape ``(N, C, H * s_h, W * s_w)``.

    Raises:
        UVMConfigError: If ``x`` is not a tensor or ``scale_factor`` is invalid.
        UVMShapeError: If ``x`` is not 4D or has empty spatial dimensions.
    """
    if not isinstance(x, torch.Tensor):
        raise UVMConfigError(
            f"upsample_nearest2d() expects a torch.Tensor, got {type(x).__name__}."
        )
    if x.ndim != 4:
        raise UVMShapeError(
            f"upsample_nearest2d() expects a 4D tensor (N, C, H, W), got {tuple(x.shape)}."
        )
    if x.shape[2] == 0 or x.shape[3] == 0:
        raise UVMShapeError(
            f"upsample_nearest2d() requires non-empty spatial dimensions, got {tuple(x.shape)}."
        )

    scale_h, scale_w = parse_pair(scale_factor, "scale_factor", minimum=1)
    out = x
    if scale_h > 1:
        out = out.repeat_interleave(scale_h, dim=2)
    if scale_w > 1:
        out = out.repeat_interleave(scale_w, dim=3)
    return out
