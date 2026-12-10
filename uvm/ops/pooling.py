"""Stateless 2D spatial pooling operations.

Purpose & Math:
    Compute 2D sliding-window maximum pooling over NCHW tensors using explicit ``-inf``
    padding, ``Tensor.unfold``, and ``.max(dim=-1)``, and 2D adaptive average pooling
    via index-bin spatial averaging without ``torch.nn.functional``.

Tensor Shapes:
    - ``x``: ``(N, C, H, W)``
    - Output: ``(N, C, H_out, W_out)``

Public Interfaces:
    ``max_pool2d(x, kernel_size, stride=None, padding=0) -> torch.Tensor``
    ``adaptive_avg_pool2d(x, output_size) -> torch.Tensor``

Dependencies:
    ``math``, ``torch``, ``uvm.core.exceptions``, ``uvm.core.validation``.

Error Conditions:
    Raises ``UVMConfigError`` or ``UVMShapeError`` on invalid ranks, padding > k // 2,
    or undersized spatial inputs.
"""

from __future__ import annotations

import math

import torch

from uvm.core.exceptions import UVMConfigError, UVMShapeError
from uvm.core.validation import parse_pair


def max_pool2d(
    x: torch.Tensor,
    kernel_size: int | tuple[int, int],
    stride: int | tuple[int, int] | None = None,
    padding: int | tuple[int, int] = 0,
) -> torch.Tensor:
    """Compute 2D max pooling over an NCHW tensor.

    Args:
        x: Floating-point input tensor of shape ``(N, C, H, W)``.
        kernel_size: Pooling window size ``(kH, kW)``.
        stride: Pooling stride ``(sH, sW)``. Defaults to ``kernel_size``.
        padding: Implicit ``-inf`` padding ``(pH, pW)``. Must satisfy ``p <= k // 2``.

    Returns:
        Pooled tensor of shape ``(N, C, H_out, W_out)``.

    Raises:
        UVMConfigError: If tensor types, dtypes, or pooling parameters are invalid.
        UVMShapeError: If tensor rank or spatial output sizes are invalid.
    """
    if not isinstance(x, torch.Tensor):
        raise UVMConfigError(f"max_pool2d() expects a torch.Tensor, got {type(x).__name__}.")
    if not x.is_floating_point():
        raise UVMConfigError(f"max_pool2d() expects a floating-point tensor, got {x.dtype}.")
    if x.ndim != 4:
        raise UVMShapeError(f"max_pool2d() expects 4D input (N, C, H, W), got {tuple(x.shape)}.")

    k_h, k_w = parse_pair(kernel_size, "kernel_size", minimum=1)
    s_h, s_w = parse_pair(kernel_size if stride is None else stride, "stride", minimum=1)
    p_h, p_w = parse_pair(padding, "padding", minimum=0)

    if p_h > k_h // 2 or p_w > k_w // 2:
        raise UVMConfigError(
            f"max_pool2d() padding ({p_h}, {p_w}) must be at most half of kernel_size "
            f"({k_h}, {k_w})."
        )

    batch_size, channels, height, width = x.shape
    h_padded = height + 2 * p_h
    w_padded = width + 2 * p_w
    if h_padded < k_h or w_padded < k_w:
        raise UVMShapeError(
            f"Padded input spatial size ({h_padded}, {w_padded}) is smaller than kernel_size "
            f"({k_h}, {k_w})."
        )

    h_out = (h_padded - k_h) // s_h + 1
    w_out = (w_padded - k_w) // s_w + 1

    if p_h > 0 or p_w > 0:
        padded = x.new_full((batch_size, channels, h_padded, w_padded), float("-inf"))
        padded[:, :, p_h : p_h + height, p_w : p_w + width] = x
    else:
        padded = x

    windows = padded.unfold(2, k_h, s_h).unfold(3, k_w, s_w)
    return windows.reshape(batch_size, channels, h_out, w_out, k_h * k_w).max(dim=-1).values


def adaptive_avg_pool2d(
    x: torch.Tensor,
    output_size: int | tuple[int, int],
) -> torch.Tensor:
    """Compute 2D adaptive average pooling over an NCHW tensor.

    Args:
        x: Floating-point input tensor of shape ``(N, C, H, W)`` with ``H, W >= 1``.
        output_size: Target spatial size ``H_out`` or ``(H_out, W_out)`` with values ``>= 1``.

    Returns:
        Pooled tensor of shape ``(N, C, H_out, W_out)`` matching ``x.dtype`` and ``x.device``.

    Raises:
        UVMConfigError: If ``x`` is invalid or ``output_size`` is non-positive/invalid.
        UVMShapeError: If ``x`` is not 4D or has zero spatial dimensions.
    """
    if not isinstance(x, torch.Tensor):
        raise UVMConfigError(
            f"adaptive_avg_pool2d() expects a torch.Tensor, got {type(x).__name__}."
        )
    if not x.is_floating_point():
        raise UVMConfigError(
            f"adaptive_avg_pool2d() expects a floating-point tensor, got {x.dtype}."
        )
    if x.ndim != 4:
        raise UVMShapeError(
            f"adaptive_avg_pool2d() expects 4D input (N, C, H, W), got {tuple(x.shape)}."
        )

    batch_size, channels, h_in, w_in = x.shape
    if h_in == 0 or w_in == 0:
        raise UVMShapeError(
            f"adaptive_avg_pool2d() requires positive spatial sizes, got {(h_in, w_in)}."
        )

    h_out, w_out = parse_pair(output_size, "output_size", minimum=1)
    if (h_out, w_out) == (h_in, w_in):
        return x.clone()
    if (h_out, w_out) == (1, 1):
        return x.mean(dim=(-2, -1), keepdim=True)
    if h_in % h_out == 0 and w_in % w_out == 0:
        kh = h_in // h_out
        kw = w_in // w_out
        return x.reshape(batch_size, channels, h_out, kh, w_out, kw).mean(dim=(3, 5))

    # General integer-bin boundaries matching standard PyTorch adaptive pooling indices:
    # bin i covers [floor(i * N / M), ceil((i + 1) * N / M)).
    row_slices = [
        x[:, :, (i * h_in) // h_out : math.ceil(((i + 1) * h_in) / h_out), :].mean(
            dim=2, keepdim=True
        )
        for i in range(h_out)
    ]
    pooled_h = torch.cat(row_slices, dim=2)
    col_slices = [
        pooled_h[:, :, :, (j * w_in) // w_out : math.ceil(((j + 1) * w_in) / w_out)].mean(
            dim=3, keepdim=True
        )
        for j in range(w_out)
    ]
    return torch.cat(col_slices, dim=3)
