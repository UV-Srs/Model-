"""Stateless 2D convolution operation implemented via UVM im2col + matmul.

Purpose & Math:
    Compute 2D spatial cross-correlation over NCHW tensors using explicit zero-padding,
    ``Tensor.unfold`` patch extraction with dilation striding, and grouped ``torch.matmul``
    (never calling ``torch.nn.Conv2d`` or ``torch.nn.functional.conv2d``).

Tensor Shapes:
    - ``x``: ``(N, C_in, H, W)``
    - ``weight``: ``(C_out, C_in // groups, kH, kW)``
    - ``bias``: ``(C_out,)`` or ``None``
    - Output: ``(N, C_out, H_out, W_out)``

Public Interfaces:
    ``conv2d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)``

Dependencies:
    ``torch``, ``uvm.core.device``, ``uvm.core.exceptions``, ``uvm.core.validation``.

Error Conditions:
    Raises ``UVMConfigError``, ``UVMShapeError``, or ``UVMDeviceError``.

Known Limitations:
    Materializes unfolded ``im2col`` patches in memory, prioritizing transparency over
    fused C++/cuDNN memory footprint in ``v0.1.0``.
"""

from __future__ import annotations

import torch

from uvm.core.device import ensure_same_device
from uvm.core.exceptions import UVMConfigError, UVMShapeError
from uvm.core.validation import parse_pair


def conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 0,
    dilation: int | tuple[int, int] = 1,
    groups: int = 1,
) -> torch.Tensor:
    """Compute 2D spatial cross-correlation over NCHW tensors using im2col + matmul.

    Args:
        x: Input tensor of shape ``(N, C_in, H, W)``.
        weight: Filter tensor of shape ``(C_out, C_in // groups, kH, kW)``.
        bias: Optional bias tensor of shape ``(C_out,)``.
        stride: Convolution stride ``(sH, sW)``.
        padding: Zero-padding ``(pH, pW)`` applied symmetrically to H and W.
        dilation: Kernel dilation ``(dH, dW)``.
        groups: Number of blocked channel groups from input to output channels.

    Returns:
        Output feature map of shape ``(N, C_out, H_out, W_out)``.

    Raises:
        UVMConfigError: If dtypes, types, or group hyperparameters are invalid.
        UVMShapeError: If tensor ranks, channels, or spatial output sizes are invalid.
    """
    if not isinstance(x, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise UVMConfigError("conv2d() requires torch.Tensor inputs for x and weight.")
    if not x.is_floating_point() or not weight.is_floating_point():
        raise UVMConfigError(
            f"conv2d() requires floating-point tensors, got x={x.dtype}, weight={weight.dtype}."
        )
    if x.ndim != 4:
        raise UVMShapeError(f"conv2d() expects 4D input (N, C, H, W), got {tuple(x.shape)}.")
    if weight.ndim != 4:
        raise UVMShapeError(
            f"conv2d() expects 4D weight (C_out, C_in/groups, kH, kW), got {tuple(weight.shape)}."
        )
    if isinstance(groups, bool) or not isinstance(groups, int) or groups <= 0:
        raise UVMConfigError(f"conv2d() groups must be a positive int, got {groups!r}.")

    s_h, s_w = parse_pair(stride, "stride", minimum=1)
    p_h, p_w = parse_pair(padding, "padding", minimum=0)
    d_h, d_w = parse_pair(dilation, "dilation", minimum=1)

    batch_size, in_channels, height, width = x.shape
    out_channels, weight_in_per_group, k_h, k_w = weight.shape

    if in_channels % groups != 0:
        raise UVMShapeError(
            f"in_channels ({in_channels}) must be divisible by groups ({groups})."
        )
    if out_channels % groups != 0:
        raise UVMShapeError(
            f"out_channels ({out_channels}) must be divisible by groups ({groups})."
        )
    if in_channels // groups != weight_in_per_group:
        raise UVMShapeError(
            f"Channel mismatch: expected weight.shape[1]={in_channels // groups}, "
            f"got {weight_in_per_group}."
        )

    tensors = [x, weight]
    if bias is not None:
        if not isinstance(bias, torch.Tensor):
            raise UVMConfigError("conv2d() bias must be a torch.Tensor or None.")
        if bias.ndim != 1 or bias.shape[0] != out_channels:
            raise UVMShapeError(
                f"conv2d() bias shape mismatch: expected ({out_channels},), "
                f"got {tuple(bias.shape)}."
            )
        tensors.append(bias)
    ensure_same_device(*tensors)

    eff_kh = d_h * (k_h - 1) + 1
    eff_kw = d_w * (k_w - 1) + 1
    h_padded = height + 2 * p_h
    w_padded = width + 2 * p_w

    if h_padded < eff_kh or w_padded < eff_kw:
        raise UVMShapeError(
            f"Padded input spatial size ({h_padded}, {w_padded}) is smaller than effective "
            f"kernel size ({eff_kh}, {eff_kw})."
        )

    h_out = (h_padded - eff_kh) // s_h + 1
    w_out = (w_padded - eff_kw) // s_w + 1

    if p_h > 0 or p_w > 0:
        padded = x.new_zeros((batch_size, in_channels, h_padded, w_padded))
        padded[:, :, p_h : p_h + height, p_w : p_w + width] = x
    else:
        padded = x

    # Extract receptive field windows via tensor unfold + dilation striding
    patches = padded.unfold(2, eff_kh, s_h)
    if d_h > 1:
        patches = patches[..., ::d_h]
    patches = patches.unfold(3, eff_kw, s_w)
    if d_w > 1:
        patches = patches[..., ::d_w]
    # patches shape: (N, C_in, H_out, W_out, kH, kW)

    c_in_per_group = in_channels // groups
    c_out_per_group = out_channels // groups

    # Reshape into (N, groups, H_out * W_out, c_in_per_group * kH * kW)
    cols = patches.reshape(batch_size, groups, c_in_per_group, h_out, w_out, k_h, k_w)
    cols = cols.permute(0, 1, 3, 4, 2, 5, 6).reshape(
        batch_size, groups, h_out * w_out, c_in_per_group * k_h * k_w
    )

    # Weight shape: (1, groups, c_in_per_group * kH * kW, c_out_per_group)
    w_mat = weight.reshape(groups, c_out_per_group, c_in_per_group * k_h * k_w).transpose(1, 2)
    out = torch.matmul(cols, w_mat.unsqueeze(0))
    # out shape: (N, groups, H_out * W_out, c_out_per_group) -> (N, C_out, H_out, W_out)
    out = out.permute(0, 1, 3, 2).reshape(batch_size, out_channels, h_out, w_out)

    if bias is not None:
        out = out + bias.view(1, out_channels, 1, 1)
    return out
