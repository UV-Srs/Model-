"""Reusable residual building blocks composed from UVM layers.

Purpose & Shapes:
    Provide a general-purpose, backbone-agnostic 2D residual block combining:
    - Main path: ``Conv2d -> [Norm] -> [Activation] -> Conv2d -> [Norm]``
    - Shortcut path: identity when spatial stride is ``(1, 1)`` and channels match,
      or ``1x1 Conv2d (with stride) -> [Norm]`` projection when channels or stride change
    - Residual merge: ``output = act2(residual_scale * main + shortcut)``

Tensor Shapes:
    - Input: ``(N, in_channels, H_in, W_in)``
    - Output: ``(N, out_channels, H_out, W_out)``

Public Interfaces:
    ``ConvBNAct``, ``SPPContext``, ``ResidualBlock``

Dependencies:
    ``math``, ``collections.abc``, ``torch``, ``uvm.core.*``, ``uvm.layers.*``.

Error Conditions:
    Raises ``UVMConfigError`` on invalid hyperparameters or normalization/activation
    specifications; ``UVMShapeError`` if channel dimensions or main/shortcut output
    shapes mismatch.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from uvm.core.device import resolve_device
from uvm.core.exceptions import UVMConfigError, UVMShapeError
from uvm.core.module import UVMModule
from uvm.core.validation import parse_pair
from uvm.layers.activations import build_activation
from uvm.layers.containers import Sequential
from uvm.layers.conv import Conv2d
from uvm.layers.init import zeros_
from uvm.layers.normalization import BatchNorm2d, LayerNorm
from uvm.layers.pooling import MaxPool2d


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UVMConfigError(f"{name} must be a positive int, got {value!r}.")
    return value


def _build_norm_layer(
    norm: str | Callable[[int], UVMModule] | None,
    channels: int,
    *,
    norm_spatial_shape: tuple[int, int] | None,
    device: torch.device,
    dtype: torch.dtype,
    eps: float = 1e-5,
    momentum: float | None = 0.1,
) -> UVMModule | None:
    if norm is None:
        return None
    if isinstance(norm, str):
        key = norm.strip().lower()
        if key in {"none", "identity"}:
            return None
        if key in {"batchnorm", "batchnorm2d", "batch_norm", "bn"}:
            return BatchNorm2d(channels, eps=eps, momentum=momentum, device=device, dtype=dtype)
        if key in {"layernorm", "layer_norm", "ln"}:
            if norm_spatial_shape is None:
                raise UVMConfigError(
                    "norm='layernorm' requires norm_spatial_shape=(H_out, W_out) "
                    "(or pass a custom norm callable)."
                )
            return LayerNorm(
                (channels, norm_spatial_shape[0], norm_spatial_shape[1]),
                eps=eps,
                device=device,
                dtype=dtype,
            )
        raise UVMConfigError(
            f"Unsupported norm {norm!r}; expected 'batchnorm', 'layernorm', 'none', None, "
            "or a Callable[[int], UVMModule]."
        )
    if callable(norm) and not isinstance(norm, UVMModule):
        module = norm(channels)
        if not isinstance(module, UVMModule):
            raise UVMConfigError(
                f"norm factory must return a UVMModule, got {type(module).__name__}."
            )
        return module.to(device=device, dtype=dtype)
    raise UVMConfigError(
        "norm must be a string name, None, or a Callable[[int], UVMModule] factory."
    )


def _resolve_same_padding(
    kernel_size: tuple[int, int],
    dilation: tuple[int, int],
    padding: int | tuple[int, int] | None,
) -> tuple[int, int]:
    if padding is not None:
        return parse_pair(padding, "padding", minimum=0)
    eff_kh = dilation[0] * (kernel_size[0] - 1) + 1
    eff_kw = dilation[1] * (kernel_size[1] - 1) + 1
    if eff_kh % 2 == 0 or eff_kw % 2 == 0:
        raise UVMConfigError(
            "Default same-padding requires odd effective kernel sizes; "
            f"got effective kernel {(eff_kh, eff_kw)}. Pass padding explicitly."
        )
    return ((eff_kh - 1) // 2, (eff_kw - 1) // 2)


class ConvBNAct(UVMModule):
    """Composable ``Conv2d -> [Norm] -> [Activation]`` 2D convolutional building block.

    Shape:
        - Input: ``(N, in_channels, H_in, W_in)``
        - Output: ``(N, out_channels, H_out, W_out)``
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] | None = None,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        *,
        norm: str | Callable[[int], UVMModule] | None = "batchnorm",
        norm_spatial_shape: tuple[int, int] | None = None,
        activation: str | Callable[[], UVMModule] | None = "silu",
        bias: bool | None = None,
        eps: float = 1e-5,
        momentum: float | None = 0.1,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = _validate_positive_int(in_channels, "in_channels")
        self.out_channels = _validate_positive_int(out_channels, "out_channels")
        self.kernel_size = parse_pair(kernel_size, "kernel_size", minimum=1)
        self.stride = parse_pair(stride, "stride", minimum=1)
        self.dilation = parse_pair(dilation, "dilation", minimum=1)
        self.groups = _validate_positive_int(groups, "groups")

        if self.in_channels % self.groups != 0 or self.out_channels % self.groups != 0:
            raise UVMShapeError(
                f"Both in_channels ({self.in_channels}) and out_channels ({self.out_channels}) "
                f"must be divisible by groups ({self.groups})."
            )

        self.padding = _resolve_same_padding(self.kernel_size, self.dilation, padding)
        validated_spatial = (
            parse_pair(norm_spatial_shape, "norm_spatial_shape", minimum=1)
            if norm_spatial_shape is not None
            else None
        )
        target_device = resolve_device(device) if device is not None else torch.device("cpu")
        target_dtype = dtype if dtype is not None else torch.float32
        if not target_dtype.is_floating_point:
            raise UVMConfigError(
                f"ConvBNAct requires a floating-point dtype, got {target_dtype}."
            )

        self.norm = _build_norm_layer(
            norm,
            self.out_channels,
            norm_spatial_shape=validated_spatial,
            device=target_device,
            dtype=target_dtype,
            eps=eps,
            momentum=momentum,
        )
        if bias is not None and not isinstance(bias, bool):
            raise UVMConfigError(f"bias must be bool or None, got {type(bias).__name__}.")
        use_bias = (self.norm is None) if bias is None else bias

        self.conv = Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            bias=use_bias,
            device=target_device,
            dtype=target_dtype,
        )
        self.act = build_activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Conv2d followed by optional normalization and activation."""
        out: torch.Tensor = self.conv(x)
        if self.norm is not None:
            out = self.norm(out)
        if self.act is not None:
            out = self.act(out)
        return out


class SPPContext(UVMModule):
    """Multi-scale Spatial Pyramid Pooling context block built from sequential MaxPool2d.

    Architecture:
        1. ``1x1`` ``ConvBNAct`` reduction: ``(N, in_channels, H, W) -> (N, mid_channels, H, W)``
        2. Three sequential ``MaxPool2d(kernel_size=k, stride=1, padding=k//2)`` passes
        3. Channel concatenation of ``[y0, y1, y2, y3] -> (N, 4 * mid_channels, H, W)``
        4. ``1x1`` ``ConvBNAct`` projection: ``(N, out_channels, H, W)``

    Shape:
        - Input: ``(N, in_channels, H, W)``
        - Output: ``(N, out_channels, H, W)`` preserving spatial dimensions ``(H, W)``
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        mid_channels: int | None = None,
        pool_kernel_size: int = 5,
        *,
        norm: str | Callable[[int], UVMModule] | None = "batchnorm",
        activation: str | Callable[[], UVMModule] | None = "silu",
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = _validate_positive_int(in_channels, "in_channels")
        self.out_channels = (
            self.in_channels
            if out_channels is None
            else _validate_positive_int(out_channels, "out_channels")
        )
        self.mid_channels = (
            max(1, self.in_channels // 2)
            if mid_channels is None
            else _validate_positive_int(mid_channels, "mid_channels")
        )
        kernel = _validate_positive_int(pool_kernel_size, "pool_kernel_size")
        if kernel < 3 or kernel % 2 == 0:
            raise UVMConfigError(
                f"pool_kernel_size must be an odd integer >= 3 to preserve spatial size, "
                f"got {pool_kernel_size!r}."
            )
        self.pool_kernel_size = kernel

        target_device = resolve_device(device) if device is not None else torch.device("cpu")
        target_dtype = dtype if dtype is not None else torch.float32
        if not target_dtype.is_floating_point:
            raise UVMConfigError(
                f"SPPContext requires a floating-point dtype, got {target_dtype}."
            )

        self.reduce = ConvBNAct(
            self.in_channels,
            self.mid_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            norm=norm,
            activation=activation,
            device=target_device,
            dtype=target_dtype,
        )
        self.pool = MaxPool2d(kernel_size=kernel, stride=1, padding=kernel // 2)
        self.fuse = ConvBNAct(
            self.mid_channels * 4,
            self.out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            norm=norm,
            activation=activation,
            device=target_device,
            dtype=target_dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute spatial pyramid context while preserving ``(H, W)`` resolution."""
        if not isinstance(x, torch.Tensor):
            raise UVMConfigError(f"SPPContext expected a torch.Tensor, got {type(x).__name__}.")
        if x.ndim != 4:
            raise UVMShapeError(f"SPPContext expects 4D input (N, C, H, W), got {tuple(x.shape)}.")
        if x.shape[1] != self.in_channels:
            raise UVMShapeError(
                f"SPPContext channel mismatch: expected {self.in_channels}, got {x.shape[1]}."
            )
        if x.shape[2] == 0 or x.shape[3] == 0:
            raise UVMShapeError(
                f"SPPContext requires non-empty spatial dimensions, got {tuple(x.shape)}."
            )

        y0 = self.reduce(x)
        y1 = self.pool(y0)
        y2 = self.pool(y1)
        y3 = self.pool(y2)
        fused: torch.Tensor = self.fuse(torch.cat((y0, y1, y2, y3), dim=1))
        return fused


class ResidualBlock(UVMModule):
    """Configurable two-convolution residual block with optional norm, activation, and projection.

    Shape:
        - Input: ``(N, in_channels, H_in, W_in)``
        - Output: ``(N, out_channels, H_out, W_out)``
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int | tuple[int, int] = 1,
        *,
        kernel_size: int | tuple[int, int] = 3,
        padding: int | tuple[int, int] | None = None,
        dilation: int | tuple[int, int] = 1,
        groups: int = 1,
        norm: str | Callable[[int], UVMModule] | None = "batchnorm",
        norm_spatial_shape: tuple[int, int] | None = None,
        activation: str | Callable[[], UVMModule] | None = "relu",
        bias: bool | None = None,
        residual_scale: float = 1.0,
        zero_init_residual: bool = False,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = _validate_positive_int(in_channels, "in_channels")
        self.out_channels = _validate_positive_int(out_channels, "out_channels")
        self.kernel_size = parse_pair(kernel_size, "kernel_size", minimum=1)
        self.stride = parse_pair(stride, "stride", minimum=1)
        self.dilation = parse_pair(dilation, "dilation", minimum=1)
        self.groups = _validate_positive_int(groups, "groups")

        if self.in_channels % self.groups != 0 or self.out_channels % self.groups != 0:
            raise UVMShapeError(
                f"Both in_channels ({self.in_channels}) and out_channels ({self.out_channels}) "
                f"must be divisible by groups ({self.groups})."
            )

        if padding is None:
            eff_kh = self.dilation[0] * (self.kernel_size[0] - 1) + 1
            eff_kw = self.dilation[1] * (self.kernel_size[1] - 1) + 1
            if eff_kh % 2 == 0 or eff_kw % 2 == 0:
                raise UVMConfigError(
                    "Default same-padding requires odd effective kernel sizes; "
                    f"got effective kernel {(eff_kh, eff_kw)}. Pass padding explicitly."
                )
            self.padding = ((eff_kh - 1) // 2, (eff_kw - 1) // 2)
        else:
            self.padding = parse_pair(padding, "padding", minimum=0)

        validated_spatial: tuple[int, int] | None = None
        if norm_spatial_shape is not None:
            validated_spatial = parse_pair(norm_spatial_shape, "norm_spatial_shape", minimum=1)

        if isinstance(residual_scale, bool) or not isinstance(residual_scale, (int, float)):
            raise UVMConfigError(
                f"residual_scale must be a finite float, got {residual_scale!r}."
            )
        scale_val = float(residual_scale)
        if not math.isfinite(scale_val) or scale_val <= 0.0:
            raise UVMConfigError(
                f"residual_scale must be finite and > 0, got {residual_scale!r}."
            )
        self.residual_scale = scale_val

        target_device = resolve_device(device) if device is not None else torch.device("cpu")
        target_dtype = dtype if dtype is not None else torch.float32
        if not target_dtype.is_floating_point:
            raise UVMConfigError(
                f"ResidualBlock requires a floating-point dtype, got {target_dtype}."
            )

        self.norm1 = _build_norm_layer(
            norm,
            self.out_channels,
            norm_spatial_shape=validated_spatial,
            device=target_device,
            dtype=target_dtype,
        )
        self.norm2 = _build_norm_layer(
            norm,
            self.out_channels,
            norm_spatial_shape=validated_spatial,
            device=target_device,
            dtype=target_dtype,
        )
        has_norm = self.norm1 is not None
        if bias is not None and not isinstance(bias, bool):
            raise UVMConfigError(f"bias must be bool or None, got {type(bias).__name__}.")
        use_bias = (not has_norm) if bias is None else bias

        self.conv1 = Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            bias=use_bias,
            device=target_device,
            dtype=target_dtype,
        )
        self.act1 = build_activation(activation)
        self.conv2 = Conv2d(
            self.out_channels,
            self.out_channels,
            kernel_size=self.kernel_size,
            stride=1,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            bias=use_bias,
            device=target_device,
            dtype=target_dtype,
        )
        self.act2 = build_activation(activation)

        needs_projection = (self.in_channels != self.out_channels) or (self.stride != (1, 1))
        if needs_projection:
            proj_conv = Conv2d(
                self.in_channels,
                self.out_channels,
                kernel_size=1,
                stride=self.stride,
                padding=0,
                bias=use_bias,
                device=target_device,
                dtype=target_dtype,
            )
            proj_norm = _build_norm_layer(
                norm,
                self.out_channels,
                norm_spatial_shape=validated_spatial,
                device=target_device,
                dtype=target_dtype,
            )
            if proj_norm is not None:
                self.shortcut: UVMModule | None = Sequential(proj_conv, proj_norm)
            else:
                self.shortcut = Sequential(proj_conv)
        else:
            self.add_module("shortcut", None)

        if zero_init_residual and self.norm2 is not None:
            weight_attr = getattr(self.norm2, "weight", None)
            if weight_attr is not None:
                zeros_(weight_attr)

    @property
    def has_projection(self) -> bool:
        """Return True if this block uses a projection shortcut."""
        return self.shortcut is not None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through main residual branch and identity/projection shortcut."""
        out: torch.Tensor = self.conv1(x)
        if self.norm1 is not None:
            out = self.norm1(out)
        if self.act1 is not None:
            out = self.act1(out)

        out = self.conv2(out)
        if self.norm2 is not None:
            out = self.norm2(out)

        skip: torch.Tensor = x if self.shortcut is None else self.shortcut(x)
        if out.shape != skip.shape:
            raise UVMShapeError(
                f"ResidualBlock main path shape {tuple(out.shape)} does not match "
                f"shortcut shape {tuple(skip.shape)}."
            )

        merged: torch.Tensor = (
            self.residual_scale * out + skip if self.residual_scale != 1.0 else out + skip
        )

        if self.act2 is not None:
            activated: torch.Tensor = self.act2(merged)
            return activated
        return merged
