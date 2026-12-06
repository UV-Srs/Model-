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
    ``ResidualBlock``

Dependencies:
    ``math``, ``collections.abc``, ``torch``, ``uvm.core.*``, ``uvm.layers.*``.

Error Conditions:
    Raises ``UVMConfigError`` on invalid hyperparameters or normalization/activation
    specifications; ``UVMShapeError`` if main and shortcut output shapes mismatch.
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
) -> UVMModule | None:
    if norm is None:
        return None
    if isinstance(norm, str):
        key = norm.strip().lower()
        if key in {"none", "identity"}:
            return None
        if key in {"batchnorm", "batchnorm2d", "batch_norm", "bn"}:
            return BatchNorm2d(channels, device=device, dtype=dtype)
        if key in {"layernorm", "layer_norm", "ln"}:
            if norm_spatial_shape is None:
                raise UVMConfigError(
                    "norm='layernorm' in ResidualBlock requires norm_spatial_shape=(H_out, W_out) "
                    "(or pass a custom norm callable)."
                )
            return LayerNorm(
                (channels, norm_spatial_shape[0], norm_spatial_shape[1]),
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
