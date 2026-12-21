"""From-scratch semantic segmentation architecture built on UVMBackbone and UVMPANNeck."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, cast

import torch

from uvm.architectures.backbone import (
    BACKBONE_PRESETS,
    UVMBackbone,
    UVMBackboneConfig,
)
from uvm.architectures.neck import UVMPANNeck, UVMPANNeckConfig
from uvm.core.device import devices_match, resolve_device
from uvm.core.exceptions import UVMConfigError, UVMDeviceError, UVMShapeError
from uvm.core.module import UVMModule
from uvm.layers import Conv2d, ConvBNAct, UpsampleNearest2d, build_activation

SEGMENTER_PRESETS: tuple[str, ...] = BACKBONE_PRESETS
SUPPORTED_SEGMENTER_DTYPES: tuple[torch.dtype, ...] = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UVMConfigError(f"{name} must be a positive int, got {value!r}.")
    return value


def _validate_supported_float_dtype(dtype: torch.dtype | None, who: str) -> torch.dtype:
    resolved = torch.float32 if dtype is None else dtype
    if not isinstance(resolved, torch.dtype) or resolved not in SUPPORTED_SEGMENTER_DTYPES:
        raise UVMConfigError(
            f"{who} requires dtype in {SUPPORTED_SEGMENTER_DTYPES}, got {dtype!r}."
        )
    return resolved


@dataclass(frozen=True)
class UVMSegmenterConfig:
    """Validated immutable configuration contract for ``UVMSegmenter``."""

    backbone: UVMBackboneConfig = field(
        default_factory=lambda: UVMBackboneConfig.from_preset("small", out_indices=(2, 3, 4, 5))
    )
    neck: UVMPANNeckConfig = field(default_factory=lambda: UVMPANNeckConfig.for_preset("small"))
    num_classes: int = 2
    use_c2: bool = True
    norm: str = "batchnorm"
    activation: str = "silu"
    preset: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.backbone, UVMBackboneConfig):
            raise UVMConfigError(
                f"backbone must be UVMBackboneConfig, got {type(self.backbone).__name__}."
            )
        if not isinstance(self.neck, UVMPANNeckConfig):
            raise UVMConfigError(
                f"neck must be UVMPANNeckConfig, got {type(self.neck).__name__}."
            )
        cls_count = _validate_positive_int(self.num_classes, "num_classes")
        if cls_count < 2:
            raise UVMConfigError(f"UVMSegmenter requires num_classes >= 2, got {cls_count}.")
        if not isinstance(self.use_c2, bool):
            raise UVMConfigError(f"use_c2 must be a bool, got {type(self.use_c2).__name__}.")

        expected_indices = (2, 3, 4, 5) if self.use_c2 else (3, 4, 5)
        if self.backbone.out_indices != expected_indices:
            raise UVMConfigError(
                f"UVMSegmenterConfig(use_c2={self.use_c2}) requires "
                f"backbone.out_indices == {expected_indices}, got {self.backbone.out_indices}."
            )
        expected_in = self.backbone.stage_channels[1:]
        if self.neck.in_feature_names != ("C3", "C4", "C5"):
            raise UVMConfigError(
                f"UVMSegmenter requires neck.in_feature_names == ('C3', 'C4', 'C5'), "
                f"got {self.neck.in_feature_names}."
            )
        if self.neck.in_channels != expected_in:
            raise UVMConfigError(
                f"neck.in_channels {self.neck.in_channels} mismatches backbone (C3,C4,C5) "
                f"channels {expected_in}."
            )
        if self.neck.out_feature_names != ("P3", "P4", "P5"):
            raise UVMConfigError(
                f"UVMSegmenter requires neck.out_feature_names == ('P3', 'P4', 'P5'), "
                f"got {self.neck.out_feature_names}."
            )
        act_test = build_activation(self.activation)
        if act_test is None:
            raise UVMConfigError(
                f"activation must resolve to a UVMModule, got {self.activation!r}."
            )
        if not isinstance(self.norm, str) or not self.norm.strip():
            raise UVMConfigError(f"norm must be a non-empty str, got {self.norm!r}.")
        if not isinstance(self.activation, str) or not self.activation.strip():
            raise UVMConfigError(f"activation must be a non-empty str, got {self.activation!r}.")
        if self.preset is not None and (
            not isinstance(self.preset, str) or not self.preset.strip()
        ):
            raise UVMConfigError(f"preset must be non-empty str or None, got {self.preset!r}.")
        object.__setattr__(self, "num_classes", cls_count)

    @classmethod
    def from_preset(
        cls,
        preset: str,
        *,
        num_classes: int = 2,
        use_c2: bool = True,
        **overrides: Any,
    ) -> UVMSegmenterConfig:
        if not isinstance(preset, str) or preset.strip().lower() not in SEGMENTER_PRESETS:
            raise UVMConfigError(
                f"Unknown segmenter preset {preset!r}; expected one of {SEGMENTER_PRESETS}."
            )
        key = preset.strip().lower()
        out_indices = (2, 3, 4, 5) if use_c2 else (3, 4, 5)
        bb_cfg = UVMBackboneConfig.from_preset(key, out_indices=out_indices)
        neck_cfg = UVMPANNeckConfig.for_preset(key)
        return cls(
            backbone=bb_cfg,
            neck=neck_cfg,
            num_classes=num_classes,
            use_c2=use_c2,
            preset=key,
            **overrides,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "backbone": self.backbone.to_dict(),
            "neck": self.neck.to_dict(),
            "num_classes": self.num_classes,
            "use_c2": self.use_c2,
            "norm": self.norm,
            "activation": self.activation,
            "preset": self.preset,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> UVMSegmenterConfig:
        """Reconstruct a ``UVMSegmenterConfig`` from a serialized dictionary."""
        if not isinstance(payload, Mapping):
            raise UVMConfigError(
                f"UVMSegmenterConfig.from_dict expects Mapping, got {type(payload).__name__}."
            )
        data = dict(payload)
        allowed_keys = {
            "backbone",
            "neck",
            "num_classes",
            "use_c2",
            "norm",
            "activation",
            "preset",
        }
        unknown_keys = sorted(set(data.keys()) - allowed_keys)
        if unknown_keys:
            raise UVMConfigError(f"Unknown segmenter config fields: {unknown_keys}.")
        if "backbone" not in data:
            raise UVMConfigError("Segmenter config payload requires 'backbone'.")
        if "neck" not in data or data["neck"] is None:
            raise UVMConfigError("Segmenter config payload requires 'neck'.")
        bb_raw = data["backbone"]
        data["backbone"] = (
            bb_raw if isinstance(bb_raw, UVMBackboneConfig) else UVMBackboneConfig.from_dict(bb_raw)
        )
        nk_raw = data["neck"]
        if not isinstance(nk_raw, UVMPANNeckConfig):
            if not isinstance(nk_raw, Mapping):
                raise UVMConfigError("Serialized neck config must be a Mapping.")
            nk_dict = dict(nk_raw)
            for seq_key in ("in_channels", "in_feature_names", "out_feature_names"):
                if seq_key in nk_dict:
                    seq_val = nk_dict[seq_key]
                    if not isinstance(seq_val, (tuple, list)):
                        raise UVMConfigError(
                            f"Serialized neck.{seq_key} must be a list or tuple, "
                            f"got {type(seq_val).__name__}."
                        )
                    nk_dict[seq_key] = tuple(seq_val)
            try:
                data["neck"] = UVMPANNeckConfig(**nk_dict)
            except TypeError as exc:
                raise UVMConfigError(f"Invalid serialized neck config: {exc}") from exc
        try:
            return cls(**data)
        except TypeError as exc:
            raise UVMConfigError(f"Invalid serialized segmenter config: {exc}") from exc


class UVMFPNSegDecoder(UVMModule):
    """Top-down FPN segmentation decoder fusing ``(P5, P4, P3)`` and optional ``C2``."""

    def __init__(
        self,
        *,
        neck_channels: int,
        c2_channels: int | None,
        num_classes: int,
        use_c2: bool,
        norm: str = "batchnorm",
        activation: str = "silu",
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.use_c2 = use_c2
        self.out_stride = 4 if use_c2 else 8

        self.up2 = UpsampleNearest2d(scale_factor=2)
        self.fuse_p4 = ConvBNAct(
            neck_channels,
            neck_channels,
            kernel_size=3,
            norm=norm,
            activation=activation,
            device=device,
            dtype=dtype,
        )
        self.fuse_p3 = ConvBNAct(
            neck_channels,
            neck_channels,
            kernel_size=3,
            norm=norm,
            activation=activation,
            device=device,
            dtype=dtype,
        )
        if use_c2:
            assert c2_channels is not None
            self.c2_proj: ConvBNAct | None = ConvBNAct(
                c2_channels,
                neck_channels,
                kernel_size=1,
                norm=norm,
                activation=activation,
                device=device,
                dtype=dtype,
            )
            self.fuse_c2: ConvBNAct | None = ConvBNAct(
                neck_channels,
                neck_channels,
                kernel_size=3,
                norm=norm,
                activation=activation,
                device=device,
                dtype=dtype,
            )
        else:
            self.add_module("c2_proj", None)
            self.add_module("fuse_c2", None)

        self.refine = ConvBNAct(
            neck_channels,
            neck_channels,
            kernel_size=3,
            norm=norm,
            activation=activation,
            device=device,
            dtype=dtype,
        )
        self.cls_head = Conv2d(
            neck_channels, num_classes, kernel_size=1, bias=True, device=device, dtype=dtype
        )
        self.up_out = UpsampleNearest2d(scale_factor=self.out_stride)

    def forward(
        self,
        pyramid: Mapping[str, torch.Tensor],
        c2_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.fuse_p4(pyramid["P4"] + self.up2(pyramid["P5"]))
        x = self.fuse_p3(pyramid["P3"] + self.up2(x))
        if self.use_c2:
            if c2_feat is None or self.c2_proj is None or self.fuse_c2 is None:
                raise UVMShapeError("UVMFPNSegDecoder with use_c2=True requires C2 feature map.")
            x = self.fuse_c2(self.c2_proj(c2_feat) + self.up2(x))
        x = self.refine(x)
        logits_low = self.cls_head(x)
        return cast(torch.Tensor, self.up_out(logits_low))


class UVMSegmenter(UVMModule):
    """From-scratch UVM semantic segmenter outputting dense ``(N, K, H, W)`` logits."""

    def __init__(
        self,
        config: UVMSegmenterConfig | None = None,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        cfg = UVMSegmenterConfig() if config is None else config
        if not isinstance(cfg, UVMSegmenterConfig):
            raise UVMConfigError(f"config must be UVMSegmenterConfig, got {type(cfg).__name__}.")
        target_dev = resolve_device(device) if device is not None else torch.device("cpu")
        target_dtype = _validate_supported_float_dtype(dtype, "UVMSegmenter")

        self.config = cfg
        self.backbone = UVMBackbone(cfg.backbone, device=target_dev, dtype=target_dtype)
        self.neck = UVMPANNeck(cfg.neck, device=target_dev, dtype=target_dtype)
        self.decoder = UVMFPNSegDecoder(
            neck_channels=cfg.neck.out_channels,
            c2_channels=cfg.backbone.stage_channels[0] if cfg.use_c2 else None,
            num_classes=cfg.num_classes,
            use_c2=cfg.use_c2,
            norm=cfg.norm,
            activation=cfg.activation,
            device=target_dev,
            dtype=target_dtype,
        )

    @property
    def num_classes(self) -> int:
        return self.config.num_classes

    @property
    def in_channels(self) -> int:
        return self.config.backbone.in_channels

    @property
    def max_stride(self) -> int:
        return self.config.backbone.max_stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise UVMConfigError(f"UVMSegmenter expected torch.Tensor, got {type(x).__name__}.")
        if not x.is_floating_point():
            raise UVMConfigError(f"UVMSegmenter requires floating-point tensor, got {x.dtype}.")
        if x.ndim != 4 or x.shape[0] < 1 or x.shape[1] != self.in_channels:
            raise UVMShapeError(
                f"UVMSegmenter expected 4D (N, {self.in_channels}, H, W), got {tuple(x.shape)}."
            )
        ref = next(self.parameters(), None)
        if ref is not None and not devices_match(x.device, ref.data.device):
            raise UVMDeviceError(
                f"Input tensor device ({x.device}) mismatches UVMSegmenter device "
                f"({ref.data.device})."
            )
        stage_feats = self.backbone(x)
        pyramid = self.neck(stage_feats)
        c2 = stage_feats["C2"] if self.config.use_c2 else None
        return cast(torch.Tensor, self.decoder(pyramid, c2))


def build_segmenter(
    *,
    config: UVMSegmenterConfig | None = None,
    preset: str | None = None,
    num_classes: int | None = None,
    use_c2: bool = True,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> UVMSegmenter:
    """Build a ``UVMSegmenter`` from explicit config or preset."""
    if config is not None and preset is not None:
        raise UVMConfigError("Provide either config or preset to build_segmenter(), not both.")
    if config is not None:
        resolved = config
    elif preset is not None:
        resolved = UVMSegmenterConfig.from_preset(
            preset, num_classes=2 if num_classes is None else num_classes, use_c2=use_c2
        )
    elif num_classes is not None:
        resolved = UVMSegmenterConfig.from_preset("small", num_classes=num_classes, use_c2=use_c2)
    else:
        resolved = UVMSegmenterConfig()
    return UVMSegmenter(resolved, device=device, dtype=dtype)


__all__ = [
    "SEGMENTER_PRESETS",
    "SUPPORTED_SEGMENTER_DTYPES",
    "UVMFPNSegDecoder",
    "UVMSegmenter",
    "UVMSegmenterConfig",
    "build_segmenter",
]
