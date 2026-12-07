"""Bidirectional Path-Augmented FPN Neck (`UVMPANNeck`) for multi-scale fusion (UVM Backbone v0.1).

Purpose:
    Fuse multi-scale feature maps ``(C3, C4, C5)`` across top-down semantic refinement
    and bottom-up spatial edge pathways to produce pyramid features ``(P3, P4, P5)`` of
    uniform channel width ``out_channels``. Remains strictly task-agnostic (no detection heads).

Tensor Shapes:
    - Inputs: ``C3: (N, c3_ch, 4*H5, 4*W5)``, ``C4: (N, c4_ch, 2*H5, 2*W5)``,
      ``C5: (N, c5_ch, H5, W5)`` supporting arbitrary rectangular ``(H5, W5) >= (1, 1)``.
    - Outputs: ``dict[str, torch.Tensor]`` keyed by ``out_feature_names`` (``("P3", "P4", "P5")``),
      with ``P3: (N, F, 4*H5, 4*W5)``, ``P4: (N, F, 2*H5, 2*W5)``, ``P5: (N, F, H5, W5)``.

Dependencies:
    ``dataclasses``, ``collections.abc``, ``torch``, ``uvm.core.*``, ``uvm.layers.*``.
    Never imports ``uvm.tasks`` or task-specific heads.

Error Conditions:
    Raises ``UVMConfigError`` on invalid config specs or input container types, and
    ``UVMShapeError`` on missing features, wrong feature ordering, mismatched channels,
    batch/device/dtype mismatches, or broken 2x spatial pyramid ratios.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from uvm.architectures.backbone import UVMBackbone
from uvm.core.device import devices_match, resolve_device
from uvm.core.exceptions import UVMConfigError, UVMShapeError
from uvm.core.module import UVMModule
from uvm.layers.blocks import ConvBNAct, ResidualBlock
from uvm.layers.shape import UpsampleNearest2d

_NECK_PRESET_WIDTHS: dict[str, tuple[tuple[int, int, int], int]] = {
    "micro": ((48, 96, 128), 48),
    "nano": ((64, 128, 256), 64),
    "small": ((96, 192, 384), 128),
    "base": ((128, 256, 512), 192),
}


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UVMConfigError(f"{name} must be a positive int, got {value!r}.")
    return value


def _validate_name_triple(names: Any, label: str) -> tuple[str, str, str]:
    if not isinstance(names, (tuple, list)) or len(names) != 3:
        raise UVMConfigError(f"{label} must be a 3-element tuple of non-empty strings.")
    cleaned: list[str] = []
    for idx, item in enumerate(names):
        if not isinstance(item, str) or not item.strip():
            raise UVMConfigError(f"{label}[{idx}] must be a non-empty string, got {item!r}.")
        val = item.strip()
        if val in cleaned:
            raise UVMConfigError(f"Duplicate feature name {val!r} in {label}.")
        cleaned.append(val)
    return (cleaned[0], cleaned[1], cleaned[2])


@dataclass(frozen=True)
class UVMPANNeckConfig:
    """Validated configuration contract for ``UVMPANNeck``."""

    in_channels: tuple[int, int, int] = (96, 192, 384)
    out_channels: int = 128
    in_feature_names: tuple[str, str, str] = ("C3", "C4", "C5")
    out_feature_names: tuple[str, str, str] = ("P3", "P4", "P5")
    norm: str = "batchnorm"
    activation: str = "silu"

    def __post_init__(self) -> None:
        if not isinstance(self.in_channels, (tuple, list)) or len(self.in_channels) != 3:
            raise UVMConfigError(
                f"in_channels must be a 3-tuple (c3, c4, c5), got {self.in_channels!r}."
            )
        c3 = _validate_positive_int(self.in_channels[0], "in_channels[0]")
        c4 = _validate_positive_int(self.in_channels[1], "in_channels[1]")
        c5 = _validate_positive_int(self.in_channels[2], "in_channels[2]")
        out_c = _validate_positive_int(self.out_channels, "out_channels")

        in_names = _validate_name_triple(self.in_feature_names, "in_feature_names")
        out_names = _validate_name_triple(self.out_feature_names, "out_feature_names")

        if not isinstance(self.norm, str) or not self.norm.strip():
            raise UVMConfigError(f"norm must be a non-empty string, got {self.norm!r}.")
        if not isinstance(self.activation, str) or not self.activation.strip():
            raise UVMConfigError(f"activation must be a non-empty string, got {self.activation!r}.")

        object.__setattr__(self, "in_channels", (c3, c4, c5))
        object.__setattr__(self, "out_channels", out_c)
        object.__setattr__(self, "in_feature_names", in_names)
        object.__setattr__(self, "out_feature_names", out_names)

    @classmethod
    def for_preset(cls, preset: str, **overrides: Any) -> UVMPANNeckConfig:
        """Build a ``UVMPANNeckConfig`` matched to a canonical UVM preset."""
        if not isinstance(preset, str) or not preset.strip():
            raise UVMConfigError(f"preset must be a non-empty string, got {preset!r}.")
        key = preset.strip().lower()
        if key not in _NECK_PRESET_WIDTHS:
            raise UVMConfigError(
                f"Unknown neck preset {preset!r}; expected one of {tuple(_NECK_PRESET_WIDTHS)}."
            )
        in_cs, out_c = _NECK_PRESET_WIDTHS[key]
        kwargs: dict[str, Any] = {"in_channels": in_cs, "out_channels": out_c}
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def for_backbone(
        cls,
        backbone: UVMBackbone,
        out_channels: int | None = None,
        *,
        in_feature_names: tuple[str, str, str] = ("C3", "C4", "C5"),
        out_feature_names: tuple[str, str, str] = ("P3", "P4", "P5"),
    ) -> UVMPANNeckConfig:
        """Infer input channels directly from an initialized ``UVMBackbone``."""
        if not isinstance(backbone, UVMBackbone):
            raise UVMConfigError(
                f"for_backbone() expects UVMBackbone, got {type(backbone).__name__}."
            )
        bb_channels = backbone.out_channels
        missing = [name for name in in_feature_names if name not in bb_channels]
        if missing:
            raise UVMConfigError(
                f"Backbone missing required feature outputs {missing}; "
                f"available={tuple(bb_channels)}."
            )
        in_cs = (
            bb_channels[in_feature_names[0]],
            bb_channels[in_feature_names[1]],
            bb_channels[in_feature_names[2]],
        )
        if out_channels is None:
            preset_key = (backbone.config.preset or "").strip().lower()
            resolved_out = (
                _NECK_PRESET_WIDTHS[preset_key][1]
                if preset_key in _NECK_PRESET_WIDTHS
                else in_cs[0]
            )
        else:
            resolved_out = _validate_positive_int(out_channels, "out_channels")
        return cls(
            in_channels=in_cs,
            out_channels=resolved_out,
            in_feature_names=in_feature_names,
            out_feature_names=out_feature_names,
            norm=backbone.config.norm,
            activation=backbone.config.activation,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize neck configuration to JSON-safe Python primitives."""
        return {
            "in_channels": list(self.in_channels),
            "out_channels": self.out_channels,
            "in_feature_names": list(self.in_feature_names),
            "out_feature_names": list(self.out_feature_names),
            "norm": self.norm,
            "activation": self.activation,
        }


class UVMPANNeck(UVMModule):
    """Bidirectional Top-Down + Bottom-Up Path-Augmented FPN neck (UVM Backbone v0.1)."""

    def __init__(
        self,
        config: UVMPANNeckConfig | None = None,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if config is None:
            cfg = UVMPANNeckConfig()
        elif isinstance(config, UVMPANNeckConfig):
            cfg = config
        else:
            raise UVMConfigError(
                f"UVMPANNeck expected UVMPANNeckConfig or None, got {type(config).__name__}."
            )

        target_device = resolve_device(device) if device is not None else torch.device("cpu")
        target_dtype = dtype if dtype is not None else torch.float32
        if not target_dtype.is_floating_point:
            raise UVMConfigError(
                f"UVMPANNeck requires a floating-point dtype, got {target_dtype}."
            )

        self.config: UVMPANNeckConfig = cfg
        c3_ch, c4_ch, c5_ch = cfg.in_channels
        width = cfg.out_channels

        self.lat5 = ConvBNAct(
            c5_ch, width, kernel_size=1, stride=1, padding=0,
            norm=cfg.norm, activation=cfg.activation, device=target_device, dtype=target_dtype,
        )
        self.lat4 = ConvBNAct(
            c4_ch, width, kernel_size=1, stride=1, padding=0,
            norm=cfg.norm, activation=cfg.activation, device=target_device, dtype=target_dtype,
        )
        self.lat3 = ConvBNAct(
            c3_ch, width, kernel_size=1, stride=1, padding=0,
            norm=cfg.norm, activation=cfg.activation, device=target_device, dtype=target_dtype,
        )

        self.up4 = UpsampleNearest2d(scale_factor=2)
        self.td4_reduce = ConvBNAct(
            width * 2, width, kernel_size=1, stride=1, padding=0,
            norm=cfg.norm, activation=cfg.activation, device=target_device, dtype=target_dtype,
        )
        self.td4_block = ResidualBlock(
            width, width, stride=1, norm=cfg.norm, activation=cfg.activation,
            device=target_device, dtype=target_dtype,
        )

        self.up3 = UpsampleNearest2d(scale_factor=2)
        self.td3_reduce = ConvBNAct(
            width * 2, width, kernel_size=1, stride=1, padding=0,
            norm=cfg.norm, activation=cfg.activation, device=target_device, dtype=target_dtype,
        )
        self.td3_block = ResidualBlock(
            width, width, stride=1, norm=cfg.norm, activation=cfg.activation,
            device=target_device, dtype=target_dtype,
        )

        self.bu3_down = ConvBNAct(
            width, width, kernel_size=3, stride=2, padding=1,
            norm=cfg.norm, activation=cfg.activation, device=target_device, dtype=target_dtype,
        )
        self.bu4_reduce = ConvBNAct(
            width * 2, width, kernel_size=1, stride=1, padding=0,
            norm=cfg.norm, activation=cfg.activation, device=target_device, dtype=target_dtype,
        )
        self.bu4_block = ResidualBlock(
            width, width, stride=1, norm=cfg.norm, activation=cfg.activation,
            device=target_device, dtype=target_dtype,
        )

        self.bu4_down = ConvBNAct(
            width, width, kernel_size=3, stride=2, padding=1,
            norm=cfg.norm, activation=cfg.activation, device=target_device, dtype=target_dtype,
        )
        self.bu5_reduce = ConvBNAct(
            width * 2, width, kernel_size=1, stride=1, padding=0,
            norm=cfg.norm, activation=cfg.activation, device=target_device, dtype=target_dtype,
        )
        self.bu5_block = ResidualBlock(
            width, width, stride=1, norm=cfg.norm, activation=cfg.activation,
            device=target_device, dtype=target_dtype,
        )

    @property
    def out_feature_names(self) -> tuple[str, str, str]:
        """Return ordered pyramid output names (default ``('P3', 'P4', 'P5')``)."""
        return self.config.out_feature_names

    @property
    def out_channels(self) -> dict[str, int]:
        """Map each pyramid output name to uniform neck width ``out_channels``."""
        return {name: self.config.out_channels for name in self.config.out_feature_names}

    def _extract_and_validate(
        self,
        features: Mapping[str, torch.Tensor] | Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        req_names = self.config.in_feature_names
        if isinstance(features, Mapping):
            missing = [name for name in req_names if name not in features]
            if missing:
                raise UVMShapeError(
                    f"UVMPANNeck missing required feature map keys {missing}; "
                    f"expected {req_names}, got {tuple(features.keys())}."
                )
            c3, c4, c5 = features[req_names[0]], features[req_names[1]], features[req_names[2]]
        elif isinstance(features, Sequence) and not isinstance(features, (str, bytes)):
            if len(features) != 3:
                raise UVMShapeError(
                    f"UVMPANNeck expected 3 ordered feature maps {req_names}, got {len(features)}."
                )
            c3, c4, c5 = features[0], features[1], features[2]
        else:
            raise UVMConfigError(
                "UVMPANNeck.forward() expects a Mapping[str, Tensor] or 3-Tensor Sequence, "
                f"got {type(features).__name__}."
            )

        items = tuple(zip(req_names, (c3, c4, c5), self.config.in_channels, strict=True))
        for name, tensor, expected_c in items:
            if not isinstance(tensor, torch.Tensor):
                raise UVMConfigError(
                    f"UVMPANNeck feature {name!r} must be a torch.Tensor, "
                    f"got {type(tensor).__name__}."
                )
            if not tensor.is_floating_point():
                raise UVMConfigError(
                    f"UVMPANNeck feature {name!r} must be floating-point, got {tensor.dtype}."
                )
            if tensor.ndim != 4:
                raise UVMShapeError(
                    f"UVMPANNeck feature {name!r} must be 4D NCHW, got {tuple(tensor.shape)}."
                )
            if tensor.shape[1] != expected_c:
                raise UVMShapeError(
                    f"UVMPANNeck channel mismatch for {name!r}: expected {expected_c}, "
                    f"got {tensor.shape[1]}."
                )

        batch_n = c3.shape[0]
        if c4.shape[0] != batch_n or c5.shape[0] != batch_n:
            raise UVMShapeError(
                f"UVMPANNeck batch size mismatch across levels: "
                f"{(c3.shape[0], c4.shape[0], c5.shape[0])}."
            )
        if not devices_match(c3.device, c4.device) or not devices_match(c3.device, c5.device):
            raise UVMShapeError(
                f"UVMPANNeck feature maps must reside on the same device: "
                f"{(c3.device, c4.device, c5.device)}."
            )
        if c3.dtype != c4.dtype or c3.dtype != c5.dtype:
            raise UVMShapeError(
                f"UVMPANNeck feature maps must share dtype: {(c3.dtype, c4.dtype, c5.dtype)}."
            )

        h3, w3 = c3.shape[2], c3.shape[3]
        h4, w4 = c4.shape[2], c4.shape[3]
        h5, w5 = c5.shape[2], c5.shape[3]
        if h5 < 1 or w5 < 1 or h4 != 2 * h5 or w4 != 2 * w5 or h3 != 2 * h4 or w3 != 2 * w4:
            raise UVMShapeError(
                f"UVMPANNeck requires 2x pyramid hierarchy (H3=2*H4=4*H5, W3=2*W4=4*W5 >= 1); "
                f"got C3={(h3, w3)}, C4={(h4, w4)}, C5={(h5, w5)}."
            )
        return c3, c4, c5

    def forward(
        self,
        features: Mapping[str, torch.Tensor] | Sequence[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Compute bidirectional fused pyramid feature maps ``(P3, P4, P5)``."""
        c3, c4, c5 = self._extract_and_validate(features)

        l5 = self.lat5(c5)
        l4 = self.lat4(c4)
        l3 = self.lat3(c3)

        t4 = self.td4_block(self.td4_reduce(torch.cat((self.up4(l5), l4), dim=1)))
        p3 = self.td3_block(self.td3_reduce(torch.cat((self.up3(t4), l3), dim=1)))

        p4 = self.bu4_block(self.bu4_reduce(torch.cat((self.bu3_down(p3), t4), dim=1)))
        p5 = self.bu5_block(self.bu5_reduce(torch.cat((self.bu4_down(p4), l5), dim=1)))

        out_names = self.config.out_feature_names
        return {out_names[0]: p3, out_names[1]: p4, out_names[2]: p5}
