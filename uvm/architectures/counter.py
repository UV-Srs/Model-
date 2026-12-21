"""From-scratch direct scalar object-counting architecture built on UVMBackbone."""

from __future__ import annotations

import math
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
from uvm.layers import AdaptiveAvgPool2d, Flatten, Linear, Sequential, Softplus, build_activation

COUNTER_PRESETS: tuple[str, ...] = BACKBONE_PRESETS
SUPPORTED_COUNTER_DTYPES: tuple[torch.dtype, ...] = (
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
    if not isinstance(resolved, torch.dtype) or resolved not in SUPPORTED_COUNTER_DTYPES:
        raise UVMConfigError(
            f"{who} requires dtype in {SUPPORTED_COUNTER_DTYPES}, got {dtype!r}."
        )
    return resolved


@dataclass(frozen=True)
class CountingOutput:
    """Structured counting inference output exposing raw float and rounded integer counts."""

    raw_counts: torch.Tensor
    rounded_counts: torch.Tensor


@dataclass(frozen=True)
class UVMCounterConfig:
    """Validated immutable configuration contract for direct-count ``UVMCounter``."""

    backbone: UVMBackboneConfig = field(
        default_factory=lambda: UVMBackboneConfig.from_preset("small", out_indices=(5,))
    )
    feature_key: str = "C5"
    use_neck: bool = False
    neck: UVMPANNeckConfig | None = None
    hidden_dim: int | None = None
    activation: str = "silu"
    softplus_beta: float = 1.0
    softplus_threshold: float = 20.0
    preset: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.backbone, UVMBackboneConfig):
            raise UVMConfigError(
                f"backbone must be UVMBackboneConfig, got {type(self.backbone).__name__}."
            )
        if not isinstance(self.use_neck, bool):
            raise UVMConfigError(f"use_neck must be a bool, got {type(self.use_neck).__name__}.")
        if not isinstance(self.feature_key, str) or not self.feature_key.strip():
            raise UVMConfigError(f"feature_key must be non-empty str, got {self.feature_key!r}.")
        feat_key = self.feature_key.strip()

        stage_name_map = {2: "C2", 3: "C3", 4: "C4", 5: "C5"}
        bb_stage_names = {stage_name_map[idx] for idx in self.backbone.out_indices}
        if not self.use_neck:
            if self.neck is not None:
                raise UVMConfigError("neck must be None when use_neck=False.")
            if feat_key not in bb_stage_names:
                raise UVMConfigError(
                    f"feature_key {feat_key!r} is not in backbone stages {sorted(bb_stage_names)}."
                )
        else:
            if self.neck is None or not isinstance(self.neck, UVMPANNeckConfig):
                raise UVMConfigError("neck must be UVMPANNeckConfig when use_neck=True.")
            if not all(idx in self.backbone.out_indices for idx in (3, 4, 5)):
                raise UVMConfigError(
                    "use_neck=True requires backbone.out_indices to include (3, 4, 5)."
                )
            if self.neck.in_channels != self.backbone.stage_channels[1:]:
                raise UVMConfigError("neck.in_channels mismatches backbone (C3, C4, C5) channels.")
            if feat_key not in self.neck.out_feature_names:
                raise UVMConfigError(
                    f"feature_key {feat_key!r} must be in {self.neck.out_feature_names}."
                )

        if self.hidden_dim is not None:
            _validate_positive_int(self.hidden_dim, "hidden_dim")
        if not isinstance(self.activation, str) or not self.activation.strip():
            raise UVMConfigError(f"activation must be a non-empty str, got {self.activation!r}.")
        act_test = build_activation(self.activation)
        if act_test is None:
            raise UVMConfigError(f"activation must resolve to UVMModule, got {self.activation!r}.")
        if self.preset is not None and (
            not isinstance(self.preset, str) or not self.preset.strip()
        ):
            raise UVMConfigError(f"preset must be non-empty str or None, got {self.preset!r}.")

        for name, val in (
            ("softplus_beta", self.softplus_beta),
            ("softplus_threshold", self.softplus_threshold),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) <= 0.0
            ):
                raise UVMConfigError(f"{name} must be finite float > 0, got {val!r}.")

        object.__setattr__(self, "feature_key", feat_key)
        object.__setattr__(self, "softplus_beta", float(self.softplus_beta))
        object.__setattr__(self, "softplus_threshold", float(self.softplus_threshold))

    @classmethod
    def from_preset(
        cls,
        preset: str,
        *,
        use_neck: bool = False,
        **overrides: Any,
    ) -> UVMCounterConfig:
        if not isinstance(preset, str) or preset.strip().lower() not in COUNTER_PRESETS:
            raise UVMConfigError(
                f"Unknown counter preset {preset!r}; expected one of {COUNTER_PRESETS}."
            )
        key = preset.strip().lower()
        out_indices = (3, 4, 5) if use_neck else (5,)
        bb_cfg = UVMBackboneConfig.from_preset(key, out_indices=out_indices)
        neck_cfg = UVMPANNeckConfig.for_preset(key) if use_neck else None
        feat_key = overrides.pop("feature_key", "P5" if use_neck else "C5")
        return cls(
            backbone=bb_cfg,
            feature_key=feat_key,
            use_neck=use_neck,
            neck=neck_cfg,
            preset=key,
            **overrides,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "backbone": self.backbone.to_dict(),
            "feature_key": self.feature_key,
            "use_neck": self.use_neck,
            "neck": self.neck.to_dict() if self.neck is not None else None,
            "hidden_dim": self.hidden_dim,
            "activation": self.activation,
            "softplus_beta": self.softplus_beta,
            "softplus_threshold": self.softplus_threshold,
            "preset": self.preset,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> UVMCounterConfig:
        """Reconstruct a ``UVMCounterConfig`` from a serialized dictionary."""
        if not isinstance(payload, Mapping):
            raise UVMConfigError(
                f"UVMCounterConfig.from_dict expects Mapping, got {type(payload).__name__}."
            )
        data = dict(payload)
        allowed_keys = {
            "backbone",
            "feature_key",
            "use_neck",
            "neck",
            "hidden_dim",
            "activation",
            "softplus_beta",
            "softplus_threshold",
            "preset",
        }
        unknown_keys = sorted(set(data.keys()) - allowed_keys)
        if unknown_keys:
            raise UVMConfigError(f"Unknown counter config fields: {unknown_keys}.")
        if "backbone" not in data:
            raise UVMConfigError("Counter config payload requires 'backbone'.")
        bb_raw = data["backbone"]
        data["backbone"] = (
            bb_raw if isinstance(bb_raw, UVMBackboneConfig) else UVMBackboneConfig.from_dict(bb_raw)
        )
        if data.get("neck") is not None:
            nk_raw = data["neck"]
            if not isinstance(nk_raw, UVMPANNeckConfig):
                if not isinstance(nk_raw, Mapping):
                    raise UVMConfigError("Serialized neck config must be a Mapping or None.")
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
            raise UVMConfigError(f"Invalid serialized counter config: {exc}") from exc


class UVMCounter(UVMModule):
    """From-scratch UVM direct scalar object counter outputting ``(N, 1)`` counts >= 0."""

    def __init__(
        self,
        config: UVMCounterConfig | None = None,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        cfg = UVMCounterConfig() if config is None else config
        if not isinstance(cfg, UVMCounterConfig):
            raise UVMConfigError(f"config must be UVMCounterConfig, got {type(cfg).__name__}.")
        target_dev = resolve_device(device) if device is not None else torch.device("cpu")
        target_dtype = _validate_supported_float_dtype(dtype, "UVMCounter")

        self.config = cfg
        self.backbone = UVMBackbone(cfg.backbone, device=target_dev, dtype=target_dtype)
        if cfg.use_neck and cfg.neck is not None:
            self.neck: UVMPANNeck | None = UVMPANNeck(
                cfg.neck, device=target_dev, dtype=target_dtype
            )
            head_in_ch = cfg.neck.out_channels
        else:
            self.add_module("neck", None)
            head_in_ch = self.backbone.out_channels[cfg.feature_key]

        self.pool = AdaptiveAvgPool2d((1, 1))
        self.flatten = Flatten()
        sp = Softplus(beta=cfg.softplus_beta, threshold=cfg.softplus_threshold)
        if cfg.hidden_dim is not None:
            act = build_activation(cfg.activation)
            assert act is not None
            self.head: UVMModule = Sequential(
                Linear(head_in_ch, cfg.hidden_dim, device=target_dev, dtype=target_dtype),
                act,
                Linear(cfg.hidden_dim, 1, device=target_dev, dtype=target_dtype),
                sp,
            )
        else:
            self.head = Sequential(
                Linear(head_in_ch, 1, device=target_dev, dtype=target_dtype),
                sp,
            )

    @property
    def in_channels(self) -> int:
        return self.config.backbone.in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor):
            raise UVMConfigError(f"UVMCounter expected torch.Tensor, got {type(x).__name__}.")
        if not x.is_floating_point():
            raise UVMConfigError(f"UVMCounter requires floating-point tensor, got {x.dtype}.")
        if x.ndim != 4 or x.shape[0] < 1 or x.shape[1] != self.in_channels:
            raise UVMShapeError(
                f"UVMCounter expected 4D (N, {self.in_channels}, H, W), got {tuple(x.shape)}."
            )
        ref = next(self.parameters(), None)
        if ref is not None and not devices_match(x.device, ref.data.device):
            raise UVMDeviceError(
                f"Input tensor device ({x.device}) mismatches UVMCounter device "
                f"({ref.data.device})."
            )
        stage_feats = self.backbone(x)
        feat_map = (
            self.neck(stage_feats)[self.config.feature_key]
            if self.neck is not None
            else stage_feats[self.config.feature_key]
        )
        pooled = self.flatten(self.pool(feat_map))
        return cast(torch.Tensor, self.head(pooled))

    def predict_counts(self, x: torch.Tensor) -> CountingOutput:
        """Return both continuous non-negative raw counts and integer-rounded counts."""
        raw = self.forward(x).squeeze(1)
        rounded = torch.round(raw).to(dtype=torch.int64)
        return CountingOutput(raw_counts=raw, rounded_counts=rounded)


def build_counter(
    *,
    config: UVMCounterConfig | None = None,
    preset: str | None = None,
    use_neck: bool = False,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> UVMCounter:
    """Build a ``UVMCounter`` from explicit config or preset."""
    if config is not None and preset is not None:
        raise UVMConfigError("Provide either config or preset to build_counter(), not both.")
    if config is not None:
        resolved = config
    elif preset is not None:
        resolved = UVMCounterConfig.from_preset(preset, use_neck=use_neck)
    else:
        resolved = UVMCounterConfig()
    return UVMCounter(resolved, device=device, dtype=dtype)


__all__ = [
    "COUNTER_PRESETS",
    "SUPPORTED_COUNTER_DTYPES",
    "CountingOutput",
    "UVMCounter",
    "UVMCounterConfig",
    "build_counter",
]
