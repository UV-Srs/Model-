"""From-scratch vision classification architecture built on UVMBackbone and UVM layers.

Purpose:
    Provide ``UVMClassifier``, a task-level CNN image classifier reusing
    ``UVMBackbone`` (and optionally ``UVMPANNeck``), ``AdaptiveAvgPool2d``,
    ``Flatten``, and ``Linear`` with random initialization (no pretrained weights
    and no ``torch.nn`` modules).

Public Interfaces:
    ``CLASSIFIER_PRESETS``, ``UVMClassifierConfig``, ``UVMClassifier``,
    ``build_classifier``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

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
from uvm.layers import AdaptiveAvgPool2d, Flatten, Linear, Sequential, build_activation

CLASSIFIER_PRESETS: tuple[str, ...] = BACKBONE_PRESETS
SUPPORTED_CLASSIFIER_DTYPES: tuple[torch.dtype, ...] = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)

_CLASSIFIER_PRESET_SPECS: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        preset_name: MappingProxyType({"preset": preset_name})
        for preset_name in CLASSIFIER_PRESETS
    }
)


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UVMConfigError(f"{name} must be a positive int, got {value!r}.")
    return value


def _validate_supported_float_dtype(dtype: torch.dtype | None, who: str) -> torch.dtype:
    resolved = torch.float32 if dtype is None else dtype
    if not isinstance(resolved, torch.dtype) or resolved not in SUPPORTED_CLASSIFIER_DTYPES:
        raise UVMConfigError(
            f"{who} requires dtype in {SUPPORTED_CLASSIFIER_DTYPES}, got {dtype!r}."
        )
    return resolved


@dataclass(frozen=True)
class UVMClassifierConfig:
    """Validated immutable configuration contract for ``UVMClassifier``."""

    backbone: UVMBackboneConfig = field(
        default_factory=lambda: UVMBackboneConfig.from_preset("small", out_indices=(5,))
    )
    num_classes: int = 10
    feature_key: str = "C5"
    use_neck: bool = False
    neck: UVMPANNeckConfig | None = None
    hidden_dim: int | None = None
    activation: str = "silu"
    preset: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.backbone, UVMBackboneConfig):
            raise UVMConfigError(
                f"backbone must be UVMBackboneConfig, got {type(self.backbone).__name__}."
            )
        cls_count = _validate_positive_int(self.num_classes, "num_classes")
        if not isinstance(self.use_neck, bool):
            raise UVMConfigError(f"use_neck must be a bool, got {type(self.use_neck).__name__}.")
        if not isinstance(self.feature_key, str) or not self.feature_key.strip():
            raise UVMConfigError(
                f"feature_key must be a non-empty string, got {self.feature_key!r}."
            )
        feat_key = self.feature_key.strip()

        stage_name_map = {2: "C2", 3: "C3", 4: "C4", 5: "C5"}
        bb_stage_names = {stage_name_map[idx] for idx in self.backbone.out_indices}

        if not self.use_neck:
            if self.neck is not None:
                raise UVMConfigError("neck must be None when use_neck=False.")
            if feat_key not in bb_stage_names:
                raise UVMConfigError(
                    f"feature_key {feat_key!r} is not produced by backbone.out_indices="
                    f"{self.backbone.out_indices} (available: {sorted(bb_stage_names)})."
                )
        else:
            if self.neck is None:
                raise UVMConfigError("neck must be provided when use_neck=True.")
            if not isinstance(self.neck, UVMPANNeckConfig):
                raise UVMConfigError(
                    f"neck must be UVMPANNeckConfig, got {type(self.neck).__name__}."
                )
            if not all(idx in self.backbone.out_indices for idx in (3, 4, 5)):
                raise UVMConfigError(
                    "use_neck=True requires backbone.out_indices to include (3, 4, 5), "
                    f"got {self.backbone.out_indices}."
                )
            expected_in = self.backbone.stage_channels[1:]
            if self.neck.in_feature_names != ("C3", "C4", "C5"):
                raise UVMConfigError(
                    "UVMClassifier with use_neck=True requires neck.in_feature_names="
                    f"('C3', 'C4', 'C5'), got {self.neck.in_feature_names}."
                )
            if self.neck.in_channels != expected_in:
                raise UVMConfigError(
                    f"neck.in_channels {self.neck.in_channels} does not match backbone "
                    f"(C3, C4, C5) channels {expected_in}."
                )
            if feat_key not in self.neck.out_feature_names:
                raise UVMConfigError(
                    f"feature_key {feat_key!r} must be in neck.out_feature_names="
                    f"{self.neck.out_feature_names} when use_neck=True."
                )

        if self.hidden_dim is not None:
            _validate_positive_int(self.hidden_dim, "hidden_dim")

        if not isinstance(self.activation, str) or not self.activation.strip():
            raise UVMConfigError(
                f"activation must be a non-empty string, got {self.activation!r}."
            )
        # Validate activation factory eagerly without leaking module instances.
        act_test = build_activation(self.activation)
        if act_test is None:
            raise UVMConfigError(
                "activation must resolve to a UVMModule (not None/'none'), "
                f"got {self.activation!r}."
            )

        if self.preset is not None and (
            not isinstance(self.preset, str) or not self.preset.strip()
        ):
            raise UVMConfigError(f"preset must be a non-empty string or None, got {self.preset!r}.")

        object.__setattr__(self, "num_classes", cls_count)
        object.__setattr__(self, "feature_key", feat_key)

    @classmethod
    def from_preset(
        cls,
        preset: str,
        *,
        num_classes: int,
        use_neck: bool = False,
        **overrides: Any,
    ) -> UVMClassifierConfig:
        """Build a validated ``UVMClassifierConfig`` from an immutable named preset."""
        if not isinstance(preset, str) or not preset.strip():
            raise UVMConfigError(f"preset must be a non-empty string, got {preset!r}.")
        key = preset.strip().lower()
        if key not in _CLASSIFIER_PRESET_SPECS:
            raise UVMConfigError(
                f"Unknown classifier preset {preset!r}; expected one of {CLASSIFIER_PRESETS}."
            )

        cfg_overrides = dict(overrides)
        raw_bb_overrides = cfg_overrides.pop("backbone_overrides", {})
        if not isinstance(raw_bb_overrides, Mapping):
            raise UVMConfigError(
                "backbone_overrides must be a Mapping, "
                f"got {type(raw_bb_overrides).__name__}."
            )
        bb_overrides = dict(raw_bb_overrides)
        out_indices = (3, 4, 5) if use_neck else (5,)
        bb_overrides.setdefault("out_indices", out_indices)
        backbone_cfg = UVMBackboneConfig.from_preset(key, **bb_overrides)

        if use_neck:
            neck_out = cfg_overrides.pop("neck_out_channels", None)
            neck_kwargs: dict[str, Any] = {}
            if neck_out is not None:
                neck_kwargs["out_channels"] = neck_out
            neck_cfg: UVMPANNeckConfig | None = UVMPANNeckConfig.for_preset(key, **neck_kwargs)
            default_feat_key = "P5"
        else:
            neck_cfg = None
            default_feat_key = "C5"

        cfg_overrides.setdefault("feature_key", default_feat_key)
        return cls(
            backbone=backbone_cfg,
            num_classes=num_classes,
            use_neck=use_neck,
            neck=neck_cfg,
            preset=key,
            **cfg_overrides,
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> UVMClassifierConfig:
        """Reconstruct a ``UVMClassifierConfig`` from a serialized dictionary."""
        if not isinstance(payload, Mapping):
            raise UVMConfigError(
                f"Classifier config payload must be a Mapping, got {type(payload).__name__}."
            )
        data = dict(payload)
        allowed_keys = {
            "preset",
            "num_classes",
            "feature_key",
            "use_neck",
            "hidden_dim",
            "activation",
            "backbone",
            "neck",
        }
        unknown_keys = sorted(set(data.keys()) - allowed_keys)
        if unknown_keys:
            raise UVMConfigError(f"Unknown classifier config fields: {unknown_keys}.")
        if "backbone" not in data:
            raise UVMConfigError("Classifier config payload requires 'backbone'.")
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
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration deterministically to JSON-safe Python primitives."""
        return {
            "preset": self.preset,
            "num_classes": self.num_classes,
            "feature_key": self.feature_key,
            "use_neck": self.use_neck,
            "hidden_dim": self.hidden_dim,
            "activation": self.activation,
            "backbone": self.backbone.to_dict(),
            "neck": self.neck.to_dict() if self.neck is not None else None,
        }


class UVMClassifier(UVMModule):
    """Custom from-scratch CNN image classifier composed from UVM primitives.

    Shape:
        - Input: ``(N, in_channels, H, W)`` with ``H, W >= min_input_size`` divisible by ``32``
        - Output: ``(N, num_classes)`` raw unnormalized class logits
    """

    def __init__(
        self,
        config: UVMClassifierConfig | None = None,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if config is None:
            cfg = UVMClassifierConfig()
        elif isinstance(config, UVMClassifierConfig):
            cfg = config
        else:
            raise UVMConfigError(
                f"UVMClassifier expected UVMClassifierConfig or None, got {type(config).__name__}."
            )

        target_device = resolve_device(device) if device is not None else torch.device("cpu")
        target_dtype = _validate_supported_float_dtype(dtype, "UVMClassifier")

        self.config = cfg
        self.backbone = UVMBackbone(cfg.backbone, device=target_device, dtype=target_dtype)
        if cfg.use_neck:
            assert cfg.neck is not None
            self.neck: UVMPANNeck | None = UVMPANNeck(
                cfg.neck, device=target_device, dtype=target_dtype
            )
            feat_channels = cfg.neck.out_channels
        else:
            self.add_module("neck", None)
            feat_channels = self.backbone.out_channels[cfg.feature_key]

        self.pool = AdaptiveAvgPool2d((1, 1))
        self.flatten = Flatten(start_dim=1, end_dim=-1)

        self.head: UVMModule
        if cfg.hidden_dim is None:
            self.head = Linear(
                feat_channels,
                cfg.num_classes,
                device=target_device,
                dtype=target_dtype,
            )
        else:
            act_mod = build_activation(cfg.activation)
            assert act_mod is not None
            self.head = Sequential(
                Linear(
                    feat_channels,
                    cfg.hidden_dim,
                    device=target_device,
                    dtype=target_dtype,
                ),
                act_mod,
                Linear(
                    cfg.hidden_dim,
                    cfg.num_classes,
                    device=target_device,
                    dtype=target_dtype,
                ),
            )

    def architecture_config(self) -> dict[str, Any]:
        """Return deterministic serializable architecture configuration."""
        return self.config.to_dict()

    def _validate_forward_input(self, x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor):
            raise UVMConfigError(
                f"UVMClassifier expected a torch.Tensor, got {type(x).__name__}."
            )
        if not x.is_floating_point():
            raise UVMConfigError(
                f"UVMClassifier requires a floating-point input tensor, got {x.dtype}."
            )
        if x.ndim != 4:
            raise UVMShapeError(
                f"UVMClassifier expects 4D NCHW input tensor, got shape {tuple(x.shape)}."
            )
        if x.shape[0] < 1:
            raise UVMShapeError(
                f"UVMClassifier requires batch size >= 1, got {tuple(x.shape)}."
            )
        expected_c = self.config.backbone.in_channels
        if x.shape[1] != expected_c:
            raise UVMShapeError(
                f"UVMClassifier expected {expected_c} input channels, got {x.shape[1]}."
            )
        min_sz = self.config.backbone.min_input_size
        max_s = self.config.backbone.max_stride
        h_in, w_in = int(x.shape[2]), int(x.shape[3])
        if h_in < min_sz or w_in < min_sz:
            raise UVMShapeError(
                f"UVMClassifier requires spatial size >= {min_sz}x{min_sz}, "
                f"got {(h_in, w_in)}."
            )
        if h_in % max_s != 0 or w_in % max_s != 0:
            raise UVMShapeError(
                f"UVMClassifier requires height and width divisible by {max_s}, "
                f"got {(h_in, w_in)}."
            )
        ref_param = next(self.parameters(), None)
        if ref_param is not None:
            if not devices_match(x.device, ref_param.device):
                raise UVMDeviceError(
                    f"UVMClassifier input device ({x.device}) does not match model "
                    f"device ({ref_param.device})."
                )
            if x.dtype != ref_param.dtype:
                raise UVMConfigError(
                    f"UVMClassifier input dtype ({x.dtype}) does not match model "
                    f"dtype ({ref_param.dtype})."
                )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract pooled 2D feature embedding ``(N, feat_channels)``."""
        self._validate_forward_input(x)
        stage_feats = self.backbone(x)
        feats = self.neck(stage_feats) if self.neck is not None else stage_feats
        target_map = feats[self.config.feature_key]
        pooled: torch.Tensor = self.flatten(self.pool(target_map))
        return pooled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw unnormalized class logits ``(N, num_classes)`` for batch ``x``."""
        emb = self.extract_features(x)
        logits: torch.Tensor = self.head(emb)
        return logits


def build_classifier(
    config: UVMClassifierConfig | Mapping[str, Any] | None = None,
    *,
    preset: str | None = None,
    num_classes: int | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> UVMClassifier:
    """Explicit stateless constructor for ``UVMClassifier`` without global mutable registries."""
    if config is not None and preset is not None:
        raise UVMConfigError("Pass either 'config' or 'preset', not both.")
    if config is not None and num_classes is not None:
        raise UVMConfigError(
            "Pass 'num_classes' inside 'config' rather than specifying both arguments."
        )

    resolved: UVMClassifierConfig
    if config is not None:
        if isinstance(config, UVMClassifierConfig):
            resolved = config
        elif isinstance(config, Mapping):
            resolved = UVMClassifierConfig.from_dict(config)
        else:
            raise UVMConfigError(
                "config must be UVMClassifierConfig, Mapping, or None, "
                f"got {type(config).__name__}."
            )
    elif preset is not None:
        if num_classes is None:
            raise UVMConfigError("num_classes must be provided when building with preset.")
        resolved = UVMClassifierConfig.from_preset(preset, num_classes=num_classes)
    elif num_classes is not None:
        resolved = UVMClassifierConfig(num_classes=num_classes)
    else:
        resolved = UVMClassifierConfig()

    return UVMClassifier(resolved, device=device, dtype=dtype)


__all__ = [
    "CLASSIFIER_PRESETS",
    "SUPPORTED_CLASSIFIER_DTYPES",
    "UVMClassifier",
    "UVMClassifierConfig",
    "build_classifier",
]
