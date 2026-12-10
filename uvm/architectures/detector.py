"""From-scratch FCOS-style object detection architecture built on UVMBackbone and UVMPANNeck.

Purpose:
    Provide ``UVMFCOSDetector``, an anchor-free multi-scale object detector reusing
    ``UVMBackbone`` (``C3/C4/C5`` at strides ``(8, 16, 32)``) and ``UVMPANNeck``
    (``P3/P4/P5``), with shared convolutional classification/regression towers,
    regression-attached centerness logits, and learnable per-level distance scales.

Output Contract:
    Emits ``FCOSDetectionOutput`` containing raw classification logits ``(N, A, C)``,
    non-negative pixel-space ``(l, t, r, b)`` distances ``(N, A, 4)``, and raw
    centerness logits ``(N, A)`` flattened in canonical ``(P3 -> P4 -> P5)`` then
    row-major ``(y, x)`` order matching ``uvm.ops.fcos.generate_grid_points()``.
    Performs forward feature prediction only (no losses, targets, or NMS inside forward).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

import torch

from uvm.architectures.backbone import (
    BACKBONE_PRESETS,
    UVMBackbone,
    UVMBackboneConfig,
)
from uvm.architectures.neck import UVMPANNeck, UVMPANNeckConfig
from uvm.core.device import devices_match, ensure_same_device, resolve_device
from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMDeviceError,
    UVMShapeError,
)
from uvm.core.module import UVMModule
from uvm.core.parameter import UVMParameter
from uvm.core.validation import assert_finite
from uvm.layers import Conv2d, ConvBNAct, Sequential, build_activation, init

DETECTOR_PRESETS: tuple[str, ...] = BACKBONE_PRESETS
DETECTOR_STRIDES: tuple[int, int, int] = (8, 16, 32)
SUPPORTED_DETECTOR_DTYPES: tuple[torch.dtype, ...] = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)

_DETECTOR_PRESET_SPECS: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        preset_name: MappingProxyType({"preset": preset_name, "strides": DETECTOR_STRIDES})
        for preset_name in DETECTOR_PRESETS
    }
)


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UVMConfigError(f"{name} must be a positive int, got {value!r}.")
    return value


def _validate_supported_float_dtype(dtype: torch.dtype | None, who: str) -> torch.dtype:
    resolved = torch.float32 if dtype is None else dtype
    if not isinstance(resolved, torch.dtype) or resolved not in SUPPORTED_DETECTOR_DTYPES:
        raise UVMConfigError(
            f"{who} requires dtype in {SUPPORTED_DETECTOR_DTYPES}, got {dtype!r}."
        )
    return resolved


@dataclass(frozen=True, slots=True)
class FCOSDetectionOutput:
    """Validated FCOS detector predictions and feature-map metadata.

    Note:
        Freezing the dataclass prevents attribute reassignment on this container, while
        ``cls_logits``, ``reg_preds``, and ``ctr_logits`` remain standard ``torch.Tensor``
        objects (mutable tensor storage).
    """

    cls_logits: torch.Tensor
    reg_preds: torch.Tensor
    ctr_logits: torch.Tensor
    feature_shapes: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    strides: tuple[int, int, int]

    def __post_init__(self) -> None:
        for name, tensor in (
            ("cls_logits", self.cls_logits),
            ("reg_preds", self.reg_preds),
            ("ctr_logits", self.ctr_logits),
        ):
            if not isinstance(tensor, torch.Tensor):
                raise UVMConfigError(
                    f"FCOSDetectionOutput.{name} must be torch.Tensor, got {type(tensor).__name__}."
                )
            if not tensor.is_floating_point():
                raise UVMConfigError(
                    f"FCOSDetectionOutput.{name} must be floating-point, got {tensor.dtype}."
                )

        ensure_same_device(self.cls_logits, self.reg_preds, self.ctr_logits)
        if not (self.cls_logits.dtype == self.reg_preds.dtype == self.ctr_logits.dtype):
            raise UVMConfigError(
                "FCOSDetectionOutput prediction tensors must share dtype, got "
                f"{(self.cls_logits.dtype, self.reg_preds.dtype, self.ctr_logits.dtype)}."
            )

        if not isinstance(self.strides, tuple) or self.strides != DETECTOR_STRIDES:
            raise UVMConfigError(
                f"FCOSDetectionOutput requires strides={DETECTOR_STRIDES}, got {self.strides!r}."
            )
        if not isinstance(self.feature_shapes, tuple) or len(self.feature_shapes) != 3:
            raise UVMShapeError(
                "FCOSDetectionOutput requires exactly 3 (H, W) feature_shapes, "
                f"got {self.feature_shapes!r}."
            )
        expected_points = 0
        for lvl_idx, pair in enumerate(self.feature_shapes):
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise UVMShapeError(
                    f"feature_shapes[{lvl_idx}] must be a (H, W) tuple, got {pair!r}."
                )
            h_val, w_val = pair
            if (
                isinstance(h_val, bool)
                or isinstance(w_val, bool)
                or not isinstance(h_val, int)
                or not isinstance(w_val, int)
                or h_val < 1
                or w_val < 1
            ):
                raise UVMShapeError(
                    f"feature_shapes[{lvl_idx}] must contain ints >= 1, got {pair!r}."
                )
            expected_points += h_val * w_val

        if self.cls_logits.ndim != 3 or self.cls_logits.shape[2] < 1:
            raise UVMShapeError(
                "cls_logits must have shape (N, A, num_classes) with num_classes >= 1, "
                f"got {tuple(self.cls_logits.shape)}."
            )
        if self.reg_preds.ndim != 3 or self.reg_preds.shape[2] != 4:
            raise UVMShapeError(
                f"reg_preds must have shape (N, A, 4), got {tuple(self.reg_preds.shape)}."
            )
        if self.ctr_logits.ndim != 2:
            raise UVMShapeError(
                f"ctr_logits must have shape (N, A), got {tuple(self.ctr_logits.shape)}."
            )

        batch_n = self.cls_logits.shape[0]
        if batch_n < 1 or self.reg_preds.shape[0] != batch_n or self.ctr_logits.shape[0] != batch_n:
            raise UVMShapeError(
                "Batch size mismatch across FCOSDetectionOutput predictions: "
                f"{(self.cls_logits.shape[0], self.reg_preds.shape[0], self.ctr_logits.shape[0])}."
            )
        if (
            self.cls_logits.shape[1] != expected_points
            or self.reg_preds.shape[1] != expected_points
            or self.ctr_logits.shape[1] != expected_points
        ):
            actual_pts = (
                self.cls_logits.shape[1],
                self.reg_preds.shape[1],
                self.ctr_logits.shape[1],
            )
            raise UVMShapeError(
                f"Point count mismatch: expected {expected_points} from {self.feature_shapes}, "
                f"got {actual_pts}."
            )

        assert_finite(self.cls_logits, name="cls_logits")
        assert_finite(self.reg_preds, name="reg_preds")
        assert_finite(self.ctr_logits, name="ctr_logits")
        if bool(torch.any(self.reg_preds < 0.0).item()):
            raise UVMDataValidationError(
                "FCOSDetectionOutput.reg_preds cannot contain negative values."
            )


@dataclass(frozen=True)
class UVMFCOSDetectorConfig:
    """Validated immutable configuration contract for ``UVMFCOSDetector``."""

    backbone: UVMBackboneConfig = field(
        default_factory=lambda: UVMBackboneConfig.from_preset("small", out_indices=(3, 4, 5))
    )
    neck: UVMPANNeckConfig = field(
        default_factory=lambda: UVMPANNeckConfig.for_preset("small")
    )
    num_classes: int = 10
    num_head_convs: int = 2
    norm: str = "batchnorm"
    activation: str = "silu"
    prior_prob: float = 0.01
    reg_activation: Literal["softplus", "exp"] = "softplus"
    strides: tuple[int, int, int] = DETECTOR_STRIDES
    preset: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.backbone, UVMBackboneConfig):
            raise UVMConfigError(
                f"backbone must be UVMBackboneConfig, got {type(self.backbone).__name__}."
            )
        if self.backbone.out_indices != (3, 4, 5):
            raise UVMConfigError(
                f"UVMFCOSDetectorConfig requires backbone.out_indices == (3, 4, 5), "
                f"got {self.backbone.out_indices}."
            )
        if not isinstance(self.neck, UVMPANNeckConfig):
            raise UVMConfigError(
                f"neck must be UVMPANNeckConfig, got {type(self.neck).__name__}."
            )
        if self.neck.in_feature_names != ("C3", "C4", "C5"):
            raise UVMConfigError(
                "UVMFCOSDetectorConfig requires neck.in_feature_names == ('C3', 'C4', 'C5'), "
                f"got {self.neck.in_feature_names}."
            )
        if self.neck.out_feature_names != ("P3", "P4", "P5"):
            raise UVMConfigError(
                "UVMFCOSDetectorConfig requires neck.out_feature_names == ('P3', 'P4', 'P5'), "
                f"got {self.neck.out_feature_names}."
            )
        expected_in = self.backbone.stage_channels[1:]
        if self.neck.in_channels != expected_in:
            raise UVMConfigError(
                f"neck.in_channels {self.neck.in_channels} must match backbone (C3, C4, C5) "
                f"channels {expected_in}."
            )

        cls_count = _validate_positive_int(self.num_classes, "num_classes")
        head_convs = _validate_positive_int(self.num_head_convs, "num_head_convs")

        if not isinstance(self.norm, str) or not self.norm.strip():
            raise UVMConfigError(f"norm must be a non-empty string, got {self.norm!r}.")
        if not isinstance(self.activation, str) or not self.activation.strip():
            raise UVMConfigError(
                f"activation must be a non-empty string, got {self.activation!r}."
            )
        act_test = build_activation(self.activation)
        if act_test is None:
            raise UVMConfigError(
                "activation must resolve to a UVMModule (not None/'none'), "
                f"got {self.activation!r}."
            )

        if isinstance(self.prior_prob, bool) or not isinstance(self.prior_prob, (int, float)):
            raise UVMConfigError(f"prior_prob must be a float in (0, 1), got {self.prior_prob!r}.")
        prior_f = float(self.prior_prob)
        if not math.isfinite(prior_f) or prior_f <= 0.0 or prior_f >= 1.0:
            raise UVMConfigError(
                f"prior_prob must be finite in (0.0, 1.0), got {self.prior_prob!r}."
            )

        if not isinstance(self.reg_activation, str) or self.reg_activation not in {
            "softplus",
            "exp",
        }:
            raise UVMConfigError(
                f"reg_activation must be 'softplus' or 'exp', got {self.reg_activation!r}."
            )
        if not isinstance(self.strides, tuple) or self.strides != DETECTOR_STRIDES:
            raise UVMConfigError(
                f"UVMFCOSDetectorConfig requires strides == {DETECTOR_STRIDES}, "
                f"got {self.strides!r}."
            )
        if self.preset is not None and (
            not isinstance(self.preset, str) or not self.preset.strip()
        ):
            raise UVMConfigError(f"preset must be a non-empty string or None, got {self.preset!r}.")

        object.__setattr__(self, "num_classes", cls_count)
        object.__setattr__(self, "num_head_convs", head_convs)
        object.__setattr__(self, "prior_prob", prior_f)

    @classmethod
    def from_preset(
        cls,
        preset: str,
        *,
        num_classes: int,
        **overrides: Any,
    ) -> UVMFCOSDetectorConfig:
        """Build a validated ``UVMFCOSDetectorConfig`` from an immutable named preset."""
        if not isinstance(preset, str) or not preset.strip():
            raise UVMConfigError(f"preset must be a non-empty string, got {preset!r}.")
        key = preset.strip().lower()
        if key not in _DETECTOR_PRESET_SPECS:
            raise UVMConfigError(
                f"Unknown detector preset {preset!r}; expected one of {DETECTOR_PRESETS}."
            )

        cfg_overrides = dict(overrides)
        raw_bb_overrides = cfg_overrides.pop("backbone_overrides", {})
        if not isinstance(raw_bb_overrides, Mapping):
            raise UVMConfigError(
                "backbone_overrides must be a Mapping, "
                f"got {type(raw_bb_overrides).__name__}."
            )
        bb_overrides = dict(raw_bb_overrides)
        bb_overrides["out_indices"] = (3, 4, 5)
        backbone_cfg = UVMBackboneConfig.from_preset(key, **bb_overrides)

        neck_out = cfg_overrides.pop("neck_out_channels", None)
        explicit_neck = cfg_overrides.pop("neck", None)
        head_norm = cfg_overrides.pop("norm", backbone_cfg.norm)
        head_act = cfg_overrides.pop("activation", backbone_cfg.activation)

        if explicit_neck is not None:
            if neck_out is not None:
                raise UVMConfigError("Pass either 'neck' or 'neck_out_channels', not both.")
            neck_cfg = explicit_neck
        else:
            default_out = UVMPANNeckConfig.for_preset(key).out_channels
            resolved_out = (
                default_out
                if neck_out is None
                else _validate_positive_int(neck_out, "neck_out_channels")
            )
            neck_cfg = UVMPANNeckConfig(
                in_channels=backbone_cfg.stage_channels[1:],
                out_channels=resolved_out,
                norm=head_norm,
                activation=head_act,
            )

        return cls(
            backbone=backbone_cfg,
            neck=neck_cfg,
            num_classes=num_classes,
            norm=head_norm,
            activation=head_act,
            preset=key,
            **cfg_overrides,
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> UVMFCOSDetectorConfig:
        """Reconstruct a ``UVMFCOSDetectorConfig`` from a serialized dictionary."""
        if not isinstance(payload, Mapping):
            raise UVMConfigError(
                f"Detector config payload must be a Mapping, got {type(payload).__name__}."
            )
        data = dict(payload)
        allowed_keys = {
            "preset",
            "num_classes",
            "num_head_convs",
            "norm",
            "activation",
            "prior_prob",
            "reg_activation",
            "strides",
            "backbone",
            "neck",
        }
        unknown_keys = sorted(set(data.keys()) - allowed_keys)
        if unknown_keys:
            raise UVMConfigError(f"Unknown detector config fields: {unknown_keys}.")
        if "backbone" not in data or "neck" not in data:
            raise UVMConfigError("Detector config payload requires 'backbone' and 'neck'.")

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

        if "strides" in data:
            strides_raw = data["strides"]
            if not isinstance(strides_raw, (tuple, list)):
                raise UVMConfigError(
                    f"Serialized strides must be a list or tuple, got {type(strides_raw).__name__}."
                )
            data["strides"] = tuple(strides_raw)
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration deterministically to JSON-safe Python primitives."""
        return {
            "preset": self.preset,
            "num_classes": self.num_classes,
            "num_head_convs": self.num_head_convs,
            "norm": self.norm,
            "activation": self.activation,
            "prior_prob": self.prior_prob,
            "reg_activation": self.reg_activation,
            "strides": list(self.strides),
            "backbone": self.backbone.to_dict(),
            "neck": self.neck.to_dict(),
        }


class UVMFCOSDetector(UVMModule):
    """Anchor-free multi-scale FCOS detector composed from UVMBackbone and UVMPANNeck."""

    def __init__(
        self,
        config: UVMFCOSDetectorConfig | None = None,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if config is None:
            cfg = UVMFCOSDetectorConfig()
        elif isinstance(config, UVMFCOSDetectorConfig):
            cfg = config
        else:
            raise UVMConfigError(
                "UVMFCOSDetector expected UVMFCOSDetectorConfig or None, "
                f"got {type(config).__name__}."
            )

        target_device = resolve_device(device) if device is not None else torch.device("cpu")
        target_dtype = _validate_supported_float_dtype(dtype, "UVMFCOSDetector")

        self.config = cfg
        self.backbone = UVMBackbone(cfg.backbone, device=target_device, dtype=target_dtype)
        self.neck = UVMPANNeck(cfg.neck, device=target_device, dtype=target_dtype)

        width = cfg.neck.out_channels
        self.cls_tower = Sequential(
            *[
                ConvBNAct(
                    width,
                    width,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    norm=cfg.norm,
                    activation=cfg.activation,
                    device=target_device,
                    dtype=target_dtype,
                )
                for _ in range(cfg.num_head_convs)
            ]
        )
        self.reg_tower = Sequential(
            *[
                ConvBNAct(
                    width,
                    width,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    norm=cfg.norm,
                    activation=cfg.activation,
                    device=target_device,
                    dtype=target_dtype,
                )
                for _ in range(cfg.num_head_convs)
            ]
        )

        self.cls_logits_head = Conv2d(
            width,
            cfg.num_classes,
            kernel_size=3,
            stride=1,
            padding=1,
            device=target_device,
            dtype=target_dtype,
        )
        self.reg_offsets_head = Conv2d(
            width,
            4,
            kernel_size=3,
            stride=1,
            padding=1,
            device=target_device,
            dtype=target_dtype,
        )
        self.ctr_logits_head = Conv2d(
            width,
            1,
            kernel_size=3,
            stride=1,
            padding=1,
            device=target_device,
            dtype=target_dtype,
        )

        self.level_scales = UVMParameter(
            torch.ones((3,), dtype=target_dtype, device=target_device)
        )

        # Standard RetinaNet/FCOS focal-loss prior probability bias & small head weight init.
        for head in (self.cls_logits_head, self.reg_offsets_head, self.ctr_logits_head):
            init.normal_(head.weight, mean=0.0, std=0.01)
            if head.bias is not None:
                init.zeros_(head.bias)
        prior_bias = -math.log((1.0 - cfg.prior_prob) / cfg.prior_prob)
        if self.cls_logits_head.bias is not None:
            init.constant_(self.cls_logits_head.bias, prior_bias)

    def architecture_config(self) -> dict[str, Any]:
        """Return deterministic serializable architecture configuration."""
        return self.config.to_dict()

    def _validate_forward_input(self, x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor):
            raise UVMConfigError(
                f"UVMFCOSDetector expected a torch.Tensor, got {type(x).__name__}."
            )
        if not x.is_floating_point():
            raise UVMConfigError(
                f"UVMFCOSDetector requires a floating-point input tensor, got {x.dtype}."
            )
        if x.ndim != 4:
            raise UVMShapeError(
                f"UVMFCOSDetector expects 4D NCHW input tensor, got shape {tuple(x.shape)}."
            )
        if x.shape[0] < 1:
            raise UVMShapeError(
                f"UVMFCOSDetector requires batch size >= 1, got {tuple(x.shape)}."
            )
        expected_c = self.config.backbone.in_channels
        if x.shape[1] != expected_c:
            raise UVMShapeError(
                f"UVMFCOSDetector expected {expected_c} input channels, got {x.shape[1]}."
            )
        min_sz = self.config.backbone.min_input_size
        max_s = self.config.backbone.max_stride
        h_in, w_in = int(x.shape[2]), int(x.shape[3])
        if h_in < min_sz or w_in < min_sz:
            raise UVMShapeError(
                f"UVMFCOSDetector requires spatial size >= {min_sz}x{min_sz}, "
                f"got {(h_in, w_in)}."
            )
        if h_in % max_s != 0 or w_in % max_s != 0:
            raise UVMShapeError(
                f"UVMFCOSDetector requires height and width divisible by {max_s}, "
                f"got {(h_in, w_in)}."
            )
        ref_param = next(self.parameters(), None)
        if ref_param is not None:
            if not devices_match(x.device, ref_param.device):
                raise UVMDeviceError(
                    f"UVMFCOSDetector input device ({x.device}) does not match model "
                    f"device ({ref_param.device})."
                )
            if x.dtype != ref_param.dtype:
                raise UVMConfigError(
                    f"UVMFCOSDetector input dtype ({x.dtype}) does not match model "
                    f"dtype ({ref_param.dtype})."
                )

    def _positive_distances(
        self,
        raw: torch.Tensor,
        scale: torch.Tensor,
        stride: int,
    ) -> torch.Tensor:
        """Compute non-negative pixel offsets with FP32 promotion for FP16/BF16.

        Output conversion policy:
            - ``float16`` and ``bfloat16`` promote both ``raw`` and ``scale`` to
              ``float32`` before multiplication, activation (unclipped ``softplus`` or
              ``exp``), and stride scaling, then cast back to ``raw.dtype`` for
              consistent output dtypes across ``FCOSDetectionOutput``. If a mathematically
              valid result exceeds the finite limit of the output dtype (e.g. ``65504.0``
              for ``float16``) or overflows ``exp``, ``assert_finite`` fails loudly with
              ``UVMNumericalError`` rather than emitting ``inf``/``NaN`` or clipping.
            - ``float32`` and ``float64`` compute natively in their own dtype.
        """
        out_dtype = raw.dtype
        low_precision = out_dtype in (torch.float16, torch.bfloat16)
        raw_c = raw.to(dtype=torch.float32) if low_precision else raw
        scale_c = scale.to(dtype=torch.float32) if low_precision else scale

        compute = raw_c * scale_c
        if self.config.reg_activation == "softplus":
            abs_c = torch.abs(compute)
            pos = 0.5 * (compute + abs_c) + torch.log1p(torch.exp(-abs_c))
        else:
            pos = torch.exp(compute)

        distances = pos * float(stride)
        assert_finite(distances, name="reg_preds")
        if low_precision:
            distances = distances.to(dtype=out_dtype)
            assert_finite(distances, name="reg_preds")
        return distances

    def forward(self, x: torch.Tensor) -> FCOSDetectionOutput:
        """Compute canonical multi-level class logits, positive box offsets, and centerness."""
        self._validate_forward_input(x)
        batch_n = int(x.shape[0])

        stage_feats = self.backbone(x)
        pyramid = self.neck(stage_feats)

        cls_chunks: list[torch.Tensor] = []
        reg_chunks: list[torch.Tensor] = []
        ctr_chunks: list[torch.Tensor] = []
        feat_shapes: list[tuple[int, int]] = []

        for lvl_idx, (feat_name, stride) in enumerate(
            zip(self.config.neck.out_feature_names, self.config.strides, strict=True)
        ):
            lvl_feat = pyramid[feat_name]
            h_l, w_l = int(lvl_feat.shape[2]), int(lvl_feat.shape[3])
            feat_shapes.append((h_l, w_l))

            cls_feat = self.cls_tower(lvl_feat)
            reg_feat = self.reg_tower(lvl_feat)

            cls_map = self.cls_logits_head(cls_feat)
            reg_raw = self.reg_offsets_head(reg_feat)
            ctr_map = self.ctr_logits_head(reg_feat)

            reg_pos = self._positive_distances(reg_raw, self.level_scales.data[lvl_idx], stride)

            cls_chunks.append(
                cls_map.permute(0, 2, 3, 1).reshape(batch_n, h_l * w_l, self.config.num_classes)
            )
            reg_chunks.append(
                reg_pos.permute(0, 2, 3, 1).reshape(batch_n, h_l * w_l, 4)
            )
            ctr_chunks.append(
                ctr_map.permute(0, 2, 3, 1).reshape(batch_n, h_l * w_l)
            )

        return FCOSDetectionOutput(
            cls_logits=torch.cat(cls_chunks, dim=1),
            reg_preds=torch.cat(reg_chunks, dim=1),
            ctr_logits=torch.cat(ctr_chunks, dim=1),
            feature_shapes=(feat_shapes[0], feat_shapes[1], feat_shapes[2]),
            strides=self.config.strides,
        )


def build_fcos_detector(
    config: UVMFCOSDetectorConfig | Mapping[str, Any] | None = None,
    *,
    preset: str | None = None,
    num_classes: int | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> UVMFCOSDetector:
    """Explicit stateless constructor for ``UVMFCOSDetector`` without global mutable registries."""
    if config is not None and preset is not None:
        raise UVMConfigError("Pass either 'config' or 'preset', not both.")
    if config is not None and num_classes is not None:
        raise UVMConfigError(
            "Pass 'num_classes' inside 'config' rather than specifying both arguments."
        )

    resolved: UVMFCOSDetectorConfig
    if config is not None:
        if isinstance(config, UVMFCOSDetectorConfig):
            resolved = config
        elif isinstance(config, Mapping):
            resolved = UVMFCOSDetectorConfig.from_dict(config)
        else:
            raise UVMConfigError(
                "config must be UVMFCOSDetectorConfig, Mapping, or None, "
                f"got {type(config).__name__}."
            )
    elif preset is not None:
        if num_classes is None:
            raise UVMConfigError("num_classes must be provided when building with preset.")
        resolved = UVMFCOSDetectorConfig.from_preset(preset, num_classes=num_classes)
    elif num_classes is not None:
        resolved = UVMFCOSDetectorConfig(num_classes=num_classes)
    else:
        resolved = UVMFCOSDetectorConfig()

    return UVMFCOSDetector(resolved, device=device, dtype=dtype)


__all__ = [
    "DETECTOR_PRESETS",
    "DETECTOR_STRIDES",
    "FCOSDetectionOutput",
    "SUPPORTED_DETECTOR_DTYPES",
    "UVMFCOSDetector",
    "UVMFCOSDetectorConfig",
    "build_fcos_detector",
]
