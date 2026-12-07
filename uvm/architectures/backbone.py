"""Configurable multi-scale CNN backbone, registry, and complexity reporting (UVM Backbone v0.1).

Purpose:
    Provide UVM's task-agnostic, multi-scale residual CNN feature extractor
    (``UVMBackbone``) built strictly from UVM primitives (``ConvBNAct``,
    ``ResidualBlock``, ``SPPContext``, ``Sequential``), alongside its typed config
    (``UVMBackboneConfig``), registry/factory (``BACKBONE_REGISTRY``, ``build_backbone``),
    and pure analytical complexity profiler (``BackboneComplexityReport``).

Tensor Shapes:
    - Input: ``(N, in_channels, H, W)`` where ``H, W >= min_input_size`` (default 64)
      and both ``H`` and ``W`` are divisible by ``max_stride`` (32). Rectangular inputs
      such as ``(N, 3, 256, 384)`` are supported directly.
    - Output: ``dict[str, torch.Tensor]`` keyed by ``("C2", "C3", "C4", "C5")`` subset
      per ``out_indices`` at strides ``(4, 8, 16, 32)``.

Dependencies:
    ``dataclasses``, ``collections.abc``, ``torch``, ``uvm.core.*``, ``uvm.layers.*``.
    Strictly task-agnostic: never imports ``uvm.tasks``, ``uvm.data``, or ``uvm.training``.

Error Conditions:
    Raises ``UVMConfigError`` on invalid hyperparameters, unknown registry names, or
    unsupported layers during complexity inspection, and ``UVMShapeError`` on invalid
    input tensor ranks, channel counts, or non-divisible spatial sizes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from uvm.core.device import resolve_device
from uvm.core.exceptions import UVMConfigError, UVMShapeError
from uvm.core.module import UVMModule
from uvm.layers.activations import GELU, LeakyReLU, ReLU, SiLU
from uvm.layers.blocks import ConvBNAct, ResidualBlock, SPPContext
from uvm.layers.containers import Sequential
from uvm.layers.conv import Conv2d
from uvm.layers.normalization import BatchNorm2d, LayerNorm
from uvm.layers.pooling import MaxPool2d
from uvm.layers.shape import Flatten, UpsampleNearest2d

_STAGE_NAMES: dict[int, str] = {2: "C2", 3: "C3", 4: "C4", 5: "C5"}
_STAGE_STRIDES: dict[int, int] = {2: 4, 3: 8, 4: 16, 5: 32}

_PresetSpec = tuple[int, tuple[int, int, int, int], tuple[int, int, int, int]]
_BACKBONE_PRESET_SPECS: dict[str, _PresetSpec] = {
    "micro": (12, (24, 48, 96, 128), (1, 1, 1, 1)),
    "nano": (16, (32, 64, 128, 256), (1, 1, 1, 1)),
    "small": (24, (48, 96, 192, 384), (1, 2, 2, 1)),
    "base": (32, (64, 128, 256, 512), (2, 2, 3, 2)),
}

BACKBONE_PRESETS: tuple[str, ...] = tuple(_BACKBONE_PRESET_SPECS.keys())


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UVMConfigError(f"{name} must be a positive int, got {value!r}.")
    return value


def _validate_int_tuple4(values: Any, name: str) -> tuple[int, int, int, int]:
    if not isinstance(values, (tuple, list)) or len(values) != 4:
        raise UVMConfigError(
            f"{name} must be a 4-element tuple/list of positive ints, got {values!r}."
        )
    parsed = tuple(_validate_positive_int(v, f"{name}[{idx}]") for idx, v in enumerate(values))
    return (parsed[0], parsed[1], parsed[2], parsed[3])


@dataclass(frozen=True)
class UVMBackboneConfig:
    """Validated configuration contract for ``UVMBackbone``."""

    in_channels: int = 3
    stem_channels: int = 24
    stage_channels: tuple[int, int, int, int] = (48, 96, 192, 384)
    stage_depths: tuple[int, int, int, int] = (1, 2, 2, 1)
    out_indices: tuple[int, ...] = (3, 4, 5)
    use_spp: bool = True
    spp_kernel_size: int = 5
    norm: str = "batchnorm"
    activation: str = "silu"
    min_input_size: int = 64
    max_stride: int = 32
    preset: str | None = "small"

    def __post_init__(self) -> None:
        in_c = _validate_positive_int(self.in_channels, "in_channels")
        stem_c = _validate_positive_int(self.stem_channels, "stem_channels")
        s_channels = _validate_int_tuple4(self.stage_channels, "stage_channels")
        s_depths = _validate_int_tuple4(self.stage_depths, "stage_depths")

        if not isinstance(self.out_indices, (tuple, list)) or not self.out_indices:
            raise UVMConfigError("out_indices must be a non-empty tuple/list of stage ints.")
        cleaned_indices: list[int] = []
        for idx_val in self.out_indices:
            if isinstance(idx_val, bool) or not isinstance(idx_val, int):
                raise UVMConfigError(f"out_indices entries must be ints, got {idx_val!r}.")
            if idx_val not in _STAGE_NAMES:
                raise UVMConfigError(
                    f"out_indices entries must be in {tuple(_STAGE_NAMES)}, got {idx_val!r}."
                )
            if idx_val in cleaned_indices:
                raise UVMConfigError(
                    f"Duplicate entry {idx_val} in out_indices={self.out_indices}."
                )
            cleaned_indices.append(idx_val)
        if cleaned_indices != sorted(cleaned_indices):
            raise UVMConfigError(
                f"out_indices must be strictly ascending, got {tuple(cleaned_indices)}."
            )

        if not isinstance(self.use_spp, bool):
            raise UVMConfigError(f"use_spp must be a bool, got {type(self.use_spp).__name__}.")
        spp_k = _validate_positive_int(self.spp_kernel_size, "spp_kernel_size")
        if spp_k < 3 or spp_k % 2 == 0:
            raise UVMConfigError(f"spp_kernel_size must be an odd int >= 3, got {spp_k!r}.")

        if not isinstance(self.norm, str) or not self.norm.strip():
            raise UVMConfigError(f"norm must be a non-empty string, got {self.norm!r}.")
        if not isinstance(self.activation, str) or not self.activation.strip():
            raise UVMConfigError(f"activation must be a non-empty string, got {self.activation!r}.")

        max_s = _validate_positive_int(self.max_stride, "max_stride")
        if max_s != 32:
            raise UVMConfigError(
                f"UVMBackboneConfig requires max_stride == 32 for Stage 5 alignment, got {max_s}."
            )
        min_sz = _validate_positive_int(self.min_input_size, "min_input_size")
        if min_sz < max_s or min_sz % max_s != 0:
            raise UVMConfigError(
                f"min_input_size ({min_sz}) must be >= {max_s} and divisible by {max_s}."
            )

        if self.preset is not None and (
            not isinstance(self.preset, str) or not self.preset.strip()
        ):
            raise UVMConfigError(f"preset must be a non-empty string or None, got {self.preset!r}.")

        object.__setattr__(self, "in_channels", in_c)
        object.__setattr__(self, "stem_channels", stem_c)
        object.__setattr__(self, "stage_channels", s_channels)
        object.__setattr__(self, "stage_depths", s_depths)
        object.__setattr__(self, "out_indices", tuple(cleaned_indices))
        object.__setattr__(self, "spp_kernel_size", spp_k)
        object.__setattr__(self, "min_input_size", min_sz)
        object.__setattr__(self, "max_stride", max_s)

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> UVMBackboneConfig:
        """Build a validated ``UVMBackboneConfig`` from a named UVM preset."""
        if not isinstance(preset, str) or not preset.strip():
            raise UVMConfigError(f"preset must be a non-empty string, got {preset!r}.")
        key = preset.strip().lower()
        if key not in _BACKBONE_PRESET_SPECS:
            raise UVMConfigError(
                f"Unknown backbone preset {preset!r}; expected one of {BACKBONE_PRESETS}."
            )
        stem_c, stage_cs, depths = _BACKBONE_PRESET_SPECS[key]
        kwargs: dict[str, Any] = {
            "stem_channels": stem_c,
            "stage_channels": stage_cs,
            "stage_depths": depths,
            "preset": key,
        }
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> UVMBackboneConfig:
        """Reconstruct a ``UVMBackboneConfig`` from a serialized dictionary."""
        if not isinstance(payload, Mapping):
            raise UVMConfigError(
                f"Backbone config payload must be a Mapping, got {type(payload).__name__}."
            )
        data = dict(payload)
        if "stage_channels" in data:
            data["stage_channels"] = tuple(data["stage_channels"])
        if "stage_depths" in data:
            data["stage_depths"] = tuple(data["stage_depths"])
        if "out_indices" in data:
            data["out_indices"] = tuple(data["out_indices"])
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to JSON-safe Python primitives."""
        return {
            "preset": self.preset,
            "in_channels": self.in_channels,
            "stem_channels": self.stem_channels,
            "stage_channels": list(self.stage_channels),
            "stage_depths": list(self.stage_depths),
            "out_indices": list(self.out_indices),
            "use_spp": self.use_spp,
            "spp_kernel_size": self.spp_kernel_size,
            "norm": self.norm,
            "activation": self.activation,
            "min_input_size": self.min_input_size,
            "max_stride": self.max_stride,
        }


@dataclass(frozen=True)
class BackboneComplexityReport:
    """Analytical parameter, MAC, and transient ``im2col`` memory report.

    Note:
        All MAC, FLOP, and ``im2col`` memory figures are **pure analytical estimates**
        derived from static layer geometry—not runtime PyTorch/CUDA allocator telemetry.
    """

    input_shape: tuple[int, int, int, int]
    output_shapes: dict[str, tuple[int, int, int, int]]
    trainable_parameters: int
    non_trainable_parameters: int
    total_parameters: int
    buffer_elements: int
    analytical_macs: int
    analytical_flops: int
    peak_single_op_im2col_bytes: int
    peak_single_op_im2col_layer: str
    cumulative_retained_im2col_bytes: int
    conv2d_op_count: int
    dtype_bytes: int
    is_analytical_estimate: bool = True
    counting_conventions: str = (
        "MACs = N * (C_in // groups) * kH * kW * C_out * H_out * W_out per Conv2d "
        "(1 MAC = 2 FLOPs; normalization/activations excluded from MACs). "
        "im2col_bytes = N * C_in * kH * kW * H_out * W_out * element_size_bytes per Conv2d. "
        "Analytical estimates only—not measured CUDA allocations."
    )

    def to_dict(self) -> dict[str, Any]:
        """Convert complexity report to a JSON-serializable dictionary."""
        return {
            "input_shape": list(self.input_shape),
            "output_shapes": {k: list(v) for k, v in self.output_shapes.items()},
            "trainable_parameters": self.trainable_parameters,
            "non_trainable_parameters": self.non_trainable_parameters,
            "total_parameters": self.total_parameters,
            "buffer_elements": self.buffer_elements,
            "analytical_macs": self.analytical_macs,
            "analytical_flops": self.analytical_flops,
            "peak_single_op_im2col_bytes": self.peak_single_op_im2col_bytes,
            "peak_single_op_im2col_layer": self.peak_single_op_im2col_layer,
            "cumulative_retained_im2col_bytes": self.cumulative_retained_im2col_bytes,
            "conv2d_op_count": self.conv2d_op_count,
            "dtype_bytes": self.dtype_bytes,
            "is_analytical_estimate": self.is_analytical_estimate,
            "counting_conventions": self.counting_conventions,
        }


def _conv_out_dim(size: int, kernel: int, stride: int, padding: int, dilation: int) -> int:
    eff_k = dilation * (kernel - 1) + 1
    return (size + 2 * padding - eff_k) // stride + 1


def _make_residual_stage(
    in_channels: int,
    out_channels: int,
    depth: int,
    *,
    stride: int,
    norm: str,
    activation: str,
    device: torch.device,
    dtype: torch.dtype,
) -> Sequential:
    blocks: list[UVMModule] = [
        ResidualBlock(
            in_channels,
            out_channels,
            stride=stride,
            norm=norm,
            activation=activation,
            device=device,
            dtype=dtype,
        )
    ]
    for _ in range(depth - 1):
        blocks.append(
            ResidualBlock(
                out_channels,
                out_channels,
                stride=1,
                norm=norm,
                activation=activation,
                device=device,
                dtype=dtype,
            )
        )
    return Sequential(*blocks)


class UVMBackbone(UVMModule):
    """Configurable task-agnostic multi-scale residual CNN backbone (UVM Backbone v0.1).

    Shape:
        - Input: ``(N, in_channels, H, W)`` with ``H, W >= min_input_size`` and divisible by 32
        - Output: ``dict[str, torch.Tensor]`` containing requested stages from
          ``{"C2", "C3", "C4", "C5"}``
    """

    def __init__(
        self,
        config: UVMBackboneConfig | None = None,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if config is None:
            cfg = UVMBackboneConfig()
        elif isinstance(config, UVMBackboneConfig):
            cfg = config
        else:
            raise UVMConfigError(
                f"UVMBackbone expected UVMBackboneConfig or None, got {type(config).__name__}."
            )

        target_device = resolve_device(device) if device is not None else torch.device("cpu")
        target_dtype = dtype if dtype is not None else torch.float32
        if not target_dtype.is_floating_point:
            raise UVMConfigError(
                f"UVMBackbone requires a floating-point dtype, got {target_dtype}."
            )

        self.config: UVMBackboneConfig = cfg
        c2, c3, c4, c5 = cfg.stage_channels
        d2, d3, d4, d5 = cfg.stage_depths

        # Dual-strided stem halves spatial area twice (H/4, W/4) to bound im2col unfold memory.
        self.stem = Sequential(
            ConvBNAct(
                cfg.in_channels,
                cfg.stem_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                norm=cfg.norm,
                activation=cfg.activation,
                device=target_device,
                dtype=target_dtype,
            ),
            ConvBNAct(
                cfg.stem_channels,
                c2,
                kernel_size=3,
                stride=2,
                padding=1,
                norm=cfg.norm,
                activation=cfg.activation,
                device=target_device,
                dtype=target_dtype,
            ),
        )
        self.stage2 = _make_residual_stage(
            c2, c2, d2, stride=1, norm=cfg.norm, activation=cfg.activation,
            device=target_device, dtype=target_dtype,
        )
        self.stage3 = _make_residual_stage(
            c2, c3, d3, stride=2, norm=cfg.norm, activation=cfg.activation,
            device=target_device, dtype=target_dtype,
        )
        self.stage4 = _make_residual_stage(
            c3, c4, d4, stride=2, norm=cfg.norm, activation=cfg.activation,
            device=target_device, dtype=target_dtype,
        )
        self.stage5 = _make_residual_stage(
            c4, c5, d5, stride=2, norm=cfg.norm, activation=cfg.activation,
            device=target_device, dtype=target_dtype,
        )
        if cfg.use_spp:
            self.spp: SPPContext | None = SPPContext(
                c5,
                pool_kernel_size=cfg.spp_kernel_size,
                norm=cfg.norm,
                activation=cfg.activation,
                device=target_device,
                dtype=target_dtype,
            )
        else:
            self.add_module("spp", None)

    @property
    def out_feature_names(self) -> tuple[str, ...]:
        """Return ordered canonical names for selected output feature stages."""
        return tuple(_STAGE_NAMES[idx] for idx in self.config.out_indices)

    @property
    def out_channels(self) -> dict[str, int]:
        """Map each selected output feature name to its channel count."""
        stage_map = dict(zip((2, 3, 4, 5), self.config.stage_channels, strict=True))
        return {_STAGE_NAMES[idx]: stage_map[idx] for idx in self.config.out_indices}

    @property
    def out_strides(self) -> dict[str, int]:
        """Map each selected output feature name to its spatial downsample stride."""
        return {_STAGE_NAMES[idx]: _STAGE_STRIDES[idx] for idx in self.config.out_indices}

    def _validate_input_shape(self, batch: int, channels: int, height: int, width: int) -> None:
        if channels != self.config.in_channels:
            raise UVMShapeError(
                f"UVMBackbone expected {self.config.in_channels} input channels, got {channels}."
            )
        min_sz = self.config.min_input_size
        max_s = self.config.max_stride
        if height < min_sz or width < min_sz:
            raise UVMShapeError(
                f"UVMBackbone requires spatial size >= {min_sz}x{min_sz}, got {(height, width)}."
            )
        if height % max_s != 0 or width % max_s != 0:
            raise UVMShapeError(
                f"UVMBackbone requires height and width divisible by {max_s}, "
                f"got {(height, width)}."
            )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extract selected multi-scale feature maps keyed by stage name (``C2..C5``)."""
        if not isinstance(x, torch.Tensor):
            raise UVMConfigError(f"UVMBackbone expected a torch.Tensor, got {type(x).__name__}.")
        if not x.is_floating_point():
            raise UVMConfigError(
                f"UVMBackbone requires a floating-point tensor, got {x.dtype}."
            )
        if x.ndim != 4:
            raise UVMShapeError(
                f"UVMBackbone expects 4D NCHW input tensor, got shape {tuple(x.shape)}."
            )
        self._validate_input_shape(x.shape[0], x.shape[1], x.shape[2], x.shape[3])

        max_idx = max(self.config.out_indices)
        wanted = set(self.config.out_indices)
        outputs: dict[str, torch.Tensor] = {}

        feat = self.stem(x)
        feat = self.stage2(feat)
        if 2 in wanted:
            outputs["C2"] = feat
        if max_idx == 2:
            return outputs

        feat = self.stage3(feat)
        if 3 in wanted:
            outputs["C3"] = feat
        if max_idx == 3:
            return outputs

        feat = self.stage4(feat)
        if 4 in wanted:
            outputs["C4"] = feat
        if max_idx == 4:
            return outputs

        feat = self.stage5(feat)
        if self.spp is not None:
            feat = self.spp(feat)
        if 5 in wanted:
            outputs["C5"] = feat
        return outputs

    def _analyze_module_shape(
        self,
        module: UVMModule,
        shape: tuple[int, int, int, int],
        prefix: str,
        dtype_bytes: int,
        stats: dict[str, Any],
    ) -> tuple[int, int, int, int]:
        n, c, h, w = shape
        if isinstance(module, Conv2d):
            if c != module.in_channels:
                raise UVMShapeError(
                    f"Analytical channel mismatch at {prefix}: expected {module.in_channels}, "
                    f"got {c}."
                )
            h_out = _conv_out_dim(
                h, module.kernel_size[0], module.stride[0], module.padding[0], module.dilation[0]
            )
            w_out = _conv_out_dim(
                w, module.kernel_size[1], module.stride[1], module.padding[1], module.dilation[1]
            )
            macs = (
                n
                * (module.in_channels // module.groups)
                * module.kernel_size[0]
                * module.kernel_size[1]
                * module.out_channels
                * h_out
                * w_out
            )
            im2col_bytes = (
                n
                * module.in_channels
                * module.kernel_size[0]
                * module.kernel_size[1]
                * h_out
                * w_out
                * dtype_bytes
            )
            stats["macs"] += macs
            stats["conv_count"] += 1
            stats["cum_im2col"] += im2col_bytes
            if im2col_bytes > stats["peak_im2col"]:
                stats["peak_im2col"] = im2col_bytes
                stats["peak_layer"] = prefix
            return (n, module.out_channels, h_out, w_out)
        if isinstance(module, (BatchNorm2d, LayerNorm, ReLU, LeakyReLU, SiLU, GELU)):
            return shape
        if isinstance(module, MaxPool2d):
            h_out = _conv_out_dim(
                h, module.kernel_size[0], module.stride[0], module.padding[0], 1
            )
            w_out = _conv_out_dim(
                w, module.kernel_size[1], module.stride[1], module.padding[1], 1
            )
            return (n, c, h_out, w_out)
        if isinstance(module, UpsampleNearest2d):
            return (n, c, h * module.scale_factor[0], w * module.scale_factor[1])
        if isinstance(module, Flatten):
            dummy = 1
            start = module.start_dim if module.start_dim >= 0 else 4 + module.start_dim
            end = module.end_dim if module.end_dim >= 0 else 4 + module.end_dim
            dims = list(shape)
            for d_i in range(start, end + 1):
                dummy *= dims[d_i]
            new_dims = dims[:start] + [dummy] + dims[end + 1 :]
            return tuple(new_dims)  # type: ignore[return-value]
        if isinstance(module, Sequential):
            cur = shape
            for idx, child in enumerate(module):
                cur = self._analyze_module_shape(
                    child, cur, f"{prefix}.{idx}", dtype_bytes, stats
                )
            return cur
        if isinstance(module, ConvBNAct):
            cur = self._analyze_module_shape(
                module.conv, shape, f"{prefix}.conv", dtype_bytes, stats
            )
            if module.norm is not None:
                cur = self._analyze_module_shape(
                    module.norm, cur, f"{prefix}.norm", dtype_bytes, stats
                )
            if module.act is not None:
                cur = self._analyze_module_shape(
                    module.act, cur, f"{prefix}.act", dtype_bytes, stats
                )
            return cur
        if isinstance(module, ResidualBlock):
            cur = self._analyze_module_shape(
                module.conv1, shape, f"{prefix}.conv1", dtype_bytes, stats
            )
            if module.norm1 is not None:
                cur = self._analyze_module_shape(
                    module.norm1, cur, f"{prefix}.norm1", dtype_bytes, stats
                )
            if module.act1 is not None:
                cur = self._analyze_module_shape(
                    module.act1, cur, f"{prefix}.act1", dtype_bytes, stats
                )
            cur = self._analyze_module_shape(
                module.conv2, cur, f"{prefix}.conv2", dtype_bytes, stats
            )
            if module.norm2 is not None:
                cur = self._analyze_module_shape(
                    module.norm2, cur, f"{prefix}.norm2", dtype_bytes, stats
                )
            if module.shortcut is not None:
                sc = self._analyze_module_shape(
                    module.shortcut, shape, f"{prefix}.shortcut", dtype_bytes, stats
                )
                if sc != cur:
                    raise UVMShapeError(
                        f"Analytical ResidualBlock shape mismatch at {prefix}: {cur} vs {sc}."
                    )
            if module.act2 is not None:
                cur = self._analyze_module_shape(
                    module.act2, cur, f"{prefix}.act2", dtype_bytes, stats
                )
            return cur
        if isinstance(module, SPPContext):
            y0 = self._analyze_module_shape(
                module.reduce, shape, f"{prefix}.reduce", dtype_bytes, stats
            )
            y1 = self._analyze_module_shape(
                module.pool, y0, f"{prefix}.pool1", dtype_bytes, stats
            )
            y2 = self._analyze_module_shape(
                module.pool, y1, f"{prefix}.pool2", dtype_bytes, stats
            )
            y3 = self._analyze_module_shape(
                module.pool, y2, f"{prefix}.pool3", dtype_bytes, stats
            )
            cat_shape = (y0[0], y0[1] + y1[1] + y2[1] + y3[1], y0[2], y0[3])
            return self._analyze_module_shape(
                module.fuse, cat_shape, f"{prefix}.fuse", dtype_bytes, stats
            )
        raise UVMConfigError(
            f"Unsupported module type {type(module).__name__!r} at {prefix!r} in "
            "UVMBackbone.complexity_report()."
        )

    def complexity_report(
        self,
        input_shape: tuple[int, int] | tuple[int, int, int, int] = (1, 3, 512, 512),
    ) -> BackboneComplexityReport:
        """Compute pure analytical parameter, MAC, and ``im2col`` estimates without running forward.

        Does not execute tensor operations, update ``BatchNorm2d`` statistics, touch RNG state,
        or move parameters across devices.
        """
        if not isinstance(input_shape, (tuple, list)):
            raise UVMConfigError(
                f"input_shape must be a 2-tuple or 4-tuple, got {type(input_shape).__name__}."
            )
        if len(input_shape) == 2:
            h_val = _validate_positive_int(input_shape[0], "input_shape[0]")
            w_val = _validate_positive_int(input_shape[1], "input_shape[1]")
            full_shape = (1, self.config.in_channels, h_val, w_val)
        elif len(input_shape) == 4:
            n_val = _validate_positive_int(input_shape[0], "input_shape[0]")
            c_val = _validate_positive_int(input_shape[1], "input_shape[1]")
            h_val = _validate_positive_int(input_shape[2], "input_shape[2]")
            w_val = _validate_positive_int(input_shape[3], "input_shape[3]")
            full_shape = (n_val, c_val, h_val, w_val)
        else:
            raise UVMConfigError(
                f"input_shape must have length 2 (H, W) or 4 (N, C, H, W), got {input_shape!r}."
            )

        self._validate_input_shape(*full_shape)

        first_param = next(self.parameters(), None)
        dtype_bytes = int(first_param.data.element_size()) if first_param is not None else 4

        stats: dict[str, Any] = {
            "macs": 0,
            "conv_count": 0,
            "cum_im2col": 0,
            "peak_im2col": 0,
            "peak_layer": "",
        }
        output_shapes: dict[str, tuple[int, int, int, int]] = {}
        max_idx = max(self.config.out_indices)
        wanted = set(self.config.out_indices)

        cur = self._analyze_module_shape(self.stem, full_shape, "stem", dtype_bytes, stats)
        cur = self._analyze_module_shape(self.stage2, cur, "stage2", dtype_bytes, stats)
        if 2 in wanted:
            output_shapes["C2"] = cur
        if max_idx >= 3:
            cur = self._analyze_module_shape(self.stage3, cur, "stage3", dtype_bytes, stats)
            if 3 in wanted:
                output_shapes["C3"] = cur
        if max_idx >= 4:
            cur = self._analyze_module_shape(self.stage4, cur, "stage4", dtype_bytes, stats)
            if 4 in wanted:
                output_shapes["C4"] = cur
        if max_idx >= 5:
            cur = self._analyze_module_shape(self.stage5, cur, "stage5", dtype_bytes, stats)
            if self.spp is not None:
                cur = self._analyze_module_shape(self.spp, cur, "spp", dtype_bytes, stats)
            if 5 in wanted:
                output_shapes["C5"] = cur

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        non_trainable = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        buf_elems = sum(int(b.numel()) for b in self.buffers())
        macs = int(stats["macs"])

        return BackboneComplexityReport(
            input_shape=full_shape,
            output_shapes=output_shapes,
            trainable_parameters=trainable,
            non_trainable_parameters=non_trainable,
            total_parameters=trainable + non_trainable,
            buffer_elements=buf_elems,
            analytical_macs=macs,
            analytical_flops=2 * macs,
            peak_single_op_im2col_bytes=int(stats["peak_im2col"]),
            peak_single_op_im2col_layer=str(stats["peak_layer"]),
            cumulative_retained_im2col_bytes=int(stats["cum_im2col"]),
            conv2d_op_count=int(stats["conv_count"]),
            dtype_bytes=dtype_bytes,
        )


BackboneFactory = Callable[..., UVMBackbone]


class BackboneRegistry:
    """Typed registry mapping architecture names to ``UVMBackbone`` factory callables."""

    def __init__(self) -> None:
        self._entries: dict[str, BackboneFactory] = {}

    def register(
        self,
        name: str,
        factory: BackboneFactory,
        *,
        overwrite: bool = False,
    ) -> None:
        """Register ``factory`` under normalized ``name``."""
        if not isinstance(name, str) or not name.strip():
            raise UVMConfigError(f"Registry name must be a non-empty string, got {name!r}.")
        if not callable(factory):
            raise UVMConfigError(
                f"Registry factory for {name!r} must be callable, got {type(factory).__name__}."
            )
        key = name.strip().lower()
        if key in self._entries and not overwrite:
            raise UVMConfigError(
                f"Backbone {key!r} is already registered; pass overwrite=True to replace it."
            )
        self._entries[key] = factory

    def get(self, name: str) -> BackboneFactory:
        """Look up a registered factory by ``name``."""
        if not isinstance(name, str) or not name.strip():
            raise UVMConfigError(f"Backbone name must be a non-empty string, got {name!r}.")
        key = name.strip().lower()
        if key not in self._entries:
            raise UVMConfigError(
                f"Unknown backbone architecture {name!r}; available: {self.available()}."
            )
        return self._entries[key]

    def available(self) -> tuple[str, ...]:
        """Return sorted registered backbone names."""
        return tuple(sorted(self._entries.keys()))

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        return name.strip().lower() in self._entries


def _build_default_backbone(
    config: UVMBackboneConfig | Mapping[str, Any] | None = None,
    *,
    preset: str | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> UVMBackbone:
    resolved_cfg: UVMBackboneConfig
    if config is not None and preset is not None:
        raise UVMConfigError("Pass either 'config' or 'preset', not both.")
    if isinstance(config, UVMBackboneConfig):
        resolved_cfg = config
    elif isinstance(config, Mapping):
        cfg_dict = dict(config)
        cfg_preset = cfg_dict.pop("preset", None)
        if cfg_preset is not None and (
            "stem_channels" not in cfg_dict
            and "stage_channels" not in cfg_dict
            and "stage_depths" not in cfg_dict
        ):
            resolved_cfg = UVMBackboneConfig.from_preset(str(cfg_preset), **cfg_dict)
        else:
            resolved_cfg = UVMBackboneConfig.from_dict(config)
    elif config is None:
        if preset is not None:
            resolved_cfg = UVMBackboneConfig.from_preset(preset)
        else:
            resolved_cfg = UVMBackboneConfig()
    else:
        raise UVMConfigError(
            f"config must be UVMBackboneConfig, Mapping, or None, got {type(config).__name__}."
        )
    return UVMBackbone(resolved_cfg, device=device, dtype=dtype)


def _make_preset_factory(preset_name: str) -> BackboneFactory:
    def _factory(
        config: UVMBackboneConfig | Mapping[str, Any] | None = None,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> UVMBackbone:
        if config is None:
            return UVMBackbone(
                UVMBackboneConfig.from_preset(preset_name), device=device, dtype=dtype
            )
        if isinstance(config, Mapping):
            overrides = {k: v for k, v in config.items() if k != "preset"}
            return UVMBackbone(
                UVMBackboneConfig.from_preset(preset_name, **overrides),
                device=device,
                dtype=dtype,
            )
        if isinstance(config, UVMBackboneConfig):
            return UVMBackbone(config, device=device, dtype=dtype)
        raise UVMConfigError(
            f"config must be UVMBackboneConfig, Mapping, or None, got {type(config).__name__}."
        )

    return _factory


BACKBONE_REGISTRY = BackboneRegistry()
BACKBONE_REGISTRY.register("uvm_backbone", _build_default_backbone)
for _preset_key in BACKBONE_PRESETS:
    BACKBONE_REGISTRY.register(f"uvm_backbone_{_preset_key}", _make_preset_factory(_preset_key))


def build_backbone(
    name: str = "uvm_backbone",
    config: UVMBackboneConfig | Mapping[str, Any] | None = None,
    *,
    preset: str | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> UVMBackbone:
    """Instantiate a registered backbone from ``BACKBONE_REGISTRY`` and configuration."""
    factory = BACKBONE_REGISTRY.get(name)
    if preset is not None:
        if name.strip().lower() != "uvm_backbone":
            raise UVMConfigError(
                f"preset argument is only supported with name='uvm_backbone', got {name!r}."
            )
        return _build_default_backbone(config=config, preset=preset, device=device, dtype=dtype)
    return factory(config=config, device=device, dtype=dtype)
