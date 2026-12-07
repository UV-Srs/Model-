"""Unit tests for backbone registry, factory, presets, config validation, and complexity reports."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

import pytest
import torch

from uvm.architectures import (
    BACKBONE_PRESETS,
    BACKBONE_REGISTRY,
    BackboneComplexityReport,
    BackboneRegistry,
    UVMBackbone,
    UVMBackboneConfig,
    UVMPANNeckConfig,
    build_backbone,
)
from uvm.core import UVMConfigError, UVMShapeError
from uvm.layers import Conv2d


@contextmanager
def _trace_conv_macs(model: UVMBackbone) -> Generator[list[int], None, None]:
    macs: list[int] = []
    originals: list[tuple[Conv2d, Callable[..., Any]]] = []

    for sub in model.modules():
        if isinstance(sub, Conv2d):
            orig_forward = sub.forward
            originals.append((sub, orig_forward))

            def _wrapped(
                *args: Any,
                _mod: Conv2d = sub,
                _fn: Callable[..., Any] = orig_forward,
                **kwargs: Any,
            ) -> Any:
                output = _fn(*args, **kwargs)
                batch_n, _, out_h, out_w = output.shape
                k_h, k_w = _mod.kernel_size
                per_out_macs = (_mod.in_channels // _mod.groups) * k_h * k_w
                macs.append(batch_n * out_h * out_w * _mod.out_channels * per_out_macs)
                return output

            object.__setattr__(sub, "forward", _wrapped)
    try:
        yield macs
    finally:
        for mod, orig_forward in originals:
            object.__setattr__(mod, "forward", orig_forward)


@pytest.mark.unit
def test_presets_config_roundtrip_and_factory_build() -> None:
    assert BACKBONE_PRESETS == ("micro", "nano", "small", "base")
    assert "uvm_backbone" in BACKBONE_REGISTRY

    for preset in BACKBONE_PRESETS:
        bb = build_backbone("uvm_backbone", preset=preset)
        assert isinstance(bb, UVMBackbone)
        assert bb.config.preset == preset
        roundtrip = UVMBackboneConfig.from_dict(bb.config.to_dict())
        assert roundtrip == bb.config

        neck_cfg = UVMPANNeckConfig.for_preset(preset)
        assert neck_cfg.in_channels == bb.config.stage_channels[1:]

    # Custom registry duplicate-registration rules
    reg = BackboneRegistry()
    reg.register("demo", UVMBackbone)
    with pytest.raises(UVMConfigError):
        reg.register("demo", UVMBackbone)
    reg.register("demo", UVMBackbone, overwrite=True)

    with pytest.raises(UVMConfigError):
        build_backbone("does_not_exist")
    with pytest.raises(UVMConfigError):
        UVMBackboneConfig.from_preset("huge")
    with pytest.raises(UVMConfigError):
        UVMBackboneConfig(out_indices=(5, 3))
    with pytest.raises(UVMConfigError):
        UVMBackboneConfig(min_input_size=48)
    with pytest.raises(UVMConfigError):
        UVMBackboneConfig(max_stride=16)


@pytest.mark.unit
def test_complexity_report_matches_analytical_macs_and_preserves_state(
    device: torch.device,
) -> None:
    backbone = UVMBackbone(UVMBackboneConfig.from_preset("small"), device=device)
    backbone.train()

    # Record BN running stats and RNG state before analysis
    rm_before = backbone.stem[0].norm.running_mean.clone()  # type: ignore[union-attr]
    rng_before = torch.get_rng_state()

    report = backbone.complexity_report((1, 3, 256, 384))
    assert isinstance(report, BackboneComplexityReport)
    assert report.input_shape == (1, 3, 256, 384)
    assert report.total_parameters == sum(p.numel() for p in backbone.parameters())
    assert report.trainable_parameters == report.total_parameters
    assert report.buffer_elements == sum(b.numel() for b in backbone.buffers())
    assert report.output_shapes == {
        "C3": (1, 96, 32, 48),
        "C4": (1, 192, 16, 24),
        "C5": (1, 384, 8, 12),
    }

    # Verify complexity_report did NOT mutate BN running stats, RNG, or .training mode
    assert backbone.training is True
    assert torch.equal(backbone.stem[0].norm.running_mean, rm_before)  # type: ignore[union-attr]
    assert torch.equal(torch.get_rng_state(), rng_before)

    # Independent verification via forward hook MAC counting in eval+no_grad
    backbone.eval()
    with _trace_conv_macs(backbone) as hook_macs, torch.no_grad():
        backbone(torch.zeros((1, 3, 256, 384), device=device))

    assert report.analytical_macs == sum(hook_macs)
    assert report.analytical_flops == 2 * report.analytical_macs
    assert report.conv2d_op_count == len(hook_macs)
    assert report.is_analytical_estimate is True
    assert report.peak_single_op_im2col_bytes > 0
    assert report.cumulative_retained_im2col_bytes >= report.peak_single_op_im2col_bytes

    with pytest.raises(UVMConfigError):
        backbone.complexity_report((1, 3, 128))  # type: ignore[arg-type]
    with pytest.raises(UVMShapeError):
        backbone.complexity_report((1, 3, 64, 90))  # not divisible by 32
