"""Unit tests for ``UVMBackbone`` and ``UVMPANNeck`` contracts, shapes, and gradients."""

from __future__ import annotations

import pytest
import torch

from uvm.architectures import (
    UVMBackbone,
    UVMBackboneConfig,
    UVMPANNeck,
    UVMPANNeckConfig,
)
from uvm.core import UVMConfigError, UVMShapeError


@pytest.mark.unit
@pytest.mark.parametrize(
    ("height", "width"),
    [(512, 512), (256, 384), (384, 256), (64, 64)],
)
def test_backbone_small_multiscale_shapes(
    height: int, width: int, device: torch.device
) -> None:
    backbone = UVMBackbone(UVMBackboneConfig.from_preset("small"), device=device)
    x = torch.randn(2, 3, height, width, device=device)
    features = backbone(x)

    assert tuple(features.keys()) == ("C3", "C4", "C5")
    assert backbone.out_feature_names == ("C3", "C4", "C5")
    assert backbone.out_channels == {"C3": 96, "C4": 192, "C5": 384}
    assert backbone.out_strides == {"C3": 8, "C4": 16, "C5": 32}
    assert features["C3"].shape == (2, 96, height // 8, width // 8)
    assert features["C4"].shape == (2, 192, height // 16, width // 16)
    assert features["C5"].shape == (2, 384, height // 32, width // 32)


@pytest.mark.unit
def test_backbone_small_parameter_count_and_out_indices() -> None:
    small_bb = UVMBackbone(UVMBackboneConfig.from_preset("small"))
    assert sum(p.numel() for p in small_bb.parameters()) == 3_966_744

    # All 4 stages requested
    cfg_all = UVMBackboneConfig.from_preset("micro", out_indices=(2, 3, 4, 5), use_spp=False)
    bb_all = UVMBackbone(cfg_all)
    assert bb_all.spp is None
    assert bb_all.out_feature_names == ("C2", "C3", "C4", "C5")
    assert bb_all.out_channels == {"C2": 24, "C3": 48, "C4": 96, "C5": 128}
    assert bb_all.out_strides == {"C2": 4, "C3": 8, "C4": 16, "C5": 32}

    out_all = bb_all(torch.randn(1, 3, 64, 96))
    assert out_all["C2"].shape == (1, 24, 16, 24)
    assert out_all["C3"].shape == (1, 48, 8, 12)
    assert out_all["C4"].shape == (1, 96, 4, 6)
    assert out_all["C5"].shape == (1, 128, 2, 3)

    # Truncate at C3 (skip unused later stages)
    cfg_c23 = UVMBackboneConfig.from_preset("micro", out_indices=(2, 3))
    bb_c23 = UVMBackbone(cfg_c23)
    out_c23 = bb_c23(torch.randn(1, 3, 64, 64))
    assert tuple(out_c23.keys()) == ("C2", "C3")


@pytest.mark.unit
def test_backbone_validation_and_backward_gradients(device: torch.device) -> None:
    backbone = UVMBackbone(UVMBackboneConfig.from_preset("micro"), device=device)

    with pytest.raises(UVMShapeError):
        backbone(torch.randn(3, 64, 64, device=device))  # wrong rank
    with pytest.raises(UVMShapeError):
        backbone(torch.randn(1, 1, 64, 64, device=device))  # wrong channels
    with pytest.raises(UVMShapeError):
        backbone(torch.randn(1, 3, 32, 64, device=device))  # below min_input_size=64
    with pytest.raises(UVMShapeError):
        backbone(torch.randn(1, 3, 96, 100, device=device))  # not divisible by 32

    x = torch.randn(2, 3, 64, 96, device=device, requires_grad=True)
    feats = backbone(x)
    loss = sum(v.pow(2).mean() for v in feats.values())
    assert isinstance(loss, torch.Tensor)
    loss.backward()
    assert x.grad is not None and torch.all(torch.isfinite(x.grad))
    for p in backbone.parameters():
        assert p.grad is not None and torch.all(torch.isfinite(p.grad))


@pytest.mark.unit
def test_pan_neck_small_shapes_params_and_inputs(device: torch.device) -> None:
    backbone = UVMBackbone(UVMBackboneConfig.from_preset("small"), device=device)
    neck_cfg = UVMPANNeckConfig.for_backbone(backbone)
    assert neck_cfg.out_channels == 128
    neck = UVMPANNeck(neck_cfg, device=device)
    assert sum(p.numel() for p in neck.parameters()) == 1_696_000

    # Rectangular H x W matching backbone output sizes for 256 x 384 input
    c3 = torch.randn(2, 96, 32, 48, device=device, requires_grad=True)
    c4 = torch.randn(2, 192, 16, 24, device=device, requires_grad=True)
    c5 = torch.randn(2, 384, 8, 12, device=device, requires_grad=True)

    p_from_dict = neck({"C3": c3, "C4": c4, "C5": c5})
    assert tuple(p_from_dict.keys()) == ("P3", "P4", "P5")
    assert p_from_dict["P3"].shape == (2, 128, 32, 48)
    assert p_from_dict["P4"].shape == (2, 128, 16, 24)
    assert p_from_dict["P5"].shape == (2, 128, 8, 12)

    # Sequence input order (C3, C4, C5) produces identical values in eval mode
    neck.eval()
    with torch.no_grad():
        p_eval_dict = neck({"C3": c3, "C4": c4, "C5": c5})
        p_eval_seq = neck([c3, c4, c5])
        for name in ("P3", "P4", "P5"):
            assert torch.allclose(p_eval_dict[name], p_eval_seq[name])

    # Backward through all pyramid scales reaches C3, C4, C5 and all neck parameters
    neck.train()
    out = neck({"C3": c3, "C4": c4, "C5": c5})
    loss = out["P3"].mean() + out["P4"].mean() + out["P5"].mean()
    loss.backward()
    for inp in (c3, c4, c5):
        assert inp.grad is not None and torch.all(torch.isfinite(inp.grad))
    for p in neck.parameters():
        assert p.grad is not None and torch.all(torch.isfinite(p.grad))


@pytest.mark.unit
def test_pan_neck_validation_errors() -> None:
    neck = UVMPANNeck(UVMPANNeckConfig.for_preset("micro"))
    c3 = torch.randn(1, 48, 8, 8)
    c4 = torch.randn(1, 96, 4, 4)
    c5 = torch.randn(1, 128, 2, 2)

    # Reversed sequence order (C5, C4, C3) must fail loud
    with pytest.raises(UVMShapeError):
        neck([c5, c4, c3])

    # Missing key
    with pytest.raises(UVMShapeError):
        neck({"C3": c3, "C4": c4})

    # Wrong channel count
    with pytest.raises(UVMShapeError):
        neck({"C3": torch.randn(1, 32, 8, 8), "C4": c4, "C5": c5})

    # Non-2x spatial ratio between adjacent levels
    with pytest.raises(UVMShapeError):
        neck({"C3": c3, "C4": torch.randn(1, 96, 6, 6), "C5": c5})

    # Mismatched batch size
    with pytest.raises(UVMShapeError):
        neck({"C3": torch.randn(2, 48, 8, 8), "C4": c4, "C5": c5})

    with pytest.raises(UVMConfigError):
        UVMPANNeckConfig(in_channels=(48, 96))  # wrong length
