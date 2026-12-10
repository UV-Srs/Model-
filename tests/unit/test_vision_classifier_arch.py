"""Unit and gradient tests for UVM Vision v0.2-B classification architecture."""

from __future__ import annotations

import io
from dataclasses import FrozenInstanceError

import pytest
import torch

from uvm.architectures import (
    CLASSIFIER_PRESETS,
    UVMBackboneConfig,
    UVMClassifier,
    UVMClassifierConfig,
    UVMPANNeckConfig,
    build_classifier,
)
from uvm.core import UVMConfigError, UVMDeviceError, UVMShapeError, set_seed
from uvm.ops import cross_entropy_loss


def _tiny_classifier_cfg(
    *,
    num_classes: int = 4,
    use_neck: bool = False,
    hidden_dim: int | None = None,
) -> UVMClassifierConfig:
    out_indices = (3, 4, 5) if use_neck else (5,)
    bb_cfg = UVMBackboneConfig(
        in_channels=3,
        stem_channels=8,
        stage_channels=(8, 16, 24, 32),
        stage_depths=(1, 1, 1, 1),
        out_indices=out_indices,
        use_spp=False,
        norm="batchnorm",
        activation="silu",
        min_input_size=64,
        max_stride=32,
        preset=None,
    )
    neck_cfg = (
        UVMPANNeckConfig(in_channels=(16, 24, 32), out_channels=16) if use_neck else None
    )
    feature_key = "P5" if use_neck else "C5"
    return UVMClassifierConfig(
        backbone=bb_cfg,
        num_classes=num_classes,
        feature_key=feature_key,
        use_neck=use_neck,
        neck=neck_cfg,
        hidden_dim=hidden_dim,
    )


@pytest.mark.unit
def test_classifier_config_presets_serialization_and_builder_guards() -> None:
    assert CLASSIFIER_PRESETS == ("micro", "nano", "small", "base")
    for preset in CLASSIFIER_PRESETS:
        cfg = UVMClassifierConfig.from_preset(preset, num_classes=7)
        roundtrip = UVMClassifierConfig.from_dict(cfg.to_dict())
        assert roundtrip == cfg
        model = build_classifier(preset=preset, num_classes=7)
        assert model.architecture_config() == cfg.to_dict()

    with pytest.raises(FrozenInstanceError):
        cfg.num_classes = 9  # type: ignore[misc]

    # Ambiguous builder calls must fail loudly
    small_cfg = _tiny_classifier_cfg(num_classes=3)
    with pytest.raises(UVMConfigError):
        build_classifier(config=small_cfg, preset="micro", num_classes=3)
    with pytest.raises(UVMConfigError):
        build_classifier(config=small_cfg, num_classes=3)
    with pytest.raises(UVMConfigError):
        build_classifier(preset="micro")

    # Invalid config combinations
    with pytest.raises(UVMConfigError):
        UVMClassifierConfig(use_neck=True, neck=None)
    with pytest.raises(UVMConfigError):
        UVMClassifierConfig(use_neck=False, feature_key="P5")
    with pytest.raises(UVMConfigError):
        UVMClassifierConfig.from_preset("unknown", num_classes=3)


@pytest.mark.unit
@pytest.mark.parametrize("use_neck", [False, True])
@pytest.mark.parametrize("hidden_dim", [None, 12])
def test_classifier_rectangular_forward_backward_and_non_mutation(
    use_neck: bool,
    hidden_dim: int | None,
    device: torch.device,
) -> None:
    set_seed(11)
    cfg = _tiny_classifier_cfg(num_classes=5, use_neck=use_neck, hidden_dim=hidden_dim)
    model = build_classifier(cfg, device=device)
    model.train()

    x = torch.randn(2, 3, 64, 96, device=device, requires_grad=True)
    x_snap = x.detach().clone()
    targets = torch.tensor([1, 3], dtype=torch.int64, device=device)

    emb = model.extract_features(x)
    expected_feat_dim = 16 if use_neck else 32
    assert emb.shape == (2, expected_feat_dim)

    logits = model(x)
    assert logits.shape == (2, 5)
    assert logits.device == device and logits.dtype == torch.float32
    assert torch.equal(x.detach(), x_snap)

    loss = cross_entropy_loss(logits, targets)
    loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.backbone.parameters()
    )
    assert any(
        p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.head.parameters()
    )
    if model.neck is not None:
        assert any(
            p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.neck.parameters()
        )


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_classifier_all_supported_float_dtypes_forward_and_backward(
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    cfg = _tiny_classifier_cfg(num_classes=3, use_neck=False, hidden_dim=8)
    model = build_classifier(cfg, device=device, dtype=dtype)
    model.train()

    x = torch.randn(2, 3, 64, 64, dtype=dtype, device=device, requires_grad=True)
    targets = torch.tensor([0, 2], dtype=torch.int64, device=device)
    logits = model(x)
    assert logits.dtype == dtype and logits.device == device

    loss = cross_entropy_loss(logits, targets)
    expected_loss_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    assert loss.dtype == expected_loss_dtype
    loss.backward()
    assert x.grad is not None and x.grad.dtype == dtype and torch.isfinite(x.grad).all()


@pytest.mark.unit
def test_classifier_deterministic_init_state_dict_parity_and_validation(
    device: torch.device,
) -> None:
    cfg = _tiny_classifier_cfg(num_classes=4, use_neck=True, hidden_dim=8)
    set_seed(77)
    m1 = UVMClassifier(cfg, device=device)
    set_seed(77)
    m2 = UVMClassifier(cfg, device=device)

    m1.eval()
    m2.eval()
    x = torch.randn(2, 3, 96, 64, device=device)
    with torch.no_grad():
        assert torch.allclose(m1(x), m2(x))

    buf = io.BytesIO()
    torch.save(m1.state_dict(), buf)
    buf.seek(0)
    reloaded = UVMClassifier(UVMClassifierConfig.from_dict(m1.architecture_config()), device=device)
    reloaded.load_state_dict(torch.load(buf, map_location=device, weights_only=True))
    reloaded.eval()
    with torch.no_grad():
        assert torch.allclose(m1(x), reloaded(x))

    # Validation checks
    with pytest.raises(UVMConfigError):
        m1(torch.randn(2, 3, 64, 64, dtype=torch.float64, device=device))
    with pytest.raises(UVMConfigError):
        m1(torch.zeros((2, 3, 64, 64), dtype=torch.int64, device=device))
    with pytest.raises(UVMShapeError, match="channels"):
        m1(torch.randn(2, 1, 64, 64, device=device))
    with pytest.raises(UVMShapeError, match="spatial size"):
        m1(torch.randn(2, 3, 32, 32, device=device))
    with pytest.raises(UVMShapeError, match="divisible"):
        m1(torch.randn(2, 3, 70, 64, device=device))
    with pytest.raises(UVMShapeError):
        m1(torch.randn(2, 3, 48, 64, device=device))


@pytest.mark.unit
def test_classifier_config_rejects_malformed_and_unhashable_inputs() -> None:
    with pytest.raises(UVMConfigError):
        UVMClassifierConfig.from_preset(
            "tiny",
            num_classes=3,
            backbone_overrides="invalid",  # type: ignore[arg-type]
        )
    with pytest.raises(UVMConfigError):
        UVMClassifierConfig.from_dict({"num_classes": 3, "unexpected_key": True})
    with pytest.raises(UVMConfigError):
        UVMClassifierConfig(num_classes=3, activation=123)  # type: ignore[arg-type]
    with pytest.raises(UVMConfigError):
        UVMClassifierConfig(num_classes=3, activation=["silu"])  # type: ignore[arg-type]
    with pytest.raises(UVMConfigError):
        UVMClassifierConfig(num_classes=3, feature_key=["C5"])  # type: ignore[arg-type]
    with pytest.raises(UVMConfigError):
        UVMClassifierConfig(num_classes=3, preset=["tiny"])  # type: ignore[arg-type]


@pytest.mark.cuda
def test_classifier_cross_device_mismatch_rejected() -> None:
    cfg = _tiny_classifier_cfg(num_classes=3)
    model = build_classifier(cfg, device="cuda")
    cpu_x = torch.randn(1, 3, 64, 64, device="cpu")
    with pytest.raises(UVMDeviceError):
        model(cpu_x)
