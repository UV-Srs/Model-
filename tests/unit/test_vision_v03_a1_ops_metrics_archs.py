"""Unit tests for UVM Vision v0.3-A1: ops, losses, metrics, and architectures."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch

from uvm.architectures import (
    UVMCounterConfig,
    UVMRegressorConfig,
    UVMSegmenterConfig,
    build_counter,
    build_regressor,
    build_segmenter,
)
from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMShapeError,
)
from uvm.export import export_onnx_model
from uvm.layers import Softplus
from uvm.ops import (
    dice_loss,
    huber_loss,
    l1_loss,
    mse_loss,
    pixel_cross_entropy_loss,
    softplus,
)
from uvm.vision import (
    compute_counting_metrics,
    compute_regression_metrics,
    compute_segmentation_metrics,
)


@pytest.mark.unit
def test_softplus_op_and_layer_stability() -> None:
    x = torch.tensor([-50.0, -1.0, 0.0, 5.0, 50.0], dtype=torch.float32, requires_grad=True)
    y = softplus(x)
    assert y.dtype == torch.float32
    assert torch.all(torch.isfinite(y))
    assert torch.all(y >= 0.0)
    assert torch.isclose(y[-1], torch.tensor(50.0), atol=1e-5)
    y.sum().backward()
    assert x.grad is not None and torch.all(torch.isfinite(x.grad))

    # FP16 around threshold/overflow region (exp(12..20) overflows FP16 without FP32 promotion)
    for dt in (torch.float16, torch.bfloat16):
        x_lp = torch.tensor(
            [-50.0, 0.0, 12.0, 19.9, 20.0, 20.1, 50.0], dtype=dt, requires_grad=True
        )
        y_lp = softplus(x_lp, beta=1.0, threshold=20.0)
        assert y_lp.dtype == dt
        assert y_lp.device == x_lp.device
        assert torch.all(torch.isfinite(y_lp))
        assert torch.all(y_lp >= 0.0)
        y_lp.sum().backward()
        assert x_lp.grad is not None and torch.all(torch.isfinite(x_lp.grad))

    layer = Softplus(beta=2.0, threshold=15.0)
    y2 = layer(x.detach())
    assert torch.all(y2 >= 0.0)


@pytest.mark.unit
def test_pixel_ce_and_dice_loss_ignore_index_and_absent_classes() -> None:
    logits = torch.tensor(
        [
            [
                [[3.0, 0.0], [0.0, 0.0]],
                [[0.0, 3.0], [0.0, 0.0]],
                [[0.0, 0.0], [3.0, 0.0]],
            ]
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    # Class 2 is absent from GT here (only 0, 1, and ignore=255)
    targets = torch.tensor([[[0, 1], [255, 255]]], dtype=torch.int64)

    ce = pixel_cross_entropy_loss(logits, targets, ignore_index=255)
    assert ce.dtype == torch.float32 and float(ce.item()) > 0.0
    ce.backward()
    assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))

    # All-ignored batch must return differentiable zero
    all_ignored = torch.full((1, 2, 2), 255, dtype=torch.int64)
    logits_z = logits.detach().clone().requires_grad_(True)
    ce_zero = pixel_cross_entropy_loss(logits_z, all_ignored, ignore_index=255)
    dice_zero = dice_loss(logits_z, all_ignored, ignore_index=255)
    assert float(ce_zero.item()) == 0.0
    assert float(dice_zero.item()) == 0.0
    (ce_zero + dice_zero).backward()
    assert logits_z.grad is not None and torch.all(logits_z.grad == 0.0)

    # Dice absent-class policy: include_absent_classes=False vs True
    d_excl = dice_loss(logits.detach(), targets, ignore_index=255, include_absent_classes=False)
    d_incl = dice_loss(logits.detach(), targets, ignore_index=255, include_absent_classes=True)
    assert float(d_excl.item()) < float(d_incl.item())

    # Invalid target index rejected
    bad_targets = torch.tensor([[[0, 5], [1, 255]]], dtype=torch.int64)
    with pytest.raises(UVMDataValidationError):
        pixel_cross_entropy_loss(logits.detach(), bad_targets, ignore_index=255)


@pytest.mark.unit
def test_regression_losses_masking_and_low_precision() -> None:
    preds = torch.tensor([[1.0, 4.0], [2.0, 3.0]], dtype=torch.float16, requires_grad=True)
    targets = torch.tensor([[1.0, float("nan")], [0.0, 5.0]], dtype=torch.float16)
    mask = torch.tensor([[True, False], [True, True]], dtype=torch.bool)

    l_mse = mse_loss(preds, targets, mask=mask)
    l_l1 = l1_loss(preds, targets, mask=mask)
    l_hub = huber_loss(preds, targets, delta=1.0, mask=mask)
    assert l_mse.dtype == torch.float32
    assert l_l1.dtype == torch.float32
    assert l_hub.dtype == torch.float32
    # Valid errors: 0, 2, -2 -> mse=(0+4+4)/3, l1=(0+2+2)/3
    assert math.isclose(float(l_mse.item()), 8.0 / 3.0, rel_tol=1e-4)
    assert math.isclose(float(l_l1.item()), 4.0 / 3.0, rel_tol=1e-4)

    (l_mse + l_l1 + l_hub).backward()
    assert preds.grad is not None and torch.all(torch.isfinite(preds.grad))
    assert float(preds.grad[0, 1].item()) == 0.0

    # All-masked returns differentiable zero
    p2 = torch.tensor([[1.0, 2.0]], dtype=torch.float32, requires_grad=True)
    t2 = torch.tensor([[float("nan"), float("inf")]], dtype=torch.float32)
    zero_mask = torch.zeros_like(p2, dtype=torch.bool)
    z_loss = mse_loss(p2, t2, mask=zero_mask)
    assert float(z_loss.item()) == 0.0
    z_loss.backward()
    assert p2.grad is not None and torch.all(p2.grad == 0.0)


@pytest.mark.grad
def test_v03_a1_losses_float64_gradcheck() -> None:
    torch.manual_seed(0)
    seg_logits = torch.randn(1, 3, 3, 3, dtype=torch.float64, requires_grad=True)
    seg_targets = torch.tensor([[[0, 1, 255], [1, 0, 2], [255, 2, 1]]], dtype=torch.int64)
    assert torch.autograd.gradcheck(
        lambda x: pixel_cross_entropy_loss(x, seg_targets, ignore_index=255),
        (seg_logits,),
        eps=1e-6,
        atol=1e-4,
    )
    assert torch.autograd.gradcheck(
        lambda x: dice_loss(x, seg_targets, ignore_index=255),
        (seg_logits,),
        eps=1e-6,
        atol=1e-4,
    )

    reg_p = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    reg_t = torch.randn(2, 3, dtype=torch.float64)
    reg_m = torch.tensor([[True, False, True], [True, True, False]], dtype=torch.bool)
    assert torch.autograd.gradcheck(
        lambda x: huber_loss(x, reg_t, delta=0.5, mask=reg_m),
        (reg_p,),
        eps=1e-6,
        atol=1e-4,
    )


@pytest.mark.unit
def test_segmentation_regression_and_counting_metrics_edge_cases() -> None:
    # 1. Segmentation: class 2 absent from GT and never predicted -> None;
    # class 3 absent from GT but predicted -> 0.0 and included in mean!
    preds = torch.tensor([[[0, 1, 3, 0]]], dtype=torch.int64)
    targets = torch.tensor([[[0, 1, 0, 255]]], dtype=torch.int64)
    seg_m = compute_segmentation_metrics(preds, targets, num_classes=4, ignore_index=255)
    assert seg_m.valid_pixel_count == 3
    assert seg_m.confusion_matrix.dtype == torch.int64
    assert seg_m.per_class_iou[2] is None
    assert seg_m.per_class_iou[3] == 0.0
    assert math.isclose(seg_m.pixel_accuracy, 2.0 / 3.0)
    # Class 0: TP=1, FP=0, FN=1 -> 0.5; Class 1: TP=1 -> 1.0; Class 3: 0.0 => mean = 0.5
    assert math.isclose(seg_m.seg_mean_iou, 0.5)

    with pytest.raises(UVMDataValidationError):
        compute_segmentation_metrics(
            preds, torch.full_like(targets, 255), num_classes=4, ignore_index=255
        )

    # 2. Regression: constant target & insufficient sample R^2 guards
    r_preds = torch.tensor([[1.0, 2.0], [1.5, 4.0]], dtype=torch.float32)
    r_targs = torch.tensor([[5.0, 2.0], [5.0, 4.0]], dtype=torch.float32)
    r_mask = torch.tensor([[True, True], [True, False]], dtype=torch.bool)
    reg_m = compute_regression_metrics(r_preds, r_targs, mask=r_mask)
    assert reg_m.per_target_r2[0] is None  # constant target [5.0, 5.0]
    assert reg_m.per_target_r2[1] is None  # only 1 valid sample
    assert reg_m.r2_defined is False
    assert reg_m.r2 == 0.0

    # 3. Counting: zero scenes and non-zero MAPE
    c_preds = torch.tensor([0.5, 2.0, 3.0], dtype=torch.float32)
    c_targs = torch.tensor([0.0, 2.0, 6.0], dtype=torch.float32)
    cnt_m = compute_counting_metrics(c_preds, c_targs)
    assert cnt_m.num_zero_scenes == 1
    assert math.isclose(cnt_m.zero_scene_mae or 0.0, 0.5)
    assert math.isclose(cnt_m.non_zero_mape or 0.0, 0.25)

    all_zero_m = compute_counting_metrics(
        torch.tensor([0.2, 0.4]), torch.tensor([0.0, 0.0])
    )
    assert all_zero_m.non_zero_mape is None
    with pytest.raises(UVMDataValidationError):
        compute_counting_metrics(torch.tensor([1.0]), torch.tensor([-1.0]))


@pytest.mark.unit
def test_architectures_forward_backward_and_onnx_parity(tmp_path: Path) -> None:
    torch.manual_seed(7)
    x = torch.randn(2, 3, 64, 64, dtype=torch.float32)

    # 1. UVMSegmenter (with C2 and without C2)
    seg = build_segmenter(preset="micro", num_classes=3, use_c2=True)
    seg_out = seg(x)
    assert seg_out.shape == (2, 3, 64, 64)
    loss_seg = pixel_cross_entropy_loss(
        seg_out, torch.randint(0, 3, (2, 64, 64), dtype=torch.int64)
    )
    loss_seg.backward()
    assert all(p.data.grad is not None for p in seg.parameters() if p.requires_grad)

    seg_no_c2 = build_segmenter(preset="micro", num_classes=2, use_c2=False)
    assert seg_no_c2(x).shape == (2, 2, 64, 64)
    seg.eval()
    seg_parity = export_onnx_model(seg, tmp_path / "seg.onnx", input_size_hw=(64, 64))
    assert seg_parity.passed

    # 2. UVMRegressor
    reg = build_regressor(preset="micro", target_dim=3, use_neck=True)
    reg_out = reg(x)
    assert reg_out.shape == (2, 3)
    mse_loss(reg_out, torch.zeros_like(reg_out)).backward()
    assert all(p.data.grad is not None for p in reg.parameters() if p.requires_grad)
    reg.eval()
    reg_parity = export_onnx_model(reg, tmp_path / "reg.onnx", input_size_hw=(64, 64))
    assert reg_parity.passed

    # 3. UVMCounter
    cnt = build_counter(preset="micro", use_neck=False)
    cnt_raw = cnt(x)
    assert cnt_raw.shape == (2, 1)
    assert torch.all(cnt_raw >= 0.0)
    huber_loss(cnt_raw, torch.tensor([[1.0], [0.0]])).backward()
    assert all(p.data.grad is not None for p in cnt.parameters() if p.requires_grad)
    cnt.eval()
    cnt_struct = cnt.predict_counts(x)
    assert cnt_struct.raw_counts.shape == (2,)
    assert cnt_struct.rounded_counts.dtype == torch.int64
    cnt_parity = export_onnx_model(cnt, tmp_path / "cnt.onnx", input_size_hw=(64, 64))
    assert cnt_parity.passed

    # 4. Invalid config/shape checks
    with pytest.raises(UVMConfigError):
        UVMSegmenterConfig.from_preset("micro", num_classes=1)
    with pytest.raises(UVMConfigError):
        UVMRegressorConfig.from_preset("micro", target_dim=0)
    with pytest.raises(UVMConfigError):
        UVMCounterConfig.from_preset("micro", softplus_beta=0.0)
    with pytest.raises(UVMShapeError):
        seg(torch.randn(1, 1, 64, 64))
    with pytest.raises(UVMShapeError):
        reg(torch.randn(1, 1, 64, 64))
    with pytest.raises(UVMShapeError):
        cnt(torch.randn(1, 1, 64, 64))

    # 5. Non-square (64, 96) and odd (65, 65) spatial dimension handling
    x_rect = torch.randn(1, 3, 64, 96, dtype=torch.float32)
    assert seg(x_rect).shape == (1, 3, 64, 96)
    assert reg(x_rect).shape == (1, 3)
    assert cnt(x_rect).shape == (1, 1)

    x_odd = torch.randn(1, 3, 65, 65, dtype=torch.float32)
    with pytest.raises(UVMShapeError):
        seg(x_odd)
    with pytest.raises(UVMShapeError):
        reg(x_odd)
    with pytest.raises(UVMShapeError):
        cnt(x_odd)


@pytest.mark.unit
def test_v03_a1_low_precision_counter_and_config_deserialization() -> None:
    # 1. FP16 / BF16 UVMCounter forward & backward on CPU
    for dt in (torch.float16, torch.bfloat16):
        cnt_lp = build_counter(preset="micro", use_neck=False, dtype=dt)
        x_lp = torch.randn(2, 3, 64, 64, dtype=dt)
        out_lp = cnt_lp(x_lp)
        assert out_lp.dtype == dt
        assert out_lp.shape == (2, 1)
        assert torch.all(torch.isfinite(out_lp)) and torch.all(out_lp >= 0.0)
        loss_lp = mse_loss(out_lp, torch.ones_like(out_lp))
        assert loss_lp.dtype == torch.float32
        loss_lp.backward()
        assert all(
            p.data.grad is not None and torch.all(torch.isfinite(p.data.grad))
            for p in cnt_lp.parameters()
            if p.requires_grad
        )

    # 2. Strict to_dict() / from_dict() round-trip and negative validation
    seg_cfg = UVMSegmenterConfig.from_preset("micro", num_classes=4, use_c2=True)
    assert UVMSegmenterConfig.from_dict(seg_cfg.to_dict()) == seg_cfg
    reg_cfg = UVMRegressorConfig.from_preset("micro", target_dim=2, use_neck=True)
    assert UVMRegressorConfig.from_dict(reg_cfg.to_dict()) == reg_cfg
    cnt_cfg = UVMCounterConfig.from_preset("micro", use_neck=False, hidden_dim=32)
    assert UVMCounterConfig.from_dict(cnt_cfg.to_dict()) == cnt_cfg

    bad_seg = seg_cfg.to_dict()
    bad_seg["extra_unknown"] = 1
    with pytest.raises(UVMConfigError, match="Unknown segmenter"):
        UVMSegmenterConfig.from_dict(bad_seg)
    bad_seg_bool = seg_cfg.to_dict()
    bad_seg_bool["num_classes"] = True
    with pytest.raises(UVMConfigError):
        UVMSegmenterConfig.from_dict(bad_seg_bool)

    bad_reg = reg_cfg.to_dict()
    bad_reg["unexpected"] = "x"
    with pytest.raises(UVMConfigError, match="Unknown regressor"):
        UVMRegressorConfig.from_dict(bad_reg)
    bad_reg_bool = reg_cfg.to_dict()
    bad_reg_bool["target_dim"] = True
    with pytest.raises(UVMConfigError):
        UVMRegressorConfig.from_dict(bad_reg_bool)
    bad_reg_type = reg_cfg.to_dict()
    bad_reg_type["use_neck"] = "yes"
    with pytest.raises(UVMConfigError):
        UVMRegressorConfig.from_dict(bad_reg_type)

    bad_cnt = cnt_cfg.to_dict()
    bad_cnt["unknown_key"] = True
    with pytest.raises(UVMConfigError, match="Unknown counter"):
        UVMCounterConfig.from_dict(bad_cnt)
    bad_cnt_type = cnt_cfg.to_dict()
    bad_cnt_type["softplus_beta"] = True
    with pytest.raises(UVMConfigError):
        UVMCounterConfig.from_dict(bad_cnt_type)


@pytest.mark.unit
def test_v03_a1_import_boundaries() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    forbidden = (
        "uvm.tasks",
        "uvm.training",
        "uvm.data",
        "uvm.instances",
        "uvm.inference",
        "uvm.api",
        "torchvision.models",
        "timm",
        "ultralytics",
        "torch.nn",
    )
    for pkg in ("ops", "layers", "vision", "architectures"):
        for py_file in (repo_root / "uvm" / pkg).rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                mods: list[str] = []
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    mods = [node.module]
                for mod in mods:
                    for bad in forbidden:
                        assert not mod.startswith(bad), f"{pkg}/{py_file.name} imports {mod}"
