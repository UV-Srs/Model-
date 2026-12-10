"""Unit and end-to-end tests for UVM Vision v0.2-B FCOS detection architecture."""

from __future__ import annotations

import io
import math
from dataclasses import FrozenInstanceError

import pytest
import torch

from uvm.architectures import (
    DETECTOR_PRESETS,
    DETECTOR_STRIDES,
    FCOSDetectionOutput,
    UVMBackboneConfig,
    UVMFCOSDetector,
    UVMFCOSDetectorConfig,
    UVMPANNeckConfig,
    build_fcos_detector,
)
from uvm.core import (
    UVMConfigError,
    UVMDataValidationError,
    UVMDeviceError,
    UVMNumericalError,
    UVMShapeError,
    set_seed,
)
from uvm.ops import (
    assign_fcos_targets,
    binary_cross_entropy_with_logits,
    decode_fcos_boxes,
    generate_grid_points,
    giou_loss,
    sigmoid_focal_loss,
)


def _tiny_detector_cfg(
    *,
    num_classes: int = 3,
    reg_activation: str = "softplus",
) -> UVMFCOSDetectorConfig:
    bb_cfg = UVMBackboneConfig(
        in_channels=3,
        stem_channels=8,
        stage_channels=(8, 16, 24, 32),
        stage_depths=(1, 1, 1, 1),
        out_indices=(3, 4, 5),
        use_spp=False,
        norm="batchnorm",
        activation="silu",
        min_input_size=64,
        max_stride=32,
        preset=None,
    )
    neck_cfg = UVMPANNeckConfig(in_channels=(16, 24, 32), out_channels=16)
    return UVMFCOSDetectorConfig(
        backbone=bb_cfg,
        neck=neck_cfg,
        num_classes=num_classes,
        num_head_convs=1,
        prior_prob=0.01,
        reg_activation=reg_activation,  # type: ignore[arg-type]
    )


@pytest.mark.unit
def test_detector_config_presets_serialization_and_builder_guards() -> None:
    assert DETECTOR_PRESETS == ("micro", "nano", "small", "base")
    for preset in DETECTOR_PRESETS:
        cfg = UVMFCOSDetectorConfig.from_preset(preset, num_classes=6)
        roundtrip = UVMFCOSDetectorConfig.from_dict(cfg.to_dict())
        assert roundtrip == cfg
        model = build_fcos_detector(preset=preset, num_classes=6)
        assert model.architecture_config() == cfg.to_dict()

    with pytest.raises(FrozenInstanceError):
        cfg.num_classes = 8  # type: ignore[misc]

    tiny_cfg = _tiny_detector_cfg(num_classes=4)
    with pytest.raises(UVMConfigError):
        build_fcos_detector(config=tiny_cfg, preset="micro", num_classes=4)
    with pytest.raises(UVMConfigError):
        build_fcos_detector(config=tiny_cfg, num_classes=4)
    with pytest.raises(UVMConfigError):
        build_fcos_detector(preset="micro")

    # Config validation safeguards
    with pytest.raises(UVMConfigError):
        UVMFCOSDetectorConfig(
            backbone=UVMBackboneConfig.from_preset("micro", out_indices=(4, 5)),
            neck=UVMPANNeckConfig.for_preset("micro"),
            num_classes=2,
        )
    with pytest.raises(UVMConfigError):
        UVMFCOSDetectorConfig(
            backbone=UVMBackboneConfig.from_preset("micro", out_indices=(3, 4, 5)),
            neck=UVMPANNeckConfig.for_preset("small"),  # channel mismatch
            num_classes=2,
        )
    with pytest.raises(UVMConfigError):
        UVMFCOSDetectorConfig(num_classes=2, strides=(4, 8, 16))
    with pytest.raises(UVMConfigError):
        UVMFCOSDetectorConfig(num_classes=2, reg_activation="relu")  # type: ignore[arg-type]


@pytest.mark.unit
def test_fcos_detection_output_safeguards(device: torch.device) -> None:
    # A = (8*12) + (4*6) + (2*3) = 96 + 24 + 6 = 126
    shapes = ((8, 12), (4, 6), (2, 3))
    cls_ok = torch.zeros((2, 126, 3), device=device)
    reg_ok = torch.ones((2, 126, 4), device=device)
    ctr_ok = torch.zeros((2, 126), device=device)

    out = FCOSDetectionOutput(
        cls_logits=cls_ok,
        reg_preds=reg_ok,
        ctr_logits=ctr_ok,
        feature_shapes=shapes,
        strides=DETECTOR_STRIDES,
    )
    assert not hasattr(out, "architecture_config")
    with pytest.raises(FrozenInstanceError):
        out.strides = (8, 16, 32)  # type: ignore[misc]

    # Reject wrong strides, level count, negative reg_preds, non-finite values, shape mismatch
    with pytest.raises(UVMConfigError):
        FCOSDetectionOutput(cls_ok, reg_ok, ctr_ok, shapes, (4, 8, 16))
    with pytest.raises(UVMShapeError):
        FCOSDetectionOutput(
            torch.zeros((2, 120, 3), device=device),
            torch.ones((2, 120, 4), device=device),
            torch.zeros((2, 120), device=device),
            ((8, 12), (4, 6)),  # type: ignore[arg-type]
            DETECTOR_STRIDES,
        )
    with pytest.raises(UVMDataValidationError):
        bad_reg = reg_ok.clone()
        bad_reg[0, 0, 0] = -1e-4
        FCOSDetectionOutput(cls_ok, bad_reg, ctr_ok, shapes, DETECTOR_STRIDES)
    with pytest.raises(UVMNumericalError):
        nan_reg = reg_ok.clone()
        nan_reg[0, 0, 0] = float("nan")
        FCOSDetectionOutput(cls_ok, nan_reg, ctr_ok, shapes, DETECTOR_STRIDES)
    with pytest.raises(UVMShapeError):
        FCOSDetectionOutput(
            torch.zeros((2, 125, 3), device=device), reg_ok, ctr_ok, shapes, DETECTOR_STRIDES
        )


@pytest.mark.unit
@pytest.mark.parametrize("reg_activation", ["softplus", "exp"])
def test_detector_rectangular_forward_prior_bias_and_fcos_backward(
    reg_activation: str,
    device: torch.device,
) -> None:
    set_seed(23)
    cfg = _tiny_detector_cfg(num_classes=3, reg_activation=reg_activation)
    model = build_fcos_detector(cfg, device=device)
    model.train()

    # Check initial focal-loss prior bias (-ln((1 - 0.01) / 0.01))
    assert model.cls_logits_head.bias is not None
    expected_bias = -math.log((1.0 - 0.01) / 0.01)
    assert torch.allclose(
        model.cls_logits_head.bias.data.detach().cpu(),
        torch.full((3,), expected_bias),
        atol=1e-5,
    )

    x = torch.randn(2, 3, 64, 96, device=device, requires_grad=True)
    x_snap = x.detach().clone()
    out = model(x)
    assert torch.equal(x.detach(), x_snap)

    # P3: (8, 12)=96, P4: (4, 6)=24, P5: (2, 3)=6 -> 126 points in exact canonical order
    assert out.feature_shapes == ((8, 12), (4, 6), (2, 3))
    assert out.strides == (8, 16, 32)
    assert out.cls_logits.shape == (2, 126, 3)
    assert out.reg_preds.shape == (2, 126, 4)
    assert out.ctr_logits.shape == (2, 126)
    assert bool(torch.all(out.reg_preds >= 0.0).item())

    # Connect detector output cleanly to Stage v0.2-A FCOS assignment + losses
    points, strides = generate_grid_points(
        out.feature_shapes, out.strides, device=device, dtype=out.reg_preds.dtype
    )
    assert points.shape == (126, 2)

    stride_ranges = ((0.0, 64.0), (64.0, 128.0), (128.0, float("inf")))
    gt_boxes = torch.tensor([[10.0, 8.0, 58.0, 52.0]], device=device)
    gt_labels = torch.tensor([1], dtype=torch.int64, device=device)

    cls_t_list: list[torch.Tensor] = []
    reg_t_list: list[torch.Tensor] = []
    ctr_t_list: list[torch.Tensor] = []
    pos_list: list[torch.Tensor] = []
    ign_list: list[torch.Tensor] = []
    for _ in range(2):
        cls_t, reg_t, ctr_t, pos_m, ign_m, _ = assign_fcos_targets(
            points, strides, stride_ranges, gt_boxes, gt_labels, num_classes=3
        )
        cls_t_list.append(cls_t)
        reg_t_list.append(reg_t)
        ctr_t_list.append(ctr_t)
        pos_list.append(pos_m)
        ign_list.append(ign_m)

    batch_pos = torch.stack(pos_list, dim=0)
    normalizer = max(1, int(batch_pos.sum().item()))

    l_cls = sigmoid_focal_loss(
        out.cls_logits,
        torch.stack(cls_t_list, dim=0),
        reduction="sum",
        valid_mask=(~torch.stack(ign_list, dim=0)).unsqueeze(-1),
        normalizer=normalizer,
    )
    pred_boxes = decode_fcos_boxes(points, out.reg_preds)[batch_pos]
    tgt_boxes = decode_fcos_boxes(points, torch.stack(reg_t_list, dim=0))[batch_pos]
    l_reg = giou_loss(pred_boxes, tgt_boxes, reduction="sum") / float(normalizer)
    l_ctr = (
        binary_cross_entropy_with_logits(
            out.ctr_logits[batch_pos], torch.stack(ctr_t_list, dim=0)[batch_pos], reduction="sum"
        )
        / float(normalizer)
    )
    total_loss = l_cls + l_reg + l_ctr
    total_loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert model.level_scales.grad is not None
    assert torch.isfinite(model.level_scales.grad).all()
    assert model.level_scales.grad.abs().sum().item() > 0.0
    for block in (
        model.backbone,
        model.neck,
        model.cls_tower,
        model.reg_tower,
        model.cls_logits_head,
        model.reg_offsets_head,
        model.ctr_logits_head,
    ):
        assert any(
            p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in block.parameters()
        )


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_detector_all_supported_float_dtypes_forward_and_backward(
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    cfg = _tiny_detector_cfg(num_classes=2)
    model = build_fcos_detector(cfg, device=device, dtype=dtype)
    model.train()

    x = torch.randn(2, 3, 64, 64, dtype=dtype, device=device, requires_grad=True)
    out = model(x)
    assert out.cls_logits.dtype == dtype
    assert out.reg_preds.dtype == dtype
    assert out.ctr_logits.dtype == dtype

    loss = (
        out.cls_logits.float().pow(2).mean()
        + out.reg_preds.float().mean()
        + out.ctr_logits.float().pow(2).mean()
    )
    loss.backward()
    assert x.grad is not None and x.grad.dtype == dtype and torch.isfinite(x.grad).all()


@pytest.mark.unit
def test_detector_deterministic_init_state_dict_parity_and_validation(
    device: torch.device,
) -> None:
    cfg = _tiny_detector_cfg(num_classes=4)
    set_seed(99)
    d1 = UVMFCOSDetector(cfg, device=device)
    set_seed(99)
    d2 = UVMFCOSDetector(cfg, device=device)

    d1.eval()
    d2.eval()
    x = torch.randn(2, 3, 96, 64, device=device)
    with torch.no_grad():
        o1 = d1(x)
        o2 = d2(x)
        assert torch.allclose(o1.cls_logits, o2.cls_logits)
        assert torch.allclose(o1.reg_preds, o2.reg_preds)
        assert torch.allclose(o1.ctr_logits, o2.ctr_logits)

    buf = io.BytesIO()
    torch.save(d1.state_dict(), buf)
    buf.seek(0)
    reloaded = UVMFCOSDetector(
        UVMFCOSDetectorConfig.from_dict(d1.architecture_config()), device=device
    )
    reloaded.load_state_dict(torch.load(buf, map_location=device, weights_only=True))
    reloaded.eval()
    with torch.no_grad():
        ro = reloaded(x)
        assert torch.allclose(o1.cls_logits, ro.cls_logits)
        assert torch.allclose(o1.reg_preds, ro.reg_preds)
        assert torch.allclose(o1.ctr_logits, ro.ctr_logits)

    # Validation checks
    with pytest.raises(UVMConfigError):
        d1(torch.randn(2, 3, 64, 64, dtype=torch.float64, device=device))
    with pytest.raises(UVMShapeError, match="channels"):
        d1(torch.randn(2, 1, 64, 64, device=device))
    with pytest.raises(UVMShapeError, match="spatial size"):
        d1(torch.randn(2, 3, 32, 32, device=device))
    with pytest.raises(UVMShapeError, match="divisible"):
        d1(torch.randn(2, 3, 70, 64, device=device))
    with pytest.raises(UVMShapeError):
        d1(torch.randn(2, 3, 48, 64, device=device))


@pytest.mark.unit
def test_detector_config_malformed_and_unhashable_inputs() -> None:
    tiny = _tiny_detector_cfg(num_classes=3)
    with pytest.raises(UVMConfigError):
        UVMFCOSDetectorConfig(
            backbone=tiny.backbone,
            neck=tiny.neck,
            num_classes=3,
            reg_activation=123,  # type: ignore[arg-type]
        )
    with pytest.raises(UVMConfigError):
        UVMFCOSDetectorConfig(
            backbone=tiny.backbone,
            neck=tiny.neck,
            num_classes=3,
            reg_activation=["softplus"],  # type: ignore[arg-type]
        )
    with pytest.raises(UVMConfigError):
        UVMFCOSDetectorConfig(
            backbone=tiny.backbone,
            neck=tiny.neck,
            num_classes=3,
            reg_activation={"bad": 1},  # type: ignore[arg-type]
        )
    with pytest.raises(UVMConfigError):
        UVMFCOSDetectorConfig(
            backbone=tiny.backbone,
            neck=tiny.neck,
            num_classes=3,
            norm=["batchnorm"],  # type: ignore[arg-type]
        )
    with pytest.raises(UVMConfigError):
        UVMFCOSDetectorConfig(
            backbone=tiny.backbone,
            neck=tiny.neck,
            num_classes=3,
            activation=123,  # type: ignore[arg-type]
        )
    with pytest.raises(UVMConfigError):
        UVMFCOSDetectorConfig.from_preset(
            "tiny",
            num_classes=3,
            backbone_overrides="invalid",  # type: ignore[arg-type]
        )
    payload = tiny.to_dict()
    with pytest.raises(UVMConfigError):
        UVMFCOSDetectorConfig.from_dict({**payload, "unexpected_key": True})
    with pytest.raises(UVMConfigError):
        UVMFCOSDetectorConfig.from_dict({**payload, "strides": 123})
    bad_neck = dict(payload["neck"])
    bad_neck["in_channels"] = 123
    with pytest.raises(UVMConfigError):
        UVMFCOSDetectorConfig.from_dict({**payload, "neck": bad_neck})


@pytest.mark.unit
def test_positive_distances_low_precision_and_overflow_boundaries(
    device: torch.device,
) -> None:
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        softplus_model = UVMFCOSDetector(
            _tiny_detector_cfg(num_classes=3, reg_activation="softplus"),
            device=device,
            dtype=dtype,
        )
        # Promote raw and scale before multiplication: -500 * 200 = -100000 overflows fp16
        # if computed prior to FP32 promotion, yielding NaN instead of finite zero.
        raw_sp = torch.tensor(
            [[-500.0, 0.0, 1.5]], dtype=dtype, device=device, requires_grad=True
        )
        scale_sp = torch.tensor(200.0, dtype=dtype, device=device, requires_grad=True)
        dist_sp = softplus_model._positive_distances(raw_sp, scale_sp, stride=8)
        assert dist_sp.dtype == dtype
        assert torch.isfinite(dist_sp).all()
        assert torch.allclose(
            dist_sp.float(),
            torch.tensor([[0.0, math.log(2.0) * 8.0, 2400.0]], device=device),
            rtol=2e-2,
            atol=1e-2,
        )
        dist_sp.sum().backward()
        assert raw_sp.grad is not None and raw_sp.grad.dtype == dtype
        assert scale_sp.grad is not None and scale_sp.grad.dtype == dtype
        assert torch.isfinite(raw_sp.grad).all() and torch.isfinite(scale_sp.grad).all()
        # Smooth softplus preserves exact 0.5 derivative at raw=0.0.
        assert math.isclose(float(raw_sp.grad[0, 1].item()), 800.0, rel_tol=2e-2)

        exp_model = UVMFCOSDetector(
            _tiny_detector_cfg(num_classes=3, reg_activation="exp"),
            device=device,
            dtype=dtype,
        )
        raw_exp_neg = torch.tensor(
            [[-500.0, 0.0, -0.03125]], dtype=dtype, device=device, requires_grad=True
        )
        scale_exp_big = torch.tensor(200.0, dtype=dtype, device=device, requires_grad=True)
        dist_exp_neg = exp_model._positive_distances(raw_exp_neg, scale_exp_big, stride=8)
        assert dist_exp_neg.dtype == dtype and torch.isfinite(dist_exp_neg).all()
        assert math.isclose(float(dist_exp_neg[0, 0].item()), 0.0, abs_tol=1e-6)
        assert math.isclose(float(dist_exp_neg[0, 1].item()), 8.0, rel_tol=1e-2)
        dist_exp_neg.sum().backward()
        assert raw_exp_neg.grad is not None and torch.isfinite(raw_exp_neg.grad).all()
        assert scale_exp_big.grad is not None and torch.isfinite(scale_exp_big.grad).all()

        raw_exp_pos = torch.tensor(
            [[3.0]], dtype=dtype, device=device, requires_grad=True
        )
        scale_exp_pos = torch.tensor(2.0, dtype=dtype, device=device, requires_grad=True)
        dist_exp_pos = exp_model._positive_distances(raw_exp_pos, scale_exp_pos, stride=8)
        assert dist_exp_pos.dtype == dtype and torch.isfinite(dist_exp_pos).all()
        assert math.isclose(
            float(dist_exp_pos.item()), math.exp(6.0) * 8.0, rel_tol=2e-2
        )
        dist_exp_pos.sum().backward()
        assert raw_exp_pos.grad is not None and torch.isfinite(raw_exp_pos.grad).all()
        assert scale_exp_pos.grad is not None and torch.isfinite(scale_exp_pos.grad).all()

    # Unrepresentable float16 outputs must fail loudly rather than emit inf/NaN,
    # while the same values remain finite in wider dtypes.
    sp_fp16 = UVMFCOSDetector(
        _tiny_detector_cfg(num_classes=3, reg_activation="softplus"),
        device=device,
        dtype=torch.float16,
    )
    with pytest.raises(UVMNumericalError):
        sp_fp16._positive_distances(
            torch.tensor([[3000.0]], dtype=torch.float16, device=device),
            torch.tensor(1.0, dtype=torch.float16, device=device),
            stride=32,
        )
    for wider in (torch.bfloat16, torch.float32, torch.float64):
        sp_wide = UVMFCOSDetector(
            _tiny_detector_cfg(num_classes=3, reg_activation="softplus"),
            device=device,
            dtype=wider,
        )
        res = sp_wide._positive_distances(
            torch.tensor([[3000.0]], dtype=wider, device=device),
            torch.tensor(1.0, dtype=wider, device=device),
            stride=32,
        )
        assert res.dtype == wider and torch.isfinite(res).all()
        assert math.isclose(float(res.item()), 96000.0, rel_tol=2e-2)

    exp_fp16 = UVMFCOSDetector(
        _tiny_detector_cfg(num_classes=3, reg_activation="exp"),
        device=device,
        dtype=torch.float16,
    )
    with pytest.raises(UVMNumericalError):
        exp_fp16._positive_distances(
            torch.tensor([[10.0]], dtype=torch.float16, device=device),
            torch.tensor(1.0, dtype=torch.float16, device=device),
            stride=32,
        )
    exp_fp32 = UVMFCOSDetector(
        _tiny_detector_cfg(num_classes=3, reg_activation="exp"),
        device=device,
        dtype=torch.float32,
    )
    with pytest.raises(UVMNumericalError):
        exp_fp32._positive_distances(
            torch.tensor([[200.0]], dtype=torch.float32, device=device),
            torch.tensor(1.0, dtype=torch.float32, device=device),
            stride=8,
        )
    # Valid large FP32/FP64 predictions beyond 15.0 are preserved without arbitrary clipping.
    for high_dtype in (torch.float32, torch.float64):
        exp_high = UVMFCOSDetector(
            _tiny_detector_cfg(num_classes=3, reg_activation="exp"),
            device=device,
            dtype=high_dtype,
        )
        raw_high = torch.tensor([[16.0]], dtype=high_dtype, device=device, requires_grad=True)
        scale_high = torch.tensor(1.0, dtype=high_dtype, device=device, requires_grad=True)
        out_high = exp_high._positive_distances(raw_high, scale_high, stride=8)
        assert math.isclose(float(out_high.item()), math.exp(16.0) * 8.0, rel_tol=1e-6)
        out_high.sum().backward()
        assert raw_high.grad is not None
        assert math.isclose(
            float(raw_high.grad.item()), math.exp(16.0) * 8.0, rel_tol=1e-6
        )


@pytest.mark.unit
def test_detector_output_level_and_row_major_point_alignment(
    device: torch.device,
) -> None:
    cfg = _tiny_detector_cfg(num_classes=3)
    model = UVMFCOSDetector(cfg, device=device)
    model.eval()

    x = torch.randn(2, 3, 64, 96, device=device)
    with torch.no_grad():
        out = model(x)
        backbone_feats = model.backbone(x)
        neck_feats = model.neck(backbone_feats)

        assert out.feature_shapes == ((8, 12), (4, 6), (2, 3))
        assert out.strides == (8, 16, 32)
        grid_points, grid_strides = generate_grid_points(
            out.feature_shapes, out.strides, device=device
        )
        assert grid_points.shape == (126, 2)
        assert torch.equal(
            grid_strides[:96], torch.full((96,), 8, dtype=torch.int64, device=device)
        )
        assert torch.equal(
            grid_strides[96:120], torch.full((24,), 16, dtype=torch.int64, device=device)
        )
        assert torch.equal(
            grid_strides[120:126], torch.full((6,), 32, dtype=torch.int64, device=device)
        )

        offset = 0
        for lvl_idx, (feat_name, stride) in enumerate(
            zip(("P3", "P4", "P5"), DETECTOR_STRIDES, strict=True)
        ):
            feat = neck_feats[feat_name]
            h, w = int(feat.shape[2]), int(feat.shape[3])
            assert (h, w) == out.feature_shapes[lvl_idx]
            cls_map = model.cls_logits_head(model.cls_tower(feat))
            reg_feat = model.reg_tower(feat)
            reg_map = model.reg_offsets_head(reg_feat)
            ctr_map = model.ctr_logits_head(reg_feat)

            n_pts = h * w
            cls_lvl = cls_map.permute(0, 2, 3, 1).reshape(2, n_pts, 3)
            reg_raw = reg_map.permute(0, 2, 3, 1).reshape(2, n_pts, 4)
            reg_lvl = model._positive_distances(
                reg_raw, model.level_scales.data[lvl_idx], stride
            )
            ctr_lvl = ctr_map.permute(0, 2, 3, 1).reshape(2, n_pts)

            assert torch.equal(out.cls_logits[:, offset : offset + n_pts, :], cls_lvl)
            assert torch.equal(out.reg_preds[:, offset : offset + n_pts, :], reg_lvl)
            assert torch.equal(out.ctr_logits[:, offset : offset + n_pts], ctr_lvl)
            if feat_name == "P3":
                # Row-major index y * W + x at (y=3, x=7) matches stride-8 point (60, 28).
                pt_idx = 3 * w + 7
                assert torch.equal(
                    grid_points[offset + pt_idx],
                    torch.tensor([60.0, 28.0], dtype=grid_points.dtype, device=device),
                )
                assert torch.equal(out.cls_logits[:, offset + pt_idx, :], cls_map[:, :, 3, 7])
                assert torch.equal(out.ctr_logits[:, offset + pt_idx], ctr_map[:, 0, 3, 7])
            offset += n_pts


@pytest.mark.unit
def test_fcos_detection_output_rejects_malformed_tensors(device: torch.device) -> None:
    shapes = ((8, 12), (4, 6), (2, 3))
    n_pts = 126
    cls_ok = torch.zeros((2, n_pts, 3), dtype=torch.float32, device=device)
    reg_ok = torch.ones((2, n_pts, 4), dtype=torch.float32, device=device)
    ctr_ok = torch.zeros((2, n_pts), dtype=torch.float32, device=device)

    valid = FCOSDetectionOutput(
        cls_logits=cls_ok,
        reg_preds=reg_ok,
        ctr_logits=ctr_ok,
        feature_shapes=shapes,
        strides=DETECTOR_STRIDES,
    )
    assert valid.cls_logits.shape[1] == n_pts

    with pytest.raises(UVMShapeError):
        FCOSDetectionOutput(
            cls_ok,
            reg_ok,
            ctr_ok,
            feature_shapes=((8, 12), (4, 6)),  # type: ignore[arg-type]
            strides=DETECTOR_STRIDES,
        )
    with pytest.raises(UVMShapeError):
        FCOSDetectionOutput(
            cls_ok,
            reg_ok,
            ctr_ok,
            feature_shapes=((8, 12), (4, 6), (0, 3)),
            strides=DETECTOR_STRIDES,
        )
    with pytest.raises(UVMConfigError):
        FCOSDetectionOutput(cls_ok, reg_ok, ctr_ok, feature_shapes=shapes, strides=(8, 16, 64))
    with pytest.raises(UVMShapeError):
        FCOSDetectionOutput(
            cls_ok[:, :-1, :], reg_ok, ctr_ok, feature_shapes=shapes, strides=DETECTOR_STRIDES
        )
    with pytest.raises(UVMShapeError):
        FCOSDetectionOutput(
            cls_ok[:1, :, :], reg_ok, ctr_ok, feature_shapes=shapes, strides=DETECTOR_STRIDES
        )
    with pytest.raises(UVMShapeError):
        FCOSDetectionOutput(
            cls_ok, reg_ok[:, :, :3], ctr_ok, feature_shapes=shapes, strides=DETECTOR_STRIDES
        )
    with pytest.raises(UVMShapeError):
        FCOSDetectionOutput(
            cls_ok, reg_ok, ctr_ok.unsqueeze(-1), feature_shapes=shapes, strides=DETECTOR_STRIDES
        )
    with pytest.raises(UVMConfigError):
        FCOSDetectionOutput(
            cls_ok.to(torch.float16),
            reg_ok,
            ctr_ok,
            feature_shapes=shapes,
            strides=DETECTOR_STRIDES,
        )
    with pytest.raises(UVMConfigError):
        FCOSDetectionOutput(
            cls_ok.to(torch.int64),
            reg_ok.to(torch.int64),
            ctr_ok.to(torch.int64),
            feature_shapes=shapes,
            strides=DETECTOR_STRIDES,
        )
    with pytest.raises(UVMDeviceError):
        FCOSDetectionOutput(
            cls_ok,
            torch.ones_like(reg_ok, device="meta"),
            ctr_ok,
            feature_shapes=shapes,
            strides=DETECTOR_STRIDES,
        )

    for bad_cls in (
        cls_ok.masked_fill(torch.arange(n_pts, device=device)[None, :, None] == 0, float("nan")),
        cls_ok.masked_fill(torch.arange(n_pts, device=device)[None, :, None] == 0, float("inf")),
    ):
        with pytest.raises(UVMNumericalError):
            FCOSDetectionOutput(
                bad_cls, reg_ok, ctr_ok, feature_shapes=shapes, strides=DETECTOR_STRIDES
            )

    bad_ctr = ctr_ok.clone()
    bad_ctr[0, 0] = float("nan")
    with pytest.raises(UVMNumericalError):
        FCOSDetectionOutput(
            cls_ok, reg_ok, bad_ctr, feature_shapes=shapes, strides=DETECTOR_STRIDES
        )

    bad_reg_inf = reg_ok.clone()
    bad_reg_inf[0, 0, 0] = float("inf")
    with pytest.raises(UVMNumericalError):
        FCOSDetectionOutput(
            cls_ok, bad_reg_inf, ctr_ok, feature_shapes=shapes, strides=DETECTOR_STRIDES
        )

    bad_reg_neg = reg_ok.clone()
    bad_reg_neg[0, 0, 0] = -0.01
    with pytest.raises(UVMDataValidationError):
        FCOSDetectionOutput(
            cls_ok, bad_reg_neg, ctr_ok, feature_shapes=shapes, strides=DETECTOR_STRIDES
        )


@pytest.mark.unit
def test_build_fcos_detector_with_num_classes_only() -> None:
    model = build_fcos_detector(num_classes=5)
    assert isinstance(model, UVMFCOSDetector)
    assert isinstance(model.config, UVMFCOSDetectorConfig)
    assert model.config.num_classes == 5
    assert model.cls_logits_head.out_channels == 5

    model.eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 64, 64))
    assert out.cls_logits.shape == (1, 84, 5)
    assert out.reg_preds.shape == (1, 84, 4)
    assert out.ctr_logits.shape == (1, 84)


@pytest.mark.cuda
def test_detector_cross_device_mismatch_rejected() -> None:
    cfg = _tiny_detector_cfg(num_classes=3)
    model = build_fcos_detector(cfg, device="cuda")
    cpu_x = torch.randn(1, 3, 64, 64, device="cpu")
    with pytest.raises(UVMDeviceError):
        model(cpu_x)
