"""Unit, precision, stability, validation, and gradient tests for Stage v0.2-A vision losses."""

from __future__ import annotations

import math

import pytest
import torch

from uvm.core import (
    UVMConfigError,
    UVMDataValidationError,
    UVMNumericalError,
    UVMShapeError,
)
from uvm.layers import BCEWithLogitsLoss, FocalLoss, GIoULoss
from uvm.ops import (
    binary_cross_entropy_with_logits,
    cross_entropy_loss,
    giou_loss,
    log_softmax,
    sigmoid_focal_loss,
)


@pytest.mark.unit
def test_bce_focal_and_giou_analytical_references(device: torch.device) -> None:
    # BCE & Focal closed form at z = ln(3) (p = 0.75, y = 1) and z = 0 (p = 0.5, y = 0)
    z = torch.tensor([math.log(3.0), 0.0], dtype=torch.float64, device=device)
    y = torch.tensor([1.0, 0.0], dtype=torch.float64, device=device)

    bce = binary_cross_entropy_with_logits(z, y, reduction="none")
    ref_bce = [-math.log(0.75), -math.log(0.5)]
    assert torch.allclose(bce.cpu(), torch.tensor(ref_bce, dtype=torch.float64), atol=1e-12)

    focal = sigmoid_focal_loss(z, y, alpha=0.25, gamma=2.0, reduction="none")
    ref_focal = [
        -0.25 * (0.25 ** 2) * math.log(0.75),
        -0.75 * (0.5 ** 2) * math.log(0.5),
    ]
    assert torch.allclose(focal.cpu(), torch.tensor(ref_focal, dtype=torch.float64), atol=1e-12)
    assert torch.allclose(FocalLoss(alpha=0.25, gamma=2.0, reduction="none")(z, y), focal)
    assert torch.allclose(BCEWithLogitsLoss(reduction="none")(z, y), bce)

    # GIoU exact rational check: [0,0,2,2] vs [1,1,3,3] -> 1 - (1/7 - 2/9) = 68/63
    pb = torch.tensor([[0.0, 0.0, 2.0, 2.0]], dtype=torch.float64, device=device)
    gb = torch.tensor([[1.0, 1.0, 3.0, 3.0]], dtype=torch.float64, device=device)
    g_out = giou_loss(pb, gb, reduction="mean")
    assert math.isclose(float(g_out.item()), 68.0 / 63.0, rel_tol=1e-7)
    assert torch.allclose(GIoULoss(reduction="mean")(pb, gb), g_out)


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_loss_precision_promotion_overflow_prevention_and_autograd(
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    expected_out_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype

    # Large reduction (> 65504 in sum) proving FP16/BF16 return FP32 without overflow
    n = 100_000
    logits = torch.full((n,), -2.0, dtype=dtype, device=device, requires_grad=True)
    targets = torch.ones((n,), dtype=dtype, device=device)

    bce_sum = binary_cross_entropy_with_logits(logits, targets, reduction="sum")
    assert bce_sum.dtype == expected_out_dtype
    assert torch.isfinite(bce_sum)
    assert float(bce_sum.item()) > 100_000.0  # > float16 max 65504
    bce_sum.backward()
    assert logits.grad is not None and logits.grad.dtype == dtype
    assert torch.isfinite(logits.grad).all()

    logits_f = torch.full((n,), -2.0, dtype=dtype, device=device, requires_grad=True)
    focal_sum = sigmoid_focal_loss(logits_f, targets, reduction="sum")
    assert focal_sum.dtype == expected_out_dtype
    assert torch.isfinite(focal_sum)
    focal_sum.backward()
    assert logits_f.grad is not None and logits_f.grad.dtype == dtype
    assert torch.isfinite(logits_f.grad).all()

    # GIoU sum with large 1024x1024 boxes across many items
    pb = torch.tensor([[0.0, 0.0, 512.0, 512.0]], dtype=dtype, device=device).repeat(70_000, 1)
    pb = pb.clone().detach().requires_grad_(True)
    gb = torch.tensor(
        [[512.0, 512.0, 1024.0, 1024.0]], dtype=dtype, device=device
    ).repeat(70_000, 1)
    g_sum = giou_loss(pb, gb, reduction="sum")
    assert g_sum.dtype == expected_out_dtype
    assert torch.isfinite(g_sum)
    assert float(g_sum.item()) > 70_000.0
    g_sum.backward()
    assert pb.grad is not None and pb.grad.dtype == dtype and torch.isfinite(pb.grad).all()


@pytest.mark.unit
def test_loss_extreme_logits_ignore_mask_and_empty_positive_contract(
    device: torch.device,
) -> None:
    # Extreme logits |z| = 80 must stay finite in all precision modes
    z_ext = torch.tensor([-80.0, 80.0], dtype=torch.float32, device=device, requires_grad=True)
    t_ext = torch.tensor([1.0, 0.0], dtype=torch.float32, device=device)
    loss_ext = sigmoid_focal_loss(z_ext, t_ext, reduction="sum", normalizer=2.0)
    assert torch.isfinite(loss_ext)
    loss_ext.backward()
    assert z_ext.grad is not None and torch.isfinite(z_ext.grad).all()

    # valid_mask excludes ignored elements from loss & gradients
    z = torch.tensor(
        [[1.0, -1.0], [2.5, -2.5]], dtype=torch.float32, device=device, requires_grad=True
    )
    y = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32, device=device)
    valid_mask = torch.tensor([[True, True], [False, False]], dtype=torch.bool, device=device)
    z_snap = z.detach().clone()

    focal_masked = sigmoid_focal_loss(
        z, y, reduction="sum", valid_mask=valid_mask, normalizer=1.0
    )
    focal_masked.backward()
    assert z.grad is not None
    assert torch.all(z.grad[1] == 0.0)
    assert not torch.all(z.grad[0] == 0.0)
    assert torch.equal(z.detach(), z_snap)

    # All-False valid_mask: returns finite graph-attached 0.0 in target precision
    for dtype in (torch.float16, torch.float64):
        expected = torch.float32 if dtype == torch.float16 else torch.float64
        z_empty_m = torch.tensor([0.5, -0.5], dtype=dtype, device=device, requires_grad=True)
        y_empty_m = torch.tensor([1.0, 0.0], dtype=dtype, device=device)
        false_mask = torch.tensor([False, False], dtype=torch.bool, device=device)
        out_m = sigmoid_focal_loss(z_empty_m, y_empty_m, reduction="mean", valid_mask=false_mask)
        assert out_m.dtype == expected and float(out_m.item()) == 0.0
        out_m.backward()
        assert z_empty_m.grad is not None and torch.all(z_empty_m.grad == 0.0)

    # Empty positive GIoU (0, 4): graph-attached finite 0.0 scalar in target dtype
    empty_p = torch.empty((0, 4), dtype=torch.float16, device=device, requires_grad=True)
    empty_g = torch.empty((0, 4), dtype=torch.float16, device=device)
    g_empty = giou_loss(empty_p, empty_g, reduction="mean")
    assert g_empty.dtype == torch.float32 and float(g_empty.item()) == 0.0
    g_empty.backward()
    assert empty_p.grad is not None and empty_p.grad.shape == (0, 4)


@pytest.mark.unit
def test_loss_validation_rejects_masked_nonfinite_bad_targets_and_bad_normalizers(
    device: torch.device,
) -> None:
    mask_ignore_second = torch.tensor([True, False], dtype=torch.bool, device=device)

    # Non-finite logits even at masked False position -> UVMNumericalError
    with pytest.raises(UVMNumericalError):
        sigmoid_focal_loss(
            torch.tensor([0.5, float("nan")], device=device),
            torch.tensor([1.0, 0.0], device=device),
            valid_mask=mask_ignore_second,
        )
    with pytest.raises(UVMNumericalError):
        binary_cross_entropy_with_logits(
            torch.tensor([0.5, float("inf")], device=device),
            torch.tensor([1.0, 0.0], device=device),
            valid_mask=mask_ignore_second,
        )

    # Non-finite or out-of-range targets even at masked False position
    with pytest.raises(UVMNumericalError):
        sigmoid_focal_loss(
            torch.tensor([0.5, 0.2], device=device),
            torch.tensor([1.0, float("inf")], device=device),
            valid_mask=mask_ignore_second,
        )
    with pytest.raises(UVMDataValidationError):
        binary_cross_entropy_with_logits(
            torch.tensor([0.5, 0.2], device=device),
            torch.tensor([1.0, 1.5], device=device),
            valid_mask=mask_ignore_second,
        )

    # Reject focal normalizer < 1.0, NaN/Inf, bool, non-scalar, or mismatched reduction
    good_z = torch.tensor([0.5, -0.5], device=device)
    good_y = torch.tensor([1.0, 0.0], device=device)
    for bad_norm in (-1.0, 0.0, 0.5, True):
        with pytest.raises(UVMConfigError):
            sigmoid_focal_loss(good_z, good_y, reduction="sum", normalizer=bad_norm)
    with pytest.raises(UVMNumericalError):
        sigmoid_focal_loss(good_z, good_y, reduction="sum", normalizer=float("nan"))
    with pytest.raises(UVMShapeError):
        sigmoid_focal_loss(
            good_z, good_y, reduction="sum", normalizer=torch.tensor([1.0], device=device)
        )
    with pytest.raises(UVMConfigError):
        sigmoid_focal_loss(good_z, good_y, reduction="mean", normalizer=1.0)


@pytest.mark.grad
def test_losses_float64_gradcheck() -> None:
    z = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[1.0, 0.0, 0.2], [0.0, 1.0, 0.8]], dtype=torch.float64)
    mask = torch.tensor([[True, True, False], [True, False, True]], dtype=torch.bool)

    assert torch.autograd.gradcheck(
        lambda t: binary_cross_entropy_with_logits(t, y, reduction="mean", valid_mask=mask),
        (z,),
        eps=1e-6,
        atol=1e-4,
    )
    assert torch.autograd.gradcheck(
        lambda t: sigmoid_focal_loss(t, y, reduction="sum", valid_mask=mask, normalizer=2.0),
        (z,),
        eps=1e-6,
        atol=1e-4,
    )

    pb = torch.tensor(
        [[0.1, 0.2, 2.5, 3.0], [1.0, 1.5, 4.0, 5.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    gb = torch.tensor([[0.0, 0.0, 2.0, 2.0], [1.5, 1.0, 3.5, 4.5]], dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda b: giou_loss(b, gb, reduction="mean"),
        (pb,),
        eps=1e-6,
        atol=1e-4,
    )

    # Small-scale GIoU loss finite-difference check without epsilon bias
    small_p = torch.tensor(
        [[0.0, 0.0, 1e-4, 1e-4], [0.5e-4, 0.5e-4, 2.5e-4, 2.5e-4]],
        dtype=torch.float64,
        requires_grad=True,
    )
    small_g = torch.tensor(
        [[0.2e-4, 0.1e-4, 1.2e-4, 1.1e-4], [0.0, 0.0, 2e-4, 2e-4]],
        dtype=torch.float64,
    )
    assert torch.autograd.gradcheck(
        lambda b: giou_loss(b, small_g, reduction="mean"),
        (small_p,),
        eps=1e-8,
        atol=1e-5,
    )


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_cross_entropy_precision_all_dtypes_and_reductions(
    dtype: torch.dtype,
    reduction: str,
    device: torch.device,
) -> None:
    expected_out_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    logits = torch.tensor(
        [[2.0, 0.0, -1.0], [0.5, 1.5, -0.5]],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    targets = torch.tensor([0, 1], dtype=torch.int64, device=device)

    loss = cross_entropy_loss(logits, targets, reduction=reduction)
    assert loss.dtype == expected_out_dtype
    assert loss.device == device

    l0 = -math.log(math.exp(2.0) / (math.exp(2.0) + math.exp(0.0) + math.exp(-1.0)))
    l1 = -math.log(math.exp(1.5) / (math.exp(0.5) + math.exp(1.5) + math.exp(-0.5)))
    ref = (
        torch.tensor([l0, l1], dtype=torch.float64)
        if reduction == "none"
        else torch.tensor(l0 + l1 if reduction == "sum" else 0.5 * (l0 + l1), dtype=torch.float64)
    )
    tol = 1e-2 if dtype in (torch.float16, torch.bfloat16) else 1e-6
    assert torch.allclose(loss.detach().double().cpu(), ref, atol=tol, rtol=tol)

    scalar = loss.sum() if reduction == "none" else loss
    scalar.backward()
    assert logits.grad is not None and logits.grad.dtype == dtype
    assert torch.isfinite(logits.grad).all()

    # Standalone log_softmax preserves its existing dtype contract
    assert log_softmax(logits.detach(), dim=1).dtype == dtype


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cross_entropy_large_sum_no_fp16_bf16_overflow(
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    # ~4.04 loss per sample * 40_000 samples > 160_000 >> float16 max (65504)
    logits = torch.tensor([-3.0, 1.0], dtype=dtype, device=device).repeat(40_000, 1)
    logits = logits.clone().detach().requires_grad_(True)
    targets = torch.zeros((40_000,), dtype=torch.int64, device=device)

    total = cross_entropy_loss(logits, targets, reduction="sum")
    assert total.dtype == torch.float32
    assert torch.isfinite(total)
    assert float(total.item()) > 150_000.0
    total.backward()
    assert logits.grad is not None and logits.grad.dtype == dtype
    assert torch.isfinite(logits.grad).all()


@pytest.mark.unit
def test_giou_loss_scale_invariant_small_and_degenerate_boxes(device: torch.device) -> None:
    tiny_identical = torch.tensor([[0.0, 0.0, 1e-4, 1e-4]], dtype=torch.float32, device=device)
    tiny_identical = tiny_identical.clone().detach().requires_grad_(True)
    tiny_target = torch.tensor([[0.0, 0.0, 1e-4, 1e-4]], dtype=torch.float32, device=device)
    tiny_snap = tiny_target.clone()

    loss_id = giou_loss(tiny_identical, tiny_target, reduction="mean")
    assert math.isclose(float(loss_id.item()), 0.0, abs_tol=1e-7)
    loss_id.backward()
    assert tiny_identical.grad is not None and torch.isfinite(tiny_identical.grad).all()
    assert torch.equal(tiny_target, tiny_snap)

    # Disjoint tiny boxes [0,0,1e-4,1e-4] vs [2e-4,2e-4,3e-4,3e-4] -> GIoU=-7/9 -> loss=16/9
    tiny_disjoint_p = torch.tensor([[0.0, 0.0, 1e-4, 1e-4]], dtype=torch.float64, device=device)
    tiny_disjoint_g = torch.tensor([[2e-4, 2e-4, 3e-4, 3e-4]], dtype=torch.float64, device=device)
    loss_disj = giou_loss(tiny_disjoint_p, tiny_disjoint_g, reduction="mean")
    assert math.isclose(float(loss_disj.item()), 16.0 / 9.0, rel_tol=1e-7)

    # Zero-area degenerate boxes remain finite without NaN gradients
    zero_p = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device, requires_grad=True
    )
    zero_g = torch.tensor([[0.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    loss_zero = giou_loss(zero_p, zero_g, reduction="mean")
    assert torch.isfinite(loss_zero) and math.isclose(float(loss_zero.item()), 1.0, rel_tol=1e-7)
    loss_zero.backward()
    assert zero_p.grad is not None and torch.all(zero_p.grad == 0.0)
