"""Unit, analytical numerical, and NaN/Inf safety tests for loss operations."""

from __future__ import annotations

import math

import pytest
import torch

from uvm.core import UVMConfigError, UVMDataValidationError, UVMNumericalError, UVMShapeError
from uvm.layers import CrossEntropyLoss
from uvm.ops import cross_entropy_loss, log_softmax


@pytest.mark.unit
def test_log_softmax_and_cross_entropy_analytical_reference(device: torch.device) -> None:
    logits = torch.tensor([[2.0, 0.0, -1.0], [0.5, 1.5, -0.5]], dtype=torch.float64, device=device)
    targets = torch.tensor([0, 1], dtype=torch.int64, device=device)

    lsm = log_softmax(logits, dim=1)
    ones = torch.ones(2, dtype=torch.float64, device=device)
    assert torch.allclose(torch.exp(lsm).sum(dim=1), ones)

    # Hand-computed sample 0: -log(e^2 / (e^2 + e^0 + e^-1))
    loss_0 = -math.log(math.exp(2.0) / (math.exp(2.0) + math.exp(0.0) + math.exp(-1.0)))
    loss_1 = -math.log(math.exp(1.5) / (math.exp(0.5) + math.exp(1.5) + math.exp(-0.5)))

    per_sample = cross_entropy_loss(logits, targets, reduction="none")
    assert torch.allclose(
        per_sample,
        torch.tensor([loss_0, loss_1], dtype=torch.float64, device=device),
        atol=1e-12,
    )

    criterion = CrossEntropyLoss(reduction="mean")
    assert torch.allclose(
        criterion(logits, targets),
        torch.tensor((loss_0 + loss_1) / 2.0, dtype=torch.float64, device=device),
        atol=1e-12,
    )
    sum_criterion = CrossEntropyLoss(reduction="sum")
    assert torch.allclose(
        sum_criterion(logits, targets),
        torch.tensor(loss_0 + loss_1, dtype=torch.float64, device=device),
        atol=1e-12,
    )


@pytest.mark.unit
def test_cross_entropy_extreme_logits_and_nan_inf_detection() -> None:
    extreme = torch.tensor([[1e4, -1e4, 0.0], [-1e4, 1e4, 0.0]], dtype=torch.float32)
    targets = torch.tensor([0, 2], dtype=torch.int64)
    loss = cross_entropy_loss(extreme, targets)
    assert torch.isfinite(loss)
    # Sample 0 matches exact max logit -> ~0 loss; sample 1 -> ~1e4 loss; mean ~ 5000.0
    assert abs(loss.item() - 5000.0) < 1e-2

    nan_logits = torch.tensor([[float("nan"), 1.0], [0.0, 1.0]])
    with pytest.raises(UVMNumericalError):
        cross_entropy_loss(nan_logits, torch.tensor([0, 1]))

    inf_logits = torch.tensor([[float("inf"), 1.0], [0.0, 1.0]])
    with pytest.raises(UVMNumericalError):
        log_softmax(inf_logits, dim=1)


@pytest.mark.unit
def test_cross_entropy_input_validation() -> None:
    logits = torch.randn(3, 4)
    with pytest.raises(UVMDataValidationError):
        cross_entropy_loss(logits, torch.tensor([0, 4, 1]))
    with pytest.raises(UVMDataValidationError):
        cross_entropy_loss(logits, torch.tensor([-1, 0, 1]))
    with pytest.raises(UVMShapeError):
        cross_entropy_loss(logits, torch.tensor([0, 1]))
    with pytest.raises(UVMShapeError):
        cross_entropy_loss(torch.randn(3), torch.tensor([0, 1, 2]))
    with pytest.raises(UVMConfigError):
        CrossEntropyLoss(reduction="invalid")
    with pytest.raises(UVMConfigError):
        cross_entropy_loss(logits, torch.tensor([0.0, 1.0, 2.0]))
