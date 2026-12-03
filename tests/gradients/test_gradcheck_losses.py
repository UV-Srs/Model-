"""Finite-difference float64 gradient checks for log_softmax and cross_entropy_loss."""

from __future__ import annotations

import pytest
import torch

from uvm.ops import cross_entropy_loss, log_softmax


@pytest.mark.grad
def test_log_softmax_gradcheck_float64() -> None:
    logits = torch.randn(3, 5, dtype=torch.float64, requires_grad=True)

    def _fn(z: torch.Tensor) -> torch.Tensor:
        return log_softmax(z, dim=1)

    assert torch.autograd.gradcheck(_fn, (logits,), eps=1e-6, atol=1e-4)


@pytest.mark.grad
def test_cross_entropy_loss_gradcheck_float64() -> None:
    logits = torch.randn(4, 5, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([0, 2, 4, 1], dtype=torch.int64)

    def _fn(z: torch.Tensor) -> torch.Tensor:
        return cross_entropy_loss(z, targets, reduction="mean")

    assert torch.autograd.gradcheck(_fn, (logits,), eps=1e-6, atol=1e-4)
