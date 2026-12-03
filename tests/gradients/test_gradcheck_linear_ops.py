"""Finite-difference float64 gradient checks for core ops and Linear/Sequential layers."""

from __future__ import annotations

import pytest
import torch

from uvm.layers import Flatten, Linear, ReLU, Sequential
from uvm.ops import flatten, linear, relu


@pytest.mark.grad
def test_linear_op_gradcheck_float64() -> None:
    x = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    w = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)
    b = torch.randn(5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(linear, (x, w, b), eps=1e-6, atol=1e-4)


@pytest.mark.grad
def test_relu_and_flatten_gradcheck_float64() -> None:
    # Avoid kink at 0 for finite-difference stability
    x = torch.tensor([[-1.2, -0.4, 0.5, 1.7]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(relu, (x,), eps=1e-6, atol=1e-4)

    img = torch.randn(2, 3, 2, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(flatten, (img,), eps=1e-6, atol=1e-4)


@pytest.mark.grad
def test_linear_and_sequential_layer_gradcheck_float64() -> None:
    net = Sequential(
        Flatten(),
        Linear(8, 5, dtype=torch.float64),
        ReLU(),
        Linear(5, 3, dtype=torch.float64),
    )
    # Shift inputs away from ReLU non-differentiable zero crossings if any arise
    x = torch.randn(2, 2, 2, 2, dtype=torch.float64, requires_grad=True) + 0.25

    def _fn(inp: torch.Tensor, *params: torch.Tensor) -> torch.Tensor:
        return net(inp)

    param_tensors = tuple(p.data for p in net.parameters())
    assert torch.autograd.gradcheck(_fn, (x, *param_tensors), eps=1e-6, atol=1e-4)
