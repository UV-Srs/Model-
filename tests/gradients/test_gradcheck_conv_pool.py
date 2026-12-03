"""Finite-difference float64 gradient checks for Conv2d and MaxPool2d."""

from __future__ import annotations

import pytest
import torch

from uvm.layers import Conv2d, MaxPool2d
from uvm.ops import conv2d, max_pool2d


@pytest.mark.grad
def test_conv2d_op_gradcheck_float64() -> None:
    x = torch.randn(2, 2, 5, 5, dtype=torch.float64, requires_grad=True)
    w = torch.randn(3, 2, 3, 3, dtype=torch.float64, requires_grad=True)
    b = torch.randn(3, dtype=torch.float64, requires_grad=True)

    def _fn(inp: torch.Tensor, wt: torch.Tensor, bs: torch.Tensor) -> torch.Tensor:
        return conv2d(inp, wt, bias=bs, stride=2, padding=1, dilation=1, groups=1)

    assert torch.autograd.gradcheck(_fn, (x, w, b), eps=1e-6, atol=1e-4)


@pytest.mark.grad
def test_conv2d_grouped_dilated_gradcheck_float64() -> None:
    x = torch.randn(1, 4, 6, 6, dtype=torch.float64, requires_grad=True)
    w = torch.randn(4, 2, 2, 2, dtype=torch.float64, requires_grad=True)

    def _fn(inp: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
        return conv2d(inp, wt, bias=None, stride=1, padding=1, dilation=2, groups=2)

    assert torch.autograd.gradcheck(_fn, (x, w), eps=1e-6, atol=1e-4)


@pytest.mark.grad
def test_conv2d_layer_and_max_pool2d_gradcheck_float64() -> None:
    conv = Conv2d(2, 3, kernel_size=3, padding=1, dtype=torch.float64)
    pool = MaxPool2d(kernel_size=2, stride=2)
    # Distinct spaced values prevent ties in max pooling during finite-difference perturbations
    x = torch.arange(2 * 2 * 4 * 4, dtype=torch.float64).reshape(2, 2, 4, 4) * 0.1
    x = x + 0.03 * torch.randn_like(x)
    x.requires_grad_(True)

    def _fn(inp: torch.Tensor, wt: torch.Tensor, bs: torch.Tensor) -> torch.Tensor:
        return pool(conv(inp))

    assert conv.bias is not None
    assert torch.autograd.gradcheck(_fn, (x, conv.weight.data, conv.bias.data), eps=1e-6, atol=1e-4)


@pytest.mark.grad
def test_max_pool2d_op_gradcheck_float64() -> None:
    x = torch.arange(1 * 2 * 4 * 4, dtype=torch.float64).reshape(1, 2, 4, 4) * 0.25
    x.requires_grad_(True)

    def _fn(inp: torch.Tensor) -> torch.Tensor:
        return max_pool2d(inp, kernel_size=2, stride=2, padding=0)

    assert torch.autograd.gradcheck(_fn, (x,), eps=1e-6, atol=1e-4)
