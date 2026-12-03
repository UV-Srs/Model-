"""Unit, shape, and analytical verification tests for init, Linear, ReLU, Flatten, Sequential."""

from __future__ import annotations

import math

import pytest
import torch

from uvm.core import UVMConfigError, UVMParameter, UVMShapeError
from uvm.layers import Flatten, Linear, ReLU, Sequential, init


@pytest.mark.unit
def test_random_initializations_statistics_and_validation() -> None:
    p = UVMParameter(torch.empty(200, 100))
    init.zeros_(p)
    assert torch.equal(p.data, torch.zeros(200, 100))

    init.ones_(p)
    assert torch.equal(p.data, torch.ones(200, 100))

    init.uniform_(p, -0.5, 0.5)
    assert p.data.detach().min().item() >= -0.5
    assert p.data.detach().max().item() <= 0.5

    init.kaiming_normal_(p, nonlinearity="relu", mode="fan_in")
    expected_std = math.sqrt(2.0 / 100.0)
    assert abs(p.data.detach().std().item() - expected_std) < 0.03

    init.xavier_uniform_(p, gain=1.0)
    xavier_bound = math.sqrt(6.0 / (100.0 + 200.0))
    assert p.data.detach().abs().max().item() <= xavier_bound + 1e-6

    with pytest.raises(UVMConfigError):
        init.uniform_(p, 1.0, 0.0)
    with pytest.raises(UVMConfigError):
        init.normal_(p, std=-1.0)
    with pytest.raises(UVMShapeError):
        init.xavier_normal_(torch.empty(10))


@pytest.mark.unit
def test_linear_analytical_formula_and_shapes(device: torch.device) -> None:
    layer = Linear(4, 3, bias=True, device=device)
    assert not isinstance(layer, torch.nn.Linear)
    x = torch.randn(5, 4, device=device)
    out = layer(x)
    assert out.shape == (5, 3)

    assert layer.bias is not None
    expected = x @ layer.weight.data.t() + layer.bias.data
    assert torch.allclose(out, expected, atol=1e-6, rtol=1e-6)

    # Multi-dimensional batch input (N, T, C)
    x_3d = torch.randn(2, 6, 4, device=device)
    out_3d = layer(x_3d)
    assert out_3d.shape == (2, 6, 3)
    assert torch.allclose(out_3d, x_3d @ layer.weight.data.t() + layer.bias.data, atol=1e-6)

    # Bias=False
    no_bias = Linear(4, 3, bias=False, device=device)
    assert no_bias.bias is None
    assert torch.allclose(no_bias(x), x @ no_bias.weight.data.t(), atol=1e-6)

    with pytest.raises(UVMShapeError):
        layer(torch.randn(5, 99, device=device))
    with pytest.raises(UVMShapeError):
        layer(torch.randn(4, device=device))
    with pytest.raises(UVMConfigError):
        Linear(0, 3)


@pytest.mark.unit
def test_relu_flatten_and_sequential(device: torch.device) -> None:
    relu = ReLU()
    x = torch.tensor([[-2.0, 0.0, 3.5]], device=device)
    assert torch.equal(relu(x), torch.tensor([[0.0, 0.0, 3.5]], device=device))

    flat = Flatten()
    feat = torch.randn(4, 3, 5, 5, device=device)
    flat_out = flat(feat)
    assert flat_out.shape == (4, 75)

    with pytest.raises(UVMShapeError):
        flat(torch.tensor(1.0, device=device))
    with pytest.raises(UVMShapeError):
        Flatten(start_dim=2, end_dim=1)(feat)

    net = Sequential(
        Flatten(),
        Linear(75, 16, device=device),
        ReLU(),
        Linear(16, 5, device=device),
    )
    out = net(feat)
    assert out.shape == (4, 5)
    assert len(net) == 4
