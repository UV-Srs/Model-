"""Unit and analytical mathematical verification tests for UVM SGD and Adam."""

from __future__ import annotations

import math

import pytest
import torch

from uvm.core import UVMCheckpointError, UVMConfigError, UVMNumericalError, UVMParameter
from uvm.training import SGD, Adam


@pytest.mark.unit
def test_sgd_analytical_updates_vanilla_and_momentum(device: torch.device) -> None:
    # Vanilla SGD with weight decay
    p = UVMParameter(torch.tensor([2.0, -4.0], dtype=torch.float64, device=device))
    opt = SGD([p], lr=0.1, weight_decay=0.05)
    assert not isinstance(opt, torch.optim.Optimizer)

    p.grad = torch.tensor([1.0, -2.0], dtype=torch.float64, device=device)
    opt.step()
    # g_eff = [1.0 + 0.05*2.0, -2.0 + 0.05*(-4.0)] = [1.1, -2.2]
    # p_1 = [2.0 - 0.1*1.1, -4.0 - 0.1*(-2.2)] = [1.89, -3.78]
    expected_p1 = torch.tensor([1.89, -3.78], dtype=torch.float64, device=device)
    assert torch.allclose(p.data, expected_p1, atol=1e-12)

    # Momentum SGD across 2 steps
    pm = UVMParameter(torch.tensor([1.0], dtype=torch.float64, device=device))
    opt_m = SGD([pm], lr=0.2, momentum=0.9)
    pm.grad = torch.tensor([0.5], dtype=torch.float64, device=device)
    opt_m.step()
    # Step 1: buf = 0.5, pm = 1.0 - 0.2 * 0.5 = 0.9
    assert torch.allclose(pm.data, torch.tensor([0.9], dtype=torch.float64, device=device))

    pm.grad = torch.tensor([1.0], dtype=torch.float64, device=device)
    opt_m.step()
    # Step 2: buf = 0.9*0.5 + 1.0 = 1.45, pm = 0.9 - 0.2 * 1.45 = 0.61
    assert torch.allclose(pm.data, torch.tensor([0.61], dtype=torch.float64, device=device))


@pytest.mark.unit
def test_adam_analytical_updates_multiple_steps(device: torch.device) -> None:
    p = UVMParameter(torch.tensor([3.0, -1.0], dtype=torch.float64, device=device))
    lr = 0.1
    b1, b2 = 0.9, 0.999
    eps = 1e-8
    opt = Adam([p], lr=lr, betas=(b1, b2), eps=eps)

    grads = [
        torch.tensor([0.4, -0.8], dtype=torch.float64, device=device),
        torch.tensor([-0.2, 0.6], dtype=torch.float64, device=device),
        torch.tensor([0.1, 0.3], dtype=torch.float64, device=device),
    ]

    ref_theta = torch.tensor([3.0, -1.0], dtype=torch.float64, device=device)
    m = torch.zeros(2, dtype=torch.float64, device=device)
    v = torch.zeros(2, dtype=torch.float64, device=device)

    for t, g in enumerate(grads, start=1):
        p.grad = g.clone()
        opt.step()

        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g * g)
        m_hat = m / (1.0 - math.pow(b1, t))
        v_hat = v / (1.0 - math.pow(b2, t))
        ref_theta = ref_theta - lr * m_hat / (torch.sqrt(v_hat) + eps)

        assert torch.allclose(p.data, ref_theta, atol=1e-12, rtol=1e-12)


@pytest.mark.unit
def test_optimizer_state_dict_nan_guard_and_validation() -> None:
    p1 = UVMParameter(torch.tensor([1.0, 2.0], dtype=torch.float64))
    p2 = UVMParameter(torch.tensor([1.0, 2.0], dtype=torch.float64))
    opt1 = Adam([p1], lr=0.05)
    opt2 = Adam([p2], lr=0.05)

    p1.grad = torch.tensor([0.5, -0.5], dtype=torch.float64)
    opt1.step()
    state = opt1.state_dict()
    with torch.no_grad():
        p2.data.copy_(p1.data)
    opt2.load_state_dict(state)

    # Next step with identical gradient must match identically
    p1.grad = torch.tensor([0.2, 0.3], dtype=torch.float64)
    p2.grad = torch.tensor([0.2, 0.3], dtype=torch.float64)
    opt1.step()
    opt2.step()
    assert torch.allclose(p1.data, p2.data, atol=1e-12)

    # NaN gradient detection
    p1.grad = torch.tensor([float("nan"), 0.1], dtype=torch.float64)
    with pytest.raises(UVMNumericalError):
        opt1.step()

    # Invalid configs and mismatched state dicts
    with pytest.raises(UVMConfigError):
        SGD([])
    with pytest.raises(UVMConfigError):
        SGD([p1], lr=-0.1)
    with pytest.raises(UVMConfigError):
        Adam([p1], betas=(1.0, 0.999))
    with pytest.raises(UVMConfigError):
        Adam([p1], eps=0.0)

    sgd = SGD([p2])
    with pytest.raises(UVMCheckpointError):
        sgd.load_state_dict(state)
