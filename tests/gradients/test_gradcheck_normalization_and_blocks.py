"""Finite-difference float64 gradient checks for Core v0.2 layers and ops."""

from __future__ import annotations

import pytest
import torch

from uvm.layers import BatchNorm2d, LayerNorm, ResidualBlock
from uvm.ops import batch_norm2d, gelu, layer_norm, leaky_relu, silu


@pytest.mark.grad
def test_batchnorm2d_gradcheck_float64() -> None:
    x = torch.randn(2, 3, 4, 4, dtype=torch.float64, requires_grad=True)
    bn = BatchNorm2d(3, eps=1e-4, dtype=torch.float64)
    assert bn.weight is not None and bn.bias is not None

    def _train_fn(inp: torch.Tensor, wt: torch.Tensor, bs: torch.Tensor) -> torch.Tensor:
        return batch_norm2d(inp, weight=wt, bias=bs, training=True, eps=1e-4)

    assert torch.autograd.gradcheck(
        _train_fn, (x, bn.weight.data, bn.bias.data), eps=1e-6, atol=1e-4
    )

    # Also check forward-backward gradient propagation through BatchNorm2d module in train mode
    bn.train(True)
    loss = bn(x).pow(2).sum()
    loss.backward()
    assert bn.weight.grad is not None and torch.all(torch.isfinite(bn.weight.grad))
    assert bn.bias.grad is not None and torch.all(torch.isfinite(bn.bias.grad))

    # Eval mode with fixed running buffers
    rm = torch.randn(3, dtype=torch.float64)
    rv = torch.rand(3, dtype=torch.float64) + 0.5
    x_eval = torch.randn(2, 3, 4, 4, dtype=torch.float64, requires_grad=True)

    def _eval_fn(inp: torch.Tensor, wt: torch.Tensor, bs: torch.Tensor) -> torch.Tensor:
        return batch_norm2d(
            inp, running_mean=rm, running_var=rv, weight=wt, bias=bs, training=False, eps=1e-4
        )

    assert torch.autograd.gradcheck(
        _eval_fn, (x_eval, bn.weight.data, bn.bias.data), eps=1e-6, atol=1e-4
    )


@pytest.mark.grad
def test_layernorm_and_activations_gradcheck_float64() -> None:
    x = torch.randn(2, 3, 4, 5, dtype=torch.float64, requires_grad=True)
    ln = LayerNorm((4, 5), eps=1e-4, dtype=torch.float64)
    assert ln.weight is not None and ln.bias is not None

    def _ln_fn(inp: torch.Tensor, wt: torch.Tensor, bs: torch.Tensor) -> torch.Tensor:
        return layer_norm(inp, (4, 5), weight=wt, bias=bs, eps=1e-4)

    assert torch.autograd.gradcheck(
        _ln_fn, (x, ln.weight.data, ln.bias.data), eps=1e-6, atol=1e-4
    )

    # Spaced away from 0 kink for leaky_relu
    x_act = torch.tensor([-1.5, -0.4, 0.3, 1.2], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: leaky_relu(t, 0.2), (x_act,), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(silu, (x_act,), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(gelu, (x_act,), eps=1e-6, atol=1e-4)


@pytest.mark.grad
def test_residual_block_gradcheck_float64() -> None:
    block = ResidualBlock(
        2,
        3,
        stride=2,
        norm="batchnorm",
        activation="silu",
        dtype=torch.float64,
    )
    block.eval()  # freeze running stats during finite-difference perturbations
    x = torch.randn(2, 2, 4, 4, dtype=torch.float64, requires_grad=True)
    params = [p.data for p in block.parameters()]

    def _block_fn(inp: torch.Tensor, *weights: torch.Tensor) -> torch.Tensor:
        del weights
        return block(inp)

    assert torch.autograd.gradcheck(_block_fn, (x, *params), eps=1e-6, atol=1e-4)
