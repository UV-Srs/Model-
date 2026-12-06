"""Unit, shape, shortcut, and gradient tests for ResidualBlock and activations."""

from __future__ import annotations

import pytest
import torch

from uvm.core import UVMConfigError, UVMShapeError
from uvm.layers import GELU, BatchNorm2d, LeakyReLU, ResidualBlock, SiLU
from uvm.ops import gelu, leaky_relu, silu


@pytest.mark.unit
def test_activation_ops_and_layers_correctness() -> None:
    x = torch.tensor([-2.0, 0.0, 2.0], dtype=torch.float64)
    assert torch.allclose(leaky_relu(x, 0.2), torch.tensor([-0.4, 0.0, 2.0], dtype=torch.float64))
    assert torch.allclose(LeakyReLU(0.2)(x), torch.tensor([-0.4, 0.0, 2.0], dtype=torch.float64))
    assert torch.allclose(silu(x), x * torch.sigmoid(x), atol=1e-12)
    assert torch.allclose(SiLU()(x), x * torch.sigmoid(x), atol=1e-12)
    assert torch.allclose(gelu(x), 0.5 * x * (1.0 + torch.erf(x / (2.0**0.5))), atol=1e-12)
    assert torch.allclose(GELU()(x), gelu(x), atol=1e-12)

    with pytest.raises(UVMConfigError):
        LeakyReLU(float("nan"))


@pytest.mark.unit
def test_residual_block_identity_and_projection_paths(device: torch.device) -> None:
    # 1. Identity shortcut (same channels, stride=1)
    id_block = ResidualBlock(4, 4, stride=1, norm="batchnorm", activation="relu").to(device)
    assert id_block.has_projection is False
    x = torch.randn(3, 4, 8, 8, device=device, requires_grad=True)
    y = id_block(x)
    assert y.shape == (3, 4, 8, 8)
    loss = y.pow(2).mean()
    loss.backward()
    assert x.grad is not None and torch.all(torch.isfinite(x.grad))
    for param in id_block.parameters():
        assert param.grad is not None and torch.all(torch.isfinite(param.grad))

    # 2. Channel-changing projection shortcut (stride=1)
    ch_block = ResidualBlock(4, 8, stride=1, activation="silu").to(device)
    assert ch_block.has_projection is True
    x2 = torch.randn(2, 4, 8, 8, device=device)
    assert ch_block(x2).shape == (2, 8, 8, 8)

    # 3. Downsampling stride projection shortcut (channels same or changed)
    stride_block = ResidualBlock(8, 16, stride=2, activation="gelu").to(device)
    assert stride_block.has_projection is True
    assert stride_block(torch.randn(2, 8, 8, 8, device=device)).shape == (2, 16, 4, 4)

    asym_block = ResidualBlock(8, 8, stride=(2, 1), norm=None, activation="leaky_relu").to(device)
    assert asym_block.has_projection is True
    assert asym_block(torch.randn(2, 8, 7, 5, device=device)).shape == (2, 8, 4, 5)


@pytest.mark.unit
def test_residual_block_layernorm_and_zero_init_residual() -> None:
    block_ln = ResidualBlock(
        4,
        6,
        stride=2,
        norm="layernorm",
        norm_spatial_shape=(4, 4),
        zero_init_residual=True,
    )
    assert block_ln.norm2 is not None
    assert block_ln.norm2.weight is not None
    assert torch.all(block_ln.norm2.weight.data == 0.0)

    x = torch.randn(2, 4, 8, 8, requires_grad=True)
    y = block_ln(x)
    assert y.shape == (2, 6, 4, 4)
    y.sum().backward()
    assert x.grad is not None

    # Custom norm callable
    custom_block = ResidualBlock(4, 4, norm=lambda c: BatchNorm2d(c, eps=1e-3), activation=None)
    assert custom_block.act1 is None and custom_block.act2 is None
    assert custom_block(torch.randn(2, 4, 6, 6)).shape == (2, 4, 6, 6)


@pytest.mark.unit
def test_residual_block_validation_errors() -> None:
    with pytest.raises(UVMConfigError):
        ResidualBlock(0, 4)
    with pytest.raises(UVMConfigError):
        ResidualBlock(4, 4, norm="layernorm")  # missing norm_spatial_shape
    with pytest.raises(UVMConfigError):
        ResidualBlock(4, 4, kernel_size=2)  # even kernel without explicit padding
    with pytest.raises(UVMShapeError):
        ResidualBlock(3, 4, groups=2)

    bad_pad_block = ResidualBlock(4, 4, kernel_size=3, stride=1, padding=0)
    with pytest.raises(UVMShapeError):
        bad_pad_block(torch.randn(2, 4, 6, 6))
