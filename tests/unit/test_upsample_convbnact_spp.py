"""Unit tests for ``upsample_nearest2d``, ``ConvBNAct``, and ``SPPContext``."""

from __future__ import annotations

import pytest
import torch

from uvm.core import UVMConfigError, UVMShapeError
from uvm.layers import (
    BatchNorm2d,
    Conv2d,
    ConvBNAct,
    MaxPool2d,
    SiLU,
    SPPContext,
    UpsampleNearest2d,
)
from uvm.ops import upsample_nearest2d


@pytest.mark.unit
def test_upsample_nearest2d_exact_values_and_rectangular_asymmetric() -> None:
    x = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=torch.float32)
    y = upsample_nearest2d(x, scale_factor=2)
    expected = torch.tensor(
        [
            [
                [
                    [1.0, 1.0, 2.0, 2.0],
                    [1.0, 1.0, 2.0, 2.0],
                    [3.0, 3.0, 4.0, 4.0],
                    [3.0, 3.0, 4.0, 4.0],
                ]
            ]
        ],
        dtype=torch.float32,
    )
    assert y.shape == (1, 1, 4, 4)
    assert torch.equal(y, expected)

    # Rectangular spatial tensor with asymmetric (scale_h, scale_w)
    rect = torch.randn(2, 3, 5, 7, dtype=torch.float32, requires_grad=True)
    layer = UpsampleNearest2d(scale_factor=(2, 3))
    out = layer(rect)
    assert out.shape == (2, 3, 10, 21)
    assert torch.equal(out[:, :, 0::2, 0::3], rect)
    assert torch.equal(out[:, :, 1::2, 2::3], rect)

    # Exact gradient sum per source element = scale_h * scale_w = 6
    out.sum().backward()
    assert rect.grad is not None
    assert torch.allclose(rect.grad, torch.full_like(rect, 6.0))


@pytest.mark.unit
def test_upsample_nearest2d_device_portability(device: torch.device) -> None:
    x = torch.randn(2, 4, 3, 5, device=device, dtype=torch.float32)
    layer = UpsampleNearest2d(scale_factor=(2, 2))
    out = layer(x)
    assert out.device == device
    assert out.shape == (2, 4, 6, 10)
    assert torch.equal(out, upsample_nearest2d(x, 2))


@pytest.mark.unit
def test_upsample_nearest2d_validation_errors() -> None:
    with pytest.raises(UVMConfigError):
        UpsampleNearest2d(scale_factor=0)
    with pytest.raises(UVMConfigError):
        UpsampleNearest2d(scale_factor=(2, -1))
    with pytest.raises(UVMConfigError):
        UpsampleNearest2d(scale_factor=True)

    with pytest.raises(UVMShapeError):
        upsample_nearest2d(torch.randn(2, 3, 4), scale_factor=2)
    with pytest.raises(UVMShapeError):
        upsample_nearest2d(torch.randn(2, 3, 0, 4), scale_factor=2)


@pytest.mark.unit
def test_conv_bn_act_children_shapes_and_bn_stats(device: torch.device) -> None:
    block = ConvBNAct(
        in_channels=8,
        out_channels=16,
        kernel_size=3,
        stride=2,
        norm="batchnorm",
        activation="silu",
        device=device,
    )
    assert isinstance(block.conv, Conv2d)
    assert isinstance(block.norm, BatchNorm2d)
    assert isinstance(block.act, SiLU)
    assert block.conv.bias is None
    assert block.conv.padding == (1, 1)

    # Exact parameters: conv(16 * 8 * 3 * 3 = 1152) + bn(16 + 16 = 32) = 1184
    assert sum(p.numel() for p in block.parameters()) == 1184
    assert block.norm.running_mean is not None
    initial_rm = block.norm.running_mean.clone()

    x = torch.randn(2, 8, 12, 16, device=device, requires_grad=True)
    block.train()
    y_train = block(x)
    assert y_train.shape == (2, 16, 6, 8)
    assert not torch.equal(block.norm.running_mean, initial_rm)

    y_train.pow(2).sum().backward()
    assert x.grad is not None and torch.all(torch.isfinite(x.grad))
    for p in block.parameters():
        assert p.grad is not None and torch.all(torch.isfinite(p.grad))

    frozen_rm = block.norm.running_mean.clone()
    block.eval()
    y_eval = block(x.detach())
    assert y_eval.shape == (2, 16, 6, 8)
    assert torch.equal(block.norm.running_mean, frozen_rm)


@pytest.mark.unit
def test_conv_bn_act_variants_and_errors() -> None:
    no_norm = ConvBNAct(4, 6, kernel_size=1, norm="none", activation="none")
    assert no_norm.norm is None
    assert no_norm.act is None
    assert no_norm.conv.bias is not None

    with pytest.raises(UVMConfigError):
        ConvBNAct(4, 6, norm="layernorm")
    with pytest.raises(UVMConfigError):
        ConvBNAct(4, 6, norm="groupnorm")
    with pytest.raises(UVMConfigError):
        ConvBNAct(4, 6, activation="swish")
    explicit_bias = ConvBNAct(4, 6, bias=True, norm="batchnorm")
    assert explicit_bias.conv.bias is not None

    with pytest.raises(UVMConfigError):
        ConvBNAct(4, 6, bias="yes")  # type: ignore[arg-type]


@pytest.mark.unit
def test_spp_context_shapes_parameters_and_validation(device: torch.device) -> None:
    spp = SPPContext(in_channels=16, out_channels=16, pool_kernel_size=5, device=device)
    assert isinstance(spp.reduce, ConvBNAct)
    assert isinstance(spp.pool, MaxPool2d)
    assert isinstance(spp.fuse, ConvBNAct)
    assert spp.mid_channels == 8
    assert spp.pool.padding == (2, 2)

    # reduce: 16*8 + 2*8 = 144; fuse: (4*8)*16 + 2*16 = 544; total = 688
    assert sum(p.numel() for p in spp.parameters()) == 688

    x = torch.randn(2, 16, 7, 11, device=device, requires_grad=True)
    y = spp(x)
    assert y.shape == (2, 16, 7, 11)
    y.sum().backward()
    assert x.grad is not None and torch.all(torch.isfinite(x.grad))

    with pytest.raises(UVMConfigError):
        SPPContext(16, pool_kernel_size=4)
    with pytest.raises(UVMConfigError):
        SPPContext(16, pool_kernel_size=1)
    with pytest.raises(UVMShapeError):
        spp(torch.randn(2, 12, 7, 11, device=device))
