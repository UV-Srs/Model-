"""Finite-difference float64 gradient checks for Backbone v0.1 ops, layers, and neck."""

from __future__ import annotations

import pytest
import torch

from uvm.architectures import UVMPANNeck, UVMPANNeckConfig
from uvm.layers import ConvBNAct, SPPContext, UpsampleNearest2d
from uvm.ops import upsample_nearest2d


@pytest.mark.grad
def test_upsample_nearest2d_gradcheck_float64() -> None:
    x = torch.randn(2, 2, 3, 4, dtype=torch.float64, requires_grad=True)
    layer = UpsampleNearest2d(scale_factor=(2, 3))

    assert torch.autograd.gradcheck(
        lambda t: upsample_nearest2d(t, scale_factor=2),
        (x,),
        eps=1e-6,
        atol=1e-5,
    )
    assert torch.autograd.gradcheck(
        layer,
        (x,),
        eps=1e-6,
        atol=1e-5,
    )


@pytest.mark.grad
def test_conv_bn_act_and_spp_context_gradcheck_float64() -> None:
    block = ConvBNAct(
        in_channels=2,
        out_channels=3,
        kernel_size=3,
        stride=1,
        norm="batchnorm",
        activation="silu",
        dtype=torch.float64,
    )
    block.eval()
    x_conv = torch.randn(2, 2, 4, 4, dtype=torch.float64, requires_grad=True)
    conv_params = [p.data for p in block.parameters()]

    def _conv_fn(inp: torch.Tensor, *_: torch.Tensor) -> torch.Tensor:
        return block(inp)

    assert torch.autograd.gradcheck(_conv_fn, (x_conv, *conv_params), eps=1e-6, atol=1e-4)

    spp = SPPContext(
        in_channels=4,
        out_channels=4,
        mid_channels=2,
        pool_kernel_size=3,
        norm="batchnorm",
        activation="silu",
        dtype=torch.float64,
    )
    spp.eval()
    x_spp = torch.randn(2, 4, 4, 5, dtype=torch.float64, requires_grad=True)
    spp_params = [p.data for p in spp.parameters()]

    def _spp_fn(inp: torch.Tensor, *_: torch.Tensor) -> torch.Tensor:
        return spp(inp)

    assert torch.autograd.gradcheck(_spp_fn, (x_spp, *spp_params), eps=1e-6, atol=1e-4)


@pytest.mark.grad
def test_pan_neck_gradcheck_float64() -> None:
    neck = UVMPANNeck(
        UVMPANNeckConfig(
            in_channels=(2, 4, 6),
            out_channels=4,
            norm="batchnorm",
            activation="silu",
        ),
        dtype=torch.float64,
    )
    neck.eval()

    c3 = torch.randn(1, 2, 4, 4, dtype=torch.float64, requires_grad=True)
    c4 = torch.randn(1, 4, 2, 2, dtype=torch.float64, requires_grad=True)
    c5 = torch.randn(1, 6, 1, 1, dtype=torch.float64, requires_grad=True)
    neck_params = [p.data for p in neck.parameters()]

    def _neck_fn(
        t3: torch.Tensor,
        t4: torch.Tensor,
        t5: torch.Tensor,
        *_: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = neck({"C3": t3, "C4": t4, "C5": t5})
        return out["P3"], out["P4"], out["P5"]

    assert torch.autograd.gradcheck(
        _neck_fn,
        (c3, c4, c5, *neck_params),
        eps=1e-6,
        atol=1e-4,
    )
