"""Unit, shape, and independent mathematical reference tests for Conv2d and MaxPool2d."""

from __future__ import annotations

import pytest
import torch

from uvm.core import UVMConfigError, UVMShapeError
from uvm.layers import Conv2d, MaxPool2d
from uvm.ops import conv2d, max_pool2d


def _naive_conv2d_reference(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride: tuple[int, int] = (1, 1),
    padding: tuple[int, int] = (0, 0),
    dilation: tuple[int, int] = (1, 1),
    groups: int = 1,
) -> torch.Tensor:
    """Independent scalar nested-loop mathematical reference for 2D cross-correlation."""
    n, c_in, h, w = x.shape
    c_out, c_in_pg, k_h, k_w = weight.shape
    s_h, s_w = stride
    p_h, p_w = padding
    d_h, d_w = dilation
    c_out_pg = c_out // groups

    h_out = (h + 2 * p_h - d_h * (k_h - 1) - 1) // s_h + 1
    w_out = (w + 2 * p_w - d_w * (k_w - 1) - 1) // s_w + 1
    out = torch.zeros((n, c_out, h_out, w_out), dtype=x.dtype, device=x.device)

    for b in range(n):
        for g in range(groups):
            for oc in range(c_out_pg):
                out_c = g * c_out_pg + oc
                b_val = float(bias[out_c].item()) if bias is not None else 0.0
                for oh in range(h_out):
                    for ow in range(w_out):
                        acc = b_val
                        for ic in range(c_in_pg):
                            in_c = g * c_in_pg + ic
                            for kh in range(k_h):
                                ih = oh * s_h - p_h + kh * d_h
                                if ih < 0 or ih >= h:
                                    continue
                                for kw in range(k_w):
                                    iw = ow * s_w - p_w + kw * d_w
                                    if iw < 0 or iw >= w:
                                        continue
                                    acc += float(x[b, in_c, ih, iw].item()) * float(
                                        weight[out_c, ic, kh, kw].item()
                                    )
                        out[b, out_c, oh, ow] = acc
    return out


def _naive_max_pool2d_reference(
    x: torch.Tensor,
    kernel_size: tuple[int, int],
    stride: tuple[int, int],
    padding: tuple[int, int],
) -> torch.Tensor:
    """Independent scalar nested-loop reference for 2D max pooling."""
    n, c, h, w = x.shape
    k_h, k_w = kernel_size
    s_h, s_w = stride
    p_h, p_w = padding
    h_out = (h + 2 * p_h - k_h) // s_h + 1
    w_out = (w + 2 * p_w - k_w) // s_w + 1
    out = torch.empty((n, c, h_out, w_out), dtype=x.dtype, device=x.device)

    for b in range(n):
        for ch in range(c):
            for oh in range(h_out):
                for ow in range(w_out):
                    best = float("-inf")
                    for kh in range(k_h):
                        ih = oh * s_h - p_h + kh
                        if ih < 0 or ih >= h:
                            continue
                        for kw in range(k_w):
                            iw = ow * s_w - p_w + kw
                            if iw < 0 or iw >= w:
                                continue
                            val = float(x[b, ch, ih, iw].item())
                            if val > best:
                                best = val
                    out[b, ch, oh, ow] = best
    return out


@pytest.mark.unit
@pytest.mark.parametrize(
    ("in_c", "out_c", "k", "s", "p", "d", "groups", "use_bias"),
    [
        (1, 2, (3, 3), (1, 1), (0, 0), (1, 1), 1, True),
        (3, 4, (3, 2), (2, 1), (1, 1), (1, 1), 1, False),
        (2, 3, (2, 2), (1, 2), (1, 0), (2, 1), 1, True),
        (4, 6, (3, 3), (1, 1), (1, 1), (1, 1), 2, True),
    ],
)
def test_conv2d_matches_independent_mathematical_reference(
    in_c: int,
    out_c: int,
    k: tuple[int, int],
    s: tuple[int, int],
    p: tuple[int, int],
    d: tuple[int, int],
    groups: int,
    use_bias: bool,
) -> None:
    x = torch.randn(2, in_c, 7, 6, dtype=torch.float64)
    layer = Conv2d(
        in_c,
        out_c,
        kernel_size=k,
        stride=s,
        padding=p,
        dilation=d,
        groups=groups,
        bias=use_bias,
        dtype=torch.float64,
    )
    assert not isinstance(layer, torch.nn.Conv2d)

    actual = layer(x)
    bias_t = layer.bias.data if layer.bias is not None else None
    expected = _naive_conv2d_reference(
        x,
        layer.weight.data,
        bias=bias_t,
        stride=s,
        padding=p,
        dilation=d,
        groups=groups,
    )
    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.unit
def test_conv2d_validation_and_device(device: torch.device) -> None:
    conv = Conv2d(3, 5, kernel_size=3, padding=1, device=device)
    x = torch.randn(2, 3, 8, 8, device=device)
    out = conv(x)
    assert out.shape == (2, 5, 8, 8)
    assert out.device == device

    with pytest.raises(UVMShapeError):
        conv(torch.randn(2, 4, 8, 8, device=device))
    with pytest.raises(UVMShapeError):
        conv(torch.randn(2, 3, 8, device=device))
    with pytest.raises(UVMShapeError):
        conv2d(torch.randn(1, 3, 2, 2, device=device), torch.randn(2, 3, 5, 5, device=device))
    with pytest.raises(UVMConfigError):
        Conv2d(3, 4, kernel_size=0)
    with pytest.raises(UVMShapeError):
        Conv2d(3, 4, kernel_size=3, groups=2)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("k", "s", "p"),
    [
        ((2, 2), (2, 2), (0, 0)),
        ((3, 2), (1, 2), (1, 0)),
    ],
)
def test_max_pool2d_matches_independent_reference(
    k: tuple[int, int],
    s: tuple[int, int],
    p: tuple[int, int],
) -> None:
    x = torch.randn(2, 3, 6, 7, dtype=torch.float64) - 2.0  # include negative values for pad test
    pool = MaxPool2d(kernel_size=k, stride=s, padding=p)
    actual = pool(x)
    expected = _naive_max_pool2d_reference(x, k, s, p)
    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.unit
def test_max_pool2d_validation_and_device(device: torch.device) -> None:
    pool = MaxPool2d(kernel_size=2, stride=2)
    x = torch.randn(2, 4, 8, 8, device=device)
    y = pool(x)
    assert y.shape == (2, 4, 4, 4)
    assert y.device == device

    with pytest.raises(UVMConfigError):
        MaxPool2d(kernel_size=2, padding=2)
    with pytest.raises(UVMShapeError):
        max_pool2d(torch.randn(2, 4, 1, 1, device=device), kernel_size=3)
    with pytest.raises(UVMShapeError):
        pool(torch.randn(4, 8, 8, device=device))
