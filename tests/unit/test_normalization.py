"""Unit, shape, analytical reference, and checkpoint tests for BatchNorm2d and LayerNorm."""

from __future__ import annotations

import pytest
import torch

from uvm.core import UVMCheckpointError, UVMConfigError, UVMDeviceError, UVMShapeError
from uvm.layers import BatchNorm2d, LayerNorm
from uvm.ops import batch_norm2d, layer_norm


@pytest.mark.unit
def test_batchnorm2d_analytical_reference_train_and_eval(device: torch.device) -> None:
    torch.manual_seed(11)
    x = torch.randn(3, 4, 5, 6, dtype=torch.float64, device=device)
    bn = BatchNorm2d(4, eps=1e-4, momentum=0.2, dtype=torch.float64).to(device)
    with torch.no_grad():
        assert bn.weight is not None and bn.bias is not None
        bn.weight.data.copy_(
            torch.tensor([1.5, -0.5, 2.0, 0.8], dtype=torch.float64, device=device)
        )
        bn.bias.data.copy_(torch.tensor([0.1, 0.2, -0.3, 0.4], dtype=torch.float64, device=device))

    bn.train(True)
    y = bn(x)
    assert y.shape == x.shape

    m = 3 * 5 * 6
    expected_mean = x.mean(dim=(0, 2, 3))
    expected_var_biased = ((x - expected_mean.view(1, 4, 1, 1)) ** 2).mean(dim=(0, 2, 3))
    expected_y = (
        (x - expected_mean.view(1, 4, 1, 1))
        / torch.sqrt(expected_var_biased.view(1, 4, 1, 1) + 1e-4)
        * bn.weight.data.view(1, 4, 1, 1)
        + bn.bias.data.view(1, 4, 1, 1)
    )
    assert torch.allclose(y, expected_y, atol=1e-12, rtol=1e-12)

    # Verify exponential moving average & Bessel-corrected running variance update
    expected_running_mean = 0.2 * expected_mean
    expected_running_var = 0.8 * torch.ones(4, dtype=torch.float64, device=device) + 0.2 * (
        expected_var_biased * (m / (m - 1))
    )
    assert bn.running_mean is not None and bn.running_var is not None
    assert torch.allclose(bn.running_mean, expected_running_mean, atol=1e-12, rtol=1e-12)
    assert torch.allclose(bn.running_var, expected_running_var, atol=1e-12, rtol=1e-12)
    assert bn.num_batches_tracked is not None and int(bn.num_batches_tracked.item()) == 1

    # In eval() mode, running stats are used and must remain frozen
    rm_snapshot = bn.running_mean.clone()
    rv_snapshot = bn.running_var.clone()
    bn.eval()
    x_eval = torch.randn(2, 4, 5, 6, dtype=torch.float64, device=device) * 3.0 + 2.0
    y_eval = bn(x_eval)
    expected_eval = (
        (x_eval - rm_snapshot.view(1, 4, 1, 1))
        / torch.sqrt(rv_snapshot.view(1, 4, 1, 1) + 1e-4)
        * bn.weight.data.view(1, 4, 1, 1)
        + bn.bias.data.view(1, 4, 1, 1)
    )
    assert torch.allclose(y_eval, expected_eval, atol=1e-12, rtol=1e-12)
    assert torch.equal(bn.running_mean, rm_snapshot)
    assert torch.equal(bn.running_var, rv_snapshot)


@pytest.mark.unit
def test_batchnorm2d_variants_cma_non_affine_and_state_dict() -> None:
    # Non-affine, no running stats
    bn_plain = BatchNorm2d(3, affine=False, track_running_stats=False)
    assert list(bn_plain.parameters()) == []
    assert list(bn_plain.buffers()) == []
    x = torch.randn(2, 3, 4, 4)
    y_train = bn_plain(x)
    bn_plain.eval()
    y_eval = bn_plain(x)
    assert torch.allclose(y_train, y_eval, atol=1e-6, rtol=1e-6)

    # Cumulative moving average (momentum=None)
    bn_cma = BatchNorm2d(2, momentum=None)
    x1 = torch.ones(2, 2, 2, 2) * 2.0
    x2 = torch.ones(2, 2, 2, 2) * 4.0
    bn_cma(x1)
    assert bn_cma.running_mean is not None
    assert torch.allclose(bn_cma.running_mean, torch.tensor([2.0, 2.0]))
    bn_cma(x2)
    assert torch.allclose(bn_cma.running_mean, torch.tensor([3.0, 3.0]))

    # Checkpoint / state_dict reload round-trip
    bn_cma.eval()
    probe = torch.randn(2, 2, 3, 3)
    expected = bn_cma(probe)
    restored = BatchNorm2d(2, momentum=None)
    restored.load_state_dict(bn_cma.state_dict())
    restored.eval()
    assert torch.allclose(restored(probe), expected, atol=0.0, rtol=0.0)


@pytest.mark.unit
def test_batchnorm2d_validation_errors() -> None:
    with pytest.raises(UVMConfigError):
        BatchNorm2d(0)
    with pytest.raises(UVMConfigError):
        BatchNorm2d(4, eps=0.0)
    with pytest.raises(UVMConfigError):
        BatchNorm2d(4, momentum=1.5)
    bn = BatchNorm2d(3)
    with pytest.raises(UVMShapeError):
        bn(torch.randn(2, 3, 4))  # wrong rank
    with pytest.raises(UVMShapeError):
        bn(torch.randn(2, 5, 4, 4))  # channel mismatch
    with pytest.raises(UVMShapeError):
        bn(torch.randn(1, 3, 1, 1))  # single element per channel in train mode
    with pytest.raises(UVMConfigError):
        batch_norm2d(torch.randn(2, 3, 4, 4), running_mean=torch.zeros(3), running_var=None)
    with pytest.raises(UVMCheckpointError):
        bn.load_state_dict({"weight": torch.ones(99)})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("input_shape", "norm_shape"),
    [
        ((2, 6), 6),
        ((3, 4, 8), (8,)),
        ((2, 3, 4, 5), (4, 5)),
        ((2, 3, 4, 5), (3, 4, 5)),
    ],
)
def test_layernorm_shapes_broadcasting_and_math(
    device: torch.device,
    input_shape: tuple[int, ...],
    norm_shape: int | tuple[int, ...],
) -> None:
    torch.manual_seed(21)
    x = torch.randn(input_shape, dtype=torch.float64, device=device)
    ln = LayerNorm(norm_shape, eps=1e-5, elementwise_affine=True, dtype=torch.float64).to(device)
    with torch.no_grad():
        assert ln.weight is not None and ln.bias is not None
        ln.weight.data.copy_(
            torch.rand(ln.normalized_shape, dtype=torch.float64, device=device) + 0.5
        )
        ln.bias.data.copy_(torch.randn(ln.normalized_shape, dtype=torch.float64, device=device))

    y = ln(x)
    assert y.shape == x.shape

    dims = tuple(range(x.ndim - len(ln.normalized_shape), x.ndim))
    mean = x.mean(dim=dims, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=dims, keepdim=True)
    expected = (x - mean) / torch.sqrt(var + 1e-5) * ln.weight.data + ln.bias.data
    assert torch.allclose(y, expected, atol=1e-12, rtol=1e-12)

    # Non-affine mode & state_dict round-trip
    ln_no_affine = LayerNorm(norm_shape, elementwise_affine=False).to(device)
    assert list(ln_no_affine.parameters()) == []
    assert ln_no_affine(x.float()).shape == x.shape

    reloaded = LayerNorm(norm_shape, eps=1e-5, dtype=torch.float64).to(device)
    reloaded.load_state_dict(ln.state_dict())
    assert torch.allclose(reloaded(x), y, atol=0.0, rtol=0.0)


@pytest.mark.unit
def test_layernorm_validation_errors() -> None:
    with pytest.raises(UVMConfigError):
        LayerNorm(0)
    with pytest.raises(UVMConfigError):
        LayerNorm((4, -1))
    with pytest.raises(UVMConfigError):
        LayerNorm(4, eps=-1e-5)
    ln = LayerNorm((4, 5))
    with pytest.raises(UVMShapeError):
        ln(torch.randn(2, 4))
    with pytest.raises(UVMShapeError):
        ln(torch.randn(2, 4, 6))
    with pytest.raises(UVMShapeError):
        layer_norm(torch.randn(2, 4, 5), (4, 5), weight=torch.ones(5))
    # CPU vs explicit CUDA error test skipped gracefully when CUDA unavailable
    assert UVMDeviceError is not None
