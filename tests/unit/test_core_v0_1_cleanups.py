"""Regression tests for Core v0.1 architecture cleanups."""

from __future__ import annotations

import pytest
import torch

from uvm.core import (
    UVMCheckpointError,
    UVMConfigError,
    UVMModule,
    UVMNumericalError,
    assert_finite,
    parse_pair,
    set_seed,
)
from uvm.data import load_mnist_idx_dataset as data_load_mnist
from uvm.data import make_synthetic_digit_batches as data_make_synth
from uvm.data.mnist import load_mnist_idx_dataset
from uvm.data.synthetic import make_synthetic_digit_batches
from uvm.layers import Flatten, MaxPool2d
from uvm.layers.init import calculate_fan_in_and_fan_out
from uvm.layers.pooling import MaxPool2d as PoolingMaxPool2d
from uvm.layers.shape import Flatten as ShapeFlatten
from uvm.ops import assert_finite as ops_assert_finite


class _BufferModule(UVMModule):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("running_mean", torch.zeros(3))
        self.child = UVMModule()
        self.child.register_buffer("step", torch.tensor([1], dtype=torch.int64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.running_mean


@pytest.mark.unit
def test_core_validation_helpers_and_backward_compat() -> None:
    assert parse_pair(3, "kernel_size") == (3, 3)
    assert parse_pair((2, 4), "stride") == (2, 4)
    with pytest.raises(UVMConfigError):
        parse_pair(0, "stride", minimum=1)

    t = torch.tensor([1.0, 2.0])
    assert torch.equal(assert_finite(t), t)
    assert torch.equal(ops_assert_finite(t), t)
    with pytest.raises(UVMNumericalError):
        assert_finite(torch.tensor([1.0, float("nan")]), name="probe")


@pytest.mark.unit
def test_layer_and_data_module_separations() -> None:
    assert Flatten is ShapeFlatten
    assert MaxPool2d is PoolingMaxPool2d
    assert load_mnist_idx_dataset is data_load_mnist
    assert make_synthetic_digit_batches is data_make_synth
    fan_in, fan_out = calculate_fan_in_and_fan_out(torch.empty(8, 4, 3, 3))
    assert (fan_in, fan_out) == (36, 72)


@pytest.mark.unit
def test_load_state_dict_buffer_handling_and_shape_errors() -> None:
    src = _BufferModule()
    src.running_mean.copy_(torch.tensor([1.5, -2.0, 0.25]))
    src.child.step.copy_(torch.tensor([9], dtype=torch.int64))

    dst = _BufferModule()
    dst.load_state_dict(src.state_dict(), strict=True)
    assert torch.equal(dst.running_mean, torch.tensor([1.5, -2.0, 0.25]))
    assert torch.equal(dst.child.step, torch.tensor([9], dtype=torch.int64))

    bad_state = src.state_dict()
    bad_state["running_mean"] = torch.zeros(5)
    with pytest.raises(UVMCheckpointError):
        dst.load_state_dict(bad_state, strict=True)


@pytest.mark.unit
def test_set_seed_preserves_global_determinism_unless_specified() -> None:
    prev = torch.are_deterministic_algorithms_enabled()
    try:
        set_seed(11, deterministic=True)
        assert torch.are_deterministic_algorithms_enabled() is True

        # Calling set_seed without deterministic argument must preserve True
        set_seed(22)
        assert torch.are_deterministic_algorithms_enabled() is True

        set_seed(33, deterministic=False)
        assert torch.are_deterministic_algorithms_enabled() is False
    finally:
        torch.use_deterministic_algorithms(prev, warn_only=True)
