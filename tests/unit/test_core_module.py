"""Unit tests for UVMParameter, UVMModule, reproducibility, and model IDs."""

from __future__ import annotations

import pytest
import torch

from uvm.core import (
    UVMCheckpointError,
    UVMConfigError,
    UVMModule,
    UVMParameter,
    generate_model_id,
    set_seed,
)


class _DummyLeaf(UVMModule):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.weight = UVMParameter(torch.randn(out_dim, in_dim))
        self.bias = UVMParameter(torch.zeros(out_dim))
        self.register_buffer("step_count", torch.zeros(1, dtype=torch.int64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.data.t() + self.bias.data


class _DummyParent(UVMModule):
    def __init__(self) -> None:
        super().__init__()
        self.first = _DummyLeaf(4, 3)
        self.second = _DummyLeaf(3, 2)
        self.second.shared_alias = self.first.weight  # intentional shared parameter alias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.second(self.first(x))


@pytest.mark.unit
def test_uvm_parameter_not_torch_nn_parameter() -> None:
    param = UVMParameter(torch.ones(2, 3))
    assert not isinstance(param, torch.nn.Parameter)
    assert param.requires_grad is True
    assert param.shape == (2, 3)
    assert param.numel() == 6

    with pytest.raises(UVMConfigError):
        UVMParameter(torch.tensor([1, 2], dtype=torch.int64), requires_grad=True)

    frozen = UVMParameter(torch.tensor([1, 2], dtype=torch.int64), requires_grad=False)
    assert frozen.requires_grad is False


@pytest.mark.unit
def test_uvm_parameter_grad_and_zero_grad() -> None:
    param = UVMParameter(torch.tensor([2.0, -3.0]))
    loss = (param.data * param.data).sum()
    loss.backward()
    assert param.grad is not None
    assert torch.allclose(param.grad, torch.tensor([4.0, -6.0]))

    param.zero_grad(set_to_none=False)
    assert param.grad is not None
    assert torch.equal(param.grad, torch.zeros(2))

    param.zero_grad(set_to_none=True)
    assert param.grad is None


@pytest.mark.unit
def test_uvm_module_is_independent_and_rejects_torch_nn() -> None:
    mod = _DummyParent()
    assert not isinstance(mod, torch.nn.Module)

    with pytest.raises(UVMConfigError):
        mod.bad_layer = torch.nn.Linear(2, 2)  # type: ignore[assignment]

    with pytest.raises(UVMConfigError):
        mod.bad_param = torch.nn.Parameter(torch.ones(2))  # type: ignore[assignment]


@pytest.mark.unit
def test_uvm_module_hierarchy_dedup_and_modes() -> None:
    mod = _DummyParent()
    named = dict(mod.named_parameters())
    assert set(named.keys()) == {"first.weight", "first.bias", "second.weight", "second.bias"}
    # first.weight and shared_alias point to the same UVMParameter object -> deduplicated
    assert len(list(mod.parameters())) == 4
    assert mod.count_parameters() == (3 * 4 + 3) + (2 * 3 + 2)

    mod.eval()
    assert mod.training is False
    assert mod.first.training is False
    assert mod.second.training is False

    mod.train(True)
    assert mod.training is True
    assert mod.first.training is True


@pytest.mark.unit
def test_uvm_module_state_dict_roundtrip_and_strict_validation() -> None:
    src = _DummyParent()
    dst = _DummyParent()
    x = torch.randn(5, 4)

    src.eval()
    dst.eval()
    assert not torch.allclose(src(x), dst(x))

    state = src.state_dict()
    dst.load_state_dict(state, strict=True)
    assert torch.allclose(src(x), dst(x), atol=0.0, rtol=0.0)

    # Mutated state dict raises UVMCheckpointError under strict=True
    bad_missing = {k: v for k, v in state.items() if k != "second.bias"}
    with pytest.raises(UVMCheckpointError):
        dst.load_state_dict(bad_missing, strict=True)

    bad_shape = dict(state)
    bad_shape["first.weight"] = torch.zeros(99, 99)
    with pytest.raises(UVMCheckpointError):
        dst.load_state_dict(bad_shape, strict=True)


@pytest.mark.unit
def test_reproducibility_and_model_ids() -> None:
    set_seed(1234)
    a = torch.randn(3, 3)
    set_seed(1234)
    b = torch.randn(3, 3)
    assert torch.equal(a, b)

    with pytest.raises(UVMConfigError):
        set_seed(-1)
    with pytest.raises(UVMConfigError):
        set_seed(True)

    id1 = generate_model_id("cls", "mnist_cnn")
    id2 = generate_model_id("cls", "mnist_cnn")
    assert id1.startswith("uvm_cls_mnist_cnn_")
    assert id1 != id2
