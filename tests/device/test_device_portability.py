"""Device resolution and portability tests for CPU and optional CUDA hardware."""

from __future__ import annotations

import pytest
import torch

from uvm.core import (
    UVMDeviceError,
    UVMModule,
    UVMParameter,
    ensure_same_device,
    get_device_info,
    is_cuda_available,
    resolve_device,
)


class _TinyDeviceModule(UVMModule):
    def __init__(self) -> None:
        super().__init__()
        self.weight = UVMParameter(torch.ones(2, 2))
        self.register_buffer("scale", torch.tensor([2.0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x @ self.weight.data) * self.scale


@pytest.mark.unit
def test_resolve_device_cpu_and_errors() -> None:
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(torch.device("cpu")) == torch.device("cpu")
    auto_dev = resolve_device("auto")
    assert auto_dev.type in {"cpu", "cuda"}

    with pytest.raises(UVMDeviceError):
        resolve_device("")
    with pytest.raises(UVMDeviceError):
        resolve_device("mps_invalid_xyz")

    if not is_cuda_available():
        with pytest.raises(UVMDeviceError):
            resolve_device("cuda")


@pytest.mark.unit
def test_ensure_same_device_and_info() -> None:
    t1 = torch.zeros(2)
    t2 = torch.ones(2)
    assert ensure_same_device(t1, t2) == torch.device("cpu")
    info = get_device_info("cpu")
    assert info["device"] == "cpu"
    assert "torch_version" in info


@pytest.mark.unit
def test_module_to_device_runs_on_parameterized_device(device: torch.device) -> None:
    mod = _TinyDeviceModule().to(device)
    x = torch.ones(3, 2, device=device)
    y = mod(x)
    assert y.device == device
    assert torch.allclose(y, torch.full((3, 2), 4.0, device=device))
