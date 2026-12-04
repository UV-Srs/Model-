"""Device infrastructure, GPU validation, and CPU/CUDA parity tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from uvm.architectures import UVMMnistCNN
from uvm.core import (
    UVMDeviceError,
    UVMModule,
    UVMParameter,
    devices_match,
    empty_cuda_cache,
    ensure_model_and_tensors_on_same_device,
    ensure_module_device,
    get_cuda_memory_stats,
    get_device_info,
    get_module_device,
    is_cuda_available,
    move_to_device,
    normalize_device,
    reset_cuda_peak_memory_stats,
    resolve_device,
    set_seed,
)
from uvm.data import make_synthetic_digit_batches
from uvm.evaluation import evaluate_classifier
from uvm.layers import CrossEntropyLoss, Linear
from uvm.ops import conv2d, linear, max_pool2d, relu
from uvm.training import SGD, Adam, Trainer, load_checkpoint, save_checkpoint, train_one_epoch


class _EmptyModule(UVMModule):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


@pytest.mark.unit
def test_device_fallback_and_consistency_helpers() -> None:
    if not is_cuda_available():
        with pytest.raises(UVMDeviceError):
            resolve_device("cuda")
        assert resolve_device("cuda", allow_cpu_fallback=True) == torch.device("cpu")
        with pytest.raises(UVMDeviceError):
            get_cuda_memory_stats("cpu")

    info = get_device_info("cpu")
    assert info["device"] == "cpu"
    assert "cuda_built_version" in info
    assert "cuda_device_count" in info

    empty = _EmptyModule()
    assert get_module_device(empty) is None
    assert ensure_module_device(empty, "cpu") == torch.device("cpu")

    layer = Linear(4, 3, device="cpu")
    assert get_module_device(layer) == torch.device("cpu")
    x = torch.randn(2, 4)
    assert ensure_model_and_tensors_on_same_device(layer, x) == torch.device("cpu")

    moved_container = move_to_device({"x": x, "list": [x]}, "cpu")
    assert moved_container["x"].device == torch.device("cpu")

    # No-op .to(same_device) preserves existing parameter gradient
    p = UVMParameter(torch.tensor([1.0, 2.0]))
    loss = (p.data * p.data).sum()
    loss.backward()
    assert p.grad is not None
    p.to("cpu")
    assert p.grad is not None

    # Safe no-ops on CPU-only host
    reset_cuda_peak_memory_stats("cpu")
    empty_cuda_cache()


@pytest.mark.unit
def test_device_normalization_and_explicit_indices_with_mocked_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Simulate a 2-GPU host whose active current device is GPU 1 (without altering real state)
    monkeypatch.setattr("uvm.core.device.is_cuda_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)

    assert normalize_device("cpu") == torch.device("cpu")
    assert normalize_device("cuda") == torch.device("cuda", 1)
    assert normalize_device(torch.device("cuda")) == torch.device("cuda", 1)
    assert normalize_device("cuda:0") == torch.device("cuda", 0)
    assert normalize_device("cuda:1") == torch.device("cuda", 1)

    assert resolve_device("cuda") == torch.device("cuda", 1)
    assert resolve_device("auto") == torch.device("cuda", 1)
    # Explicit cuda:0 must NOT be silently converted to current device (cuda:1)
    assert resolve_device("cuda:0") == torch.device("cuda", 0)

    assert devices_match("cuda", "cuda:1") is True
    assert devices_match("cuda", "cuda:0") is False
    assert devices_match("cpu", "cuda:0") is False

    # Simulate single-GPU default (current_device == 0): cuda and cuda:0 match identically
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert resolve_device("cuda") == torch.device("cuda", 0)
    assert resolve_device("cuda:0") == torch.device("cuda", 0)
    assert devices_match("cuda", "cuda:0") is True
    assert devices_match(torch.device("cuda"), torch.device("cuda", 0)) is True

    with pytest.raises(UVMDeviceError):
        resolve_device("cuda:1")

    # CPU model must fail validation against CUDA target
    cpu_layer = Linear(4, 3, device="cpu")
    with pytest.raises(UVMDeviceError):
        ensure_module_device(cpu_layer, "cuda")


@pytest.mark.cuda
def test_cuda_and_cuda0_equivalence_in_training_and_eval() -> None:
    dev_unindexed = resolve_device("cuda")
    dev_indexed = resolve_device(f"cuda:{torch.cuda.current_device()}")
    assert dev_unindexed == dev_indexed
    assert devices_match("cuda", f"cuda:{torch.cuda.current_device()}") is True
    assert devices_match("cpu", "cuda") is False

    model = UVMMnistCNN(in_channels=1, num_classes=10, base_channels=8, hidden_dim=32).to(
        dev_indexed
    )
    assert get_module_device(model) == dev_indexed
    assert ensure_module_device(model, "cuda") == dev_indexed
    assert ensure_module_device(model, torch.device("cuda")) == dev_indexed

    batches = make_synthetic_digit_batches(samples_per_class=3, batch_size=15, seed=7)
    x_cuda = move_to_device(batches[0][0], "cuda")
    assert ensure_model_and_tensors_on_same_device(model, x_cuda) == dev_indexed

    criterion = CrossEntropyLoss()
    opt = Adam(model.parameters(), lr=1e-3)
    # Model is on cuda:0 while requested device is "cuda"
    loss, _ = train_one_epoch(model, criterion, opt, batches, device="cuda")
    assert loss >= 0.0
    trainer = Trainer(model, criterion, opt, device="cuda")
    trainer.fit(batches, epochs=1, val_loader=batches)
    res = evaluate_classifier(model, criterion, batches, device="cuda")
    assert res.num_samples == sum(int(y.shape[0]) for _, y in batches)


@pytest.mark.cuda
def test_cuda_availability_and_device_metadata() -> None:
    assert is_cuda_available() is True
    dev = resolve_device("cuda")
    assert dev.type == "cuda"
    info = get_device_info(dev)
    assert info["cuda_available"] is True
    assert info["cuda_device_count"] >= 1
    assert info["total_memory_bytes"] > 0
    assert isinstance(info["device_name"], str)


@pytest.mark.cuda
def test_cuda_tensor_ops_execution() -> None:
    dev = resolve_device("cuda")
    x = torch.randn(2, 3, 6, 6, device=dev, requires_grad=True)
    w = torch.randn(4, 3, 3, 3, device=dev, requires_grad=True)
    b = torch.randn(4, device=dev, requires_grad=True)

    y = max_pool2d(relu(conv2d(x, w, b, padding=1)), kernel_size=2, stride=2)
    assert y.device.type == "cuda"
    assert y.shape == (2, 4, 3, 3)

    lw = torch.randn(5, 36, device=dev, requires_grad=True)
    lb = torch.randn(5, device=dev, requires_grad=True)
    out = linear(y.reshape(2, 36), lw, lb)
    out.sum().backward()
    assert x.grad is not None and x.grad.device.type == "cuda"
    assert w.grad is not None and w.grad.device.type == "cuda"
    assert lw.grad is not None and lw.grad.device.type == "cuda"


@pytest.mark.cuda
def test_cuda_model_forward_backward_optimizer_and_memory() -> None:
    set_seed(42)
    dev = resolve_device("cuda")
    reset_cuda_peak_memory_stats(dev)
    baseline_stats = get_cuda_memory_stats(dev)

    model = UVMMnistCNN(in_channels=1, num_classes=10, base_channels=8, hidden_dim=32).to(dev)
    assert get_module_device(model) == dev

    criterion = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-3)
    batches = make_synthetic_digit_batches(samples_per_class=4, batch_size=16, seed=42)
    trainer = Trainer(model, criterion, optimizer, device=dev)

    history = trainer.fit(batches, epochs=2)
    assert len(history) == 2
    assert history[-1].train_loss <= history[0].train_loss

    peak_stats = get_cuda_memory_stats(dev)
    assert peak_stats["max_allocated_bytes"] >= baseline_stats["allocated_bytes"]
    assert peak_stats["total_bytes"] > 0

    del model, optimizer, trainer, batches
    empty_cuda_cache()


@pytest.mark.cuda
def test_cpu_and_cuda_numerical_consistency() -> None:
    set_seed(123)
    cpu_model = UVMMnistCNN(in_channels=1, num_classes=10, base_channels=8, hidden_dim=32)
    cuda_model = UVMMnistCNN(in_channels=1, num_classes=10, base_channels=8, hidden_dim=32)
    cuda_model.load_state_dict(cpu_model.state_dict(), strict=True)
    cuda_model.to("cuda")

    x_cpu = torch.randn(4, 1, 28, 28)
    y_cpu = torch.tensor([0, 3, 6, 9], dtype=torch.int64)
    x_cuda = move_to_device(x_cpu, "cuda")
    y_cuda = move_to_device(y_cpu, "cuda")

    criterion = CrossEntropyLoss()
    opt_cpu = SGD(cpu_model.parameters(), lr=0.02, momentum=0.9)
    opt_cuda = SGD(cuda_model.parameters(), lr=0.02, momentum=0.9)

    cpu_logits = cpu_model(x_cpu)
    cuda_logits = cuda_model(x_cuda)
    assert torch.allclose(cpu_logits, cuda_logits.cpu(), atol=1e-4, rtol=1e-4)

    cpu_loss = criterion(cpu_logits, y_cpu)
    cuda_loss = criterion(cuda_logits, y_cuda)
    assert torch.allclose(cpu_loss, cuda_loss.cpu(), atol=1e-4, rtol=1e-4)

    cpu_loss.backward()
    cuda_loss.backward()
    for p_cpu, p_cuda in zip(cpu_model.parameters(), cuda_model.parameters(), strict=True):
        assert p_cpu.grad is not None and p_cuda.grad is not None
        assert torch.allclose(p_cpu.grad, p_cuda.grad.cpu(), atol=1e-4, rtol=1e-4)

    opt_cpu.step()
    opt_cuda.step()
    for p_cpu, p_cuda in zip(cpu_model.parameters(), cuda_model.parameters(), strict=True):
        assert torch.allclose(p_cpu.data, p_cuda.data.cpu(), atol=1e-4, rtol=1e-4)


@pytest.mark.cuda
def test_cuda_checkpoint_save_and_cross_device_reload(tmp_path: Path) -> None:
    set_seed(99)
    dev = resolve_device("cuda")
    model = UVMMnistCNN(in_channels=1, num_classes=10, base_channels=8, hidden_dim=32).to(dev)
    opt = Adam(model.parameters(), lr=1e-3)
    batches = make_synthetic_digit_batches(samples_per_class=4, batch_size=20, seed=99)
    trainer = Trainer(model, CrossEntropyLoss(), opt, device=dev)
    trainer.fit(batches, epochs=2)

    model.eval()
    probe = move_to_device(batches[0][0], dev)
    with torch.no_grad():
        cuda_preds = model(probe)

    ckpt_path = tmp_path / "cuda_ckpt.pt"
    save_checkpoint(
        ckpt_path,
        model,
        model_id="gpu_test_model",
        task="classification",
        architecture_name="UVMMnistCNN",
        architecture_config=model.architecture_config(),
        optimizer=opt,
        epoch=2,
    )

    # Reload onto CPU and verify prediction equivalence
    cpu_reloaded = UVMMnistCNN(**model.architecture_config())
    cpu_opt = Adam(cpu_reloaded.parameters(), lr=1e-3)
    load_checkpoint(
        ckpt_path,
        cpu_reloaded,
        optimizer=cpu_opt,
        expected_architecture_config=model.architecture_config(),
        device="cpu",
    )
    cpu_reloaded.eval()
    with torch.no_grad():
        cpu_preds = cpu_reloaded(batches[0][0])
    assert torch.allclose(cuda_preds.cpu(), cpu_preds, atol=1e-4, rtol=1e-4)

    # Reload onto CUDA and verify evaluation parity
    cuda_reloaded = UVMMnistCNN(**model.architecture_config())
    load_checkpoint(
        ckpt_path,
        cuda_reloaded,
        expected_architecture_config=model.architecture_config(),
        device=dev,
    )
    res_orig = evaluate_classifier(model, CrossEntropyLoss(), batches, device=dev)
    res_reload = evaluate_classifier(cuda_reloaded, CrossEntropyLoss(), batches, device=dev)
    assert res_reload.accuracy == pytest.approx(res_orig.accuracy)
    assert res_reload.loss == pytest.approx(res_orig.loss, abs=1e-5)
