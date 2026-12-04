"""Dedicated CUDA verification suite for UVM Core v0.2 components."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from uvm.core import UVMModule, devices_match, get_rng_state, resolve_device, set_seed
from uvm.evaluation import evaluate_classifier
from uvm.layers import (
    BatchNorm2d,
    CrossEntropyLoss,
    Flatten,
    LayerNorm,
    Linear,
    ResidualBlock,
    Sequential,
)
from uvm.training import (
    Adam,
    CosineAnnealingLR,
    EarlyStopping,
    ModelCheckpoint,
    Trainer,
    clip_grad_norm_,
    clip_grad_value_,
    load_checkpoint,
    save_checkpoint,
)


class _CudaResidualNet(UVMModule):
    def __init__(self, *, use_layernorm: bool = False) -> None:
        super().__init__()
        self.stem = BatchNorm2d(1)
        if use_layernorm:
            self.block = ResidualBlock(
                1, 6, stride=2, norm="layernorm", norm_spatial_shape=(8, 8)
            )
        else:
            self.block = ResidualBlock(1, 6, stride=2, norm="batchnorm")
        self.head = Sequential(Flatten(), Linear(6 * 8 * 8, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stem(x)
        out = self.block(out)
        logits: torch.Tensor = self.head(out)
        return logits


@pytest.mark.cuda
def test_cuda_normalization_and_residual_blocks() -> None:
    dev = resolve_device("cuda")
    assert devices_match(dev, "cuda:0") or dev.type == "cuda"

    x = torch.randn(4, 3, 8, 8, device=dev, requires_grad=True)
    bn = BatchNorm2d(3, device=dev)
    y_bn = bn(x)
    assert devices_match(y_bn.device, dev)
    y_bn.pow(2).sum().backward()
    assert bn.weight is not None and bn.weight.grad is not None
    assert devices_match(bn.weight.grad.device, dev)

    ln = LayerNorm((3, 8, 8), device=dev)
    x_ln = torch.randn(4, 3, 8, 8, device=dev, requires_grad=True)
    y_ln = ln(x_ln)
    assert devices_match(y_ln.device, dev)
    y_ln.sum().backward()
    assert ln.weight is not None and ln.weight.grad is not None

    block = ResidualBlock(3, 6, stride=2, norm="batchnorm", device=dev)
    y_res = block(x_ln)
    assert y_res.shape == (4, 6, 4, 4)
    assert devices_match(y_res.device, dev)
    y_res.mean().backward()
    for p in block.parameters():
        assert p.grad is not None and devices_match(p.grad.device, dev)


@pytest.mark.cuda
def test_cuda_grad_clipping_trainer_scheduler_and_checkpoint_reload(tmp_path: Path) -> None:
    set_seed(123, deterministic=True)
    dev = resolve_device("cuda")

    templates = torch.zeros((4, 1, 16, 16), dtype=torch.float32)
    templates[0, 0, 2:6, 2:6] = 1.0
    templates[1, 0, 2:6, 10:14] = 1.0
    templates[2, 0, 10:14, 2:6] = 1.0
    templates[3, 0, 10:14, 10:14] = 1.0
    labels = torch.arange(4, dtype=torch.int64).repeat_interleave(8)
    images = templates[labels] + 0.1 * torch.randn(32, 1, 16, 16)
    batches = [(images[i : i + 16].to(dev), labels[i : i + 16].to(dev)) for i in range(0, 32, 16)]

    # Verify gradient clipping directly on CUDA tensors
    model = _CudaResidualNet(use_layernorm=False).to(dev)
    out = model(batches[0][0])
    out.pow(2).sum().backward()
    norm_stats = clip_grad_norm_(model.parameters(), max_norm=0.5)
    assert norm_stats.clipped_norm <= 0.5 + 1e-5
    val_stats = clip_grad_value_(model.parameters(), clip_value=0.1)
    assert val_stats.max_abs_after <= 0.1 + 1e-6
    model.zero_grad()

    criterion = CrossEntropyLoss()
    opt = Adam(model.parameters(), lr=0.02)
    sched = CosineAnnealingLR(opt, T_max=4, eta_min=0.002)
    ckpt_cb = ModelCheckpoint(
        tmp_path / "cuda_best.pt",
        model_id="cuda_v0_2_test",
        task="classification",
        architecture_name="CudaResidualNet",
        architecture_config={"use_layernorm": False},
        monitor="val_loss",
        save_best_only=True,
        save_rng_state=True,
    )
    es = EarlyStopping(monitor="val_loss", patience=10)
    trainer = Trainer(
        model,
        criterion,
        opt,
        device="cuda",
        scheduler=sched,
        grad_clip_max_norm=2.0,
        callbacks=[ckpt_cb, es],
    )
    hist = trainer.fit(batches, epochs=4, val_loader=batches)
    assert len(hist) == 4
    assert hist[-1].train_loss < hist[0].train_loss
    assert (tmp_path / "cuda_best.pt").is_file()

    # Exact eval reproduction after checkpoint save/reload on CUDA
    eval_before = evaluate_classifier(model, criterion, batches, device="cuda")
    probe = batches[0][0]
    model.eval()
    with torch.no_grad():
        logits_before = model(probe)

    ckpt_path = tmp_path / "cuda_final.pt"
    save_checkpoint(
        ckpt_path,
        model,
        model_id="cuda_v0_2_final",
        task="classification",
        architecture_name="CudaResidualNet",
        architecture_config={"use_layernorm": False},
        optimizer=opt,
        scheduler=sched,
        epoch=4,
        history=hist,
        rng_state=get_rng_state(),
    )

    reloaded = _CudaResidualNet(use_layernorm=False)
    reloaded_opt = Adam(reloaded.parameters(), lr=0.02)
    reloaded_sched = CosineAnnealingLR(reloaded_opt, T_max=4, eta_min=0.002)
    load_checkpoint(
        ckpt_path,
        reloaded,
        optimizer=reloaded_opt,
        scheduler=reloaded_sched,
        expected_architecture_config={"use_layernorm": False},
        device="cuda",
        restore_rng=True,
    )
    reloaded.eval()
    with torch.no_grad():
        logits_after = reloaded(probe)
    assert torch.allclose(logits_before, logits_after, atol=1e-6, rtol=1e-6)
    eval_after = evaluate_classifier(reloaded, criterion, batches, device="cuda")
    assert eval_after.loss == pytest.approx(eval_before.loss, abs=1e-6)
    assert eval_after.accuracy == pytest.approx(eval_before.accuracy)

    # Cross-device checks:
    # A. CUDA-saved checkpoint loaded onto CPU cleanly with restore_rng=False
    cpu_reloaded = _CudaResidualNet(use_layernorm=False)
    load_checkpoint(
        ckpt_path,
        cpu_reloaded,
        expected_architecture_config={"use_layernorm": False},
        device="cpu",
        restore_rng=False,
    )
    cpu_reloaded.eval()
    with torch.no_grad():
        cpu_logits = cpu_reloaded(probe.cpu())
    assert torch.allclose(logits_before.cpu(), cpu_logits, atol=1e-5, rtol=1e-5)

    # B. Pure CPU checkpoint -> CUDA load (both restore_rng=False and restore_rng=True)
    cpu_net = _CudaResidualNet(use_layernorm=False).to("cpu")
    cpu_opt = Adam(cpu_net.parameters(), lr=0.02)
    set_seed(77)
    cpu_only_rng = dict(get_rng_state())
    cpu_only_rng["torch_cuda_rng_state_all"] = []
    cpu_ckpt = tmp_path / "cpu_to_cuda.pt"
    save_checkpoint(
        cpu_ckpt,
        cpu_net,
        model_id="cpu_to_cuda_test",
        task="classification",
        architecture_name="CudaResidualNet",
        architecture_config={"use_layernorm": False},
        optimizer=cpu_opt,
        rng_state=cpu_only_rng,
    )
    cuda_from_cpu = _CudaResidualNet(use_layernorm=False)
    cuda_opt = Adam(cuda_from_cpu.parameters(), lr=0.1)
    loaded_from_cpu = load_checkpoint(
        cpu_ckpt,
        cuda_from_cpu,
        optimizer=cuda_opt,
        expected_architecture_config={"use_layernorm": False},
        device="cuda",
        restore_rng=True,
    )
    assert loaded_from_cpu["rng_restore_status"] == {
        "python": True,
        "numpy": True,
        "torch_cpu": True,
        "torch_cuda": False,
    }
    assert cuda_opt.get_lr() == pytest.approx(0.02)
