"""Integration tests combining Core v0.2 blocks, norms, schedulers, clipping, history, callbacks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from uvm.core import (
    UVMModule,
    capture_reproducibility_metadata,
    deterministic_shuffle_indices,
    generate_model_id,
    get_rng_state,
    set_seed,
)
from uvm.evaluation import evaluate_classifier
from uvm.layers import (
    Conv2d,
    CrossEntropyLoss,
    Flatten,
    Linear,
    ReLU,
    ResidualBlock,
    Sequential,
)
from uvm.training import (
    CHECKPOINT_FORMAT_VERSION,
    Adam,
    CosineAnnealingLR,
    EarlyStopping,
    ExponentialLR,
    LearningRateMonitor,
    LinearLR,
    ModelCheckpoint,
    ProgressLogger,
    Trainer,
    TrainingHistory,
    load_checkpoint,
    save_checkpoint,
)


class _ResidualClassifier(UVMModule):
    """Compact residual CNN classifier combining v0.1 and Core v0.2 layers."""

    def __init__(self, *, norm: str = "batchnorm", num_classes: int = 4) -> None:
        super().__init__()
        self.stem = Sequential(
            Conv2d(1, 8, kernel_size=3, padding=1, bias=False),
            ReLU(),
        )
        if norm == "layernorm":
            self.block1 = ResidualBlock(
                8, 8, stride=1, norm="layernorm", norm_spatial_shape=(16, 16)
            )
            self.block2 = ResidualBlock(
                8, 12, stride=2, norm="layernorm", norm_spatial_shape=(8, 8)
            )
        else:
            self.block1 = ResidualBlock(8, 8, stride=1, norm="batchnorm")
            self.block2 = ResidualBlock(8, 12, stride=2, norm="batchnorm")
        self.head = Sequential(
            Flatten(),
            Linear(12 * 8 * 8, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stem(x)
        out = self.block1(out)
        out = self.block2(out)
        logits: torch.Tensor = self.head(out)
        return logits


def _make_16x16_quadrant_batches(
    *,
    samples_per_class: int = 16,
    batch_size: int = 16,
    seed: int = 101,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    set_seed(seed)
    templates = torch.zeros((4, 1, 16, 16), dtype=torch.float32)
    templates[0, 0, 2:6, 2:6] = 1.0
    templates[1, 0, 2:6, 10:14] = 1.0
    templates[2, 0, 10:14, 2:6] = 1.0
    templates[3, 0, 10:14, 10:14] = 1.0

    labels = torch.arange(4, dtype=torch.int64).repeat_interleave(samples_per_class)
    images = torch.clamp(
        templates[labels] + 0.15 * torch.randn(labels.shape[0], 1, 16, 16), 0.0, 1.0
    )
    perm = deterministic_shuffle_indices(int(labels.shape[0]), seed=seed, epoch=0)
    images = images[perm]
    labels = labels[perm]
    return [
        (images[i : i + batch_size], labels[i : i + batch_size])
        for i in range(0, labels.shape[0], batch_size)
    ]


@pytest.mark.integration
@pytest.mark.parametrize("norm_mode", ["batchnorm", "layernorm"])
def test_residual_cnn_convergence_with_v0_2_training_stack(
    tmp_path: Path,
    norm_mode: str,
) -> None:
    set_seed(7)
    train_batches = _make_16x16_quadrant_batches(samples_per_class=12, batch_size=16, seed=7)
    val_batches = _make_16x16_quadrant_batches(samples_per_class=6, batch_size=24, seed=77)
    test_batches = _make_16x16_quadrant_batches(samples_per_class=8, batch_size=32, seed=99)

    model = _ResidualClassifier(norm=norm_mode, num_classes=4)
    arch_cfg: dict[str, Any] = {"norm": norm_mode, "num_classes": 4, "input_shape": [1, 16, 16]}
    criterion = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=0.02)
    scheduler = CosineAnnealingLR(optimizer, T_max=8, eta_min=0.002)

    lr_monitor = LearningRateMonitor()
    logs: list[str] = []
    progress = ProgressLogger(log_fn=logs.append)
    ckpt_cb = ModelCheckpoint(
        tmp_path / f"best_{norm_mode}.pt",
        model_id=generate_model_id("cls", f"res_{norm_mode}"),
        task="classification",
        architecture_name="ResidualClassifier",
        architecture_config=arch_cfg,
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        save_rng_state=True,
    )

    trainer = Trainer(
        model,
        criterion,
        optimizer,
        device="cpu",
        scheduler=scheduler,
        grad_clip_max_norm=5.0,
        callbacks=[ckpt_cb, lr_monitor, progress],
    )
    history = trainer.fit(
        train_batches,
        epochs=8,
        val_loader=val_batches,
        custom_metric_fn=lambda m: {"overfit_gap": float((m.val_loss or 0.0) - m.train_loss)},
        history_metadata=capture_reproducibility_metadata(seed=7, device="cpu", config=arch_cfg),
    )

    assert isinstance(history, TrainingHistory)
    assert len(history) == 8
    assert history[-1].train_loss < history[0].train_loss
    assert len(lr_monitor.records) == 8
    assert lr_monitor.records[0]["lr"] > lr_monitor.records[-1]["lr"]
    assert len(logs) == 8
    assert (tmp_path / f"best_{norm_mode}.pt").is_file()

    test_eval = evaluate_classifier(model, criterion, test_batches, device="cpu")
    assert test_eval.accuracy >= 0.9

    # Save & reload history JSON + checkpoint
    hist_path = history.save(tmp_path / "history.json")
    assert len(TrainingHistory.load(hist_path)) == 8


@pytest.mark.integration
def test_checkpoint_v1_compat_and_mid_training_resume_exactness(tmp_path: Path) -> None:
    train_batches = _make_16x16_quadrant_batches(samples_per_class=8, batch_size=16, seed=19)
    val_batches = _make_16x16_quadrant_batches(samples_per_class=4, batch_size=16, seed=29)
    arch_cfg = {"norm": "batchnorm", "num_classes": 4}

    # Uninterrupted 6-epoch run
    set_seed(55)
    model_full = _ResidualClassifier(norm="batchnorm")
    opt_full = Adam(model_full.parameters(), lr=0.01)
    sched_full = LinearLR(opt_full, start_factor=0.5, end_factor=1.0, total_iters=6)
    trainer_full = Trainer(
        model_full,
        CrossEntropyLoss(),
        opt_full,
        device="cpu",
        scheduler=sched_full,
        grad_clip_max_norm=2.0,
    )
    hist_full = trainer_full.fit(train_batches, epochs=6, val_loader=val_batches)

    # Split run: train 3 epochs -> checkpoint -> reload into fresh instances -> resume epochs 4..6
    set_seed(55)
    model_a = _ResidualClassifier(norm="batchnorm")
    opt_a = Adam(model_a.parameters(), lr=0.01)
    sched_a = LinearLR(opt_a, start_factor=0.5, end_factor=1.0, total_iters=6)
    trainer_a = Trainer(
        model_a,
        CrossEntropyLoss(),
        opt_a,
        device="cpu",
        scheduler=sched_a,
        grad_clip_max_norm=2.0,
    )
    hist_part1 = trainer_a.fit(train_batches, epochs=3, val_loader=val_batches)

    ckpt_path = tmp_path / "mid_resume.pt"
    save_checkpoint(
        ckpt_path,
        model_a,
        model_id="resume_test",
        task="classification",
        architecture_name="ResidualClassifier",
        architecture_config=arch_cfg,
        optimizer=opt_a,
        scheduler=sched_a,
        epoch=3,
        history=hist_part1,
        rng_state=get_rng_state(),
    )

    model_b = _ResidualClassifier(norm="batchnorm")
    opt_b = Adam(model_b.parameters(), lr=0.01)
    sched_b = LinearLR(opt_b, start_factor=0.5, end_factor=1.0, total_iters=6)
    payload = load_checkpoint(
        ckpt_path,
        model_b,
        optimizer=opt_b,
        scheduler=sched_b,
        expected_architecture_config=arch_cfg,
        restore_rng=True,
    )
    assert payload["format_version"] == CHECKPOINT_FORMAT_VERSION
    restored_hist = TrainingHistory.from_dict(payload["training_history"])

    trainer_b = Trainer(
        model_b,
        CrossEntropyLoss(),
        opt_b,
        device="cpu",
        scheduler=sched_b,
        grad_clip_max_norm=2.0,
    )
    hist_resumed = trainer_b.fit(
        train_batches,
        epochs=3,
        val_loader=val_batches,
        history=restored_hist,
        start_epoch=4,
    )

    assert len(hist_resumed) == 6
    assert opt_b.get_lr() == pytest.approx(opt_full.get_lr())
    for r1, r2 in zip(hist_full, hist_resumed, strict=True):
        assert r1.train_loss == pytest.approx(r2.train_loss, abs=1e-6)
        assert r1.learning_rate == pytest.approx(r2.learning_rate, abs=1e-9)

    model_full.eval()
    model_b.eval()
    probe = val_batches[0][0]
    with torch.no_grad():
        assert torch.allclose(model_full(probe), model_b(probe), atol=1e-6, rtol=1e-6)

    # Verify simulated v1 checkpoint backward compatibility
    v1_payload = {
        "format_version": 1,
        "model_id": "legacy_v1",
        "task": "classification",
        "architecture_name": "ResidualClassifier",
        "architecture_config": arch_cfg,
        "architecture_hash": payload["architecture_hash"],
        "epoch": 1,
        "metrics": {},
        "extra_metadata": {},
        "model_state_dict": payload["model_state_dict"],
        "optimizer_state_dict": payload["optimizer_state_dict"],
    }
    v1_path = tmp_path / "legacy_v1.pt"
    torch.save(v1_payload, v1_path)
    legacy_model = _ResidualClassifier(norm="batchnorm")
    legacy_loaded = load_checkpoint(
        v1_path, legacy_model, expected_architecture_config=arch_cfg
    )
    assert legacy_loaded["format_version"] == 1


@pytest.mark.integration
def test_trainer_early_stopping_and_batch_scheduler_and_value_clip() -> None:
    batches = _make_16x16_quadrant_batches(samples_per_class=6, batch_size=12, seed=33)
    model = _ResidualClassifier(norm="batchnorm")
    opt = Adam(model.parameters(), lr=0.01)
    sched = LinearLR(opt, start_factor=0.5, end_factor=1.0, total_iters=4)
    es = EarlyStopping(monitor="val_loss", patience=1, min_delta=100.0, mode="min")
    trainer = Trainer(
        model,
        CrossEntropyLoss(),
        opt,
        device="cpu",
        scheduler=sched,
        scheduler_step_on="batch",
        grad_clip_value=0.5,
        callbacks=[es],
    )
    hist = trainer.fit(batches, epochs=5, val_loader=batches)
    # Epoch 1 sets best_score; epoch 2 fails min_delta=100 -> wait=1 >= patience=1 -> stops at 2
    assert len(hist) == 2
    assert es.stopped_epoch == 2
    assert opt.get_lr() == pytest.approx(0.01)


@pytest.mark.integration
def test_trainer_epoch_vs_batch_scheduler_lr_recording() -> None:
    batches = _make_16x16_quadrant_batches(samples_per_class=6, batch_size=12, seed=41)
    assert len(batches) == 2

    # 1. Batch-stepped: EpochMetrics.learning_rate reflects the pre-step LR entering that epoch,
    # matching BatchMetrics.learning_rate's pre-step convention and epoch-stepped telemetry.
    model_b = _ResidualClassifier(norm="batchnorm")
    opt_b = Adam(model_b.parameters(), lr=0.08)
    sched_b = ExponentialLR(opt_b, gamma=0.5)
    lr_mon_b = LearningRateMonitor(record_batches=True)
    trainer_b = Trainer(
        model_b,
        CrossEntropyLoss(),
        opt_b,
        device="cpu",
        scheduler=sched_b,
        scheduler_step_on="batch",
        callbacks=[lr_mon_b],
    )
    hist_b = trainer_b.fit(batches, epochs=2)
    batch_recs = [r["lr"] for r in lr_mon_b.records if r["boundary"] == "batch"]
    epoch_recs_b = [r["lr"] for r in lr_mon_b.records if r["boundary"] == "epoch"]
    # Batch LRs used: epoch 1 -> [0.08, 0.04], epoch 2 -> [0.02, 0.01]
    assert batch_recs == pytest.approx([0.08, 0.04, 0.02, 0.01])
    # Epoch entry LR for epochs 1 & 2: [0.08, 0.02]; post-epoch optimizer LR is 0.005
    assert [row.learning_rate for row in hist_b] == pytest.approx([0.08, 0.02])
    assert epoch_recs_b == pytest.approx([0.08, 0.02])
    assert opt_b.get_lr() == pytest.approx(0.005)

    # 2. Epoch-stepped: EpochMetrics.learning_rate preserves LR used DURING that epoch
    model_e = _ResidualClassifier(norm="batchnorm")
    opt_e = Adam(model_e.parameters(), lr=0.08)
    sched_e = ExponentialLR(opt_e, gamma=0.5)
    lr_mon_e = LearningRateMonitor(record_batches=True)
    trainer_e = Trainer(
        model_e,
        CrossEntropyLoss(),
        opt_e,
        device="cpu",
        scheduler=sched_e,
        scheduler_step_on="epoch",
        callbacks=[lr_mon_e],
    )
    hist_e = trainer_e.fit(batches, epochs=2)
    # Epoch 1 used 0.08 (then stepped to 0.04); Epoch 2 used 0.04 (then stepped to 0.02)
    assert [row.learning_rate for row in hist_e] == pytest.approx([0.08, 0.04])
    assert opt_e.get_lr() == pytest.approx(0.02)
