"""Unit tests for TrainingHistory, Callback lifecycle, and reproducibility utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from uvm.core import (
    UVMCheckpointError,
    UVMConfigError,
    UVMDeviceError,
    UVMNumericalError,
    capture_reproducibility_metadata,
    compute_experiment_config_hash,
    create_generator,
    deterministic_shuffle_indices,
    get_rng_state,
    normalize_experiment_config,
    set_rng_state,
    set_seed,
)
from uvm.layers import Linear
from uvm.training import (
    SGD,
    BatchMetrics,
    Callback,
    CallbackContext,
    CallbackList,
    EarlyStopping,
    EpochMetrics,
    LearningRateMonitor,
    ModelCheckpoint,
    ProgressLogger,
    TrainingHistory,
    load_checkpoint,
    save_checkpoint,
)


@pytest.mark.unit
def test_training_history_recording_queries_validation_and_roundtrip(tmp_path: Path) -> None:
    history = TrainingHistory(metadata={"experiment": "unit_check", "lr": 0.05})
    history.record(
        1,
        train_loss=1.2,
        train_accuracy=0.5,
        val_loss=1.0,
        val_accuracy=0.6,
        learning_rate=0.05,
        epoch_duration_seconds=0.2,
        custom_metrics={"grad_norm": 1.4},
    )
    history.record(
        2,
        train_loss=0.8,
        train_accuracy=0.75,
        val_loss=0.7,
        val_accuracy=0.8,
        learning_rate=0.025,
        epoch_duration_seconds=0.18,
        custom_metrics={"grad_norm": 0.9},
    )

    assert len(history) == 2
    assert history[0].epoch == 1
    assert history[-1].val_loss == pytest.approx(0.7)
    assert history.get_series("val_loss") == pytest.approx([1.0, 0.7])
    assert history.get_series("custom.grad_norm") == pytest.approx([1.4, 0.9])
    assert history.best_epoch(metric="val_loss", mode="min").epoch == 2
    assert history.best_epoch(metric="val_accuracy", mode="max").epoch == 2

    exported = history.to_dict()
    assert exported["num_epochs"] == 2
    assert exported["series"]["learning_rate"] == pytest.approx([0.05, 0.025])

    save_path = history.save(tmp_path / "history.json")
    reloaded = TrainingHistory.load(save_path)
    assert len(reloaded) == 2
    assert reloaded.to_dict() == exported

    # Validation checks: inconsistent schema, non-increasing epoch, NaN values
    with pytest.raises(UVMConfigError):
        history.record(
            2,
            train_loss=0.6,
            train_accuracy=0.8,
            val_loss=0.5,
            val_accuracy=0.85,
            learning_rate=0.01,
            epoch_duration_seconds=0.1,
            custom_metrics={"grad_norm": 0.5},
        )
    with pytest.raises(UVMConfigError):
        history.record(
            3,
            train_loss=0.6,
            train_accuracy=0.8,
            val_loss=None,  # missing compared to earlier epochs!
            learning_rate=0.01,
            epoch_duration_seconds=0.1,
            custom_metrics={"grad_norm": 0.5},
        )
    with pytest.raises(UVMConfigError):
        history.record(
            3,
            train_loss=0.6,
            train_accuracy=0.8,
            val_loss=0.5,
            val_accuracy=0.85,
            learning_rate=0.01,
            epoch_duration_seconds=0.1,
            custom_metrics={"other_key": 0.5},
        )
    with pytest.raises(UVMNumericalError):
        TrainingHistory().record(1, train_loss=float("nan"))

    bad_path = tmp_path / "bad.json"
    bad_path.write_text('{"format_version": 99, "epochs": []}', encoding="utf-8")
    with pytest.raises(UVMCheckpointError):
        TrainingHistory.load(bad_path)


class _RecordingCallback(Callback):
    def __init__(self, name: str, events: list[str], *, fail_on_epoch: bool = False) -> None:
        self.name = name
        self.events = events
        self.fail_on_epoch = fail_on_epoch

    def on_train_begin(self, context: CallbackContext) -> None:
        self.events.append(f"{self.name}:train_begin")

    def on_epoch_begin(self, epoch: int, context: CallbackContext) -> None:
        self.events.append(f"{self.name}:epoch_begin:{epoch}")

    def on_batch_begin(self, batch_idx: int, context: CallbackContext) -> None:
        self.events.append(f"{self.name}:batch_begin:{batch_idx}")

    def on_batch_end(
        self, batch_idx: int, batch_metrics: BatchMetrics, context: CallbackContext
    ) -> None:
        self.events.append(f"{self.name}:batch_end:{batch_idx}")

    def on_epoch_end(self, epoch: int, metrics: EpochMetrics, context: CallbackContext) -> None:
        self.events.append(f"{self.name}:epoch_end:{epoch}")
        if self.fail_on_epoch:
            raise RuntimeError("Callback intentional error")

    def on_train_end(self, context: CallbackContext) -> None:
        self.events.append(f"{self.name}:train_end")


@pytest.mark.unit
def test_callbacks_ordering_state_propagation_and_builtin_callbacks(tmp_path: Path) -> None:
    model = Linear(4, 2)
    initial_weight = model.weight.data.clone()
    opt = SGD(model.parameters(), lr=0.05)
    events: list[str] = []

    cb_list = CallbackList([_RecordingCallback("a", events), _RecordingCallback("b", events)])
    ctx = CallbackContext(model=model, optimizer=opt, device=torch.device("cpu"), total_epochs=2)
    cb_list.on_train_begin(ctx)
    cb_list.on_epoch_begin(1, ctx)
    cb_list.on_batch_begin(0, ctx)
    cb_list.on_batch_end(
        0,
        BatchMetrics(
            epoch=1,
            batch_idx=0,
            global_step=1,
            batch_size=4,
            loss=0.5,
            accuracy=0.5,
            learning_rate=0.05,
        ),
        ctx,
    )
    cb_list.on_epoch_end(
        1,
        EpochMetrics(epoch=1, train_loss=0.5, train_accuracy=0.5, val_loss=0.4),
        ctx,
    )
    cb_list.on_train_end(ctx)

    assert events == [
        "a:train_begin",
        "b:train_begin",
        "a:epoch_begin:1",
        "b:epoch_begin:1",
        "a:batch_begin:0",
        "b:batch_begin:0",
        "a:batch_end:0",
        "b:batch_end:0",
        "a:epoch_end:1",
        "b:epoch_end:1",
        "a:train_end",
        "b:train_end",
    ]
    # Callbacks never implicitly modify model weights or optimizer LR
    assert torch.equal(model.weight.data, initial_weight)
    assert opt.get_lr() == pytest.approx(0.05)

    # Exceptions must propagate cleanly without being swallowed
    failing_list = CallbackList([_RecordingCallback("err", events, fail_on_epoch=True)])
    with pytest.raises(RuntimeError, match="Callback intentional error"):
        failing_list.on_epoch_end(1, EpochMetrics(epoch=1, train_loss=0.5, train_accuracy=0.5), ctx)

    # Built-in EarlyStopping + ModelCheckpoint + LearningRateMonitor + ProgressLogger
    es = EarlyStopping(monitor="val_loss", patience=2, min_delta=0.01, mode="min")
    ckpt_cb = ModelCheckpoint(
        tmp_path / "best.pt",
        model_id="test_cb",
        task="classification",
        architecture_name="Linear",
        architecture_config={"in": 4, "out": 2},
        monitor="val_loss",
        mode="min",
        save_best_only=True,
    )
    lr_mon = LearningRateMonitor()
    logs: list[str] = []
    prog = ProgressLogger(log_fn=logs.append)

    all_cbs = CallbackList([es, ckpt_cb, lr_mon, prog])
    all_cbs.on_train_begin(ctx)
    all_cbs.on_epoch_end(
        1,
        EpochMetrics(
            epoch=1,
            train_loss=0.9,
            train_accuracy=0.6,
            val_loss=0.8,
            val_accuracy=0.6,
            learning_rate=0.05,
        ),
        ctx,
    )
    assert not ctx.stop_training
    assert (tmp_path / "best.pt").is_file()
    all_cbs.on_epoch_end(
        2,
        EpochMetrics(
            epoch=2,
            train_loss=0.85,
            train_accuracy=0.65,
            val_loss=0.81,
            val_accuracy=0.6,
            learning_rate=0.05,
        ),
        ctx,
    )
    assert not ctx.stop_training
    all_cbs.on_epoch_end(
        3,
        EpochMetrics(
            epoch=3,
            train_loss=0.83,
            train_accuracy=0.65,
            val_loss=0.82,
            val_accuracy=0.6,
            learning_rate=0.05,
        ),
        ctx,
    )
    assert ctx.stop_training is True
    assert es.stopped_epoch == 3
    assert ckpt_cb.best_epoch == 1
    assert len(lr_mon.records) == 3
    assert len(logs) == 3

    saved_cb_states: list[dict[str, Any]] = all_cbs.state_dict()
    es2 = EarlyStopping(monitor="val_loss", patience=2, min_delta=0.01, mode="min")
    es2.load_state_dict(saved_cb_states[0])
    assert es2.best_score == pytest.approx(0.8)
    assert es2.stopped_epoch == 3


@pytest.mark.unit
def test_reproducibility_rng_state_shuffle_and_metadata(tmp_path: Path) -> None:
    set_seed(123)
    snapshot = get_rng_state()
    seq1 = (
        float(torch.randn(1).item()),
        float(np.random.rand()),
        float(torch.rand(1).item()),
    )

    # Save RNG snapshot with torch.save and verify weights_only=True compatibility
    rng_file = tmp_path / "rng.pt"
    torch.save(snapshot, rng_file)
    loaded_snapshot = torch.load(rng_file, map_location="cpu", weights_only=True)
    set_rng_state(loaded_snapshot)
    seq2 = (
        float(torch.randn(1).item()),
        float(np.random.rand()),
        float(torch.rand(1).item()),
    )
    assert seq1 == seq2

    # Generator & epoch-based data shuffle do not mutate global RNG
    before_global = get_rng_state()["torch_cpu_rng_state"]
    p_a = deterministic_shuffle_indices(10, seed=77, epoch=1)
    after_global = get_rng_state()["torch_cpu_rng_state"]
    assert torch.equal(before_global, after_global)
    p_b = deterministic_shuffle_indices(10, seed=77, epoch=1)
    p_next = deterministic_shuffle_indices(10, seed=77, epoch=2)
    assert torch.equal(p_a, p_b)
    assert not torch.equal(p_a, p_next)
    assert torch.equal(
        torch.randperm(5, generator=create_generator(5)),
        torch.randperm(5, generator=create_generator(5)),
    )

    cfg = {"lr": 0.01, "layers": [16, 32], "path": Path("checkpoints/best.pt")}
    norm_cfg = normalize_experiment_config(cfg)
    assert norm_cfg["path"] == "checkpoints\\best.pt" or norm_cfg["path"] == "checkpoints/best.pt"
    meta = capture_reproducibility_metadata(seed=123, deterministic=None, device="cpu", config=cfg)
    assert meta["config_hash"] == compute_experiment_config_hash(cfg)
    assert type(meta["torch_version"]) is str
    assert len(meta["limitations"]) >= 1
    meta_file = tmp_path / "repro_meta.pt"
    torch.save(meta, meta_file)
    reloaded_meta = torch.load(meta_file, map_location="cpu", weights_only=True)
    assert reloaded_meta["config_hash"] == meta["config_hash"]

    with pytest.raises(UVMConfigError):
        normalize_experiment_config({"bad": float("nan")})
    with pytest.raises(UVMConfigError):
        deterministic_shuffle_indices(10, seed=1, generator=create_generator(1))


@pytest.mark.unit
def test_training_history_val_loss_without_val_accuracy_omits_accuracy_series() -> None:
    history = TrainingHistory()
    history.record(1, train_loss=1.0, val_loss=0.9)
    history.record(2, train_loss=0.8, val_loss=0.7)

    exported = history.to_dict()
    assert "val_loss" in exported["series"]
    assert "val_accuracy" not in exported["series"]
    assert exported["series"]["val_loss"] == pytest.approx([0.9, 0.7])
    with pytest.raises(UVMConfigError):
        history.get_series("val_accuracy")

    reconstructed = TrainingHistory.from_dict(exported)
    assert reconstructed.to_dict() == exported


@pytest.mark.unit
def test_cross_device_rng_restoration_contracts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = Linear(4, 2)
    opt = SGD(model.parameters(), lr=0.05)
    set_seed(99)
    cpu_rng = get_rng_state()
    expected_draw = float(torch.randn(1).item())

    # 1. Host checkpoint -> host (restore_rng=True): CUDA flag reflects host RNG snapshot
    host_ckpt = tmp_path / "host.pt"
    save_checkpoint(
        host_ckpt,
        model,
        model_id="host_rng",
        task="cls",
        architecture_name="Linear",
        architecture_config={"in": 4, "out": 2},
        optimizer=opt,
        rng_state=cpu_rng,
    )
    loaded_host = load_checkpoint(host_ckpt, Linear(4, 2), restore_rng=True)
    assert loaded_host["rng_restore_status"] == {
        "python": True,
        "numpy": True,
        "torch_cpu": True,
        "torch_cuda": bool(cpu_rng["torch_cuda_rng_state_all"]),
    }
    assert float(torch.randn(1).item()) == pytest.approx(expected_draw)

    # 1b. Pure CPU-only snapshot (torch_cuda_rng_state_all=[]) -> torch_cuda=False
    cpu_only_rng = dict(cpu_rng)
    cpu_only_rng["torch_cuda_rng_state_all"] = []
    cpu_ckpt = tmp_path / "cpu_only.pt"
    save_checkpoint(
        cpu_ckpt,
        model,
        model_id="cpu_only_rng",
        task="cls",
        architecture_name="Linear",
        architecture_config={"in": 4, "out": 2},
        optimizer=opt,
        rng_state=cpu_only_rng,
    )
    loaded_cpu_only = load_checkpoint(cpu_ckpt, Linear(4, 2), restore_rng=True)
    assert loaded_cpu_only["rng_restore_status"] == {
        "python": True,
        "numpy": True,
        "torch_cpu": True,
        "torch_cuda": False,
    }

    # 2. CUDA checkpoint payload loaded onto CPU-only host
    monkeypatch.setattr("uvm.core.reproducibility.is_cuda_available", lambda: False)
    cuda_rng_payload = dict(cpu_rng)
    cuda_rng_payload["torch_cuda_rng_state_all"] = [torch.tensor([1, 2, 3, 4], dtype=torch.uint8)]
    cuda_ckpt = tmp_path / "cuda_like.pt"
    save_checkpoint(
        cuda_ckpt,
        model,
        model_id="cuda_rng",
        task="cls",
        architecture_name="Linear",
        architecture_config={"in": 4, "out": 2},
        optimizer=opt,
        rng_state=cuda_rng_payload,
    )

    # Portable model + optimizer load with restore_rng=False succeeds
    reloaded_portable = Linear(4, 2)
    reloaded_opt = SGD(reloaded_portable.parameters(), lr=0.1)
    payload_no_rng = load_checkpoint(
        cuda_ckpt, reloaded_portable, optimizer=reloaded_opt, restore_rng=False
    )
    assert reloaded_opt.get_lr() == pytest.approx(0.05)
    assert "rng_restore_status" not in payload_no_rng

    # Strict default restore_rng=True fails loudly instead of silently dropping CUDA RNG
    with pytest.raises(UVMDeviceError):
        load_checkpoint(cuda_ckpt, Linear(4, 2), restore_rng=True)

    # Opt-in allow_partial_cuda_rng_restore=True restores CPU/Python/NumPy RNG transparently
    torch.randn(3)  # advance global CPU RNG first
    payload_partial = load_checkpoint(
        cuda_ckpt,
        Linear(4, 2),
        restore_rng=True,
        allow_partial_cuda_rng_restore=True,
    )
    assert payload_partial["rng_restore_status"] == {
        "python": True,
        "numpy": True,
        "torch_cpu": True,
        "torch_cuda": False,
    }
    assert float(torch.randn(1).item()) == pytest.approx(expected_draw)
