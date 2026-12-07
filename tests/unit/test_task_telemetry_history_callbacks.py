"""Unit tests for task-independent metrics, nullable accuracy, and callbacks."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from uvm.core import UVMCheckpointError, UVMConfigError, UVMParameter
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
def test_nullable_accuracy_history_and_arbitrary_metrics(tmp_path: Path) -> None:
    history = TrainingHistory(metadata={"task": "detection"})
    e1 = history.record(
        1,
        train_loss=2.0,
        train_accuracy=None,
        val_loss=1.8,
        val_accuracy=None,
        learning_rate=0.01,
        train_metrics={"loss_cls": 1.1, "loss_box": 0.9},
        val_metrics={"mAP50": 0.42, "mIoU": 0.38},
    )
    e2 = history.record(
        2,
        train_loss=1.4,
        train_accuracy=None,
        val_loss=1.2,
        val_accuracy=None,
        learning_rate=0.01,
        train_metrics={"loss_cls": 0.8, "loss_box": 0.6},
        val_metrics={"mAP50": 0.61, "mIoU": 0.55},
    )
    assert e1.train_accuracy is None
    assert e2.train_accuracy is None

    exported = history.to_dict()
    assert exported["epochs"][0]["train_accuracy"] is None
    assert "train_accuracy" not in exported["series"]
    assert "val_accuracy" not in exported["series"]
    assert exported["series"]["val.mAP50"] == pytest.approx([0.42, 0.61])
    assert exported["series"]["val.mIoU"] == pytest.approx([0.38, 0.55])
    assert exported["series"]["train.loss_cls"] == pytest.approx([1.1, 0.8])

    assert history.get_series("val.mAP50") == pytest.approx([0.42, 0.61])
    assert history.best_epoch("val.mIoU", mode="max").epoch == 2

    with pytest.raises(UVMConfigError):
        history.get_series("train_accuracy")
    with pytest.raises(UVMConfigError):
        history.record(3, train_loss=1.0, train_accuracy=0.9, val_loss=0.9)

    saved = history.save(tmp_path / "det_history.json")
    reloaded = TrainingHistory.load(saved)
    assert reloaded.to_dict() == exported
    assert reloaded[0].train_accuracy is None

    # BatchMetrics accepts optional accuracy=None and custom metrics dictionary
    bm = BatchMetrics(
        epoch=1,
        batch_idx=0,
        global_step=1,
        batch_size=4,
        loss=1.5,
        accuracy=None,
        learning_rate=0.01,
        metrics={"loss_cls": 0.9, "loss_box": 0.6},
    )
    assert bm.accuracy is None
    assert bm.metrics["loss_box"] == pytest.approx(0.6)


@pytest.mark.unit
def test_metric_monitoring_progress_logger_and_callback_state_restore(tmp_path: Path) -> None:
    model = Linear(4, 2)
    opt = SGD(model.parameters(), lr=0.05)
    logs: list[str] = []

    es = EarlyStopping(monitor="val.mAP50", patience=2, mode="max")
    ckpt_cb = ModelCheckpoint(
        tmp_path / "det_best.pt",
        model_id="det_probe",
        task="detection",
        architecture_name="Linear",
        architecture_config={"in": 4, "out": 2},
        monitor="val.mIoU",
        mode="max",
        save_best_only=True,
    )
    prog = ProgressLogger(log_fn=logs.append)
    cbs = CallbackList([es, prog, ckpt_cb])

    hist = TrainingHistory()
    ctx = CallbackContext(
        model=model,
        optimizer=opt,
        device=torch.device("cpu"),
        total_epochs=3,
        history=hist,
        global_step=10,
        callbacks=cbs,
    )
    cbs.on_train_begin(ctx)

    m1 = hist.record(
        1,
        train_loss=1.5,
        val_loss=1.4,
        learning_rate=0.05,
        train_metrics={"loss_cls": 0.8},
        val_metrics={"mAP50": 0.50, "mIoU": 0.45},
    )
    cbs.on_epoch_end(1, m1, ctx)

    assert len(logs) == 1
    assert "train_acc=" not in logs[0]
    assert "val_acc=" not in logs[0]
    assert "val_loss=1.4000" in logs[0]
    assert "train.loss_cls=0.8000" in logs[0]
    assert "val.mAP50=0.5000" in logs[0]
    assert "val.mIoU=0.4500" in logs[0]

    # "train.loss" prefix monitoring works cleanly in EarlyStopping
    es_train_loss = EarlyStopping(monitor="train.loss", patience=1, mode="min")
    es_train_loss.on_epoch_end(1, m1, ctx)
    assert es_train_loss.best_score == pytest.approx(1.5)

    # Verify v3 checkpoint saved CallbackList + global_step and restores them cleanly
    es2 = EarlyStopping(monitor="val.mAP50", patience=2, mode="max")
    ckpt2 = ModelCheckpoint(
        tmp_path / "det_best.pt",
        model_id="det_probe",
        task="detection",
        architecture_name="Linear",
        architecture_config={"in": 4, "out": 2},
        monitor="val.mIoU",
        mode="max",
        save_best_only=True,
    )
    prog2 = ProgressLogger(log_fn=lambda _: None)
    cbs2 = CallbackList([es2, prog2, ckpt2])

    p_clone = Linear(4, 2)
    payload = load_checkpoint(
        tmp_path / "det_best.pt",
        p_clone,
        callbacks=cbs2,
    )
    assert payload["format_version"] == 3
    assert payload["global_step"] == 10
    assert es2.best_score == pytest.approx(0.50)
    assert ckpt2.best_score == pytest.approx(0.45)
    assert ckpt2.last_saved_path == str(tmp_path / "det_best.pt")
    assert len(prog2.messages) == 1
    assert isinstance(UVMParameter(torch.zeros(1)), UVMParameter)


@pytest.mark.unit
def test_history_zero_vs_missing_vs_nonzero_and_legacy_formats(tmp_path: Path) -> None:
    # 1. Missing accuracy remains None across record + to_dict + from_dict
    h_missing = TrainingHistory()
    h_missing.record(1, train_loss=1.0, train_accuracy=None, train_metrics={"aux": 0.2})
    h_missing.record(2, train_loss=0.8, train_accuracy=None, train_metrics={"aux": 0.1})
    h_missing_restored = TrainingHistory.from_dict(h_missing.to_dict())
    assert [row.train_accuracy for row in h_missing_restored] == [None, None]
    with pytest.raises(UVMConfigError):
        h_missing_restored.get_series("train_accuracy")

    # 2. Explicit 0.0 followed by nonzero 0.5 remains 0.0 (even when train_metrics lacks "accuracy")
    raw_zero_then_nonzero = {
        "format_version": 1,
        "metadata": {},
        "epochs": [
            {
                "epoch": 1,
                "train_loss": 1.5,
                "train_accuracy": 0.0,
                "train_metrics": {},
            },
            {
                "epoch": 2,
                "train_loss": 0.7,
                "train_accuracy": 0.5,
                "train_metrics": {"accuracy": 0.5},
            },
        ],
    }
    h_zero = TrainingHistory.from_dict(raw_zero_then_nonzero)
    assert [row.train_accuracy for row in h_zero] == [0.0, 0.5]
    assert h_zero.get_series("train_accuracy") == pytest.approx([0.0, 0.5])

    # 3. Old v1/v2 checkpoint payload formats preserve missing vs 0.0 vs nonzero accuracy
    model = Linear(4, 2)
    ckpt_v1_path = tmp_path / "legacy_v1_zero_acc.pt"
    saved = save_checkpoint(
        ckpt_v1_path,
        model,
        model_id="v1_zero",
        task="classification",
        architecture_name="Linear",
        architecture_config={"in": 4, "out": 2},
        epoch=1,
    )
    raw = torch.load(saved, map_location="cpu", weights_only=True)
    raw["format_version"] = 1
    raw.pop("global_step", None)
    raw.pop("callbacks_state_dict", None)
    raw["training_history"] = {
        "format_version": 1,
        "metadata": {"legacy": True},
        "epochs": [
            {"epoch": 1, "train_loss": 2.0, "train_accuracy": 0.0},
            {"epoch": 2, "train_loss": 1.1, "train_accuracy": 0.25},
        ],
    }
    torch.save(raw, ckpt_v1_path)
    loaded_v1 = load_checkpoint(ckpt_v1_path, Linear(4, 2))
    restored_v1_hist = loaded_v1["restored_history"]
    assert isinstance(restored_v1_hist, TrainingHistory)
    assert restored_v1_hist.get_series("train_accuracy") == pytest.approx([0.0, 0.25])

    # 4. New v3 checkpoint round-trip preserves valid 0.0 zero accuracy cleanly
    h_v3_zero = TrainingHistory()
    h_v3_zero.record(1, train_loss=1.2, train_accuracy=0.0, val_loss=1.1, val_accuracy=0.0)
    ckpt_v3_path = tmp_path / "v3_zero.pt"
    save_checkpoint(
        ckpt_v3_path,
        model,
        model_id="v3_zero",
        task="classification",
        architecture_name="Linear",
        architecture_config={"in": 4, "out": 2},
        history=h_v3_zero,
        epoch=1,
    )
    loaded_v3 = load_checkpoint(ckpt_v3_path, Linear(4, 2))
    assert loaded_v3["restored_history"][0].train_accuracy == 0.0
    assert loaded_v3["restored_history"][0].val_accuracy == 0.0


@pytest.mark.unit
def test_callback_two_phase_ordering_and_exception_safety(tmp_path: Path) -> None:
    model = Linear(4, 2)
    opt = SGD(model.parameters(), lr=0.05)

    for order_name in ("ckpt_first", "ckpt_middle"):
        ckpt_file = tmp_path / f"{order_name}.pt"
        ckpt = ModelCheckpoint(
            ckpt_file,
            model_id=order_name,
            task="classification",
            architecture_name="Linear",
            architecture_config={"in": 4, "out": 2},
            monitor="val_loss",
            mode="min",
            save_best_only=False,
        )
        lr_mon = LearningRateMonitor()
        es = EarlyStopping(monitor="val_loss", patience=2, mode="min")
        logs: list[str] = []
        prog = ProgressLogger(log_fn=logs.append)
        ordered = (
            [ckpt, lr_mon, es, prog] if order_name == "ckpt_first" else [lr_mon, ckpt, es, prog]
        )
        cbs = CallbackList(ordered)
        hist = TrainingHistory()
        ctx = CallbackContext(
            model=model,
            optimizer=opt,
            device=torch.device("cpu"),
            total_epochs=2,
            history=hist,
            global_step=3,
            callbacks=cbs,
        )
        cbs.on_train_begin(ctx)
        m1 = hist.record(1, train_loss=0.9, train_accuracy=0.6, val_loss=0.8, learning_rate=0.05)
        cbs.on_epoch_end(1, m1, ctx)

        # Checkpoint callbacks_state_dict must include COMPLETED epoch-end states of all callbacks
        r_ckpt = ModelCheckpoint(
            ckpt_file,
            model_id=order_name,
            task="classification",
            architecture_name="Linear",
            architecture_config={"in": 4, "out": 2},
            monitor="val_loss",
            mode="min",
            save_best_only=False,
        )
        r_lr = LearningRateMonitor()
        r_es = EarlyStopping(monitor="val_loss", patience=2, mode="min")
        r_prog = ProgressLogger(log_fn=lambda _: None)
        r_ordered = (
            [r_ckpt, r_lr, r_es, r_prog]
            if order_name == "ckpt_first"
            else [r_lr, r_ckpt, r_es, r_prog]
        )
        load_checkpoint(ckpt_file, Linear(4, 2), callbacks=r_ordered)
        assert len(r_lr.records) == 1
        assert r_lr.records[0]["epoch"] == 1
        assert r_es.best_score == pytest.approx(0.8)
        assert len(r_prog.messages) == 1
        assert r_ckpt.best_score == pytest.approx(0.8)

    # ModelCheckpoint rejects mismatched monitor/mode on restore
    mismatch_ckpt = ModelCheckpoint(
        tmp_path / "ckpt_first.pt",
        model_id="ckpt_first",
        task="classification",
        architecture_name="Linear",
        architecture_config={"in": 4, "out": 2},
        monitor="train_loss",
        mode="min",
    )
    with pytest.raises(UVMCheckpointError, match="monitor/mode"):
        mismatch_ckpt.load_state_dict(
            {
                "callback_type": "ModelCheckpoint",
                "monitor": "val_loss",
                "mode": "min",
                "best_score": 0.5,
                "best_epoch": 1,
                "last_saved_path": "x.pt",
            }
        )

    # Exception raised in a downstream callback after ModelCheckpoint must propagate and abort write
    class _FailingCallback(Callback):
        def on_epoch_end(
            self, epoch: int, metrics: EpochMetrics, context: CallbackContext
        ) -> None:
            raise RuntimeError("boom in epoch end")

    aborted_file = tmp_path / "should_not_exist.pt"
    ckpt_err = ModelCheckpoint(
        aborted_file,
        model_id="abort_probe",
        task="classification",
        architecture_name="Linear",
        architecture_config={"in": 4, "out": 2},
        monitor="val_loss",
        mode="min",
        save_best_only=False,
    )
    err_cbs = CallbackList([ckpt_err, _FailingCallback()])
    err_ctx = CallbackContext(
        model=model,
        optimizer=opt,
        device=torch.device("cpu"),
        total_epochs=1,
        callbacks=err_cbs,
    )
    with pytest.raises(RuntimeError, match="boom in epoch end"):
        err_cbs.on_epoch_end(1, EpochMetrics(epoch=1, train_loss=1.0, val_loss=0.9), err_ctx)
    assert not aborted_file.exists()
