"""Training callback system for lifecycle hooks, monitoring, early stopping, and checkpoints.

Purpose:
    Provide deterministic, ordered lifecycle hooks (``on_train_begin``, ``on_train_end``,
    ``on_epoch_begin``, ``on_epoch_end``, ``on_batch_begin``, ``on_batch_end``) that
    observe training and coordinate stopping or checkpointing without mutating model
    weights or optimizer state behind the scenes.

Public Interfaces:
    ``BatchMetrics``, ``CallbackContext``, ``Callback``, ``CallbackList``,
    ``EarlyStopping``, ``ModelCheckpoint``, ``LearningRateMonitor``, ``ProgressLogger``.

Dependencies:
    ``math``, ``dataclasses``, ``collections.abc``, ``pathlib``, ``torch``,
    ``uvm.core.exceptions``, ``uvm.core.module``, ``uvm.core.reproducibility``,
    ``uvm.training.checkpoint``, ``uvm.training.history``, ``uvm.training.optimizers``,
    ``uvm.training.schedulers``.

Error Conditions:
    Raises ``UVMConfigError`` on invalid callback configurations, missing monitored
    metrics, or non-``Callback`` list entries; raises ``UVMCheckpointError`` on invalid
    callback state dictionaries. All callback exceptions propagate unmodified.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from uvm.core.exceptions import UVMCheckpointError, UVMConfigError
from uvm.core.module import UVMModule
from uvm.core.reproducibility import get_rng_state
from uvm.training.checkpoint import save_checkpoint
from uvm.training.history import EpochMetrics, TrainingHistory
from uvm.training.optimizers import Optimizer
from uvm.training.schedulers import LRScheduler


@dataclass(frozen=True)
class BatchMetrics:
    """Telemetry snapshot emitted after each training micro-batch or optimizer update."""

    epoch: int
    batch_idx: int
    global_step: int
    batch_size: int
    loss: float
    accuracy: float | None = None
    learning_rate: float = 0.0
    grad_norm: float | None = None
    grad_clipped: bool = False
    metrics: Mapping[str, float] = field(default_factory=dict)


@dataclass
class CallbackContext:
    """Shared lifecycle context passed to callbacks during ``Trainer.fit``."""

    model: UVMModule
    optimizer: Optimizer
    device: torch.device
    total_epochs: int
    scheduler: LRScheduler | None = None
    history: TrainingHistory | None = None
    current_epoch: int = 0
    global_step: int = 0
    stop_training: bool = False
    extras: dict[str, Any] = field(default_factory=dict)
    callbacks: CallbackList | None = field(default=None, repr=False)
    _defer_epoch_finalize: bool = field(default=False, repr=False)

    def request_stop(self) -> None:
        """Signal the training loop to terminate gracefully after the current epoch."""
        self.stop_training = True


def _extract_monitored_metric(metrics: EpochMetrics, monitor: str) -> float:
    if monitor in {
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
        "learning_rate",
        "epoch_duration_seconds",
    }:
        raw = getattr(metrics, monitor)
        if raw is None:
            raise UVMConfigError(
                f"Callback monitored metric {monitor!r} is None at epoch {metrics.epoch}."
            )
        return float(raw)

    if monitor.startswith("val."):
        key = monitor.removeprefix("val.")
        if key in metrics.val_metrics:
            return float(metrics.val_metrics[key])
        if key == "loss" and metrics.val_loss is not None:
            return float(metrics.val_loss)
        if key == "accuracy" and metrics.val_accuracy is not None:
            return float(metrics.val_accuracy)
    elif monitor.startswith("train."):
        key = monitor.removeprefix("train.")
        if key in metrics.train_metrics:
            return float(metrics.train_metrics[key])
        if key == "loss":
            return float(metrics.train_loss)
        if key == "accuracy" and metrics.train_accuracy is not None:
            return float(metrics.train_accuracy)
    elif monitor.startswith("custom."):
        key = monitor.removeprefix("custom.")
        if key in metrics.custom_metrics:
            return float(metrics.custom_metrics[key])
    else:
        if monitor in metrics.val_metrics:
            return float(metrics.val_metrics[monitor])
        if monitor in metrics.train_metrics:
            return float(metrics.train_metrics[monitor])
        if monitor in metrics.custom_metrics:
            return float(metrics.custom_metrics[monitor])

    raise UVMConfigError(
        f"Callback monitored metric {monitor!r} not found in epoch {metrics.epoch} metrics."
    )


class Callback:
    """Base class for UVM training callbacks."""

    def on_train_begin(self, context: CallbackContext) -> None:
        """Called once at the start of ``Trainer.fit``."""

    def on_train_end(self, context: CallbackContext) -> None:
        """Called once at the end of ``Trainer.fit``."""

    def on_epoch_begin(self, epoch: int, context: CallbackContext) -> None:
        """Called at the start of each epoch."""

    def on_epoch_end(self, epoch: int, metrics: EpochMetrics, context: CallbackContext) -> None:
        """Called after epoch evaluation, history recording, and optional epoch scheduler step."""

    def on_epoch_finalize(
        self, epoch: int, metrics: EpochMetrics, context: CallbackContext
    ) -> None:
        """Called after all callbacks finish ``on_epoch_end`` (e.g. deferred checkpoint writes)."""

    def on_batch_begin(self, batch_idx: int, context: CallbackContext) -> None:
        """Called before forward/backward on each training batch."""

    def on_batch_end(
        self,
        batch_idx: int,
        batch_metrics: BatchMetrics,
        context: CallbackContext,
    ) -> None:
        """Called after optimizer step on each training batch."""

    def state_dict(self) -> dict[str, Any]:
        """Serialize callback state for checkpointing or resumption."""
        return {"callback_type": type(self).__name__}

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Restore callback state from ``state_dict``."""
        if not isinstance(state_dict, Mapping):
            raise UVMCheckpointError(
                f"Callback state_dict must be a Mapping, got {type(state_dict).__name__}."
            )
        if state_dict.get("callback_type") != type(self).__name__:
            raise UVMCheckpointError(
                f"Callback type mismatch: expected {type(self).__name__!r}, "
                f"got {state_dict.get('callback_type')!r}."
            )


class CallbackList:
    """Ordered dispatcher executing callbacks sequentially and propagating errors."""

    def __init__(self, callbacks: Iterable[Callback] | None = None) -> None:
        items: list[Callback] = []
        if callbacks is not None:
            for idx, cb in enumerate(callbacks):
                if not isinstance(cb, Callback):
                    raise UVMConfigError(
                        f"callbacks[{idx}] must be a Callback instance, got {type(cb).__name__}."
                    )
                items.append(cb)
        self.callbacks: list[Callback] = items

    def __len__(self) -> int:
        return len(self.callbacks)

    def __iter__(self) -> Iterable[Callback]:
        return iter(self.callbacks)

    def on_train_begin(self, context: CallbackContext) -> None:
        for cb in self.callbacks:
            cb.on_train_begin(context)

    def on_train_end(self, context: CallbackContext) -> None:
        for cb in self.callbacks:
            cb.on_train_end(context)

    def on_epoch_begin(self, epoch: int, context: CallbackContext) -> None:
        for cb in self.callbacks:
            cb.on_epoch_begin(epoch, context)

    def on_epoch_end(self, epoch: int, metrics: EpochMetrics, context: CallbackContext) -> None:
        prev_defer = context._defer_epoch_finalize
        context._defer_epoch_finalize = True
        try:
            for cb in self.callbacks:
                cb.on_epoch_end(epoch, metrics, context)
        finally:
            context._defer_epoch_finalize = prev_defer
        for cb in self.callbacks:
            cb.on_epoch_finalize(epoch, metrics, context)

    def on_batch_begin(self, batch_idx: int, context: CallbackContext) -> None:
        for cb in self.callbacks:
            cb.on_batch_begin(batch_idx, context)

    def on_batch_end(
        self,
        batch_idx: int,
        batch_metrics: BatchMetrics,
        context: CallbackContext,
    ) -> None:
        for cb in self.callbacks:
            cb.on_batch_end(batch_idx, batch_metrics, context)

    def state_dict(self) -> list[dict[str, Any]]:
        """Serialize all registered callbacks in execution order."""
        return [cb.state_dict() for cb in self.callbacks]

    def load_state_dict(self, states: list[Mapping[str, Any]]) -> None:
        """Restore all callbacks from ordered state dictionaries."""
        if not isinstance(states, list) or len(states) != len(self.callbacks):
            raise UVMCheckpointError(
                f"Expected {len(self.callbacks)} callback states, got {type(states).__name__}."
            )
        for cb, state in zip(self.callbacks, states, strict=True):
            cb.load_state_dict(state)


class EarlyStopping(Callback):
    """Stop training when a monitored metric stops improving for ``patience`` epochs."""

    def __init__(
        self,
        monitor: str = "val_loss",
        patience: int = 5,
        min_delta: float = 0.0,
        mode: str = "min",
    ) -> None:
        if not isinstance(monitor, str) or not monitor.strip():
            raise UVMConfigError("monitor must be a non-empty metric name.")
        if isinstance(patience, bool) or not isinstance(patience, int) or patience <= 0:
            raise UVMConfigError(f"patience must be a positive int, got {patience!r}.")
        if isinstance(min_delta, bool) or not isinstance(min_delta, (int, float)):
            raise UVMConfigError(f"min_delta must be finite and >= 0, got {min_delta!r}.")
        delta_val = float(min_delta)
        if not math.isfinite(delta_val) or delta_val < 0.0:
            raise UVMConfigError(f"min_delta must be finite and >= 0, got {min_delta!r}.")
        if mode not in {"min", "max"}:
            raise UVMConfigError(f"mode must be 'min' or 'max', got {mode!r}.")

        self.monitor = monitor
        self.patience = patience
        self.min_delta = delta_val
        self.mode = mode
        self.best_score: float | None = None
        self.best_epoch: int | None = None
        self.wait: int = 0
        self.stopped_epoch: int | None = None

    def _is_improvement(self, current: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "min":
            return current < (self.best_score - self.min_delta)
        return current > (self.best_score + self.min_delta)

    def on_train_begin(self, context: CallbackContext) -> None:
        self.stopped_epoch = None

    def on_epoch_end(self, epoch: int, metrics: EpochMetrics, context: CallbackContext) -> None:
        current = _extract_monitored_metric(metrics, self.monitor)
        if self._is_improvement(current):
            self.best_score = current
            self.best_epoch = epoch
            self.wait = 0
            return

        self.wait += 1
        if self.wait >= self.patience:
            self.stopped_epoch = epoch
            context.request_stop()

    def state_dict(self) -> dict[str, Any]:
        return {
            "callback_type": type(self).__name__,
            "monitor": self.monitor,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "mode": self.mode,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "wait": self.wait,
            "stopped_epoch": self.stopped_epoch,
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        super().load_state_dict(state_dict)
        if state_dict.get("monitor") != self.monitor or state_dict.get("mode") != self.mode:
            raise UVMCheckpointError("EarlyStopping monitor/mode mismatch in state_dict.")
        if "patience" in state_dict:
            saved_patience = state_dict["patience"]
            if (
                isinstance(saved_patience, bool)
                or not isinstance(saved_patience, int)
                or saved_patience != self.patience
            ):
                raise UVMCheckpointError(
                    f"EarlyStopping patience mismatch: expected {self.patience!r}, "
                    f"got {saved_patience!r}."
                )
        if "min_delta" in state_dict:
            saved_delta = state_dict["min_delta"]
            if (
                isinstance(saved_delta, bool)
                or not isinstance(saved_delta, (int, float))
                or not math.isfinite(float(saved_delta))
                or not math.isclose(
                    float(saved_delta), self.min_delta, rel_tol=1e-9, abs_tol=1e-12
                )
            ):
                raise UVMCheckpointError(
                    f"EarlyStopping min_delta mismatch: expected {self.min_delta!r}, "
                    f"got {saved_delta!r}."
                )
        self.best_score = state_dict.get("best_score")
        self.best_epoch = state_dict.get("best_epoch")
        self.wait = int(state_dict.get("wait", 0))
        self.stopped_epoch = state_dict.get("stopped_epoch")


class ModelCheckpoint(Callback):
    """Persist atomic checkpoints on metric improvement or every epoch."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        model_id: str,
        task: str,
        architecture_name: str,
        architecture_config: Mapping[str, Any],
        monitor: str = "val_loss",
        mode: str = "min",
        save_best_only: bool = True,
        save_optimizer: bool = True,
        save_scheduler: bool = True,
        save_history: bool = True,
        save_rng_state: bool = False,
    ) -> None:
        if not isinstance(monitor, str) or not monitor.strip():
            raise UVMConfigError("monitor must be a non-empty metric name.")
        if mode not in {"min", "max"}:
            raise UVMConfigError(f"mode must be 'min' or 'max', got {mode!r}.")

        self.checkpoint_path = str(checkpoint_path)
        self.model_id = model_id
        self.task = task
        self.architecture_name = architecture_name
        self.architecture_config = dict(architecture_config)
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = bool(save_best_only)
        self.save_optimizer = bool(save_optimizer)
        self.save_scheduler = bool(save_scheduler)
        self.save_history = bool(save_history)
        self.save_rng_state = bool(save_rng_state)

        self.best_score: float | None = None
        self.best_epoch: int | None = None
        self.last_saved_path: str | None = None
        self._pending_save: (
            tuple[int, EpochMetrics, CallbackContext, float | None, int | None] | None
        ) = None

    def on_train_begin(self, context: CallbackContext) -> None:
        self._pending_save = None

    def on_epoch_begin(self, epoch: int, context: CallbackContext) -> None:
        self._pending_save = None

    def _is_improvement(self, current: float) -> bool:
        if self.best_score is None:
            return True
        return current < self.best_score if self.mode == "min" else current > self.best_score

    def _resolve_target(self, epoch: int) -> Path:
        if "{epoch}" in self.checkpoint_path:
            return Path(self.checkpoint_path.format(epoch=epoch))
        return Path(self.checkpoint_path)

    def _flush_checkpoint(
        self,
        epoch: int,
        metrics: EpochMetrics,
        context: CallbackContext,
        prev_best_score: float | None,
        prev_best_epoch: int | None,
    ) -> None:
        target = self._resolve_target(epoch)
        prev_saved_path = self.last_saved_path
        self.last_saved_path = str(target)
        try:
            saved_path = save_checkpoint(
                target,
                context.model,
                model_id=self.model_id,
                task=self.task,
                architecture_name=self.architecture_name,
                architecture_config=self.architecture_config,
                optimizer=context.optimizer if self.save_optimizer else None,
                scheduler=context.scheduler if self.save_scheduler else None,
                epoch=epoch,
                global_step=context.global_step,
                metrics=metrics.to_dict(),
                history=context.history if self.save_history else None,
                callbacks=context.callbacks,
                rng_state=get_rng_state() if self.save_rng_state else None,
            )
        except Exception:
            self.best_score = prev_best_score
            self.best_epoch = prev_best_epoch
            self.last_saved_path = prev_saved_path
            raise
        self.last_saved_path = str(saved_path)

    def on_epoch_end(self, epoch: int, metrics: EpochMetrics, context: CallbackContext) -> None:
        current = _extract_monitored_metric(metrics, self.monitor)
        improved = self._is_improvement(current)
        if self.save_best_only and not improved:
            self._pending_save = None
            return

        prev_best_score = self.best_score
        prev_best_epoch = self.best_epoch
        if improved:
            self.best_score = current
            self.best_epoch = epoch

        if not context._defer_epoch_finalize:
            self._flush_checkpoint(epoch, metrics, context, prev_best_score, prev_best_epoch)
            return

        self._pending_save = (epoch, metrics, context, prev_best_score, prev_best_epoch)

    def on_epoch_finalize(
        self, epoch: int, metrics: EpochMetrics, context: CallbackContext
    ) -> None:
        pending = self._pending_save
        self._pending_save = None
        if pending is None:
            return
        p_epoch, p_metrics, p_context, prev_best_score, prev_best_epoch = pending
        self._flush_checkpoint(p_epoch, p_metrics, p_context, prev_best_score, prev_best_epoch)

    def state_dict(self) -> dict[str, Any]:
        return {
            "callback_type": type(self).__name__,
            "model_id": self.model_id,
            "task": self.task,
            "architecture_name": self.architecture_name,
            "monitor": self.monitor,
            "mode": self.mode,
            "save_best_only": self.save_best_only,
            "save_optimizer": self.save_optimizer,
            "save_scheduler": self.save_scheduler,
            "save_history": self.save_history,
            "save_rng_state": self.save_rng_state,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "last_saved_path": self.last_saved_path,
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        super().load_state_dict(state_dict)
        if (
            ("monitor" in state_dict and state_dict.get("monitor") != self.monitor)
            or ("mode" in state_dict and state_dict.get("mode") != self.mode)
        ):
            raise UVMCheckpointError("ModelCheckpoint monitor/mode mismatch in state_dict.")
        for str_key in ("model_id", "task", "architecture_name"):
            if str_key in state_dict:
                saved_str = state_dict[str_key]
                expected_str = getattr(self, str_key)
                if not isinstance(saved_str, str) or saved_str != expected_str:
                    raise UVMCheckpointError(
                        f"ModelCheckpoint {str_key} mismatch: expected {expected_str!r}, "
                        f"got {saved_str!r}."
                    )
        for bool_key in (
            "save_best_only",
            "save_optimizer",
            "save_scheduler",
            "save_history",
            "save_rng_state",
        ):
            if bool_key in state_dict:
                saved_bool = state_dict[bool_key]
                expected_bool = getattr(self, bool_key)
                if not isinstance(saved_bool, bool) or saved_bool is not expected_bool:
                    raise UVMCheckpointError(
                        f"ModelCheckpoint {bool_key} mismatch: expected {expected_bool!r}, "
                        f"got {saved_bool!r}."
                    )
        self.best_score = state_dict.get("best_score")
        self.best_epoch = state_dict.get("best_epoch")
        self.last_saved_path = state_dict.get("last_saved_path")
        self._pending_save = None


class LearningRateMonitor(Callback):
    """Record optimizer learning rates at epoch (and optionally batch) boundaries."""

    def __init__(self, *, record_batches: bool = False) -> None:
        self.record_batches = bool(record_batches)
        self.records: list[dict[str, Any]] = []

    def on_batch_end(
        self,
        batch_idx: int,
        batch_metrics: BatchMetrics,
        context: CallbackContext,
    ) -> None:
        if self.record_batches:
            self.records.append(
                {
                    "boundary": "batch",
                    "epoch": batch_metrics.epoch,
                    "batch_idx": batch_idx,
                    "global_step": batch_metrics.global_step,
                    "lr": float(batch_metrics.learning_rate),
                }
            )

    def on_epoch_end(self, epoch: int, metrics: EpochMetrics, context: CallbackContext) -> None:
        lr_val = (
            float(metrics.learning_rate)
            if metrics.learning_rate is not None
            else context.optimizer.get_lr()
        )
        self.records.append(
            {
                "boundary": "epoch",
                "epoch": epoch,
                "global_step": context.global_step,
                "lr": lr_val,
            }
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "callback_type": type(self).__name__,
            "record_batches": self.record_batches,
            "records": [dict(r) for r in self.records],
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        super().load_state_dict(state_dict)
        if "record_batches" in state_dict:
            saved_rb = state_dict["record_batches"]
            if not isinstance(saved_rb, bool) or saved_rb is not self.record_batches:
                raise UVMCheckpointError(
                    f"LearningRateMonitor record_batches mismatch: expected "
                    f"{self.record_batches!r}, got {saved_rb!r}."
                )
        raw = state_dict.get("records", [])
        if not isinstance(raw, list):
            raise UVMCheckpointError("LearningRateMonitor 'records' must be a list.")
        self.records = [dict(r) for r in raw]


class ProgressLogger(Callback):
    """Emit structured, human-readable epoch progress summaries."""

    def __init__(
        self,
        log_fn: Callable[[str], None] | None = None,
        log_every_epoch: int = 1,
    ) -> None:
        if isinstance(log_every_epoch, bool) or not isinstance(log_every_epoch, int) or (
            log_every_epoch <= 0
        ):
            raise UVMConfigError(
                f"log_every_epoch must be a positive int, got {log_every_epoch!r}."
            )
        self.log_fn: Callable[[str], None] = log_fn if log_fn is not None else print
        self.log_every_epoch = log_every_epoch
        self.messages: list[str] = []

    def on_epoch_end(self, epoch: int, metrics: EpochMetrics, context: CallbackContext) -> None:
        if epoch % self.log_every_epoch != 0 and epoch != context.total_epochs:
            return
        parts = [
            f"Epoch {epoch}/{context.total_epochs}",
            f"train_loss={metrics.train_loss:.4f}",
        ]
        if metrics.train_accuracy is not None:
            parts.append(f"train_acc={metrics.train_accuracy:.4f}")
        for key in sorted(metrics.train_metrics):
            if key == "accuracy":
                continue
            parts.append(f"train.{key}={metrics.train_metrics[key]:.4f}")
        if metrics.val_loss is not None:
            parts.append(f"val_loss={metrics.val_loss:.4f}")
        if metrics.val_accuracy is not None:
            parts.append(f"val_acc={metrics.val_accuracy:.4f}")
        for key in sorted(metrics.val_metrics):
            if key == "accuracy":
                continue
            parts.append(f"val.{key}={metrics.val_metrics[key]:.4f}")
        if metrics.learning_rate is not None:
            parts.append(f"lr={metrics.learning_rate:.6g}")
        if metrics.epoch_duration_seconds is not None:
            parts.append(f"time={metrics.epoch_duration_seconds:.3f}s")
        msg = " | ".join(parts)
        self.messages.append(msg)
        self.log_fn(msg)

    def state_dict(self) -> dict[str, Any]:
        return {
            "callback_type": type(self).__name__,
            "log_every_epoch": self.log_every_epoch,
            "messages": list(self.messages),
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        super().load_state_dict(state_dict)
        if "log_every_epoch" in state_dict:
            saved_every = state_dict["log_every_epoch"]
            if (
                isinstance(saved_every, bool)
                or not isinstance(saved_every, int)
                or saved_every != self.log_every_epoch
            ):
                raise UVMCheckpointError(
                    f"ProgressLogger log_every_epoch mismatch: expected "
                    f"{self.log_every_epoch!r}, got {saved_every!r}."
                )
        raw = state_dict.get("messages", [])
        if not isinstance(raw, list):
            raise UVMCheckpointError("ProgressLogger 'messages' must be a list.")
        self.messages = [str(m) for m in raw]
