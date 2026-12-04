"""Training loop engine for UVM models.

Purpose:
    Execute deterministic forward, loss, finite-check, backward, optional gradient
    clipping, and optimizer/scheduler steps across epochs with held-out validation,
    callback lifecycle hooks, and ``TrainingHistory`` recording.

Public Interfaces:
    ``EpochMetrics``, ``train_one_epoch``, ``Trainer``.

Dependencies:
    ``time``, ``math``, ``collections.abc``, ``torch``, ``uvm.core.*``,
    ``uvm.evaluation.evaluator``, ``uvm.layers.losses``, ``uvm.training.*``.

Error Conditions:
    Raises ``UVMConfigError`` for invalid epoch counts, clipping thresholds, or
    scheduler configuration; ``UVMDataValidationError`` for empty dataloaders; and
    ``UVMNumericalError`` on non-finite logits, losses, or gradients.

Known Limitations:
    Uses ``loss.backward()`` via PyTorch autograd in ``v0.2.0``. By default, an
    attached ``LRScheduler`` steps once per epoch unless ``scheduler_step_on="batch"``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch

from uvm.core.device import ensure_module_device, move_to_device, resolve_device
from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.module import UVMModule
from uvm.core.validation import assert_finite
from uvm.evaluation.evaluator import evaluate_classifier
from uvm.layers.losses import CrossEntropyLoss
from uvm.training.callbacks import (
    BatchMetrics,
    Callback,
    CallbackContext,
    CallbackList,
)
from uvm.training.clipping import GradNormStats, clip_grad_norm_, clip_grad_value_
from uvm.training.history import EpochMetrics, TrainingHistory
from uvm.training.optimizers import Optimizer
from uvm.training.schedulers import LRScheduler


def _run_epoch_batches(
    model: UVMModule,
    criterion: CrossEntropyLoss,
    optimizer: Optimizer,
    dataloader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    target_device: torch.device,
    grad_clip_max_norm: float | None = None,
    grad_clip_norm_type: float = 2.0,
    grad_clip_value: float | None = None,
    scheduler: LRScheduler | None = None,
    scheduler_step_on: str = "epoch",
    callbacks: CallbackList | None = None,
    context: CallbackContext | None = None,
    epoch_idx: int = 1,
) -> tuple[float, float]:
    model.train(True)
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_idx, (inputs, targets) in enumerate(dataloader):
        inputs = move_to_device(inputs, target_device)
        targets = move_to_device(targets, target_device)
        batch_size = int(targets.shape[0])
        if batch_size == 0:
            continue

        if callbacks is not None and context is not None:
            callbacks.on_batch_begin(batch_idx, context)

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        assert_finite(logits, name="train_logits")
        loss = criterion(logits, targets)
        assert_finite(loss, name="train_loss")

        loss.backward()

        grad_norm_val: float | None = None
        grad_clipped = False
        if grad_clip_max_norm is not None:
            norm_stats: GradNormStats = clip_grad_norm_(
                model.parameters(),
                max_norm=grad_clip_max_norm,
                norm_type=grad_clip_norm_type,
            )
            grad_norm_val = norm_stats.total_norm
            grad_clipped = grad_stats_clipped = norm_stats.clipped
            del grad_stats_clipped
        if grad_clip_value is not None:
            val_stats = clip_grad_value_(model.parameters(), clip_value=grad_clip_value)
            grad_clipped = grad_clipped or val_stats.clipped

        current_lr = optimizer.get_lr()
        optimizer.step()

        if scheduler is not None and scheduler_step_on == "batch":
            scheduler.step()

        with torch.no_grad():
            preds = logits.argmax(dim=1)
            batch_correct = int((preds == targets).sum().item())
            batch_loss = float(loss.item())
            total_correct += batch_correct
            total_loss += batch_loss * batch_size
            total_samples += batch_size

        if context is not None:
            context.global_step += 1
            if callbacks is not None:
                callbacks.on_batch_end(
                    batch_idx,
                    BatchMetrics(
                        epoch=epoch_idx,
                        batch_idx=batch_idx,
                        global_step=context.global_step,
                        batch_size=batch_size,
                        loss=batch_loss,
                        accuracy=batch_correct / batch_size,
                        learning_rate=current_lr,
                        grad_norm=grad_norm_val,
                        grad_clipped=grad_clipped,
                    ),
                    context,
                )

    if total_samples == 0:
        raise UVMDataValidationError("Cannot train on an empty dataloader (0 samples).")

    return total_loss / total_samples, total_correct / total_samples


def train_one_epoch(
    model: UVMModule,
    criterion: CrossEntropyLoss,
    optimizer: Optimizer,
    dataloader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: str | torch.device | None = None,
    *,
    grad_clip_max_norm: float | None = None,
    grad_clip_norm_type: float = 2.0,
    grad_clip_value: float | None = None,
) -> tuple[float, float]:
    """Run one full training epoch over ``dataloader``.

    Returns:
        Tuple of ``(mean_train_loss, train_accuracy)``.

    Raises:
        UVMDataValidationError: If ``dataloader`` yields zero samples.
    """
    target_device = ensure_module_device(model, device)
    return _run_epoch_batches(
        model,
        criterion,
        optimizer,
        dataloader,
        target_device=target_device,
        grad_clip_max_norm=grad_clip_max_norm,
        grad_clip_norm_type=grad_clip_norm_type,
        grad_clip_value=grad_clip_value,
    )


class Trainer:
    """Coordinates multi-epoch training, LR scheduling, clipping, history, and callbacks."""

    def __init__(
        self,
        model: UVMModule,
        criterion: CrossEntropyLoss,
        optimizer: Optimizer,
        device: str | torch.device | None = None,
        *,
        scheduler: LRScheduler | None = None,
        scheduler_step_on: str = "epoch",
        grad_clip_max_norm: float | None = None,
        grad_clip_norm_type: float = 2.0,
        grad_clip_value: float | None = None,
        callbacks: Iterable[Callback] | None = None,
    ) -> None:
        if scheduler is not None:
            if not isinstance(scheduler, LRScheduler):
                raise UVMConfigError(
                    f"scheduler must be an LRScheduler or None, got {type(scheduler).__name__}."
                )
            if scheduler.optimizer is not optimizer:
                raise UVMConfigError(
                    "Attached scheduler must target the same Optimizer instance passed to Trainer."
                )
        if scheduler_step_on not in {"epoch", "batch"}:
            raise UVMConfigError(
                f"scheduler_step_on must be 'epoch' or 'batch', got {scheduler_step_on!r}."
            )
        if grad_clip_max_norm is not None:
            if isinstance(grad_clip_max_norm, bool) or not isinstance(
                grad_clip_max_norm, (int, float)
            ):
                raise UVMConfigError("grad_clip_max_norm must be a finite float >= 0.")
            if not math.isfinite(float(grad_clip_max_norm)) or float(grad_clip_max_norm) < 0.0:
                raise UVMConfigError("grad_clip_max_norm must be finite and >= 0.")
        if grad_clip_value is not None:
            if isinstance(grad_clip_value, bool) or not isinstance(grad_clip_value, (int, float)):
                raise UVMConfigError("grad_clip_value must be a finite float >= 0.")
            if not math.isfinite(float(grad_clip_value)) or float(grad_clip_value) < 0.0:
                raise UVMConfigError("grad_clip_value must be finite and >= 0.")

        self.device = resolve_device(device)
        self.model = model.to(self.device)
        self.criterion = criterion
        self.optimizer = optimizer.to(self.device)
        self.scheduler = scheduler
        self.scheduler_step_on = scheduler_step_on
        self.grad_clip_max_norm = (
            float(grad_clip_max_norm) if grad_clip_max_norm is not None else None
        )
        self.grad_clip_norm_type = float(grad_clip_norm_type)
        self.grad_clip_value = float(grad_clip_value) if grad_clip_value is not None else None
        self.callbacks = CallbackList(callbacks)

    def fit(
        self,
        train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
        epochs: int,
        val_loader: Iterable[tuple[torch.Tensor, torch.Tensor]] | None = None,
        *,
        history: TrainingHistory | None = None,
        start_epoch: int = 1,
        custom_metric_fn: Callable[[EpochMetrics], Mapping[str, float]] | None = None,
        history_metadata: Mapping[str, Any] | None = None,
    ) -> TrainingHistory:
        """Train the model for ``epochs`` epochs and return structured ``TrainingHistory``."""
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
            raise UVMConfigError(f"epochs must be a positive int, got {epochs!r}.")
        if isinstance(start_epoch, bool) or not isinstance(start_epoch, int) or start_epoch <= 0:
            raise UVMConfigError(f"start_epoch must be a positive int, got {start_epoch!r}.")

        active_history = (
            history if history is not None else TrainingHistory(metadata=history_metadata)
        )
        final_epoch = start_epoch + epochs - 1
        context = CallbackContext(
            model=self.model,
            optimizer=self.optimizer,
            device=self.device,
            total_epochs=final_epoch,
            scheduler=self.scheduler,
            history=active_history,
            current_epoch=start_epoch - 1,
        )

        self.callbacks.on_train_begin(context)
        for epoch_idx in range(start_epoch, final_epoch + 1):
            context.current_epoch = epoch_idx
            self.callbacks.on_epoch_begin(epoch_idx, context)

            epoch_lr = self.optimizer.get_lr()
            t_start = time.perf_counter()
            train_loss, train_acc = _run_epoch_batches(
                self.model,
                self.criterion,
                self.optimizer,
                train_loader,
                target_device=self.device,
                grad_clip_max_norm=self.grad_clip_max_norm,
                grad_clip_norm_type=self.grad_clip_norm_type,
                grad_clip_value=self.grad_clip_value,
                scheduler=self.scheduler,
                scheduler_step_on=self.scheduler_step_on,
                callbacks=self.callbacks,
                context=context,
                epoch_idx=epoch_idx,
            )

            val_loss: float | None = None
            val_acc: float | None = None
            if val_loader is not None:
                val_res = evaluate_classifier(
                    self.model,
                    self.criterion,
                    val_loader,
                    device=self.device,
                )
                val_loss = val_res.loss
                val_acc = val_res.accuracy

            recorded_epoch_lr = (
                self.optimizer.get_lr()
                if self.scheduler is not None and self.scheduler_step_on == "batch"
                else epoch_lr
            )
            duration = time.perf_counter() - t_start
            preliminary = EpochMetrics(
                epoch=epoch_idx,
                train_loss=train_loss,
                train_accuracy=train_acc,
                val_loss=val_loss,
                val_accuracy=val_acc,
                learning_rate=recorded_epoch_lr,
                epoch_duration_seconds=duration,
            )
            extra_custom = custom_metric_fn(preliminary) if custom_metric_fn is not None else None
            recorded = active_history.record(
                epoch_idx,
                train_loss=train_loss,
                train_accuracy=train_acc,
                val_loss=val_loss,
                val_accuracy=val_acc,
                learning_rate=recorded_epoch_lr,
                epoch_duration_seconds=duration,
                custom_metrics=extra_custom,
            )

            if self.scheduler is not None and self.scheduler_step_on == "epoch":
                self.scheduler.step()

            self.callbacks.on_epoch_end(epoch_idx, recorded, context)
            if context.stop_training:
                break

        self.callbacks.on_train_end(context)
        return active_history
