"""Training loop engine for UVM models.

Purpose:
    Execute deterministic forward, loss, finite-check, backward, gradient
    accumulation, optional gradient clipping, and optimizer/scheduler steps across
    epochs for both legacy classification and generic ``TrainableTaskProtocol`` tasks,
    with held-out validation, callback lifecycle hooks, and ``TrainingHistory`` recording.

Public Interfaces:
    ``EpochMetrics``, ``train_one_epoch``, ``Trainer``.

Dependencies:
    ``time``, ``math``, ``collections.abc``, ``torch``, ``uvm.core.*``,
    ``uvm.evaluation.evaluator``, ``uvm.layers.losses``, ``uvm.training.*``.
    Never imports ``uvm.tasks``.

Error Conditions:
    Raises ``UVMConfigError`` for invalid epoch counts, accumulation steps, clipping
    thresholds, task implementations, or scheduler configurations;
    ``UVMDataValidationError`` for empty dataloaders; and ``UVMNumericalError`` on
    non-finite logits, losses, or gradients.

Known Limitations:
    Uses PyTorch autograd ``.backward()`` in ``v0.3.x``. By default, an attached
    ``LRScheduler`` steps once per epoch unless ``scheduler_step_on="batch"`` (where it
    steps once per optimizer update boundary).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch

from uvm.core.contracts import TaskEvalResult, TaskStepResult, TrainableTaskProtocol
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


class _LegacyClassificationTask:
    """Internal ``TrainableTaskProtocol`` adapter preserving Core v0.2 classification."""

    task_name: str = "classification"

    def __init__(self, criterion: CrossEntropyLoss) -> None:
        self.criterion = criterion

    def move_batch_to_device(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inputs, targets = batch
        return (
            move_to_device(inputs, device),
            move_to_device(targets, device),
        )

    def train_step(
        self,
        model: UVMModule,
        batch: tuple[torch.Tensor, torch.Tensor],
    ) -> TaskStepResult:
        inputs, targets = batch
        batch_size = int(targets.shape[0])
        if batch_size == 0:
            dummy_loss = torch.zeros((), dtype=torch.float32, device=inputs.device)
            return TaskStepResult(loss=dummy_loss, batch_size=0, primary_metric=0.0)

        logits = model(inputs)
        assert_finite(logits, name="train_logits")
        loss = self.criterion(logits, targets)
        assert_finite(loss, name="train_loss")

        with torch.no_grad():
            preds = logits.argmax(dim=1)
            batch_correct = int((preds == targets).sum().item())

        return TaskStepResult(
            loss=loss,
            batch_size=batch_size,
            primary_metric=batch_correct / batch_size,
            loss_reduction="mean",
        )

    def evaluate(
        self,
        model: UVMModule,
        dataloader: Iterable[Any],
        device: torch.device,
    ) -> TaskEvalResult:
        res = evaluate_classifier(model, self.criterion, dataloader, device=device)
        return TaskEvalResult(
            loss=res.loss,
            primary_metric_name="accuracy",
            primary_metric_value=res.accuracy,
            metrics={"accuracy": res.accuracy},
            details=res,
        )


def _scale_accumulated_gradients(
    model: UVMModule,
    *,
    gradient_accumulation_steps: int,
    window_samples: int,
    window_steps: int,
    loss_reduction: str,
) -> None:
    """Scale accumulated parameter gradients to match the window reduction objective.

    Mathematical objectives for an active window :math:`W` with :math:`k` steps of
    sizes :math:`n_1, \\dots, n_k` and :math:`N = \\sum_{j=1}^k n_j`:

    - ``"mean"``:
      * when ``gradient_accumulation_steps == 1`` (:math:`k = 1`): backward ran on
        :math:`L_1` directly (already divided by :math:`n_1 = N`), divisor is ``1.0``.
      * when ``gradient_accumulation_steps > 1``: backward ran on :math:`n_j L_j`,
        so dividing by :math:`N` yields :math:`\\frac{1}{N} \\sum_{j=1}^k n_j \\nabla L_j`.
    - ``"sum"``: backward always ran on :math:`S_j = \\sum_{i \\in B_j} \\ell_i`, so
      dividing by :math:`N` (for both ``gradient_accumulation_steps == 1`` and ``> 1``)
      yields :math:`\\frac{1}{N} \\sum_{j=1}^k \\nabla S_j` (identical to ``"mean"``).
    - ``"step_mean"``: backward ran on :math:`L_j`, so dividing by :math:`k` yields
      :math:`\\frac{1}{k} \\sum_{j=1}^k \\nabla L_j`.
    - ``"none"``: caller pre-normalized; no scaling applied (divisor ``1.0``).
    """
    if loss_reduction == "mean":
        divisor = float(window_samples) if gradient_accumulation_steps > 1 else 1.0
    elif loss_reduction == "sum":
        divisor = float(window_samples)
    elif loss_reduction == "step_mean":
        divisor = float(window_steps)
    else:
        return

    if divisor == 1.0:
        return

    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad and param.grad is not None:
                param.grad.div_(divisor)


def _reduction_loss_and_telemetry_terms(
    step_res: TaskStepResult,
) -> tuple[torch.Tensor, float, float]:
    """Return ``(loss_contribution, loss_denominator_weight, metric_weight)`` for one step."""
    batch_weight = float(step_res.batch_size)
    detached = step_res.loss.detach().to(dtype=torch.float64)
    mode = step_res.loss_reduction
    if mode == "mean":
        return detached * batch_weight, batch_weight, batch_weight
    if mode == "sum":
        return detached, batch_weight, batch_weight
    if mode == "step_mean":
        return detached, 1.0, 1.0
    # mode == "none": window loss sums pre-normalized step losses; metrics remain step-averaged
    return detached, 0.0, 1.0


def _finalize_optimizer_step(
    model: UVMModule,
    optimizer: Optimizer,
    *,
    gradient_accumulation_steps: int,
    window_samples: int,
    window_steps: int,
    window_reduction: str,
    window_loss_tensor: torch.Tensor,
    window_loss_denom: float,
    window_metric_weight: float,
    window_primary_sum: float | None,
    window_metrics_sums: dict[str, float],
    batch_idx: int,
    epoch_idx: int,
    grad_clip_max_norm: float | None,
    grad_clip_norm_type: float,
    grad_clip_value: float | None,
    scheduler: LRScheduler | None,
    scheduler_step_on: str,
    callbacks: CallbackList | None,
    context: CallbackContext | None,
) -> None:
    _scale_accumulated_gradients(
        model,
        gradient_accumulation_steps=gradient_accumulation_steps,
        window_samples=window_samples,
        window_steps=window_steps,
        loss_reduction=window_reduction,
    )

    grad_norm_val: float | None = None
    grad_clipped = False
    if grad_clip_max_norm is not None:
        norm_stats: GradNormStats = clip_grad_norm_(
            model.parameters(),
            max_norm=grad_clip_max_norm,
            norm_type=grad_clip_norm_type,
        )
        grad_norm_val = norm_stats.total_norm
        grad_clipped = norm_stats.clipped
    if grad_clip_value is not None:
        val_stats = clip_grad_value_(model.parameters(), clip_value=grad_clip_value)
        grad_clipped = grad_clipped or val_stats.clipped

    current_lr = optimizer.get_lr()
    optimizer.step()

    if scheduler is not None and scheduler_step_on == "batch":
        scheduler.step()

    optimizer.zero_grad(set_to_none=True)

    if context is not None:
        context.global_step += 1
        if callbacks is not None and len(callbacks) > 0:
            loss_div = 1.0 if window_reduction == "none" else window_loss_denom
            window_mean_loss = float((window_loss_tensor / loss_div).item())
            window_primary = (
                window_primary_sum / window_metric_weight
                if window_primary_sum is not None
                else None
            )
            window_metrics = {
                k: v / window_metric_weight for k, v in window_metrics_sums.items()
            }
            callbacks.on_batch_end(
                batch_idx,
                BatchMetrics(
                    epoch=epoch_idx,
                    batch_idx=batch_idx,
                    global_step=context.global_step,
                    batch_size=window_samples,
                    loss=window_mean_loss,
                    accuracy=window_primary,
                    learning_rate=current_lr,
                    grad_norm=grad_norm_val,
                    grad_clipped=grad_clipped,
                    metrics=window_metrics,
                ),
                context,
            )


def _run_epoch_batches(
    model: UVMModule,
    task: TrainableTaskProtocol,
    optimizer: Optimizer,
    dataloader: Iterable[Any],
    *,
    target_device: torch.device,
    gradient_accumulation_steps: int = 1,
    grad_clip_max_norm: float | None = None,
    grad_clip_norm_type: float = 2.0,
    grad_clip_value: float | None = None,
    scheduler: LRScheduler | None = None,
    scheduler_step_on: str = "epoch",
    callbacks: CallbackList | None = None,
    context: CallbackContext | None = None,
    epoch_idx: int = 1,
) -> tuple[float, float | None, dict[str, float]]:
    model.train(True)
    optimizer.zero_grad(set_to_none=True)

    total_loss_tensor = torch.zeros((), dtype=torch.float64, device=target_device)
    total_samples = 0
    total_windows = 0
    total_loss_denom = 0.0
    total_metric_weight = 0.0
    epoch_reduction: str | None = None
    total_primary: float | None = None
    has_missing_primary = False
    metric_sums: dict[str, float] = {}
    metric_keys: frozenset[str] | None = None

    window_steps = 0
    window_samples = 0
    window_loss_denom = 0.0
    window_metric_weight = 0.0
    window_reduction: str | None = None
    window_loss_tensor = torch.zeros((), dtype=torch.float64, device=target_device)
    window_primary_sum: float | None = None
    window_metrics_sums: dict[str, float] = {}
    last_active_batch_idx = -1

    for batch_idx, raw_batch in enumerate(dataloader):
        if callbacks is not None and context is not None:
            callbacks.on_batch_begin(batch_idx, context)

        dev_batch = task.move_batch_to_device(raw_batch, target_device)
        step_res = task.train_step(model, dev_batch)
        if not isinstance(step_res, TaskStepResult):
            raise UVMConfigError(
                f"train_step() must return TaskStepResult, got {type(step_res).__name__}."
            )
        batch_size = step_res.batch_size
        if batch_size == 0:
            continue

        if epoch_reduction is None:
            epoch_reduction = step_res.loss_reduction
        elif step_res.loss_reduction != epoch_reduction:
            raise UVMConfigError(
                f"Inconsistent TaskStepResult.loss_reduction within epoch {epoch_idx}: "
                f"expected {epoch_reduction!r}, got {step_res.loss_reduction!r}."
            )
        window_reduction = step_res.loss_reduction

        loss_to_backward = (
            step_res.loss * float(batch_size)
            if gradient_accumulation_steps > 1 and step_res.loss_reduction == "mean"
            else step_res.loss
        )
        loss_to_backward.backward()  # type: ignore[no-untyped-call]

        loss_contrib, loss_weight, metric_weight = _reduction_loss_and_telemetry_terms(step_res)
        total_loss_tensor = total_loss_tensor + loss_contrib
        window_loss_tensor = window_loss_tensor + loss_contrib
        total_samples += batch_size
        window_samples += batch_size
        window_steps += 1
        total_loss_denom += loss_weight
        window_loss_denom += loss_weight
        total_metric_weight += metric_weight
        window_metric_weight += metric_weight
        last_active_batch_idx = batch_idx

        if step_res.primary_metric is None:
            has_missing_primary = True
            total_primary = None
            window_primary_sum = None
        elif not has_missing_primary:
            delta_prim = step_res.primary_metric * metric_weight
            total_primary = delta_prim if total_primary is None else (total_primary + delta_prim)
            window_primary_sum = (
                delta_prim
                if window_primary_sum is None
                else (window_primary_sum + delta_prim)
            )

        step_keys = frozenset(step_res.metrics.keys())
        if metric_keys is None:
            metric_keys = step_keys
        elif step_keys != metric_keys:
            raise UVMConfigError(
                f"Inconsistent TaskStepResult.metrics keys at batch {batch_idx}: "
                f"expected {sorted(metric_keys)}, got {sorted(step_keys)}."
            )
        for m_key, m_val in step_res.metrics.items():
            weighted = float(m_val) * metric_weight
            metric_sums[m_key] = metric_sums.get(m_key, 0.0) + weighted
            window_metrics_sums[m_key] = window_metrics_sums.get(m_key, 0.0) + weighted

        if window_steps == gradient_accumulation_steps:
            _finalize_optimizer_step(
                model,
                optimizer,
                gradient_accumulation_steps=gradient_accumulation_steps,
                window_samples=window_samples,
                window_steps=window_steps,
                window_reduction=window_reduction,
                window_loss_tensor=window_loss_tensor,
                window_loss_denom=window_loss_denom,
                window_metric_weight=window_metric_weight,
                window_primary_sum=window_primary_sum,
                window_metrics_sums=window_metrics_sums,
                batch_idx=batch_idx,
                epoch_idx=epoch_idx,
                grad_clip_max_norm=grad_clip_max_norm,
                grad_clip_norm_type=grad_clip_norm_type,
                grad_clip_value=grad_clip_value,
                scheduler=scheduler,
                scheduler_step_on=scheduler_step_on,
                callbacks=callbacks,
                context=context,
            )
            total_windows += 1
            window_steps = 0
            window_samples = 0
            window_loss_denom = 0.0
            window_metric_weight = 0.0
            window_reduction = None
            window_loss_tensor = torch.zeros((), dtype=torch.float64, device=target_device)
            window_primary_sum = None
            window_metrics_sums = {}

    if total_samples == 0:
        raise UVMDataValidationError("Cannot train on an empty dataloader (0 samples).")

    if window_steps > 0:
        assert window_reduction is not None
        _finalize_optimizer_step(
            model,
            optimizer,
            gradient_accumulation_steps=gradient_accumulation_steps,
            window_samples=window_samples,
            window_steps=window_steps,
            window_reduction=window_reduction,
            window_loss_tensor=window_loss_tensor,
            window_loss_denom=window_loss_denom,
            window_metric_weight=window_metric_weight,
            window_primary_sum=window_primary_sum,
            window_metrics_sums=window_metrics_sums,
            batch_idx=last_active_batch_idx,
            epoch_idx=epoch_idx,
            grad_clip_max_norm=grad_clip_max_norm,
            grad_clip_norm_type=grad_clip_norm_type,
            grad_clip_value=grad_clip_value,
            scheduler=scheduler,
            scheduler_step_on=scheduler_step_on,
            callbacks=callbacks,
            context=context,
        )
        total_windows += 1

    loss_denom = float(total_windows) if epoch_reduction == "none" else total_loss_denom
    mean_loss = float((total_loss_tensor / loss_denom).item())
    mean_primary = (
        total_primary / total_metric_weight
        if total_primary is not None and not has_missing_primary
        else None
    )
    mean_metrics = {k: v / total_metric_weight for k, v in metric_sums.items()}
    return mean_loss, mean_primary, mean_metrics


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
    gradient_accumulation_steps: int = 1,
) -> tuple[float, float]:
    """Run one full training epoch over a classification ``dataloader``.

    Returns:
        Tuple of ``(mean_train_loss, train_accuracy)``.

    Raises:
        UVMDataValidationError: If ``dataloader`` yields zero samples.
    """
    if (
        isinstance(gradient_accumulation_steps, bool)
        or not isinstance(gradient_accumulation_steps, int)
        or gradient_accumulation_steps <= 0
    ):
        raise UVMConfigError(
            "gradient_accumulation_steps must be a positive int, got "
            f"{gradient_accumulation_steps!r}."
        )
    target_device = ensure_module_device(model, device)
    legacy_task = _LegacyClassificationTask(criterion)
    mean_loss, mean_acc, _ = _run_epoch_batches(
        model,
        legacy_task,
        optimizer,
        dataloader,
        target_device=target_device,
        gradient_accumulation_steps=gradient_accumulation_steps,
        grad_clip_max_norm=grad_clip_max_norm,
        grad_clip_norm_type=grad_clip_norm_type,
        grad_clip_value=grad_clip_value,
    )
    return mean_loss, 0.0 if mean_acc is None else mean_acc


class Trainer:
    """Coordinates multi-epoch training, accumulation, scheduling, clipping, and callbacks."""

    def __init__(
        self,
        model: UVMModule,
        criterion: CrossEntropyLoss | None = None,
        optimizer: Optimizer | None = None,
        device: str | torch.device | None = None,
        *,
        task: TrainableTaskProtocol | None = None,
        gradient_accumulation_steps: int = 1,
        scheduler: LRScheduler | None = None,
        scheduler_step_on: str = "epoch",
        grad_clip_max_norm: float | None = None,
        grad_clip_norm_type: float = 2.0,
        grad_clip_value: float | None = None,
        callbacks: Iterable[Callback] | None = None,
    ) -> None:
        if optimizer is None or not isinstance(optimizer, Optimizer):
            raise UVMConfigError(
                f"Trainer requires a UVM Optimizer instance, got {type(optimizer).__name__}."
            )
        if task is not None and criterion is not None:
            raise UVMConfigError(
                "Pass either 'criterion' (legacy classification) or 'task' "
                "(TrainableTaskProtocol), not both."
            )
        if task is None and criterion is None:
            raise UVMConfigError(
                "Trainer requires either 'criterion' (CrossEntropyLoss) or "
                "'task' (TrainableTaskProtocol)."
            )
        if task is not None and not isinstance(task, TrainableTaskProtocol):
            raise UVMConfigError(
                f"task must satisfy TrainableTaskProtocol, got {type(task).__name__}."
            )
        if (
            isinstance(gradient_accumulation_steps, bool)
            or not isinstance(gradient_accumulation_steps, int)
            or gradient_accumulation_steps <= 0
        ):
            raise UVMConfigError(
                "gradient_accumulation_steps must be a positive int, got "
                f"{gradient_accumulation_steps!r}."
            )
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
        self._uses_custom_task: bool = task is not None
        if task is not None:
            self.task: TrainableTaskProtocol = task
        else:
            assert criterion is not None
            self.task = _LegacyClassificationTask(criterion)
        self.optimizer = optimizer.to(self.device)
        self.gradient_accumulation_steps = gradient_accumulation_steps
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
        train_loader: Iterable[Any],
        epochs: int,
        val_loader: Iterable[Any] | None = None,
        *,
        history: TrainingHistory | None = None,
        start_epoch: int = 1,
        start_global_step: int = 0,
        custom_metric_fn: Callable[[EpochMetrics], Mapping[str, float]] | None = None,
        history_metadata: Mapping[str, Any] | None = None,
    ) -> TrainingHistory:
        """Train the model for ``epochs`` epochs and return structured ``TrainingHistory``.

        ``EpochMetrics.learning_rate`` consistently records the optimizer group-0
        learning rate in effect at the start of each epoch (prior to any intra-epoch
        ``scheduler_step_on="batch"`` steps or end-of-epoch ``"epoch"`` step),
        matching ``BatchMetrics.learning_rate``'s pre-step convention.
        """
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
            raise UVMConfigError(f"epochs must be a positive int, got {epochs!r}.")
        if isinstance(start_epoch, bool) or not isinstance(start_epoch, int) or start_epoch <= 0:
            raise UVMConfigError(f"start_epoch must be a positive int, got {start_epoch!r}.")
        if (
            isinstance(start_global_step, bool)
            or not isinstance(start_global_step, int)
            or start_global_step < 0
        ):
            raise UVMConfigError(
                f"start_global_step must be a non-negative int, got {start_global_step!r}."
            )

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
            global_step=start_global_step,
            callbacks=self.callbacks,
        )

        self.callbacks.on_train_begin(context)
        for epoch_idx in range(start_epoch, final_epoch + 1):
            context.current_epoch = epoch_idx
            set_epoch_fn = getattr(train_loader, "set_epoch", None)
            if callable(set_epoch_fn):
                set_epoch_fn(epoch_idx - 1)
            self.callbacks.on_epoch_begin(epoch_idx, context)

            epoch_lr = self.optimizer.get_lr()
            t_start = time.perf_counter()
            train_loss, train_acc, train_metrics = _run_epoch_batches(
                self.model,
                self.task,
                self.optimizer,
                train_loader,
                target_device=self.device,
                gradient_accumulation_steps=self.gradient_accumulation_steps,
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
            val_metrics: dict[str, float] | None = None
            if val_loader is not None:
                val_eval = self.task.evaluate(self.model, val_loader, self.device)
                if not isinstance(val_eval, TaskEvalResult):
                    raise UVMConfigError(
                        f"evaluate() must return TaskEvalResult, got {type(val_eval).__name__}."
                    )
                val_loss = val_eval.loss
                if self._uses_custom_task:
                    val_metrics = dict(val_eval.metrics)
                    val_metrics.setdefault(
                        val_eval.primary_metric_name, val_eval.primary_metric_value
                    )
                    if val_eval.primary_metric_name == "accuracy":
                        val_acc = val_eval.primary_metric_value
                else:
                    val_acc = val_eval.primary_metric_value

            # Consistently record the group-0 LR active at epoch entry (pre-step) for both
            # scheduler_step_on="epoch" and scheduler_step_on="batch".
            recorded_epoch_lr = epoch_lr
            duration = time.perf_counter() - t_start
            preliminary = EpochMetrics(
                epoch=epoch_idx,
                train_loss=train_loss,
                train_accuracy=train_acc,
                val_loss=val_loss,
                val_accuracy=val_acc,
                learning_rate=recorded_epoch_lr,
                epoch_duration_seconds=duration,
                train_metrics=dict(train_metrics),
                val_metrics=dict(val_metrics or {}),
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
                train_metrics=train_metrics if train_metrics else None,
                val_metrics=val_metrics,
                custom_metrics=extra_custom,
            )

            if self.scheduler is not None and self.scheduler_step_on == "epoch":
                self.scheduler.step()

            self.callbacks.on_epoch_end(epoch_idx, recorded, context)
            if context.stop_training:
                break

        self.callbacks.on_train_end(context)
        return active_history
