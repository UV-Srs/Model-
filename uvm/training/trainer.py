"""Training loop engine for UVM models.

Purpose:
    Execute deterministic forward, loss, finite-check, backward, and optimizer steps
    across epochs with optional held-out validation evaluation.

Public Interfaces:
    ``EpochMetrics``, ``train_one_epoch``, ``Trainer``.

Dependencies:
    ``torch``, ``uvm.core.*``, ``uvm.evaluation.evaluator``, ``uvm.layers.losses``,
    ``uvm.training.optimizers``.

Error Conditions:
    Raises ``UVMConfigError`` for non-positive ``epochs``, ``UVMDataValidationError`` for
    empty dataloaders, and ``UVMNumericalError`` on non-finite logits or losses.

Known Limitations:
    Uses ``loss.backward()`` via PyTorch autograd in ``v0.1.0``; callbacks, schedulers,
    and gradient clipping are scheduled for ``UVM Core v0.2``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch

from uvm.core.device import ensure_module_device, move_to_device, resolve_device
from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.module import UVMModule
from uvm.core.validation import assert_finite
from uvm.evaluation.evaluator import evaluate_classifier
from uvm.layers.losses import CrossEntropyLoss
from uvm.training.optimizers import Optimizer


@dataclass(frozen=True)
class EpochMetrics:
    """Metrics recorded after completing a training epoch."""

    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float | None = None
    val_accuracy: float | None = None


def train_one_epoch(
    model: UVMModule,
    criterion: CrossEntropyLoss,
    optimizer: Optimizer,
    dataloader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: str | torch.device | None = None,
) -> tuple[float, float]:
    """Run one full training epoch over ``dataloader``.

    Returns:
        Tuple of ``(mean_train_loss, train_accuracy)``.

    Raises:
        UVMDataValidationError: If ``dataloader`` yields zero samples.
    """
    target_device = ensure_module_device(model, device)
    model.train(True)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for inputs, targets in dataloader:
        inputs = move_to_device(inputs, target_device)
        targets = move_to_device(targets, target_device)
        batch_size = int(targets.shape[0])
        if batch_size == 0:
            continue

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        assert_finite(logits, name="train_logits")
        loss = criterion(logits, targets)
        assert_finite(loss, name="train_loss")

        loss.backward()
        optimizer.step()

        with torch.no_grad():
            preds = logits.argmax(dim=1)
            total_correct += int((preds == targets).sum().item())
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

    if total_samples == 0:
        raise UVMDataValidationError("Cannot train on an empty dataloader (0 samples).")

    return total_loss / total_samples, total_correct / total_samples


class Trainer:
    """Coordinates multi-epoch training and optional held-out validation."""

    def __init__(
        self,
        model: UVMModule,
        criterion: CrossEntropyLoss,
        optimizer: Optimizer,
        device: str | torch.device | None = None,
    ) -> None:
        self.device = resolve_device(device)
        self.model = model.to(self.device)
        self.criterion = criterion
        self.optimizer = optimizer.to(self.device)

    def fit(
        self,
        train_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
        epochs: int,
        val_loader: Iterable[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> list[EpochMetrics]:
        """Train the model for ``epochs`` epochs and return per-epoch metrics."""
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs <= 0:
            raise UVMConfigError(f"epochs must be a positive int, got {epochs!r}.")

        history: list[EpochMetrics] = []
        for epoch_idx in range(1, epochs + 1):
            train_loss, train_acc = train_one_epoch(
                self.model,
                self.criterion,
                self.optimizer,
                train_loader,
                device=self.device,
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

            history.append(
                EpochMetrics(
                    epoch=epoch_idx,
                    train_loss=train_loss,
                    train_accuracy=train_acc,
                    val_loss=val_loss,
                    val_accuracy=val_acc,
                )
            )
        return history
