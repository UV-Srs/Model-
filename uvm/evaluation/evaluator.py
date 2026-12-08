"""Classification evaluation runner for UVM models.

Purpose:
    Evaluate held-out classification datasets in ``eval()`` mode under ``torch.no_grad()``
    while preserving the model's prior ``training`` state and reporting per-class metrics.

Public Interfaces:
    ``EvaluationResult``, ``evaluate_classifier``.

Dependencies:
    ``dataclasses``, ``torch``, ``uvm.core.*``, ``uvm.layers.losses``.

Error Conditions:
    Raises ``UVMDataValidationError`` if the dataloader yields zero samples, and
    ``UVMNumericalError`` on non-finite evaluation logits or losses.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch

from uvm.core.device import ensure_module_device, move_to_device
from uvm.core.exceptions import UVMConfigError, UVMDataValidationError, UVMShapeError
from uvm.core.module import UVMModule
from uvm.core.validation import assert_finite
from uvm.layers.losses import CrossEntropyLoss


@dataclass(frozen=True)
class EvaluationResult:
    """Structured evaluation metrics for classification tasks."""

    loss: float
    accuracy: float
    num_samples: int
    per_class_accuracy: dict[int, float]


def evaluate_classifier(
    model: UVMModule,
    criterion: CrossEntropyLoss,
    dataloader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    device: str | torch.device | None = None,
    *,
    expected_num_classes: int | None = None,
) -> EvaluationResult:
    """Evaluate a classification model over ``dataloader`` without gradient tracking.

    Args:
        model: UVM model returning logits of shape ``(N, C)``.
        criterion: Loss module computing scalar batch loss.
        dataloader: Iterable yielding ``(inputs, targets)`` tensor pairs.
        device: Optional device override; defaults to auto-resolved device.

    Returns:
        ``EvaluationResult`` with weighted mean loss, overall accuracy, sample count,
        and per-class accuracy breakdown.

    Raises:
        UVMDataValidationError: If ``dataloader`` yields zero samples.
    """
    if expected_num_classes is not None and (
        isinstance(expected_num_classes, bool)
        or not isinstance(expected_num_classes, int)
        or expected_num_classes <= 0
    ):
        raise UVMConfigError(
            f"expected_num_classes must be a positive int or None, got {expected_num_classes!r}."
        )
    target_device = ensure_module_device(model, device)
    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    class_correct: dict[int, int] = {}
    class_total: dict[int, int] = {}

    try:
        with torch.no_grad():
            for inputs, targets in dataloader:
                inputs = move_to_device(inputs, target_device)
                targets = move_to_device(targets, target_device)
                batch_size = int(targets.shape[0])
                if batch_size == 0:
                    continue

                logits = model(inputs)
                assert_finite(logits, name="eval_logits")
                if expected_num_classes is not None and (
                    logits.ndim != 2 or int(logits.shape[1]) != expected_num_classes
                ):
                    raise UVMShapeError(
                        f"Eval logits shape {tuple(logits.shape)} does not match "
                        f"expected num_classes={expected_num_classes}."
                    )
                loss = criterion(logits, targets)
                assert_finite(loss, name="eval_loss")

                preds = logits.argmax(dim=1)
                matches = preds == targets
                total_loss += float(loss.item()) * batch_size
                total_correct += int(matches.sum().item())
                total_samples += batch_size

                for cls_idx in torch.unique(targets).tolist():
                    cls_id = int(cls_idx)
                    mask = targets == cls_id
                    class_total[cls_id] = class_total.get(cls_id, 0) + int(mask.sum().item())
                    class_correct[cls_id] = class_correct.get(cls_id, 0) + int(
                        matches[mask].sum().item()
                    )
    finally:
        model.train(was_training)

    if total_samples == 0:
        raise UVMDataValidationError("Cannot evaluate on an empty dataloader (0 samples).")

    per_class = {
        cls_id: class_correct.get(cls_id, 0) / total
        for cls_id, total in sorted(class_total.items())
    }
    return EvaluationResult(
        loss=total_loss / total_samples,
        accuracy=total_correct / total_samples,
        num_samples=total_samples,
        per_class_accuracy=per_class,
    )
