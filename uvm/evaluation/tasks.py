"""Task adapters and schema-validated legacy classification execution.

Purpose:
    Provide ``LegacyClassificationTask`` as a standalone task adapter implementing
    ``TrainableTaskProtocol``, ``SchemaAwareTaskProtocol``, and ``RNGScopedTaskProtocol``
    inside ``uvm.evaluation`` without creating circular imports with ``uvm.training``.

Public Interfaces:
    - ``LegacyClassificationTask``

Dependencies:
    ``collections.abc``, ``typing``, ``torch``, ``uvm.core.*``,
    ``uvm.evaluation.evaluator``, ``uvm.layers.losses``.
    Never imports ``uvm.training``.

Error Conditions:
    Raises ``UVMConfigError`` on invalid criterion, RNG context, or incompatible
    ``OutputSchema`` / ``ClassVocabulary`` contracts; ``UVMShapeError`` on
    class-dimension mismatches against a bound vocabulary; ``UVMNumericalError`` on
    non-finite logits or losses.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch

from uvm.core.contracts import TaskEvalResult, TaskStepResult
from uvm.core.device import move_to_device
from uvm.core.exceptions import UVMConfigError, UVMShapeError
from uvm.core.module import UVMModule
from uvm.core.reproducibility import ScopedRNGContext
from uvm.core.schema import ClassVocabulary, OutputSchema
from uvm.core.validation import assert_finite
from uvm.evaluation.evaluator import evaluate_classifier
from uvm.layers.losses import CrossEntropyLoss


class LegacyClassificationTask:
    """``TrainableTaskProtocol`` adapter for single-label logits classification.

    Preserves Core v0.2 legacy classification behavior when ``output_schema=None``,
    and enforces strict legacy classification schema validation when an
    ``OutputSchema`` is bound.
    """

    task_name: str = "classification"

    def __init__(
        self,
        criterion: CrossEntropyLoss,
        *,
        output_schema: OutputSchema | None = None,
        rng_context: ScopedRNGContext | None = None,
    ) -> None:
        if criterion is None or not callable(criterion):
            raise UVMConfigError(
                f"LegacyClassificationTask requires a callable loss criterion, "
                f"got {type(criterion).__name__}."
            )
        self.criterion = criterion
        self._output_schema: OutputSchema | None = None
        if output_schema is not None:
            self.validate_output_schema(output_schema)
            self._output_schema = output_schema

        self._rng_context: ScopedRNGContext | None = None
        if rng_context is not None:
            self.bind_rng_context(rng_context)

    @property
    def output_schema(self) -> OutputSchema | None:
        """Return the validated ``OutputSchema`` bound to this task, if any."""
        return self._output_schema

    @property
    def rng_context(self) -> ScopedRNGContext | None:
        """Return the active isolated ``ScopedRNGContext``, if bound."""
        return self._rng_context

    def bind_rng_context(self, rng_context: ScopedRNGContext | None) -> None:
        """Attach or clear the isolated ``ScopedRNGContext`` for this task."""
        if rng_context is not None and not isinstance(rng_context, ScopedRNGContext):
            raise UVMConfigError(
                "rng_context must be a ScopedRNGContext or None, "
                f"got {type(rng_context).__name__}."
            )
        self._rng_context = rng_context

    def validate_output_schema(self, schema: OutputSchema) -> None:
        """Verify that ``schema`` matches strict legacy classification requirements."""
        if not isinstance(schema, OutputSchema):
            raise UVMConfigError(
                f"output_schema must be an OutputSchema instance, got {type(schema).__name__}."
            )
        if schema.schema_hash != schema.compute_hash():
            raise UVMConfigError(
                "OutputSchema hash verification failed (tampered or inconsistent schema)."
            )
        if schema.schema_version != 1:
            raise UVMConfigError(
                f"LegacyClassificationTask requires schema_version == 1, "
                f"got {schema.schema_version!r}."
            )
        if schema.task_type != "classification":
            raise UVMConfigError(
                f"LegacyClassificationTask requires task_type == 'classification', "
                f"got {schema.task_type!r}."
            )
        if schema.output_kind != "categorical":
            raise UVMConfigError(
                f"LegacyClassificationTask requires output_kind == 'categorical', "
                f"got {schema.output_kind!r}."
            )
        if schema.fields != ("logits",):
            raise UVMConfigError(
                f"LegacyClassificationTask requires fields == ('logits',), "
                f"got {schema.fields!r}."
            )
        if schema.units:
            raise UVMConfigError(
                f"LegacyClassificationTask requires empty units, got {dict(schema.units)!r}."
            )
        if schema.vocabulary is None or not isinstance(schema.vocabulary, ClassVocabulary):
            raise UVMConfigError(
                "LegacyClassificationTask requires a non-None ClassVocabulary when an "
                "OutputSchema is specified."
            )
        if schema.vocabulary.vocabulary_hash != schema.vocabulary.compute_hash():
            raise UVMConfigError(
                "ClassVocabulary hash verification failed inside OutputSchema."
            )

    def move_batch_to_device(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Transfer ``(inputs, targets)`` batch tensors onto ``device``."""
        inputs, targets = batch
        return (
            move_to_device(inputs, device),
            move_to_device(targets, device),
        )

    def _validate_logits_against_schema(self, logits: torch.Tensor) -> None:
        if self._output_schema is None or self._output_schema.vocabulary is None:
            return
        expected_classes = self._output_schema.vocabulary.num_classes
        if logits.ndim != 2 or int(logits.shape[1]) != expected_classes:
            raise UVMShapeError(
                f"Model output logits shape {tuple(logits.shape)} is incompatible with "
                f"OutputSchema vocabulary num_classes={expected_classes} "
                f"(expected (N, {expected_classes}))."
            )

    def train_step(
        self,
        model: UVMModule,
        batch: tuple[torch.Tensor, torch.Tensor],
    ) -> TaskStepResult:
        """Compute forward logits, cross-entropy loss, and classification accuracy."""
        inputs, targets = batch
        batch_size = int(targets.shape[0])
        if batch_size == 0:
            dummy_loss = torch.zeros((), dtype=torch.float32, device=inputs.device)
            return TaskStepResult(loss=dummy_loss, batch_size=0, primary_metric=0.0)

        logits = model(inputs)
        assert_finite(logits, name="train_logits")
        self._validate_logits_against_schema(logits)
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
        """Evaluate ``model`` across ``dataloader`` and return structured ``TaskEvalResult``."""
        expected_classes = (
            self._output_schema.vocabulary.num_classes
            if self._output_schema is not None and self._output_schema.vocabulary is not None
            else None
        )
        res = evaluate_classifier(
            model,
            self.criterion,
            dataloader,
            device=device,
            expected_num_classes=expected_classes,
        )
        return TaskEvalResult(
            loss=res.loss,
            primary_metric_name="accuracy",
            primary_metric_value=res.accuracy,
            metrics={"accuracy": res.accuracy},
            details=res,
        )
