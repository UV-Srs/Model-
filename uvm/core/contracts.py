"""Task-agnostic training and evaluation contracts for UVM Core.

Purpose:
    Decouple ``uvm.training`` from concrete downstream task implementations
    (classification, detection, segmentation, measurement, etc.) via lower-tier
    structural typing and strictly validated result value objects.

Public Interfaces:
    - ``LOSS_REDUCTION_MODES``
    - ``TaskStepResult``
    - ``TaskEvalResult``
    - ``TrainableTaskProtocol``

Dependencies:
    ``math``, ``collections.abc``, ``dataclasses``, ``typing``, ``torch``,
    ``uvm.core.exceptions``, ``uvm.core.module``.
    Never imports ``uvm.training`` or ``uvm.tasks``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch

from uvm.core.exceptions import UVMConfigError, UVMNumericalError
from uvm.core.module import UVMModule

if TYPE_CHECKING:
    from uvm.core.reproducibility import ScopedRNGContext
    from uvm.core.schema import OutputSchema
    from uvm.core.specs import ModelSpec

LOSS_REDUCTION_MODES: tuple[str, ...] = ("mean", "sum", "step_mean", "none")


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise UVMConfigError(f"{name} must be a non-negative integer, got {value!r}.")
    return value


def _validate_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UVMConfigError(f"{name} must be numeric, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise UVMNumericalError(f"{name} must be finite, got {value!r}.")
    return fval


def _validate_metrics_map(metrics: Mapping[str, float], section: str) -> dict[str, float]:
    if not isinstance(metrics, Mapping):
        raise UVMConfigError(
            f"{section} must be a Mapping[str, float], got {type(metrics).__name__}."
        )
    cleaned: dict[str, float] = {}
    for key, val in metrics.items():
        if not isinstance(key, str) or not key.strip():
            raise UVMConfigError(f"{section} keys must be non-empty strings, got {key!r}.")
        cleaned[key] = _validate_finite_float(val, f"{section}[{key!r}]")
    return cleaned


@dataclass(frozen=True)
class TaskStepResult:
    """Validated output contract returned by ``TrainableTaskProtocol.train_step``.

    Attributes:
        loss: Scalar floating-point differentiable loss tensor.
        batch_size: Non-negative sample count in this micro-batch.
        primary_metric: Optional scalar primary metric (e.g., classification accuracy).
            Must remain ``None`` for tasks without a batch-level primary metric.
        metrics: Optional mapping of finite auxiliary scalar metrics (e.g. ``loss_cls``).
        loss_reduction: Normalization basis of ``loss`` used by gradient accumulation
            and reported window/epoch loss metrics:

            - ``"mean"``: ``loss`` is the mean over ``batch_size`` ($n_j$) samples.
              Effective window objective is $\\frac{1}{N_W}\\sum_{j \\in W} n_j L_j$
              ($N_W = \\sum_{j \\in W} n_j$), invariant to micro-batch splitting.
            - ``"sum"``: ``loss`` is the un-normalized sum over ``batch_size`` ($n_j$)
              samples ($S_j = \\sum_{i \\in B_j} \\ell_i$). ``Trainer`` divides both
              accumulated gradients and summed losses by $N_W$ regardless of
              ``gradient_accumulation_steps`` (matching ``"mean"``).
            - ``"step_mean"``: each active micro-batch step receives equal weight $1/k_W$
              ($k_W$ active steps in window $W$); gradients and reported losses average
              equally across steps ($\\frac{1}{k_W}\\sum_{j \\in W} L_j$).
            - ``"none"``: ``loss`` is pre-normalized by the caller; ``Trainer`` applies
              no loss multiplier or gradient divisor ($\\sum_{j \\in W} L_j$ per update).
    """

    loss: torch.Tensor
    batch_size: int
    primary_metric: float | None = None
    metrics: Mapping[str, float] = field(default_factory=dict)
    loss_reduction: str = "mean"

    def __post_init__(self) -> None:
        if not isinstance(self.loss, torch.Tensor):
            raise UVMConfigError(
                f"TaskStepResult.loss must be a torch.Tensor, got {type(self.loss).__name__}."
            )
        if not self.loss.is_floating_point():
            raise UVMConfigError(
                f"TaskStepResult.loss must be a floating-point tensor, got {self.loss.dtype}."
            )
        if self.loss.numel() != 1:
            raise UVMConfigError(
                f"TaskStepResult.loss must be a scalar tensor (numel == 1), "
                f"got shape {tuple(self.loss.shape)}."
            )
        if not bool(torch.all(torch.isfinite(self.loss)).item()):
            raise UVMNumericalError("TaskStepResult.loss contains NaN or Inf.")

        b_size = _validate_non_negative_int(self.batch_size, "TaskStepResult.batch_size")
        if self.loss_reduction not in LOSS_REDUCTION_MODES:
            raise UVMConfigError(
                f"TaskStepResult.loss_reduction must be one of {LOSS_REDUCTION_MODES}, "
                f"got {self.loss_reduction!r}."
            )

        primary_val: float | None = None
        if self.primary_metric is not None:
            primary_val = _validate_finite_float(
                self.primary_metric, "TaskStepResult.primary_metric"
            )

        cleaned_metrics = _validate_metrics_map(self.metrics, "TaskStepResult.metrics")
        object.__setattr__(self, "batch_size", b_size)
        object.__setattr__(self, "primary_metric", primary_val)
        object.__setattr__(self, "metrics", cleaned_metrics)


@dataclass(frozen=True)
class TaskEvalResult:
    """Validated output contract returned by ``TrainableTaskProtocol.evaluate``."""

    loss: float
    primary_metric_name: str
    primary_metric_value: float
    metrics: Mapping[str, float] = field(default_factory=dict)
    details: Any = None

    def __post_init__(self) -> None:
        loss_val = _validate_finite_float(self.loss, "TaskEvalResult.loss")
        if not isinstance(self.primary_metric_name, str) or not self.primary_metric_name.strip():
            raise UVMConfigError(
                "TaskEvalResult.primary_metric_name must be a non-empty string."
            )
        prim_val = _validate_finite_float(
            self.primary_metric_value, "TaskEvalResult.primary_metric_value"
        )
        cleaned_metrics = _validate_metrics_map(self.metrics, "TaskEvalResult.metrics")
        object.__setattr__(self, "loss", loss_val)
        object.__setattr__(self, "primary_metric_name", self.primary_metric_name.strip())
        object.__setattr__(self, "primary_metric_value", prim_val)
        object.__setattr__(self, "metrics", cleaned_metrics)


@runtime_checkable
class TrainableTaskProtocol(Protocol):
    """Structural task interface executed by ``uvm.training.Trainer``."""

    task_name: str

    def move_batch_to_device(self, batch: Any, device: torch.device) -> Any:
        """Transfer a raw task batch onto ``device``."""

    def train_step(self, model: UVMModule, batch: Any) -> TaskStepResult:
        """Run one forward + loss computation returning a ``TaskStepResult``."""

    def evaluate(
        self,
        model: UVMModule,
        dataloader: Iterable[Any],
        device: torch.device,
    ) -> TaskEvalResult:
        """Evaluate ``model`` across ``dataloader`` and return a ``TaskEvalResult``."""


@runtime_checkable
class SchemaAwareTaskProtocol(TrainableTaskProtocol, Protocol):
    """Structural extension for tasks declaring and validating an ``OutputSchema``."""

    @property
    def output_schema(self) -> OutputSchema | None:
        """Return the task's bound ``OutputSchema``, if any."""

    def validate_output_schema(self, schema: OutputSchema) -> None:
        """Validate ``schema`` compatibility against this task contract."""


@runtime_checkable
class ModelSpecAwareTaskProtocol(TrainableTaskProtocol, Protocol):
    """Structural extension for tasks validating a full ``ModelSpec``."""

    def validate_model_spec(self, model_spec: ModelSpec) -> None:
        """Validate full ``model_spec`` compatibility (schema, preprocessing, and inputs)."""


@runtime_checkable
class RNGScopedTaskProtocol(TrainableTaskProtocol, Protocol):
    """Structural extension for tasks accepting an isolated ``ScopedRNGContext``."""

    @property
    def rng_context(self) -> ScopedRNGContext | None:
        """Return the active isolated ``ScopedRNGContext`` bound to this task, if any."""

    def bind_rng_context(self, rng_context: ScopedRNGContext | None) -> None:
        """Attach or clear the isolated ``ScopedRNGContext`` for task execution."""


@runtime_checkable
class PredictableTaskProtocol(Protocol):
    """Structural extension for tasks supporting structured inference via ``predict``."""

    def predict(self, model: UVMModule, inputs: Any, **kwargs: Any) -> Any:
        """Run inference on ``inputs`` using ``model`` and return a validated prediction."""
