"""Independent direct object-counting task contracts compatible with UVM Core & IMI."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import torch

from uvm.core.contracts import TaskEvalResult, TaskStepResult
from uvm.core.device import (
    devices_match,
    ensure_module_device,
    ensure_same_device,
    move_to_device,
    resolve_device,
)
from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMDeviceError,
    UVMShapeError,
)
from uvm.core.module import UVMModule
from uvm.core.reproducibility import ScopedRNGContext
from uvm.core.schema import OutputSchema, validate_finite_float, validate_non_empty_str
from uvm.core.specs import ModelSpec
from uvm.core.validation import assert_finite
from uvm.ops.losses import huber_loss, l1_loss, mse_loss
from uvm.tasks.base import (
    VisionTaskProtocol,
    merge_vision_schema_metadata,
    validate_vision_schema_header,
)
from uvm.vision.core import SUPPORTED_FLOAT_DTYPES, VisionInputSpec, validate_strided_tensor
from uvm.vision.inputs import VisionImage, VisionImageBatch
from uvm.vision.task_metrics import CountingMetrics, compute_counting_metrics

VISION_COUNTING_TASK_TYPE: str = "counting"
CountingLossKind = Literal["l1", "mse", "huber"]


@dataclass(frozen=True)
class VisionCountingLossConfig:
    """Validated loss configuration for ``VisionCountingTask``."""

    loss_type: CountingLossKind = "l1"
    huber_delta: float = 1.0

    def __post_init__(self) -> None:
        if self.loss_type not in ("l1", "mse", "huber"):
            raise UVMConfigError(
                f"loss_type must be 'l1', 'mse', or 'huber', got {self.loss_type!r}."
            )
        delta = validate_finite_float(
            self.huber_delta,
            "VisionCountingLossConfig.huber_delta",
            min_value=0.0,
            strictly_greater=True,
        )
        object.__setattr__(self, "huber_delta", delta)


def build_vision_counting_schema(
    *,
    unit: str = "objects",
    input_spec: VisionInputSpec | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> OutputSchema:
    """Construct a hashed direct object-counting ``OutputSchema``."""
    cleaned_unit = validate_non_empty_str(unit, "unit")
    merged_meta = merge_vision_schema_metadata(
        metadata, input_spec=input_spec, extra={"unit": cleaned_unit}
    )
    return OutputSchema(
        task_type=VISION_COUNTING_TASK_TYPE,
        output_kind="continuous_scalar",
        fields=("count",),
        vocabulary=None,
        units={"count": cleaned_unit},
        schema_version=1,
        metadata=merged_meta,
    )


def validate_vision_counting_schema(schema: OutputSchema) -> None:
    """Verify an ``OutputSchema`` satisfies UVM direct object-counting requirements."""
    validate_vision_schema_header(
        schema,
        expected_task_type=VISION_COUNTING_TASK_TYPE,
        expected_output_kind="continuous_scalar",
        expected_fields=("count",),
        task_label="Vision counting",
        require_vocabulary=False,
    )
    raw_unit = schema.metadata.get("unit")
    cleaned_unit = validate_non_empty_str(raw_unit, "OutputSchema.metadata['unit']")
    if dict(schema.units) != {"count": cleaned_unit}:
        raise UVMConfigError(
            f"Vision counting OutputSchema.units must equal {{'count': {cleaned_unit!r}}}, "
            f"got {dict(schema.units)!r}."
        )


@runtime_checkable
class VisionCountingTaskProtocol(VisionTaskProtocol, Protocol):
    """Minimum structural contract for UVM direct object-counting tasks."""

    @property
    def unit(self) -> str:
        """Return counting unit label (e.g. ``'objects'``)."""

    def predict_raw_counts(self, model: UVMModule, images: VisionImageBatch) -> torch.Tensor:
        """Run forward inference returning non-negative 1D ``(N,)`` raw counts."""


@dataclass(frozen=True, slots=True)
class CountingPrediction:
    """Validated direct object-counting inference output."""

    raw_counts: torch.Tensor
    rounded_counts: torch.Tensor
    unit: str = "objects"

    def __post_init__(self) -> None:
        validate_strided_tensor(self.raw_counts, label="CountingPrediction.raw_counts")
        validate_strided_tensor(self.rounded_counts, label="CountingPrediction.rounded_counts")
        if self.raw_counts.ndim != 1 or self.raw_counts.shape[0] < 1:
            raise UVMShapeError(
                f"CountingPrediction.raw_counts must be 1D (N,), "
                f"got {tuple(self.raw_counts.shape)}."
            )
        if not self.raw_counts.is_floating_point():
            raise UVMDataValidationError("CountingPrediction.raw_counts must be floating-point.")
        assert_finite(self.raw_counts, name="CountingPrediction.raw_counts")
        if bool((self.raw_counts < 0.0).any().item()):
            raise UVMDataValidationError("CountingPrediction.raw_counts must be >= 0.")
        if (
            tuple(self.rounded_counts.shape) != tuple(self.raw_counts.shape)
            or self.rounded_counts.dtype != torch.int64
        ):
            raise UVMShapeError(
                "CountingPrediction.rounded_counts must be int64 matching raw_counts shape."
            )
        validate_non_empty_str(self.unit, "CountingPrediction.unit")

    @property
    def batch_size(self) -> int:
        return int(self.raw_counts.shape[0])


def _extract_cnt_batch_fields(batch: Any) -> tuple[VisionImageBatch, torch.Tensor]:
    if isinstance(batch, Mapping):
        if "images" not in batch or "counts" not in batch:
            raise UVMConfigError("Mapping batch must contain 'images' and 'counts'.")
        images = batch["images"]
        counts = batch["counts"]
    elif isinstance(batch, tuple) and len(batch) == 2:
        images, counts = batch
    elif hasattr(batch, "images") and hasattr(batch, "counts"):
        images = batch.images
        counts = batch.counts
    else:
        raise UVMConfigError(
            "Counting batch must be CollatedCountingBatch, (images, counts), or "
            f"Mapping with 'images'/'counts', got {type(batch).__name__}."
        )
    if not isinstance(images, VisionImageBatch):
        raise UVMConfigError(
            f"Counting batch images must be VisionImageBatch, got {type(images).__name__}."
        )
    images.validate()
    if not isinstance(counts, torch.Tensor):
        raise UVMConfigError(
            f"Counting batch counts must be torch.Tensor, got {type(counts).__name__}."
        )
    return images, counts


def _validate_cnt_targets(
    counts: torch.Tensor,
    *,
    batch_size: int,
    expected_device: torch.device,
) -> torch.Tensor:
    validate_strided_tensor(counts, label="counting_targets")
    if counts.dtype == torch.bool:
        raise UVMDataValidationError("Counting targets cannot have bool dtype.")
    flat = counts.squeeze(-1) if counts.ndim == 2 and counts.shape[1] == 1 else counts
    if flat.ndim != 1 or int(flat.shape[0]) != batch_size:
        raise UVMShapeError(
            f"Counting targets must have shape ({batch_size},) or ({batch_size}, 1), "
            f"got {tuple(counts.shape)}."
        )
    ensure_same_device(flat, torch.empty((), device=expected_device))
    f_counts = flat.to(dtype=torch.float32) if not flat.is_floating_point() else flat
    assert_finite(f_counts, name="counting_targets")
    if bool((f_counts < 0.0).any().item()):
        raise UVMDataValidationError("Counting targets must be non-negative (>= 0).")
    return f_counts


def _ensure_model_tensor_compatibility(model: UVMModule, tensor: torch.Tensor) -> None:
    params = list(model.parameters())
    if not params:
        return
    p_dev = params[0].device
    if not devices_match(p_dev, tensor.device):
        raise UVMDeviceError(
            f"Model device {p_dev} does not match input tensor device {tensor.device}."
        )
    p_dtype = params[0].dtype
    if p_dtype != tensor.dtype:
        raise UVMConfigError(
            f"Model parameter dtype {p_dtype} does not match input tensor dtype {tensor.dtype}."
        )


class VisionCountingTask:
    """Task-layer integration for direct object-counting models (``UVMCounter``)."""

    task_name: str = VISION_COUNTING_TASK_TYPE

    def __init__(
        self,
        *,
        unit: str = "objects",
        input_spec: VisionInputSpec | None = None,
        requires_input_spec: bool = False,
        loss_config: VisionCountingLossConfig | None = None,
        output_schema: OutputSchema | None = None,
    ) -> None:
        cleaned_unit = validate_non_empty_str(unit, "unit")
        if input_spec is not None and not isinstance(input_spec, VisionInputSpec):
            raise UVMConfigError(
                f"input_spec must be VisionInputSpec or None, got {type(input_spec).__name__}."
            )
        if not isinstance(requires_input_spec, bool):
            raise UVMConfigError("requires_input_spec must be a bool.")
        if requires_input_spec and input_spec is None:
            raise UVMConfigError("requires_input_spec=True requires a non-None input_spec.")

        self._unit = cleaned_unit
        self._input_spec = input_spec
        self._requires_input_spec = requires_input_spec
        self._loss_config = VisionCountingLossConfig() if loss_config is None else loss_config
        if not isinstance(self._loss_config, VisionCountingLossConfig):
            raise UVMConfigError("loss_config must be VisionCountingLossConfig or None.")
        self._rng_context: ScopedRNGContext | None = None

        if output_schema is None:
            self._output_schema = build_vision_counting_schema(
                unit=cleaned_unit, input_spec=input_spec
            )
        else:
            self.validate_output_schema(output_schema)
            self._output_schema = output_schema

    @property
    def output_schema(self) -> OutputSchema:
        return self._output_schema

    @property
    def rng_context(self) -> ScopedRNGContext | None:
        return self._rng_context

    @property
    def input_spec(self) -> VisionInputSpec | None:
        return self._input_spec

    @property
    def requires_input_spec(self) -> bool:
        return self._requires_input_spec

    @property
    def unit(self) -> str:
        return self._unit

    @property
    def loss_config(self) -> VisionCountingLossConfig:
        return self._loss_config

    def bind_rng_context(self, rng_context: ScopedRNGContext | None) -> None:
        if rng_context is not None and not isinstance(rng_context, ScopedRNGContext):
            raise UVMConfigError(
                f"rng_context must be ScopedRNGContext or None, got {type(rng_context).__name__}."
            )
        self._rng_context = rng_context

    def validate_output_schema(self, schema: OutputSchema) -> None:
        validate_vision_counting_schema(schema)
        if schema.metadata.get("unit") != self._unit:
            raise UVMConfigError(
                f"Task unit={self._unit!r} mismatches OutputSchema unit="
                f"{schema.metadata.get('unit')!r}."
            )

    def validate_model_spec(self, model_spec: ModelSpec) -> None:
        from uvm.tasks.vision import validate_vision_task_model_spec

        validate_vision_task_model_spec(self, model_spec)

    def validate_input_batch(self, images: VisionImageBatch) -> None:
        if not isinstance(images, VisionImageBatch):
            raise UVMConfigError(
                f"Expected VisionImageBatch, got {type(images).__name__}."
            )
        images.validate()
        if self._input_spec is not None:
            self._input_spec.validate_batch(images)

    def move_batch_to_device(self, batch: Any, device: torch.device) -> Any:
        images, counts = _extract_cnt_batch_fields(batch)
        target = resolve_device(device)
        to_fn = getattr(batch, "to", None)
        if callable(to_fn):
            moved = to_fn(target)
            _extract_cnt_batch_fields(moved)
            return moved
        moved_imgs = images.to(target)
        moved_counts = move_to_device(counts, target)
        if isinstance(batch, Mapping):
            out = dict(batch)
            out["images"] = moved_imgs
            out["counts"] = moved_counts
            return out
        return (moved_imgs, moved_counts)

    def predict_raw_counts(self, model: UVMModule, images: VisionImageBatch) -> torch.Tensor:
        """Validate inputs and return non-negative ``(N,)`` raw count predictions."""
        self.validate_input_batch(images)
        nchw = images.to_nchw()
        _ensure_model_tensor_compatibility(model, nchw.tensor)
        out = model(nchw.tensor)
        raw = getattr(out, "raw_counts", out)
        if not isinstance(raw, torch.Tensor):
            raise UVMConfigError(
                f"Counting model must return CountingOutput or torch.Tensor, "
                f"got {type(out).__name__}."
            )
        dev = validate_strided_tensor(raw, label="counting_preds")
        if raw.dtype not in SUPPORTED_FLOAT_DTYPES:
            raise UVMDataValidationError(
                f"counting_preds must be floating-point, got {raw.dtype}."
            )
        flat = raw.squeeze(-1) if raw.ndim == 2 and raw.shape[1] == 1 else raw
        if flat.ndim != 1 or int(flat.shape[0]) != images.batch_size:
            raise UVMShapeError(
                f"counting_preds must have shape ({images.batch_size},) or "
                f"({images.batch_size}, 1), got {tuple(raw.shape)}."
            )
        if not devices_match(dev, images.device):
            ensure_same_device(flat, torch.empty((), device=images.device))
        assert_finite(flat, name="counting_preds")
        if bool((flat < 0.0).any().item()):
            raise UVMDataValidationError("Counting predictions must be non-negative (>= 0).")
        return flat

    def predict(self, model: UVMModule, inputs: Any) -> CountingPrediction:
        """Run inference in eval/no_grad mode returning raw and rounded counts."""
        if isinstance(inputs, VisionImage):
            images = inputs.to_batch()
        elif isinstance(inputs, VisionImageBatch):
            images = inputs
        elif hasattr(inputs, "images") and isinstance(inputs.images, VisionImageBatch):
            images = inputs.images
        else:
            raise UVMConfigError(
                "VisionCountingTask.predict() expects VisionImage, VisionImageBatch, "
                f"or CollatedCountingBatch, got {type(inputs).__name__}."
            )
        if not isinstance(model, UVMModule):
            raise UVMConfigError(f"Expected UVMModule, got {type(model).__name__}.")
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                raw = self.predict_raw_counts(model, images)
                rounded = torch.round(raw).to(dtype=torch.int64)
                return CountingPrediction(
                    raw_counts=raw, rounded_counts=rounded, unit=self._unit
                )
        finally:
            model.train(was_training)

    def _compute_loss(self, raw_counts: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        target = counts.to(dtype=raw_counts.dtype)
        kind = self._loss_config.loss_type
        if kind == "l1":
            return l1_loss(raw_counts, target, reduction="mean")
        if kind == "mse":
            return mse_loss(raw_counts, target, reduction="mean")
        return huber_loss(
            raw_counts, target, delta=self._loss_config.huber_delta, reduction="mean"
        )

    def train_step(self, model: UVMModule, batch: Any) -> TaskStepResult:
        """Compute forward count predictions and scalar counting loss."""
        images, raw_targets = _extract_cnt_batch_fields(batch)
        counts = _validate_cnt_targets(
            raw_targets, batch_size=images.batch_size, expected_device=images.device
        )
        raw_counts = self.predict_raw_counts(model, images)
        loss = self._compute_loss(raw_counts, counts)
        with torch.no_grad():
            diff = raw_counts.to(torch.float64) - counts.to(torch.float64)
            mae = float(torch.abs(diff).mean().item())
        return TaskStepResult(
            loss=loss,
            batch_size=images.batch_size,
            primary_metric=mae,
            metrics={"count_mae": mae},
            loss_reduction="mean",
        )

    def evaluate(
        self,
        model: UVMModule,
        dataloader: Iterable[Any],
        device: torch.device,
    ) -> TaskEvalResult:
        """Evaluate ``model`` across ``dataloader`` using ``compute_counting_metrics``."""
        if not isinstance(model, UVMModule):
            raise UVMConfigError(f"Expected UVMModule, got {type(model).__name__}.")
        target_device = ensure_module_device(model, device)
        was_training = model.training
        model.eval()

        total_loss = 0.0
        total_samples = 0
        pred_chunks: list[torch.Tensor] = []
        target_chunks: list[torch.Tensor] = []

        try:
            with torch.no_grad():
                for raw_batch in dataloader:
                    batch = self.move_batch_to_device(raw_batch, target_device)
                    images, raw_targets = _extract_cnt_batch_fields(batch)
                    counts = _validate_cnt_targets(
                        raw_targets,
                        batch_size=images.batch_size,
                        expected_device=images.device,
                    )
                    raw_counts = self.predict_raw_counts(model, images)
                    loss = self._compute_loss(raw_counts, counts)
                    total_loss += float(loss.item()) * images.batch_size
                    total_samples += images.batch_size
                    pred_chunks.append(raw_counts.to(dtype=torch.float32, device="cpu"))
                    target_chunks.append(counts.to(dtype=torch.float32, device="cpu"))
        finally:
            model.train(was_training)

        if total_samples == 0:
            raise UVMDataValidationError("Cannot evaluate VisionCountingTask on 0 samples.")

        all_preds = torch.cat(pred_chunks, dim=0)
        all_targets = torch.cat(target_chunks, dim=0)
        cnt_metrics: CountingMetrics = compute_counting_metrics(all_preds, all_targets)
        metrics: dict[str, float] = {
            "count_mae": cnt_metrics.count_mae,
            "count_rmse": cnt_metrics.count_rmse,
            "mean_count_error": cnt_metrics.mean_count_error,
        }
        if cnt_metrics.zero_scene_mae is not None:
            metrics["zero_scene_mae"] = cnt_metrics.zero_scene_mae
        if cnt_metrics.non_zero_mape is not None:
            metrics["non_zero_mape"] = cnt_metrics.non_zero_mape
        mean_loss = total_loss / float(total_samples)
        return TaskEvalResult(
            loss=mean_loss,
            primary_metric_name="count_mae",
            primary_metric_value=cnt_metrics.count_mae,
            metrics=metrics,
            details=cnt_metrics,
        )


__all__ = [
    "VISION_COUNTING_TASK_TYPE",
    "CountingLossKind",
    "CountingPrediction",
    "VisionCountingLossConfig",
    "VisionCountingTask",
    "VisionCountingTaskProtocol",
    "build_vision_counting_schema",
    "validate_vision_counting_schema",
]
