"""Independent continuous regression task contracts compatible with UVM Core & IMI."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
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
from uvm.core.schema import (
    OutputSchema,
    unfreeze_to_json,
    validate_finite_float,
    validate_non_empty_str,
)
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
from uvm.vision.task_metrics import RegressionMetrics, compute_regression_metrics

VISION_REGRESSION_TASK_TYPE: str = "regression"
RegressionLossKind = Literal["mse", "l1", "huber"]


@dataclass(frozen=True)
class TargetNormalization:
    """Per-target affine normalization (``(y - mean) / std``) and inverse transform."""

    mean: tuple[float, ...]
    std: tuple[float, ...]

    def __post_init__(self) -> None:
        if isinstance(self.mean, (str, bytes)) or not isinstance(self.mean, Sequence):
            raise UVMConfigError("TargetNormalization.mean must be a sequence of floats.")
        if isinstance(self.std, (str, bytes)) or not isinstance(self.std, Sequence):
            raise UVMConfigError("TargetNormalization.std must be a sequence of floats.")
        if not self.mean or len(self.mean) != len(self.std):
            raise UVMConfigError(
                "TargetNormalization mean and std must be non-empty and have equal length."
            )
        cleaned_mean = tuple(
            validate_finite_float(m, f"TargetNormalization.mean[{idx}]")
            for idx, m in enumerate(self.mean)
        )
        cleaned_std = tuple(
            validate_finite_float(
                s,
                f"TargetNormalization.std[{idx}]",
                min_value=0.0,
                strictly_greater=True,
            )
            for idx, s in enumerate(self.std)
        )
        object.__setattr__(self, "mean", cleaned_mean)
        object.__setattr__(self, "std", cleaned_std)

    @property
    def target_dim(self) -> int:
        return len(self.mean)

    def normalize(self, targets: torch.Tensor) -> torch.Tensor:
        if targets.ndim != 2 or int(targets.shape[1]) != self.target_dim:
            raise UVMShapeError(
                f"TargetNormalization.normalize expected (*, {self.target_dim}), "
                f"got {tuple(targets.shape)}."
            )
        mean_t = torch.tensor(self.mean, dtype=targets.dtype, device=targets.device).unsqueeze(0)
        std_t = torch.tensor(self.std, dtype=targets.dtype, device=targets.device).unsqueeze(0)
        return (targets - mean_t) / std_t

    def denormalize(self, preds: torch.Tensor) -> torch.Tensor:
        if preds.ndim != 2 or int(preds.shape[1]) != self.target_dim:
            raise UVMShapeError(
                f"TargetNormalization.denormalize expected (*, {self.target_dim}), "
                f"got {tuple(preds.shape)}."
            )
        mean_t = torch.tensor(self.mean, dtype=preds.dtype, device=preds.device).unsqueeze(0)
        std_t = torch.tensor(self.std, dtype=preds.dtype, device=preds.device).unsqueeze(0)
        return preds * std_t + mean_t

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": list(self.mean), "std": list(self.std)}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TargetNormalization:
        if not isinstance(payload, Mapping):
            raise UVMConfigError("target_normalization payload must be a Mapping.")
        if "mean" not in payload or "std" not in payload:
            raise UVMConfigError("target_normalization payload must contain 'mean' and 'std'.")
        return cls(mean=tuple(payload["mean"]), std=tuple(payload["std"]))


@dataclass(frozen=True)
class VisionRegressionLossConfig:
    """Validated loss configuration for ``VisionRegressionTask``."""

    loss_type: RegressionLossKind = "mse"
    huber_delta: float = 1.0

    def __post_init__(self) -> None:
        if self.loss_type not in ("mse", "l1", "huber"):
            raise UVMConfigError(
                f"loss_type must be 'mse', 'l1', or 'huber', got {self.loss_type!r}."
            )
        delta = validate_finite_float(
            self.huber_delta,
            "VisionRegressionLossConfig.huber_delta",
            min_value=0.0,
            strictly_greater=True,
        )
        object.__setattr__(self, "huber_delta", delta)


def _clean_target_names_and_units(
    target_names: Sequence[str],
    units: Mapping[str, str] | None,
) -> tuple[tuple[str, ...], dict[str, str]]:
    if isinstance(target_names, (str, bytes)) or not isinstance(target_names, Sequence):
        raise UVMConfigError("target_names must be a non-empty sequence of strings.")
    cleaned_names = tuple(
        validate_non_empty_str(name, f"target_names[{idx}]")
        for idx, name in enumerate(target_names)
    )
    if not cleaned_names or len(set(cleaned_names)) != len(cleaned_names):
        raise UVMConfigError("target_names must be non-empty and unique.")
    cleaned_units: dict[str, str] = {}
    if units is not None:
        if not isinstance(units, Mapping):
            raise UVMConfigError(f"units must be a Mapping or None, got {type(units).__name__}.")
        for k, v in units.items():
            ck = validate_non_empty_str(k, "units key")
            cv = validate_non_empty_str(v, "units value")
            if ck not in cleaned_names:
                raise UVMConfigError(
                    f"units key {ck!r} is not in target_names={cleaned_names!r}."
                )
            cleaned_units[ck] = cv
    return cleaned_names, cleaned_units


def build_vision_regression_schema(
    target_names: Sequence[str],
    *,
    units: Mapping[str, str] | None = None,
    target_normalization: TargetNormalization | None = None,
    input_spec: VisionInputSpec | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> OutputSchema:
    """Construct a hashed continuous regression ``OutputSchema``."""
    names, cleaned_units = _clean_target_names_and_units(target_names, units)
    extra: dict[str, Any] = {"target_dim": len(names)}
    if target_normalization is not None:
        if not isinstance(target_normalization, TargetNormalization):
            raise UVMConfigError("target_normalization must be TargetNormalization or None.")
        if target_normalization.target_dim != len(names):
            raise UVMConfigError(
                f"target_normalization dim {target_normalization.target_dim} mismatches "
                f"len(target_names)={len(names)}."
            )
        extra["target_normalization"] = target_normalization.to_dict()
    merged_meta = merge_vision_schema_metadata(metadata, input_spec=input_spec, extra=extra)
    return OutputSchema(
        task_type=VISION_REGRESSION_TASK_TYPE,
        output_kind="continuous_vector",
        fields=names,
        vocabulary=None,
        units=cleaned_units,
        schema_version=1,
        metadata=merged_meta,
    )


def validate_vision_regression_schema(schema: OutputSchema) -> None:
    """Verify an ``OutputSchema`` satisfies UVM continuous regression requirements."""
    if not isinstance(schema, OutputSchema):
        raise UVMConfigError(
            f"output_schema must be OutputSchema, got {type(schema).__name__}."
        )
    if not schema.fields:
        raise UVMConfigError("Vision regression OutputSchema.fields must be non-empty.")
    validate_vision_schema_header(
        schema,
        expected_task_type=VISION_REGRESSION_TASK_TYPE,
        expected_output_kind="continuous_vector",
        expected_fields=schema.fields,
        task_label="Vision regression",
        require_vocabulary=False,
    )
    _clean_target_names_and_units(schema.fields, schema.units)
    if schema.metadata.get("target_dim") != len(schema.fields):
        raise UVMConfigError(
            f"Vision regression OutputSchema.metadata['target_dim']="
            f"{schema.metadata.get('target_dim')!r} mismatches fields length {len(schema.fields)}."
        )
    if "target_normalization" in schema.metadata:
        raw_norm = unfreeze_to_json(
            schema.metadata["target_normalization"],
            "OutputSchema.metadata.target_normalization",
        )
        norm = TargetNormalization.from_dict(raw_norm)
        if norm.target_dim != len(schema.fields):
            raise UVMConfigError(
                f"target_normalization dim {norm.target_dim} mismatches fields length "
                f"{len(schema.fields)}."
            )


@runtime_checkable
class VisionRegressionTaskProtocol(VisionTaskProtocol, Protocol):
    """Minimum structural contract for UVM continuous regression tasks."""

    @property
    def target_names(self) -> tuple[str, ...]:
        """Return ordered target field names."""

    @property
    def target_dim(self) -> int:
        """Return number of regression targets per sample."""

    def predict_raw(self, model: UVMModule, images: VisionImageBatch) -> torch.Tensor:
        """Run forward inference returning raw ``(N, D)`` outputs on ``images.device``."""


@dataclass(frozen=True)
class RegressionPrediction:
    """Validated continuous regression inference output in original target units."""

    values: torch.Tensor
    raw_values: torch.Tensor
    target_names: tuple[str, ...]
    units: Mapping[str, str]

    def __post_init__(self) -> None:
        validate_strided_tensor(self.values, label="RegressionPrediction.values")
        validate_strided_tensor(self.raw_values, label="RegressionPrediction.raw_values")
        if self.values.ndim != 2 or self.values.shape[0] < 1:
            raise UVMShapeError(
                f"RegressionPrediction.values must be 2D (N, D), got {tuple(self.values.shape)}."
            )
        if tuple(self.raw_values.shape) != tuple(self.values.shape):
            raise UVMShapeError("RegressionPrediction.raw_values shape mismatches values.")
        names, cleaned_units = _clean_target_names_and_units(self.target_names, self.units)
        if int(self.values.shape[1]) != len(names):
            raise UVMShapeError(
                f"RegressionPrediction target dim {self.values.shape[1]} mismatches "
                f"len(target_names)={len(names)}."
            )
        object.__setattr__(self, "target_names", names)
        object.__setattr__(self, "units", MappingProxyType(cleaned_units))

    @property
    def batch_size(self) -> int:
        return int(self.values.shape[0])


def _extract_reg_batch_fields(
    batch: Any,
) -> tuple[VisionImageBatch, torch.Tensor, torch.Tensor | None]:
    if isinstance(batch, Mapping):
        if "images" not in batch or "targets" not in batch:
            raise UVMConfigError("Mapping batch must contain 'images' and 'targets'.")
        images = batch["images"]
        targets = batch["targets"]
        valid_mask = batch.get("valid_target_mask", batch.get("valid_mask"))
    elif isinstance(batch, tuple) and len(batch) == 2:
        images, targets = batch
        valid_mask = None
    elif isinstance(batch, tuple) and len(batch) == 3:
        images, targets, valid_mask = batch
    elif hasattr(batch, "images") and hasattr(batch, "targets"):
        images = batch.images
        targets = batch.targets
        valid_mask = getattr(batch, "valid_target_mask", getattr(batch, "valid_mask", None))
    else:
        raise UVMConfigError(
            "Regression batch must be CollatedRegressionBatch, (images, targets[, mask]), or "
            f"Mapping with 'images'/'targets', got {type(batch).__name__}."
        )
    if not isinstance(images, VisionImageBatch):
        raise UVMConfigError(
            f"Regression batch images must be VisionImageBatch, got {type(images).__name__}."
        )
    images.validate()
    if not isinstance(targets, torch.Tensor):
        raise UVMConfigError(
            f"Regression batch targets must be torch.Tensor, got {type(targets).__name__}."
        )
    return images, targets, valid_mask


def _validate_reg_targets_and_mask(
    targets: torch.Tensor,
    valid_mask: torch.Tensor | None,
    *,
    batch_size: int,
    target_dim: int,
    expected_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    validate_strided_tensor(targets, label="regression_targets")
    if not targets.is_floating_point():
        raise UVMDataValidationError(
            f"Regression targets must be floating-point, got {targets.dtype}."
        )
    if tuple(targets.shape) != (batch_size, target_dim):
        raise UVMShapeError(
            f"Regression targets must have shape ({batch_size}, {target_dim}), "
            f"got {tuple(targets.shape)}."
        )
    ensure_same_device(targets, torch.empty((), device=expected_device))

    if valid_mask is not None:
        validate_strided_tensor(valid_mask, label="regression_valid_mask")
        if not isinstance(valid_mask, torch.Tensor) or valid_mask.dtype != torch.bool:
            raise UVMDataValidationError("Regression valid_mask must be bool torch.Tensor.")
        if tuple(valid_mask.shape) != (batch_size, target_dim):
            raise UVMShapeError(
                f"Regression valid_mask shape {tuple(valid_mask.shape)} mismatches "
                f"targets {(batch_size, target_dim)}."
            )
        ensure_same_device(valid_mask, torch.empty((), device=expected_device))
        if bool(valid_mask.any().item()):
            assert_finite(targets[valid_mask], name="regression_targets")
        cleaned = torch.where(valid_mask, targets, torch.zeros_like(targets))
        return cleaned, valid_mask
    assert_finite(targets, name="regression_targets")
    return targets, None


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


class VisionRegressionTask:
    """Task-layer integration for UVM continuous regression models."""

    task_name: str = VISION_REGRESSION_TASK_TYPE

    def __init__(
        self,
        *,
        target_names: Sequence[str],
        units: Mapping[str, str] | None = None,
        target_normalization: TargetNormalization | None = None,
        input_spec: VisionInputSpec | None = None,
        requires_input_spec: bool = False,
        loss_config: VisionRegressionLossConfig | None = None,
        output_schema: OutputSchema | None = None,
    ) -> None:
        names, cleaned_units = _clean_target_names_and_units(target_names, units)
        if target_normalization is not None:
            if not isinstance(target_normalization, TargetNormalization):
                raise UVMConfigError("target_normalization must be TargetNormalization or None.")
            if target_normalization.target_dim != len(names):
                raise UVMConfigError(
                    f"target_normalization dim {target_normalization.target_dim} mismatches "
                    f"len(target_names)={len(names)}."
                )
        if input_spec is not None and not isinstance(input_spec, VisionInputSpec):
            raise UVMConfigError(
                f"input_spec must be VisionInputSpec or None, got {type(input_spec).__name__}."
            )
        if not isinstance(requires_input_spec, bool):
            raise UVMConfigError("requires_input_spec must be a bool.")
        if requires_input_spec and input_spec is None:
            raise UVMConfigError("requires_input_spec=True requires a non-None input_spec.")

        self._target_names = names
        self._units = cleaned_units
        self._target_normalization = target_normalization
        self._input_spec = input_spec
        self._requires_input_spec = requires_input_spec
        self._loss_config = (
            VisionRegressionLossConfig() if loss_config is None else loss_config
        )
        if not isinstance(self._loss_config, VisionRegressionLossConfig):
            raise UVMConfigError("loss_config must be VisionRegressionLossConfig or None.")
        self._rng_context: ScopedRNGContext | None = None

        if output_schema is None:
            self._output_schema = build_vision_regression_schema(
                names,
                units=cleaned_units,
                target_normalization=target_normalization,
                input_spec=input_spec,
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
    def target_names(self) -> tuple[str, ...]:
        return self._target_names

    @property
    def target_dim(self) -> int:
        return len(self._target_names)

    @property
    def units(self) -> dict[str, str]:
        return dict(self._units)

    @property
    def target_normalization(self) -> TargetNormalization | None:
        return self._target_normalization

    @property
    def loss_config(self) -> VisionRegressionLossConfig:
        return self._loss_config

    def bind_rng_context(self, rng_context: ScopedRNGContext | None) -> None:
        if rng_context is not None and not isinstance(rng_context, ScopedRNGContext):
            raise UVMConfigError(
                f"rng_context must be ScopedRNGContext or None, got {type(rng_context).__name__}."
            )
        self._rng_context = rng_context

    def validate_output_schema(self, schema: OutputSchema) -> None:
        validate_vision_regression_schema(schema)
        if schema.fields != self._target_names:
            raise UVMConfigError(
                f"Task target_names={self._target_names!r} mismatches "
                f"OutputSchema.fields={schema.fields!r}."
            )
        if dict(schema.units) != self._units:
            raise UVMConfigError("Task units mismatch OutputSchema.units.")
        schema_norm = (
            TargetNormalization.from_dict(
                unfreeze_to_json(
                    schema.metadata["target_normalization"],
                    "OutputSchema.metadata.target_normalization",
                )
            )
            if "target_normalization" in schema.metadata
            else None
        )
        if schema_norm != self._target_normalization:
            raise UVMConfigError(
                "Task target_normalization mismatches OutputSchema target_normalization."
            )

    def validate_model_spec(self, model_spec: ModelSpec) -> None:
        from uvm.tasks.vision import validate_vision_task_model_spec

        validate_vision_task_model_spec(self, model_spec)
        if "target_dim" in model_spec.architecture_config:
            arch_dim = model_spec.architecture_config["target_dim"]
            if arch_dim != self.target_dim:
                raise UVMConfigError(
                    f"ModelSpec architecture_config['target_dim']={arch_dim!r} mismatches "
                    f"task target_dim={self.target_dim}."
                )

    def validate_input_batch(self, images: VisionImageBatch) -> None:
        if not isinstance(images, VisionImageBatch):
            raise UVMConfigError(
                f"Expected VisionImageBatch, got {type(images).__name__}."
            )
        images.validate()
        if self._input_spec is not None:
            self._input_spec.validate_batch(images)

    def move_batch_to_device(self, batch: Any, device: torch.device) -> Any:
        images, targets, valid_mask = _extract_reg_batch_fields(batch)
        target = resolve_device(device)
        to_fn = getattr(batch, "to", None)
        if callable(to_fn):
            moved = to_fn(target)
            _extract_reg_batch_fields(moved)
            return moved
        moved_imgs = images.to(target)
        moved_targets = move_to_device(targets, target)
        moved_mask = move_to_device(valid_mask, target) if valid_mask is not None else None
        if isinstance(batch, Mapping):
            out = dict(batch)
            out["images"] = moved_imgs
            out["targets"] = moved_targets
            if "valid_target_mask" in out:
                out["valid_target_mask"] = moved_mask
            elif "valid_mask" in out or moved_mask is not None:
                out["valid_mask"] = moved_mask
            return out
        return (moved_imgs, moved_targets) if moved_mask is None else (
            moved_imgs,
            moved_targets,
            moved_mask,
        )

    def predict_raw(self, model: UVMModule, images: VisionImageBatch) -> torch.Tensor:
        """Validate inputs and compute raw ``(N, D)`` model predictions."""
        self.validate_input_batch(images)
        nchw = images.to_nchw()
        _ensure_model_tensor_compatibility(model, nchw.tensor)
        raw = model(nchw.tensor)
        if not isinstance(raw, torch.Tensor):
            raise UVMConfigError(
                f"Regression model must return a torch.Tensor, got {type(raw).__name__}."
            )
        dev = validate_strided_tensor(raw, label="regression_preds")
        if raw.dtype not in SUPPORTED_FLOAT_DTYPES:
            raise UVMDataValidationError(
                f"regression_preds must be floating-point, got {raw.dtype}."
            )
        if tuple(raw.shape) != (images.batch_size, self.target_dim):
            raise UVMShapeError(
                f"regression_preds shape {tuple(raw.shape)} incompatible with expected "
                f"({images.batch_size}, {self.target_dim})."
            )
        if not devices_match(dev, images.device):
            ensure_same_device(raw, torch.empty((), device=images.device))
        return assert_finite(raw, name="regression_preds")

    def predict(
        self,
        model: UVMModule,
        inputs: Any,
    ) -> RegressionPrediction:
        """Run inference in eval/no_grad mode and return predictions in original target units."""
        if isinstance(inputs, VisionImage):
            images = inputs.to_batch()
        elif isinstance(inputs, VisionImageBatch):
            images = inputs
        elif hasattr(inputs, "images") and isinstance(inputs.images, VisionImageBatch):
            images = inputs.images
        else:
            raise UVMConfigError(
                "VisionRegressionTask.predict() expects VisionImage, VisionImageBatch, "
                f"or CollatedRegressionBatch, got {type(inputs).__name__}."
            )
        if not isinstance(model, UVMModule):
            raise UVMConfigError(f"Expected UVMModule, got {type(model).__name__}.")
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                raw = self.predict_raw(model, images)
                values = (
                    self._target_normalization.denormalize(raw)
                    if self._target_normalization is not None
                    else raw.clone()
                )
                return RegressionPrediction(
                    values=values,
                    raw_values=raw,
                    target_names=self._target_names,
                    units=self._units,
                )
        finally:
            model.train(was_training)

    def _compute_loss(
        self,
        raw_preds: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        norm_targets = (
            self._target_normalization.normalize(targets)
            if self._target_normalization is not None
            else targets
        )
        if valid_mask is not None:
            norm_targets = torch.where(valid_mask, norm_targets, torch.zeros_like(norm_targets))
        norm_targets = norm_targets.to(dtype=raw_preds.dtype)
        kind = self._loss_config.loss_type
        if kind == "mse":
            return mse_loss(raw_preds, norm_targets, mask=valid_mask, reduction="mean")
        if kind == "l1":
            return l1_loss(raw_preds, norm_targets, mask=valid_mask, reduction="mean")
        return huber_loss(
            raw_preds,
            norm_targets,
            delta=self._loss_config.huber_delta,
            mask=valid_mask,
            reduction="mean",
        )

    def train_step(self, model: UVMModule, batch: Any) -> TaskStepResult:
        """Compute forward outputs and masked regression loss in normalized space."""
        images, raw_targets, raw_mask = _extract_reg_batch_fields(batch)
        targets, valid_mask = _validate_reg_targets_and_mask(
            raw_targets,
            raw_mask,
            batch_size=images.batch_size,
            target_dim=self.target_dim,
            expected_device=images.device,
        )
        raw_preds = self.predict_raw(model, images)
        loss = self._compute_loss(raw_preds, targets, valid_mask)
        valid_count = (
            int(valid_mask.sum().item())
            if valid_mask is not None
            else images.batch_size * self.target_dim
        )
        return TaskStepResult(
            loss=loss,
            batch_size=images.batch_size,
            primary_metric=None,
            metrics={"valid_targets": float(valid_count)},
            loss_reduction="mean",
        )

    def evaluate(
        self,
        model: UVMModule,
        dataloader: Iterable[Any],
        device: torch.device,
    ) -> TaskEvalResult:
        """Evaluate ``model`` in original units via ``compute_regression_metrics``."""
        if not isinstance(model, UVMModule):
            raise UVMConfigError(f"Expected UVMModule, got {type(model).__name__}.")
        target_device = ensure_module_device(model, device)
        was_training = model.training
        model.eval()

        total_loss = 0.0
        total_samples = 0
        pred_chunks: list[torch.Tensor] = []
        target_chunks: list[torch.Tensor] = []
        mask_chunks: list[torch.Tensor] = []

        try:
            with torch.no_grad():
                for raw_batch in dataloader:
                    batch = self.move_batch_to_device(raw_batch, target_device)
                    images, raw_targets, raw_mask = _extract_reg_batch_fields(batch)
                    targets, valid_mask = _validate_reg_targets_and_mask(
                        raw_targets,
                        raw_mask,
                        batch_size=images.batch_size,
                        target_dim=self.target_dim,
                        expected_device=images.device,
                    )
                    raw_preds = self.predict_raw(model, images)
                    loss = self._compute_loss(raw_preds, targets, valid_mask)
                    total_loss += float(loss.item()) * images.batch_size
                    total_samples += images.batch_size

                    denorm = (
                        self._target_normalization.denormalize(raw_preds)
                        if self._target_normalization is not None
                        else raw_preds
                    )
                    pred_chunks.append(denorm.to(dtype=torch.float32, device="cpu"))
                    target_chunks.append(targets.to(dtype=torch.float32, device="cpu"))
                    if valid_mask is not None:
                        mask_chunks.append(valid_mask.to(dtype=torch.bool, device="cpu"))
                    else:
                        mask_chunks.append(
                            torch.ones(
                                (images.batch_size, self.target_dim),
                                dtype=torch.bool,
                                device="cpu",
                            )
                        )
        finally:
            model.train(was_training)

        if total_samples == 0:
            raise UVMDataValidationError("Cannot evaluate VisionRegressionTask on 0 samples.")

        all_preds = torch.cat(pred_chunks, dim=0)
        all_targets = torch.cat(target_chunks, dim=0)
        all_masks = torch.cat(mask_chunks, dim=0)
        reg_metrics: RegressionMetrics = compute_regression_metrics(
            all_preds, all_targets, mask=all_masks
        )
        mean_loss = total_loss / float(total_samples)
        return TaskEvalResult(
            loss=mean_loss,
            primary_metric_name="mae",
            primary_metric_value=reg_metrics.mae,
            metrics={
                "mae": reg_metrics.mae,
                "mse": reg_metrics.mse,
                "rmse": reg_metrics.rmse,
                "r2": reg_metrics.r2,
                "r2_defined": 1.0 if reg_metrics.r2_defined else 0.0,
            },
            details=reg_metrics,
        )


__all__ = [
    "VISION_REGRESSION_TASK_TYPE",
    "RegressionLossKind",
    "RegressionPrediction",
    "TargetNormalization",
    "VisionRegressionLossConfig",
    "VisionRegressionTask",
    "VisionRegressionTaskProtocol",
    "build_vision_regression_schema",
    "validate_vision_regression_schema",
]
