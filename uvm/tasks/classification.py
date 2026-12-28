"""Independent image classification task contracts compatible with UVM Core & IMI."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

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
from uvm.core.schema import ClassVocabulary, OutputSchema, validate_positive_int
from uvm.core.specs import ModelSpec
from uvm.core.validation import assert_finite
from uvm.ops.losses import cross_entropy_loss, log_softmax
from uvm.tasks.base import (
    VisionTaskProtocol,
    merge_vision_schema_metadata,
    validate_vision_schema_header,
)
from uvm.vision.core import (
    SUPPORTED_FLOAT_DTYPES,
    SUPPORTED_LABEL_DTYPES,
    VisionInputSpec,
    validate_strided_tensor,
)
from uvm.vision.inputs import VisionImage, VisionImageBatch
from uvm.vision.metrics import ClassificationMetrics, compute_classification_metrics

VISION_CLASSIFICATION_TASK_TYPE: str = "classification"


def _validate_cls_labels_tensor(
    labels: torch.Tensor,
    *,
    batch_size: int,
    expected_device: torch.device,
    num_classes: int | None,
) -> None:
    validate_strided_tensor(labels, label="VisionClassificationBatch.labels")
    if labels.dtype == torch.bool or labels.dtype not in SUPPORTED_LABEL_DTYPES:
        raise UVMDataValidationError(
            f"VisionClassificationBatch.labels must use an integer dtype, got {labels.dtype}."
        )
    if labels.ndim != 1 or int(labels.shape[0]) != batch_size:
        raise UVMShapeError(
            f"VisionClassificationBatch.labels must have 1D shape ({batch_size},), "
            f"got {tuple(labels.shape)}."
        )
    ensure_same_device(labels, torch.empty((), device=expected_device))
    min_lbl = int(labels.min().item())
    if min_lbl < 0:
        raise UVMDataValidationError(
            f"Classification labels must be non-negative (>= 0), got {min_lbl}."
        )
    if num_classes is not None:
        nc = validate_positive_int(num_classes, "VisionClassificationBatch.num_classes")
        max_lbl = int(labels.max().item())
        if max_lbl >= nc:
            raise UVMDataValidationError(
                f"Classification label {max_lbl} out of range for num_classes={nc}."
            )


@dataclass(frozen=True)
class VisionClassificationBatch:
    """Validated batch pairing a ``VisionImageBatch`` with 1D integer class targets."""

    images: VisionImageBatch
    labels: torch.Tensor
    num_classes: int | None = None

    def _validate_state(self) -> int | None:
        if not isinstance(self.images, VisionImageBatch):
            raise UVMConfigError(
                f"VisionClassificationBatch.images must be VisionImageBatch, "
                f"got {type(self.images).__name__}."
            )
        self.images.validate()
        nc = (
            validate_positive_int(self.num_classes, "VisionClassificationBatch.num_classes")
            if self.num_classes is not None
            else None
        )
        _validate_cls_labels_tensor(
            self.labels,
            batch_size=self.images.batch_size,
            expected_device=self.images.device,
            num_classes=nc,
        )
        return nc

    def validate(self) -> None:
        """Re-verify image batch and label tensor invariants (e.g., after mutations)."""
        self._validate_state()

    def __post_init__(self) -> None:
        nc = self._validate_state()
        cleaned = (
            self.labels.clone()
            if self.labels.dtype == torch.int64
            else self.labels.to(torch.int64)
        )
        object.__setattr__(self, "labels", cleaned)
        object.__setattr__(self, "num_classes", nc)

    @property
    def batch_size(self) -> int:
        return self.images.batch_size

    @property
    def device(self) -> torch.device:
        return self.images.device

    def validate_against_vocabulary(self, vocabulary: ClassVocabulary) -> None:
        """Ensure image batch, declared class count, and all labels match ``vocabulary``."""
        if not isinstance(vocabulary, ClassVocabulary):
            raise UVMConfigError(
                f"vocabulary must be ClassVocabulary, got {type(vocabulary).__name__}."
            )
        self.validate()
        if self.num_classes is not None and self.num_classes != vocabulary.num_classes:
            raise UVMDataValidationError(
                f"VisionClassificationBatch.num_classes={self.num_classes} is incompatible with "
                f"ClassVocabulary num_classes={vocabulary.num_classes}."
            )
        max_lbl = int(self.labels.max().item())
        if max_lbl >= vocabulary.num_classes:
            raise UVMDataValidationError(
                f"Classification label {max_lbl} exceeds ClassVocabulary "
                f"num_classes={vocabulary.num_classes}."
            )

    def to(self, device: str | torch.device | None) -> VisionClassificationBatch:
        """Transfer images and labels together onto canonical ``device``."""
        self.validate()
        target = resolve_device(device)
        if devices_match(self.device, target):
            return self
        return VisionClassificationBatch(
            images=self.images.to(target),
            labels=move_to_device(self.labels, target),
            num_classes=self.num_classes,
        )


def build_vision_classification_schema(
    vocabulary: ClassVocabulary,
    *,
    input_spec: VisionInputSpec | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> OutputSchema:
    """Construct a hashed classification ``OutputSchema`` compatible with legacy & vision tasks."""
    if not isinstance(vocabulary, ClassVocabulary):
        raise UVMConfigError(
            f"vocabulary must be ClassVocabulary, got {type(vocabulary).__name__}."
        )
    merged_meta = merge_vision_schema_metadata(metadata, input_spec=input_spec)
    return OutputSchema(
        task_type=VISION_CLASSIFICATION_TASK_TYPE,
        output_kind="categorical",
        fields=("logits",),
        vocabulary=vocabulary,
        units={},
        schema_version=1,
        metadata=merged_meta,
    )


def validate_vision_classification_schema(schema: OutputSchema) -> None:
    """Verify an ``OutputSchema`` satisfies UVM vision classification requirements."""
    validate_vision_schema_header(
        schema,
        expected_task_type=VISION_CLASSIFICATION_TASK_TYPE,
        expected_output_kind="categorical",
        expected_fields=("logits",),
        task_label="Vision classification",
    )
    if schema.units:
        raise UVMConfigError(
            f"Vision classification requires empty units, got {dict(schema.units)!r}."
        )


def validate_classification_logits(
    logits: torch.Tensor,
    *,
    expected_batch_size: int,
    expected_num_classes: int,
    expected_device: torch.device | None = None,
) -> torch.Tensor:
    """Validate classification logits shape ``(N, num_classes)``, dtype, finiteness, and device."""
    dev = validate_strided_tensor(logits, label="classification_logits")
    if logits.dtype not in SUPPORTED_FLOAT_DTYPES:
        raise UVMDataValidationError(
            f"classification_logits must be floating-point, got {logits.dtype}."
        )
    bs = validate_positive_int(expected_batch_size, "expected_batch_size")
    nc = validate_positive_int(expected_num_classes, "expected_num_classes")
    if logits.ndim != 2 or int(logits.shape[0]) != bs or int(logits.shape[1]) != nc:
        raise UVMShapeError(
            f"classification_logits shape {tuple(logits.shape)} incompatible with expected "
            f"({bs}, {nc})."
        )
    if expected_device is not None and not devices_match(dev, expected_device):
        ensure_same_device(logits, torch.empty((), device=expected_device))
    return assert_finite(logits, name="classification_logits")


@runtime_checkable
class VisionClassificationTaskProtocol(VisionTaskProtocol, Protocol):
    """Minimum structural contract for UVM vision classification tasks."""

    @property
    def num_classes(self) -> int:
        """Return the number of target classes declared by this task."""

    def predict_logits(self, model: UVMModule, images: VisionImageBatch) -> torch.Tensor:
        """Run forward inference returning ``(N, num_classes)`` logits on ``images.device``."""


@dataclass(frozen=True, slots=True)
class ClassificationPrediction:
    """Validated classification inference output for a batch or promoted single image."""

    logits: torch.Tensor
    probabilities: torch.Tensor
    predicted_labels: torch.Tensor
    vocabulary: ClassVocabulary

    def __post_init__(self) -> None:
        if not isinstance(self.vocabulary, ClassVocabulary):
            raise UVMConfigError(
                f"ClassificationPrediction.vocabulary must be ClassVocabulary, "
                f"got {type(self.vocabulary).__name__}."
            )
        validate_strided_tensor(self.logits, label="ClassificationPrediction.logits")
        validate_strided_tensor(
            self.probabilities, label="ClassificationPrediction.probabilities"
        )
        validate_strided_tensor(
            self.predicted_labels, label="ClassificationPrediction.predicted_labels"
        )
        if self.logits.ndim != 2 or self.logits.shape[0] < 1:
            raise UVMShapeError(
                f"ClassificationPrediction.logits must have shape (N, C) with N >= 1, "
                f"got {tuple(self.logits.shape)}."
            )
        batch_n = int(self.logits.shape[0])
        num_c = self.vocabulary.num_classes
        if int(self.logits.shape[1]) != num_c:
            raise UVMShapeError(
                f"ClassificationPrediction.logits class count {self.logits.shape[1]} "
                f"mismatches vocabulary num_classes={num_c}."
            )
        if self.logits.dtype not in SUPPORTED_FLOAT_DTYPES:
            raise UVMDataValidationError(
                f"ClassificationPrediction.logits must be floating-point, got {self.logits.dtype}."
            )
        if self.probabilities.dtype not in SUPPORTED_FLOAT_DTYPES:
            raise UVMDataValidationError(
                "ClassificationPrediction.probabilities must be floating-point, "
                f"got {self.probabilities.dtype}."
            )
        if self.probabilities.shape != self.logits.shape:
            raise UVMShapeError(
                f"ClassificationPrediction.probabilities shape {tuple(self.probabilities.shape)} "
                f"mismatches logits {tuple(self.logits.shape)}."
            )
        if (
            self.predicted_labels.dtype != torch.int64
            or self.predicted_labels.ndim != 1
            or int(self.predicted_labels.shape[0]) != batch_n
        ):
            raise UVMShapeError(
                f"ClassificationPrediction.predicted_labels must be int64 tensor of shape "
                f"({batch_n},), got {self.predicted_labels.dtype} "
                f"{tuple(self.predicted_labels.shape)}."
            )
        ensure_same_device(self.logits, self.probabilities, self.predicted_labels)
        assert_finite(self.logits, name="ClassificationPrediction.logits")
        assert_finite(self.probabilities, name="ClassificationPrediction.probabilities")
        with torch.no_grad():
            min_p = float(self.probabilities.min().item())
            max_p = float(self.probabilities.max().item())
            if min_p < 0.0 or max_p > 1.0 + 1e-5:
                raise UVMDataValidationError(
                    f"ClassificationPrediction.probabilities out of [0, 1]: [{min_p}, {max_p}]."
                )
            min_lbl = int(self.predicted_labels.min().item())
            max_lbl = int(self.predicted_labels.max().item())
            if min_lbl < 0 or max_lbl >= num_c:
                raise UVMDataValidationError(
                    f"ClassificationPrediction.predicted_labels out of [0, {num_c}): "
                    f"[{min_lbl}, {max_lbl}]."
                )

    @property
    def batch_size(self) -> int:
        return int(self.logits.shape[0])

    @property
    def device(self) -> torch.device:
        return self.logits.device

    @property
    def predicted_names(self) -> tuple[str, ...]:
        """Return predicted class labels in vocabulary order for each batch item."""
        return tuple(
            self.vocabulary.label_for(int(idx)) for idx in self.predicted_labels.tolist()
        )

    @property
    def top1_scores(self) -> torch.Tensor:
        """Return top-1 predicted class probabilities of shape ``(N,)``."""
        return self.probabilities.gather(
            dim=1, index=self.predicted_labels.unsqueeze(1)
        ).squeeze(1)


def _validate_cls_batch_contract(batch: Any) -> tuple[VisionImageBatch, torch.Tensor]:
    if not hasattr(batch, "images") or not hasattr(batch, "labels"):
        raise UVMConfigError(
            "Classification batch must provide '.images' and '.labels' attributes, "
            f"got {type(batch).__name__}."
        )
    images = batch.images
    labels = batch.labels
    if not isinstance(images, VisionImageBatch):
        raise UVMConfigError(
            f"Classification batch .images must be VisionImageBatch, got {type(images).__name__}."
        )
    if not isinstance(labels, torch.Tensor):
        raise UVMConfigError(
            f"Classification batch .labels must be torch.Tensor, got {type(labels).__name__}."
        )
    validate_fn = getattr(batch, "validate", None)
    if callable(validate_fn):
        validate_fn()
    return images, labels


def _ensure_model_tensor_compatibility(model: UVMModule, tensor: torch.Tensor) -> None:
    if not isinstance(model, UVMModule):
        raise UVMConfigError(f"Expected UVMModule, got {type(model).__name__}.")
    ref_param = next(model.parameters(), None)
    if ref_param is not None:
        if not devices_match(tensor.device, ref_param.device):
            raise UVMDeviceError(
                f"Input tensor device ({tensor.device}) does not match model device "
                f"({ref_param.device})."
            )
        if tensor.dtype != ref_param.dtype:
            raise UVMConfigError(
                f"Input tensor dtype ({tensor.dtype}) does not match model dtype "
                f"({ref_param.dtype})."
            )


class VisionClassificationTask:
    """Concrete UVM Vision image-classification runtime compatible with Core & IMI."""

    task_name: str = VISION_CLASSIFICATION_TASK_TYPE

    def __init__(
        self,
        *,
        vocabulary: ClassVocabulary,
        input_spec: VisionInputSpec | None,
        requires_input_spec: bool = True,
        output_schema: OutputSchema | None = None,
        rng_context: ScopedRNGContext | None = None,
    ) -> None:
        if not isinstance(vocabulary, ClassVocabulary):
            raise UVMConfigError(
                f"vocabulary must be ClassVocabulary, got {type(vocabulary).__name__}."
            )
        if input_spec is not None and not isinstance(input_spec, VisionInputSpec):
            raise UVMConfigError(
                f"input_spec must be VisionInputSpec or None, got {type(input_spec).__name__}."
            )
        if not isinstance(requires_input_spec, bool):
            raise UVMConfigError(
                f"requires_input_spec must be bool, got {type(requires_input_spec).__name__}."
            )
        if requires_input_spec and input_spec is None:
            raise UVMConfigError(
                "VisionClassificationTask requires an explicit VisionInputSpec when "
                "requires_input_spec=True."
            )

        self._vocab = vocabulary
        self._input_spec = input_spec
        self._requires_input_spec = requires_input_spec
        schema = (
            build_vision_classification_schema(vocabulary, input_spec=input_spec)
            if output_schema is None
            else output_schema
        )
        self.validate_output_schema(schema)
        self._output_schema = schema
        self._rng_context: ScopedRNGContext | None = None
        if rng_context is not None:
            self.bind_rng_context(rng_context)

    @property
    def vocabulary(self) -> ClassVocabulary:
        return self._vocab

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
    def num_classes(self) -> int:
        return self._vocab.num_classes

    def bind_rng_context(self, rng_context: ScopedRNGContext | None) -> None:
        if rng_context is not None and not isinstance(rng_context, ScopedRNGContext):
            raise UVMConfigError(
                f"rng_context must be ScopedRNGContext or None, got {type(rng_context).__name__}."
            )
        self._rng_context = rng_context

    def validate_output_schema(self, schema: OutputSchema) -> None:
        validate_vision_classification_schema(schema)
        if schema.vocabulary != self._vocab:
            raise UVMConfigError("Task vocabulary mismatches OutputSchema vocabulary.")

    def validate_model_spec(self, model_spec: ModelSpec) -> None:
        from uvm.tasks.vision import validate_vision_task_model_spec

        validate_vision_task_model_spec(self, model_spec)
        if "num_classes" in model_spec.architecture_config:
            arch_nc = model_spec.architecture_config["num_classes"]
            if arch_nc != self._vocab.num_classes:
                raise UVMConfigError(
                    f"ModelSpec architecture_config['num_classes']={arch_nc!r} mismatches "
                    f"task num_classes={self._vocab.num_classes}."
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
        images, labels = _validate_cls_batch_contract(batch)
        target = resolve_device(device)
        to_fn = getattr(batch, "to", None)
        if callable(to_fn):
            moved = to_fn(target)
            _validate_cls_batch_contract(moved)
            return moved
        if devices_match(images.device, target):
            return batch
        return VisionClassificationBatch(
            images=images.to(target),
            labels=move_to_device(labels, target),
            num_classes=self._vocab.num_classes,
        )

    def predict_logits(self, model: UVMModule, images: VisionImageBatch) -> torch.Tensor:
        """Validate inputs and compute ``(N, num_classes)`` logits on ``images.device``."""
        self.validate_input_batch(images)
        nchw = images.to_nchw()
        _ensure_model_tensor_compatibility(model, nchw.tensor)
        logits = model(nchw.tensor)
        if not isinstance(logits, torch.Tensor):
            raise UVMConfigError(
                f"Classification model must return a torch.Tensor, got {type(logits).__name__}."
            )
        return validate_classification_logits(
            logits,
            expected_batch_size=images.batch_size,
            expected_num_classes=self._vocab.num_classes,
            expected_device=images.device,
        )

    def predict(
        self,
        model: UVMModule,
        inputs: VisionImage | VisionImageBatch,
    ) -> ClassificationPrediction:
        """Run inference in eval/no_grad mode for a single image or image batch."""
        if isinstance(inputs, VisionImage):
            images = inputs.to_batch()
        elif isinstance(inputs, VisionImageBatch):
            images = inputs
        else:
            raise UVMConfigError(
                f"VisionClassificationTask.predict() expects VisionImage or VisionImageBatch, "
                f"got {type(inputs).__name__}."
            )
        if not isinstance(model, UVMModule):
            raise UVMConfigError(f"Expected UVMModule, got {type(model).__name__}.")
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                logits = self.predict_logits(model, images)
                probs = torch.exp(log_softmax(logits.to(dtype=torch.float32), dim=1))
                preds = logits.argmax(dim=1).to(dtype=torch.int64)
                return ClassificationPrediction(
                    logits=logits,
                    probabilities=probs,
                    predicted_labels=preds,
                    vocabulary=self._vocab,
                )
        finally:
            model.train(was_training)

    def train_step(self, model: UVMModule, batch: Any) -> TaskStepResult:
        """Compute forward logits, cross-entropy loss, and batch accuracy."""
        images, labels = _validate_cls_batch_contract(batch)
        val_vocab_fn = getattr(batch, "validate_against_vocabulary", None)
        if callable(val_vocab_fn):
            val_vocab_fn(self._vocab)
        else:
            _validate_cls_labels_tensor(
                labels,
                batch_size=images.batch_size,
                expected_device=images.device,
                num_classes=self._vocab.num_classes,
            )
        logits = self.predict_logits(model, images)
        loss = cross_entropy_loss(logits, labels, reduction="mean")
        with torch.no_grad():
            preds = logits.argmax(dim=1)
            acc = float((preds == labels).float().mean().item())
        return TaskStepResult(
            loss=loss,
            batch_size=images.batch_size,
            primary_metric=acc,
            metrics={"accuracy": acc},
            loss_reduction="mean",
        )

    def evaluate(
        self,
        model: UVMModule,
        dataloader: Iterable[Any],
        device: torch.device,
    ) -> TaskEvalResult:
        """Evaluate ``model`` across ``dataloader`` and compute full classification metrics."""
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
                    images, labels = _validate_cls_batch_contract(batch)
                    val_vocab_fn = getattr(batch, "validate_against_vocabulary", None)
                    if callable(val_vocab_fn):
                        val_vocab_fn(self._vocab)
                    else:
                        _validate_cls_labels_tensor(
                            labels,
                            batch_size=images.batch_size,
                            expected_device=images.device,
                            num_classes=self._vocab.num_classes,
                        )
                    logits = self.predict_logits(model, images)
                    loss_val = float(cross_entropy_loss(logits, labels, reduction="mean").item())
                    total_loss += loss_val * images.batch_size
                    total_samples += images.batch_size
                    pred_chunks.append(logits.argmax(dim=1).to(dtype=torch.int64))
                    target_chunks.append(labels.to(dtype=torch.int64))
        finally:
            model.train(was_training)

        if total_samples == 0:
            raise UVMDataValidationError("Cannot evaluate VisionClassificationTask on 0 samples.")

        all_preds = torch.cat(pred_chunks, dim=0)
        all_targets = torch.cat(target_chunks, dim=0)
        cls_metrics: ClassificationMetrics = compute_classification_metrics(
            all_preds, all_targets, num_classes=self._vocab.num_classes
        )
        mean_loss = total_loss / float(total_samples)
        return TaskEvalResult(
            loss=mean_loss,
            primary_metric_name="accuracy",
            primary_metric_value=cls_metrics.accuracy,
            metrics={
                "accuracy": cls_metrics.accuracy,
                "macro_precision": cls_metrics.macro_precision,
                "macro_recall": cls_metrics.macro_recall,
                "macro_f1": cls_metrics.macro_f1,
                "weighted_f1": cls_metrics.weighted_f1,
            },
            details=cls_metrics,
        )
