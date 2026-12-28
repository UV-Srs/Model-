"""Independent semantic segmentation task contracts compatible with UVM Core & IMI."""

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
from uvm.core.schema import (
    ClassVocabulary,
    OutputSchema,
    validate_finite_float,
)
from uvm.core.specs import ModelSpec
from uvm.core.validation import assert_finite
from uvm.ops.losses import dice_loss, log_softmax, pixel_cross_entropy_loss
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
from uvm.vision.task_metrics import SegmentationMetrics

VISION_SEGMENTATION_TASK_TYPE: str = "semantic_segmentation"


def _validate_ignore_index(ignore_index: Any, *, num_classes: int) -> int:
    if isinstance(ignore_index, bool) or not isinstance(ignore_index, int) or ignore_index < 0:
        raise UVMConfigError(
            f"ignore_index must be a non-negative int, got {ignore_index!r}."
        )
    if 0 <= ignore_index < num_classes:
        raise UVMConfigError(
            f"ignore_index={ignore_index} cannot overlap valid class range [0, {num_classes})."
        )
    return ignore_index


def _validate_seg_masks_tensor(
    masks: torch.Tensor,
    *,
    batch_size: int,
    spatial_hw: tuple[int, int],
    expected_device: torch.device,
    num_classes: int,
    ignore_index: int,
) -> torch.Tensor:
    validate_strided_tensor(masks, label="VisionSegmentationBatch.masks")
    if masks.dtype == torch.bool or masks.dtype not in SUPPORTED_LABEL_DTYPES:
        raise UVMDataValidationError(
            f"Segmentation masks must use an integer dtype, got {masks.dtype}."
        )
    expected_shape = (batch_size, spatial_hw[0], spatial_hw[1])
    if tuple(masks.shape) != expected_shape:
        raise UVMShapeError(
            f"Segmentation masks must have shape {expected_shape}, got {tuple(masks.shape)}."
        )
    ensure_same_device(masks, torch.empty((), device=expected_device))
    cleaned = masks.to(dtype=torch.int64) if masks.dtype != torch.int64 else masks
    valid_px = cleaned != ignore_index
    if bool(valid_px.any().item()):
        vals = cleaned[valid_px]
        min_v = int(vals.min().item())
        max_v = int(vals.max().item())
        if min_v < 0 or max_v >= num_classes:
            raise UVMDataValidationError(
                f"Segmentation mask values outside [0, {num_classes}) "
                f"(excluding ignore_index={ignore_index}): [{min_v}, {max_v}]."
            )
    return cleaned


def _extract_seg_batch_fields(
    batch: Any,
) -> tuple[VisionImageBatch, torch.Tensor, tuple[tuple[int, int, int, int], ...] | None]:
    if isinstance(batch, Mapping):
        if "images" not in batch or "masks" not in batch:
            raise UVMConfigError("Mapping batch must contain 'images' and 'masks'.")
        images = batch["images"]
        masks = batch["masks"]
        valid_regions = batch.get("valid_regions")
    elif isinstance(batch, tuple) and len(batch) == 2:
        images, masks = batch
        valid_regions = None
    elif hasattr(batch, "images") and hasattr(batch, "masks"):
        images = batch.images
        masks = batch.masks
        valid_regions = getattr(batch, "valid_regions", None)
    else:
        raise UVMConfigError(
            "Segmentation batch must be CollatedSegmentationBatch, (images, masks), or "
            f"Mapping with 'images'/'masks', got {type(batch).__name__}."
        )
    if not isinstance(images, VisionImageBatch):
        raise UVMConfigError(
            f"Segmentation batch images must be VisionImageBatch, got {type(images).__name__}."
        )
    images.validate()
    if not isinstance(masks, torch.Tensor):
        raise UVMConfigError(
            f"Segmentation batch masks must be torch.Tensor, got {type(masks).__name__}."
        )
    return images, masks, valid_regions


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


@dataclass(frozen=True)
class VisionSegmentationLossConfig:
    """Validated loss configuration for ``VisionSegmentationTask``."""

    ce_weight: float = 1.0
    dice_weight: float = 0.5
    include_absent_classes: bool = False
    dice_eps: float = 1e-6

    def __post_init__(self) -> None:
        ce_w = validate_finite_float(
            self.ce_weight, "VisionSegmentationLossConfig.ce_weight", min_value=0.0
        )
        dice_w = validate_finite_float(
            self.dice_weight, "VisionSegmentationLossConfig.dice_weight", min_value=0.0
        )
        if ce_w + dice_w <= 0.0:
            raise UVMConfigError("ce_weight + dice_weight must be > 0.")
        if not isinstance(self.include_absent_classes, bool):
            raise UVMConfigError("include_absent_classes must be a bool.")
        eps = validate_finite_float(
            self.dice_eps,
            "VisionSegmentationLossConfig.dice_eps",
            min_value=0.0,
            strictly_greater=True,
        )
        object.__setattr__(self, "ce_weight", ce_w)
        object.__setattr__(self, "dice_weight", dice_w)
        object.__setattr__(self, "dice_eps", eps)


def build_vision_segmentation_schema(
    vocabulary: ClassVocabulary,
    *,
    ignore_index: int = 255,
    input_spec: VisionInputSpec | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> OutputSchema:
    """Construct a hashed semantic segmentation ``OutputSchema``."""
    if not isinstance(vocabulary, ClassVocabulary):
        raise UVMConfigError(
            f"vocabulary must be ClassVocabulary, got {type(vocabulary).__name__}."
        )
    if vocabulary.num_classes < 2:
        raise UVMConfigError(
            f"Semantic segmentation requires num_classes >= 2, got {vocabulary.num_classes}."
        )
    ign = _validate_ignore_index(ignore_index, num_classes=vocabulary.num_classes)
    merged_meta = merge_vision_schema_metadata(
        metadata, input_spec=input_spec, extra={"ignore_index": ign}
    )
    return OutputSchema(
        task_type=VISION_SEGMENTATION_TASK_TYPE,
        output_kind="dense_class_logits",
        fields=("seg_logits",),
        vocabulary=vocabulary,
        units={},
        schema_version=1,
        metadata=merged_meta,
    )


def validate_vision_segmentation_schema(schema: OutputSchema) -> None:
    """Verify an ``OutputSchema`` satisfies UVM semantic segmentation requirements."""
    validate_vision_schema_header(
        schema,
        expected_task_type=VISION_SEGMENTATION_TASK_TYPE,
        expected_output_kind="dense_class_logits",
        expected_fields=("seg_logits",),
        task_label="Vision segmentation",
        require_vocabulary=True,
    )
    assert schema.vocabulary is not None
    if schema.vocabulary.num_classes < 2:
        raise UVMConfigError(
            "Vision segmentation requires ClassVocabulary with num_classes >= 2."
        )
    if schema.units:
        raise UVMConfigError(
            f"Vision segmentation requires empty units, got {dict(schema.units)!r}."
        )
    if "ignore_index" not in schema.metadata:
        raise UVMConfigError("Vision segmentation OutputSchema.metadata missing 'ignore_index'.")
    _validate_ignore_index(
        schema.metadata["ignore_index"], num_classes=schema.vocabulary.num_classes
    )


@runtime_checkable
class VisionSegmentationTaskProtocol(VisionTaskProtocol, Protocol):
    """Minimum structural contract for UVM semantic segmentation tasks."""

    @property
    def num_classes(self) -> int:
        """Return the number of segmentation classes declared by this task."""

    @property
    def ignore_index(self) -> int:
        """Return the ignore label index excluded from loss and metrics."""

    def predict_logits(self, model: UVMModule, images: VisionImageBatch) -> torch.Tensor:
        """Run forward inference returning ``(N, num_classes, H, W)`` logits."""


@dataclass(frozen=True, slots=True)
class SegmentationPrediction:
    """Validated semantic segmentation inference output."""

    logits: torch.Tensor
    probabilities: torch.Tensor
    predicted_masks: torch.Tensor
    vocabulary: ClassVocabulary
    valid_regions: tuple[tuple[int, int, int, int], ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.vocabulary, ClassVocabulary):
            raise UVMConfigError("SegmentationPrediction.vocabulary must be ClassVocabulary.")
        validate_strided_tensor(self.logits, label="SegmentationPrediction.logits")
        validate_strided_tensor(
            self.probabilities, label="SegmentationPrediction.probabilities"
        )
        validate_strided_tensor(
            self.predicted_masks, label="SegmentationPrediction.predicted_masks"
        )
        if self.logits.ndim != 4 or self.logits.shape[0] < 1:
            raise UVMShapeError(
                f"SegmentationPrediction.logits must be 4D (N, K, H, W), "
                f"got {tuple(self.logits.shape)}."
            )
        n, k, h, w = (int(d) for d in self.logits.shape)
        if k != self.vocabulary.num_classes:
            raise UVMShapeError(
                f"SegmentationPrediction.logits channel dim {k} mismatches "
                f"vocabulary num_classes={self.vocabulary.num_classes}."
            )
        if tuple(self.probabilities.shape) != (n, k, h, w):
            raise UVMShapeError(
                f"probabilities shape {tuple(self.probabilities.shape)} mismatches logits."
            )
        if tuple(self.predicted_masks.shape) != (n, h, w) or (
            self.predicted_masks.dtype != torch.int64
        ):
            raise UVMShapeError(
                f"predicted_masks must be int64 of shape ({n}, {h}, {w}), "
                f"got {self.predicted_masks.dtype} {tuple(self.predicted_masks.shape)}."
            )

    @property
    def batch_size(self) -> int:
        return int(self.logits.shape[0])


def _validate_segmentation_logits(
    logits: torch.Tensor,
    *,
    expected_batch_size: int,
    expected_num_classes: int,
    expected_spatial_hw: tuple[int, int],
    expected_device: torch.device,
) -> torch.Tensor:
    dev = validate_strided_tensor(logits, label="segmentation_logits")
    if logits.dtype not in SUPPORTED_FLOAT_DTYPES:
        raise UVMDataValidationError(
            f"segmentation_logits must be floating-point, got {logits.dtype}."
        )
    expected_shape = (
        expected_batch_size,
        expected_num_classes,
        expected_spatial_hw[0],
        expected_spatial_hw[1],
    )
    if tuple(logits.shape) != expected_shape:
        raise UVMShapeError(
            f"segmentation_logits shape {tuple(logits.shape)} incompatible with expected "
            f"{expected_shape}."
        )
    if not devices_match(dev, expected_device):
        ensure_same_device(logits, torch.empty((), device=expected_device))
    return assert_finite(logits, name="segmentation_logits")


class VisionSegmentationTask:
    """Task-layer integration for UVM semantic segmentation models."""

    task_name: str = VISION_SEGMENTATION_TASK_TYPE

    def __init__(
        self,
        *,
        vocabulary: ClassVocabulary,
        ignore_index: int = 255,
        input_spec: VisionInputSpec | None = None,
        requires_input_spec: bool = False,
        loss_config: VisionSegmentationLossConfig | None = None,
        output_schema: OutputSchema | None = None,
    ) -> None:
        if not isinstance(vocabulary, ClassVocabulary):
            raise UVMConfigError(
                f"vocabulary must be ClassVocabulary, got {type(vocabulary).__name__}."
            )
        if vocabulary.num_classes < 2:
            raise UVMConfigError(
                f"VisionSegmentationTask requires num_classes >= 2, got {vocabulary.num_classes}."
            )
        ign = _validate_ignore_index(ignore_index, num_classes=vocabulary.num_classes)
        if input_spec is not None and not isinstance(input_spec, VisionInputSpec):
            raise UVMConfigError(
                f"input_spec must be VisionInputSpec or None, got {type(input_spec).__name__}."
            )
        if not isinstance(requires_input_spec, bool):
            raise UVMConfigError("requires_input_spec must be a bool.")
        if requires_input_spec and input_spec is None:
            raise UVMConfigError("requires_input_spec=True requires a non-None input_spec.")

        self._vocab = vocabulary
        self._ignore_index = ign
        self._input_spec = input_spec
        self._requires_input_spec = requires_input_spec
        self._loss_config = (
            VisionSegmentationLossConfig() if loss_config is None else loss_config
        )
        if not isinstance(self._loss_config, VisionSegmentationLossConfig):
            raise UVMConfigError("loss_config must be VisionSegmentationLossConfig or None.")
        self._rng_context: ScopedRNGContext | None = None

        if output_schema is None:
            self._output_schema = build_vision_segmentation_schema(
                vocabulary=vocabulary, ignore_index=ign, input_spec=input_spec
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
    def num_classes(self) -> int:
        return self._vocab.num_classes

    @property
    def ignore_index(self) -> int:
        return self._ignore_index

    @property
    def loss_config(self) -> VisionSegmentationLossConfig:
        return self._loss_config

    def bind_rng_context(self, rng_context: ScopedRNGContext | None) -> None:
        if rng_context is not None and not isinstance(rng_context, ScopedRNGContext):
            raise UVMConfigError(
                f"rng_context must be ScopedRNGContext or None, got {type(rng_context).__name__}."
            )
        self._rng_context = rng_context

    def validate_output_schema(self, schema: OutputSchema) -> None:
        validate_vision_segmentation_schema(schema)
        if schema.vocabulary != self._vocab:
            raise UVMConfigError("Task vocabulary mismatches OutputSchema vocabulary.")
        if schema.metadata["ignore_index"] != self._ignore_index:
            raise UVMConfigError(
                f"Task ignore_index={self._ignore_index} mismatches "
                f"OutputSchema ignore_index={schema.metadata['ignore_index']}."
            )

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
        images, masks, _ = _extract_seg_batch_fields(batch)
        target = resolve_device(device)
        to_fn = getattr(batch, "to", None)
        if callable(to_fn):
            moved = to_fn(target)
            _extract_seg_batch_fields(moved)
            return moved
        if devices_match(images.device, target) and devices_match(masks.device, target):
            return batch
        moved_imgs = images.to(target)
        moved_masks = move_to_device(masks, target)
        if isinstance(batch, Mapping):
            out = dict(batch)
            out["images"] = moved_imgs
            out["masks"] = moved_masks
            return out
        return (moved_imgs, moved_masks)

    def predict_logits(self, model: UVMModule, images: VisionImageBatch) -> torch.Tensor:
        """Validate inputs and compute ``(N, num_classes, H, W)`` logits."""
        self.validate_input_batch(images)
        nchw = images.to_nchw()
        _ensure_model_tensor_compatibility(model, nchw.tensor)
        logits = model(nchw.tensor)
        if not isinstance(logits, torch.Tensor):
            raise UVMConfigError(
                f"Segmentation model must return a torch.Tensor, got {type(logits).__name__}."
            )
        return _validate_segmentation_logits(
            logits,
            expected_batch_size=images.batch_size,
            expected_num_classes=self._vocab.num_classes,
            expected_spatial_hw=images.spatial_size,
            expected_device=images.device,
        )

    def predict(
        self,
        model: UVMModule,
        inputs: Any,
    ) -> SegmentationPrediction:
        """Run inference in eval/no_grad mode on a single image, batch, or collated batch."""
        valid_regions: tuple[tuple[int, int, int, int], ...] | None = None
        if isinstance(inputs, VisionImage):
            images = inputs.to_batch()
        elif isinstance(inputs, VisionImageBatch):
            images = inputs
        elif hasattr(inputs, "images") and isinstance(inputs.images, VisionImageBatch):
            images = inputs.images
            valid_regions = getattr(inputs, "valid_regions", None)
        else:
            raise UVMConfigError(
                "VisionSegmentationTask.predict() expects VisionImage, VisionImageBatch, "
                f"or CollatedSegmentationBatch, got {type(inputs).__name__}."
            )
        if not isinstance(model, UVMModule):
            raise UVMConfigError(f"Expected UVMModule, got {type(model).__name__}.")
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                logits = self.predict_logits(model, images)
                probs = torch.exp(log_softmax(logits.to(dtype=torch.float32), dim=1))
                pred_masks = logits.argmax(dim=1).to(dtype=torch.int64)
                return SegmentationPrediction(
                    logits=logits,
                    probabilities=probs,
                    predicted_masks=pred_masks,
                    vocabulary=self._vocab,
                    valid_regions=valid_regions,
                )
        finally:
            model.train(was_training)

    def _compute_batch_losses(
        self, logits: torch.Tensor, masks: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ce_loss = pixel_cross_entropy_loss(
            logits, masks, ignore_index=self._ignore_index, reduction="mean"
        )
        d_loss = dice_loss(
            logits,
            masks,
            ignore_index=self._ignore_index,
            eps=self._loss_config.dice_eps,
            include_absent_classes=self._loss_config.include_absent_classes,
        )
        total = (
            self._loss_config.ce_weight * ce_loss
            + self._loss_config.dice_weight * d_loss
        )
        return total, ce_loss, d_loss

    def train_step(self, model: UVMModule, batch: Any) -> TaskStepResult:
        """Compute forward logits, pixel CE + Dice loss, and batch pixel accuracy."""
        images, raw_masks, _ = _extract_seg_batch_fields(batch)
        val_vocab_fn = getattr(batch, "validate_against_vocabulary", None)
        if callable(val_vocab_fn):
            val_vocab_fn(self._vocab)
        masks = _validate_seg_masks_tensor(
            raw_masks,
            batch_size=images.batch_size,
            spatial_hw=images.spatial_size,
            expected_device=images.device,
            num_classes=self._vocab.num_classes,
            ignore_index=self._ignore_index,
        )
        logits = self.predict_logits(model, images)
        loss, ce_loss, d_loss = self._compute_batch_losses(logits, masks)
        with torch.no_grad():
            valid_px = masks != self._ignore_index
            valid_count = int(valid_px.sum().item())
            metrics: dict[str, float] = {
                "loss_ce": float(ce_loss.item()),
                "loss_dice": float(d_loss.item()),
                "valid_pixels": float(valid_count),
            }
            if valid_count > 0:
                preds = logits.argmax(dim=1)
                p_acc = float((preds[valid_px] == masks[valid_px]).float().mean().item())
                metrics["pixel_accuracy"] = p_acc
            else:
                p_acc = None
        return TaskStepResult(
            loss=loss,
            batch_size=images.batch_size,
            primary_metric=p_acc,
            metrics=metrics,
            loss_reduction="mean",
        )

    def evaluate(
        self,
        model: UVMModule,
        dataloader: Iterable[Any],
        device: torch.device,
    ) -> TaskEvalResult:
        """Evaluate ``model`` by accumulating an ``int64`` confusion matrix across batches."""
        if not isinstance(model, UVMModule):
            raise UVMConfigError(f"Expected UVMModule, got {type(model).__name__}.")
        target_device = ensure_module_device(model, device)
        was_training = model.training
        model.eval()

        k = self._vocab.num_classes
        conf_mat = torch.zeros((k, k), dtype=torch.int64)
        total_loss = 0.0
        total_samples = 0
        total_valid_pixels = 0

        try:
            with torch.no_grad():
                for raw_batch in dataloader:
                    batch = self.move_batch_to_device(raw_batch, target_device)
                    images, raw_masks, _ = _extract_seg_batch_fields(batch)
                    val_vocab_fn = getattr(batch, "validate_against_vocabulary", None)
                    if callable(val_vocab_fn):
                        val_vocab_fn(self._vocab)
                    masks = _validate_seg_masks_tensor(
                        raw_masks,
                        batch_size=images.batch_size,
                        spatial_hw=images.spatial_size,
                        expected_device=images.device,
                        num_classes=k,
                        ignore_index=self._ignore_index,
                    )
                    logits = self.predict_logits(model, images)
                    loss, _, _ = self._compute_batch_losses(logits, masks)
                    total_loss += float(loss.item()) * images.batch_size
                    total_samples += images.batch_size

                    valid_px = masks != self._ignore_index
                    cnt = int(valid_px.sum().item())
                    if cnt > 0:
                        total_valid_pixels += cnt
                        t_val = masks[valid_px].to(dtype=torch.int64, device="cpu")
                        p_val = logits.argmax(dim=1)[valid_px].to(dtype=torch.int64, device="cpu")
                        bins = torch.bincount(t_val * k + p_val, minlength=k * k)
                        conf_mat += bins.reshape(k, k)
        finally:
            model.train(was_training)

        if total_samples == 0:
            raise UVMDataValidationError("Cannot evaluate VisionSegmentationTask on 0 samples.")
        if total_valid_pixels == 0:
            raise UVMDataValidationError(
                "Cannot evaluate VisionSegmentationTask with 0 valid (non-ignored) pixels."
            )

        tp = conf_mat.diag().to(dtype=torch.float64)
        row_sum = conf_mat.sum(dim=1).to(dtype=torch.float64)
        col_sum = conf_mat.sum(dim=0).to(dtype=torch.float64)
        union = row_sum + col_sum - tp
        denom_dice = row_sum + col_sum

        per_class_iou: dict[int, float | None] = {}
        per_class_dice: dict[int, float | None] = {}
        valid_ious: list[float] = []
        valid_dices: list[float] = []
        for cls_idx in range(k):
            u_c = float(union[cls_idx].item())
            if u_c == 0.0:
                per_class_iou[cls_idx] = None
                per_class_dice[cls_idx] = None
            else:
                iou_c = float(tp[cls_idx].item()) / u_c
                dice_c = (2.0 * float(tp[cls_idx].item())) / float(denom_dice[cls_idx].item())
                per_class_iou[cls_idx] = iou_c
                per_class_dice[cls_idx] = dice_c
                valid_ious.append(iou_c)
                valid_dices.append(dice_c)

        pixel_acc = float(tp.sum().item()) / float(total_valid_pixels)
        mean_iou = sum(valid_ious) / float(len(valid_ious))
        mean_dice = sum(valid_dices) / float(len(valid_dices))
        seg_metrics = SegmentationMetrics(
            pixel_accuracy=pixel_acc,
            seg_mean_iou=mean_iou,
            mean_dice=mean_dice,
            per_class_iou=per_class_iou,
            per_class_dice=per_class_dice,
            confusion_matrix=conf_mat,
            valid_pixel_count=total_valid_pixels,
        )
        mean_loss = total_loss / float(total_samples)
        return TaskEvalResult(
            loss=mean_loss,
            primary_metric_name="seg_mean_iou",
            primary_metric_value=mean_iou,
            metrics={
                "seg_mean_iou": mean_iou,
                "mean_dice": mean_dice,
                "pixel_accuracy": pixel_acc,
            },
            details=seg_metrics,
        )


__all__ = [
    "VISION_SEGMENTATION_TASK_TYPE",
    "SegmentationPrediction",
    "VisionSegmentationLossConfig",
    "VisionSegmentationTask",
    "VisionSegmentationTaskProtocol",
    "build_vision_segmentation_schema",
    "validate_vision_segmentation_schema",
]
