"""Unit tests for UVM Vision v0.3-A3-1 task implementations, schemas, and contracts."""

from __future__ import annotations

import pytest
import torch

from uvm.architectures import (
    UVMBackboneConfig,
    UVMCounterConfig,
    UVMPANNeckConfig,
    UVMRegressorConfig,
    UVMSegmenterConfig,
    build_counter,
    build_regressor,
    build_segmenter,
)
from uvm.core.contracts import (
    ModelSpecAwareTaskProtocol,
    PredictableTaskProtocol,
    TrainableTaskProtocol,
)
from uvm.core.exceptions import UVMConfigError, UVMDataValidationError, UVMNumericalError
from uvm.core.schema import ClassVocabulary, OutputSchema
from uvm.core.specs import DatasetReference, ModelSpec
from uvm.tasks import (
    VISION_COUNTING_TASK_TYPE,
    VISION_REGRESSION_TASK_TYPE,
    VISION_SEGMENTATION_TASK_TYPE,
    CountingPrediction,
    RegressionPrediction,
    SegmentationPrediction,
    TargetNormalization,
    VisionClassificationTask,
    VisionClassificationTaskProtocol,
    VisionCountingLossConfig,
    VisionCountingTask,
    VisionCountingTaskProtocol,
    VisionDetectionTaskProtocol,
    VisionFCOSDetectionTask,
    VisionRegressionLossConfig,
    VisionRegressionTask,
    VisionRegressionTaskProtocol,
    VisionSegmentationLossConfig,
    VisionSegmentationTask,
    VisionSegmentationTaskProtocol,
    VisionTaskProtocol,
    build_vision_classification_schema,
    build_vision_counting_schema,
    build_vision_detection_schema,
    build_vision_regression_schema,
    build_vision_segmentation_schema,
    validate_vision_counting_schema,
    validate_vision_regression_schema,
    validate_vision_segmentation_schema,
)
from uvm.vision.core import ChannelSemantics, ImageLayout, PixelRangePolicy, VisionInputSpec
from uvm.vision.inputs import VisionImage, VisionImageBatch

pytestmark = pytest.mark.unit


def _make_input_spec(h: int = 64, w: int = 64) -> VisionInputSpec:
    return VisionInputSpec(
        num_channels=3,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
        expected_height=h,
        expected_width=w,
    )


def _make_image_batch(n: int = 2, h: int = 64, w: int = 64) -> VisionImageBatch:
    tensor = torch.rand((n, 3, h, w), dtype=torch.float32)
    return VisionImageBatch(
        tensor=tensor,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )


def _make_single_image(h: int = 64, w: int = 64) -> VisionImage:
    return VisionImage(
        tensor=torch.rand((3, h, w), dtype=torch.float32),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.CHW,
    )


def _dummy_ds_ref() -> DatasetReference:
    return DatasetReference(
        dataset_name="synthetic_a3",
        split="train",
        version="1.0",
        num_samples=4,
        content_hash="0" * 64,
    )


# ---------------------------------------------------------------------------
# Semantic Segmentation Task Tests
# ---------------------------------------------------------------------------


def test_segmentation_schema_and_model_spec_validation() -> None:
    vocab = ClassVocabulary(classes=("background", "pipe"))
    spec = _make_input_spec()
    schema = build_vision_segmentation_schema(vocab, ignore_index=255, input_spec=spec)
    assert schema.task_type == VISION_SEGMENTATION_TASK_TYPE
    validate_vision_segmentation_schema(schema)

    task = VisionSegmentationTask(
        vocabulary=vocab,
        ignore_index=255,
        input_spec=spec,
        requires_input_spec=True,
        output_schema=schema,
    )
    assert isinstance(task, TrainableTaskProtocol)
    assert isinstance(task, ModelSpecAwareTaskProtocol)
    assert isinstance(task, PredictableTaskProtocol)
    assert isinstance(task, VisionSegmentationTaskProtocol)
    assert isinstance(task, VisionTaskProtocol)
    assert task.num_classes == 2
    assert task.ignore_index == 255

    model_spec = ModelSpec(
        architecture_name="uvm_segmenter",
        architecture_config={"num_classes": 2},
        output_schema=schema,
        dataset_reference=_dummy_ds_ref(),
        preprocessing_spec=spec.to_preprocessing_spec(),
    )
    task.validate_model_spec(model_spec)

    bad_spec = ModelSpec(
        architecture_name="uvm_segmenter",
        architecture_config={"num_classes": 3},
        output_schema=schema,
        dataset_reference=_dummy_ds_ref(),
        preprocessing_spec=spec.to_preprocessing_spec(),
    )
    with pytest.raises(UVMConfigError, match="num_classes"):
        task.validate_model_spec(bad_spec)

    with pytest.raises(UVMConfigError, match="overlap"):
        build_vision_segmentation_schema(vocab, ignore_index=1)


def test_segmentation_train_step_ignore_all_ignored_eval_and_predict() -> None:
    vocab = ClassVocabulary(classes=("bg", "fg"))
    spec = _make_input_spec(64, 64)
    task = VisionSegmentationTask(
        vocabulary=vocab,
        ignore_index=255,
        input_spec=spec,
        loss_config=VisionSegmentationLossConfig(ce_weight=1.0, dice_weight=0.5),
    )
    bb = UVMBackboneConfig.from_preset("nano", out_indices=(2, 3, 4, 5))
    neck = UVMPANNeckConfig.for_preset("nano")
    model = build_segmenter(config=UVMSegmenterConfig(backbone=bb, neck=neck, num_classes=2))

    # Normal train_step with ignore_index pixels
    imgs = _make_image_batch(2, 64, 64)
    masks = torch.zeros((2, 64, 64), dtype=torch.int64)
    masks[:, :16, :16] = 1
    masks[:, 0, 0] = 255
    step = task.train_step(model, (imgs, masks))
    assert step.loss.requires_grad
    assert torch.isfinite(step.loss)
    step.loss.backward()
    assert step.metrics["valid_pixels"] == float(2 * (64 * 64 - 1))

    # All-ignored batch produces differentiable zero loss safely
    model.zero_grad()
    all_ign = torch.full((2, 64, 64), 255, dtype=torch.int64)
    step_ign = task.train_step(model, {"images": imgs, "masks": all_ign})
    assert float(step_ign.loss.item()) == 0.0
    assert step_ign.primary_metric is None
    assert step_ign.metrics["valid_pixels"] == 0.0
    step_ign.loss.backward()

    # Confusion-matrix accumulation across two batches (not batch-averaged IoU)
    # Batch 1: only class 0 present and predicted perfectly -> IoU_0 = 1.0 (class 1 absent)
    # Batch 2: class 1 present and predicted 50% IoU (2 TP, 1 FP, 1 FN -> IoU=0.5)
    class _FixedSegModel(type(model)):
        def __init__(self, logits_seq: list[torch.Tensor]) -> None:
            super().__init__(UVMSegmenterConfig(backbone=bb, neck=neck, num_classes=2))
            self._logits_seq = list(logits_seq)
            self._idx = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self._logits_seq[self._idx]
            self._idx += 1
            return out

    l1 = torch.zeros((1, 2, 2, 2), dtype=torch.float32)
    l1[0, 0] = 10.0  # predicts 0 everywhere
    t1 = torch.zeros((1, 2, 2), dtype=torch.int64)

    l2 = torch.zeros((1, 2, 2, 2), dtype=torch.float32)
    l2[0, 0, 0, :] = 10.0  # row 0 pred=0
    l2[0, 1, 1, :] = 10.0  # row 1 pred=1
    t2 = torch.tensor([[[0, 1], [1, 0]]], dtype=torch.int64)  # row0=[0,1], row1=[1,0]

    eval_task = VisionSegmentationTask(vocabulary=vocab, ignore_index=255)
    eval_res = eval_task.evaluate(
        _FixedSegModel([l1, l2]),
        [(_make_image_batch(1, 2, 2), t1), (_make_image_batch(1, 2, 2), t2)],
        torch.device("cpu"),
    )
    # Accumulated CM over 8 pixels:
    # GT=0: 4 (b1) + 2 (b2) = 6; pred=0 on 5, pred=1 on 1 -> TP0=5, FP0=1, FN0=1 -> IoU0=5/7
    # GT=1: 2 (b2); pred=1 on 1, pred=0 on 1 -> TP1=1, FP1=1, FN1=1 -> IoU1=1/3
    expected_miou = ((5.0 / 7.0) + (1.0 / 3.0)) / 2.0
    assert eval_res.primary_metric_name == "seg_mean_iou"
    assert abs(eval_res.primary_metric_value - expected_miou) < 1e-6
    assert "mean_dice" in eval_res.metrics
    assert abs(eval_res.metrics["pixel_accuracy"] - (6.0 / 8.0)) < 1e-6

    # All-ignored eval raises UVMDataValidationError
    with pytest.raises(UVMDataValidationError, match="0 valid"):
        task.evaluate(model, [(imgs, all_ign)], torch.device("cpu"))

    # Single-image and batch prediction
    pred_single = task.predict(model, _make_single_image(64, 64))
    assert isinstance(pred_single, SegmentationPrediction)
    assert pred_single.logits.shape == (1, 2, 64, 64)
    assert pred_single.predicted_masks.shape == (1, 64, 64)

    pred_batch = task.predict(model, imgs)
    assert pred_batch.logits.shape == (2, 2, 64, 64)


# ---------------------------------------------------------------------------
# Regression Task Tests
# ---------------------------------------------------------------------------


def test_regression_schema_normalization_losses_metrics_and_predict() -> None:
    spec = _make_input_spec(64, 64)
    norm = TargetNormalization(mean=(10.0, 2.0), std=(2.0, 0.5))
    schema = build_vision_regression_schema(
        ("diameter_mm", "thickness_mm"),
        units={"diameter_mm": "mm", "thickness_mm": "mm"},
        target_normalization=norm,
        input_spec=spec,
    )
    assert schema.task_type == VISION_REGRESSION_TASK_TYPE
    assert schema.vocabulary is None
    validate_vision_regression_schema(schema)

    # Reject fake vocabulary on regression schema
    bad_schema = OutputSchema(
        task_type=VISION_REGRESSION_TASK_TYPE,
        output_kind="continuous_vector",
        fields=("a",),
        vocabulary=ClassVocabulary(classes=("x", "y")),
        metadata={"target_dim": 1},
    )
    with pytest.raises(UVMConfigError, match="must not define a ClassVocabulary"):
        validate_vision_regression_schema(bad_schema)

    bb = UVMBackboneConfig.from_preset("nano", out_indices=(5,))
    model = build_regressor(config=UVMRegressorConfig(backbone=bb, target_dim=2))

    for loss_type in ("mse", "l1", "huber"):
        task = VisionRegressionTask(
            target_names=("diameter_mm", "thickness_mm"),
            units={"diameter_mm": "mm", "thickness_mm": "mm"},
            target_normalization=norm,
            input_spec=spec,
            loss_config=VisionRegressionLossConfig(loss_type=loss_type, huber_delta=0.5),
            output_schema=schema,
        )
        assert isinstance(task, TrainableTaskProtocol)
        assert isinstance(task, ModelSpecAwareTaskProtocol)
        assert isinstance(task, PredictableTaskProtocol)
        assert isinstance(task, VisionRegressionTaskProtocol)
        assert isinstance(task, VisionTaskProtocol)

        imgs = _make_image_batch(2, 64, 64)
        targets = torch.tensor([[12.0, 2.5], [8.0, float("nan")]], dtype=torch.float32)
        mask = torch.tensor([[True, True], [True, False]], dtype=torch.bool)
        step = task.train_step(model, (imgs, targets, mask))
        assert torch.isfinite(step.loss)
        step.loss.backward()
        model.zero_grad()

        # All-invalid target batch returns differentiable zero
        all_false = torch.zeros((2, 2), dtype=torch.bool)
        step_zero = task.train_step(model, (imgs, targets, all_false))
        assert float(step_zero.loss.item()) == 0.0
        step_zero.loss.backward()
        model.zero_grad()

    # Exact normalization/denormalization verification
    class _ConstRegModel(type(model)):
        def __init__(self) -> None:
            super().__init__(UVMRegressorConfig(backbone=bb, target_dim=2))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Normalized [1.0, -2.0] -> denormalized [10 + 2*1, 2 + 0.5*(-2)] = [12.0, 1.0]
            n = x.shape[0]
            return torch.tensor([[1.0, -2.0]], dtype=x.dtype, device=x.device).expand(n, 2)

    reg_task = VisionRegressionTask(
        target_names=("diameter_mm", "thickness_mm"),
        units={"diameter_mm": "mm", "thickness_mm": "mm"},
        target_normalization=norm,
        input_spec=spec,
        output_schema=schema,
    )
    const_model = _ConstRegModel()
    pred_single = reg_task.predict(const_model, _make_single_image(64, 64))
    assert isinstance(pred_single, RegressionPrediction)
    assert torch.allclose(pred_single.raw_values, torch.tensor([[1.0, -2.0]]))
    assert torch.allclose(pred_single.values, torch.tensor([[12.0, 1.0]]))

    pred_batch = reg_task.predict(const_model, _make_image_batch(3, 64, 64))
    assert pred_batch.values.shape == (3, 2)

    # Evaluate in original units (including constant targets -> undefined R2 handled safely)
    eval_targets = torch.tensor([[12.0, 1.0], [12.0, 1.0]], dtype=torch.float32)
    eval_res = reg_task.evaluate(
        const_model, [(_make_image_batch(2, 64, 64), eval_targets)], torch.device("cpu")
    )
    assert eval_res.primary_metric_name == "mae"
    assert abs(eval_res.metrics["mae"]) < 1e-6
    assert abs(eval_res.metrics["mse"]) < 1e-6
    assert abs(eval_res.metrics["rmse"]) < 1e-6
    assert eval_res.metrics["r2_defined"] == 0.0
    assert eval_res.metrics["r2"] == 0.0


# ---------------------------------------------------------------------------
# Counting Task Tests
# ---------------------------------------------------------------------------


def test_counting_schema_train_eval_zero_count_and_predict() -> None:
    spec = _make_input_spec(64, 64)
    schema = build_vision_counting_schema(unit="pipes", input_spec=spec)
    assert schema.task_type == VISION_COUNTING_TASK_TYPE
    assert schema.vocabulary is None
    validate_vision_counting_schema(schema)

    task = VisionCountingTask(
        unit="pipes",
        input_spec=spec,
        requires_input_spec=True,
        loss_config=VisionCountingLossConfig(loss_type="l1"),
        output_schema=schema,
    )
    assert isinstance(task, TrainableTaskProtocol)
    assert isinstance(task, ModelSpecAwareTaskProtocol)
    assert isinstance(task, PredictableTaskProtocol)
    assert isinstance(task, VisionCountingTaskProtocol)
    assert isinstance(task, VisionTaskProtocol)
    assert task.unit == "pipes"

    bb = UVMBackboneConfig.from_preset("nano", out_indices=(5,))
    model = build_counter(config=UVMCounterConfig(backbone=bb))

    imgs = _make_image_batch(2, 64, 64)
    counts = torch.tensor([0.0, 3.0], dtype=torch.float32)
    step = task.train_step(model, (imgs, counts))
    assert step.loss.requires_grad
    step.loss.backward()

    # Negative, bool, and NaN targets rejected
    with pytest.raises(UVMDataValidationError):
        task.train_step(model, (imgs, torch.tensor([-1.0, 2.0])))
    with pytest.raises(UVMDataValidationError):
        task.train_step(model, (imgs, torch.tensor([True, False])))
    with pytest.raises(UVMNumericalError):
        task.train_step(model, (imgs, torch.tensor([float("nan"), 1.0])))

    eval_res = task.evaluate(model, [(imgs, counts)], torch.device("cpu"))
    assert eval_res.primary_metric_name == "count_mae"
    assert "count_rmse" in eval_res.metrics
    assert "mean_count_error" in eval_res.metrics
    assert "zero_scene_mae" in eval_res.metrics
    assert "non_zero_mape" in eval_res.metrics

    pred_single = task.predict(model, _make_single_image(64, 64))
    assert isinstance(pred_single, CountingPrediction)
    assert pred_single.raw_counts.shape == (1,)
    assert pred_single.rounded_counts.dtype == torch.int64
    assert float(pred_single.raw_counts.min().item()) >= 0.0

    pred_batch = task.predict(model, imgs)
    assert pred_batch.raw_counts.shape == (2,)
    assert pred_batch.unit == "pipes"


# ---------------------------------------------------------------------------
# Backward Compatibility for Classification & Detection Tasks
# ---------------------------------------------------------------------------


def test_existing_classification_and_detection_protocols_preserved() -> None:
    vocab = ClassVocabulary(classes=("a", "b"))
    spec = _make_input_spec(64, 64)
    cls_schema = build_vision_classification_schema(vocab, input_spec=spec)
    cls_task = VisionClassificationTask(
        vocabulary=vocab, input_spec=spec, output_schema=cls_schema
    )
    assert isinstance(cls_task, VisionClassificationTaskProtocol)
    assert isinstance(cls_task, VisionTaskProtocol)
    assert cls_task.num_classes == 2

    det_schema = build_vision_detection_schema(vocab, input_spec=spec)
    det_task = VisionFCOSDetectionTask(
        vocabulary=vocab, input_spec=spec, output_schema=det_schema
    )
    assert isinstance(det_task, VisionDetectionTaskProtocol)
    assert isinstance(det_task, VisionTaskProtocol)
    assert det_task.num_classes == 2
