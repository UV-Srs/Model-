"""Tests for UVM Vision v0.3-A3-2 registry, factory, and runtime integration."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from uvm.architectures import (
    UVMBackboneConfig,
    UVMCounter,
    UVMCounterConfig,
    UVMPANNeckConfig,
    UVMRegressor,
    UVMRegressorConfig,
    UVMSegmenter,
    UVMSegmenterConfig,
)
from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMNumericalError,
    UVMShapeError,
)
from uvm.core.schema import ClassVocabulary
from uvm.core.specs import DatasetReference, ModelSpec, TrainingSpec
from uvm.data.vision import (
    collate_counting_samples,
    collate_regression_samples,
    collate_segmentation_samples,
)
from uvm.instances.factory import ModelBuilderRegistry, ModelInstanceFactory
from uvm.tasks import (
    CountingPrediction,
    RegressionPrediction,
    SegmentationPrediction,
    TargetNormalization,
    VisionCountingLossConfig,
    VisionCountingTask,
    VisionRegressionLossConfig,
    VisionRegressionTask,
    VisionSegmentationLossConfig,
    VisionSegmentationTask,
    build_vision_counting_schema,
    build_vision_regression_schema,
    build_vision_segmentation_schema,
)
from uvm.vision import (
    AdaptedCountingSample,
    AdaptedRegressionSample,
    AdaptedSegmentationSample,
    SegmentationMask,
)
from uvm.vision.core import ChannelSemantics, ImageLayout, PixelRangePolicy, VisionInputSpec
from uvm.vision.inputs import VisionImage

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


def _make_image(seed: int, h: int = 64, w: int = 64) -> VisionImage:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    tensor = torch.rand((3, h, w), generator=gen, dtype=torch.float32)
    return VisionImage(
        tensor=tensor,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.CHW,
    )


def _make_ds_ref(name: str) -> DatasetReference:
    return DatasetReference(
        dataset_name=name,
        split="train",
        version="1.0",
        num_samples=2,
        content_hash="a" * 64,
    )


def _make_train_spec() -> TrainingSpec:
    return TrainingSpec(
        optimizer_name="adam",
        learning_rate=1e-3,
        batch_size=2,
        epochs=1,
        seed=17,
    )


# ---------------------------------------------------------------------------
# Registry & Validation Tests
# ---------------------------------------------------------------------------


def test_registry_builtins_and_invalid_combinations(tmp_path: Path) -> None:
    reg = ModelBuilderRegistry()
    names = reg.registered_names()
    for expected in (
        "uvm_backbone",
        "uvm_classifier",
        "uvm_counter",
        "uvm_fcos_detector",
        "uvm_mnist_cnn",
        "uvm_regressor",
        "uvm_segmenter",
    ):
        assert expected in names

    empty_reg = ModelBuilderRegistry(register_builtins=False)
    assert empty_reg.registered_names() == ()

    vocab = ClassVocabulary(classes=("bg", "pipe"))
    spec = _make_input_spec()
    bb_seg = UVMBackboneConfig.from_preset("nano", out_indices=(2, 3, 4, 5))
    neck_seg = UVMPANNeckConfig.for_preset("nano")
    seg_cfg = UVMSegmenterConfig(backbone=bb_seg, neck=neck_seg, num_classes=2).to_dict()

    # Wrong task_type for uvm_segmenter
    reg_schema = build_vision_regression_schema(("a",), input_spec=spec)
    with pytest.raises(UVMConfigError, match="semantic_segmentation"):
        reg.build_model(
            ModelSpec(
                architecture_name="uvm_segmenter",
                architecture_config=seg_cfg,
                output_schema=reg_schema,
                dataset_reference=_make_ds_ref("bad_seg"),
                preprocessing_spec=spec.to_preprocessing_spec(),
            )
        )

    # num_classes mismatch for uvm_segmenter
    seg_schema_3 = build_vision_segmentation_schema(
        ClassVocabulary(classes=("bg", "a", "b")), input_spec=spec
    )
    with pytest.raises(UVMConfigError, match="num_classes"):
        reg.build_model(
            ModelSpec(
                architecture_name="uvm_segmenter",
                architecture_config=seg_cfg,
                output_schema=seg_schema_3,
                dataset_reference=_make_ds_ref("bad_nc"),
                preprocessing_spec=spec.to_preprocessing_spec(),
            )
        )

    # target_dim mismatch for uvm_regressor
    bb_1 = UVMBackboneConfig.from_preset("nano", out_indices=(5,))
    reg_cfg = UVMRegressorConfig(backbone=bb_1, target_dim=2).to_dict()
    with pytest.raises(UVMConfigError, match="target_dim"):
        reg.build_model(
            ModelSpec(
                architecture_name="uvm_regressor",
                architecture_config=reg_cfg,
                output_schema=build_vision_regression_schema(("only_one",), input_spec=spec),
                dataset_reference=_make_ds_ref("bad_reg"),
                preprocessing_spec=spec.to_preprocessing_spec(),
            )
        )

    # Wrong task_type for uvm_counter
    cnt_cfg = UVMCounterConfig(backbone=bb_1).to_dict()
    with pytest.raises(UVMConfigError, match="counting"):
        reg.build_model(
            ModelSpec(
                architecture_name="uvm_counter",
                architecture_config=cnt_cfg,
                output_schema=build_vision_segmentation_schema(vocab, input_spec=spec),
                dataset_reference=_make_ds_ref("bad_cnt"),
                preprocessing_spec=spec.to_preprocessing_spec(),
            )
        )


# ---------------------------------------------------------------------------
# End-to-End Runtime: Segmentation, Regression, Counting
# ---------------------------------------------------------------------------


def test_factory_segmentation_train_eval_checkpoint_and_predict(tmp_path: Path) -> None:
    vocab = ClassVocabulary(classes=("bg", "pipe"))
    spec = _make_input_spec(64, 64)
    schema = build_vision_segmentation_schema(vocab, ignore_index=255, input_spec=spec)
    bb = UVMBackboneConfig.from_preset("nano", out_indices=(2, 3, 4, 5))
    neck = UVMPANNeckConfig.for_preset("nano")
    arch_cfg = UVMSegmenterConfig(backbone=bb, neck=neck, num_classes=2).to_dict()
    model_spec = ModelSpec(
        architecture_name="uvm_segmenter",
        architecture_config=arch_cfg,
        output_schema=schema,
        training_spec=_make_train_spec(),
        dataset_reference=_make_ds_ref("seg_ds"),
        preprocessing_spec=spec.to_preprocessing_spec(),
    )
    task = VisionSegmentationTask(
        vocabulary=vocab,
        ignore_index=255,
        input_spec=spec,
        requires_input_spec=True,
        loss_config=VisionSegmentationLossConfig(ce_weight=1.0, dice_weight=0.5),
        output_schema=schema,
    )

    samples = []
    for i in range(2):
        mask_t = torch.zeros((64, 64), dtype=torch.int64)
        mask_t[:32, :32] = 1
        mask_t[0, 0] = 255
        samples.append(
            AdaptedSegmentationSample(
                image=_make_image(i),
                mask=SegmentationMask(tensor=mask_t, num_classes=2, ignore_index=255),
            )
        )
    batch = collate_segmentation_samples(samples)

    factory = ModelInstanceFactory(tmp_path / "ws")
    inst = factory.create(model_spec, model_id="seg_model", task=task, device="cpu")
    assert isinstance(inst.model, UVMSegmenter)
    try:
        hist = inst.train([batch], val_loader=[batch], epochs=1, auto_checkpoint=True)
        assert len(hist.epochs) == 1
        assert "seg_mean_iou" in hist.epochs[0].val_metrics

        eval_res = inst.evaluate([batch], save_record=True)
        assert eval_res.primary_metric_name == "seg_mean_iou"
        assert "mean_dice" in eval_res.metrics

        pred = inst.predict(_make_image(99))
        assert isinstance(pred, SegmentationPrediction)
        assert pred.predicted_masks.shape == (1, 64, 64)

        with pytest.raises(UVMDataValidationError):
            inst.evaluate([], save_record=False)
    finally:
        inst.close()

    ro = factory.load_for_evaluation("seg_model", selector="last", task=task, device="cpu")
    try:
        ro_pred = ro.predict(_make_image(99))
        assert isinstance(ro_pred, SegmentationPrediction)
        assert torch.equal(ro_pred.predicted_masks, pred.predicted_masks)
    finally:
        ro.close()


def test_factory_regression_train_eval_checkpoint_and_predict(tmp_path: Path) -> None:
    spec = _make_input_spec(64, 64)
    norm = TargetNormalization(mean=(20.0, 4.0), std=(5.0, 1.0))
    schema = build_vision_regression_schema(
        ("diameter_mm", "wall_mm"),
        units={"diameter_mm": "mm", "wall_mm": "mm"},
        target_normalization=norm,
        input_spec=spec,
    )
    bb = UVMBackboneConfig.from_preset("nano", out_indices=(5,))
    arch_cfg = UVMRegressorConfig(backbone=bb, target_dim=2).to_dict()
    model_spec = ModelSpec(
        architecture_name="uvm_regressor",
        architecture_config=arch_cfg,
        output_schema=schema,
        training_spec=_make_train_spec(),
        dataset_reference=_make_ds_ref("reg_ds"),
        preprocessing_spec=spec.to_preprocessing_spec(),
    )
    task = VisionRegressionTask(
        target_names=("diameter_mm", "wall_mm"),
        units={"diameter_mm": "mm", "wall_mm": "mm"},
        target_normalization=norm,
        input_spec=spec,
        requires_input_spec=True,
        loss_config=VisionRegressionLossConfig(loss_type="huber", huber_delta=1.0),
        output_schema=schema,
    )

    samples = [
        AdaptedRegressionSample(
            image=_make_image(10),
            targets=torch.tensor([25.0, 5.0], dtype=torch.float32),
            valid_mask=torch.tensor([True, True], dtype=torch.bool),
        ),
        AdaptedRegressionSample(
            image=_make_image(11),
            targets=torch.tensor([15.0, float("nan")], dtype=torch.float32),
            valid_mask=torch.tensor([True, False], dtype=torch.bool),
        ),
    ]
    batch = collate_regression_samples(samples)

    factory = ModelInstanceFactory(tmp_path / "ws")
    inst = factory.create(model_spec, model_id="reg_model", task=task, device="cpu")
    assert isinstance(inst.model, UVMRegressor)
    try:
        hist = inst.train([batch], val_loader=[batch], epochs=1, auto_checkpoint=True)
        assert len(hist.epochs) == 1
        assert "mae" in hist.epochs[0].val_metrics

        eval_res = inst.evaluate([batch], save_record=True)
        assert eval_res.primary_metric_name == "mae"

        pred = inst.predict(_make_image(99))
        assert isinstance(pred, RegressionPrediction)
        assert pred.values.shape == (1, 2)
        assert torch.allclose(pred.values, norm.denormalize(pred.raw_values), atol=1e-5)
    finally:
        inst.close()

    ro = factory.load_for_evaluation("reg_model", selector="last", task=task, device="cpu")
    try:
        ro_pred = ro.predict(_make_image(99))
        assert isinstance(ro_pred, RegressionPrediction)
        assert torch.allclose(ro_pred.values, pred.values)
    finally:
        ro.close()


def test_factory_counting_train_eval_checkpoint_and_predict(tmp_path: Path) -> None:
    spec = _make_input_spec(64, 64)
    schema = build_vision_counting_schema(unit="pipes", input_spec=spec)
    bb = UVMBackboneConfig.from_preset("nano", out_indices=(5,))
    arch_cfg = UVMCounterConfig(backbone=bb).to_dict()
    model_spec = ModelSpec(
        architecture_name="uvm_counter",
        architecture_config=arch_cfg,
        output_schema=schema,
        training_spec=_make_train_spec(),
        dataset_reference=_make_ds_ref("cnt_ds"),
        preprocessing_spec=spec.to_preprocessing_spec(),
    )
    task = VisionCountingTask(
        unit="pipes",
        input_spec=spec,
        requires_input_spec=True,
        loss_config=VisionCountingLossConfig(loss_type="l1"),
        output_schema=schema,
    )

    samples = [
        AdaptedCountingSample(image=_make_image(20), count=0.0),
        AdaptedCountingSample(image=_make_image(21), count=4.0),
    ]
    batch = collate_counting_samples(samples)

    factory = ModelInstanceFactory(tmp_path / "ws")
    inst = factory.create(model_spec, model_id="cnt_model", task=task, device="cpu")
    assert isinstance(inst.model, UVMCounter)
    try:
        hist = inst.train([batch], val_loader=[batch], epochs=1, auto_checkpoint=True)
        assert len(hist.epochs) == 1
        assert "count_mae" in hist.epochs[0].val_metrics

        eval_res = inst.evaluate([batch], save_record=True)
        assert eval_res.primary_metric_name == "count_mae"

        pred = inst.predict(_make_image(99))
        assert isinstance(pred, CountingPrediction)
        assert pred.raw_counts.shape == (1,)
        assert pred.rounded_counts.dtype == torch.int64
        assert float(pred.raw_counts.item()) >= 0.0
        assert pred.unit == "pipes"

        # Edge cases: wrong shape & non-finite targets rejected clearly
        with pytest.raises(UVMShapeError):
            task.train_step(inst.model, (batch.images, torch.tensor([1.0])))
        with pytest.raises(UVMNumericalError):
            task.train_step(inst.model, (batch.images, torch.tensor([float("nan"), 1.0])))
    finally:
        inst.close()

    ro = factory.load_for_evaluation("cnt_model", selector="last", task=task, device="cpu")
    try:
        ro_pred = ro.predict(_make_image(99))
        assert isinstance(ro_pred, CountingPrediction)
        assert torch.allclose(ro_pred.raw_counts, pred.raw_counts)
    finally:
        ro.close()


def test_task_package_import_boundaries() -> None:
    import uvm.tasks as tasks_pkg

    for mod_name in ("segmentation", "regression", "counting", "base", "vision"):
        mod = getattr(tasks_pkg, mod_name, None)
        if mod is not None:
            src = Path(mod.__file__).read_text(encoding="utf-8")
            assert "uvm.instances" not in src
            assert "uvm.api" not in src
