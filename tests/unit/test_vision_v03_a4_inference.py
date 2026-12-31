"""Unit tests for UVM Vision v0.3 A4-2 standalone inference and postprocessing."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from uvm.architectures import (
    UVMCounterConfig,
    UVMRegressorConfig,
    UVMSegmenterConfig,
    build_counter,
    build_regressor,
    build_segmenter,
)
from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMExportError,
    UVMNumericalError,
    UVMShapeError,
)
from uvm.core.schema import ClassVocabulary, OutputSchema
from uvm.core.specs import ModelSpec, TrainingSpec
from uvm.export import (
    ExportConfig,
    export_deployment_bundle,
    is_onnx_available,
    is_onnxruntime_available,
)
from uvm.inference import (
    CountingPrediction,
    DeployedPredictor,
    InferenceConfig,
    RegressionPrediction,
    SegmentationPrediction,
    TargetNormalization,
    build_architecture_from_config,
    postprocess_counting,
    postprocess_regression,
    postprocess_segmentation,
)
from uvm.tasks import (
    VisionCountingTask,
    VisionRegressionTask,
    VisionSegmentationTask,
    validate_vision_regression_schema,
)
from uvm.vision.core import ChannelSemantics, ImageLayout, PixelRangePolicy, VisionInputSpec

pytestmark = pytest.mark.unit


def _make_input_spec() -> VisionInputSpec:
    return VisionInputSpec(
        num_channels=3,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )


def _make_training_spec() -> TrainingSpec:
    return TrainingSpec(
        optimizer_name="adam",
        learning_rate=1e-3,
        batch_size=2,
        epochs=1,
        seed=11,
    )


def test_a4_2_segmentation_pt_and_onnx_inference_and_parity(tmp_path: Path) -> None:
    input_spec = _make_input_spec()
    vocab = ClassVocabulary(classes=("bg", "object", "border"))
    seg_task = VisionSegmentationTask(
        vocabulary=vocab, ignore_index=250, input_spec=input_spec, requires_input_spec=True
    )
    cfg = UVMSegmenterConfig.from_preset("micro", num_classes=3)
    model = build_segmenter(config=cfg)
    spec = ModelSpec(
        architecture_name="uvm_segmenter",
        architecture_config=cfg.to_dict(),
        output_schema=seg_task.output_schema,
        task_type="semantic_segmentation",
        preprocessing_spec=input_spec.to_preprocessing_spec(),
        training_spec=_make_training_spec(),
    )
    fmts: tuple[str, ...] = (
        ("pt", "onnx") if (is_onnx_available() and is_onnxruntime_available()) else ("pt",)
    )
    bundle_dir = tmp_path / "seg_bundle"
    export_deployment_bundle(
        model,
        spec,
        bundle_dir,
        model_id="seg_inf",
        config=ExportConfig(formats=fmts, strict_optional_dependencies=False),
    )

    x_batch = torch.rand((2, 3, 64, 64), dtype=torch.float32)
    with DeployedPredictor.from_bundle(
        bundle_dir, config=InferenceConfig(backend="pt")
    ) as pt_pred:
        out_pt = pt_pred.predict(x_batch)
        assert isinstance(out_pt, SegmentationPrediction)
        assert out_pt.vocabulary == vocab
        assert tuple(out_pt.logits.shape) == (2, 3, 64, 64)
        assert tuple(out_pt.probabilities.shape) == (2, 3, 64, 64)
        assert tuple(out_pt.predicted_masks.shape) == (2, 64, 64)
        assert out_pt.predicted_masks.dtype == torch.int64
        assert int(out_pt.predicted_masks.min().item()) >= 0
        assert int(out_pt.predicted_masks.max().item()) < 3

        # Invalid channel count fails loudly
        with pytest.raises(UVMShapeError):
            pt_pred.predict(torch.rand((1, 1, 64, 64), dtype=torch.float32))

    if "onnx" in fmts:
        with DeployedPredictor.from_bundle(
            bundle_dir, config=InferenceConfig(backend="onnx")
        ) as onnx_pred:
            out_ort = onnx_pred.predict(x_batch)
            assert isinstance(out_ort, SegmentationPrediction)
            assert torch.allclose(out_ort.logits, out_pt.logits, atol=1e-4, rtol=1e-3)
            assert torch.equal(out_ort.predicted_masks, out_pt.predicted_masks)


def test_a4_2_regression_pt_and_onnx_inverse_normalization(tmp_path: Path) -> None:
    input_spec = _make_input_spec()
    norm = TargetNormalization(mean=(100.0, -25.0), std=(10.0, 2.5))
    reg_task = VisionRegressionTask(
        target_names=("length_mm", "angle_deg"),
        units={"length_mm": "mm", "angle_deg": "deg"},
        target_normalization=norm,
        input_spec=input_spec,
        requires_input_spec=True,
    )
    cfg = UVMRegressorConfig.from_preset("micro", target_dim=2)
    model = build_regressor(config=cfg)
    spec = ModelSpec(
        architecture_name="uvm_regressor",
        architecture_config=cfg.to_dict(),
        output_schema=reg_task.output_schema,
        task_type="regression",
        preprocessing_spec=input_spec.to_preprocessing_spec(),
        training_spec=_make_training_spec(),
    )
    fmts: tuple[str, ...] = (
        ("pt", "onnx") if (is_onnx_available() and is_onnxruntime_available()) else ("pt",)
    )
    bundle_dir = tmp_path / "reg_bundle"
    export_deployment_bundle(
        model,
        spec,
        bundle_dir,
        model_id="reg_inf",
        config=ExportConfig(formats=fmts, strict_optional_dependencies=False),
    )

    x_batch = torch.rand((2, 3, 64, 64), dtype=torch.float32)
    with DeployedPredictor.from_bundle(
        bundle_dir, config=InferenceConfig(backend="pt")
    ) as pt_pred:
        out_pt = pt_pred.predict(x_batch)
        assert isinstance(out_pt, RegressionPrediction)
        assert out_pt.target_names == ("length_mm", "angle_deg")
        assert dict(out_pt.units) == {"length_mm": "mm", "angle_deg": "deg"}
        assert tuple(out_pt.values.shape) == (2, 2)
        assert tuple(out_pt.raw_values.shape) == (2, 2)
        # Verify exact single inverse normalization: values == raw_values * std + mean
        expected_vals = norm.denormalize(out_pt.raw_values)
        assert torch.allclose(out_pt.values, expected_vals, atol=1e-5, rtol=1e-5)

    if "onnx" in fmts:
        with DeployedPredictor.from_bundle(
            bundle_dir, config=InferenceConfig(backend="onnx")
        ) as onnx_pred:
            out_ort = onnx_pred.predict(x_batch)
            assert isinstance(out_ort, RegressionPrediction)
            assert torch.allclose(out_ort.raw_values, out_pt.raw_values, atol=1e-4, rtol=1e-3)
            assert torch.allclose(out_ort.values, out_pt.values, atol=1e-3, rtol=1e-3)


def test_a4_2_counting_pt_and_onnx_inference_and_validation(tmp_path: Path) -> None:
    input_spec = _make_input_spec()
    cnt_task = VisionCountingTask(unit="bolts", input_spec=input_spec, requires_input_spec=True)
    cfg = UVMCounterConfig.from_preset("micro")
    model = build_counter(config=cfg)
    spec = ModelSpec(
        architecture_name="uvm_counter",
        architecture_config=cfg.to_dict(),
        output_schema=cnt_task.output_schema,
        task_type="counting",
        preprocessing_spec=input_spec.to_preprocessing_spec(),
        training_spec=_make_training_spec(),
    )
    fmts: tuple[str, ...] = (
        ("pt", "onnx") if (is_onnx_available() and is_onnxruntime_available()) else ("pt",)
    )
    bundle_dir = tmp_path / "cnt_bundle"
    export_deployment_bundle(
        model,
        spec,
        bundle_dir,
        model_id="cnt_inf",
        config=ExportConfig(formats=fmts, strict_optional_dependencies=False),
    )

    x_single = torch.rand((1, 3, 64, 64), dtype=torch.float32)
    x_batch = torch.rand((2, 3, 64, 64), dtype=torch.float32)
    with DeployedPredictor.from_bundle(
        bundle_dir, config=InferenceConfig(backend="pt")
    ) as pt_pred:
        assert pt_pred.metadata.vocabulary is None
        out_single = pt_pred.predict(x_single)
        out_batch = pt_pred.predict(x_batch)
        assert isinstance(out_single, CountingPrediction)
        assert isinstance(out_batch, CountingPrediction)
        assert out_batch.unit == "bolts"
        assert tuple(out_batch.raw_counts.shape) == (2,)
        assert tuple(out_batch.rounded_counts.shape) == (2,)
        assert out_batch.rounded_counts.dtype == torch.int64
        assert bool((out_batch.raw_counts >= 0.0).all().item())

    if "onnx" in fmts:
        with DeployedPredictor.from_bundle(
            bundle_dir, config=InferenceConfig(backend="onnx")
        ) as onnx_pred:
            out_ort = onnx_pred.predict(x_batch)
            assert isinstance(out_ort, CountingPrediction)
            assert out_ort.unit == "bolts"
            assert torch.allclose(out_ort.raw_counts, out_batch.raw_counts, atol=1e-4, rtol=1e-3)
            assert torch.equal(out_ort.rounded_counts, out_batch.rounded_counts)


def test_a4_2_postprocessing_edge_and_error_cases() -> None:
    vocab = ClassVocabulary(classes=("a", "b"))
    # Segmentation cropping + resizing restores original_sizes_hw cleanly
    seg_logits = torch.tensor(
        [[[[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]],
          [[0.0, 2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]],
        dtype=torch.float32,
    )
    seg_out = postprocess_segmentation(
        seg_logits,
        vocabulary=vocab,
        valid_regions=((0, 0, 2, 2),),
        original_sizes_hw=((4, 4),),
    )
    assert tuple(seg_out.predicted_masks.shape) == (1, 4, 4)

    with pytest.raises(UVMConfigError):
        postprocess_segmentation(seg_logits, vocabulary=None)
    with pytest.raises(UVMShapeError):
        postprocess_segmentation(torch.zeros((1, 3, 4, 4)), vocabulary=vocab)

    # Regression dimension mismatch & non-finite check
    with pytest.raises(UVMShapeError):
        postprocess_regression(
            torch.zeros((2, 3)),
            target_names=("x", "y"),
            units={},
        )
    with pytest.raises(UVMNumericalError):
        postprocess_regression(
            torch.tensor([[1.0, float("nan")]]),
            target_names=("x", "y"),
            units={},
        )

    # Counting negative / malformed output rejection
    with pytest.raises(UVMDataValidationError):
        postprocess_counting(torch.tensor([[-0.1]]), unit="items")
    with pytest.raises(UVMShapeError):
        postprocess_counting(torch.tensor([[1.0, 2.0]]), unit="items")


def test_a4_2_standalone_inference_does_not_import_training_packages() -> None:
    code = (
        "import sys; import uvm.inference; "
        "bad=[m for m in sys.modules "
        "if m.startswith(('uvm.training','uvm.data','uvm.instances'))]; "
        "assert not bad, bad"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_a4_2_counting_zero_and_fractional_postprocessing() -> None:
    out = postprocess_counting(torch.tensor([[0.0], [2.7]], dtype=torch.float32), unit="bolts")
    assert isinstance(out, CountingPrediction)
    assert out.unit == "bolts"
    assert tuple(out.raw_counts.shape) == (2,)
    assert out.raw_counts.dtype == torch.float32
    assert torch.allclose(out.raw_counts, torch.tensor([0.0, 2.7], dtype=torch.float32))
    assert out.rounded_counts.dtype == torch.int64
    assert torch.equal(out.rounded_counts, torch.tensor([0, 3], dtype=torch.int64))


def test_a4_2_corrupted_bundle_validation_segmentation_and_regression(tmp_path: Path) -> None:
    input_spec = _make_input_spec()
    preproc_spec = input_spec.to_preprocessing_spec()
    tr_spec = _make_training_spec()
    cpu = torch.device("cpu")

    # 1. Segmentation architecture/schema mismatches
    vocab = ClassVocabulary(classes=("bg", "fg"))
    seg_cfg = UVMSegmenterConfig.from_preset("micro", num_classes=2).to_dict()
    seg_task = VisionSegmentationTask(
        vocabulary=vocab, ignore_index=255, input_spec=input_spec, requires_input_spec=True
    )
    # Missing vocabulary in OutputSchema
    bad_seg_schema_no_vocab = OutputSchema(
        task_type="semantic_segmentation",
        output_kind="dense_class_logits",
        fields=("logits",),
        vocabulary=None,
        metadata={"ignore_index": 255},
    )
    with pytest.raises(UVMExportError, match="ClassVocabulary"):
        build_architecture_from_config(
            "uvm_segmenter", seg_cfg, output_schema=bad_seg_schema_no_vocab, device=cpu
        )

    # Invalid num_classes mismatch
    bad_seg_cfg = dict(seg_cfg)
    bad_seg_cfg["num_classes"] = 5
    with pytest.raises(UVMExportError, match="num_classes"):
        build_architecture_from_config(
            "uvm_segmenter", bad_seg_cfg, output_schema=seg_task.output_schema, device=cpu
        )

    # Inconsistent task_type
    cls_schema = OutputSchema(
        task_type="classification",
        output_kind="categorical_logits",
        fields=("logits",),
        vocabulary=vocab,
    )
    with pytest.raises(UVMExportError, match="semantic_segmentation"):
        build_architecture_from_config(
            "uvm_segmenter", seg_cfg, output_schema=cls_schema, device=cpu
        )

    # Tampered segmentation bundle fails loader integrity check
    seg_bundle = tmp_path / "seg_corrupt"
    export_deployment_bundle(
        build_segmenter(config=UVMSegmenterConfig.from_preset("micro", num_classes=2)),
        ModelSpec(
            architecture_name="uvm_segmenter",
            architecture_config=seg_cfg,
            output_schema=seg_task.output_schema,
            task_type="semantic_segmentation",
            preprocessing_spec=preproc_spec,
            training_spec=tr_spec,
        ),
        seg_bundle,
        model_id="seg_c",
        config=ExportConfig(formats=("pt",)),
    )
    (seg_bundle / "output_schema.json").write_text("{}", encoding="utf-8")
    with pytest.raises(UVMExportError):
        DeployedPredictor.from_bundle(seg_bundle, config=InferenceConfig(backend="pt"))

    # 2. Regression architecture/schema mismatches & malformed TargetNormalization
    reg_cfg = UVMRegressorConfig.from_preset("micro", target_dim=2).to_dict()
    reg_task = VisionRegressionTask(
        target_names=("a", "b"),
        units={"a": "mm", "b": "mm"},
        target_normalization=TargetNormalization(mean=(1.0, 2.0), std=(0.5, 1.5)),
        input_spec=input_spec,
        requires_input_spec=True,
    )
    bad_reg_cfg = dict(reg_cfg)
    bad_reg_cfg["target_dim"] = 4
    with pytest.raises(UVMExportError, match="target_dim"):
        build_architecture_from_config(
            "uvm_regressor", bad_reg_cfg, output_schema=reg_task.output_schema, device=cpu
        )

    cnt_schema = OutputSchema(
        task_type="counting",
        output_kind="continuous_scalar",
        fields=("count",),
        vocabulary=None,
        units={"count": "objects"},
        metadata={"unit": "objects"},
    )
    with pytest.raises(UVMExportError, match="regression"):
        build_architecture_from_config(
            "uvm_regressor", reg_cfg, output_schema=cnt_schema, device=cpu
        )

    malformed_reg_schema = OutputSchema(
        task_type="regression",
        output_kind="continuous_vector",
        fields=("a", "b"),
        vocabulary=None,
        units={"a": "mm", "b": "mm"},
        metadata={
            "target_dim": 2,
            "target_normalization": {"mean": [1.0, 2.0], "std": [0.0, 1.0]},
        },
    )
    with pytest.raises(UVMConfigError):
        validate_vision_regression_schema(malformed_reg_schema)
