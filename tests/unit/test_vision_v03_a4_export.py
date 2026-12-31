"""Unit and lifecycle tests for UVM Vision v0.3 A4-1 export and ONNX parity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from uvm.api import export_for_deployment
from uvm.architectures import (
    UVMCounterConfig,
    UVMRegressorConfig,
    UVMSegmenterConfig,
    build_counter,
    build_regressor,
    build_segmenter,
)
from uvm.core.schema import ClassVocabulary
from uvm.core.specs import ModelSpec, TrainingSpec
from uvm.export import (
    ExportConfig,
    export_deployment_bundle,
    export_onnx_model,
    is_onnx_available,
    is_onnxruntime_available,
    load_deployment_bundle_metadata,
    validate_deployment_bundle,
)
from uvm.instances.factory import ModelInstanceFactory
from uvm.tasks import (
    TargetNormalization,
    VisionCountingTask,
    VisionRegressionTask,
    VisionSegmentationTask,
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
        seed=7,
    )


def test_a4_1_pt_bundle_export_and_metadata_preservation(tmp_path: Path) -> None:
    input_spec = _make_input_spec()
    preproc_spec = input_spec.to_preprocessing_spec()
    tr_spec = _make_training_spec()

    # 1. Semantic Segmentation
    seg_vocab = ClassVocabulary(classes=("background", "defect", "edge"))
    seg_task = VisionSegmentationTask(
        vocabulary=seg_vocab,
        ignore_index=250,
        input_spec=input_spec,
        requires_input_spec=True,
    )
    seg_cfg = UVMSegmenterConfig.from_preset("micro", num_classes=3)
    seg_model = build_segmenter(config=seg_cfg)
    seg_spec = ModelSpec(
        architecture_name="uvm_segmenter",
        architecture_config=seg_cfg.to_dict(),
        output_schema=seg_task.output_schema,
        task_type="semantic_segmentation",
        preprocessing_spec=preproc_spec,
        training_spec=tr_spec,
    )
    seg_bundle = tmp_path / "seg_bundle"
    seg_rep = export_deployment_bundle(
        seg_model,
        seg_spec,
        seg_bundle,
        model_id="seg_m",
        config=ExportConfig(formats=("pt",)),
    )
    assert seg_rep.task_type == "semantic_segmentation"
    validate_deployment_bundle(seg_bundle)
    seg_meta = load_deployment_bundle_metadata(seg_bundle)
    assert seg_meta["labels"]["classes"] == ["background", "defect", "edge"]
    assert len(seg_meta["labels"]["classes"]) == 3
    assert seg_meta["output_schema"]["metadata"]["ignore_index"] == 250
    assert seg_meta["output_schema"]["output_kind"] == "dense_class_logits"
    assert (seg_bundle / "INFERENCE.md").is_file()

    # 2. Regression (with TargetNormalization and no fabricated class labels)
    norm = TargetNormalization(mean=(10.5, -2.0), std=(3.0, 0.5))
    reg_task = VisionRegressionTask(
        target_names=("width_mm", "offset_mm"),
        units={"width_mm": "mm", "offset_mm": "mm"},
        target_normalization=norm,
        input_spec=input_spec,
        requires_input_spec=True,
    )
    reg_cfg = UVMRegressorConfig.from_preset("micro", target_dim=2)
    reg_model = build_regressor(config=reg_cfg)
    reg_spec = ModelSpec(
        architecture_name="uvm_regressor",
        architecture_config=reg_cfg.to_dict(),
        output_schema=reg_task.output_schema,
        task_type="regression",
        preprocessing_spec=preproc_spec,
        training_spec=tr_spec,
    )
    reg_bundle = tmp_path / "reg_bundle"
    reg_rep = export_deployment_bundle(
        reg_model,
        reg_spec,
        reg_bundle,
        model_id="reg_m",
        config=ExportConfig(formats=("pt",)),
    )
    assert reg_rep.task_type == "regression"
    validate_deployment_bundle(reg_bundle)
    reg_meta = load_deployment_bundle_metadata(reg_bundle)
    assert reg_meta["labels"] == {"num_classes": 0, "classes": []}
    assert reg_meta["output_schema"]["vocabulary"] is None
    assert reg_meta["output_schema"]["fields"] == ["width_mm", "offset_mm"]
    assert reg_meta["output_schema"]["units"] == {"width_mm": "mm", "offset_mm": "mm"}
    assert reg_meta["output_schema"]["metadata"]["target_dim"] == 2
    assert reg_meta["output_schema"]["metadata"]["target_normalization"] == {
        "mean": [10.5, -2.0],
        "std": [3.0, 0.5],
    }

    # 3. Counting (no fabricated class labels)
    cnt_task = VisionCountingTask(
        unit="bolts",
        input_spec=input_spec,
        requires_input_spec=True,
    )
    cnt_cfg = UVMCounterConfig.from_preset("micro")
    cnt_model = build_counter(config=cnt_cfg)
    cnt_spec = ModelSpec(
        architecture_name="uvm_counter",
        architecture_config=cnt_cfg.to_dict(),
        output_schema=cnt_task.output_schema,
        task_type="counting",
        preprocessing_spec=preproc_spec,
        training_spec=tr_spec,
    )
    cnt_bundle = tmp_path / "cnt_bundle"
    cnt_rep = export_deployment_bundle(
        cnt_model,
        cnt_spec,
        cnt_bundle,
        model_id="cnt_m",
        config=ExportConfig(formats=("pt",)),
    )
    assert cnt_rep.task_type == "counting"
    validate_deployment_bundle(cnt_bundle)
    cnt_meta = load_deployment_bundle_metadata(cnt_bundle)
    assert cnt_meta["labels"] == {"num_classes": 0, "classes": []}
    assert cnt_meta["output_schema"]["vocabulary"] is None
    assert cnt_meta["output_schema"]["output_kind"] == "continuous_scalar"
    assert cnt_meta["output_schema"]["units"] == {"count": "bolts"}
    assert cnt_meta["output_schema"]["metadata"]["unit"] == "bolts"


@pytest.mark.skipif(
    not (is_onnx_available() and is_onnxruntime_available()),
    reason="onnx and onnxruntime are required for ONNX parity tests",
)
def test_a4_1_onnx_export_and_dynamic_batch_parity(tmp_path: Path) -> None:
    import onnxruntime as ort

    cases: list[tuple[str, Any, tuple[int, ...]]] = [
        ("seg", build_segmenter(preset="micro", num_classes=3), (3, 3, 64, 64)),
        ("reg", build_regressor(preset="micro", target_dim=2), (3, 2)),
        ("cnt", build_counter(preset="micro"), (3, 1)),
    ]
    for name, model, expected_b3_shape in cases:
        # Leave model in training=True intentionally to verify export_onnx_model enforces eval()
        assert model.training is True
        onnx_path = tmp_path / f"{name}.onnx"
        parity = export_onnx_model(model, onnx_path, dynamic_batch=True)
        assert parity.passed is True
        assert model.training is True  # original training flag restored cleanly

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        rng = np.random.default_rng(42)
        x_np = rng.standard_normal((3, 3, 64, 64), dtype=np.float32)
        ort_out = sess.run(None, {in_name: x_np})[0]
        assert tuple(ort_out.shape) == expected_b3_shape
        assert np.isfinite(ort_out).all()

        model.eval()
        with torch.no_grad():
            nat_out = model(torch.from_numpy(x_np)).detach().cpu().numpy()
        assert np.allclose(ort_out, nat_out, atol=1e-4, rtol=1e-3)


def test_a4_1_export_for_deployment_from_workspaces(tmp_path: Path) -> None:
    ws_root = tmp_path / "workspaces"
    out_root = tmp_path / "exports"
    input_spec = _make_input_spec()
    preproc_spec = input_spec.to_preprocessing_spec()
    tr_spec = _make_training_spec()
    factory = ModelInstanceFactory(ws_root)

    formats: tuple[str, ...] = (
        ("pt", "onnx") if (is_onnx_available() and is_onnxruntime_available()) else ("pt",)
    )
    export_cfg = ExportConfig(formats=formats, strict_optional_dependencies=False)

    # Segmentation workspace
    seg_vocab = ClassVocabulary(classes=("bg", "fg"))
    seg_task = VisionSegmentationTask(
        vocabulary=seg_vocab, ignore_index=255, input_spec=input_spec, requires_input_spec=True
    )
    seg_cfg = UVMSegmenterConfig.from_preset("micro", num_classes=2)
    seg_inst = factory.create(
        ModelSpec(
            architecture_name="uvm_segmenter",
            architecture_config=seg_cfg.to_dict(),
            output_schema=seg_task.output_schema,
            task_type="semantic_segmentation",
            preprocessing_spec=preproc_spec,
            training_spec=tr_spec,
        ),
        model_id="ws_seg",
        task=seg_task,
        seed=1,
    )
    seg_inst.checkpoint()
    seg_inst.close()

    # Regression workspace
    norm = TargetNormalization(mean=(5.0, 10.0), std=(1.5, 2.5))
    reg_task = VisionRegressionTask(
        target_names=("a", "b"),
        units={"a": "mm", "b": "deg"},
        target_normalization=norm,
        input_spec=input_spec,
        requires_input_spec=True,
    )
    reg_cfg = UVMRegressorConfig.from_preset("micro", target_dim=2)
    reg_inst = factory.create(
        ModelSpec(
            architecture_name="uvm_regressor",
            architecture_config=reg_cfg.to_dict(),
            output_schema=reg_task.output_schema,
            task_type="regression",
            preprocessing_spec=preproc_spec,
            training_spec=tr_spec,
        ),
        model_id="ws_reg",
        task=reg_task,
        seed=2,
    )
    reg_inst.checkpoint()
    reg_inst.close()

    # Counting workspace
    cnt_task = VisionCountingTask(unit="widgets", input_spec=input_spec, requires_input_spec=True)
    cnt_cfg = UVMCounterConfig.from_preset("micro")
    cnt_inst = factory.create(
        ModelSpec(
            architecture_name="uvm_counter",
            architecture_config=cnt_cfg.to_dict(),
            output_schema=cnt_task.output_schema,
            task_type="counting",
            preprocessing_spec=preproc_spec,
            training_spec=tr_spec,
        ),
        model_id="ws_cnt",
        task=cnt_task,
        seed=3,
    )
    cnt_inst.checkpoint()
    cnt_inst.close()

    for mid, expected_task in (
        ("ws_seg", "semantic_segmentation"),
        ("ws_reg", "regression"),
        ("ws_cnt", "counting"),
    ):
        bundle_dir = out_root / mid
        rep = export_for_deployment(
            model_id=mid,
            output_dir=bundle_dir,
            workspace_root=ws_root,
            selector="last",
            config=export_cfg,
        )
        assert rep.task_type == expected_task
        validate_deployment_bundle(bundle_dir)
        if "onnx" in formats:
            assert rep.onnx_parity is not None and rep.onnx_parity.passed is True
        raw_schema = json.loads((bundle_dir / "output_schema.json").read_text(encoding="utf-8"))
        assert raw_schema["task_type"] == expected_task
