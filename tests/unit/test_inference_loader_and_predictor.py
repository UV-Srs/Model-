"""Unit and boundary tests for UVM Deploy v0.1 Stage D3 (uvm.inference)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest
import torch

from uvm.architectures import (
    UVMClassifierConfig,
    UVMFCOSDetectorConfig,
    build_classifier,
    build_fcos_detector,
)
from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMDeviceError,
    UVMExportError,
    UVMNumericalError,
    UVMShapeError,
)
from uvm.core.schema import ClassVocabulary, OutputSchema
from uvm.core.specs import ModelSpec
from uvm.export import ExportConfig, export_deployment_bundle
from uvm.inference import (
    ClassificationInferenceOutput,
    DeployedPredictor,
    DetectionInferenceOutput,
    InferenceConfig,
    postprocess_classification,
    postprocess_fcos_detection,
)
from uvm.vision import (
    ChannelSemantics,
    ImageLayout,
    ImageNormalization,
    PixelRangePolicy,
    VisionImage,
    VisionInputSpec,
)


def _cls_spec(arch_cfg: UVMClassifierConfig, *, normalized: bool = False) -> ModelSpec:
    vocab = ClassVocabulary(("cat", "dog", "bird"))
    out_schema = OutputSchema(
        task_type="classification",
        output_kind="logits",
        vocabulary=vocab,
        fields=("logits",),
    )
    norm = (
        ImageNormalization(mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25))
        if normalized
        else None
    )
    preproc = VisionInputSpec(
        num_channels=3,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=(
            PixelRangePolicy.NORMALIZED_FLOAT if normalized else PixelRangePolicy.FLOAT_0_1
        ),
        layout=ImageLayout.NCHW,
        normalization=norm,
    ).to_preprocessing_spec()
    return ModelSpec(
        architecture_name="uvm_classifier",
        architecture_config=arch_cfg.to_dict(),
        output_schema=out_schema,
        task_type="classification",
        preprocessing_spec=preproc,
    )


def _det_spec(arch_cfg: UVMFCOSDetectorConfig) -> ModelSpec:
    vocab = ClassVocabulary(("pipe", "bolt"))
    out_schema = OutputSchema(
        task_type="detection",
        output_kind="fcos_dense",
        vocabulary=vocab,
        fields=("cls_logits", "reg_preds", "ctr_logits"),
    )
    preproc = VisionInputSpec(
        num_channels=3,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
        size_divisibility=32,
    ).to_preprocessing_spec()
    return ModelSpec(
        architecture_name="uvm_fcos_detector",
        architecture_config=arch_cfg.to_dict(),
        output_schema=out_schema,
        task_type="detection",
        preprocessing_spec=preproc,
    )


@pytest.mark.unit
def test_classification_pt_and_onnx_inference_parity_and_preprocessing(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cls_cfg = UVMClassifierConfig.from_preset("micro", num_classes=3, use_neck=True)
    spec = _cls_spec(cls_cfg, normalized=True)
    model = build_classifier(config=cls_cfg)
    model.eval()

    bundle_dir = tmp_path / "cls_bundle"
    export_deployment_bundle(
        model,
        spec,
        bundle_dir,
        model_id="cls_d3",
        config=ExportConfig(formats=("pt", "onnx")),
    )

    # UINT8 HWC input is automatically converted, normalized, and reordered to NCHW
    raw_u8 = VisionImage(
        tensor=torch.randint(0, 255, (64, 64, 3), dtype=torch.uint8),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.UINT8_0_255,
        layout=ImageLayout.HWC,
    )

    with DeployedPredictor.from_bundle(
        bundle_dir, config=InferenceConfig(backend="pt", device="cpu")
    ) as pt_pred:
        pt_out = pt_pred.predict(raw_u8)
        assert isinstance(pt_out, ClassificationInferenceOutput)
        assert pt_out.logits.shape == (1, 3)
        assert torch.allclose(pt_out.probabilities.sum(dim=1), torch.ones(1), atol=1e-5)
        assert len(pt_out.predicted_labels) == 1
        assert pt_out.predicted_labels[0] in ("cat", "dog", "bird")
        # Raw pre-normalized float tensor under NORMALIZED_FLOAT is accepted without
        # double normalization and matches the UINT8 VisionImage path
        raw_float_norm = (
            raw_u8.tensor.permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32) / 255.0 - 0.5
        ) / 0.25
        raw_float_out = pt_pred.predict(raw_float_norm)
        assert isinstance(raw_float_out, ClassificationInferenceOutput)
        assert torch.allclose(raw_float_out.logits, pt_out.logits, atol=1e-6, rtol=1e-6)
        assert torch.equal(raw_float_out.predicted_class_ids, pt_out.predicted_class_ids)
        # Raw UINT8 tensor also converts and normalizes automatically
        raw_u8_tensor_out = pt_pred.predict(raw_u8.tensor.permute(2, 0, 1).unsqueeze(0))
        assert isinstance(raw_u8_tensor_out, ClassificationInferenceOutput)
        assert torch.allclose(raw_u8_tensor_out.logits, pt_out.logits, atol=1e-6, rtol=1e-6)
    assert pt_pred.is_closed
    with pytest.raises(UVMConfigError, match="closed"):
        pt_pred.predict(raw_u8)

    with DeployedPredictor.from_bundle(
        bundle_dir, config=InferenceConfig(backend="onnx", device="cpu")
    ) as onnx_pred:
        onnx_out = onnx_pred.predict(raw_u8)
        assert isinstance(onnx_out, ClassificationInferenceOutput)
        assert torch.allclose(pt_out.logits, onnx_out.logits, atol=1e-4, rtol=1e-3)
        assert torch.equal(pt_out.predicted_class_ids, onnx_out.predicted_class_ids)
        assert pt_out.predicted_labels == onnx_out.predicted_labels

        # Channel semantics mismatch fails loudly
        bgr_img = VisionImage(
            tensor=torch.zeros((3, 64, 64), dtype=torch.float32),
            channel_semantics=ChannelSemantics.BGR,
            range_policy=PixelRangePolicy.FLOAT_0_1,
            layout=ImageLayout.CHW,
        )
        with pytest.raises(UVMDataValidationError, match="channel_semantics"):
            onnx_pred.predict(bgr_img)
        with pytest.raises(UVMShapeError, match="channel count"):
            onnx_pred.predict(torch.zeros((1, 1, 64, 64)))


@pytest.mark.unit
def test_fcos_detection_pt_and_onnx_inference_parity_and_coord_restore(tmp_path: Path) -> None:
    torch.manual_seed(1)
    det_cfg = UVMFCOSDetectorConfig(preset="tiny", num_classes=2)
    spec = _det_spec(det_cfg)
    model = build_fcos_detector(config=det_cfg)
    model.eval()

    bundle_dir = tmp_path / "det_bundle"
    export_deployment_bundle(
        model,
        spec,
        bundle_dir,
        model_id="det_d3",
        config=ExportConfig(formats=("pt", "onnx")),
    )

    # Non-square original image resized to (64, 64) for ONNX/PT and restored to (48, 80)
    raw_img = torch.rand(1, 3, 48, 80, dtype=torch.float32)
    pt_cfg = InferenceConfig(
        backend="pt",
        device="cpu",
        score_threshold=0.05,
        iou_threshold=0.5,
        target_size_hw=(64, 64),
    )
    onnx_cfg = InferenceConfig(
        backend="onnx",
        device="cpu",
        score_threshold=0.05,
        iou_threshold=0.5,
        target_size_hw=(64, 64),
    )

    with (
        DeployedPredictor.from_bundle(bundle_dir, config=pt_cfg) as pt_det,
        DeployedPredictor.from_bundle(bundle_dir, config=onnx_cfg) as onnx_det,
    ):
        pt_res = pt_det.predict(raw_img)
        onnx_res = onnx_det.predict(raw_img)
        assert isinstance(pt_res, DetectionInferenceOutput)
        assert isinstance(onnx_res, DetectionInferenceOutput)
        assert len(pt_res) == 1
        assert pt_res[0].image_size == (48, 80)
        assert onnx_res[0].image_size == (48, 80)
        assert torch.equal(pt_res[0].labels, onnx_res[0].labels)
        if pt_res[0].boxes.shape[0] > 0:
            assert torch.allclose(pt_res[0].boxes, onnx_res[0].boxes, atol=1e-2, rtol=1e-2)
            assert torch.all(pt_res[0].boxes[:, 0] >= 0.0)
            assert torch.all(pt_res[0].boxes[:, 2] <= 80.0)
            assert torch.all(pt_res[0].boxes[:, 3] <= 48.0)

    # Direct postprocess_fcos_detection coordinate restoration check
    # Canvas 64x64 with 2x scale in Y and 1x in X -> box decoded on canvas scales back by 1/2 in Y
    vocab = ClassVocabulary(("pipe", "bolt"))
    cls_logits = torch.full((1, 84, 2), -10.0)
    reg_preds = torch.full((1, 84, 4), 4.0)
    ctr_logits = torch.full((1, 84), -10.0)
    cls_logits[0, 0, 1] = 10.0
    ctr_logits[0, 0] = 10.0
    decoded = postprocess_fcos_detection(
        cls_logits,
        reg_preds,
        ctr_logits,
        canvas_size_hw=(64, 64),
        original_sizes_hw=((32, 64),),
        valid_regions=((0, 0, 64, 64),),
        scale_factors_yx=((2.0, 1.0),),
        vocabulary=vocab,
        score_threshold=0.5,
        iou_threshold=0.5,
        pre_nms_topk=100,
        max_detections=10,
    )
    assert decoded[0].label_names == ("bolt",)
    assert decoded[0].boxes.shape == (1, 4)
    # Center of grid point 0 (stride 8) is (4, 4); canvas box [0, 0, 8, 8] -> original [0, 0, 8, 4]
    assert torch.allclose(decoded[0].boxes[0], torch.tensor([0.0, 0.0, 8.0, 4.0]), atol=1e-4)


@pytest.mark.unit
def test_inference_security_validation_and_missing_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cls_cfg = UVMClassifierConfig(preset="tiny", num_classes=3, use_neck=False)
    spec = _cls_spec(cls_cfg)
    model = build_classifier(config=cls_cfg)
    model.eval()

    bundle_dir = tmp_path / "sec_bundle"
    export_deployment_bundle(
        model,
        spec,
        bundle_dir,
        model_id="sec_m1",
        config=ExportConfig(formats=("pt", "onnx")),
    )

    # 1. Checksum failure rejected
    pt_path = bundle_dir / "artifacts/model_weights.pt"
    orig_bytes = pt_path.read_bytes()
    pt_path.write_bytes(orig_bytes + b"tamper")
    with pytest.raises(UVMExportError, match="Size mismatch|SHA-256"):
        DeployedPredictor.from_bundle(bundle_dir)
    pt_path.write_bytes(orig_bytes)

    # 2. Schema mismatch against weights rejected
    bad_dir = tmp_path / "bad_schema_bundle"
    export_deployment_bundle(
        model,
        spec,
        bad_dir,
        model_id="sec_m2",
        config=ExportConfig(formats=("pt",)),
    )
    schema_path = bad_dir / "output_schema.json"
    schema_json: dict[str, Any] = json.loads(schema_path.read_text(encoding="utf-8"))
    schema_json["task_type"] = "detection"
    schema_path.write_text(json.dumps(schema_json), encoding="utf-8")
    with pytest.raises(UVMExportError, match="SHA-256|Size mismatch"):
        DeployedPredictor.from_bundle(bad_dir)

    # 3. Unsupported architecture rejected
    arch_dir = tmp_path / "bad_arch_bundle"
    export_deployment_bundle(model, spec, arch_dir, model_id="sec_m3")
    mc_path = arch_dir / "model_config.json"
    mc = json.loads(mc_path.read_text(encoding="utf-8"))
    mc["architecture_name"] = "unknown_net"
    mc_path.write_text(json.dumps(mc), encoding="utf-8")
    with pytest.raises(UVMExportError, match="SHA-256|Size mismatch|Unsupported"):
        DeployedPredictor.from_bundle(arch_dir)

    # 4. Missing optional onnxruntime dependency rejected cleanly
    with monkeypatch.context() as mp:
        mp.setattr("uvm.inference.loader.is_onnxruntime_available", lambda: False)
        with pytest.raises(UVMExportError, match="onnxruntime"):
            DeployedPredictor.from_bundle(bundle_dir, config=InferenceConfig(backend="onnx"))

    # 5. Non-CPU ONNX device rejected cleanly
    monkeypatch.setattr(
        "uvm.inference.predictor.resolve_device", lambda _d: torch.device("cuda", 0)
    )
    with pytest.raises(UVMDeviceError, match="CPU only"):
        DeployedPredictor.from_bundle(
            bundle_dir, config=InferenceConfig(backend="onnx", device="cuda")
        )


@pytest.mark.unit
def test_postprocess_classification_rejects_nonfinite_logits() -> None:
    vocab = ClassVocabulary(("cat", "dog", "bird"))
    nan_logits = torch.tensor([[1.0, float("nan"), 0.0]], dtype=torch.float32)
    inf_logits = torch.tensor([[1.0, float("inf"), 0.0]], dtype=torch.float32)
    with pytest.raises(UVMNumericalError, match="classification_logits"):
        postprocess_classification(nan_logits, vocabulary=vocab)
    with pytest.raises(UVMNumericalError, match="classification_logits"):
        postprocess_classification(inf_logits, vocabulary=vocab)

    valid_logits = torch.tensor([[0.5, 2.0, -1.0]], dtype=torch.float32)
    valid_out = postprocess_classification(valid_logits, vocabulary=vocab)
    assert valid_out.predicted_labels == ("dog",)
    assert torch.allclose(valid_out.probabilities.sum(dim=1), torch.ones(1), atol=1e-6)


@pytest.mark.cuda
def test_deployed_predictor_cuda_classification_inference(tmp_path: Path) -> None:
    cls_cfg = UVMClassifierConfig(preset="tiny", num_classes=3, use_neck=False)
    spec = _cls_spec(cls_cfg)
    model = build_classifier(config=cls_cfg)
    model.eval()
    bundle_dir = tmp_path / "cuda_bundle"
    export_deployment_bundle(model, spec, bundle_dir, model_id="cls_cuda")

    with DeployedPredictor.from_bundle(
        bundle_dir, config=InferenceConfig(backend="pt", device="cuda")
    ) as pred:
        assert pred.device.type == "cuda"
        out = pred.predict(torch.rand(1, 3, 64, 64))
        assert isinstance(out, ClassificationInferenceOutput)
        assert out.logits.device.type == "cuda"


@pytest.mark.unit
def test_d3_inference_dependency_boundaries() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    forbidden = (
        "uvm.training",
        "uvm.data",
        "uvm.instances",
        "uvm.api",
        "torchvision.models",
        "timm",
        "ultralytics",
    )
    for py_file in (repo_root / "uvm" / "inference").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                mods = [node.module]
            for mod in mods:
                for bad in forbidden:
                    assert not mod.startswith(bad), f"{py_file.name} imports forbidden {mod}"

    lower_pkgs = (
        "core",
        "ops",
        "layers",
        "architectures",
        "vision",
        "data",
        "evaluation",
        "training",
        "tasks",
        "instances",
        "geometry",
        "export",
    )
    for pkg in lower_pkgs:
        for py_file in (repo_root / "uvm" / pkg).rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                mods = []
                if isinstance(node, ast.Import):
                    mods = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module is not None:
                    mods = [node.module]
                for mod in mods:
                    assert not mod.startswith("uvm.inference"), (
                        f"{pkg}/{py_file.name} imports {mod}"
                    )
