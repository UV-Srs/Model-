"""Unit and parity tests for UVM Deploy v0.1 Stage D2 (ONNX export & parity gate)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import onnxruntime as ort
import pytest
import torch

from uvm.architectures import (
    UVMClassifierConfig,
    UVMFCOSDetectorConfig,
    UVMMnistCNN,
    build_classifier,
    build_fcos_detector,
)
from uvm.core.exceptions import UVMExportError
from uvm.core.module import UVMModule
from uvm.core.schema import ClassVocabulary, OutputSchema
from uvm.core.specs import ModelSpec
from uvm.export import (
    ExportConfig,
    export_deployment_bundle,
    export_onnx_model,
    get_onnx_versions,
    validate_deployment_bundle,
    verify_onnx_parity,
)
from uvm.layers import Linear
from uvm.vision import ChannelSemantics, ImageLayout, PixelRangePolicy, VisionInputSpec


def _cls_spec(arch_cfg: UVMClassifierConfig) -> ModelSpec:
    vocab = ClassVocabulary(("cat", "dog", "bird"))
    out_schema = OutputSchema(
        task_type="classification",
        output_kind="logits",
        vocabulary=vocab,
        fields=("logits",),
    )
    preproc = VisionInputSpec(
        num_channels=3,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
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
def test_onnx_classifier_export_and_ort_parity_with_dynamic_batch(tmp_path: Path) -> None:
    onnx_ver, ort_ver = get_onnx_versions()
    assert onnx_ver
    assert ort_ver

    torch.manual_seed(0)
    for use_neck in (False, True):
        cls_cfg = UVMClassifierConfig.from_preset("micro", num_classes=3, use_neck=use_neck)
        spec = _cls_spec(cls_cfg)
        model = build_classifier(config=cls_cfg)
        model.eval()

        bundle_dir = tmp_path / f"cls_bundle_neck_{use_neck}"
        report = export_deployment_bundle(
            model,
            spec,
            bundle_dir,
            model_id=f"cls_onnx_{use_neck}",
            config=ExportConfig(formats=("pt", "onnx")),
        )
        assert report.formats == ("pt", "onnx")
        assert report.onnx_parity is not None
        assert report.onnx_parity.passed is True
        assert report.onnx_parity.output_names == ("logits",)
        assert report.onnx_parity.max_abs_diff <= 1e-4

        validated = validate_deployment_bundle(bundle_dir)
        assert validated.onnx_parity == report.onnx_parity

        # Independently execute exported ONNX via onnxruntime on batch=3
        sess = ort.InferenceSession(
            str(bundle_dir / "artifacts/model.onnx"),
            providers=["CPUExecutionProvider"],
        )
        x = torch.randn(3, 3, 64, 64)
        with torch.no_grad():
            nat_out = model(x).numpy()
        ort_out = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
        assert ort_out.shape == (3, 3)
        assert float(abs(ort_out - nat_out).max()) < 1e-4

    # Also verify UVMMnistCNN standalone export
    mnist = UVMMnistCNN(in_channels=1, num_classes=10)
    mnist.eval()
    mnist_parity = export_onnx_model(mnist, tmp_path / "mnist.onnx")
    assert mnist_parity.passed is True
    assert mnist_parity.input_shape == (1, 1, 28, 28)
    assert mnist_parity.output_shapes == ((1, 10),)


@pytest.mark.unit
def test_onnx_fcos_detector_export_and_ort_parity(tmp_path: Path) -> None:
    torch.manual_seed(1)
    det_cfg = UVMFCOSDetectorConfig(preset="tiny", num_classes=2)
    spec = _det_spec(det_cfg)
    model = build_fcos_detector(config=det_cfg)
    model.eval()

    bundle_dir = tmp_path / "det_onnx_bundle"
    report = export_deployment_bundle(
        model,
        spec,
        bundle_dir,
        model_id="det_onnx_1",
        config=ExportConfig(formats=("pt", "onnx")),
    )
    assert report.onnx_parity is not None
    assert report.onnx_parity.passed is True
    assert report.onnx_parity.output_names == ("cls_logits", "reg_preds", "ctr_logits")
    assert len(report.onnx_parity.output_shapes) == 3

    sess = ort.InferenceSession(
        str(bundle_dir / "artifacts/model.onnx"),
        providers=["CPUExecutionProvider"],
    )
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        nat = model(x)
    ort_cls, ort_reg, ort_ctr = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})
    assert ort_cls.shape == tuple(nat.cls_logits.shape)
    assert ort_reg.shape == tuple(nat.reg_preds.shape)
    assert ort_ctr.shape == tuple(nat.ctr_logits.shape)
    assert float(abs(ort_cls - nat.cls_logits.numpy()).max()) < 1e-4
    assert float(abs(ort_reg - nat.reg_preds.numpy()).max()) < 1e-4
    assert float(abs(ort_ctr - nat.ctr_logits.numpy()).max()) < 1e-4


@pytest.mark.unit
def test_onnx_parity_rejects_mismatch_shape_nonfinite_and_cleans_up(tmp_path: Path) -> None:
    torch.manual_seed(2)
    cls_cfg = UVMClassifierConfig(preset="tiny", num_classes=3, use_neck=False)
    spec = _cls_spec(cls_cfg)
    model = build_classifier(config=cls_cfg)
    model.eval()

    onnx_path = tmp_path / "good.onnx"
    export_onnx_model(model, onnx_path, model_spec=spec)

    # 1. Numerical mismatch against a different model fails parity
    other_model = build_classifier(config=cls_cfg)
    other_model.eval()
    dummy = torch.randn(1, 3, 64, 64)
    with pytest.raises(UVMExportError, match="parity failed"):
        verify_onnx_parity(
            onnx_path,
            other_model,
            dummy_input=dummy,
            atol=1e-7,
            rtol=1e-7,
        )

    # 2. Output shape / count mismatch fails parity
    det_cfg = UVMFCOSDetectorConfig(preset="tiny", num_classes=2)
    det_model = build_fcos_detector(config=det_cfg)
    det_model.eval()
    with pytest.raises(UVMExportError, match="output count"):
        verify_onnx_parity(onnx_path, det_model, dummy_input=dummy)

    cls_4_cfg = UVMClassifierConfig(preset="tiny", num_classes=4, use_neck=False)
    cls_4_model = build_classifier(config=cls_4_cfg)
    cls_4_model.eval()
    with pytest.raises(UVMExportError, match="shape mismatch"):
        verify_onnx_parity(onnx_path, cls_4_model, dummy_input=dummy)

    # 3. Non-finite output fails parity / export and leaves NO partial file or bundle
    class _NanModule(UVMModule):
        def __init__(self) -> None:
            super().__init__()
            self.fc = Linear(3 * 64 * 64, 3)
            with torch.no_grad():
                self.fc.weight.data.fill_(float("nan"))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x.flatten(1))

    nan_model = _NanModule()
    nan_onnx = tmp_path / "nan.onnx"
    with pytest.raises(UVMExportError, match="non-finite"):
        verify_onnx_parity(
            onnx_path,
            nan_model,
            dummy_input=dummy,
            dynamic_batch=False,
        )
    assert not nan_onnx.exists()

    # 4. Failed parity inside export_deployment_bundle leaves NO partial bundle or temp dir
    fail_bundle = tmp_path / "failed_parity_bundle"
    with pytest.raises(UVMExportError, match="parity failed"):
        export_deployment_bundle(
            model,
            spec,
            fail_bundle,
            model_id="fail_parity",
            config=ExportConfig(
                formats=("pt", "onnx"),
                onnx_atol=1e-12,
                onnx_rtol=1e-12,
            ),
        )
    assert not fail_bundle.exists()
    assert not list(tmp_path.glob(".uvm_export_stage_*"))

    # 5. Tampered export_report.json removing onnx_parity is rejected by validate_deployment_bundle
    ok_bundle = tmp_path / "ok_bundle"
    export_deployment_bundle(
        model,
        spec,
        ok_bundle,
        model_id="ok_onnx",
        config=ExportConfig(formats=("pt", "onnx")),
    )
    rep_path = ok_bundle / "export_report.json"
    rep_json: dict[str, Any] = json.loads(rep_path.read_text(encoding="utf-8"))
    rep_json["onnx_parity"]["passed"] = False
    rep_path.write_text(json.dumps(rep_json), encoding="utf-8")
    with pytest.raises(UVMExportError, match="manifest_hash|onnx_parity"):
        validate_deployment_bundle(ok_bundle)


@pytest.mark.unit
def test_onnx_missing_optional_dependency_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cls_cfg = UVMClassifierConfig(preset="tiny", num_classes=3, use_neck=False)
    spec = _cls_spec(cls_cfg)
    model = build_classifier(config=cls_cfg)

    monkeypatch.setattr("uvm.export.onnx.is_onnx_available", lambda: False)
    monkeypatch.setattr("uvm.export.bundle.is_onnx_available", lambda: False)

    fail_dir = tmp_path / "missing_onnx_strict"
    with pytest.raises(UVMExportError, match="onnx"):
        export_deployment_bundle(
            model,
            spec,
            fail_dir,
            model_id="m_no_onnx",
            config=ExportConfig(formats=("pt", "onnx"), strict_optional_dependencies=True),
        )
    assert not fail_dir.exists()

    warn_dir = tmp_path / "missing_onnx_nonstrict"
    rep = export_deployment_bundle(
        model,
        spec,
        warn_dir,
        model_id="m_warn_onnx",
        config=ExportConfig(formats=("pt", "onnx"), strict_optional_dependencies=False),
    )
    assert rep.formats == ("pt",)
    assert rep.onnx_parity is None
    assert any("onnx" in w for w in rep.warnings)
