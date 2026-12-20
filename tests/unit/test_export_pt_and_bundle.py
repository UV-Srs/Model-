"""Unit and boundary tests for UVM Deploy v0.1 Stage D1 (uvm.export)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import torch

from uvm.architectures import (
    UVMClassifierConfig,
    UVMFCOSDetectorConfig,
    UVMMnistCNN,
    build_classifier,
    build_fcos_detector,
)
from uvm.core.exceptions import UVMConfigError, UVMExportError
from uvm.core.schema import ClassVocabulary, OutputSchema
from uvm.core.specs import DatasetReference, ModelSpec, TrainingSpec
from uvm.export import (
    DEPLOYMENT_BUNDLE_FORMAT_VERSION,
    ExportArtifact,
    ExportConfig,
    ExportReport,
    compute_file_sha256,
    export_deployment_bundle,
    is_safetensors_available,
    load_deployment_bundle_metadata,
    load_portable_weights_pt,
    save_portable_weights_pt,
    validate_deployment_bundle,
)
from uvm.training.checkpoint import save_checkpoint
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
    ts = TrainingSpec(
        optimizer_name="adam",
        learning_rate=1e-3,
        batch_size=4,
        epochs=2,
        seed=42,
    )
    ds_ref = DatasetReference(
        dataset_name="demo_cls",
        split="train",
        version="1",
        num_samples=12,
    )
    return ModelSpec(
        architecture_name="uvm_classifier",
        architecture_config=arch_cfg.to_dict(),
        output_schema=out_schema,
        task_type="classification",
        preprocessing_spec=preproc,
        training_spec=ts,
        dataset_reference=ds_ref,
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
def test_pt_export_and_reload_exact_parity_classifier_and_detector(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cls_cfg = UVMClassifierConfig(preset="tiny", num_classes=3, use_neck=False)
    cls_spec = _cls_spec(cls_cfg)
    cls_model = build_classifier(config=cls_cfg)
    cls_model.eval()
    x_cls = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        expected_logits = cls_model(x_cls)

    bundle_dir = tmp_path / "cls_bundle"
    report = export_deployment_bundle(
        cls_model,
        cls_spec,
        bundle_dir,
        model_id="cls_m1",
        training_metadata={"notes": "d1_test"},
        evaluation_metrics={"accuracy": 0.95, "loss": 0.12},
        generation_id=1,
    )
    assert report.bundle_format_version == DEPLOYMENT_BUNDLE_FORMAT_VERSION
    assert report.formats == ("pt",)

    # Reload into fresh model instance and verify exact native prediction parity
    reloaded_cls = build_classifier(config=cls_cfg)
    meta = load_portable_weights_pt(
        bundle_dir / "artifacts/model_weights.pt",
        reloaded_cls,
        expected_architecture_hash=report.architecture_hash,
        expected_output_schema_hash=report.output_schema_hash,
    )
    assert meta["model_id"] == "cls_m1"
    with torch.no_grad():
        actual_logits = reloaded_cls(x_cls)
    assert torch.equal(expected_logits, actual_logits)

    # Verify detector export & exact parity
    det_cfg = UVMFCOSDetectorConfig(preset="tiny", num_classes=2)
    det_spec = _det_spec(det_cfg)
    det_model = build_fcos_detector(config=det_cfg)
    det_model.eval()
    x_det = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        expected_det = det_model(x_det)

    det_dir = tmp_path / "det_bundle"
    det_report = export_deployment_bundle(det_model, det_spec, det_dir, model_id="det_m1")
    reloaded_det = build_fcos_detector(config=det_cfg)
    load_portable_weights_pt(
        det_dir / "artifacts/model_weights.pt",
        reloaded_det,
        expected_architecture_hash=det_report.architecture_hash,
        expected_output_schema_hash=det_report.output_schema_hash,
    )
    with torch.no_grad():
        actual_det = reloaded_det(x_det)
    assert torch.equal(expected_det.cls_logits, actual_det.cls_logits)
    assert torch.equal(expected_det.reg_preds, actual_det.reg_preds)
    assert torch.equal(expected_det.ctr_logits, actual_det.ctr_logits)


@pytest.mark.unit
def test_portable_pt_rejects_training_checkpoint_and_hash_mismatches(tmp_path: Path) -> None:
    model = UVMMnistCNN(in_channels=1, num_classes=10)
    ckpt_path = tmp_path / "train_ckpt.pt"
    save_checkpoint(
        ckpt_path,
        model,
        model_id="mnist_1",
        task="classification",
        architecture_name="uvm_mnist_cnn",
        architecture_config={"in_channels": 1, "num_classes": 10},
        epoch=1,
    )
    with pytest.raises(UVMExportError, match="uvm_portable_weights"):
        load_portable_weights_pt(ckpt_path, UVMMnistCNN(in_channels=1, num_classes=10))

    pt_path = tmp_path / "portable.pt"
    good_hash = "a" * 64
    other_hash = "b" * 64
    save_portable_weights_pt(
        pt_path,
        model,
        model_id="mnist_1",
        architecture_name="uvm_mnist_cnn",
        architecture_hash=good_hash,
        task_type="classification",
        output_schema_hash=good_hash,
    )
    with pytest.raises(UVMExportError, match="architecture_hash mismatch"):
        load_portable_weights_pt(
            pt_path,
            UVMMnistCNN(in_channels=1, num_classes=10),
            expected_architecture_hash=other_hash,
        )
    with pytest.raises(UVMExportError, match="output_schema_hash mismatch"):
        load_portable_weights_pt(
            pt_path,
            UVMMnistCNN(in_channels=1, num_classes=10),
            expected_output_schema_hash=other_hash,
        )


@pytest.mark.unit
def test_bundle_completeness_metadata_checksums_and_corruption_rejection(tmp_path: Path) -> None:
    cls_cfg = UVMClassifierConfig(preset="tiny", num_classes=3, use_neck=False)
    spec = _cls_spec(cls_cfg)
    model = build_classifier(config=cls_cfg)
    bundle_dir = tmp_path / "full_bundle"

    export_deployment_bundle(
        model,
        spec,
        bundle_dir,
        model_id="cls_full",
        training_metadata={"git_tag": "v0.7.0"},
        evaluation_metrics={"accuracy": 0.91},
        generation_id=3,
    )

    expected_files = (
        "model_config.json",
        "architecture_config.json",
        "output_schema.json",
        "preprocessing_config.json",
        "labels.json",
        "training_metadata.json",
        "evaluation_metrics.json",
        "export_report.json",
        "INFERENCE.md",
        "artifacts/model_weights.pt",
    )
    for rel in expected_files:
        assert (bundle_dir / rel).is_file(), f"Missing {rel}"

    loaded_meta = load_deployment_bundle_metadata(bundle_dir)
    assert loaded_meta["labels"]["classes"] == ["cat", "dog", "bird"]
    assert loaded_meta["evaluation_metrics"]["accuracy"] == 0.91
    assert loaded_meta["training_metadata"]["extra"]["git_tag"] == "v0.7.0"
    assert spec.preprocessing_spec is not None
    assert loaded_meta["preprocessing_config"] == spec.preprocessing_spec.to_dict()
    assert "cls_full" in (bundle_dir / "INFERENCE.md").read_text(encoding="utf-8")

    # Tampering a JSON file fails SHA-256 verification
    labels_path = bundle_dir / "labels.json"
    orig_labels = labels_path.read_text(encoding="utf-8")
    labels_path.write_text(orig_labels.replace("bird", "wolf"), encoding="utf-8")
    with pytest.raises(UVMExportError, match="SHA-256 checksum mismatch|Size mismatch"):
        validate_deployment_bundle(bundle_dir)
    labels_path.write_text(orig_labels, encoding="utf-8")
    validate_deployment_bundle(bundle_dir)

    # Tampering export_report.json fails manifest_hash verification
    rep_path = bundle_dir / "export_report.json"
    rep_data = json.loads(rep_path.read_text(encoding="utf-8"))
    rep_data["model_id"] = "tampered_id"
    rep_path.write_text(json.dumps(rep_data), encoding="utf-8")
    with pytest.raises(UVMExportError, match="manifest_hash verification failed"):
        validate_deployment_bundle(bundle_dir)


@pytest.mark.unit
def test_optional_safetensors_and_atomic_failure_cleanup(tmp_path: Path) -> None:
    cls_cfg = UVMClassifierConfig(preset="tiny", num_classes=3, use_neck=False)
    spec = _cls_spec(cls_cfg)
    model = build_classifier(config=cls_cfg)

    if not is_safetensors_available():
        # Strict optional dependency fails cleanly and leaves NO partial bundle or temp dir
        fail_dir = tmp_path / "fail_st_bundle"
        with pytest.raises(UVMExportError, match="safetensors"):
            export_deployment_bundle(
                model,
                spec,
                fail_dir,
                model_id="m_fail",
                config=ExportConfig(
                    formats=("pt", "safetensors"),
                    strict_optional_dependencies=True,
                ),
            )
        assert not fail_dir.exists()
        assert not list(tmp_path.glob(".uvm_export_stage_*"))

        # Non-strict optional dependency skips safetensors with explicit warning
        warn_dir = tmp_path / "warn_st_bundle"
        rep = export_deployment_bundle(
            model,
            spec,
            warn_dir,
            model_id="m_warn",
            config=ExportConfig(
                formats=("pt", "safetensors"),
                strict_optional_dependencies=False,
            ),
        )
        assert rep.formats == ("pt",)
        assert any("safetensors" in w for w in rep.warnings)
    else:
        st_dir = tmp_path / "st_bundle"
        rep = export_deployment_bundle(
            model,
            spec,
            st_dir,
            model_id="m_st",
            config=ExportConfig(formats=("pt", "safetensors")),
        )
        assert rep.formats == ("pt", "safetensors")
        assert (st_dir / "artifacts/model_weights.safetensors").is_file()

    # Overwrite protection and explicit overwrite=True
    target_dir = tmp_path / "overwrite_bundle"
    export_deployment_bundle(model, spec, target_dir, model_id="m_ow")
    with pytest.raises(UVMExportError, match="already exists"):
        export_deployment_bundle(model, spec, target_dir, model_id="m_ow")
    rep_ow = export_deployment_bundle(
        model,
        spec,
        target_dir,
        model_id="m_ow",
        config=ExportConfig(overwrite=True),
    )
    assert rep_ow.model_id == "m_ow"

    with pytest.raises(UVMConfigError, match="ExportConfig.formats"):
        ExportConfig(formats=())  # type: ignore[arg-type]


@pytest.mark.unit
def test_d1_export_dependency_boundaries() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    forbidden_for_export = (
        "uvm.training",
        "uvm.data",
        "uvm.instances",
        "uvm.api",
        "torchvision.models",
        "timm",
        "ultralytics",
    )
    for py_file in (repo_root / "uvm" / "export").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.Import):
                mods = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                mods = [node.module]
            for mod in mods:
                for bad in forbidden_for_export:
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
                    assert not mod.startswith("uvm.export"), f"{pkg}/{py_file.name} imports {mod}"


def _rewrite_bundle_report(
    bundle_dir: Path,
    *,
    artifacts: tuple[ExportArtifact, ...],
    formats: tuple[str, ...] | None = None,
) -> None:
    rep_path = bundle_dir / "export_report.json"
    orig = json.loads(rep_path.read_text(encoding="utf-8"))
    rebuilt = ExportReport(
        model_id=orig["model_id"],
        architecture_name=orig["architecture_name"],
        task_type=orig["task_type"],
        architecture_hash=orig["architecture_hash"],
        output_schema_hash=orig["output_schema_hash"],
        preprocessing_hash=orig.get("preprocessing_hash"),
        generation_id=orig.get("generation_id"),
        exported_at_utc=orig["exported_at_utc"],
        formats=formats if formats is not None else tuple(orig["formats"]),
        artifacts=artifacts,
        warnings=tuple(orig.get("warnings", ())),
    )
    rep_path.write_text(json.dumps(rebuilt.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


@pytest.mark.unit
def test_validate_deployment_bundle_manifest_completeness_and_weights(tmp_path: Path) -> None:
    cls_cfg = UVMClassifierConfig(preset="tiny", num_classes=3, use_neck=False)
    spec = _cls_spec(cls_cfg)
    model = build_classifier(config=cls_cfg)

    # 7. Valid .pt-only bundle with optional training/evaluation metadata omitted
    pt_only_dir = tmp_path / "pt_only_bundle"
    export_deployment_bundle(
        model,
        spec,
        pt_only_dir,
        model_id="cls_pt_only",
        config=ExportConfig(
            formats=("pt",),
            include_training_metadata=False,
            include_evaluation_metrics=False,
            generate_inference_doc=False,
        ),
    )
    assert not (pt_only_dir / "training_metadata.json").exists()
    assert not (pt_only_dir / "evaluation_metrics.json").exists()
    validated = validate_deployment_bundle(pt_only_dir)
    assert validated.formats == ("pt",)

    # 1-5. Removing each required core entry or all weight artifacts fails loudly
    for missing_rel in (
        "architecture_config.json",
        "output_schema.json",
        "preprocessing_config.json",
        "labels.json",
        "artifacts/model_weights.pt",
    ):
        case_dir = tmp_path / f"missing_{missing_rel.replace('/', '_')}"
        export_deployment_bundle(model, spec, case_dir, model_id="cls_case")
        case_rep = ExportReport.from_dict(
            json.loads((case_dir / "export_report.json").read_text(encoding="utf-8"))
        )
        kept = tuple(a for a in case_rep.artifacts if a.rel_path != missing_rel)
        _rewrite_bundle_report(case_dir, artifacts=kept)
        with pytest.raises(
            UVMExportError, match="missing required|at least one supported weights"
        ):
            validate_deployment_bundle(case_dir)

    # 6. Duplicate manifest rel_path rejected
    dup_dir = tmp_path / "dup_manifest"
    export_deployment_bundle(model, spec, dup_dir, model_id="cls_dup")
    dup_payload = json.loads((dup_dir / "export_report.json").read_text(encoding="utf-8"))
    dup_payload["artifacts"].append(
        {
            "name": "labels_duplicate",
            "rel_path": "labels.json",
            "format": "json",
            "sha256": dup_payload["artifacts"][0]["sha256"],
            "size_bytes": dup_payload["artifacts"][0]["size_bytes"],
        }
    )
    (dup_dir / "export_report.json").write_text(json.dumps(dup_payload), encoding="utf-8")
    with pytest.raises(UVMExportError, match="Duplicate artifact rel_path"):
        validate_deployment_bundle(dup_dir)

    # 8. Valid bundle with optional safetensors manifest entry (no safetensors install required)
    st_manifest_dir = tmp_path / "st_manifest_bundle"
    export_deployment_bundle(model, spec, st_manifest_dir, model_id="cls_st_manifest")
    st_file = st_manifest_dir / "artifacts/model_weights.safetensors"
    st_file.write_bytes(b"synthetic-safetensors-payload-for-manifest-check")
    st_art = ExportArtifact(
        name="weights_safetensors",
        rel_path="artifacts/model_weights.safetensors",
        format="safetensors",
        sha256=compute_file_sha256(st_file),
        size_bytes=int(st_file.stat().st_size),
    )
    base_rep = ExportReport.from_dict(
        json.loads((st_manifest_dir / "export_report.json").read_text(encoding="utf-8"))
    )
    _rewrite_bundle_report(
        st_manifest_dir,
        artifacts=(*base_rep.artifacts, st_art),
        formats=("pt", "safetensors"),
    )
    validated_st = validate_deployment_bundle(st_manifest_dir)
    assert validated_st.formats == ("pt", "safetensors")
