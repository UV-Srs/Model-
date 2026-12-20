"""Self-contained deployment bundle generator and SHA-256 integrity validator.

Purpose:
    Package a trained ``UVMModule`` and its ``ModelSpec`` into an atomic,
    checksummed deployment bundle directory containing portable weights,
    canonical configs, schemas, labels, metadata, ``export_report.json``, and
    generated ``INFERENCE.md``.

Public Interfaces:
    - ``export_deployment_bundle``
    - ``validate_deployment_bundle``
    - ``load_deployment_bundle_metadata``
    - ``render_inference_markdown``

Dependencies:
    ``collections.abc``, ``datetime``, ``json``, ``os``, ``pathlib``, ``shutil``,
    ``tempfile``, ``typing``, ``uuid``, ``uvm.core.*``, ``uvm.export.*``.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from uvm.core.exceptions import UVMConfigError, UVMExportError
from uvm.core.module import UVMModule
from uvm.core.schema import (
    canonical_json_sha256,
    unfreeze_to_json,
    validate_non_empty_str,
    validate_positive_int,
)
from uvm.core.specs import ModelSpec
from uvm.export.contracts import (
    DEPLOYMENT_BUNDLE_FORMAT_VERSION,
    ExportArtifact,
    ExportConfig,
    ExportReport,
    ONNXParityReport,
    compute_file_sha256,
)
from uvm.export.onnx import (
    export_onnx_model,
    is_onnx_available,
    is_onnxruntime_available,
)
from uvm.export.pt import (
    is_safetensors_available,
    save_portable_weights_pt,
    save_portable_weights_safetensors,
)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".txt", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    content = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    _atomic_write_text(path, content)


def _record_artifact(
    stage_dir: Path,
    *,
    name: str,
    rel_path: str,
    fmt: str,
) -> ExportArtifact:
    target = stage_dir.joinpath(*rel_path.split("/"))
    return ExportArtifact(
        name=name,
        rel_path=rel_path,
        format=fmt,
        sha256=compute_file_sha256(target),
        size_bytes=int(target.stat().st_size),
    )


def render_inference_markdown(
    *,
    model_id: str,
    model_spec: ModelSpec,
    formats: tuple[str, ...],
    artifacts: tuple[ExportArtifact, ...],
) -> str:
    """Generate human-readable ``INFERENCE.md`` documentation for an exported bundle."""
    task_type = model_spec.task_type or model_spec.output_schema.task_type
    vocab = model_spec.output_schema.vocabulary
    classes_str = ", ".join(vocab.classes) if vocab is not None else "(no class vocabulary)"
    preproc = (
        json.dumps(model_spec.preprocessing_spec.to_dict(), indent=2, sort_keys=True)
        if model_spec.preprocessing_spec is not None
        else "{}"
    )
    art_lines = "\n".join(
        f"- `{art.rel_path}` (`{art.format}`, {art.size_bytes} bytes, "
        f"sha256=`{art.sha256[:12]}...`)"
        for art in artifacts
    )
    return (
        f"# UVM Deployment Bundle — `{model_id}`\n\n"
        f"- **Bundle Format Version:** `{DEPLOYMENT_BUNDLE_FORMAT_VERSION}`\n"
        f"- **Architecture:** `{model_spec.architecture_name}`\n"
        f"- **Task Type:** `{task_type}`\n"
        f"- **Exported Formats:** `{', '.join(formats)}`\n"
        f"- **Output Schema Hash:** `{model_spec.output_schema.schema_hash}`\n"
        f"- **Classes:** {classes_str}\n\n"
        "## Preprocessing Contract (`preprocessing_config.json`)\n\n"
        f"```json\n{preproc}\n```\n\n"
        "## Bundle Artifacts\n\n"
        f"{art_lines}\n"
    )


def export_deployment_bundle(
    model: UVMModule,
    model_spec: ModelSpec,
    output_dir: str | Path,
    *,
    model_id: str,
    config: ExportConfig | None = None,
    training_metadata: Mapping[str, Any] | None = None,
    evaluation_metrics: Mapping[str, Any] | None = None,
    generation_id: int | None = None,
) -> ExportReport:
    """Atomically export a self-contained, checksummed deployment bundle for ``model``."""
    if not isinstance(model, UVMModule):
        raise UVMConfigError(f"model must be UVMModule, got {type(model).__name__}.")
    if not isinstance(model_spec, ModelSpec):
        raise UVMConfigError(f"model_spec must be ModelSpec, got {type(model_spec).__name__}.")
    mid = validate_non_empty_str(model_id, "model_id")
    if not isinstance(output_dir, (str, Path)) or (
        isinstance(output_dir, str) and not output_dir.strip()
    ):
        raise UVMConfigError("output_dir must be a non-empty str or Path.")
    cfg = ExportConfig() if config is None else config
    if not isinstance(cfg, ExportConfig):
        raise UVMConfigError(f"config must be ExportConfig, got {type(cfg).__name__}.")
    if generation_id is not None:
        validate_positive_int(generation_id, "generation_id")

    target_dir = Path(output_dir).resolve()
    if target_dir.exists() and not cfg.overwrite:
        raise UVMExportError(
            f"Deployment bundle target already exists: {target_dir} (pass overwrite=True)."
        )

    arch_cfg_dict = unfreeze_to_json(
        model_spec.architecture_config, "ModelSpec.architecture_config"
    )
    arch_hash = canonical_json_sha256(arch_cfg_dict, label="ArchitectureConfig")
    task_type = model_spec.task_type or model_spec.output_schema.task_type
    out_schema_dict = model_spec.output_schema.to_dict()
    out_schema_hash = model_spec.output_schema.schema_hash
    preproc_dict = (
        model_spec.preprocessing_spec.to_dict()
        if model_spec.preprocessing_spec is not None
        else {"present": False}
    )
    preproc_hash = (
        model_spec.preprocessing_spec.spec_hash
        if model_spec.preprocessing_spec is not None
        else None
    )
    labels_dict = (
        model_spec.output_schema.vocabulary.to_dict()
        if model_spec.output_schema.vocabulary is not None
        else {"num_classes": 0, "classes": []}
    )
    exported_at = datetime.now(UTC).isoformat()

    train_meta_payload: dict[str, Any] = {
        "training_spec": (
            model_spec.training_spec.to_dict() if model_spec.training_spec is not None else None
        ),
        "dataset_reference": (
            model_spec.dataset_reference.to_dict()
            if model_spec.dataset_reference is not None
            else None
        ),
        "extra": (
            unfreeze_to_json(training_metadata, "training_metadata")
            if training_metadata is not None
            else {}
        ),
    }
    eval_metrics_payload: dict[str, Any] = (
        dict(unfreeze_to_json(evaluation_metrics, "evaluation_metrics"))
        if evaluation_metrics is not None
        else {}
    )

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = target_dir.parent / f".uvm_export_stage_{uuid.uuid4().hex}"
    stage_dir.mkdir(parents=True, exist_ok=False)

    try:
        artifacts: list[ExportArtifact] = []
        exported_formats: list[str] = []
        warnings: list[str] = []
        onnx_parity: ONNXParityReport | None = None

        _atomic_write_json(
            stage_dir / "model_config.json",
            {
                "bundle_format_version": DEPLOYMENT_BUNDLE_FORMAT_VERSION,
                "model_id": mid,
                "task_type": task_type,
                "architecture_name": model_spec.architecture_name,
                "architecture_hash": arch_hash,
                "output_schema_hash": out_schema_hash,
                "preprocessing_hash": preproc_hash,
                "generation_id": generation_id,
                "exported_at_utc": exported_at,
            },
        )
        artifacts.append(
            _record_artifact(
                stage_dir, name="model_config", rel_path="model_config.json", fmt="json"
            )
        )

        _atomic_write_json(stage_dir / "architecture_config.json", arch_cfg_dict)
        artifacts.append(
            _record_artifact(
                stage_dir,
                name="architecture_config",
                rel_path="architecture_config.json",
                fmt="json",
            )
        )

        _atomic_write_json(stage_dir / "output_schema.json", out_schema_dict)
        artifacts.append(
            _record_artifact(
                stage_dir, name="output_schema", rel_path="output_schema.json", fmt="json"
            )
        )

        _atomic_write_json(stage_dir / "preprocessing_config.json", preproc_dict)
        artifacts.append(
            _record_artifact(
                stage_dir,
                name="preprocessing_config",
                rel_path="preprocessing_config.json",
                fmt="json",
            )
        )

        _atomic_write_json(stage_dir / "labels.json", labels_dict)
        artifacts.append(
            _record_artifact(stage_dir, name="labels", rel_path="labels.json", fmt="json")
        )

        if cfg.include_training_metadata:
            _atomic_write_json(stage_dir / "training_metadata.json", train_meta_payload)
            artifacts.append(
                _record_artifact(
                    stage_dir,
                    name="training_metadata",
                    rel_path="training_metadata.json",
                    fmt="json",
                )
            )

        if cfg.include_evaluation_metrics:
            _atomic_write_json(stage_dir / "evaluation_metrics.json", eval_metrics_payload)
            artifacts.append(
                _record_artifact(
                    stage_dir,
                    name="evaluation_metrics",
                    rel_path="evaluation_metrics.json",
                    fmt="json",
                )
            )

        if "pt" in cfg.formats:
            pt_rel = "artifacts/model_weights.pt"
            save_portable_weights_pt(
                stage_dir / pt_rel,
                model,
                model_id=mid,
                architecture_name=model_spec.architecture_name,
                architecture_hash=arch_hash,
                task_type=task_type,
                output_schema_hash=out_schema_hash,
            )
            exported_formats.append("pt")
            artifacts.append(
                _record_artifact(stage_dir, name="weights_pt", rel_path=pt_rel, fmt="pt")
            )

        if "safetensors" in cfg.formats:
            if not is_safetensors_available():
                if cfg.strict_optional_dependencies:
                    raise UVMExportError(
                        "Optional dependency 'safetensors' is not installed. "
                        "Install 'safetensors==0.8.0' or set strict_optional_dependencies=False."
                    )
                warnings.append(
                    "Skipped 'safetensors' export because optional 'safetensors' package is "
                    "not installed."
                )
            else:
                st_rel = "artifacts/model_weights.safetensors"
                save_portable_weights_safetensors(
                    stage_dir / st_rel,
                    model,
                    model_id=mid,
                    architecture_name=model_spec.architecture_name,
                    architecture_hash=arch_hash,
                    task_type=task_type,
                    output_schema_hash=out_schema_hash,
                )
                exported_formats.append("safetensors")
                artifacts.append(
                    _record_artifact(
                        stage_dir,
                        name="weights_safetensors",
                        rel_path=st_rel,
                        fmt="safetensors",
                    )
                )

        if "onnx" in cfg.formats:
            if not is_onnx_available() or not is_onnxruntime_available():
                if cfg.strict_optional_dependencies:
                    raise UVMExportError(
                        "Optional ONNX dependencies ('onnx' and 'onnxruntime') are required for "
                        "'onnx' export. Install export extras or set "
                        "strict_optional_dependencies=False."
                    )
                warnings.append(
                    "Skipped 'onnx' export because 'onnx' or 'onnxruntime' is not installed."
                )
            else:
                onnx_rel = "artifacts/model.onnx"
                onnx_parity = export_onnx_model(
                    model,
                    stage_dir / onnx_rel,
                    model_spec=model_spec,
                    opset_version=cfg.onnx_opset_version,
                    dynamic_batch=cfg.onnx_dynamic_batch,
                    input_size_hw=cfg.onnx_input_size_hw,
                    atol=cfg.onnx_atol,
                    rtol=cfg.onnx_rtol,
                )
                exported_formats.append("onnx")
                artifacts.append(
                    _record_artifact(
                        stage_dir,
                        name="model_onnx",
                        rel_path=onnx_rel,
                        fmt="onnx",
                    )
                )

        if not exported_formats:
            raise UVMExportError("No weight artifacts were exported for deployment bundle.")

        if cfg.generate_inference_doc:
            md_text = render_inference_markdown(
                model_id=mid,
                model_spec=model_spec,
                formats=tuple(exported_formats),
                artifacts=tuple(artifacts),
            )
            _atomic_write_text(stage_dir / "INFERENCE.md", md_text)
            artifacts.append(
                _record_artifact(
                    stage_dir, name="inference_doc", rel_path="INFERENCE.md", fmt="markdown"
                )
            )

        staged_report = ExportReport(
            model_id=mid,
            architecture_name=model_spec.architecture_name,
            task_type=task_type,
            architecture_hash=arch_hash,
            output_schema_hash=out_schema_hash,
            preprocessing_hash=preproc_hash,
            generation_id=generation_id,
            exported_at_utc=exported_at,
            formats=tuple(exported_formats),
            artifacts=tuple(artifacts),
            onnx_parity=onnx_parity,
            warnings=tuple(warnings),
            bundle_dir=target_dir,
        )
        _atomic_write_json(stage_dir / "export_report.json", staged_report.to_dict())

        if target_dir.exists():
            shutil.rmtree(target_dir)
        stage_dir.rename(target_dir)
        return staged_report
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def _read_bundle_json(bundle_root: Path, rel_path: str) -> dict[str, Any]:
    target = bundle_root.joinpath(*rel_path.split("/"))
    if target.is_symlink() or not target.is_file():
        raise UVMExportError(f"Deployment bundle missing required file: {rel_path}")
    try:
        loaded = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise UVMExportError(f"Corrupt JSON in deployment bundle {rel_path}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise UVMExportError(f"Deployment bundle {rel_path} must contain a JSON object.")
    return loaded


_REQUIRED_CORE_MANIFEST_ENTRIES: tuple[tuple[str, str, str], ...] = (
    ("model_config", "model_config.json", "json"),
    ("architecture_config", "architecture_config.json", "json"),
    ("output_schema", "output_schema.json", "json"),
    ("preprocessing_config", "preprocessing_config.json", "json"),
    ("labels", "labels.json", "json"),
)
_SUPPORTED_WEIGHT_ARTIFACTS: Mapping[str, tuple[str, str]] = {
    "pt": ("weights_pt", "artifacts/model_weights.pt"),
    "safetensors": ("weights_safetensors", "artifacts/model_weights.safetensors"),
    "onnx": ("model_onnx", "artifacts/model.onnx"),
}


def validate_deployment_bundle(bundle_dir: str | Path) -> ExportReport:
    """Validate deployment bundle layout, manifest hash, and every artifact SHA-256."""
    if not isinstance(bundle_dir, (str, Path)) or (
        isinstance(bundle_dir, str) and not bundle_dir.strip()
    ):
        raise UVMConfigError("bundle_dir must be a non-empty str or Path.")
    root = Path(bundle_dir)
    if root.is_symlink() or not root.is_dir():
        raise UVMExportError(f"Deployment bundle directory not found or invalid: {root}")
    root_resolved = root.resolve()

    report_payload = _read_bundle_json(root_resolved, "export_report.json")
    report = ExportReport.from_dict(report_payload, bundle_dir=root_resolved)

    by_rel_path: dict[str, ExportArtifact] = {}
    for art in report.artifacts:
        if art.rel_path in by_rel_path:
            raise UVMExportError(f"Duplicate artifact rel_path in manifest: {art.rel_path!r}.")
        by_rel_path[art.rel_path] = art

    for req_name, req_rel, req_fmt in _REQUIRED_CORE_MANIFEST_ENTRIES:
        core_art = by_rel_path.get(req_rel)
        if core_art is None:
            raise UVMExportError(
                f"Deployment bundle manifest missing required core entry {req_rel!r}."
            )
        if core_art.name != req_name or core_art.format != req_fmt:
            raise UVMExportError(
                f"Deployment bundle manifest entry {req_rel!r} has invalid metadata "
                f"(expected name={req_name!r}, format={req_fmt!r}; "
                f"got name={core_art.name!r}, format={core_art.format!r})."
            )

    present_weights: list[str] = []
    for fmt_key, (w_name, w_rel) in _SUPPORTED_WEIGHT_ARTIFACTS.items():
        w_art = by_rel_path.get(w_rel)
        if w_art is not None:
            if w_art.name != w_name or w_art.format != fmt_key:
                raise UVMExportError(
                    f"Deployment bundle weight entry {w_rel!r} has invalid metadata "
                    f"(expected name={w_name!r}, format={fmt_key!r}; "
                    f"got name={w_art.name!r}, format={w_art.format!r})."
                )
            present_weights.append(fmt_key)
    if not present_weights:
        raise UVMExportError(
            "Deployment bundle manifest must include at least one supported weights artifact "
            "('artifacts/model_weights.pt' or 'artifacts/model_weights.safetensors')."
        )
    for fmt_decl in report.formats:
        if fmt_decl in _SUPPORTED_WEIGHT_ARTIFACTS and fmt_decl not in present_weights:
            _, expected_rel = _SUPPORTED_WEIGHT_ARTIFACTS[fmt_decl]
            raise UVMExportError(
                f"Deployment bundle declares format {fmt_decl!r} but manifest is missing "
                f"weight artifact {expected_rel!r}."
            )

    for art in report.artifacts:
        art_path = root_resolved.joinpath(*art.rel_path.split("/"))
        if art_path.is_symlink():
            raise UVMExportError(f"Deployment bundle artifact cannot be a symlink: {art.rel_path}")
        if not art_path.is_file():
            raise UVMExportError(f"Deployment bundle missing artifact: {art.rel_path}")
        resolved_art = art_path.resolve()
        if not resolved_art.is_relative_to(root_resolved):
            raise UVMExportError(f"Deployment bundle artifact escapes root: {art.rel_path}")
        actual_size = int(art_path.stat().st_size)
        if actual_size != art.size_bytes:
            raise UVMExportError(
                f"Size mismatch for {art.rel_path}: expected {art.size_bytes}, got {actual_size}."
            )
        actual_sha = compute_file_sha256(art_path)
        if actual_sha != art.sha256:
            raise UVMExportError(
                f"SHA-256 checksum mismatch for {art.rel_path}: "
                f"expected {art.sha256}, got {actual_sha}."
            )

    model_cfg = _read_bundle_json(root_resolved, "model_config.json")
    if model_cfg.get("model_id") != report.model_id:
        raise UVMExportError("model_config.json model_id mismatches export_report.json.")
    if model_cfg.get("architecture_hash") != report.architecture_hash:
        raise UVMExportError("model_config.json architecture_hash mismatches export_report.json.")
    if model_cfg.get("output_schema_hash") != report.output_schema_hash:
        raise UVMExportError("model_config.json output_schema_hash mismatches export_report.json.")
    if "onnx" in report.formats and (
        report.onnx_parity is None or not report.onnx_parity.passed
    ):
        raise UVMExportError(
            "Deployment bundle declares 'onnx' format without a passing onnx_parity report."
        )

    return report


def load_deployment_bundle_metadata(bundle_dir: str | Path) -> dict[str, Any]:
    """Validate a deployment bundle and return its parsed metadata JSON payloads."""
    report = validate_deployment_bundle(bundle_dir)
    assert report.bundle_dir is not None
    root = report.bundle_dir
    out: dict[str, Any] = {
        "export_report": report,
        "model_config": _read_bundle_json(root, "model_config.json"),
        "architecture_config": _read_bundle_json(root, "architecture_config.json"),
        "output_schema": _read_bundle_json(root, "output_schema.json"),
        "preprocessing_config": _read_bundle_json(root, "preprocessing_config.json"),
        "labels": _read_bundle_json(root, "labels.json"),
    }
    if (root / "training_metadata.json").is_file():
        out["training_metadata"] = _read_bundle_json(root, "training_metadata.json")
    if (root / "evaluation_metrics.json").is_file():
        out["evaluation_metrics"] = _read_bundle_json(root, "evaluation_metrics.json")
    return out


__all__ = [
    "export_deployment_bundle",
    "load_deployment_bundle_metadata",
    "render_inference_markdown",
    "validate_deployment_bundle",
]
