"""Unit tests for IMI-2b workspace identity, creation, loading, and validation."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from uvm.core import (
    ClassVocabulary,
    DatasetReference,
    ModelSpec,
    OutputSchema,
    PreprocessingSpec,
    TrainingSpec,
    UVMConfigError,
)
from uvm.instances.identity import (
    WorkspaceIdentity,
    resolve_workspace_identity,
    validate_workspace_id,
)
from uvm.instances.workspace import (
    RESERVED_WORKSPACE_SUBDIRS,
    UVMWorkspaceCompatibilityError,
    UVMWorkspaceExistsError,
    UVMWorkspaceNotFoundError,
    UVMWorkspaceValidationError,
    create_workspace,
    open_workspace,
    validate_workspace,
)


def _full_spec(*, with_vocab: bool = True, with_aux: bool = True) -> ModelSpec:
    vocab = ClassVocabulary(("cat", "dog")) if with_vocab else None
    schema = OutputSchema(
        task_type="classification" if with_vocab else "regression",
        output_kind="categorical" if with_vocab else "scalar_regression",
        fields=("logits",) if with_vocab else ("score",),
        vocabulary=vocab,
        schema_version=1,
    )
    return ModelSpec(
        architecture_name="uvm_mnist_cnn",
        architecture_config={"num_classes": 2 if with_vocab else 1, "channels": 8},
        output_schema=schema,
        preprocessing_spec=PreprocessingSpec(name="norm") if with_aux else None,
        training_spec=(
            TrainingSpec(optimizer_name="adam", learning_rate=1e-3, batch_size=8, epochs=2)
            if with_aux
            else None
        ),
        dataset_reference=DatasetReference(dataset_name="mnist") if with_aux else None,
        metadata={"model_name": "exp_alpha", "model_version": "0.1.0"},
    )


@pytest.mark.unit
def test_workspace_identity_validation_and_resolution() -> None:
    assert validate_workspace_id("uvm_cls_01-a") == "uvm_cls_01-a"
    for bad in ("", "ab", "HasUpper", "../escape", "a/b", ".hidden", "con", "nul", "bad id"):
        with pytest.raises(UVMConfigError):
            validate_workspace_id(bad)

    spec = _full_spec()
    id1 = resolve_workspace_identity(spec)
    id2 = resolve_workspace_identity(spec)
    assert id1.model_id != id2.model_id
    assert id1.model_name == "exp_alpha"
    assert id1.model_version == "0.1.0"
    assert isinstance(id1, WorkspaceIdentity)

    # Integer model_version normalizes cleanly without mutating original spec.metadata.
    schema = spec.output_schema
    spec_int_ver = ModelSpec(
        architecture_name="uvm_mnist_cnn",
        architecture_config={"num_classes": 2, "channels": 8},
        output_schema=schema,
        metadata={"model_name": "alpha", "model_version": 2},
    )
    id_int = resolve_workspace_identity(spec_int_ver)
    assert id_int.model_name == "alpha"
    assert id_int.model_version == "2"
    assert spec_int_ver.metadata["model_version"] == 2

    # Missing optional metadata yields None.
    spec_plain = ModelSpec(
        architecture_name="uvm_mnist_cnn",
        architecture_config={"num_classes": 2, "channels": 8},
        output_schema=schema,
    )
    id_plain = resolve_workspace_identity(spec_plain)
    assert id_plain.model_name is None
    assert id_plain.model_version is None

    # Invalid model_name / model_version metadata fail loudly.
    for bad_meta in (
        {"model_name": 123},
        {"model_name": "   "},
        {"model_version": True},
        {"model_version": 1.5},
        {"model_version": ["1.0"]},
    ):
        bad_spec = ModelSpec(
            architecture_name="uvm_mnist_cnn",
            architecture_config={"num_classes": 2, "channels": 8},
            output_schema=schema,
            metadata=bad_meta,
        )
        with pytest.raises(UVMConfigError):
            resolve_workspace_identity(bad_spec)


@pytest.mark.unit
def test_workspace_create_open_and_sidecar_isolation(tmp_path: Path) -> None:
    spec_full = _full_spec(with_vocab=True, with_aux=True)
    ws = create_workspace(tmp_path, spec_full, model_id="ws_full_01")
    assert ws.root == tmp_path / "ws_full_01"
    for sub in RESERVED_WORKSPACE_SUBDIRS:
        assert (ws.root / sub).is_dir()
    assert set(ws.validation_report.expected_spec_files) == {
        "model_spec.json",
        "output_schema.json",
        "labels.json",
        "dataset_ref.json",
        "preprocessing_spec.json",
        "training_config.json",
    }

    reopened = open_workspace(
        ws.root,
        expected_spec=spec_full,
        expected_schema=spec_full.output_schema,
    )
    assert reopened.model_id == "ws_full_01"
    assert reopened.manifest.manifest_hash == ws.manifest.manifest_hash
    assert reopened.validation_report.unexpected_entries == ()

    # Same spec -> different workspace gets independent directory & identical immutability.
    ws_other = create_workspace(tmp_path, spec_full, model_id="ws_full_02")
    assert ws_other.root != ws.root
    assert (ws.root / "specs" / "labels.json").exists()

    # Duplicate explicit ID fails cleanly without disturbing original workspace.
    with pytest.raises(UVMWorkspaceExistsError):
        create_workspace(tmp_path, spec_full, model_id="ws_full_01")
    assert open_workspace(ws.root).manifest.manifest_hash == ws.manifest.manifest_hash

    # Minimal spec without optional sidecars writes only required spec files.
    spec_min = _full_spec(with_vocab=False, with_aux=False)
    ws_min = create_workspace(tmp_path, spec_min, model_id="ws_min_01")
    assert set(ws_min.validation_report.expected_spec_files) == {
        "model_spec.json",
        "output_schema.json",
    }


@pytest.mark.unit
def test_workspace_load_validation_compatibility_and_safe_failure(tmp_path: Path) -> None:
    with pytest.raises(UVMWorkspaceNotFoundError):
        open_workspace(tmp_path / "does_not_exist")

    spec = _full_spec(with_vocab=True, with_aux=True)
    ws = create_workspace(tmp_path, spec, model_id="ws_val_01")

    # Incompatible schema / spec checks raise UVMWorkspaceCompatibilityError without editing disk.
    other_spec = _full_spec(with_vocab=False, with_aux=False)
    with pytest.raises(UVMWorkspaceCompatibilityError) as exc_compat:
        open_workspace(ws.root, expected_spec=other_spec)
    assert "spec_hash" in exc_compat.value.mismatched_fields

    # Unexpected runtime-like note at root is reported cleanly (non-strict) without deletion,
    # and rejected only under strict_layout=True.
    note = ws.root / "user_notes.txt"
    note.write_text("do not delete me", encoding="utf-8")
    (ws.checkpoints_dir / "future_artifact.txt").write_text("allowed", encoding="utf-8")
    non_strict_report = validate_workspace(ws.root, strict_layout=False)
    assert note in non_strict_report.unexpected_entries
    assert note.exists()
    with pytest.raises(UVMWorkspaceValidationError) as exc_strict:
        validate_workspace(ws.root, strict_layout=True)
    assert exc_strict.value.reason == "unexpected_entries"
    assert note.exists()
    note.unlink()

    # Unsupported manifest_version fails loudly without modifying workspace_manifest.json.
    manifest_file = ws.root / "workspace_manifest.json"
    orig_manifest_bytes = manifest_file.read_bytes()
    raw_manifest = json.loads(orig_manifest_bytes.decode("utf-8"))
    raw_manifest["manifest_version"] = 99
    manifest_file.write_text(json.dumps(raw_manifest), encoding="utf-8")
    with pytest.raises(UVMWorkspaceValidationError) as exc_corrupt:
        open_workspace(ws.root)
    assert exc_corrupt.value.reason == "corrupt_manifest"
    manifest_file.write_bytes(orig_manifest_bytes)

    # Corrupt sidecar spec fails without auto-repair.
    labels_file = ws.root / "specs" / "labels.json"
    orig_labels = labels_file.read_bytes()
    labels_file.write_text('{"corrupt": true}', encoding="utf-8")
    with pytest.raises(UVMWorkspaceValidationError) as exc_sidecar:
        open_workspace(ws.root)
    assert exc_sidecar.value.reason == "corrupt_spec_sidecar"
    labels_file.write_bytes(orig_labels)

    # Missing conditional file fails without auto-repair.
    labels_file.unlink()
    with pytest.raises(UVMWorkspaceValidationError) as exc_missing:
        open_workspace(ws.root)
    assert exc_missing.value.reason == "missing_spec_file"
    labels_file.write_bytes(orig_labels)

    # Renamed directory triggers model_id_dir_mismatch.
    moved = tmp_path / "ws_wrong_name"
    os.rename(ws.root, moved)
    with pytest.raises(UVMWorkspaceValidationError) as exc_mismatch:
        open_workspace(moved)
    assert exc_mismatch.value.reason == "model_id_dir_mismatch"
    assert exc_mismatch.value.detected_model_id == "ws_val_01"


@pytest.mark.unit
def test_workspace_rejects_hash_mismatched_sidecar_and_symlink_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _full_spec(with_vocab=True, with_aux=False)
    ws = create_workspace(tmp_path, spec, model_id="ws_hash_sym")

    # Valid-JSON OutputSchema belonging to another task triggers schema_hash_mismatch.
    other_schema = OutputSchema(
        task_type="regression",
        output_kind="scalar_regression",
        fields=("score",),
    )
    schema_file = ws.root / "specs" / "output_schema.json"
    orig_schema_bytes = schema_file.read_bytes()
    schema_file.write_text(json.dumps(other_schema.to_dict()), encoding="utf-8")
    with pytest.raises(UVMWorkspaceValidationError) as exc_hash:
        open_workspace(ws.root)
    assert exc_hash.value.reason == "schema_hash_mismatch"
    schema_file.write_bytes(orig_schema_bytes)

    # Managed symlink checks reject both symlinked workspace root and symlinked sidecar.
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == ws.root)
    with pytest.raises(UVMWorkspaceValidationError) as exc_sym_root:
        open_workspace(ws.root)
    assert exc_sym_root.value.reason == "symlink_workspace"

    labels_file = ws.root / "specs" / "labels.json"
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == labels_file)
    with pytest.raises(UVMWorkspaceValidationError) as exc_sym_sidecar:
        open_workspace(ws.root)
    assert exc_sym_sidecar.value.reason == "symlink_managed_entry"
