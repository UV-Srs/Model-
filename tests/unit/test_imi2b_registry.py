"""Unit tests for IMI-2b derived WorkspaceRegistry, reconciliation, and fault safety."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from uvm.core import ClassVocabulary, ModelSpec, OutputSchema
from uvm.instances import (
    UVMWorkspaceExistsError,
    UVMWorkspaceNotFoundError,
    UVMWorkspaceRegistrationError,
    UVMWorkspaceValidationError,
    WorkspaceRegistry,
    create_workspace,
)


def _spec(task: str = "classification", hidden: int = 8) -> ModelSpec:
    vocab = ClassVocabulary(("a", "b")) if task == "classification" else None
    schema = OutputSchema(
        task_type=task,
        output_kind="categorical" if task == "classification" else "scalar_regression",
        fields=("logits",) if task == "classification" else ("score",),
        vocabulary=vocab,
    )
    return ModelSpec(
        architecture_name="uvm_mnist_cnn",
        architecture_config={"hidden": hidden},
        output_schema=schema,
        metadata={"model_name": f"name_{hidden}", "model_version": "1.0"},
    )


@pytest.mark.unit
def test_registry_create_lookup_list_and_stale_index_never_overrides(tmp_path: Path) -> None:
    reg = WorkspaceRegistry(tmp_path)
    ws = reg.create_and_register(_spec(), model_id="ws_reg_01")
    assert (tmp_path / ".uvm_registry.json").is_file()

    entries = reg.list_entries()
    assert len(entries) == 1
    assert entries[0].model_id == "ws_reg_01"
    assert entries[0].model_name == "name_8"
    assert entries[0].model_version == "1.0"

    # Corrupt/stale registry entry spec_hash on disk cannot fool reg.get() or expected_spec check.
    raw_idx = json.loads((tmp_path / ".uvm_registry.json").read_text(encoding="utf-8"))
    raw_idx["entries"]["ws_reg_01"]["spec_hash"] = "0" * 64
    (tmp_path / ".uvm_registry.json").write_text(json.dumps(raw_idx), encoding="utf-8")

    # Even if index hash is broken, list_entries/get reconciles from authoritative manifest.
    loaded = reg.get("ws_reg_01", expected_spec=_spec())
    assert loaded.manifest.manifest_hash == ws.manifest.manifest_hash

    with pytest.raises(UVMWorkspaceNotFoundError):
        reg.get("missing_ws_01")


@pytest.mark.unit
def test_registry_reconciliation_all_invalid_conflict_and_missing_cases(tmp_path: Path) -> None:
    reg = WorkspaceRegistry(tmp_path)
    ws_valid = reg.create_and_register(_spec(hidden=8), model_id="ws_valid")
    _ = reg.create_and_register(_spec(hidden=16), model_id="ws_deleted")
    ws_to_corrupt = reg.create_and_register(_spec(hidden=32), model_id="ws_corrupt")
    ws_to_drop_manifest = reg.create_and_register(_spec(hidden=64), model_id="ws_nomani")

    # Case 1: unindexed valid workspace created directly via create_workspace.
    create_workspace(tmp_path, _spec(hidden=24), model_id="ws_unregistered")

    # Case 2: deleted workspace -> should appear in removed_missing.
    shutil.rmtree(tmp_path / "ws_deleted")

    # Case 3: corrupt manifest (exists on disk -> MUST appear in invalid_workspaces, NOT missing!).
    corrupt_path = ws_to_corrupt.root / "workspace_manifest.json"
    corrupt_before = "{broken-json"
    corrupt_path.write_text(corrupt_before, encoding="utf-8")

    # Case 4: missing manifest (exists on disk -> MUST appear in invalid_workspaces, NOT missing!).
    (ws_to_drop_manifest.root / "workspace_manifest.json").unlink()

    # Case 5: missing-manifest legacy/empty directory & stray staging dirs ignored appropriately.
    empty_invalid = tmp_path / "legacy_empty_dir"
    empty_invalid.mkdir()
    staging_wip = tmp_path / ".tmp_ws_ignored_123"
    staging_wip.mkdir()

    # Case 6: copied/renamed directory with mismatched manifest model_id claiming ws_valid's ID.
    aliased_copy = tmp_path / "ws_valid_copy"
    shutil.copytree(ws_valid.root, aliased_copy)

    # Case 7: symlink pointing to ws_valid (must NEVER be followed or indexed).
    symlink_dir = tmp_path / "ws_symlink_alias"
    symlink_supported = True
    try:
        os.symlink(ws_valid.root, symlink_dir, target_is_directory=True)
    except OSError:
        symlink_supported = False

    report = reg.rebuild()
    assert report.added == ("ws_unregistered",)
    assert report.removed_missing == ("ws_deleted",)

    invalid_by_name = {item.dir_name: item for item in report.invalid_workspaces}
    assert invalid_by_name["ws_corrupt"].reason == "corrupt_manifest"
    assert invalid_by_name["ws_nomani"].reason == "missing_manifest"
    assert invalid_by_name["legacy_empty_dir"].reason == "missing_manifest"
    assert invalid_by_name["ws_valid_copy"].reason == "model_id_dir_mismatch"
    assert invalid_by_name["ws_valid_copy"].detected_model_id == "ws_valid"
    if symlink_supported:
        assert invalid_by_name["ws_symlink_alias"].reason == "symlink_workspace"

    # Conflicting alias claiming ws_valid's ID is explicitly reported.
    conflict_ids = {c.model_id: c for c in report.conflicts}
    assert "ws_valid" in conflict_ids
    assert aliased_copy in conflict_ids["ws_valid"].paths

    # Verify corrupt & invalid directories were preserved completely untouched on disk.
    assert corrupt_path.read_text(encoding="utf-8") == corrupt_before
    assert ws_to_drop_manifest.root.exists()
    assert empty_invalid.exists()
    assert aliased_copy.exists()
    assert staging_wip.exists()

    # Subsequent get() on invalid workspace fails cleanly instead of claiming not-found.
    with pytest.raises(UVMWorkspaceValidationError):
        reg.get("ws_corrupt")


@pytest.mark.unit
def test_create_and_register_failure_preserves_published_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reg = WorkspaceRegistry(tmp_path)

    def _fail_register(_self: WorkspaceRegistry, _ws: object) -> object:
        raise OSError("simulated failure writing registry index")

    monkeypatch.setattr(WorkspaceRegistry, "_upsert_workspace_entry", _fail_register)
    with pytest.raises(UVMWorkspaceRegistrationError) as exc_info:
        reg.create_and_register(_spec(), model_id="ws_partial_reg")

    assert exc_info.value.workspace_published is True
    assert exc_info.value.registered is False
    assert exc_info.value.model_id == "ws_partial_reg"
    assert (tmp_path / "ws_partial_reg" / "workspace_manifest.json").is_file()

    # Duplicate creation still blocked on disk, and recovery via rebuild discovers it cleanly.
    monkeypatch.undo()
    with pytest.raises(UVMWorkspaceExistsError):
        reg.create_and_register(_spec(), model_id="ws_partial_reg")
    rep = reg.rebuild()
    assert rep.added == ("ws_partial_reg",)
    assert reg.get("ws_partial_reg").model_id == "ws_partial_reg"
