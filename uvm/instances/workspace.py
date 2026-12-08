"""Independent persistent workspace creation, loading, and validation (IMI-2b).

Purpose:
    Establish persistent, isolated per-model directories under ``models_root``,
    publishing immutable ``WorkspaceManifest`` and materialized ``specs/*.json``
    contracts atomically via lock-before-mkdir staging and no-overwrite promotion.

Public Interfaces:
    - ``UVMWorkspaceNotFoundError``
    - ``UVMWorkspaceExistsError``
    - ``UVMWorkspaceValidationError``
    - ``UVMWorkspaceCompatibilityError``
    - ``WorkspaceValidationReport``
    - ``Workspace``
    - ``create_workspace``
    - ``open_workspace``
    - ``validate_workspace``

Dependencies:
    ``uvm.core.*``, ``uvm.instances._fs``, ``identity``, ``locks``, ``manifests``.
    Independent of ``WorkspaceRegistry`` and never implements future lifecycle
    execution (checkpoints/compaction/evaluation/training).

Error Conditions:
    Raises typed workspace errors on invalid layout, missing/corrupt manifests or
    sidecar specs, symlinked managed paths, or schema/spec incompatibilities without
    ever mutating or auto-repairing invalid workspaces.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from uvm.core.exceptions import UVMCheckpointError, UVMConfigError
from uvm.core.schema import ClassVocabulary, OutputSchema
from uvm.core.specs import (
    BindingHashes,
    DatasetReference,
    ModelSpec,
    PreprocessingSpec,
    TrainingSpec,
)
from uvm.instances._fs import atomic_rename_dir_no_overwrite, read_json_file, write_atomic_json
from uvm.instances.identity import WorkspaceIdentity, resolve_workspace_identity
from uvm.instances.locks import acquire_staging_lease
from uvm.instances.manifests import (
    EvaluationRetentionPolicy,
    RetentionPolicy,
    WorkspaceManifest,
)

RESERVED_WORKSPACE_SUBDIRS: tuple[str, ...] = (
    "specs",
    "checkpoints",
    "evaluations",
    "logs",
    "pins",
)
_ALLOWED_ROOT_ENTRIES: frozenset[str] = frozenset(
    {
        "workspace_manifest.json",
        *RESERVED_WORKSPACE_SUBDIRS,
        ".admission_recover.lock",
        ".instance.lock",
        ".generations.lock",
        ".dir_promote.lock",
    }
)


class UVMWorkspaceNotFoundError(UVMCheckpointError):
    """Raised when a target workspace directory does not exist."""


class UVMWorkspaceExistsError(UVMCheckpointError):
    """Raised when creating a workspace whose ``model_id`` already exists cleanly."""

    def __init__(self, message: str, *, model_id: str, workspace_path: Path) -> None:
        super().__init__(message)
        self.model_id = model_id
        self.workspace_path = workspace_path


class UVMWorkspaceValidationError(UVMCheckpointError):
    """Raised when an existing workspace fails integrity, layout, or manifest validation."""

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        workspace_path: Path,
        detected_model_id: str | None = None,
        details: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.workspace_path = workspace_path
        self.detected_model_id = detected_model_id
        self.details = details


class UVMWorkspaceCompatibilityError(UVMConfigError):
    """Raised when a workspace's schema, spec, or bindings mismatch expectations."""

    def __init__(self, message: str, *, mismatched_fields: tuple[str, ...]) -> None:
        super().__init__(message)
        self.mismatched_fields = mismatched_fields


@dataclass(frozen=True)
class WorkspaceValidationReport:
    """Result of validating an on-disk workspace without modifying its contents."""

    model_id: str
    workspace_path: Path
    manifest_hash: str
    unexpected_entries: tuple[Path, ...]
    expected_spec_files: tuple[str, ...]


class Workspace:
    """Validated, read-safe handle to an independent on-disk UVM workspace."""

    def __init__(
        self,
        *,
        root: Path,
        identity: WorkspaceIdentity,
        manifest: WorkspaceManifest,
        validation_report: WorkspaceValidationReport,
        durability_confirmed: bool | None = None,
    ) -> None:
        self._root = root
        self._identity = identity
        self._manifest = manifest
        self._validation_report = validation_report
        self._durability_confirmed = durability_confirmed

    @property
    def root(self) -> Path:
        return self._root

    @property
    def model_id(self) -> str:
        return self._identity.model_id

    @property
    def identity(self) -> WorkspaceIdentity:
        return self._identity

    @property
    def manifest(self) -> WorkspaceManifest:
        return self._manifest

    @property
    def model_spec(self) -> ModelSpec:
        return self._manifest.model_spec

    @property
    def binding_hashes(self) -> BindingHashes:
        return self._manifest.binding_hashes

    @property
    def validation_report(self) -> WorkspaceValidationReport:
        return self._validation_report

    @property
    def durability_confirmed(self) -> bool | None:
        return self._durability_confirmed

    @property
    def specs_dir(self) -> Path:
        return self._root / "specs"

    @property
    def checkpoints_dir(self) -> Path:
        return self._root / "checkpoints"

    @property
    def evaluations_dir(self) -> Path:
        return self._root / "evaluations"

    @property
    def logs_dir(self) -> Path:
        return self._root / "logs"

    @property
    def pins_dir(self) -> Path:
        return self._root / "pins"

    def validate(self, *, strict_layout: bool = False) -> WorkspaceValidationReport:
        """Re-validate on-disk layout and manifests cleanly without mutating files."""
        return validate_workspace(self._root, strict_layout=strict_layout)

    def check_compatible(
        self,
        *,
        expected_spec: ModelSpec | None = None,
        expected_schema: OutputSchema | None = None,
        expected_binding_hashes: BindingHashes | None = None,
    ) -> None:
        """Verify workspace spec, output schema, and bindings match caller expectations."""
        mismatches: list[str] = []
        if expected_binding_hashes is not None:
            if not isinstance(expected_binding_hashes, BindingHashes):
                raise UVMConfigError(
                    "expected_binding_hashes must be BindingHashes or None, "
                    f"got {type(expected_binding_hashes).__name__}."
                )
            mismatches.extend(self.binding_hashes.mismatched_fields(expected_binding_hashes))
        if expected_spec is not None:
            if not isinstance(expected_spec, ModelSpec):
                raise UVMConfigError(
                    f"expected_spec must be ModelSpec or None, got {type(expected_spec).__name__}."
                )
            if expected_spec.spec_hash != self.model_spec.spec_hash:
                mismatches.append("spec_hash")
        if expected_schema is not None:
            if not isinstance(expected_schema, OutputSchema):
                raise UVMConfigError(
                    "expected_schema must be OutputSchema or None, "
                    f"got {type(expected_schema).__name__}."
                )
            if expected_schema.schema_hash != self.model_spec.output_schema.schema_hash:
                mismatches.append("schema_hash")
        if mismatches:
            unique = tuple(dict.fromkeys(mismatches))
            raise UVMWorkspaceCompatibilityError(
                f"Workspace {self.model_id!r} failed compatibility check on fields: "
                f"{list(unique)!r}.",
                mismatched_fields=unique,
            )


def _expected_spec_filenames(spec: ModelSpec) -> tuple[str, ...]:
    names = ["model_spec.json", "output_schema.json"]
    if spec.output_schema.vocabulary is not None:
        names.append("labels.json")
    if spec.dataset_reference is not None:
        names.append("dataset_ref.json")
    if spec.preprocessing_spec is not None:
        names.append("preprocessing_spec.json")
    if spec.training_spec is not None:
        names.append("training_config.json")
    return tuple(names)


def _reject_symlink_path(path: Path, *, ws_dir: Path, label: str, mid: str | None = None) -> None:
    if path.is_symlink():
        raise UVMWorkspaceValidationError(
            f"Managed workspace path cannot be a symlink ({label}): {path}",
            reason="symlink_managed_entry",
            workspace_path=ws_dir,
            detected_model_id=mid,
            details=(str(path),),
        )


def _write_staged_workspace_contents(staging_dir: Path, manifest: WorkspaceManifest) -> None:
    for subdir in RESERVED_WORKSPACE_SUBDIRS:
        (staging_dir / subdir).mkdir(parents=False, exist_ok=False)

    specs_dir = staging_dir / "specs"
    spec = manifest.model_spec
    write_atomic_json(specs_dir / "model_spec.json", spec.to_dict(), prefix="spec")
    write_atomic_json(specs_dir / "output_schema.json", spec.output_schema.to_dict(), prefix="sch")
    if spec.output_schema.vocabulary is not None:
        write_atomic_json(
            specs_dir / "labels.json", spec.output_schema.vocabulary.to_dict(), prefix="labels"
        )
    if spec.dataset_reference is not None:
        write_atomic_json(
            specs_dir / "dataset_ref.json", spec.dataset_reference.to_dict(), prefix="dref"
        )
    if spec.preprocessing_spec is not None:
        write_atomic_json(
            specs_dir / "preprocessing_spec.json",
            spec.preprocessing_spec.to_dict(),
            prefix="prep",
        )
    if spec.training_spec is not None:
        write_atomic_json(
            specs_dir / "training_config.json", spec.training_spec.to_dict(), prefix="train"
        )
    manifest.write(staging_dir / "workspace_manifest.json")


def _validate_sidecars(
    ws_dir: Path,
    manifest: WorkspaceManifest,
) -> tuple[str, ...]:
    specs_dir = ws_dir / "specs"
    _reject_symlink_path(specs_dir, ws_dir=ws_dir, label="specs", mid=manifest.model_id)
    if not specs_dir.is_dir():
        raise UVMWorkspaceValidationError(
            f"Workspace {ws_dir} missing required specs/ directory.",
            reason="missing_reserved_dir",
            workspace_path=ws_dir,
            detected_model_id=manifest.model_id,
            details=("specs",),
        )

    spec = manifest.model_spec
    expected = _expected_spec_filenames(spec)
    for fname in expected:
        fpath = specs_dir / fname
        _reject_symlink_path(fpath, ws_dir=ws_dir, label=f"specs/{fname}", mid=manifest.model_id)
        if not fpath.is_file():
            raise UVMWorkspaceValidationError(
                f"Workspace {ws_dir} missing required spec file specs/{fname}.",
                reason="missing_spec_file",
                workspace_path=ws_dir,
                detected_model_id=manifest.model_id,
                details=(f"specs/{fname}",),
            )

    try:
        loaded_spec = ModelSpec.from_dict(
            read_json_file(specs_dir / "model_spec.json", label="specs/model_spec.json")
        )
        if loaded_spec.spec_hash != spec.spec_hash:
            raise UVMWorkspaceValidationError(
                f"specs/model_spec.json hash {loaded_spec.spec_hash!r} does not match manifest "
                f"{spec.spec_hash!r}.",
                reason="spec_hash_mismatch",
                workspace_path=ws_dir,
                detected_model_id=manifest.model_id,
            )

        loaded_schema = OutputSchema.from_dict(
            read_json_file(specs_dir / "output_schema.json", label="specs/output_schema.json")
        )
        if loaded_schema.schema_hash != manifest.binding_hashes.schema_hash:
            raise UVMWorkspaceValidationError(
                f"specs/output_schema.json hash {loaded_schema.schema_hash!r} does not match "
                f"manifest {manifest.binding_hashes.schema_hash!r}.",
                reason="schema_hash_mismatch",
                workspace_path=ws_dir,
                detected_model_id=manifest.model_id,
            )

        if spec.output_schema.vocabulary is not None:
            loaded_vocab = ClassVocabulary.from_dict(
                read_json_file(specs_dir / "labels.json", label="specs/labels.json")
            )
            if loaded_vocab.vocabulary_hash != spec.output_schema.vocabulary.vocabulary_hash:
                raise UVMWorkspaceValidationError(
                    "specs/labels.json vocabulary_hash mismatch.",
                    reason="labels_hash_mismatch",
                    workspace_path=ws_dir,
                    detected_model_id=manifest.model_id,
                )

        if spec.dataset_reference is not None:
            loaded_ds = DatasetReference.from_dict(
                read_json_file(specs_dir / "dataset_ref.json", label="specs/dataset_ref.json")
            )
            if loaded_ds.spec_hash != spec.dataset_reference.spec_hash:
                raise UVMWorkspaceValidationError(
                    "specs/dataset_ref.json spec_hash mismatch.",
                    reason="dataset_ref_hash_mismatch",
                    workspace_path=ws_dir,
                    detected_model_id=manifest.model_id,
                )

        if spec.preprocessing_spec is not None:
            loaded_prep = PreprocessingSpec.from_dict(
                read_json_file(
                    specs_dir / "preprocessing_spec.json", label="specs/preprocessing_spec.json"
                )
            )
            if loaded_prep.spec_hash != spec.preprocessing_spec.spec_hash:
                raise UVMWorkspaceValidationError(
                    "specs/preprocessing_spec.json spec_hash mismatch.",
                    reason="preprocessing_hash_mismatch",
                    workspace_path=ws_dir,
                    detected_model_id=manifest.model_id,
                )

        if spec.training_spec is not None:
            loaded_trn = TrainingSpec.from_dict(
                read_json_file(
                    specs_dir / "training_config.json",
                    label="specs/training_config.json",
                )
            )
            if loaded_trn.spec_hash != spec.training_spec.spec_hash:
                raise UVMWorkspaceValidationError(
                    "specs/training_config.json spec_hash mismatch.",
                    reason="training_spec_hash_mismatch",
                    workspace_path=ws_dir,
                    detected_model_id=manifest.model_id,
                )
    except UVMWorkspaceValidationError:
        raise
    except (UVMCheckpointError, UVMConfigError) as exc:
        raise UVMWorkspaceValidationError(
            f"Corrupt spec sidecar in workspace {ws_dir}: {exc}",
            reason="corrupt_spec_sidecar",
            workspace_path=ws_dir,
            detected_model_id=manifest.model_id,
        ) from exc

    return expected


def _load_validated_workspace(
    ws_dir: Path,
    *,
    expected_dir_name: str | None = None,
    strict_layout: bool = False,
) -> tuple[WorkspaceManifest, WorkspaceValidationReport]:
    if ws_dir.is_symlink():
        raise UVMWorkspaceValidationError(
            f"Workspace directory cannot be a symlink: {ws_dir}",
            reason="symlink_workspace",
            workspace_path=ws_dir,
        )
    if not ws_dir.exists():
        raise UVMWorkspaceNotFoundError(f"Workspace directory does not exist: {ws_dir}")
    if not ws_dir.is_dir():
        raise UVMWorkspaceValidationError(
            f"Workspace path is not a directory: {ws_dir}",
            reason="not_a_directory",
            workspace_path=ws_dir,
        )

    manifest_path = ws_dir / "workspace_manifest.json"
    _reject_symlink_path(manifest_path, ws_dir=ws_dir, label="workspace_manifest.json")
    if not manifest_path.is_file():
        raise UVMWorkspaceValidationError(
            f"Workspace {ws_dir} missing required workspace_manifest.json.",
            reason="missing_manifest",
            workspace_path=ws_dir,
        )

    try:
        manifest = WorkspaceManifest.read(manifest_path)
    except (UVMCheckpointError, UVMConfigError) as exc:
        raise UVMWorkspaceValidationError(
            f"Corrupt or unsupported workspace_manifest.json at {ws_dir}: {exc}",
            reason="corrupt_manifest",
            workspace_path=ws_dir,
        ) from exc

    target_name = (
        (ws_dir.resolve().name if ws_dir.name in ("", ".") else ws_dir.name)
        if expected_dir_name is None
        else expected_dir_name
    )
    if manifest.model_id != target_name:
        raise UVMWorkspaceValidationError(
            f"Workspace directory name {target_name!r} does not match manifest model_id "
            f"{manifest.model_id!r}.",
            reason="model_id_dir_mismatch",
            workspace_path=ws_dir,
            detected_model_id=manifest.model_id,
        )

    for subdir in RESERVED_WORKSPACE_SUBDIRS:
        subpath = ws_dir / subdir
        _reject_symlink_path(subpath, ws_dir=ws_dir, label=subdir, mid=manifest.model_id)
        if not subpath.is_dir():
            raise UVMWorkspaceValidationError(
                f"Workspace {ws_dir} missing reserved directory {subdir}/.",
                reason="missing_reserved_dir",
                workspace_path=ws_dir,
                detected_model_id=manifest.model_id,
                details=(subdir,),
            )

    expected_specs = _validate_sidecars(ws_dir, manifest)

    # Collect unexpected root and specs/ entries conservatively without deleting/altering them.
    unexpected: list[Path] = []
    for entry in sorted(ws_dir.iterdir(), key=lambda p: p.name):
        if entry.name not in _ALLOWED_ROOT_ENTRIES:
            unexpected.append(entry)
    expected_spec_set = set(expected_specs)
    for spec_entry in sorted((ws_dir / "specs").iterdir(), key=lambda p: p.name):
        if spec_entry.name not in expected_spec_set:
            unexpected.append(spec_entry)

    if strict_layout and unexpected:
        raise UVMWorkspaceValidationError(
            f"Workspace {ws_dir} contains unexpected entries under strict_layout=True: "
            f"{[p.name for p in unexpected]!r}.",
            reason="unexpected_entries",
            workspace_path=ws_dir,
            detected_model_id=manifest.model_id,
            details=tuple(str(p) for p in unexpected),
        )

    report = WorkspaceValidationReport(
        model_id=manifest.model_id,
        workspace_path=ws_dir,
        manifest_hash=manifest.manifest_hash,
        unexpected_entries=tuple(unexpected),
        expected_spec_files=expected_specs,
    )
    return manifest, report


def validate_workspace(
    ws_dir: str | Path,
    *,
    strict_layout: bool = False,
) -> WorkspaceValidationReport:
    """Validate an existing on-disk workspace without modifying its files."""
    path = Path(ws_dir)
    _, report = _load_validated_workspace(path, strict_layout=strict_layout)
    return report


def open_workspace(
    ws_dir: str | Path,
    *,
    expected_model_id: str | None = None,
    expected_spec: ModelSpec | None = None,
    expected_schema: OutputSchema | None = None,
    expected_binding_hashes: BindingHashes | None = None,
    strict_layout: bool = False,
) -> Workspace:
    """Load and validate an existing workspace, failing safely without edits on error."""
    path = Path(ws_dir)
    manifest, report = _load_validated_workspace(path, strict_layout=strict_layout)
    if expected_model_id is not None and manifest.model_id != expected_model_id:
        raise UVMWorkspaceValidationError(
            f"Workspace model_id mismatch: expected {expected_model_id!r}, "
            f"got {manifest.model_id!r}.",
            reason="unexpected_model_id",
            workspace_path=path,
            detected_model_id=manifest.model_id,
        )
    identity = resolve_workspace_identity(manifest.model_spec, model_id=manifest.model_id)
    ws = Workspace(
        root=path,
        identity=identity,
        manifest=manifest,
        validation_report=report,
    )
    ws.check_compatible(
        expected_spec=expected_spec,
        expected_schema=expected_schema,
        expected_binding_hashes=expected_binding_hashes,
    )
    return ws


def create_workspace(
    models_root: str | Path,
    spec: ModelSpec,
    *,
    model_id: str | None = None,
    best_metric_name: str = "val_loss",
    best_metric_mode: Literal["min", "max"] = "min",
    retention_policy: RetentionPolicy | None = None,
    evaluation_retention_policy: EvaluationRetentionPolicy | None = None,
) -> Workspace:
    """Atomically stage, self-validate, and publish an independent workspace directory."""
    root = Path(models_root)
    identity = resolve_workspace_identity(spec, model_id=model_id)
    mid = identity.model_id
    manifest = WorkspaceManifest(
        model_id=mid,
        model_spec=spec,
        binding_hashes=spec.to_binding_hashes(),
        created_at_utc=datetime.now(UTC).isoformat(),
        best_metric_name=best_metric_name,
        best_metric_mode=best_metric_mode,
        retention_policy=RetentionPolicy() if retention_policy is None else retention_policy,
        evaluation_retention_policy=(
            EvaluationRetentionPolicy()
            if evaluation_retention_policy is None
            else evaluation_retention_policy
        ),
    )

    final_dir = root / mid
    if final_dir.exists() or final_dir.is_symlink():
        raise UVMWorkspaceExistsError(
            f"Workspace already exists for model_id {mid!r} at {final_dir}.",
            model_id=mid,
            workspace_path=final_dir,
        )

    root.mkdir(parents=True, exist_ok=True)
    if final_dir.resolve().parent != root.resolve():
        raise UVMConfigError(f"Resolved workspace path {final_dir} escapes models_root {root}.")

    lease = acquire_staging_lease(root, model_id=mid)
    dir_flushed: bool = False
    try:
        _write_staged_workspace_contents(lease.staging_dir, manifest)
        _, report = _load_validated_workspace(
            lease.staging_dir,
            expected_dir_name=mid,
            strict_layout=True,
        )
        try:
            dir_flushed = atomic_rename_dir_no_overwrite(lease.staging_dir, final_dir)
        except UVMCheckpointError as exc:
            if final_dir.exists() or final_dir.is_symlink():
                raise UVMWorkspaceExistsError(
                    f"Concurrent workspace creation already published {mid!r} at {final_dir}.",
                    model_id=mid,
                    workspace_path=final_dir,
                ) from exc
            raise
    finally:
        if lease.staging_dir.exists():
            shutil.rmtree(lease.staging_dir, ignore_errors=True)
        lease.release()

    final_report = WorkspaceValidationReport(
        model_id=report.model_id,
        workspace_path=final_dir,
        manifest_hash=report.manifest_hash,
        unexpected_entries=report.unexpected_entries,
        expected_spec_files=report.expected_spec_files,
    )
    return Workspace(
        root=final_dir,
        identity=identity,
        manifest=manifest,
        validation_report=final_report,
        durability_confirmed=dir_flushed,
    )
