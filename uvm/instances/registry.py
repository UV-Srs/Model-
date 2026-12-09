"""Derived workspace discovery, indexing, and reconciliation registry (IMI-2b).

Purpose:
    Provide concurrent lookup, listing, registration, and deterministic
    reconciliation of independent model workspaces under ``<models_root>/``
    using a derived secondary JSON index (``.uvm_registry.json``).

Architectural Invariant:
    Individual workspace manifests (``<model_id>/workspace_manifest.json``) are
    always authoritative. The registry index is derived data and never moves,
    repairs, quarantines, overwrites, or deletes workspace directories.

Public Interfaces:
    - ``UVMRegistryError``
    - ``UVMWorkspaceRegistrationError``
    - ``RegistryEntry``
    - ``InvalidWorkspaceReport``
    - ``WorkspaceConflictReport``
    - ``RegistryReconcileReport``
    - ``WorkspaceRegistry``

Dependencies:
    ``uvm.core.*``, ``uvm.instances._fs``, ``identity``, ``locks``, ``manifests``,
    ``workspace``.

Error Conditions:
    Raises ``UVMRegistryError`` / ``UVMWorkspaceRegistrationError`` on corrupt
    index handling, unresolvable conflicts, or failed post-publish registration.
    Reports invalid workspaces non-destructively in ``RegistryReconcileReport``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from uvm.core.exceptions import UVMCheckpointError, UVMConfigError
from uvm.core.schema import (
    OutputSchema,
    canonical_json_sha256,
    validate_non_empty_str,
    validate_positive_int,
)
from uvm.core.specs import BindingHashes, ModelSpec
from uvm.instances._fs import read_json_file, write_atomic_json
from uvm.instances.identity import validate_workspace_id
from uvm.instances.locks import acquire_registry_lock
from uvm.instances.manifests import (
    EvaluationRetentionPolicy,
    RetentionPolicy,
)
from uvm.instances.workspace import (
    UVMWorkspaceNotFoundError,
    UVMWorkspaceValidationError,
    Workspace,
    create_workspace,
    open_workspace,
)


class UVMRegistryError(UVMCheckpointError):
    """Raised on registry index errors, conflicts, or lookup inconsistencies."""


class UVMWorkspaceRegistrationError(UVMRegistryError):
    """Raised when ``create_and_register`` fails to register an already-published workspace."""

    def __init__(
        self,
        message: str,
        *,
        model_id: str,
        workspace_path: Path,
        workspace_published: bool,
        registered: bool,
    ) -> None:
        super().__init__(message)
        self.model_id = model_id
        self.workspace_path = workspace_path
        self.workspace_published = workspace_published
        self.registered = registered


@dataclass(frozen=True)
class RegistryEntry:
    """Derived registry summary entry for one valid workspace."""

    model_id: str
    relpath: str
    task_type: str
    architecture_name: str
    spec_hash: str
    schema_hash: str
    manifest_hash: str
    created_at_utc: str
    model_name: str | None = None
    model_version: str | None = None

    def __post_init__(self) -> None:
        mid = validate_workspace_id(self.model_id, field_name="RegistryEntry.model_id")
        rel = validate_non_empty_str(self.relpath, "RegistryEntry.relpath")
        if rel != mid:
            raise UVMConfigError(
                f"RegistryEntry.relpath ({rel!r}) must match model_id ({mid!r})."
            )
        tt = validate_non_empty_str(self.task_type, "RegistryEntry.task_type")
        arch = validate_non_empty_str(
            self.architecture_name, "RegistryEntry.architecture_name"
        )
        sh = validate_non_empty_str(self.spec_hash, "RegistryEntry.spec_hash")
        sch = validate_non_empty_str(self.schema_hash, "RegistryEntry.schema_hash")
        mh = validate_non_empty_str(self.manifest_hash, "RegistryEntry.manifest_hash")
        ts = validate_non_empty_str(self.created_at_utc, "RegistryEntry.created_at_utc")
        mname = (
            validate_non_empty_str(self.model_name, "RegistryEntry.model_name")
            if self.model_name is not None
            else None
        )
        mver = (
            validate_non_empty_str(self.model_version, "RegistryEntry.model_version")
            if self.model_version is not None
            else None
        )
        object.__setattr__(self, "model_id", mid)
        object.__setattr__(self, "relpath", rel)
        object.__setattr__(self, "task_type", tt)
        object.__setattr__(self, "architecture_name", arch)
        object.__setattr__(self, "spec_hash", sh)
        object.__setattr__(self, "schema_hash", sch)
        object.__setattr__(self, "manifest_hash", mh)
        object.__setattr__(self, "created_at_utc", ts)
        object.__setattr__(self, "model_name", mname)
        object.__setattr__(self, "model_version", mver)

    @classmethod
    def from_workspace(cls, ws: Workspace) -> RegistryEntry:
        """Build a derived ``RegistryEntry`` directly from a validated ``Workspace``."""
        return cls(
            model_id=ws.model_id,
            relpath=ws.model_id,
            task_type=ws.identity.task_type,
            architecture_name=ws.identity.architecture_name,
            spec_hash=ws.manifest.model_spec.spec_hash,
            schema_hash=ws.manifest.binding_hashes.schema_hash,
            manifest_hash=ws.manifest.manifest_hash,
            created_at_utc=ws.manifest.created_at_utc,
            model_name=ws.identity.model_name,
            model_version=ws.identity.model_version,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "relpath": self.relpath,
            "task_type": self.task_type,
            "architecture_name": self.architecture_name,
            "spec_hash": self.spec_hash,
            "schema_hash": self.schema_hash,
            "manifest_hash": self.manifest_hash,
            "created_at_utc": self.created_at_utc,
            "model_name": self.model_name,
            "model_version": self.model_version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RegistryEntry:
        if not isinstance(data, Mapping):
            raise UVMRegistryError(
                f"RegistryEntry must be a Mapping, got {type(data).__name__}."
            )
        allowed = {
            "model_id",
            "relpath",
            "task_type",
            "architecture_name",
            "spec_hash",
            "schema_hash",
            "manifest_hash",
            "created_at_utc",
            "model_name",
            "model_version",
        }
        unknown = set(data.keys()) - allowed
        if unknown:
            raise UVMRegistryError(f"Unknown keys in RegistryEntry: {sorted(unknown)!r}.")
        for req in (
            "model_id",
            "relpath",
            "task_type",
            "architecture_name",
            "spec_hash",
            "schema_hash",
            "manifest_hash",
            "created_at_utc",
        ):
            if req not in data:
                raise UVMRegistryError(f"RegistryEntry missing required key {req!r}.")
        return cls(
            model_id=data["model_id"],
            relpath=data["relpath"],
            task_type=data["task_type"],
            architecture_name=data["architecture_name"],
            spec_hash=data["spec_hash"],
            schema_hash=data["schema_hash"],
            manifest_hash=data["manifest_hash"],
            created_at_utc=data["created_at_utc"],
            model_name=data.get("model_name"),
            model_version=data.get("model_version"),
        )


@dataclass(frozen=True)
class InvalidWorkspaceReport:
    """Non-destructive diagnostic for an invalid or corrupt workspace directory."""

    dir_name: str
    path: Path
    reason: str
    error_detail: str
    detected_model_id: str | None = None


@dataclass(frozen=True)
class WorkspaceConflictReport:
    """Conflict report when multiple directories claim the same canonical/folded model_id."""

    model_id: str
    paths: tuple[Path, ...]
    reason: str


@dataclass(frozen=True)
class RegistryReconcileReport:
    """Structured result of scanning and reconciling ``.uvm_registry.json``."""

    added: tuple[str, ...]
    updated: tuple[str, ...]
    removed_missing: tuple[str, ...]
    invalid_workspaces: tuple[InvalidWorkspaceReport, ...]
    conflicts: tuple[WorkspaceConflictReport, ...]
    unclean_prior_transaction: bool


@dataclass(frozen=True)
class _RegistryIndex:
    format_version: int
    generated_at_utc: str
    entries: dict[str, RegistryEntry]
    index_sha256: str

    @classmethod
    def build(cls, entries: Mapping[str, RegistryEntry]) -> _RegistryIndex:
        ordered = {k: entries[k] for k in sorted(entries.keys())}
        ts = datetime.now(UTC).isoformat()
        payload = {
            "format_version": 1,
            "generated_at_utc": ts,
            "entries": {k: v.to_dict() for k, v in ordered.items()},
        }
        digest = canonical_json_sha256(payload, label="RegistryIndex")
        return cls(
            format_version=1,
            generated_at_utc=ts,
            entries=ordered,
            index_sha256=digest,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "generated_at_utc": self.generated_at_utc,
            "entries": {k: v.to_dict() for k, v in sorted(self.entries.items())},
            "index_sha256": self.index_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> _RegistryIndex:
        if not isinstance(data, Mapping):
            raise UVMRegistryError(
                f"Registry index must be a Mapping, got {type(data).__name__}."
            )
        unknown = set(data.keys()) - {
            "format_version",
            "generated_at_utc",
            "entries",
            "index_sha256",
        }
        if unknown:
            raise UVMRegistryError(f"Unknown keys in registry index: {sorted(unknown)!r}.")
        for req in ("format_version", "generated_at_utc", "entries", "index_sha256"):
            if req not in data:
                raise UVMRegistryError(f"Registry index missing required key {req!r}.")
        ver = validate_positive_int(data["format_version"], "RegistryIndex.format_version")
        if ver != 1:
            raise UVMRegistryError(f"Unsupported registry format_version: {ver}.")
        ts = validate_non_empty_str(data["generated_at_utc"], "RegistryIndex.generated_at_utc")
        raw_entries = data["entries"]
        if not isinstance(raw_entries, Mapping):
            raise UVMRegistryError("RegistryIndex.entries must be a Mapping.")
        parsed_entries: dict[str, RegistryEntry] = {}
        for k, raw_val in raw_entries.items():
            entry = RegistryEntry.from_dict(raw_val)
            if k != entry.model_id:
                raise UVMRegistryError(
                    f"Registry key {k!r} mismatches entry.model_id {entry.model_id!r}."
                )
            parsed_entries[k] = entry
        expected_hash = validate_non_empty_str(data["index_sha256"], "RegistryIndex.index_sha256")
        canonical = {
            "format_version": ver,
            "generated_at_utc": ts,
            "entries": {k: v.to_dict() for k, v in sorted(parsed_entries.items())},
        }
        computed = canonical_json_sha256(canonical, label="RegistryIndex")
        if computed != expected_hash:
            raise UVMRegistryError(
                f"Registry index hash mismatch: expected {expected_hash!r}, got {computed!r}."
            )
        return cls(
            format_version=ver,
            generated_at_utc=ts,
            entries=parsed_entries,
            index_sha256=expected_hash,
        )


def _read_existing_index_if_valid(index_path: Path) -> _RegistryIndex | None:
    if not index_path.is_file() or index_path.is_symlink():
        return None
    try:
        raw = read_json_file(index_path, label=".uvm_registry.json")
        return _RegistryIndex.from_dict(raw)
    except (UVMCheckpointError, UVMConfigError):
        return None


def _reconcile_under_lock(
    models_root: Path,
    *,
    prior_index: _RegistryIndex | None,
    unclean_prior_transaction: bool,
) -> tuple[_RegistryIndex, RegistryReconcileReport]:
    valid_by_id: dict[str, RegistryEntry] = {}
    valid_dirs_by_folded_id: dict[str, list[Path]] = defaultdict(list)
    claimed_dirs_by_id: dict[str, list[Path]] = defaultdict(list)
    invalid: list[InvalidWorkspaceReport] = []

    if models_root.is_dir():
        for entry in sorted(models_root.iterdir(), key=lambda p: p.name):
            if entry.name.startswith("."):
                continue
            if entry.is_symlink():
                invalid.append(
                    InvalidWorkspaceReport(
                        dir_name=entry.name,
                        path=entry,
                        reason="symlink_workspace",
                        error_detail=f"Symlink ignored during registry scan: {entry}",
                    )
                )
                continue
            if not entry.is_dir():
                continue
            try:
                ws = open_workspace(entry, strict_layout=False)
            except (UVMWorkspaceValidationError, UVMCheckpointError, UVMConfigError) as exc:
                detected_id = (
                    exc.detected_model_id
                    if isinstance(exc, UVMWorkspaceValidationError)
                    else None
                )
                reason = exc.reason if isinstance(exc, UVMWorkspaceValidationError) else "invalid"
                invalid.append(
                    InvalidWorkspaceReport(
                        dir_name=entry.name,
                        path=entry,
                        reason=reason,
                        error_detail=str(exc),
                        detected_model_id=detected_id,
                    )
                )
                if detected_id is not None:
                    claimed_dirs_by_id[detected_id].append(entry)
                continue

            valid_by_id[ws.model_id] = RegistryEntry.from_workspace(ws)
            valid_dirs_by_folded_id[ws.model_id.casefold()].append(entry)
            claimed_dirs_by_id[ws.model_id].append(entry)

    conflicts: list[WorkspaceConflictReport] = []
    # Case-folded ambiguity across valid workspaces removes all ambiguous entries.
    for _folded, dirs in sorted(valid_dirs_by_folded_id.items()):
        if len(dirs) > 1:
            ids = [d.name for d in dirs]
            for mid in ids:
                valid_by_id.pop(mid, None)
            conflicts.append(
                WorkspaceConflictReport(
                    model_id=ids[0],
                    paths=tuple(dirs),
                    reason="duplicate_case_folded_id",
                )
            )

    # Aliased directories (e.g., copied workspace with mismatched dir name) always report conflict.
    for mid, paths in sorted(claimed_dirs_by_id.items()):
        if len(paths) > 1:
            conflicts.append(
                WorkspaceConflictReport(
                    model_id=mid,
                    paths=tuple(paths),
                    reason="conflicting_model_id_alias",
                )
            )

    prior_entries = prior_index.entries if prior_index is not None else {}
    added = tuple(sorted(mid for mid in valid_by_id if mid not in prior_entries))
    updated = tuple(
        sorted(
            mid
            for mid, new_entry in valid_by_id.items()
            if mid in prior_entries and prior_entries[mid] != new_entry
        )
    )

    # Never classify an existing invalid workspace (or conflicting symlink/file) as missing!
    invalid_dir_names = {rep.dir_name for rep in invalid}
    removed_missing_list: list[str] = []
    for old_id, old_entry in sorted(prior_entries.items()):
        if old_id in valid_by_id:
            continue
        target = models_root / old_entry.relpath
        if target.name in invalid_dir_names:
            continue
        if target.exists() or target.is_symlink():
            if not any(rep.path == target for rep in invalid):
                invalid.append(
                    InvalidWorkspaceReport(
                        dir_name=target.name,
                        path=target,
                        reason="not_a_directory",
                        error_detail=f"Registered path is no longer a valid directory: {target}",
                    )
                )
            continue
        removed_missing_list.append(old_id)

    new_index = _RegistryIndex.build(valid_by_id)
    write_atomic_json(models_root / ".uvm_registry.json", new_index.to_dict(), prefix="reg_idx")
    report = RegistryReconcileReport(
        added=added,
        updated=updated,
        removed_missing=tuple(sorted(removed_missing_list)),
        invalid_workspaces=tuple(sorted(invalid, key=lambda r: r.dir_name)),
        conflicts=tuple(conflicts),
        unclean_prior_transaction=unclean_prior_transaction,
    )
    return new_index, report


class WorkspaceRegistry:
    """Concurrency-safe secondary registry index for independent workspaces."""

    def __init__(self, models_root: str | Path, *, timeout_seconds: float = 5.0) -> None:
        self._root = Path(models_root)
        self._timeout_seconds = timeout_seconds

    @property
    def models_root(self) -> Path:
        return self._root

    @property
    def index_path(self) -> Path:
        return self._root / ".uvm_registry.json"

    def rebuild(self) -> RegistryReconcileReport:
        """Scan ``models_root`` under ``.registry.lock`` and reconcile ``.uvm_registry.json``."""
        self._root.mkdir(parents=True, exist_ok=True)
        with acquire_registry_lock(
            self._root,
            operation="registry_rebuild",
            timeout_seconds=self._timeout_seconds,
        ) as reg_lock:
            prior = _read_existing_index_if_valid(self.index_path)
            _, report = _reconcile_under_lock(
                self._root,
                prior_index=prior,
                unclean_prior_transaction=reg_lock.unclean_prior_transaction,
            )
            return report

    def list_entries(self) -> tuple[RegistryEntry, ...]:
        """Return derived index entries, recovering cleanly if missing, corrupt, or dirty."""
        existing = _read_existing_index_if_valid(self.index_path)
        has_recovery_marker = (self._root / ".registry.lock.meta.json").exists()
        if existing is not None and not has_recovery_marker:
            return tuple(existing.entries[k] for k in sorted(existing.entries.keys()))
        self._root.mkdir(parents=True, exist_ok=True)
        with acquire_registry_lock(
            self._root,
            operation="registry_list_rebuild",
            timeout_seconds=self._timeout_seconds,
        ) as reg_lock:
            rechecked = _read_existing_index_if_valid(self.index_path)
            if rechecked is not None and not reg_lock.unclean_prior_transaction:
                return tuple(rechecked.entries[k] for k in sorted(rechecked.entries.keys()))
            rebuilt, _ = _reconcile_under_lock(
                self._root,
                prior_index=rechecked,
                unclean_prior_transaction=reg_lock.unclean_prior_transaction,
            )
            return tuple(rebuilt.entries[k] for k in sorted(rebuilt.entries.keys()))

    def register_existing(self, model_id: str) -> RegistryEntry:
        """Validate workspace ``model_id`` on disk and record it in the derived index."""
        mid = validate_workspace_id(model_id)
        ws = open_workspace(self._root / mid, expected_model_id=mid, strict_layout=False)
        return self._upsert_workspace_entry(ws)

    def _upsert_workspace_entry(self, ws: Workspace) -> RegistryEntry:
        entry = RegistryEntry.from_workspace(ws)
        with acquire_registry_lock(
            self._root,
            operation="registry_register",
            timeout_seconds=self._timeout_seconds,
        ) as reg_lock:
            prior = _read_existing_index_if_valid(self.index_path)
            if prior is None or reg_lock.unclean_prior_transaction:
                rebuilt, _ = _reconcile_under_lock(
                    self._root,
                    prior_index=prior,
                    unclean_prior_transaction=reg_lock.unclean_prior_transaction,
                )
                entries = dict(rebuilt.entries)
            else:
                entries = dict(prior.entries)
            entries[entry.model_id] = entry
            updated = _RegistryIndex.build(entries)
            write_atomic_json(self.index_path, updated.to_dict(), prefix="reg_idx")
        return entry

    def get(
        self,
        model_id: str,
        *,
        expected_spec: ModelSpec | None = None,
        expected_schema: OutputSchema | None = None,
        expected_binding_hashes: BindingHashes | None = None,
        strict_layout: bool = False,
    ) -> Workspace:
        """Open and authoritatively validate workspace ``model_id``, reconciling on miss."""
        mid = validate_workspace_id(model_id)
        existing = _read_existing_index_if_valid(self.index_path)
        entry = existing.entries.get(mid) if existing is not None else None
        if entry is not None:
            return open_workspace(
                self._root / entry.relpath,
                expected_model_id=mid,
                expected_spec=expected_spec,
                expected_schema=expected_schema,
                expected_binding_hashes=expected_binding_hashes,
                strict_layout=strict_layout,
            )

        # Fallback: target may have been published cleanly before registration ran/recovered.
        candidate = self._root / mid
        if not candidate.exists() and not candidate.is_symlink():
            raise UVMWorkspaceNotFoundError(
                f"Workspace {mid!r} does not exist under {self._root}."
            )
        ws = open_workspace(
            candidate,
            expected_model_id=mid,
            expected_spec=expected_spec,
            expected_schema=expected_schema,
            expected_binding_hashes=expected_binding_hashes,
            strict_layout=strict_layout,
        )
        self._upsert_workspace_entry(ws)
        return ws

    def create_and_register(
        self,
        spec: ModelSpec,
        *,
        model_id: str | None = None,
        best_metric_name: str = "val_loss",
        best_metric_mode: Literal["min", "max"] = "min",
        retention_policy: RetentionPolicy | None = None,
        evaluation_retention_policy: EvaluationRetentionPolicy | None = None,
    ) -> Workspace:
        """Publish an independent workspace first, then record it cleanly in the registry.

        If registry registration fails after publication, the published workspace is
        preserved untouched on disk and ``UVMWorkspaceRegistrationError`` is raised
        with ``workspace_published=True`` and ``registered=False``.
        """
        ws = create_workspace(
            self._root,
            spec,
            model_id=model_id,
            best_metric_name=best_metric_name,
            best_metric_mode=best_metric_mode,
            retention_policy=retention_policy,
            evaluation_retention_policy=evaluation_retention_policy,
        )
        try:
            self._upsert_workspace_entry(ws)
        except Exception as exc:
            raise UVMWorkspaceRegistrationError(
                f"Workspace {ws.model_id!r} was published at {ws.root}, but registry "
                f"registration failed: {exc}",
                model_id=ws.model_id,
                workspace_path=ws.root,
                workspace_published=True,
                registered=False,
            ) from exc
        return ws
