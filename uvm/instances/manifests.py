"""Workspace, snapshot, evaluation manifests and atomic generation publication.

Purpose:
    Define deeply validated, canonically hashed workspace manifests, retention
    and best-generation policies, evaluation records with live checkpoint
    availability verification, and structured generation publication results.

Public Interfaces:
    - ``RetentionPolicy``
    - ``EvaluationRetentionPolicy``
    - ``WorkspaceManifest``
    - ``GenerationSnapshotMeta``
    - ``CommittedSnapshotPointer``
    - ``EvaluationRecord``
    - ``LatestEvaluationPointer``
    - ``EvaluationRecordView``
    - ``FailureStage``
    - ``CompactionStatus``
    - ``CompactionReport``
    - ``PublicationOutcome``
    - ``UVMPublicationError``
    - ``select_best_candidate``
    - ``commit_staged_generation``
    - ``resolve_evaluation_view``

Dependencies:
    ``uvm.core.exceptions``, ``uvm.core.schema``, ``uvm.core.specs``,
    Note on Scope Isolation:
        Includes standalone, self-contained metadata contracts prepared for future
        IMI-2c (retention/compaction) and IMI-2d (evaluation records) milestones;
        those lifecycle integrations remain isolated and are not yet wired into
        workspace/instance managers in IMI-2a.

Error Conditions:
    Raises ``UVMConfigError`` on invalid schemas or configuration types,
    ``UVMNumericalError`` on non-finite best-selection metrics, and
    ``UVMCheckpointError`` / ``UVMPublicationError`` on corrupt manifests or
    publication stage failures.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from uvm.core.exceptions import UVMCheckpointError, UVMConfigError, UVMNumericalError
from uvm.core.schema import (
    canonical_json_sha256,
    freeze_value,
    unfreeze_to_json,
    validate_non_empty_str,
    validate_non_negative_int,
    validate_positive_int,
)
from uvm.core.specs import BindingHashes, ModelSpec
from uvm.instances._fs import (
    atomic_rename_dir_no_overwrite,
    read_json_file,
    write_atomic_json,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
FailureStage = Literal[
    "none",
    "pre_promotion",
    "post_promotion_pre_pointer",
    "pointer_dir_flush",
]
CompactionStatus = Literal[
    "not_requested",
    "succeeded",
    "skipped_frozen",
    "failed",
]


def _validate_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.match(value) is None:
        raise UVMConfigError(
            f"{name} must be a 64-character lowercase SHA-256 hex digest, got {value!r}."
        )
    return value


def _validate_mode(mode: Any, name: str = "best_metric_mode") -> Literal["min", "max"]:
    if mode == "min":
        return "min"
    if mode == "max":
        return "max"
    raise UVMConfigError(f"{name} must be 'min' or 'max', got {mode!r}.")


def _validate_metric_scalar(value: Any, name: str) -> float | None:
    """Validate an optional metric scalar, rejecting booleans, non-numbers, and NaN/Inf."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UVMConfigError(f"Metric {name!r} must be numeric or None, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise UVMNumericalError(f"Metric {name!r} must be finite, got {value!r}.")
    return fval


def generation_dirname(generation_id: int) -> str:
    """Return canonical directory name for a positive integer ``generation_id``."""
    gid = validate_positive_int(generation_id, "generation_id")
    return f"gen_{gid:06d}"


@dataclass(frozen=True)
class RetentionPolicy:
    """Generation retention policy protecting current, recent, best, and pinned weights."""

    keep_last_n: int = 3
    keep_best: bool = True
    keep_pinned: bool = True
    keep_explicit_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        keep_n = validate_positive_int(self.keep_last_n, "RetentionPolicy.keep_last_n")
        if not isinstance(self.keep_best, bool):
            raise UVMConfigError(
                f"RetentionPolicy.keep_best must be bool, got {self.keep_best!r}."
            )
        if not isinstance(self.keep_pinned, bool) or not self.keep_pinned:
            raise UVMConfigError(
                "RetentionPolicy.keep_pinned must remain True; live pins cannot be ignored."
            )
        if not isinstance(self.keep_explicit_ids, Sequence) or isinstance(
            self.keep_explicit_ids, (str, bytes)
        ):
            raise UVMConfigError("RetentionPolicy.keep_explicit_ids must be a sequence of ints.")
        explicit = tuple(
            sorted(
                {
                    validate_positive_int(gid, "RetentionPolicy.keep_explicit_ids")
                    for gid in self.keep_explicit_ids
                }
            )
        )
        object.__setattr__(self, "keep_last_n", keep_n)
        object.__setattr__(self, "keep_explicit_ids", explicit)

    def compute_keep_set(
        self,
        *,
        committed_generation_id: int,
        committed_history: Sequence[int],
        best_generation_id: int | None,
        live_pinned_ids: AbstractSet[int],
        freeze_deletions: bool,
    ) -> frozenset[int] | None:
        """Compute protected generation IDs, or ``None`` when uncertainty freezes pruning."""
        if freeze_deletions:
            return None
        current_id = validate_positive_int(committed_generation_id, "committed_generation_id")
        ordered_history = sorted(
            {validate_positive_int(gid, "committed_history") for gid in committed_history}
            | {current_id}
        )
        keep: set[int] = set(ordered_history[-self.keep_last_n :])
        keep.add(current_id)
        if self.keep_best and best_generation_id is not None:
            keep.add(validate_positive_int(best_generation_id, "best_generation_id"))
        keep.update(self.keep_explicit_ids)
        keep.update(validate_positive_int(gid, "live_pinned_ids") for gid in live_pinned_ids)
        return frozenset(keep)

    def to_dict(self) -> dict[str, Any]:
        return {
            "keep_last_n": self.keep_last_n,
            "keep_best": self.keep_best,
            "keep_pinned": self.keep_pinned,
            "keep_explicit_ids": list(self.keep_explicit_ids),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RetentionPolicy:
        if not isinstance(data, Mapping):
            raise UVMConfigError(
                f"RetentionPolicy.from_dict expects Mapping, got {type(data).__name__}."
            )
        allowed = {"keep_last_n", "keep_best", "keep_pinned", "keep_explicit_ids"}
        unknown = set(data.keys()) - allowed
        if unknown:
            raise UVMConfigError(f"Unknown keys in RetentionPolicy: {sorted(unknown)!r}.")
        return cls(
            keep_last_n=data.get("keep_last_n", 3),
            keep_best=data.get("keep_best", True),
            keep_pinned=data.get("keep_pinned", True),
            keep_explicit_ids=tuple(data.get("keep_explicit_ids", ())),
        )


@dataclass(frozen=True)
class EvaluationRetentionPolicy:
    """Optional audit-record retention cap decoupled from weight compaction."""

    max_records: int | None = None

    def __post_init__(self) -> None:
        if self.max_records is not None:
            validate_positive_int(self.max_records, "EvaluationRetentionPolicy.max_records")

    def compute_keep_eval_seqs(
        self,
        records: Sequence[EvaluationRecord],
        *,
        latest_eval_seq: int | None,
    ) -> frozenset[int]:
        """Return retained ``eval_seq`` IDs preserving ``latest_eval_seq`` and newest entries."""
        all_seqs = {rec.eval_seq for rec in records}
        if self.max_records is None:
            return frozenset(all_seqs)
        ordered = sorted(records, key=lambda r: (r.eval_seq, r.eval_id), reverse=True)
        keep = {rec.eval_seq for rec in ordered[: self.max_records]}
        if latest_eval_seq is not None and latest_eval_seq in all_seqs:
            keep.add(latest_eval_seq)
        return frozenset(keep)

    def to_dict(self) -> dict[str, Any]:
        return {"max_records": self.max_records}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvaluationRetentionPolicy:
        if not isinstance(data, Mapping):
            raise UVMConfigError(
                f"EvaluationRetentionPolicy.from_dict expects Mapping, got {type(data).__name__}."
            )
        unknown = set(data.keys()) - {"max_records"}
        if unknown:
            raise UVMConfigError(
                f"Unknown keys in EvaluationRetentionPolicy: {sorted(unknown)!r}."
            )
        return cls(max_records=data.get("max_records"))


@dataclass(frozen=True)
class WorkspaceManifest:
    """Authoritative canonical manifest written once at workspace creation."""

    model_id: str
    model_spec: ModelSpec
    binding_hashes: BindingHashes
    created_at_utc: str
    manifest_version: int = 1
    best_metric_name: str = "val_loss"
    best_metric_mode: Literal["min", "max"] = "min"
    retention_policy: RetentionPolicy = RetentionPolicy()
    evaluation_retention_policy: EvaluationRetentionPolicy = EvaluationRetentionPolicy()
    manifest_hash: str = ""

    def __post_init__(self) -> None:
        ver = validate_positive_int(self.manifest_version, "WorkspaceManifest.manifest_version")
        if ver != 1:
            raise UVMConfigError(f"Unsupported WorkspaceManifest.manifest_version: {ver}.")
        mid = validate_non_empty_str(self.model_id, "WorkspaceManifest.model_id")
        ts = validate_non_empty_str(self.created_at_utc, "WorkspaceManifest.created_at_utc")
        if not isinstance(self.model_spec, ModelSpec):
            raise UVMConfigError("WorkspaceManifest.model_spec must be a ModelSpec.")
        if not isinstance(self.binding_hashes, BindingHashes):
            raise UVMConfigError("WorkspaceManifest.binding_hashes must be BindingHashes.")
        derived = self.model_spec.to_binding_hashes()
        if not self.binding_hashes.matches(derived):
            raise UVMConfigError(
                "WorkspaceManifest.binding_hashes do not match model_spec digests: "
                f"{list(self.binding_hashes.mismatched_fields(derived))}."
            )
        metric_name = validate_non_empty_str(
            self.best_metric_name, "WorkspaceManifest.best_metric_name"
        )
        mode = _validate_mode(self.best_metric_mode)
        if not isinstance(self.retention_policy, RetentionPolicy):
            raise UVMConfigError("retention_policy must be RetentionPolicy.")
        if not isinstance(self.evaluation_retention_policy, EvaluationRetentionPolicy):
            raise UVMConfigError("evaluation_retention_policy must be EvaluationRetentionPolicy.")

        object.__setattr__(self, "manifest_version", ver)
        object.__setattr__(self, "model_id", mid)
        object.__setattr__(self, "created_at_utc", ts)
        object.__setattr__(self, "best_metric_name", metric_name)
        object.__setattr__(self, "best_metric_mode", mode)
        computed = self.compute_hash()
        object.__setattr__(self, "manifest_hash", computed)

    def _canonical_payload(self) -> dict[str, Any]:
        return {
            "manifest_version": self.manifest_version,
            "model_id": self.model_id,
            "created_at_utc": self.created_at_utc,
            "model_spec": self.model_spec.to_dict(),
            "binding_hashes": self.binding_hashes.to_dict(),
            "best_metric_name": self.best_metric_name,
            "best_metric_mode": self.best_metric_mode,
            "retention_policy": self.retention_policy.to_dict(),
            "evaluation_retention_policy": self.evaluation_retention_policy.to_dict(),
        }

    def compute_hash(self) -> str:
        """Compute canonical SHA-256 digest excluding ``manifest_hash``."""
        return canonical_json_sha256(self._canonical_payload(), label="WorkspaceManifest")

    def to_dict(self) -> dict[str, Any]:
        payload = self._canonical_payload()
        payload["manifest_hash"] = self.manifest_hash
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorkspaceManifest:
        if not isinstance(data, Mapping):
            raise UVMCheckpointError(
                f"WorkspaceManifest must be a Mapping, got {type(data).__name__}."
            )
        allowed = {
            "manifest_version",
            "model_id",
            "created_at_utc",
            "model_spec",
            "binding_hashes",
            "best_metric_name",
            "best_metric_mode",
            "retention_policy",
            "evaluation_retention_policy",
            "manifest_hash",
        }
        unknown = set(data.keys()) - allowed
        if unknown:
            raise UVMCheckpointError(
                f"Unknown keys in WorkspaceManifest: {sorted(unknown)!r}."
            )
        for req in ("model_id", "created_at_utc", "model_spec", "binding_hashes", "manifest_hash"):
            if req not in data:
                raise UVMCheckpointError(f"WorkspaceManifest missing required key {req!r}.")
        expected_hash = _validate_sha256(data["manifest_hash"], "WorkspaceManifest.manifest_hash")
        spec = ModelSpec.from_dict(data["model_spec"])
        bindings = BindingHashes.from_dict(data["binding_hashes"])
        retention = (
            RetentionPolicy.from_dict(data["retention_policy"])
            if "retention_policy" in data
            else RetentionPolicy()
        )
        eval_ret = (
            EvaluationRetentionPolicy.from_dict(data["evaluation_retention_policy"])
            if "evaluation_retention_policy" in data
            else EvaluationRetentionPolicy()
        )
        manifest = cls(
            manifest_version=data.get("manifest_version", 1),
            model_id=data["model_id"],
            created_at_utc=data["created_at_utc"],
            model_spec=spec,
            binding_hashes=bindings,
            best_metric_name=data.get("best_metric_name", "val_loss"),
            best_metric_mode=data.get("best_metric_mode", "min"),
            retention_policy=retention,
            evaluation_retention_policy=eval_ret,
        )
        if manifest.manifest_hash != expected_hash:
            raise UVMCheckpointError(
                f"WorkspaceManifest integrity mismatch: expected {expected_hash!r}, "
                f"computed {manifest.manifest_hash!r}."
            )
        return manifest

    def write(self, path: Path) -> bool:
        return write_atomic_json(path, self.to_dict(), prefix="ws_manifest")

    @classmethod
    def read(cls, path: Path) -> WorkspaceManifest:
        raw = read_json_file(path, label="workspace_manifest.json")
        return cls.from_dict(raw)


@dataclass(frozen=True)
class GenerationSnapshotMeta:
    """Immutable metadata written inside ``checkpoints/gen_<06d>/snapshot_meta.json``."""

    model_id: str
    generation_id: int
    epoch: int
    global_step: int
    checkpoint_relpath: str
    checkpoint_sha256: str
    history_relpath: str
    history_sha256: str
    binding_hashes: BindingHashes
    metrics: Mapping[str, Any]
    created_at_utc: str
    format_version: int = 1

    def __post_init__(self) -> None:
        ver = validate_positive_int(self.format_version, "GenerationSnapshotMeta.format_version")
        if ver != 1:
            raise UVMCheckpointError(f"Unsupported snapshot_meta format_version: {ver}.")
        mid = validate_non_empty_str(self.model_id, "GenerationSnapshotMeta.model_id")
        gid = validate_positive_int(self.generation_id, "GenerationSnapshotMeta.generation_id")
        ep = validate_non_negative_int(self.epoch, "GenerationSnapshotMeta.epoch")
        gs = validate_non_negative_int(self.global_step, "GenerationSnapshotMeta.global_step")
        ckpt_rel = validate_non_empty_str(
            self.checkpoint_relpath, "GenerationSnapshotMeta.checkpoint_relpath"
        )
        ckpt_sha = _validate_sha256(
            self.checkpoint_sha256, "GenerationSnapshotMeta.checkpoint_sha256"
        )
        hist_rel = validate_non_empty_str(
            self.history_relpath, "GenerationSnapshotMeta.history_relpath"
        )
        hist_sha = _validate_sha256(self.history_sha256, "GenerationSnapshotMeta.history_sha256")
        if not isinstance(self.binding_hashes, BindingHashes):
            raise UVMConfigError("GenerationSnapshotMeta.binding_hashes must be BindingHashes.")
        frozen_metrics = freeze_value(self.metrics, "GenerationSnapshotMeta.metrics")
        if not isinstance(frozen_metrics, Mapping):
            raise UVMConfigError("GenerationSnapshotMeta.metrics must be a Mapping.")
        ts = validate_non_empty_str(
            self.created_at_utc, "GenerationSnapshotMeta.created_at_utc"
        )
        object.__setattr__(self, "format_version", ver)
        object.__setattr__(self, "model_id", mid)
        object.__setattr__(self, "generation_id", gid)
        object.__setattr__(self, "epoch", ep)
        object.__setattr__(self, "global_step", gs)
        object.__setattr__(self, "checkpoint_relpath", ckpt_rel)
        object.__setattr__(self, "checkpoint_sha256", ckpt_sha)
        object.__setattr__(self, "history_relpath", hist_rel)
        object.__setattr__(self, "history_sha256", hist_sha)
        object.__setattr__(self, "metrics", frozen_metrics)
        object.__setattr__(self, "created_at_utc", ts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "model_id": self.model_id,
            "generation_id": self.generation_id,
            "epoch": self.epoch,
            "global_step": self.global_step,
            "checkpoint_relpath": self.checkpoint_relpath,
            "checkpoint_sha256": self.checkpoint_sha256,
            "history_relpath": self.history_relpath,
            "history_sha256": self.history_sha256,
            "binding_hashes": self.binding_hashes.to_dict(),
            "metrics": unfreeze_to_json(self.metrics, "GenerationSnapshotMeta.metrics"),
            "created_at_utc": self.created_at_utc,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GenerationSnapshotMeta:
        if not isinstance(data, Mapping):
            raise UVMCheckpointError(
                f"snapshot_meta must be a Mapping, got {type(data).__name__}."
            )
        allowed = {
            "format_version",
            "model_id",
            "generation_id",
            "epoch",
            "global_step",
            "checkpoint_relpath",
            "checkpoint_sha256",
            "history_relpath",
            "history_sha256",
            "binding_hashes",
            "metrics",
            "created_at_utc",
        }
        unknown = set(data.keys()) - allowed
        if unknown:
            raise UVMCheckpointError(f"Unknown keys in snapshot_meta: {sorted(unknown)!r}.")
        for req in (
            "model_id",
            "generation_id",
            "epoch",
            "global_step",
            "checkpoint_relpath",
            "checkpoint_sha256",
            "history_relpath",
            "history_sha256",
            "binding_hashes",
            "metrics",
            "created_at_utc",
        ):
            if req not in data:
                raise UVMCheckpointError(f"snapshot_meta missing required key {req!r}.")
        return cls(
            format_version=data.get("format_version", 1),
            model_id=data["model_id"],
            generation_id=data["generation_id"],
            epoch=data["epoch"],
            global_step=data["global_step"],
            checkpoint_relpath=data["checkpoint_relpath"],
            checkpoint_sha256=data["checkpoint_sha256"],
            history_relpath=data["history_relpath"],
            history_sha256=data["history_sha256"],
            binding_hashes=BindingHashes.from_dict(data["binding_hashes"]),
            metrics=data["metrics"],
            created_at_utc=data["created_at_utc"],
        )


@dataclass(frozen=True)
class CommittedSnapshotPointer:
    """Atomic ``committed_snapshot.json`` binding committed and best generations together."""

    model_id: str
    committed_generation_id: int
    committed_history: tuple[int, ...]
    last_checkpoint_relpath: str
    best_generation_id: int | None
    best_metric_name: str
    best_metric_mode: Literal["min", "max"]
    best_metric_value: float | None
    best_checkpoint_relpath: str | None
    binding_hashes: BindingHashes
    updated_at_utc: str
    format_version: int = 1

    # Future IMI-2c note: compaction integration must bound/prune ``committed_history``
    # alongside physical generation deletion rather than growing it unboundedly.

    def __post_init__(self) -> None:
        ver = validate_positive_int(
            self.format_version, "CommittedSnapshotPointer.format_version"
        )
        if ver != 1:
            raise UVMCheckpointError(f"Unsupported committed_snapshot format_version: {ver}.")
        mid = validate_non_empty_str(self.model_id, "CommittedSnapshotPointer.model_id")
        cid = validate_positive_int(
            self.committed_generation_id, "CommittedSnapshotPointer.committed_generation_id"
        )
        if not isinstance(self.committed_history, Sequence) or isinstance(
            self.committed_history, (str, bytes)
        ):
            raise UVMCheckpointError("committed_history must be a sequence of positive ints.")
        history = tuple(
            sorted(
                {validate_positive_int(gid, "committed_history") for gid in self.committed_history}
                | {cid}
            )
        )
        last_rel = validate_non_empty_str(
            self.last_checkpoint_relpath, "CommittedSnapshotPointer.last_checkpoint_relpath"
        )
        best_id = (
            None
            if self.best_generation_id is None
            else validate_positive_int(self.best_generation_id, "best_generation_id")
        )
        metric_name = validate_non_empty_str(self.best_metric_name, "best_metric_name")
        mode = _validate_mode(self.best_metric_mode)
        best_val = _validate_metric_scalar(self.best_metric_value, "best_metric_value")
        best_rel = (
            None
            if self.best_checkpoint_relpath is None
            else validate_non_empty_str(self.best_checkpoint_relpath, "best_checkpoint_relpath")
        )
        if (best_id is None) != (best_val is None) or (best_id is None) != (best_rel is None):
            raise UVMCheckpointError(
                "best_generation_id, best_metric_value, and best_checkpoint_relpath must "
                "all be set or all be None."
            )
        if not isinstance(self.binding_hashes, BindingHashes):
            raise UVMConfigError("CommittedSnapshotPointer.binding_hashes must be BindingHashes.")
        ts = validate_non_empty_str(self.updated_at_utc, "updated_at_utc")

        object.__setattr__(self, "format_version", ver)
        object.__setattr__(self, "model_id", mid)
        object.__setattr__(self, "committed_generation_id", cid)
        object.__setattr__(self, "committed_history", history)
        object.__setattr__(self, "last_checkpoint_relpath", last_rel)
        object.__setattr__(self, "best_generation_id", best_id)
        object.__setattr__(self, "best_metric_name", metric_name)
        object.__setattr__(self, "best_metric_mode", mode)
        object.__setattr__(self, "best_metric_value", best_val)
        object.__setattr__(self, "best_checkpoint_relpath", best_rel)
        object.__setattr__(self, "updated_at_utc", ts)

    def with_pruned_history(
        self,
        removed_ids: AbstractSet[int],
    ) -> CommittedSnapshotPointer:
        """Return an updated pointer excluding ``removed_ids`` from ``committed_history``.

        If ``best_generation_id`` is among ``removed_ids`` (e.g., explicit compaction with
        ``keep_best=False``), clears best-generation fields atomically alongside history pruning.
        ``committed_generation_id`` can never be pruned.
        """
        if self.committed_generation_id in removed_ids:
            raise UVMCheckpointError(
                f"Cannot prune active committed_generation_id {self.committed_generation_id}."
            )
        remaining_history = tuple(
            gid for gid in self.committed_history if gid not in removed_ids
        )
        clear_best = (
            self.best_generation_id is not None and self.best_generation_id in removed_ids
        )
        return CommittedSnapshotPointer(
            format_version=self.format_version,
            model_id=self.model_id,
            committed_generation_id=self.committed_generation_id,
            committed_history=remaining_history,
            last_checkpoint_relpath=self.last_checkpoint_relpath,
            best_generation_id=None if clear_best else self.best_generation_id,
            best_metric_name=self.best_metric_name,
            best_metric_mode=self.best_metric_mode,
            best_metric_value=None if clear_best else self.best_metric_value,
            best_checkpoint_relpath=None if clear_best else self.best_checkpoint_relpath,
            binding_hashes=self.binding_hashes,
            updated_at_utc=datetime.now(UTC).isoformat(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "model_id": self.model_id,
            "committed_generation_id": self.committed_generation_id,
            "committed_history": list(self.committed_history),
            "last_checkpoint_relpath": self.last_checkpoint_relpath,
            "best_generation_id": self.best_generation_id,
            "best_metric_name": self.best_metric_name,
            "best_metric_mode": self.best_metric_mode,
            "best_metric_value": self.best_metric_value,
            "best_checkpoint_relpath": self.best_checkpoint_relpath,
            "binding_hashes": self.binding_hashes.to_dict(),
            "updated_at_utc": self.updated_at_utc,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CommittedSnapshotPointer:
        if not isinstance(data, Mapping):
            raise UVMCheckpointError(
                f"committed_snapshot.json must be a Mapping, got {type(data).__name__}."
            )
        allowed = {
            "format_version",
            "model_id",
            "committed_generation_id",
            "committed_history",
            "last_checkpoint_relpath",
            "best_generation_id",
            "best_metric_name",
            "best_metric_mode",
            "best_metric_value",
            "best_checkpoint_relpath",
            "binding_hashes",
            "updated_at_utc",
        }
        unknown = set(data.keys()) - allowed
        if unknown:
            raise UVMCheckpointError(
                f"Unknown keys in committed_snapshot.json: {sorted(unknown)!r}."
            )
        for req in (
            "model_id",
            "committed_generation_id",
            "committed_history",
            "last_checkpoint_relpath",
            "best_metric_name",
            "best_metric_mode",
            "binding_hashes",
            "updated_at_utc",
        ):
            if req not in data:
                raise UVMCheckpointError(
                    f"committed_snapshot.json missing required key {req!r}."
                )
        return cls(
            format_version=data.get("format_version", 1),
            model_id=data["model_id"],
            committed_generation_id=data["committed_generation_id"],
            committed_history=tuple(data["committed_history"]),
            last_checkpoint_relpath=data["last_checkpoint_relpath"],
            best_generation_id=data.get("best_generation_id"),
            best_metric_name=data["best_metric_name"],
            best_metric_mode=data["best_metric_mode"],
            best_metric_value=data.get("best_metric_value"),
            best_checkpoint_relpath=data.get("best_checkpoint_relpath"),
            binding_hashes=BindingHashes.from_dict(data["binding_hashes"]),
            updated_at_utc=data["updated_at_utc"],
        )


def select_best_candidate(
    prior: CommittedSnapshotPointer | None,
    *,
    generation_id: int,
    checkpoint_relpath: str,
    metrics: Mapping[str, Any],
    metric_name: str,
    mode: Literal["min", "max"],
) -> tuple[int | None, float | None, str | None]:
    """Select best ``(generation_id, value, relpath)`` using strict improvement only.

    Exact ties keep the earlier best generation; missing/None leaves best unchanged;
    non-numeric values raise ``UVMConfigError``; NaN/Inf values raise ``UVMNumericalError``.
    """
    gid = validate_positive_int(generation_id, "generation_id")
    rel = validate_non_empty_str(checkpoint_relpath, "checkpoint_relpath")
    mname = validate_non_empty_str(metric_name, "metric_name")
    validated_mode = _validate_mode(mode)
    candidate_val = _validate_metric_scalar(metrics.get(mname), mname)

    if prior is None:
        if candidate_val is None:
            return None, None, None
        return gid, candidate_val, rel

    prior_best = (prior.best_generation_id, prior.best_metric_value, prior.best_checkpoint_relpath)
    if candidate_val is None:
        return prior_best
    if prior.best_generation_id is None or prior.best_metric_value is None:
        return gid, candidate_val, rel

    improved = (
        candidate_val < prior.best_metric_value
        if validated_mode == "min"
        else candidate_val > prior.best_metric_value
    )
    if improved:
        return gid, candidate_val, rel
    return prior_best


@dataclass(frozen=True)
class EvaluationRecord:
    """Immutable historical evaluation record persisted under ``evaluations/records/``."""

    eval_seq: int
    eval_id: str
    model_id: str
    generation_id: int
    checkpoint_sha256: str
    dataset_ref_hash: str | None
    metrics: Mapping[str, float]
    recorded_at_utc: str
    format_version: int = 1

    def __post_init__(self) -> None:
        ver = validate_positive_int(self.format_version, "EvaluationRecord.format_version")
        if ver != 1:
            raise UVMCheckpointError(f"Unsupported EvaluationRecord format_version: {ver}.")
        seq = validate_positive_int(self.eval_seq, "EvaluationRecord.eval_seq")
        eid = validate_non_empty_str(self.eval_id, "EvaluationRecord.eval_id")
        mid = validate_non_empty_str(self.model_id, "EvaluationRecord.model_id")
        gid = validate_positive_int(self.generation_id, "EvaluationRecord.generation_id")
        ckpt_sha = _validate_sha256(self.checkpoint_sha256, "EvaluationRecord.checkpoint_sha256")
        ds_hash = (
            None
            if self.dataset_ref_hash is None
            else _validate_sha256(self.dataset_ref_hash, "EvaluationRecord.dataset_ref_hash")
        )
        if not isinstance(self.metrics, Mapping):
            raise UVMConfigError("EvaluationRecord.metrics must be a Mapping.")
        validated_metrics: dict[str, float] = {}
        for k, v in self.metrics.items():
            key = validate_non_empty_str(k, "EvaluationRecord.metrics key")
            fval = _validate_metric_scalar(v, key)
            if fval is None:
                raise UVMConfigError(f"EvaluationRecord.metrics[{key!r}] cannot be None.")
            validated_metrics[key] = fval
        ts = validate_non_empty_str(self.recorded_at_utc, "EvaluationRecord.recorded_at_utc")

        object.__setattr__(self, "format_version", ver)
        object.__setattr__(self, "eval_seq", seq)
        object.__setattr__(self, "eval_id", eid)
        object.__setattr__(self, "model_id", mid)
        object.__setattr__(self, "generation_id", gid)
        object.__setattr__(self, "checkpoint_sha256", ckpt_sha)
        object.__setattr__(self, "dataset_ref_hash", ds_hash)
        object.__setattr__(
            self, "metrics", freeze_value(validated_metrics, "EvaluationRecord.metrics")
        )
        object.__setattr__(self, "recorded_at_utc", ts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "eval_seq": self.eval_seq,
            "eval_id": self.eval_id,
            "model_id": self.model_id,
            "generation_id": self.generation_id,
            "checkpoint_sha256": self.checkpoint_sha256,
            "dataset_ref_hash": self.dataset_ref_hash,
            "metrics": unfreeze_to_json(self.metrics, "EvaluationRecord.metrics"),
            "recorded_at_utc": self.recorded_at_utc,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvaluationRecord:
        if not isinstance(data, Mapping):
            raise UVMCheckpointError(
                f"EvaluationRecord must be Mapping, got {type(data).__name__}."
            )
        allowed = {
            "format_version",
            "eval_seq",
            "eval_id",
            "model_id",
            "generation_id",
            "checkpoint_sha256",
            "dataset_ref_hash",
            "metrics",
            "recorded_at_utc",
        }
        unknown = set(data.keys()) - allowed
        if unknown:
            raise UVMCheckpointError(f"Unknown keys in EvaluationRecord: {sorted(unknown)!r}.")
        for req in (
            "eval_seq",
            "eval_id",
            "model_id",
            "generation_id",
            "checkpoint_sha256",
            "metrics",
            "recorded_at_utc",
        ):
            if req not in data:
                raise UVMCheckpointError(f"EvaluationRecord missing required key {req!r}.")
        return cls(
            format_version=data.get("format_version", 1),
            eval_seq=data["eval_seq"],
            eval_id=data["eval_id"],
            model_id=data["model_id"],
            generation_id=data["generation_id"],
            checkpoint_sha256=data["checkpoint_sha256"],
            dataset_ref_hash=data.get("dataset_ref_hash"),
            metrics=data["metrics"],
            recorded_at_utc=data["recorded_at_utc"],
        )


@dataclass(frozen=True)
class LatestEvaluationPointer:
    """Atomic pointer ``evaluations/latest_evaluation.json`` to newest record."""

    eval_seq: int
    eval_id: str
    record_relpath: str
    generation_id: int
    checkpoint_sha256: str
    updated_at_utc: str

    def __post_init__(self) -> None:
        validate_positive_int(self.eval_seq, "LatestEvaluationPointer.eval_seq")
        validate_non_empty_str(self.eval_id, "LatestEvaluationPointer.eval_id")
        rel = validate_non_empty_str(self.record_relpath, "LatestEvaluationPointer.record_relpath")
        if "\\" in rel or rel.startswith("/") or ".." in Path(rel).parts:
            raise UVMCheckpointError(
                f"LatestEvaluationPointer.record_relpath must be safe relative path, got {rel!r}."
            )
        validate_positive_int(self.generation_id, "LatestEvaluationPointer.generation_id")
        _validate_sha256(self.checkpoint_sha256, "LatestEvaluationPointer.checkpoint_sha256")
        validate_non_empty_str(self.updated_at_utc, "LatestEvaluationPointer.updated_at_utc")

    def to_dict(self) -> dict[str, Any]:
        return {
            "eval_seq": self.eval_seq,
            "eval_id": self.eval_id,
            "record_relpath": self.record_relpath,
            "generation_id": self.generation_id,
            "checkpoint_sha256": self.checkpoint_sha256,
            "updated_at_utc": self.updated_at_utc,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LatestEvaluationPointer:
        if not isinstance(data, Mapping):
            raise UVMCheckpointError(
                f"LatestEvaluationPointer must be Mapping, got {type(data).__name__}."
            )
        allowed = {
            "eval_seq",
            "eval_id",
            "record_relpath",
            "generation_id",
            "checkpoint_sha256",
            "updated_at_utc",
        }
        unknown = set(data.keys()) - allowed
        if unknown:
            raise UVMCheckpointError(
                f"Unknown keys in LatestEvaluationPointer: {sorted(unknown)!r}."
            )
        for req in (
            "eval_seq",
            "eval_id",
            "record_relpath",
            "generation_id",
            "checkpoint_sha256",
            "updated_at_utc",
        ):
            if req not in data:
                raise UVMCheckpointError(
                    f"LatestEvaluationPointer missing required key {req!r}."
                )
        return cls(
            eval_seq=data["eval_seq"],
            eval_id=data["eval_id"],
            record_relpath=data["record_relpath"],
            generation_id=data["generation_id"],
            checkpoint_sha256=data["checkpoint_sha256"],
            updated_at_utc=data["updated_at_utc"],
        )


@dataclass(frozen=True)
class EvaluationRecordView:
    """Resolved evaluation record annotated with live checkpoint availability."""

    record: EvaluationRecord
    generation_available: bool


def resolve_evaluation_view(
    record: EvaluationRecord,
    *,
    checkpoints_dir: Path,
) -> EvaluationRecordView:
    """Verify whether the checkpoint referenced by ``record`` is still intact on disk."""
    gen_dir = checkpoints_dir / generation_dirname(record.generation_id)
    meta_path = gen_dir / "snapshot_meta.json"
    if not meta_path.is_file():
        return EvaluationRecordView(record=record, generation_available=False)
    try:
        meta = GenerationSnapshotMeta.from_dict(
            read_json_file(meta_path, label="snapshot_meta.json")
        )
    except (UVMCheckpointError, UVMConfigError, UVMNumericalError):
        return EvaluationRecordView(record=record, generation_available=False)
    ckpt_file = gen_dir / meta.checkpoint_relpath
    available = (
        meta.generation_id == record.generation_id
        and meta.checkpoint_sha256 == record.checkpoint_sha256
        and ckpt_file.is_file()
    )
    return EvaluationRecordView(record=record, generation_available=available)


@dataclass(frozen=True)
class CompactionReport:
    """Structured result of retention-based generation compaction."""

    kept_generations: tuple[int, ...]
    pruned_generations: tuple[int, ...]
    preserved_pinned: tuple[int, ...]
    reaped_pins: tuple[Path, ...]
    deletions_frozen: bool
    pointer_updated: bool


@dataclass(frozen=True)
class PublicationOutcome:
    """Structured result of committing a staged generation without exception-text parsing."""

    committed: bool
    generation_id: int
    durability_confirmed: bool
    failure_stage: FailureStage
    generation_path: Path | None = None
    error_detail: str | None = None
    compaction_status: CompactionStatus = "not_requested"
    compaction_report: CompactionReport | None = None
    compaction_error: str | None = None


class UVMPublicationError(UVMCheckpointError):
    """Raised when generation publication fails or lacks required durability confirmation."""

    def __init__(self, message: str, *, outcome: PublicationOutcome) -> None:
        super().__init__(message)
        self.outcome = outcome

    @property
    def committed(self) -> bool:
        return self.outcome.committed

    @property
    def generation_id(self) -> int:
        return self.outcome.generation_id

    @property
    def durability_confirmed(self) -> bool:
        return self.outcome.durability_confirmed

    @property
    def failure_stage(self) -> FailureStage:
        return self.outcome.failure_stage


def commit_staged_generation(
    *,
    staged_dir: Path,
    checkpoints_dir: Path,
    snapshot_meta: GenerationSnapshotMeta,
    prior_pointer: CommittedSnapshotPointer | None,
    best_metric_name: str,
    best_metric_mode: Literal["min", "max"],
    strict_durability: bool = True,
    before_pointer_replace_hook: Callable[[Path], None] | None = None,
) -> PublicationOutcome:
    """Atomically promote ``staged_dir`` to ``gen_<N>/`` and update ``committed_snapshot.json``."""
    gid = snapshot_meta.generation_id
    target_gen_dir = checkpoints_dir / generation_dirname(gid)
    pointer_path = checkpoints_dir / "committed_snapshot.json"

    try:
        best_id, best_val, best_rel = select_best_candidate(
            prior_pointer,
            generation_id=gid,
            checkpoint_relpath=f"{generation_dirname(gid)}/{snapshot_meta.checkpoint_relpath}",
            metrics=snapshot_meta.metrics,
            metric_name=best_metric_name,
            mode=best_metric_mode,
        )
        prior_hist = prior_pointer.committed_history if prior_pointer is not None else ()
        next_pointer = CommittedSnapshotPointer(
            model_id=snapshot_meta.model_id,
            committed_generation_id=gid,
            committed_history=prior_hist + (gid,),
            last_checkpoint_relpath=f"{generation_dirname(gid)}/{snapshot_meta.checkpoint_relpath}",
            best_generation_id=best_id,
            best_metric_name=best_metric_name,
            best_metric_mode=best_metric_mode,
            best_metric_value=best_val,
            best_checkpoint_relpath=best_rel,
            binding_hashes=snapshot_meta.binding_hashes,
            updated_at_utc=datetime.now(UTC).isoformat(),
        )
        write_atomic_json(
            staged_dir / "snapshot_meta.json",
            snapshot_meta.to_dict(),
            prefix="snap_meta",
        )
    except Exception as exc:
        outcome = PublicationOutcome(
            committed=False,
            generation_id=gid,
            durability_confirmed=False,
            failure_stage="pre_promotion",
            error_detail=str(exc),
        )
        raise UVMPublicationError(
            f"Generation {gid} failed before promotion: {exc}", outcome=outcome
        ) from exc

    try:
        atomic_rename_dir_no_overwrite(staged_dir, target_gen_dir)
    except Exception as exc:
        outcome = PublicationOutcome(
            committed=False,
            generation_id=gid,
            durability_confirmed=False,
            failure_stage="pre_promotion",
            error_detail=str(exc),
        )
        raise UVMPublicationError(
            f"Generation {gid} directory promotion failed: {exc}", outcome=outcome
        ) from exc

    try:
        if before_pointer_replace_hook is not None:
            before_pointer_replace_hook(target_gen_dir)
        dir_flushed = write_atomic_json(
            pointer_path,
            next_pointer.to_dict(),
            prefix="committed_ptr",
        )
    except Exception as exc:
        outcome = PublicationOutcome(
            committed=False,
            generation_id=gid,
            durability_confirmed=False,
            failure_stage="post_promotion_pre_pointer",
            generation_path=target_gen_dir,
            error_detail=str(exc),
        )
        raise UVMPublicationError(
            f"Generation {gid} promoted to {target_gen_dir} before pointer update failed: {exc}",
            outcome=outcome,
        ) from exc

    if not dir_flushed:
        outcome = PublicationOutcome(
            committed=True,
            generation_id=gid,
            durability_confirmed=False,
            failure_stage="pointer_dir_flush",
            generation_path=target_gen_dir,
            error_detail="Parent directory metadata flush returned unconfirmed (False).",
        )
        if strict_durability:
            raise UVMPublicationError(
                f"Generation {gid} pointer committed, but directory flush could not be confirmed.",
                outcome=outcome,
            )
        return outcome

    return PublicationOutcome(
        committed=True,
        generation_id=gid,
        durability_confirmed=True,
        failure_stage="none",
        generation_path=target_gen_dir,
    )
