"""Immutable evaluation record creation, reading, compaction, and recovery (IMI-2d).

Purpose:
    Manage persistent per-workspace evaluation records under ``evaluations/records/``
    and the atomic ``evaluations/latest_evaluation.json`` pointer using leaf
    ``L_eval`` locks, lock-before-stage temp ownership, non-overwriting file
    promotion, reader pins, and conservative crash recovery.

Public Interfaces:
    - ``EvaluationCompactionReport``
    - ``EvaluationRecoveryReport``
    - ``validate_eval_id``
    - ``record_evaluation``
    - ``read_latest_evaluation_pointer``
    - ``read_evaluation_record``
    - ``open_evaluation_pin``
    - ``verify_evaluation_record``
    - ``resolve_latest_evaluation``
    - ``list_evaluation_records``
    - ``compact_evaluations``
    - ``recover_workspace_evaluations``

Dependencies:
    ``uvm.core.*``, ``uvm.instances._fs``, ``locks``, ``manifests``, ``snapshots``,
    ``workspace``. Never imports IMI-3 orchestration (``ModelInstance`` / factory).

Error Conditions:
    Raises ``UVMCheckpointError`` / ``UVMConfigError`` / ``UVMNumericalError`` /
    ``UVMConcurrencyError`` on corrupt records, invalid metrics, hash mismatches,
    lock contention, or inconsistent pointers without ever overwriting published
    records or silently deleting ambiguous artifacts.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from uvm.core.exceptions import UVMCheckpointError, UVMConfigError, UVMNumericalError
from uvm.core.schema import validate_non_empty_str, validate_positive_int
from uvm.core.specs import DatasetReference
from uvm.instances._fs import (
    atomic_rename_file_no_overwrite,
    idempotent_unlink,
    read_json_file,
    try_fsync_dir,
    write_atomic_json,
)
from uvm.instances.locks import (
    EvaluationLockLease,
    EvaluationPinLease,
    UVMConcurrencyError,
    acquire_evaluation_lock,
    acquire_evaluation_pin,
    acquire_evaluation_read_lock,
    acquire_evaluation_staging_lease,
    acquire_reader_pin,
    cleanup_stale_evaluation_staging,
    probe_evaluation_pins,
    try_acquire_evaluation_lock,
)
from uvm.instances.manifests import (
    EvaluationRecord,
    EvaluationRecordView,
    EvaluationRetentionPolicy,
    LatestEvaluationPointer,
    resolve_evaluation_view,
)
from uvm.instances.snapshots import resolve_committed_generation, verify_generation_snapshot
from uvm.instances.workspace import Workspace

_EVAL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class EvaluationCompactionReport:
    """Structured result of retention-based evaluation record compaction."""

    kept_eval_ids: tuple[str, ...]
    pruned_eval_ids: tuple[str, ...]
    preserved_pinned: tuple[str, ...]
    reaped_pins: tuple[Path, ...]
    deletions_frozen: bool
    corrupt_records: tuple[Path, ...]
    pointer_updated: bool


@dataclass(frozen=True)
class EvaluationRecoveryReport:
    """Structured result of conservative evaluation staging and record recovery."""

    acquired: bool
    skipped_reason: str | None
    removed_temp_files: tuple[Path, ...]
    preserved_ambiguous: tuple[Path, ...]
    corrupt_records: tuple[Path, ...]
    corrupt_latest_pointer: bool
    reaped_pins: tuple[Path, ...]
    orphan_staging_locks_removed: tuple[Path, ...]
    conservative_abort: bool
    diagnostics: tuple[str, ...]


def validate_eval_id(eval_id: Any) -> str:
    """Validate that ``eval_id`` is a safe single-segment evaluation identifier."""
    if not isinstance(eval_id, str) or _EVAL_ID_RE.match(eval_id) is None:
        raise UVMConfigError(
            "eval_id must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$, "
            f"got {eval_id!r}."
        )
    return eval_id


def _validate_workspace_arg(workspace: Any) -> Workspace:
    if not isinstance(workspace, Workspace):
        raise UVMConfigError(
            f"workspace must be a validated Workspace instance, got {type(workspace).__name__}."
        )
    return workspace


def _evaluations_records_dir(ws: Workspace) -> Path:
    return ws.evaluations_dir / "records"


def _latest_evaluation_pointer_path(ws: Workspace) -> Path:
    return ws.evaluations_dir / "latest_evaluation.json"


def _record_relpath(eval_id: str) -> str:
    return f"records/{eval_id}.json"


def _record_path_for_id(ws: Workspace, eval_id: str) -> Path:
    return _evaluations_records_dir(ws) / f"{eval_id}.json"


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _normalize_eval_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    if not isinstance(metrics, Mapping):
        raise UVMConfigError(f"metrics must be a Mapping, got {type(metrics).__name__}.")
    if not metrics:
        raise UVMConfigError("metrics mapping cannot be empty for recorded evaluation.")
    normalized: dict[str, float] = {}
    for raw_k, raw_v in metrics.items():
        key = validate_non_empty_str(raw_k, "evaluation metrics key")
        if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
            raise UVMConfigError(
                f"Evaluation metric {key!r} must be a real numeric scalar, got {raw_v!r}."
            )
        fval = float(raw_v)
        if not math.isfinite(fval):
            raise UVMNumericalError(f"Evaluation metric {key!r} must be finite, got {raw_v!r}.")
        normalized[key] = fval
    return normalized


def _resolve_dataset_ref_hash(
    ws: Workspace,
    *,
    dataset_ref: DatasetReference | None,
    dataset_ref_hash: str | None,
) -> str | None:
    resolved: str | None = None
    if dataset_ref is not None:
        if not isinstance(dataset_ref, DatasetReference):
            raise UVMConfigError(
                f"dataset_ref must be DatasetReference or None, got {type(dataset_ref).__name__}."
            )
        resolved = dataset_ref.spec_hash
    if dataset_ref_hash is not None:
        if not isinstance(dataset_ref_hash, str) or _SHA256_RE.match(dataset_ref_hash) is None:
            raise UVMConfigError(
                "dataset_ref_hash must be a 64-character lowercase SHA-256 hex digest, "
                f"got {dataset_ref_hash!r}."
            )
        if resolved is not None and resolved != dataset_ref_hash:
            raise UVMConfigError(
                f"dataset_ref.spec_hash {resolved!r} conflicts with dataset_ref_hash "
                f"{dataset_ref_hash!r}."
            )
        resolved = dataset_ref_hash
    if resolved is None and ws.model_spec.dataset_reference is not None:
        resolved = ws.model_spec.dataset_reference.spec_hash
    return resolved


def _read_and_validate_record_file(
    ws: Workspace,
    record_path: Path,
    *,
    expected_eval_id: str | None = None,
) -> EvaluationRecord:
    if record_path.is_symlink():
        raise UVMCheckpointError(f"Evaluation record cannot be a symlink: {record_path}")
    if not record_path.is_file():
        raise UVMCheckpointError(f"Evaluation record file missing: {record_path}")
    records_dir = _evaluations_records_dir(ws).resolve()
    if record_path.resolve().parent != records_dir:
        raise UVMCheckpointError(
            f"Evaluation record path escapes evaluations/records/: {record_path}"
        )
    raw = read_json_file(record_path, label=f"evaluation record {record_path.name}")
    rec = EvaluationRecord.from_dict(raw)
    validate_eval_id(rec.eval_id)
    if rec.model_id != ws.model_id:
        raise UVMCheckpointError(
            f"EvaluationRecord model_id mismatch in {record_path.name}: "
            f"expected {ws.model_id!r}, got {rec.model_id!r}."
        )
    expected_name = f"{rec.eval_id}.json"
    if record_path.name != expected_name:
        raise UVMCheckpointError(
            f"EvaluationRecord filename mismatch: expected {expected_name!r}, "
            f"got {record_path.name!r}."
        )
    if expected_eval_id is not None and rec.eval_id != expected_eval_id:
        raise UVMCheckpointError(
            f"EvaluationRecord eval_id mismatch: expected {expected_eval_id!r}, "
            f"got {rec.eval_id!r}."
        )
    return rec


def _validate_pointer_against_record(
    ptr: LatestEvaluationPointer,
    rec: EvaluationRecord,
) -> None:
    expected_rel = _record_relpath(rec.eval_id)
    if (
        ptr.eval_seq != rec.eval_seq
        or ptr.eval_id != rec.eval_id
        or ptr.record_relpath != expected_rel
        or ptr.generation_id != rec.generation_id
        or ptr.checkpoint_sha256 != rec.checkpoint_sha256
    ):
        raise UVMCheckpointError(
            "latest_evaluation.json metadata mismatches target EvaluationRecord "
            f"{rec.eval_id!r}."
        )


def read_latest_evaluation_pointer(workspace: Workspace) -> LatestEvaluationPointer | None:
    """Read and validate ``evaluations/latest_evaluation.json`` if it exists."""
    ws = _validate_workspace_arg(workspace)
    ptr_path = _latest_evaluation_pointer_path(ws)
    if ptr_path.is_symlink():
        raise UVMCheckpointError(f"latest_evaluation.json cannot be a symlink: {ptr_path}")
    if not ptr_path.exists():
        return None
    if not ptr_path.is_file():
        raise UVMCheckpointError(f"latest_evaluation.json is not a regular file: {ptr_path}")
    raw = read_json_file(ptr_path, label="latest_evaluation.json")
    ptr = LatestEvaluationPointer.from_dict(raw)
    validate_eval_id(ptr.eval_id)
    expected_rel = _record_relpath(ptr.eval_id)
    if ptr.record_relpath != expected_rel:
        raise UVMCheckpointError(
            f"latest_evaluation.json record_relpath mismatch: expected {expected_rel!r}, "
            f"got {ptr.record_relpath!r}."
        )
    resolved_target = (ws.evaluations_dir / ptr.record_relpath).resolve()
    if resolved_target.parent != _evaluations_records_dir(ws).resolve():
        raise UVMCheckpointError("latest_evaluation.json record_relpath escapes records/.")
    return ptr


def _scan_published_records(
    ws: Workspace,
) -> tuple[list[tuple[Path, EvaluationRecord]], list[Path]]:
    """Inspect all non-staging entries under ``evaluations/records/`` safely."""
    records_dir = _evaluations_records_dir(ws)
    valid: list[tuple[Path, EvaluationRecord]] = []
    corrupt: list[Path] = []
    if not records_dir.exists():
        return valid, corrupt
    if records_dir.is_symlink() or not records_dir.is_dir():
        corrupt.append(records_dir)
        return valid, corrupt

    for entry in sorted(records_dir.iterdir(), key=lambda p: p.name):
        if entry.name.startswith(".tmp_eval_") or entry.name == ".file_promote.lock":
            continue
        if entry.is_symlink() or not entry.is_file() or entry.suffix != ".json":
            corrupt.append(entry)
            continue
        try:
            rec = _read_and_validate_record_file(ws, entry)
        except (UVMCheckpointError, UVMConfigError, UVMNumericalError):
            corrupt.append(entry)
            continue
        valid.append((entry, rec))

    valid.sort(key=lambda item: (item[1].eval_seq, item[1].eval_id))
    return valid, corrupt


def _write_staged_json_file(staging_path: Path, payload: Mapping[str, Any]) -> None:
    serialized = (
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    fd = os.open(staging_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    closed = False
    try:
        view = memoryview(serialized)
        sent = 0
        while sent < len(view):
            written = os.write(fd, view[sent:])
            if written <= 0:
                raise OSError(f"Short write staging evaluation record {staging_path}.")
            sent += written
        os.fsync(fd)
        os.close(fd)
        closed = True
    except OSError as exc:
        raise UVMCheckpointError(f"Failed staging evaluation record {staging_path}: {exc}") from exc
    finally:
        if not closed:
            with contextlib.suppress(OSError):
                os.close(fd)


def _compact_evaluations_locked(
    ws: Workspace,
    *,
    policy: EvaluationRetentionPolicy,
    explicit_keep_eval_ids: Sequence[str] = (),
) -> EvaluationCompactionReport:
    pin_summary = probe_evaluation_pins(ws.evaluations_dir / "pins")
    explicit_ids: set[str] = {validate_eval_id(eid) for eid in explicit_keep_eval_ids}

    valid_pairs, corrupt_records = _scan_published_records(ws)
    try:
        latest_ptr = read_latest_evaluation_pointer(ws)
    except (UVMCheckpointError, UVMConfigError, UVMNumericalError):
        latest_ptr = None
        ptr_corrupt = True
    else:
        ptr_corrupt = False

    if ptr_corrupt:
        return EvaluationCompactionReport(
            kept_eval_ids=tuple(rec.eval_id for _, rec in valid_pairs),
            pruned_eval_ids=(),
            preserved_pinned=tuple(sorted(pin_summary.live_eval_ids)),
            reaped_pins=pin_summary.reaped_pins,
            deletions_frozen=True,
            corrupt_records=tuple(corrupt_records),
            pointer_updated=False,
        )

    if latest_ptr is None:
        return EvaluationCompactionReport(
            kept_eval_ids=tuple(rec.eval_id for _, rec in valid_pairs),
            pruned_eval_ids=(),
            preserved_pinned=tuple(sorted(pin_summary.live_eval_ids)),
            reaped_pins=pin_summary.reaped_pins,
            deletions_frozen=bool(valid_pairs or corrupt_records or pin_summary.freeze_deletions),
            corrupt_records=tuple(corrupt_records),
            pointer_updated=False,
        )

    records = [rec for _, rec in valid_pairs]
    by_id = {rec.eval_id: (path, rec) for path, rec in valid_pairs}
    latest_pair = by_id.get(latest_ptr.eval_id)
    latest_invalid = latest_pair is None
    if latest_pair is not None:
        try:
            _validate_pointer_against_record(latest_ptr, latest_pair[1])
        except UVMCheckpointError:
            latest_invalid = True

    if pin_summary.freeze_deletions or corrupt_records or latest_invalid:
        return EvaluationCompactionReport(
            kept_eval_ids=tuple(rec.eval_id for rec in records),
            pruned_eval_ids=(),
            preserved_pinned=tuple(sorted(pin_summary.live_eval_ids)),
            reaped_pins=pin_summary.reaped_pins,
            deletions_frozen=True,
            corrupt_records=tuple(corrupt_records),
            pointer_updated=False,
        )

    keep_seqs = set(policy.compute_keep_eval_seqs(records, latest_eval_seq=latest_ptr.eval_seq))
    keep_seqs.add(latest_ptr.eval_seq)
    keep_seqs.update(pin_summary.live_eval_seqs)
    keep_ids = {latest_ptr.eval_id} | set(pin_summary.live_eval_ids) | explicit_ids

    kept_ids: list[str] = []
    pruned_ids: list[str] = []
    for path, rec in valid_pairs:
        if rec.eval_seq in keep_seqs or rec.eval_id in keep_ids:
            kept_ids.append(rec.eval_id)
            continue
        unlink_res = idempotent_unlink(path)
        if unlink_res in ("unlinked", "already_gone"):
            pruned_ids.append(rec.eval_id)
        else:
            kept_ids.append(rec.eval_id)

    if pruned_ids:
        try_fsync_dir(_evaluations_records_dir(ws))

    return EvaluationCompactionReport(
        kept_eval_ids=tuple(kept_ids),
        pruned_eval_ids=tuple(pruned_ids),
        preserved_pinned=tuple(sorted(pin_summary.live_eval_ids)),
        reaped_pins=pin_summary.reaped_pins,
        deletions_frozen=False,
        corrupt_records=(),
        pointer_updated=False,
    )


def record_evaluation(
    workspace: Workspace,
    generation_id: int,
    metrics: Mapping[str, Any],
    *,
    eval_id: str | None = None,
    dataset_ref: DatasetReference | None = None,
    dataset_ref_hash: str | None = None,
    expected_checkpoint_sha256: str | None = None,
    strict_durability: bool = True,
    timeout_seconds: float = 5.0,
    auto_compact: bool = False,
    before_pointer_replace_hook: Callable[[Path], None] | None = None,
) -> EvaluationRecord:
    """Validate, stage non-overwritingly, and publish an immutable evaluation record."""
    ws = _validate_workspace_arg(workspace)
    gid = validate_positive_int(generation_id, "generation_id")
    validated_metrics = _normalize_eval_metrics(metrics)
    resolved_ds_hash = _resolve_dataset_ref_hash(
        ws,
        dataset_ref=dataset_ref,
        dataset_ref_hash=dataset_ref_hash,
    )
    if expected_checkpoint_sha256 is not None and (
        not isinstance(expected_checkpoint_sha256, str)
        or _SHA256_RE.match(expected_checkpoint_sha256) is None
    ):
        raise UVMConfigError(
            "expected_checkpoint_sha256 must be a 64-character lowercase SHA-256 hex digest, "
            f"got {expected_checkpoint_sha256!r}."
        )
    explicit_id = validate_eval_id(eval_id) if eval_id is not None else None

    # Acquire generation L3 pin first, then leaf L_eval(EX), adhering strictly to L3 -> L_eval.
    gen_pin = acquire_reader_pin(
        ws.root,
        resolve_generation_fn=lambda: resolve_committed_generation(ws, selector=gid)[0],
        policy="committed_snapshot",
        timeout_seconds=timeout_seconds,
    )
    try:
        snap_meta = verify_generation_snapshot(ws, gen_pin.generation_id)
        if (
            expected_checkpoint_sha256 is not None
            and snap_meta.checkpoint_sha256 != expected_checkpoint_sha256
        ):
            raise UVMCheckpointError(
                "Generation checkpoint SHA-256 mismatch against expected_checkpoint_sha256: "
                f"{snap_meta.checkpoint_sha256!r} != {expected_checkpoint_sha256!r}."
            )

        with acquire_evaluation_lock(
            ws.root, purpose="record_evaluation", timeout_seconds=timeout_seconds
        ):
            ws.evaluations_dir.mkdir(parents=True, exist_ok=True)
            records_dir = _evaluations_records_dir(ws)
            records_dir.mkdir(parents=True, exist_ok=True)

            latest_ptr = read_latest_evaluation_pointer(ws)
            valid_pairs, corrupt_records = _scan_published_records(ws)
            if corrupt_records:
                raise UVMCheckpointError(
                    "Cannot allocate evaluation sequence while corrupt/ambiguous files exist in "
                    f"evaluations/records/: {[p.name for p in corrupt_records]!r}."
                )

            max_on_disk_seq = max((rec.eval_seq for _, rec in valid_pairs), default=0)
            max_ptr_seq = latest_ptr.eval_seq if latest_ptr is not None else 0
            next_seq = max(max_on_disk_seq, max_ptr_seq) + 1
            now_utc = _utc_now()

            published_record: EvaluationRecord | None = None
            target_path: Path | None = None
            attempts = 1 if explicit_id is not None else 8

            for _ in range(attempts):
                candidate_id = (
                    explicit_id
                    if explicit_id is not None
                    else f"eval_{next_seq:06d}_{uuid.uuid4().hex}"
                )
                candidate_target = _record_path_for_id(ws, candidate_id)
                if candidate_target.exists() or candidate_target.is_symlink():
                    if explicit_id is not None:
                        raise UVMCheckpointError(
                            f"Refusing to overwrite existing evaluation record: {candidate_target}"
                        )
                    continue

                candidate_record = EvaluationRecord(
                    eval_seq=next_seq,
                    eval_id=candidate_id,
                    model_id=ws.model_id,
                    generation_id=gid,
                    checkpoint_sha256=snap_meta.checkpoint_sha256,
                    dataset_ref_hash=resolved_ds_hash,
                    metrics=validated_metrics,
                    recorded_at_utc=now_utc,
                )

                stage_lease = acquire_evaluation_staging_lease(
                    ws.evaluations_dir, eval_id=candidate_id
                )
                try:
                    _write_staged_json_file(stage_lease.staging_path, candidate_record.to_dict())
                    reloaded = EvaluationRecord.from_dict(
                        read_json_file(stage_lease.staging_path, label="staged evaluation record")
                    )
                    if reloaded != candidate_record:
                        raise UVMCheckpointError(
                            f"Staged evaluation record verification mismatch for {candidate_id!r}."
                        )
                    try:
                        atomic_rename_file_no_overwrite(stage_lease.staging_path, candidate_target)
                    except UVMCheckpointError:
                        if explicit_id is not None or (
                            not candidate_target.exists() and not candidate_target.is_symlink()
                        ):
                            raise
                        continue
                finally:
                    if stage_lease.staging_path.exists():
                        idempotent_unlink(stage_lease.staging_path)
                    stage_lease.release()

                published_record = _read_and_validate_record_file(
                    ws, candidate_target, expected_eval_id=candidate_id
                )
                target_path = candidate_target
                break

            if published_record is None or target_path is None:
                raise UVMCheckpointError(
                    "Exhausted evaluation identifier attempts without atomic promotion."
                )

            if latest_ptr is not None and (
                (published_record.eval_seq, published_record.eval_id)
                <= (latest_ptr.eval_seq, latest_ptr.eval_id)
            ):
                raise UVMCheckpointError(
                    "Refusing to regress latest_evaluation.json pointer from "
                    f"({latest_ptr.eval_seq}, {latest_ptr.eval_id!r}) to "
                    f"({published_record.eval_seq}, {published_record.eval_id!r})."
                )

            next_pointer = LatestEvaluationPointer(
                eval_seq=published_record.eval_seq,
                eval_id=published_record.eval_id,
                record_relpath=_record_relpath(published_record.eval_id),
                generation_id=published_record.generation_id,
                checkpoint_sha256=published_record.checkpoint_sha256,
                updated_at_utc=_utc_now(),
            )
            if before_pointer_replace_hook is not None:
                before_pointer_replace_hook(target_path)

            dir_flushed = write_atomic_json(
                _latest_evaluation_pointer_path(ws),
                next_pointer.to_dict(),
                prefix="latest_eval",
            )
            if strict_durability and not dir_flushed:
                raise UVMCheckpointError(
                    f"Evaluation {published_record.eval_id!r} pointer committed, "
                    "but directory flush could not be confirmed."
                )

            if auto_compact:
                _compact_evaluations_locked(
                    ws, policy=ws.manifest.evaluation_retention_policy
                )

            return published_record
    finally:
        gen_pin.release()


def open_evaluation_pin(
    workspace: Workspace,
    eval_id: str | None = None,
    *,
    timeout_seconds: float = 5.0,
) -> tuple[EvaluationRecord, EvaluationPinLease]:
    """Acquire an ``L_eval`` reader pin on ``eval_id`` (or latest) and return validated record."""
    ws = _validate_workspace_arg(workspace)
    requested_id = validate_eval_id(eval_id) if eval_id is not None else None
    resolved_ptr_box: list[LatestEvaluationPointer | None] = [None]

    def _resolve() -> tuple[int, str]:
        if requested_id is None:
            ptr = read_latest_evaluation_pointer(ws)
            if ptr is None:
                raise UVMCheckpointError(
                    f"Workspace {ws.model_id!r} has no latest_evaluation.json pointer yet."
                )
            resolved_ptr_box[0] = ptr
            rec_path = _record_path_for_id(ws, ptr.eval_id)
            rec = _read_and_validate_record_file(ws, rec_path, expected_eval_id=ptr.eval_id)
            _validate_pointer_against_record(ptr, rec)
            return rec.eval_seq, rec.eval_id

        rec_path = _record_path_for_id(ws, requested_id)
        rec = _read_and_validate_record_file(ws, rec_path, expected_eval_id=requested_id)
        return rec.eval_seq, rec.eval_id

    pin = acquire_evaluation_pin(
        ws.root, resolve_record_fn=_resolve, timeout_seconds=timeout_seconds
    )
    try:
        rec = _read_and_validate_record_file(
            ws, _record_path_for_id(ws, pin.eval_id), expected_eval_id=pin.eval_id
        )
        if resolved_ptr_box[0] is not None:
            _validate_pointer_against_record(resolved_ptr_box[0], rec)
        return rec, pin
    except Exception:
        pin.release()
        raise


def read_evaluation_record(
    workspace: Workspace,
    eval_id: str,
    *,
    timeout_seconds: float = 5.0,
) -> EvaluationRecord:
    """Safely pin, read, and validate an evaluation record by ``eval_id``."""
    validated_id = validate_eval_id(eval_id)
    rec, pin = open_evaluation_pin(
        workspace, eval_id=validated_id, timeout_seconds=timeout_seconds
    )
    pin.release()
    return rec


def verify_evaluation_record(
    workspace: Workspace,
    eval_id: str,
    *,
    timeout_seconds: float = 5.0,
) -> EvaluationRecordView:
    """Read, validate, and annotate ``eval_id`` with live checkpoint availability."""
    ws = _validate_workspace_arg(workspace)
    rec, pin = open_evaluation_pin(
        ws, eval_id=validate_eval_id(eval_id), timeout_seconds=timeout_seconds
    )
    try:
        return resolve_evaluation_view(rec, checkpoints_dir=ws.checkpoints_dir)
    finally:
        pin.release()


def resolve_latest_evaluation(
    workspace: Workspace,
    *,
    timeout_seconds: float = 5.0,
) -> EvaluationRecordView | None:
    """Resolve and verify ``evaluations/latest_evaluation.json`` under reader pin."""
    ws = _validate_workspace_arg(workspace)
    ws.evaluations_dir.mkdir(parents=True, exist_ok=True)
    with acquire_evaluation_read_lock(ws.root, timeout_seconds=timeout_seconds):
        ptr = read_latest_evaluation_pointer(ws)
        if ptr is None:
            valid_pairs, corrupt = _scan_published_records(ws)
            if valid_pairs or corrupt:
                raise UVMCheckpointError(
                    "latest_evaluation.json is missing while records exist in "
                    f"{_evaluations_records_dir(ws)}."
                )
            return None

    rec, pin = open_evaluation_pin(ws, eval_id=None, timeout_seconds=timeout_seconds)
    try:
        return resolve_evaluation_view(rec, checkpoints_dir=ws.checkpoints_dir)
    finally:
        pin.release()


def list_evaluation_records(
    workspace: Workspace,
    *,
    timeout_seconds: float = 5.0,
) -> tuple[EvaluationRecordView, ...]:
    """Discover, validate, and return all evaluation records ordered by ``(eval_seq, eval_id)``."""
    ws = _validate_workspace_arg(workspace)
    ws.evaluations_dir.mkdir(parents=True, exist_ok=True)
    with acquire_evaluation_read_lock(ws.root, timeout_seconds=timeout_seconds):
        valid_pairs, corrupt = _scan_published_records(ws)
        if corrupt:
            raise UVMCheckpointError(
                "Corrupt or invalid entries detected in evaluations/records/: "
                f"{[p.name for p in corrupt]!r}."
            )
        ptr = read_latest_evaluation_pointer(ws)
        if ptr is None and valid_pairs:
            raise UVMCheckpointError(
                "latest_evaluation.json is missing while records exist in evaluations/records/."
            )
        if ptr is not None:
            match = next((rec for _, rec in valid_pairs if rec.eval_id == ptr.eval_id), None)
            if match is None:
                raise UVMCheckpointError(
                    f"latest_evaluation.json points to missing record {ptr.eval_id!r}."
                )
            _validate_pointer_against_record(ptr, match)

        return tuple(
            resolve_evaluation_view(rec, checkpoints_dir=ws.checkpoints_dir)
            for _, rec in valid_pairs
        )


def compact_evaluations(
    workspace: Workspace,
    *,
    retention_policy: EvaluationRetentionPolicy | None = None,
    explicit_keep_eval_ids: Sequence[str] = (),
    timeout_seconds: float = 0.0,
) -> EvaluationCompactionReport:
    """Apply ``EvaluationRetentionPolicy`` while protecting latest, pinned, and explicit IDs."""
    ws = _validate_workspace_arg(workspace)
    policy = (
        ws.manifest.evaluation_retention_policy
        if retention_policy is None
        else retention_policy
    )
    if not isinstance(policy, EvaluationRetentionPolicy):
        raise UVMConfigError(
            "retention_policy must be EvaluationRetentionPolicy or None, "
            f"got {type(policy).__name__}."
        )
    if not isinstance(explicit_keep_eval_ids, Sequence) or isinstance(
        explicit_keep_eval_ids, (str, bytes)
    ):
        raise UVMConfigError("explicit_keep_eval_ids must be a sequence of eval IDs.")

    ws.evaluations_dir.mkdir(parents=True, exist_ok=True)
    with acquire_evaluation_lock(
        ws.root, purpose="compact_evaluations", timeout_seconds=timeout_seconds
    ):
        return _compact_evaluations_locked(
            ws,
            policy=policy,
            explicit_keep_eval_ids=explicit_keep_eval_ids,
        )


def recover_workspace_evaluations(
    workspace: Workspace,
    *,
    timeout_seconds: float = 0.0,
) -> EvaluationRecoveryReport:
    """Safely recover abandoned evaluation staging artifacts under ``L_eval`` without rewriting
    or deleting published records or ambiguous/corrupt data.
    """
    ws = _validate_workspace_arg(workspace)
    ws.evaluations_dir.mkdir(parents=True, exist_ok=True)

    lease: EvaluationLockLease | None
    if timeout_seconds > 0.0:
        try:
            lease = acquire_evaluation_lock(
                ws.root, purpose="recover_evaluations", timeout_seconds=timeout_seconds
            )
        except UVMConcurrencyError:
            lease = None
    else:
        lease = try_acquire_evaluation_lock(ws.root, purpose="recover_evaluations")

    if lease is None:
        return EvaluationRecoveryReport(
            acquired=False,
            skipped_reason="active_evaluation_lock",
            removed_temp_files=(),
            preserved_ambiguous=(),
            corrupt_records=(),
            corrupt_latest_pointer=False,
            reaped_pins=(),
            orphan_staging_locks_removed=(),
            conservative_abort=False,
            diagnostics=("Skipped evaluation recovery: evaluations/.evaluation.lock is active.",),
        )

    with lease:
        pin_summary = probe_evaluation_pins(ws.evaluations_dir / "pins")
        staging_report = cleanup_stale_evaluation_staging(ws.evaluations_dir)

        diagnostics: list[str] = []
        valid_pairs, corrupt_records = _scan_published_records(ws)
        for bad_path in corrupt_records:
            diagnostics.append(f"Preserved corrupt or invalid evaluation entry: {bad_path}")
        for unowned_path in staging_report.unowned_preserved:
            diagnostics.append(
                f"Preserved unowned/uncertain staging file conservatively: {unowned_path}"
            )
        if pin_summary.freeze_deletions:
            diagnostics.append("Uncertain evaluation pin metadata detected during recovery.")

        corrupt_latest = False
        try:
            ptr = read_latest_evaluation_pointer(ws)
        except (UVMCheckpointError, UVMConfigError, UVMNumericalError) as exc:
            corrupt_latest = True
            ptr = None
            diagnostics.append(f"Corrupt latest_evaluation.json preserved conservatively: {exc}")

        if not corrupt_latest and ptr is None and valid_pairs:
            corrupt_latest = True
            diagnostics.append(
                "latest_evaluation.json absent while published evaluation records exist; "
                "preserving all records conservatively."
            )
        elif not corrupt_latest and ptr is not None:
            matched = next((rec for _, rec in valid_pairs if rec.eval_id == ptr.eval_id), None)
            if matched is None:
                corrupt_latest = True
                diagnostics.append(
                    f"latest_evaluation.json target {ptr.eval_id!r} missing from records/."
                )
            else:
                try:
                    _validate_pointer_against_record(ptr, matched)
                except UVMCheckpointError as exc:
                    corrupt_latest = True
                    diagnostics.append(
                        f"latest_evaluation.json inconsistent with target record: {exc}"
                    )

        conservative_abort = bool(
            corrupt_records
            or corrupt_latest
            or staging_report.unowned_preserved
            or pin_summary.freeze_deletions
        )
        return EvaluationRecoveryReport(
            acquired=True,
            skipped_reason=None,
            removed_temp_files=staging_report.removed,
            preserved_ambiguous=staging_report.unowned_preserved,
            corrupt_records=tuple(corrupt_records),
            corrupt_latest_pointer=corrupt_latest,
            reaped_pins=pin_summary.reaped_pins,
            orphan_staging_locks_removed=staging_report.orphan_locks_removed,
            conservative_abort=conservative_abort,
            diagnostics=tuple(diagnostics),
        )
