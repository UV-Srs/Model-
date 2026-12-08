"""Immutable generation snapshot publication, loading, compaction, and recovery (IMI-2c).

Purpose:
    Coordinate checkpoint generation staging, cryptographic verification, atomic
    latest/best generation pointer updates, pin-safe compaction with bounded
    ``committed_history``, and conservative crash recovery on top of IMI-2a locks
    and IMI-2b workspaces.

Public Interfaces:
    - ``CompactionReport``
    - ``RecoveryReport``
    - ``parse_generation_dirname``
    - ``read_committed_snapshot``
    - ``resolve_committed_generation``
    - ``verify_generation_snapshot``
    - ``publish_generation_snapshot``
    - ``load_generation_snapshot``
    - ``compact_generations``
    - ``recover_workspace_generations``

Dependencies:
    ``uvm.core.*``, ``uvm.training.*``, ``uvm.instances._fs``, ``locks``,
    ``manifests``, ``workspace``.
    Never imports ``ModelInstance``, ``ModelInstanceFactory``, or ``InstanceScope``.

Error Conditions:
    Raises ``UVMCheckpointError`` / ``UVMPublicationError`` / ``UVMConcurrencyError`` /
    ``UVMConfigError`` on corrupt artifacts, hash mismatches, mid-epoch save
    attempts, lock contention, or invalid recovery states without auto-deleting
    uncertain published generations.
"""

from __future__ import annotations

import math
import re
import shutil
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import torch

from uvm.core.exceptions import UVMCheckpointError, UVMConfigError, UVMNumericalError
from uvm.core.module import UVMModule
from uvm.core.reproducibility import ScopedRNGContext
from uvm.core.sampling import (
    DeterministicBatchLoader,
    DeterministicEpochSampler,
    validate_sampler_state_dict,
)
from uvm.core.schema import (
    unfreeze_to_json,
    validate_non_negative_int,
    validate_positive_int,
)
from uvm.instances._fs import (
    read_json_file,
    sha256_file,
    write_atomic_json,
)
from uvm.instances.locks import (
    UVMConcurrencyError,
    WriterAdmissionLease,
    acquire_compaction_lock,
    acquire_reader_pin,
    acquire_writer_admission,
    probe_pins,
    try_recovery_admission,
)
from uvm.instances.manifests import (
    CommittedSnapshotPointer,
    CompactionReport,
    GenerationSnapshotMeta,
    PublicationOutcome,
    RetentionPolicy,
    UVMPublicationError,
    commit_staged_generation,
    generation_dirname,
    select_best_candidate,
)
from uvm.instances.workspace import Workspace
from uvm.training.checkpoint import load_checkpoint, save_checkpoint
from uvm.training.history import TrainingHistory
from uvm.training.optimizers import Optimizer
from uvm.training.schedulers import LRScheduler

_GEN_DIR_RE = re.compile(r"^gen_([0-9]{6,})$")


@dataclass(frozen=True)
class RecoveryReport:
    """Structured result of conservative generation/staging crash recovery."""

    acquired: bool
    skipped_reason: str | None
    removed_temp_dirs: tuple[Path, ...]
    removed_orphan_generations: tuple[int, ...]
    preserved_generations: tuple[int, ...]
    reaped_pins: tuple[Path, ...]
    conservative_abort: bool
    diagnostics: tuple[str, ...]


def parse_generation_dirname(name: str) -> int | None:
    """Parse ``gen_<06d>`` into a positive integer ID, returning ``None`` otherwise."""
    match = _GEN_DIR_RE.match(name)
    if match is None:
        return None
    gid = int(match.group(1))
    return gid if gid >= 1 and generation_dirname(gid) == name else None


def _scan_generation_dirs(checkpoints_dir: Path) -> dict[int, Path]:
    found: dict[int, Path] = {}
    if not checkpoints_dir.is_dir():
        return found
    for entry in sorted(checkpoints_dir.iterdir(), key=lambda p: p.name):
        if entry.is_symlink() or not entry.is_dir():
            continue
        gid = parse_generation_dirname(entry.name)
        if gid is not None:
            found[gid] = entry
    return found


def _validate_workspace_arg(workspace: Any) -> Workspace:
    if not isinstance(workspace, Workspace):
        raise UVMConfigError(
            f"workspace must be a validated Workspace instance, got {type(workspace).__name__}."
        )
    return workspace


def read_committed_snapshot(workspace: Workspace) -> CommittedSnapshotPointer | None:
    """Read and validate ``checkpoints/committed_snapshot.json`` if it exists."""
    ws = _validate_workspace_arg(workspace)
    ptr_path = ws.checkpoints_dir / "committed_snapshot.json"
    if ptr_path.is_symlink():
        raise UVMCheckpointError(f"committed_snapshot.json cannot be a symlink: {ptr_path}")
    if not ptr_path.exists():
        return None
    if not ptr_path.is_file():
        raise UVMCheckpointError(f"committed_snapshot.json is not a regular file: {ptr_path}")
    raw = read_json_file(ptr_path, label="committed_snapshot.json")
    pointer = CommittedSnapshotPointer.from_dict(raw)
    if pointer.model_id != ws.model_id:
        raise UVMCheckpointError(
            f"committed_snapshot.json model_id mismatch: expected {ws.model_id!r}, "
            f"got {pointer.model_id!r}."
        )
    if not pointer.binding_hashes.matches(ws.binding_hashes):
        raise UVMCheckpointError(
            "committed_snapshot.json binding_hashes mismatch workspace manifest."
        )
    return pointer


def _prepare_epoch_boundary_sampler_state(
    sampler: (
        DeterministicEpochSampler | DeterministicBatchLoader | Mapping[str, Any] | None
    ),
    *,
    completed_epoch: int,
    mid_epoch: bool,
) -> dict[str, Any] | None:
    if mid_epoch:
        raise UVMCheckpointError(
            "Mid-epoch generation checkpointing is unsupported; commit at epoch boundaries only."
        )
    if sampler is None:
        return None
    if isinstance(sampler, (DeterministicEpochSampler, DeterministicBatchLoader)):
        raw: Any = sampler.state_dict()
    elif isinstance(sampler, Mapping):
        raw = dict(sampler)
    else:
        raise UVMConfigError(
            "sampler must be DeterministicEpochSampler, DeterministicBatchLoader, "
            f"Mapping, or None; got {type(sampler).__name__}."
        )
    parsed = validate_sampler_state_dict(raw)
    cursor = parsed["epoch"]
    if completed_epoch == 0:
        if cursor != 0:
            raise UVMCheckpointError(
                f"Initial completed_epoch=0 requires sampler epoch 0, got {cursor}."
            )
    elif cursor not in (completed_epoch - 1, completed_epoch):
        raise UVMCheckpointError(
            f"Sampler cursor {cursor} is inconsistent with completed_epoch={completed_epoch}; "
            "mid-epoch or mismatched sampler resume state is rejected."
        )
    # Synthesize the post-epoch copy without mutating caller's live sampler instance.
    synthesized = dict(parsed)
    synthesized["epoch"] = completed_epoch
    return synthesized


def _check_finite_floats(value: Any, path: str) -> None:
    """Reject non-finite floats (NaN/Inf) with ``UVMNumericalError`` before JSON freezing."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise UVMNumericalError(f"Non-finite float {value!r} at {path!r}.")
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            _check_finite_floats(v, f"{path}.{k}")
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for idx, item in enumerate(value):
            _check_finite_floats(item, f"{path}[{idx}]")


def _normalize_metrics_for_publication(
    metrics: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Validate and JSON-normalize snapshot metrics, flagging NaN/Inf as numerical errors."""
    if metrics is None:
        return {}
    if not isinstance(metrics, Mapping):
        raise UVMConfigError(f"metrics must be a Mapping or None, got {type(metrics).__name__}.")
    _check_finite_floats(metrics, "metrics")
    normalized = unfreeze_to_json(metrics, "metrics")
    if not isinstance(normalized, dict):
        raise UVMConfigError("metrics must normalize to a JSON dict.")
    return normalized


def resolve_committed_generation(
    workspace: Workspace,
    *,
    selector: Literal["last", "best"] | int = "last",
) -> tuple[int, CommittedSnapshotPointer]:
    """Resolve ``selector`` (``'last'``, ``'best'``, or explicit int) against committed state."""
    ws = _validate_workspace_arg(workspace)
    pointer = read_committed_snapshot(ws)
    if pointer is None:
        raise UVMCheckpointError(
            f"Workspace {ws.model_id!r} has no committed generation snapshots yet."
        )

    if selector == "last":
        target_gid = pointer.committed_generation_id
    elif selector == "best":
        if pointer.best_generation_id is None:
            raise UVMCheckpointError(
                f"Workspace {ws.model_id!r} has no recorded best_generation_id "
                f"(metric {pointer.best_metric_name!r})."
            )
        target_gid = pointer.best_generation_id
    elif not isinstance(selector, bool) and isinstance(selector, int) and selector >= 1:
        if selector not in pointer.committed_history:
            raise UVMCheckpointError(
                f"Generation {selector} is not committed in {ws.model_id!r} "
                "(missing, pruned, or uncommitted promoted orphan)."
            )
        target_gid = selector
    else:
        raise UVMConfigError(
            f"Invalid generation selector {selector!r}; expected 'last', 'best', or int >= 1."
        )

    gen_dir = ws.checkpoints_dir / generation_dirname(target_gid)
    if gen_dir.is_symlink() or not gen_dir.is_dir():
        raise UVMCheckpointError(
            f"Committed generation {target_gid} directory is missing or invalid: {gen_dir}"
        )
    return target_gid, pointer


def verify_generation_snapshot(
    workspace: Workspace,
    generation_id: int,
) -> GenerationSnapshotMeta:
    """Read and cryptographically verify a committed generation's immutable artifacts."""
    ws = _validate_workspace_arg(workspace)
    gid = validate_positive_int(generation_id, "generation_id")
    pointer = read_committed_snapshot(ws)
    if pointer is None or gid not in pointer.committed_history:
        raise UVMCheckpointError(
            f"Generation {gid} is not in committed_history for workspace {ws.model_id!r}."
        )

    gen_dir = ws.checkpoints_dir / generation_dirname(gid)
    if gen_dir.is_symlink() or not gen_dir.is_dir():
        raise UVMCheckpointError(f"Generation directory missing or symlink: {gen_dir}")

    meta_path = gen_dir / "snapshot_meta.json"
    if meta_path.is_symlink() or not meta_path.is_file():
        raise UVMCheckpointError(f"Generation snapshot_meta.json missing: {meta_path}")
    meta = GenerationSnapshotMeta.from_dict(read_json_file(meta_path, label="snapshot_meta.json"))
    if meta.model_id != ws.model_id:
        raise UVMCheckpointError(
            f"snapshot_meta model_id mismatch: expected {ws.model_id!r}, got {meta.model_id!r}."
        )
    if meta.generation_id != gid:
        raise UVMCheckpointError(
            f"snapshot_meta generation_id mismatch: expected {gid}, got {meta.generation_id}."
        )
    if not meta.binding_hashes.matches(ws.binding_hashes):
        raise UVMCheckpointError(
            "snapshot_meta binding_hashes do not match workspace manifest."
        )

    ckpt_path = gen_dir / meta.checkpoint_relpath
    hist_path = gen_dir / meta.history_relpath
    gen_resolved = gen_dir.resolve()
    if ckpt_path.resolve().parent != gen_resolved or hist_path.resolve().parent != gen_resolved:
        raise UVMCheckpointError("snapshot_meta relative artifact path escapes generation dir.")
    if ckpt_path.is_symlink() or not ckpt_path.is_file():
        raise UVMCheckpointError(f"Generation checkpoint missing or symlink: {ckpt_path}")
    if hist_path.is_symlink() or not hist_path.is_file():
        raise UVMCheckpointError(f"Generation history missing or symlink: {hist_path}")

    if sha256_file(ckpt_path) != meta.checkpoint_sha256:
        raise UVMCheckpointError(
            f"Checkpoint SHA-256 mismatch in {gen_dir}: file may be corrupt or tampered."
        )
    if sha256_file(hist_path) != meta.history_sha256:
        raise UVMCheckpointError(
            f"History SHA-256 mismatch in {gen_dir}: file may be corrupt or tampered."
        )
    return meta


def publish_generation_snapshot(
    workspace: Workspace,
    model: UVMModule,
    *,
    optimizer: Optimizer | None = None,
    scheduler: LRScheduler | None = None,
    epoch: int = 0,
    global_step: int = 0,
    metrics: Mapping[str, Any] | None = None,
    history: TrainingHistory | None = None,
    callbacks: Any | None = None,
    rng_state: Mapping[str, Any] | None = None,
    scoped_rng_state: ScopedRNGContext | Mapping[str, Any] | None = None,
    sampler: (
        DeterministicEpochSampler | DeterministicBatchLoader | Mapping[str, Any] | None
    ) = None,
    mid_epoch: bool = False,
    strict_durability: bool = True,
    writer_lease: WriterAdmissionLease | None = None,
    timeout_seconds: float = 0.0,
    auto_compact: bool = False,
    before_pointer_replace_hook: Callable[[Path], None] | None = None,
) -> PublicationOutcome:
    """Stage, validate, and atomically publish a new immutable checkpoint generation."""
    ws = _validate_workspace_arg(workspace)
    ep = validate_non_negative_int(epoch, "epoch")
    gs = validate_non_negative_int(global_step, "global_step")
    if history is not None and not isinstance(history, TrainingHistory):
        raise UVMConfigError(
            f"history must be TrainingHistory or None, got {type(history).__name__}."
        )
    synthesized_sampler = _prepare_epoch_boundary_sampler_state(
        sampler,
        completed_epoch=ep,
        mid_epoch=mid_epoch,
    )
    if metrics is not None and not isinstance(metrics, Mapping):
        raise UVMConfigError(f"metrics must be a Mapping or None, got {type(metrics).__name__}.")

    if writer_lease is not None:
        if writer_lease.ws_dir != ws.root:
            raise UVMConfigError(
                f"writer_lease targets {writer_lease.ws_dir}, expected workspace {ws.root}."
            )
        owned_lease: WriterAdmissionLease | None = None
        active_lease = writer_lease
    else:
        owned_lease = acquire_writer_admission(
            ws.root,
            purpose="publish_generation",
            timeout_seconds=timeout_seconds,
        )
        active_lease = owned_lease

    ckpts_dir = ws.checkpoints_dir
    ckpts_dir.mkdir(parents=True, exist_ok=True)
    staged_dir: Path | None = None
    try:
        pointer_pre = read_committed_snapshot(ws)
        existing_dirs = _scan_generation_dirs(ckpts_dir)
        max_existing = max(existing_dirs.keys(), default=0)
        max_committed = pointer_pre.committed_generation_id if pointer_pre is not None else 0
        next_gid = max(max_committed, max_existing) + 1

        try:
            metrics_payload = _normalize_metrics_for_publication(metrics)
            select_best_candidate(
                pointer_pre,
                generation_id=next_gid,
                checkpoint_relpath=f"{generation_dirname(next_gid)}/model.pt",
                metrics=metrics_payload,
                metric_name=ws.manifest.best_metric_name,
                mode=ws.manifest.best_metric_mode,
            )
        except Exception as exc:
            raise UVMPublicationError(
                f"Generation {next_gid} failed metric validation before staging: {exc}",
                outcome=PublicationOutcome(
                    committed=False,
                    generation_id=next_gid,
                    durability_confirmed=False,
                    failure_stage="pre_promotion",
                    error_detail=str(exc),
                ),
            ) from exc

        staged_dir = ckpts_dir / f".tmp_gen_{next_gid:06d}_{uuid.uuid4().hex[:10]}"
        staged_dir.mkdir(parents=False, exist_ok=False)

        history_obj = TrainingHistory() if history is None else history
        hist_path = staged_dir / "training_history.json"
        write_atomic_json(hist_path, history_obj.to_dict(), prefix="gen_hist")

        arch_cfg = dict(
            unfreeze_to_json(ws.model_spec.architecture_config, "architecture_config")
        )
        ckpt_path = staged_dir / "model.pt"
        save_checkpoint(
            ckpt_path,
            model,
            model_id=ws.model_id,
            task=ws.identity.task_type,
            architecture_name=ws.model_spec.architecture_name,
            architecture_config=arch_cfg,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=ep,
            global_step=gs,
            metrics=metrics_payload,
            history=history_obj,
            callbacks=callbacks,
            rng_state=rng_state,
            training_config=(
                ws.model_spec.training_spec.to_dict()
                if ws.model_spec.training_spec is not None
                else None
            ),
            extra_metadata={"generation_id": next_gid},
            instance_binding=ws.binding_hashes,
            scoped_rng_state=scoped_rng_state,
            sampler_state=synthesized_sampler,
        )

        snap_meta = GenerationSnapshotMeta(
            model_id=ws.model_id,
            generation_id=next_gid,
            epoch=ep,
            global_step=gs,
            checkpoint_relpath="model.pt",
            checkpoint_sha256=sha256_file(ckpt_path),
            history_relpath="training_history.json",
            history_sha256=sha256_file(hist_path),
            binding_hashes=ws.binding_hashes,
            metrics=metrics_payload,
            created_at_utc=_utc_now(),
        )

        with active_lease.acquire_generation_commit_lock(timeout_seconds=max(timeout_seconds, 5.0)):
            prior_latest = read_committed_snapshot(ws)
            outcome = commit_staged_generation(
                staged_dir=staged_dir,
                checkpoints_dir=ckpts_dir,
                snapshot_meta=snap_meta,
                prior_pointer=prior_latest,
                best_metric_name=ws.manifest.best_metric_name,
                best_metric_mode=ws.manifest.best_metric_mode,
                strict_durability=strict_durability,
                before_pointer_replace_hook=before_pointer_replace_hook,
            )
    finally:
        if staged_dir is not None and staged_dir.exists():
            shutil.rmtree(staged_dir, ignore_errors=True)
        if owned_lease is not None:
            owned_lease.release()

    if auto_compact and outcome.committed:
        try:
            compaction_report = compact_generations(ws, timeout_seconds=timeout_seconds)
        except (UVMConcurrencyError, UVMCheckpointError, UVMConfigError, OSError) as exc:
            return replace(
                outcome,
                compaction_status="failed",
                compaction_report=None,
                compaction_error=f"{type(exc).__name__}: {exc}",
            )
        return replace(
            outcome,
            compaction_status=(
                "skipped_frozen" if compaction_report.deletions_frozen else "succeeded"
            ),
            compaction_report=compaction_report,
            compaction_error=None,
        )
    return outcome


def _utc_now() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat()


def load_generation_snapshot(
    workspace: Workspace,
    model: UVMModule,
    *,
    selector: Literal["last", "best"] | int = "last",
    optimizer: Optimizer | None = None,
    scheduler: LRScheduler | None = None,
    callbacks: Any | None = None,
    scoped_rng_context: ScopedRNGContext | None = None,
    require_exact_device_rng: bool | None = None,
    sampler: DeterministicEpochSampler | DeterministicBatchLoader | Any | None = None,
    device: str | torch.device | None = None,
    strict: bool = True,
    restore_rng: bool = False,
    allow_partial_cuda_rng_restore: bool = False,
    snapshot_policy: Literal["require_unlocked", "committed_snapshot"] = "require_unlocked",
    timeout_seconds: float = 5.0,
) -> dict[str, Any]:
    """Resolve, pin, cryptographically verify, and load a committed generation safely."""
    ws = _validate_workspace_arg(workspace)
    pin = acquire_reader_pin(
        ws.root,
        resolve_generation_fn=lambda: resolve_committed_generation(ws, selector=selector)[0],
        policy=snapshot_policy,
        timeout_seconds=timeout_seconds,
    )
    try:
        meta = verify_generation_snapshot(ws, pin.generation_id)
        gen_dir = ws.checkpoints_dir / generation_dirname(pin.generation_id)
        ckpt_path = gen_dir / meta.checkpoint_relpath
        arch_cfg = dict(
            unfreeze_to_json(ws.model_spec.architecture_config, "architecture_config")
        )
        payload = load_checkpoint(
            ckpt_path,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            callbacks=callbacks,
            expected_architecture_config=arch_cfg,
            expected_task=ws.identity.task_type,
            expected_instance_binding=ws.binding_hashes,
            scoped_rng_context=scoped_rng_context,
            require_exact_device_rng=require_exact_device_rng,
            sampler=sampler,
            device=device,
            strict=strict,
            restore_rng=restore_rng,
            allow_partial_cuda_rng_restore=allow_partial_cuda_rng_restore,
        )
        payload["generation_id"] = pin.generation_id
        payload["snapshot_meta"] = meta
        return payload
    finally:
        pin.release()


def compact_generations(
    workspace: Workspace,
    *,
    retention_policy: RetentionPolicy | None = None,
    timeout_seconds: float = 0.0,
) -> CompactionReport:
    """Safely prune unpinned historical committed generations and bound ``committed_history``.

    Never deletes ``committed_generation_id``, active-pinned generations, or any
    generation when pin ownership or lock state is uncertain.
    """
    ws = _validate_workspace_arg(workspace)
    policy = (
        ws.manifest.retention_policy if retention_policy is None else retention_policy
    )
    if not isinstance(policy, RetentionPolicy):
        raise UVMConfigError(
            f"retention_policy must be RetentionPolicy or None, got {type(policy).__name__}."
        )

    with acquire_compaction_lock(ws.root, timeout_seconds=timeout_seconds):
        pin_summary = probe_pins(ws.pins_dir)
        on_disk = _scan_generation_dirs(ws.checkpoints_dir)
        try:
            pointer = read_committed_snapshot(ws)
        except (UVMCheckpointError, UVMConfigError, UVMNumericalError):
            return CompactionReport(
                kept_generations=tuple(sorted(on_disk.keys())),
                pruned_generations=(),
                preserved_pinned=tuple(sorted(pin_summary.live_generation_ids)),
                reaped_pins=pin_summary.reaped_pins,
                deletions_frozen=True,
                pointer_updated=False,
            )

        if pointer is None:
            return CompactionReport(
                kept_generations=tuple(sorted(on_disk.keys())),
                pruned_generations=(),
                preserved_pinned=tuple(sorted(pin_summary.live_generation_ids)),
                reaped_pins=pin_summary.reaped_pins,
                deletions_frozen=bool(on_disk) or pin_summary.freeze_deletions,
                pointer_updated=False,
            )

        keep_set = policy.compute_keep_set(
            committed_generation_id=pointer.committed_generation_id,
            committed_history=pointer.committed_history,
            best_generation_id=pointer.best_generation_id,
            live_pinned_ids=pin_summary.live_generation_ids,
            freeze_deletions=pin_summary.freeze_deletions,
        )
        if keep_set is None:
            return CompactionReport(
                kept_generations=tuple(sorted(on_disk.keys())),
                pruned_generations=(),
                preserved_pinned=tuple(sorted(pin_summary.live_generation_ids)),
                reaped_pins=pin_summary.reaped_pins,
                deletions_frozen=True,
                pointer_updated=False,
            )

        prunable_committed = sorted(
            gid
            for gid in on_disk
            if gid <= pointer.committed_generation_id
            and gid != pointer.committed_generation_id
            and gid not in keep_set
        )
        pointer_updated = False
        if prunable_committed:
            # Update committed_snapshot.json BEFORE removing generation directories so
            # committed_history and best_generation_id never dangle over deleted dirs.
            pruned_from_history = set(prunable_committed) & set(pointer.committed_history)
            if pruned_from_history or (
                pointer.best_generation_id is not None
                and pointer.best_generation_id in prunable_committed
            ):
                next_pointer = pointer.with_pruned_history(set(prunable_committed))
                write_atomic_json(
                    ws.checkpoints_dir / "committed_snapshot.json",
                    next_pointer.to_dict(),
                    prefix="compact_ptr",
                )
                pointer_updated = True
            for gid in prunable_committed:
                target_dir = on_disk.get(gid)
                if target_dir is not None and target_dir.exists():
                    shutil.rmtree(target_dir)

        remaining_dirs = sorted(_scan_generation_dirs(ws.checkpoints_dir).keys())
        return CompactionReport(
            kept_generations=tuple(remaining_dirs),
            pruned_generations=tuple(gid for gid in prunable_committed if gid in on_disk),
            preserved_pinned=tuple(sorted(pin_summary.live_generation_ids)),
            reaped_pins=pin_summary.reaped_pins,
            deletions_frozen=False,
            pointer_updated=pointer_updated,
        )


def recover_workspace_generations(workspace: Workspace) -> RecoveryReport:
    """Conservatively clean incomplete staging/promoted-orphan artifacts under ``L0+L1+L2``.

    Never deletes committed generations, live-pinned generations, or any published
    generation when ``committed_snapshot.json`` is missing or corrupt.
    """
    ws = _validate_workspace_arg(workspace)
    lease = try_recovery_admission(ws.root)
    if lease is None:
        return RecoveryReport(
            acquired=False,
            skipped_reason="active_locks_or_pins",
            removed_temp_dirs=(),
            removed_orphan_generations=(),
            preserved_generations=tuple(sorted(_scan_generation_dirs(ws.checkpoints_dir).keys())),
            reaped_pins=(),
            conservative_abort=False,
            diagnostics=("Skipped recovery: active writer, reader, compactor, or uncertain pin.",),
        )

    with lease:
        ckpts_dir = ws.checkpoints_dir
        removed_temps: list[Path] = []
        if ckpts_dir.is_dir():
            for entry in sorted(ckpts_dir.iterdir(), key=lambda p: p.name):
                if entry.name.startswith(".tmp_gen_") and entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                    removed_temps.append(entry)

        on_disk = _scan_generation_dirs(ckpts_dir)
        diagnostics: list[str] = []
        try:
            pointer = read_committed_snapshot(ws)
        except (UVMCheckpointError, UVMConfigError, UVMNumericalError) as exc:
            diagnostics.append(f"Corrupt committed_snapshot.json preserved on disk: {exc}")
            return RecoveryReport(
                acquired=True,
                skipped_reason=None,
                removed_temp_dirs=tuple(removed_temps),
                removed_orphan_generations=(),
                preserved_generations=tuple(sorted(on_disk.keys())),
                reaped_pins=lease.pin_summary.reaped_pins,
                conservative_abort=True,
                diagnostics=tuple(diagnostics),
            )

        if pointer is None:
            if on_disk:
                diagnostics.append(
                    "committed_snapshot.json absent while generation directories exist; "
                    "preserving all existing gen_* directories conservatively."
                )
            return RecoveryReport(
                acquired=True,
                skipped_reason=None,
                removed_temp_dirs=tuple(removed_temps),
                removed_orphan_generations=(),
                preserved_generations=tuple(sorted(on_disk.keys())),
                reaped_pins=lease.pin_summary.reaped_pins,
                conservative_abort=bool(on_disk),
                diagnostics=tuple(diagnostics),
            )

        # Only promoted-but-never-committed generations strictly above committed_generation_id
        # are safe orphans to remove; all committed historical generations are preserved.
        removed_orphans: list[int] = []
        for gid, gen_dir in sorted(on_disk.items()):
            if gid > pointer.committed_generation_id and gid not in pointer.committed_history:
                shutil.rmtree(gen_dir)
                removed_orphans.append(gid)

        remaining = tuple(sorted(_scan_generation_dirs(ckpts_dir).keys()))
        return RecoveryReport(
            acquired=True,
            skipped_reason=None,
            removed_temp_dirs=tuple(removed_temps),
            removed_orphan_generations=tuple(removed_orphans),
            preserved_generations=remaining,
            reaped_pins=lease.pin_summary.reaped_pins,
            conservative_abort=False,
            diagnostics=tuple(diagnostics),
        )
