"""Unit tests for IMI-2a filesystem primitives, process identity, and manifests."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from uvm.core import (
    ClassVocabulary,
    ModelSpec,
    OutputSchema,
    UVMCheckpointError,
    UVMConfigError,
    UVMNumericalError,
)
from uvm.instances import (
    CommittedSnapshotPointer,
    EvaluationRecord,
    EvaluationRetentionPolicy,
    GenerationSnapshotMeta,
    PublicationOutcome,
    RetentionPolicy,
    UVMPublicationError,
    WorkspaceManifest,
    commit_staged_generation,
    resolve_evaluation_view,
    select_best_candidate,
)
from uvm.instances._fs import (
    atomic_rename_dir_no_overwrite,
    atomic_replace_file,
    idempotent_unlink,
    read_json_file,
    sha256_file,
    try_fsync_dir,
    write_atomic_bytes,
    write_atomic_json,
)
from uvm.instances._proc import (
    OwnerLiveness,
    ProcessIdentity,
    current_process_identity,
    inspect_pid_ownership,
)


def _sample_spec() -> ModelSpec:
    vocab = ClassVocabulary(("cat", "dog"))
    schema = OutputSchema(
        task_type="classification",
        output_kind="categorical",
        fields=("logits",),
        schema_version=1,
    )
    return ModelSpec(
        architecture_name="uvm_mnist_cnn",
        architecture_config={"num_classes": len(vocab.classes), "hidden": 16},
        output_schema=schema,
        task_type="classification",
    )


@pytest.mark.unit
def test_atomic_fs_json_and_dir_promotion(tmp_path: Path) -> None:
    target = tmp_path / "meta.json"
    write_atomic_json(target, {"a": 1, "b": "ok"})
    assert read_json_file(target) == {"a": 1, "b": "ok"}
    assert len(sha256_file(target)) == 64

    with pytest.raises(UVMCheckpointError):
        write_atomic_json(target, {"bad": float("nan")})

    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"x": NaN}', encoding="utf-8")
    with pytest.raises(UVMCheckpointError):
        read_json_file(bad_json)

    src_dir = tmp_path / ".tmp_gen"
    src_dir.mkdir()
    (src_dir / "payload.txt").write_text("hi", encoding="utf-8")
    dst_dir = tmp_path / "gen_000001"
    atomic_rename_dir_no_overwrite(src_dir, dst_dir)
    assert (dst_dir / "payload.txt").read_text(encoding="utf-8") == "hi"

    # Existing non-empty destination directory fails and preserves both source and target.
    dup_src = tmp_path / ".tmp_gen_dup"
    dup_src.mkdir()
    (dup_src / "new.txt").write_text("new", encoding="utf-8")
    with pytest.raises(UVMCheckpointError, match="already exists"):
        atomic_rename_dir_no_overwrite(dup_src, dst_dir)
    assert (dup_src / "new.txt").read_text(encoding="utf-8") == "new"
    assert (dst_dir / "payload.txt").read_text(encoding="utf-8") == "hi"

    # Existing EMPTY destination directory also fails without overwrite and preserves source.
    empty_dst = tmp_path / "empty_existing_dir"
    empty_dst.mkdir()
    with pytest.raises(UVMCheckpointError, match="already exists"):
        atomic_rename_dir_no_overwrite(dup_src, empty_dst)
    assert (dup_src / "new.txt").read_text(encoding="utf-8") == "new"
    assert list(empty_dst.iterdir()) == []


@pytest.mark.unit
def test_sha256_write_atomic_bytes_fsync_and_replace_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = b"\x00\x01uvm-exact-payload\xff"
    blob_path = tmp_path / "sub" / "blob.bin"
    dir_flushed = write_atomic_bytes(blob_path, raw)
    assert isinstance(dir_flushed, bool)
    assert blob_path.read_bytes() == raw
    assert sha256_file(blob_path) == hashlib.sha256(raw).hexdigest()

    with pytest.raises(UVMCheckpointError):
        sha256_file(tmp_path / "missing.bin")

    assert isinstance(try_fsync_dir(blob_path.parent), bool)
    assert try_fsync_dir(tmp_path / "nonexistent_dir") is False

    # Simulated transient Windows sharing violation retry during atomic_replace_file.
    src_f = tmp_path / "replace_src.tmp"
    dst_f = tmp_path / "replace_dst.txt"
    src_f.write_text("v2", encoding="utf-8")
    real_replace = os.replace
    attempts = {"count": 0}

    def _flaky_replace(s: Path, d: Path) -> None:
        attempts["count"] += 1
        if attempts["count"] <= 2:
            err = PermissionError(32, "Sharing violation")
            err.winerror = 32
            raise err
        real_replace(s, d)

    monkeypatch.setattr(os, "name", "nt")
    monkeypatch.setattr(os, "replace", _flaky_replace)
    atomic_replace_file(src_f, dst_f, max_retries=4, base_delay_seconds=0.001)
    assert attempts["count"] == 3
    assert dst_f.read_text(encoding="utf-8") == "v2"

    # Exhausting retries fails loudly with UVMCheckpointError.
    src_f2 = tmp_path / "replace_src2.tmp"
    src_f2.write_text("v3", encoding="utf-8")

    def _always_fail(_s: Path, _d: Path) -> None:
        err = PermissionError(5, "Access denied")
        err.winerror = 5
        raise err

    monkeypatch.setattr(os, "replace", _always_fail)
    with pytest.raises(UVMCheckpointError, match="Failed atomic file replace"):
        atomic_replace_file(src_f2, dst_f, max_retries=2, base_delay_seconds=0.001)


@pytest.mark.unit
def test_idempotent_unlink_handles_missing_and_windows_deferral(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file_path = tmp_path / "temp.pin"
    file_path.write_text("x", encoding="utf-8")
    assert idempotent_unlink(file_path) == "unlinked"
    assert idempotent_unlink(file_path) == "already_gone"

    if os.name == "nt":
        err = PermissionError(13, "Access is denied")
        err.winerror = 5
        monkeypatch.setattr(os, "unlink", lambda _p: (_ for _ in ()).throw(err))
        assert idempotent_unlink(tmp_path / "raced.pin") == "deferred_permission"


@pytest.mark.unit
def test_process_identity_and_pid_reuse_detection() -> None:
    me = current_process_identity()
    assert me.pid == os.getpid()
    assert inspect_pid_ownership(me) == OwnerLiveness.ALIVE

    exited = subprocess.run([sys.executable, "-c", "pass"], check=True)
    assert exited.returncode == 0
    exited_proc = subprocess.Popen([sys.executable, "-c", "pass"])
    dead_pid = exited_proc.pid
    exited_proc.wait(timeout=10)
    dead = ProcessIdentity(pid=dead_pid, hostname=me.hostname, process_start_id=None)
    assert inspect_pid_ownership(dead) == OwnerLiveness.DEAD

    remote = ProcessIdentity(
        pid=me.pid, hostname=f"{me.hostname}.remote-node", process_start_id=me.process_start_id
    )
    assert inspect_pid_ownership(remote) == OwnerLiveness.REMOTE_HOST

    if me.process_start_id is not None:
        reused = ProcessIdentity(
            pid=me.pid,
            hostname=me.hostname,
            process_start_id="wrong_start_id",
        )
        assert inspect_pid_ownership(reused) == OwnerLiveness.PID_REUSED

    no_start = ProcessIdentity(pid=me.pid, hostname=me.hostname, process_start_id=None)
    assert inspect_pid_ownership(no_start) == OwnerLiveness.UNCERTAIN

    with pytest.raises(UVMConfigError):
        ProcessIdentity(pid=True, hostname=me.hostname)  # type: ignore[arg-type]


@pytest.mark.unit
def test_retention_and_workspace_manifest_integrity(tmp_path: Path) -> None:
    with pytest.raises(UVMConfigError):
        RetentionPolicy(keep_pinned=False)

    policy = RetentionPolicy(keep_last_n=2, keep_best=True, keep_explicit_ids=(1,))
    assert (
        policy.compute_keep_set(
            committed_generation_id=5,
            committed_history=(1, 2, 3, 4, 5),
            best_generation_id=2,
            live_pinned_ids={3},
            freeze_deletions=True,
        )
        is None
    )
    assert policy.compute_keep_set(
        committed_generation_id=5,
        committed_history=(1, 2, 3, 4, 5),
        best_generation_id=2,
        live_pinned_ids={3},
        freeze_deletions=False,
    ) == frozenset({1, 2, 3, 4, 5})

    eval_ret = EvaluationRetentionPolicy(max_records=1)
    recs = [
        EvaluationRecord(
            eval_seq=1,
            eval_id="eval_1",
            model_id="m1",
            generation_id=1,
            checkpoint_sha256="a" * 64,
            dataset_ref_hash=None,
            metrics={"acc": 0.5},
            recorded_at_utc=datetime.now(UTC).isoformat(),
        ),
        EvaluationRecord(
            eval_seq=2,
            eval_id="eval_2",
            model_id="m1",
            generation_id=2,
            checkpoint_sha256="b" * 64,
            dataset_ref_hash=None,
            metrics={"acc": 0.9},
            recorded_at_utc=datetime.now(UTC).isoformat(),
        ),
    ]
    assert eval_ret.compute_keep_eval_seqs(recs, latest_eval_seq=1) == frozenset({1, 2})

    spec = _sample_spec()
    manifest = WorkspaceManifest(
        model_id="uvm_cls_test_1",
        model_spec=spec,
        binding_hashes=spec.to_binding_hashes(),
        created_at_utc=datetime.now(UTC).isoformat(),
        retention_policy=policy,
        evaluation_retention_policy=eval_ret,
    )
    mpath = tmp_path / "workspace_manifest.json"
    manifest.write(mpath)
    loaded = WorkspaceManifest.read(mpath)
    assert loaded.manifest_hash == manifest.manifest_hash

    tampered = manifest.to_dict()
    tampered["best_metric_name"] = "val_acc"
    with pytest.raises(UVMCheckpointError, match="integrity mismatch"):
        WorkspaceManifest.from_dict(tampered)


@pytest.mark.unit
def test_best_selection_evaluation_availability_and_publication_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _sample_spec()
    bindings = spec.to_binding_hashes()
    ckpts_dir = tmp_path / "checkpoints"
    ckpts_dir.mkdir()

    # Exact tie keeps earlier generation; non-numeric / non-finite reject loudly.
    p1 = CommittedSnapshotPointer(
        model_id="m1",
        committed_generation_id=1,
        committed_history=(1,),
        last_checkpoint_relpath="gen_000001/model.pt",
        best_generation_id=1,
        best_metric_name="val_loss",
        best_metric_mode="min",
        best_metric_value=0.5,
        best_checkpoint_relpath="gen_000001/model.pt",
        binding_hashes=bindings,
        updated_at_utc=datetime.now(UTC).isoformat(),
    )
    assert select_best_candidate(
        p1,
        generation_id=2,
        checkpoint_relpath="gen_000002/model.pt",
        metrics={"val_loss": 0.5},
        metric_name="val_loss",
        mode="min",
    ) == (1, 0.5, "gen_000001/model.pt")
    assert select_best_candidate(
        p1,
        generation_id=2,
        checkpoint_relpath="gen_000002/model.pt",
        metrics={},
        metric_name="val_loss",
        mode="min",
    ) == (1, 0.5, "gen_000001/model.pt")
    with pytest.raises(UVMConfigError):
        select_best_candidate(
            p1,
            generation_id=2,
            checkpoint_relpath="gen_000002/model.pt",
            metrics={"val_loss": True},
            metric_name="val_loss",
            mode="min",
        )
    with pytest.raises(UVMNumericalError):
        select_best_candidate(
            p1,
            generation_id=2,
            checkpoint_relpath="gen_000002/model.pt",
            metrics={"val_loss": float("nan")},
            metric_name="val_loss",
            mode="min",
        )

    def _make_staged(gid: int, val_loss: float) -> tuple[Path, GenerationSnapshotMeta]:
        staged = ckpts_dir / f".tmp_gen_{gid}"
        staged.mkdir(parents=True, exist_ok=True)
        model_file = staged / "model.pt"
        model_file.write_bytes(f"weights_{gid}".encode())
        hist_file = staged / "training_history.json"
        hist_file.write_text("{}", encoding="utf-8")
        meta = GenerationSnapshotMeta(
            model_id="m1",
            generation_id=gid,
            epoch=gid,
            global_step=gid * 10,
            checkpoint_relpath="model.pt",
            checkpoint_sha256=sha256_file(model_file),
            history_relpath="training_history.json",
            history_sha256=sha256_file(hist_file),
            binding_hashes=bindings,
            metrics={"val_loss": val_loss},
            created_at_utc=datetime.now(UTC).isoformat(),
        )
        return staged, meta

    monkeypatch.setattr("uvm.instances._fs.try_fsync_dir", lambda _d: True)
    staged1, meta1 = _make_staged(1, 0.4)
    out1 = commit_staged_generation(
        staged_dir=staged1,
        checkpoints_dir=ckpts_dir,
        snapshot_meta=meta1,
        prior_pointer=None,
        best_metric_name="val_loss",
        best_metric_mode="min",
    )
    assert out1 == PublicationOutcome(
        committed=True,
        generation_id=1,
        durability_confirmed=True,
        failure_stage="none",
        generation_path=ckpts_dir / "gen_000001",
    )

    rec = EvaluationRecord(
        eval_seq=1,
        eval_id="eval_1",
        model_id="m1",
        generation_id=1,
        checkpoint_sha256=meta1.checkpoint_sha256,
        dataset_ref_hash=None,
        metrics={"val_loss": 0.4},
        recorded_at_utc=datetime.now(UTC).isoformat(),
    )
    assert resolve_evaluation_view(rec, checkpoints_dir=ckpts_dir).generation_available is True

    # Simulate dir-flush failure after pointer replace.
    monkeypatch.setattr("uvm.instances._fs.try_fsync_dir", lambda _d: False)
    ptr_now = CommittedSnapshotPointer.from_dict(
        read_json_file(ckpts_dir / "committed_snapshot.json")
    )
    staged2, meta2 = _make_staged(2, 0.3)
    with pytest.raises(UVMPublicationError) as exc_info:
        commit_staged_generation(
            staged_dir=staged2,
            checkpoints_dir=ckpts_dir,
            snapshot_meta=meta2,
            prior_pointer=ptr_now,
            best_metric_name="val_loss",
            best_metric_mode="min",
            strict_durability=True,
        )
    assert exc_info.value.committed is True
    assert exc_info.value.durability_confirmed is False
    assert exc_info.value.failure_stage == "pointer_dir_flush"

    staged3, meta3 = _make_staged(3, 0.2)
    ptr_after_2 = CommittedSnapshotPointer.from_dict(
        read_json_file(ckpts_dir / "committed_snapshot.json")
    )
    out3 = commit_staged_generation(
        staged_dir=staged3,
        checkpoints_dir=ckpts_dir,
        snapshot_meta=meta3,
        prior_pointer=ptr_after_2,
        best_metric_name="val_loss",
        best_metric_mode="min",
        strict_durability=False,
    )
    assert out3.committed is True
    assert out3.durability_confirmed is False
    assert out3.failure_stage == "pointer_dir_flush"

    # Simulate post-promotion pre-pointer crash.
    staged4, meta4 = _make_staged(4, 0.1)

    def _boom(_p: Any) -> None:
        raise OSError("injected failure before pointer swap")

    with pytest.raises(UVMPublicationError) as exc4:
        commit_staged_generation(
            staged_dir=staged4,
            checkpoints_dir=ckpts_dir,
            snapshot_meta=meta4,
            prior_pointer=ptr_after_2,
            best_metric_name="val_loss",
            best_metric_mode="min",
            before_pointer_replace_hook=_boom,
        )
    assert exc4.value.committed is False
    assert exc4.value.durability_confirmed is False
    assert exc4.value.failure_stage == "post_promotion_pre_pointer"
    assert (ckpts_dir / "gen_000004").is_dir()

    # Pruned generation flips generation_available -> False cleanly.
    for file in (ckpts_dir / "gen_000001").iterdir():
        file.unlink()
    (ckpts_dir / "gen_000001").rmdir()
    assert resolve_evaluation_view(rec, checkpoints_dir=ckpts_dir).generation_available is False
