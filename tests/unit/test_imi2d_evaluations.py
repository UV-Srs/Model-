"""Unit tests for IMI-2d evaluation record persistence, reading, retention, and recovery."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from uvm.architectures import UVMMnistCNN
from uvm.core import (
    ClassVocabulary,
    DatasetReference,
    ModelSpec,
    OutputSchema,
    UVMCheckpointError,
    UVMConfigError,
    UVMNumericalError,
)
from uvm.instances import (
    EvaluationRecord,
    EvaluationRetentionPolicy,
    LatestEvaluationPointer,
    RetentionPolicy,
    acquire_evaluation_lock,
    acquire_evaluation_staging_lease,
    compact_evaluations,
    compact_generations,
    create_workspace,
    list_evaluation_records,
    open_evaluation_pin,
    publish_generation_snapshot,
    read_evaluation_record,
    read_latest_evaluation_pointer,
    record_evaluation,
    recover_workspace_evaluations,
    resolve_latest_evaluation,
    validate_eval_id,
    verify_evaluation_record,
)
from uvm.training import Adam


def _mnist_spec(*, with_dataset_ref: bool = True) -> ModelSpec:
    vocab = ClassVocabulary(tuple(str(i) for i in range(10)))
    schema = OutputSchema(
        task_type="classification",
        output_kind="categorical",
        fields=("logits",),
        vocabulary=vocab,
    )
    ds_ref = DatasetReference(dataset_name="mnist_val", split="val") if with_dataset_ref else None
    return ModelSpec(
        architecture_name="uvm_mnist_cnn",
        architecture_config={"in_channels": 1, "num_classes": 10},
        output_schema=schema,
        dataset_reference=ds_ref,
    )


@pytest.mark.unit
def test_evaluation_creation_validation_immutability_and_isolation(tmp_path: Path) -> None:
    ws_a = create_workspace(tmp_path, _mnist_spec(with_dataset_ref=True), model_id="ws_eval_a")
    ws_b = create_workspace(tmp_path, _mnist_spec(with_dataset_ref=False), model_id="ws_eval_b")

    assert resolve_latest_evaluation(ws_a) is None
    assert list_evaluation_records(ws_a) == ()
    assert read_latest_evaluation_pointer(ws_a) is None

    # Invalid eval IDs rejected cleanly.
    for bad_id in ("", ".hidden", "../escape", "bad/slash", "bad space", "a" * 129):
        with pytest.raises(UVMConfigError):
            validate_eval_id(bad_id)

    model = UVMMnistCNN(in_channels=1, num_classes=10)
    opt = Adam(model.parameters(), lr=1e-3)
    out_a1 = publish_generation_snapshot(
        ws_a, model, optimizer=opt, epoch=1, metrics={"val_loss": 0.4}
    )
    assert out_a1.committed is True

    # Uncommitted generation, bad metrics, non-finite metrics, and wrong SHA rejected cleanly.
    with pytest.raises(UVMCheckpointError):
        record_evaluation(ws_a, 99, {"val_loss": 0.3})
    with pytest.raises(UVMConfigError):
        record_evaluation(ws_a, 1, {})
    with pytest.raises(UVMConfigError):
        record_evaluation(ws_a, 1, {"acc": True})
    with pytest.raises(UVMNumericalError):
        record_evaluation(ws_a, 1, {"val_loss": float("nan")})
    with pytest.raises(UVMNumericalError):
        record_evaluation(ws_a, 1, {"val_loss": float("inf")})
    with pytest.raises(UVMCheckpointError, match="SHA-256 mismatch"):
        record_evaluation(
            ws_a,
            1,
            {"val_loss": 0.3},
            expected_checkpoint_sha256="0" * 64,
        )

    # Strict deserialization rejects unknown/malformed keys.
    valid_rec_dict = {
        "format_version": 1,
        "eval_seq": 1,
        "eval_id": "eval_x",
        "model_id": "ws_eval_a",
        "generation_id": 1,
        "checkpoint_sha256": "a" * 64,
        "dataset_ref_hash": None,
        "metrics": {"acc": 0.9},
        "recorded_at_utc": "2026-01-01T00:00:00+00:00",
        "injected_key": "bad",
    }
    with pytest.raises(UVMCheckpointError, match="Unknown keys"):
        EvaluationRecord.from_dict(valid_rec_dict)
    with pytest.raises(UVMCheckpointError, match="Unknown keys"):
        LatestEvaluationPointer.from_dict(
            {
                "eval_seq": 1,
                "eval_id": "eval_x",
                "record_relpath": "records/eval_x.json",
                "generation_id": 1,
                "checkpoint_sha256": "a" * 64,
                "updated_at_utc": "2026-01-01T00:00:00+00:00",
                "extra": 1,
            }
        )

    # Record eval 1 on ws_a inheriting dataset_ref spec_hash automatically.
    rec1 = record_evaluation(ws_a, 1, {"val_loss": 0.35, "accuracy": 0.88})
    assert rec1.eval_seq == 1
    assert rec1.eval_id.startswith("eval_000001_")
    assert rec1.model_id == "ws_eval_a"
    assert rec1.dataset_ref_hash == ws_a.model_spec.dataset_reference.spec_hash  # type: ignore[union-attr]

    # Explicit eval_id works once, then refuses overwrite cleanly.
    custom_ds = DatasetReference(dataset_name="mnist_test", split="test")
    rec2 = record_evaluation(
        ws_a,
        1,
        {"test_loss": 0.31},
        eval_id="eval_custom_test",
        dataset_ref=custom_ds,
    )
    assert rec2.eval_seq == 2
    assert rec2.eval_id == "eval_custom_test"
    assert rec2.dataset_ref_hash == custom_ds.spec_hash
    with pytest.raises(UVMCheckpointError, match="Refusing to overwrite"):
        record_evaluation(ws_a, 1, {"test_loss": 0.1}, eval_id="eval_custom_test")

    # Separate workspace ws_b starts cleanly at eval_seq=1 and cannot see ws_a records.
    publish_generation_snapshot(ws_b, model, optimizer=opt, epoch=1, metrics={"val_loss": 0.6})
    rec_b1 = record_evaluation(ws_b, 1, {"val_loss": 0.55})
    assert rec_b1.eval_seq == 1
    assert rec_b1.model_id == "ws_eval_b"
    with pytest.raises(UVMCheckpointError):
        read_evaluation_record(ws_b, "eval_custom_test")

    # Discovery order and live checkpoint availability after generation compaction.
    views = list_evaluation_records(ws_a)
    assert [v.record.eval_id for v in views] == [rec1.eval_id, rec2.eval_id]
    assert all(v.generation_available is True for v in views)
    latest_view = resolve_latest_evaluation(ws_a)
    assert latest_view is not None
    assert latest_view.record == rec2
    assert latest_view.generation_available is True

    # Publish gen 2 on ws_a and prune gen 1 -> rec1/rec2 remain readable w/ available=False.
    publish_generation_snapshot(ws_a, model, optimizer=opt, epoch=2, metrics={"val_loss": 0.2})
    compact_generations(ws_a, retention_policy=RetentionPolicy(keep_last_n=1, keep_best=False))
    v_old = verify_evaluation_record(ws_a, rec1.eval_id)
    assert v_old.record == rec1
    assert v_old.generation_available is False


@pytest.mark.unit
def test_evaluation_retention_pin_protection_uncertainty_freeze_and_recovery(
    tmp_path: Path,
) -> None:
    ws = create_workspace(
        tmp_path,
        _mnist_spec(),
        model_id="ws_eval_ret",
        evaluation_retention_policy=EvaluationRetentionPolicy(max_records=2),
    )
    model = UVMMnistCNN(in_channels=1, num_classes=10)
    opt = Adam(model.parameters(), lr=1e-3)
    publish_generation_snapshot(ws, model, optimizer=opt, epoch=1, metrics={"val_loss": 0.5})

    r1 = record_evaluation(ws, 1, {"acc": 0.70})
    r2 = record_evaluation(ws, 1, {"acc": 0.80})
    r3 = record_evaluation(ws, 1, {"acc": 0.90})

    # Pin r1 while compacting with max_records=1 -> r2 pruned, r1 (pinned) & r3 (latest) kept!
    pinned_rec, pin1 = open_evaluation_pin(ws, eval_id=r1.eval_id)
    assert pinned_rec == r1
    try:
        rep1 = compact_evaluations(
            ws, retention_policy=EvaluationRetentionPolicy(max_records=1)
        )
        assert rep1.deletions_frozen is False
        assert rep1.pruned_eval_ids == (r2.eval_id,)
        assert rep1.kept_eval_ids == (r1.eval_id, r3.eval_id)
        assert rep1.preserved_pinned == (r1.eval_id,)
    finally:
        pin1.release()

    # Uncertain 0o444 pin file freezes ALL deletions cleanly.
    pins_dir = ws.evaluations_dir / "pins"
    pins_dir.mkdir(exist_ok=True)
    ro_pin = pins_dir / "epin_ro.pin"
    ro_pin.write_text('{"pin_id":"u","eval_seq":1,"eval_id":"x"}', encoding="utf-8")
    os.chmod(ro_pin, 0o444)
    try:
        frozen_rep = compact_evaluations(
            ws, retention_policy=EvaluationRetentionPolicy(max_records=1)
        )
        assert frozen_rep.deletions_frozen is True
        assert frozen_rep.pruned_eval_ids == ()
        assert frozen_rep.kept_eval_ids == (r1.eval_id, r3.eval_id)
    finally:
        os.chmod(ro_pin, 0o666)
        ro_pin.unlink()

    # Auto-compact on r4 with explicit keep for r1 keeps {r1, r4} cleanly.
    rep2 = compact_evaluations(
        ws,
        retention_policy=EvaluationRetentionPolicy(max_records=1),
        explicit_keep_eval_ids=(r1.eval_id,),
    )
    assert rep2.pruned_eval_ids == ()
    assert rep2.kept_eval_ids == (r1.eval_id, r3.eval_id)

    r4 = record_evaluation(ws, 1, {"acc": 0.95}, auto_compact=True)
    # With workspace policy max_records=2 -> keeps {r3, r4}, prunes r1 now that it's unpinned.
    assert [v.record.eval_id for v in list_evaluation_records(ws)] == [r3.eval_id, r4.eval_id]

    # Recovery: cleans abandoned owned staging file, preserves unowned temp & corrupt records!
    stale_lease = acquire_evaluation_staging_lease(ws.evaluations_dir, eval_id="eval_abandoned")
    stale_lease.staging_path.write_text('{"partial": true}', encoding="utf-8")
    stale_lease._handle.release()  # Simulate crashed writer without releasing/unlinking lock.

    unowned_tmp = ws.evaluations_dir / "records" / ".tmp_eval_unowned.json"
    unowned_tmp.write_text('{"unknown": true}', encoding="utf-8")
    corrupt_pub = ws.evaluations_dir / "records" / "corrupt_rec.json"
    corrupt_pub.write_text("{not-json", encoding="utf-8")

    # Skips when L_eval is held.
    with acquire_evaluation_lock(ws.root, timeout_seconds=0.0):
        skipped = recover_workspace_evaluations(ws)
        assert skipped.acquired is False
        assert skipped.skipped_reason == "active_evaluation_lock"
        assert stale_lease.staging_path.exists()

    rec_rep = recover_workspace_evaluations(ws)
    assert rec_rep.acquired is True
    assert stale_lease.staging_path in rec_rep.removed_temp_files
    assert not stale_lease.staging_path.exists()
    assert not stale_lease.lock_path.exists()
    assert unowned_tmp in rec_rep.preserved_ambiguous
    assert unowned_tmp.exists()
    assert corrupt_pub in rec_rep.corrupt_records
    assert corrupt_pub.exists()
    assert rec_rep.conservative_abort is True

    # Compaction also freezes while corrupt_rec.json is present.
    assert compact_evaluations(ws).deletions_frozen is True

    unowned_tmp.unlink()
    corrupt_pub.unlink()
    clean_rep = recover_workspace_evaluations(ws)
    assert clean_rep.acquired is True
    assert clean_rep.conservative_abort is False


@pytest.mark.unit
def test_interrupted_pointer_update_preserves_record_and_advances_seq(tmp_path: Path) -> None:
    ws = create_workspace(tmp_path, _mnist_spec(), model_id="ws_eval_crash")
    model = UVMMnistCNN(in_channels=1, num_classes=10)
    opt = Adam(model.parameters(), lr=1e-3)
    publish_generation_snapshot(ws, model, optimizer=opt, epoch=1, metrics={"val_loss": 0.5})

    def _crash_before_latest(_record_path: Path) -> None:
        raise OSError("simulated crash before latest_evaluation.json")

    with pytest.raises(OSError, match="simulated crash"):
        record_evaluation(
            ws, 1, {"acc": 0.75}, before_pointer_replace_hook=_crash_before_latest
        )

    # Record 1 was promoted to records/, while latest_evaluation.json is still missing -> reported!
    rec_rep = recover_workspace_evaluations(ws)
    assert rec_rep.acquired is True
    assert rec_rep.corrupt_latest_pointer is True
    assert rec_rep.conservative_abort is True

    # Next publish advances eval_seq=2 without clobbering eval_seq=1 and commits latest pointer.
    rec2 = record_evaluation(ws, 1, {"acc": 0.85})
    assert rec2.eval_seq == 2
    views = list_evaluation_records(ws)
    assert [v.record.eval_seq for v in views] == [1, 2]
    latest = resolve_latest_evaluation(ws)
    assert latest is not None and latest.record == rec2

    # Corrupt latest_evaluation.json preserves everything conservatively on recovery.
    ptr_file = ws.evaluations_dir / "latest_evaluation.json"
    orig_ptr = ptr_file.read_text(encoding="utf-8")
    ptr_file.write_text(json.dumps({"corrupt": True}), encoding="utf-8")
    corrupt_rep = recover_workspace_evaluations(ws)
    assert corrupt_rep.corrupt_latest_pointer is True
    assert corrupt_rep.conservative_abort is True
    ptr_file.write_text(orig_ptr, encoding="utf-8")
