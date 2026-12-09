"""Unit tests for IMI-2c generation snapshots, parity resume, compaction, and recovery."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from uvm.architectures import UVMMnistCNN
from uvm.core import (
    ClassVocabulary,
    DeterministicBatchLoader,
    ModelSpec,
    OutputSchema,
    ScopedRNGContext,
    UVMCheckpointError,
    UVMConfigError,
    UVMNumericalError,
)
from uvm.instances import (
    RetentionPolicy,
    UVMPublicationError,
    acquire_reader_pin,
    acquire_writer_admission,
    compact_generations,
    create_workspace,
    load_generation_snapshot,
    open_workspace,
    parse_generation_dirname,
    publish_generation_snapshot,
    read_committed_snapshot,
    recover_workspace_generations,
    resolve_committed_generation,
    verify_generation_snapshot,
)
from uvm.layers import CrossEntropyLoss
from uvm.training import Adam, StepLR, Trainer


def _mnist_spec() -> ModelSpec:
    vocab = ClassVocabulary(tuple(str(i) for i in range(10)))
    schema = OutputSchema(
        task_type="classification",
        output_kind="categorical",
        fields=("logits",),
        vocabulary=vocab,
    )
    return ModelSpec(
        architecture_name="uvm_mnist_cnn",
        architecture_config={"in_channels": 1, "num_classes": 10},
        output_schema=schema,
    )


def _toy_dataset() -> list[tuple[torch.Tensor, torch.Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(123)
    return [
        (torch.randn(1, 28, 28, generator=gen), torch.tensor(idx % 10, dtype=torch.long))
        for idx in range(24)
    ]


@pytest.mark.unit
def test_snapshot_publish_best_selection_hash_checks_and_errors(tmp_path: Path) -> None:
    assert parse_generation_dirname("gen_000001") == 1
    assert parse_generation_dirname("gen_12") is None

    ws = create_workspace(
        tmp_path, _mnist_spec(), model_id="ws_snap_01", best_metric_name="val_loss"
    )
    model = UVMMnistCNN(in_channels=1, num_classes=10)
    opt = Adam(model.parameters(), lr=1e-3)

    # Reject best selector before any commit and mid-epoch saves.
    with pytest.raises(UVMCheckpointError):
        resolve_committed_generation(ws, selector="last")
    with pytest.raises(UVMCheckpointError, match="Mid-epoch"):
        publish_generation_snapshot(ws, model, optimizer=opt, epoch=1, mid_epoch=True)

    # Gen 1: val_loss=0.5 -> best=1
    out1 = publish_generation_snapshot(
        ws, model, optimizer=opt, epoch=1, global_step=10, metrics={"val_loss": 0.5}
    )
    assert out1.committed is True and out1.generation_id == 1
    assert out1.compaction_status == "not_requested"
    assert out1.compaction_report is None
    assert out1.compaction_error is None

    # Gen 2: val_loss=0.5 tie -> best remains 1; Gen 3: val_loss=0.3 -> best becomes 3
    publish_generation_snapshot(
        ws, model, optimizer=opt, epoch=2, global_step=20, metrics={"val_loss": 0.5}
    )
    publish_generation_snapshot(
        ws, model, optimizer=opt, epoch=3, global_step=30, metrics={"val_loss": 0.3}
    )
    ptr = read_committed_snapshot(ws)
    assert ptr is not None
    assert ptr.committed_generation_id == 3
    assert ptr.best_generation_id == 3
    assert ptr.committed_history == (1, 2, 3)

    # Non-finite metric fails pre-promotion cleanly (even with auto_compact=True).
    with pytest.raises(UVMPublicationError) as exc_nan:
        publish_generation_snapshot(
            ws,
            model,
            optimizer=opt,
            epoch=4,
            global_step=40,
            metrics={"val_loss": float("nan")},
            auto_compact=True,
        )
    assert isinstance(exc_nan.value.__cause__, UVMNumericalError)
    assert exc_nan.value.failure_stage == "pre_promotion"
    assert read_committed_snapshot(ws).committed_generation_id == 3  # type: ignore[union-attr]

    # Workspace remains valid under open_workspace after snapshot commits.
    assert open_workspace(ws.root).model_id == "ws_snap_01"

    # Hash mismatch detection on corrupt model.pt and training_history.json before torch.load.
    verify_generation_snapshot(ws, 2)
    gen2_dir = ws.checkpoints_dir / "gen_000002"
    (gen2_dir / "model.pt").write_bytes(b"corrupted-bytes")
    with pytest.raises(UVMCheckpointError, match="Checkpoint SHA-256 mismatch"):
        load_generation_snapshot(ws, model, selector=2)

    gen1_dir = ws.checkpoints_dir / "gen_000001"
    (gen1_dir / "training_history.json").write_text('{"tampered": true}', encoding="utf-8")
    with pytest.raises(UVMCheckpointError, match="History SHA-256 mismatch"):
        verify_generation_snapshot(ws, 1)

    with pytest.raises(UVMConfigError):
        resolve_committed_generation(ws, selector="unknown")  # type: ignore[arg-type]


@pytest.mark.unit
def test_generation_sampler_parity_uninterrupted_vs_resumed_fit(tmp_path: Path) -> None:
    dataset = _toy_dataset()
    criterion = CrossEntropyLoss()

    # Baseline uninterrupted 4 epochs.
    rng_base = ScopedRNGContext(seed=77, device="cpu")
    base_model = UVMMnistCNN(in_channels=1, num_classes=10)
    for p in base_model.parameters():
        with torch.no_grad():
            p.data.copy_(
                torch.randn(p.shape, generator=rng_base.generator_for("cpu")) * 0.05
            )
    base_opt = Adam(base_model.parameters(), lr=1e-3)
    base_sched = StepLR(base_opt, step_size=2, gamma=0.5)
    base_loader = DeterministicBatchLoader(dataset, batch_size=8, shuffle=True, seed=42)
    base_trainer = Trainer(base_model, criterion, base_opt, scheduler=base_sched, device="cpu")
    base_hist = base_trainer.fit(base_loader, epochs=4, start_epoch=1)

    # Resumed flow: epochs 1..2 -> publish generation -> fresh restore -> epochs 3..4.
    ws = create_workspace(tmp_path, _mnist_spec(), model_id="ws_parity")
    rng_part1 = ScopedRNGContext(seed=77, device="cpu")
    part1_model = UVMMnistCNN(in_channels=1, num_classes=10)
    for p in part1_model.parameters():
        with torch.no_grad():
            p.data.copy_(
                torch.randn(p.shape, generator=rng_part1.generator_for("cpu")) * 0.05
            )
    part1_opt = Adam(part1_model.parameters(), lr=1e-3)
    part1_sched = StepLR(part1_opt, step_size=2, gamma=0.5)
    part1_loader = DeterministicBatchLoader(dataset, batch_size=8, shuffle=True, seed=42)
    t1 = Trainer(part1_model, criterion, part1_opt, scheduler=part1_sched, device="cpu")
    hist1 = t1.fit(part1_loader, epochs=2, start_epoch=1)

    # Live sampler cursor remains 1 after fit(epochs=2), and publish synthesizes copy epoch=2.
    assert part1_loader.state_dict()["epoch"] == 1
    latest_rec = hist1.latest()
    publish_generation_snapshot(
        ws,
        part1_model,
        optimizer=part1_opt,
        scheduler=part1_sched,
        epoch=2,
        global_step=len(part1_loader) * 2,
        metrics={"val_loss": latest_rec.train_loss if latest_rec is not None else 1.0},
        history=hist1,
        scoped_rng_state=rng_part1,
        sampler=part1_loader,
    )
    assert part1_loader.state_dict()["epoch"] == 1

    # Fresh objects load generation 1 and resume epochs 3..4.
    resumed_model = UVMMnistCNN(in_channels=1, num_classes=10)
    resumed_opt = Adam(resumed_model.parameters(), lr=1e-3)
    resumed_sched = StepLR(resumed_opt, step_size=2, gamma=0.5)
    resumed_rng = ScopedRNGContext(seed=0, device="cpu")
    resumed_loader = DeterministicBatchLoader(dataset, batch_size=8, shuffle=True, seed=42)
    loaded = load_generation_snapshot(
        ws,
        resumed_model,
        selector="last",
        optimizer=resumed_opt,
        scheduler=resumed_sched,
        scoped_rng_context=resumed_rng,
        sampler=resumed_loader,
        device="cpu",
    )
    assert resumed_loader.state_dict()["epoch"] == 2
    t2 = Trainer(resumed_model, criterion, resumed_opt, scheduler=resumed_sched, device="cpu")
    resumed_hist = t2.fit(
        resumed_loader,
        epochs=2,
        start_epoch=3,
        history=loaded["restored_history"],
        start_global_step=loaded["global_step"],
    )

    assert len(resumed_hist) == len(base_hist) == 4
    for rec_a, rec_b in zip(base_hist.epochs, resumed_hist.epochs, strict=True):
        assert rec_a.epoch == rec_b.epoch
        assert rec_a.train_loss == pytest.approx(rec_b.train_loss, rel=1e-6, abs=1e-7)
    for k, v in base_model.state_dict().items():
        assert torch.allclose(v, resumed_model.state_dict()[k], atol=1e-7)


@pytest.mark.unit
def test_compaction_pin_protection_history_bounding_and_conservative_recovery(
    tmp_path: Path,
) -> None:
    policy = RetentionPolicy(keep_last_n=2, keep_best=True)
    ws = create_workspace(
        tmp_path,
        _mnist_spec(),
        model_id="ws_compact",
        retention_policy=policy,
    )
    model = UVMMnistCNN(in_channels=1, num_classes=10)
    opt = Adam(model.parameters(), lr=1e-3)

    scores = [0.6, 0.2, 0.7, 0.8, 0.5]  # best=2 (0.2), last_2={4, 5}
    for idx, score in enumerate(scores, start=1):
        publish_generation_snapshot(
            ws, model, optimizer=opt, epoch=idx, global_step=idx * 5, metrics={"val_loss": score}
        )

    # Pin generation 1 so compaction preserves {1 (pinned), 2 (best), 4, 5} and prunes {3}.
    pin1 = acquire_reader_pin(ws.root, resolve_generation_fn=lambda: 1, policy="committed_snapshot")
    try:
        rep1 = compact_generations(ws)
        assert rep1.deletions_frozen is False
        assert rep1.pruned_generations == (3,)
        assert rep1.kept_generations == (1, 2, 4, 5)
        assert rep1.preserved_pinned == (1,)
        ptr_after = read_committed_snapshot(ws)
        assert ptr_after is not None
        assert ptr_after.committed_history == (1, 2, 4, 5)
    finally:
        pin1.release()

    # After pin release, second compaction prunes generation 1 and bounds history to (2, 4, 5).
    rep2 = compact_generations(ws)
    assert rep2.pruned_generations == (1,)
    assert rep2.kept_generations == (2, 4, 5)
    assert read_committed_snapshot(ws).committed_history == (2, 4, 5)  # type: ignore[union-attr]

    # Read-only pin triggers uncertainty -> compaction freezes ALL deletions conservatively.
    ws.pins_dir.mkdir(exist_ok=True)
    ro_pin = ws.pins_dir / "pin_uncertain.pin"
    ro_pin.write_text('{"pin_id":"u","generation_id":4}', encoding="utf-8")
    os.chmod(ro_pin, 0o444)
    try:
        frozen_rep = compact_generations(
            ws, retention_policy=RetentionPolicy(keep_last_n=1, keep_best=False)
        )
        assert frozen_rep.deletions_frozen is True
        assert frozen_rep.pruned_generations == ()
        assert frozen_rep.kept_generations == (2, 4, 5)
    finally:
        os.chmod(ro_pin, 0o666)
        ro_pin.unlink()

    # Unblocking explicit keep_best=False prunes {2, 4} and atomically clears best_generation_id.
    rep3 = compact_generations(ws, retention_policy=RetentionPolicy(keep_last_n=1, keep_best=False))
    assert rep3.pruned_generations == (2, 4)
    assert rep3.kept_generations == (5,)
    ptr3 = read_committed_snapshot(ws)
    assert ptr3 is not None
    assert ptr3.best_generation_id is None
    assert ptr3.committed_history == (5,)

    # Recovery cleans incomplete .tmp_gen_* and unpointed gen_000099 (> committed_gen_id),
    # skipping while writer lock held, and aborting conservatively on corrupt pointer.
    orphan_tmp = ws.checkpoints_dir / ".tmp_gen_000099_abcd"
    orphan_tmp.mkdir()
    orphan_gen = ws.checkpoints_dir / "gen_000099"
    orphan_gen.mkdir()

    with acquire_writer_admission(ws.root, timeout_seconds=0.0):
        skipped = recover_workspace_generations(ws)
        assert skipped.acquired is False and skipped.skipped_reason == "active_locks_or_pins"
        assert orphan_tmp.exists() and orphan_gen.exists()

    rec_rep = recover_workspace_generations(ws)
    assert rec_rep.acquired is True
    assert rec_rep.conservative_abort is False
    assert orphan_tmp in rec_rep.removed_temp_dirs
    assert 99 in rec_rep.removed_orphan_generations
    assert rec_rep.preserved_generations == (5,)

    # Corrupt committed_snapshot.json aborts recovery conservatively and preserves gen_000005.
    ptr_file = ws.checkpoints_dir / "committed_snapshot.json"
    orig_ptr = ptr_file.read_text(encoding="utf-8")
    ptr_file.write_text(json.dumps({"corrupt": True}), encoding="utf-8")
    abort_rep = recover_workspace_generations(ws)
    assert abort_rep.acquired is True and abort_rep.conservative_abort is True
    assert abort_rep.preserved_generations == (5,)
    assert (ws.checkpoints_dir / "gen_000005").is_dir()
    ptr_file.write_text(orig_ptr, encoding="utf-8")


@pytest.mark.unit
def test_auto_compact_uncontended_frozen_and_writer_lease_combination(tmp_path: Path) -> None:
    ws = create_workspace(
        tmp_path,
        _mnist_spec(),
        model_id="ws_autocompact",
        retention_policy=RetentionPolicy(keep_last_n=1, keep_best=False),
    )
    model = UVMMnistCNN(in_channels=1, num_classes=10)
    opt = Adam(model.parameters(), lr=1e-3)

    # First commit keeps gen 1 (no prior generations pruned, compaction succeeds).
    out1 = publish_generation_snapshot(
        ws,
        model,
        optimizer=opt,
        epoch=1,
        global_step=5,
        metrics={"val_loss": 0.5},
        auto_compact=True,
    )
    assert out1.committed is True and out1.generation_id == 1
    assert out1.compaction_status == "succeeded"
    assert out1.compaction_error is None
    assert out1.compaction_report is not None
    assert out1.compaction_report.kept_generations == (1,)
    assert out1.compaction_report.pruned_generations == ()

    # Second uncontended auto-compact prunes gen 1 cleanly.
    out2 = publish_generation_snapshot(
        ws,
        model,
        optimizer=opt,
        epoch=2,
        global_step=10,
        metrics={"val_loss": 0.4},
        auto_compact=True,
    )
    assert out2.committed is True and out2.generation_id == 2
    assert out2.compaction_status == "succeeded"
    assert out2.compaction_error is None
    assert out2.compaction_report is not None
    assert out2.compaction_report.pruned_generations == (1,)
    assert out2.compaction_report.kept_generations == (2,)
    ptr2 = read_committed_snapshot(ws)
    assert ptr2 is not None and ptr2.committed_history == (2,)

    # Caller-supplied writer_lease + auto_compact=True works cleanly without L0/L2 deadlock.
    with acquire_writer_admission(ws.root, purpose="external_writer") as lease:
        out3 = publish_generation_snapshot(
            ws,
            model,
            optimizer=opt,
            epoch=3,
            global_step=15,
            metrics={"val_loss": 0.3},
            writer_lease=lease,
            auto_compact=True,
        )
    assert out3.committed is True and out3.generation_id == 3
    assert out3.compaction_status == "succeeded"
    assert out3.compaction_report is not None
    assert out3.compaction_report.pruned_generations == (2,)
    assert out3.compaction_report.kept_generations == (3,)

    # Uncertain pin freezes deletions -> commit succeeds and reports skipped_frozen without raising.
    ws.pins_dir.mkdir(exist_ok=True)
    ro_pin = ws.pins_dir / "pin_frozen.pin"
    ro_pin.write_text('{"pin_id":"u","generation_id":3}', encoding="utf-8")
    os.chmod(ro_pin, 0o444)
    try:
        out4 = publish_generation_snapshot(
            ws,
            model,
            optimizer=opt,
            epoch=4,
            global_step=20,
            metrics={"val_loss": 0.2},
            auto_compact=True,
        )
    finally:
        os.chmod(ro_pin, 0o666)
        ro_pin.unlink()

    assert out4.committed is True and out4.generation_id == 4
    assert out4.compaction_status == "skipped_frozen"
    assert out4.compaction_error is None
    assert out4.compaction_report is not None
    assert out4.compaction_report.deletions_frozen is True
    assert out4.compaction_report.kept_generations == (3, 4)
