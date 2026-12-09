"""Cross-process integration tests for IMI-2c concurrent snapshot publication & pinning."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from uvm.architectures import UVMMnistCNN
from uvm.core import ClassVocabulary, ModelSpec, OutputSchema
from uvm.instances import (
    UVMConcurrencyError,
    UVMPublicationError,
    WorkspaceRegistry,
    compact_generations,
    load_generation_snapshot,
    publish_generation_snapshot,
    read_committed_snapshot,
    recover_workspace_generations,
    resolve_committed_generation,
)
from uvm.instances import snapshots as snapshots_mod
from uvm.instances.manifests import RetentionPolicy
from uvm.training import Adam


def _spec() -> ModelSpec:
    return ModelSpec(
        architecture_name="uvm_mnist_cnn",
        architecture_config={"in_channels": 1, "num_classes": 10},
        output_schema=OutputSchema(
            task_type="classification",
            output_kind="categorical",
            fields=("logits",),
            vocabulary=ClassVocabulary(tuple(str(i) for i in range(10))),
        ),
    )


def _popen_py(code: str, *args: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", code, *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


@pytest.mark.integration
def test_cross_process_writer_exclusion_and_orphan_promotion_recovery(tmp_path: Path) -> None:
    reg = WorkspaceRegistry(tmp_path)
    ws = reg.create_and_register(_spec(), model_id="ws_conc_snap")
    model = UVMMnistCNN(in_channels=1, num_classes=10)
    opt = Adam(model.parameters(), lr=1e-3)

    publish_generation_snapshot(ws, model, optimizer=opt, epoch=1, metrics={"val_loss": 0.4})

    # Hold L1+L0 in child process; contending parent writer fails fast cleanly.
    holder_code = """
import sys
from pathlib import Path
from uvm.instances import acquire_writer_admission

ws_root = Path(sys.argv[1])
with acquire_writer_admission(ws_root, timeout_seconds=0.0):
    print("WRITER_HELD", flush=True)
    sys.stdin.readline()
"""
    proc = _popen_py(holder_code, str(ws.root))
    try:
        assert proc.stdout is not None and proc.stdin is not None
        assert proc.stdout.readline().strip() == "WRITER_HELD"
        with pytest.raises(UVMConcurrencyError):
            publish_generation_snapshot(
                ws, model, optimizer=opt, epoch=2, metrics={"val_loss": 0.3}, timeout_seconds=0.0
            )
    finally:
        if proc.stdin is not None:
            proc.stdin.write("EXIT\n")
            proc.stdin.flush()
        assert proc.wait(timeout=10) == 0

    # Inject post_promotion_pre_pointer crash creating promoted gen_000002 without updating pointer.
    def _crash_before_ptr(_promoted_dir: Path) -> None:
        raise OSError("simulated crash before committed_snapshot replace")

    with pytest.raises(UVMPublicationError) as exc_pub:
        publish_generation_snapshot(
            ws,
            model,
            optimizer=opt,
            epoch=2,
            metrics={"val_loss": 0.2},
            before_pointer_replace_hook=_crash_before_ptr,
        )
    assert exc_pub.value.failure_stage == "post_promotion_pre_pointer"
    assert (ws.checkpoints_dir / "gen_000002").is_dir()

    # Next writer bypasses promoted orphan cleanly (allocates gen_000003) and commits!
    out3 = publish_generation_snapshot(
        ws, model, optimizer=opt, epoch=2, metrics={"val_loss": 0.25}, auto_compact=False
    )
    assert out3.generation_id == 3
    ptr = read_committed_snapshot(ws)
    assert ptr is not None
    assert ptr.committed_generation_id == 3
    assert ptr.committed_history == (1, 3)

    # Registry remains unaffected and valid.
    assert reg.get("ws_conc_snap").model_id == "ws_conc_snap"

    # Recovery preserves all committed generations and sweeps only temp staging debris.
    (ws.checkpoints_dir / ".tmp_gen_000009_abc").mkdir()
    rec = recover_workspace_generations(ws)
    assert rec.acquired is True
    assert rec.preserved_generations == (1, 2, 3)


@pytest.mark.integration
def test_cross_process_reader_pin_blocks_compaction_deletion_then_allows_cleanup(
    tmp_path: Path,
) -> None:
    reg = WorkspaceRegistry(tmp_path)
    ws = reg.create_and_register(_spec(), model_id="ws_pin_cmp")
    model = UVMMnistCNN(in_channels=1, num_classes=10)
    opt = Adam(model.parameters(), lr=1e-3)

    for epoch_num, val in ((1, 0.5), (2, 0.4), (3, 0.3)):
        publish_generation_snapshot(
            ws, model, optimizer=opt, epoch=epoch_num, metrics={"val_loss": val}
        )

    pin_reader_code = """
import sys
from pathlib import Path
from uvm.architectures import UVMMnistCNN
from uvm.instances import acquire_reader_pin, open_workspace, verify_generation_snapshot

ws = open_workspace(Path(sys.argv[1]))
pin = acquire_reader_pin(ws.root, resolve_generation_fn=lambda: 1, policy="committed_snapshot")
verify_generation_snapshot(ws, pin.generation_id)
print("PINNED_1", flush=True)
sys.stdin.readline()
pin.release()
print("UNPINNED_1", flush=True)
"""
    proc = _popen_py(pin_reader_code, str(ws.root))
    try:
        assert proc.stdout is not None and proc.stdin is not None
        assert proc.stdout.readline().strip() == "PINNED_1"

        # Compact aggressively: keep_last_n=1, keep_best=False -> gen_2 deleted, gen_1 pinned!
        rep1 = compact_generations(
            ws, retention_policy=RetentionPolicy(keep_last_n=1, keep_best=False)
        )
        assert rep1.pruned_generations == (2,)
        assert rep1.kept_generations == (1, 3)
        assert rep1.preserved_pinned == (1,)
        assert (ws.checkpoints_dir / "gen_000001").is_dir()

        proc.stdin.write("DONE\n")
        proc.stdin.flush()
        assert proc.stdout.readline().strip() == "UNPINNED_1"
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()

    # Now gen_1 is unpinned -> second compaction removes gen_1 cleanly and bounds history to (3,).
    rep2 = compact_generations(
        ws, retention_policy=RetentionPolicy(keep_last_n=1, keep_best=False)
    )
    assert rep2.pruned_generations == (1,)
    assert rep2.kept_generations == (3,)
    ptr = read_committed_snapshot(ws)
    assert ptr is not None and ptr.committed_history == (3,)


@pytest.mark.integration
def test_auto_compact_l2_contention_preserves_committed_outcome_and_reports_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg = WorkspaceRegistry(tmp_path)
    ws = reg.create_and_register(
        _spec(),
        model_id="ws_ac_contend",
        retention_policy=RetentionPolicy(keep_last_n=1, keep_best=False),
    )
    model = UVMMnistCNN(in_channels=1, num_classes=10)
    opt = Adam(model.parameters(), lr=1e-3)

    publish_generation_snapshot(ws, model, optimizer=opt, epoch=1, metrics={"val_loss": 0.5})
    publish_generation_snapshot(ws, model, optimizer=opt, epoch=2, metrics={"val_loss": 0.4})

    l2_holder_code = """
import sys
from pathlib import Path
from uvm.instances import acquire_compaction_lock

ws_root = Path(sys.argv[1])
with acquire_compaction_lock(ws_root, timeout_seconds=0.0):
    print("L2_LOCKED", flush=True)
    sys.stdin.readline()
print("L2_RELEASED", flush=True)
"""
    real_compact = snapshots_mod.compact_generations
    held_procs: list[subprocess.Popen[str]] = []

    def _compact_while_l2_held(target_ws: object, **kwargs: object) -> object:
        proc = _popen_py(l2_holder_code, str(ws.root))
        held_procs.append(proc)
        assert proc.stdout is not None and proc.stdout.readline().strip() == "L2_LOCKED"
        return real_compact(target_ws, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(snapshots_mod, "compact_generations", _compact_while_l2_held)
    try:
        out3 = publish_generation_snapshot(
            ws,
            model,
            optimizer=opt,
            epoch=3,
            metrics={"val_loss": 0.3},
            auto_compact=True,
            timeout_seconds=0.0,
        )
        assert out3.committed is True
        assert out3.generation_id == 3
        assert out3.failure_stage == "none"
        assert out3.generation_path == ws.checkpoints_dir / "gen_000003"
        assert out3.compaction_status == "failed"
        assert out3.compaction_report is None
        assert out3.compaction_error is not None
        assert "UVMConcurrencyError" in out3.compaction_error
        ptr = read_committed_snapshot(ws)
        assert ptr is not None and ptr.committed_generation_id == 3
    finally:
        for proc in held_procs:
            if proc.stdin is not None:
                proc.stdin.write("RELEASE\n")
                proc.stdin.flush()
            assert proc.wait(timeout=10) == 0

    monkeypatch.undo()
    # Gen 3 remains resolvable, loadable, and later uncontended compaction clears old gens.
    gid, _ = resolve_committed_generation(ws, selector="last")
    assert gid == 3
    fresh_model = UVMMnistCNN(in_channels=1, num_classes=10)
    loaded = load_generation_snapshot(ws, fresh_model, selector="last")
    assert loaded["generation_id"] == 3
    for k, v in model.state_dict().items():
        assert v.shape == fresh_model.state_dict()[k].shape

    rep = compact_generations(ws)
    assert rep.pruned_generations == (1, 2)
    assert rep.kept_generations == (3,)

    # Genuine publication failures still raise UVMPublicationError even with auto_compact=True.
    def _crash_ptr(_dir: Path) -> None:
        raise OSError("simulated crash before pointer swap")

    with pytest.raises(UVMPublicationError) as exc_fail:
        publish_generation_snapshot(
            ws,
            model,
            optimizer=opt,
            epoch=4,
            metrics={"val_loss": 0.2},
            auto_compact=True,
            before_pointer_replace_hook=_crash_ptr,
        )
    assert exc_fail.value.committed is False
    assert exc_fail.value.failure_stage == "post_promotion_pre_pointer"
