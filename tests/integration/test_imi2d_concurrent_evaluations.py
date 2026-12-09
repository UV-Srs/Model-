"""Cross-process integration tests for IMI-2d concurrent evaluation records & pinning."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from uvm.architectures import UVMMnistCNN
from uvm.core import ClassVocabulary, ModelSpec, OutputSchema
from uvm.instances import (
    EvaluationRetentionPolicy,
    UVMConcurrencyError,
    WorkspaceRegistry,
    compact_evaluations,
    list_evaluation_records,
    publish_generation_snapshot,
    read_latest_evaluation_pointer,
    record_evaluation,
    recover_workspace_evaluations,
    resolve_latest_evaluation,
)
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
def test_cross_process_concurrent_evaluation_writers_preserve_order_and_records(
    tmp_path: Path,
) -> None:
    reg = WorkspaceRegistry(tmp_path)
    ws = reg.create_and_register(_spec(), model_id="ws_conc_eval")
    model = UVMMnistCNN(in_channels=1, num_classes=10)
    opt = Adam(model.parameters(), lr=1e-3)
    publish_generation_snapshot(ws, model, optimizer=opt, epoch=1, metrics={"val_loss": 0.4})

    # Held L_eval blocks zero-timeout contender cleanly.
    holder_code = """
import sys
from pathlib import Path
from uvm.instances import acquire_evaluation_lock

with acquire_evaluation_lock(Path(sys.argv[1]), timeout_seconds=0.0):
    print("EVAL_LOCKED", flush=True)
    sys.stdin.readline()
"""
    holder = _popen_py(holder_code, str(ws.root))
    try:
        assert holder.stdout is not None and holder.stdin is not None
        assert holder.stdout.readline().strip() == "EVAL_LOCKED"
        with pytest.raises(UVMConcurrencyError):
            record_evaluation(ws, 1, {"val_loss": 0.35}, timeout_seconds=0.0)
        holder.stdin.write("DONE\n")
        holder.stdin.flush()
        assert holder.wait(timeout=10) == 0
    finally:
        if holder.poll() is None:
            holder.kill()

    # Launch 4 parallel subprocess writers recording evaluations concurrently.
    worker_code = """
import sys
from pathlib import Path
from uvm.instances import open_workspace, record_evaluation

ws = open_workspace(Path(sys.argv[1]))
worker_idx = int(sys.argv[2])
rec = record_evaluation(
    ws,
    1,
    {"val_loss": 0.5 - worker_idx * 0.01, "worker": float(worker_idx)},
    timeout_seconds=10.0,
)
print(f"{rec.eval_seq}:{rec.eval_id}", flush=True)
"""
    procs = [_popen_py(worker_code, str(ws.root), str(i)) for i in range(4)]
    results: list[tuple[int, str]] = []
    for proc in procs:
        out, err = proc.communicate(timeout=20)
        assert proc.returncode == 0, err
        seq_s, eid = out.strip().split(":", 1)
        results.append((int(seq_s), eid))

    assert sorted(seq for seq, _ in results) == [1, 2, 3, 4]
    assert len({eid for _, eid in results}) == 4

    views = list_evaluation_records(ws)
    assert [v.record.eval_seq for v in views] == [1, 2, 3, 4]
    latest = resolve_latest_evaluation(ws)
    ptr = read_latest_evaluation_pointer(ws)
    assert latest is not None and ptr is not None
    assert latest.record.eval_seq == 4
    assert ptr.eval_seq == 4
    assert ptr.eval_id == latest.record.eval_id


@pytest.mark.integration
def test_cross_process_eval_pin_and_dead_staging_recovery(tmp_path: Path) -> None:
    reg = WorkspaceRegistry(tmp_path)
    ws = reg.create_and_register(_spec(), model_id="ws_eval_pin_conc")
    model = UVMMnistCNN(in_channels=1, num_classes=10)
    opt = Adam(model.parameters(), lr=1e-3)
    publish_generation_snapshot(ws, model, optimizer=opt, epoch=1, metrics={"val_loss": 0.4})

    r1 = record_evaluation(ws, 1, {"acc": 0.6})
    r2 = record_evaluation(ws, 1, {"acc": 0.7})
    r3 = record_evaluation(ws, 1, {"acc": 0.8})

    pin_code = """
import sys
from pathlib import Path
from uvm.instances import open_evaluation_pin, open_workspace

ws = open_workspace(Path(sys.argv[1]))
rec, pin = open_evaluation_pin(ws, eval_id=sys.argv[2], timeout_seconds=5.0)
assert rec.eval_id == sys.argv[2]
print("EPIN_HELD", flush=True)
sys.stdin.readline()
pin.release()
print("EPIN_RELEASED", flush=True)
"""
    proc = _popen_py(pin_code, str(ws.root), r1.eval_id)
    try:
        assert proc.stdout is not None and proc.stdin is not None
        assert proc.stdout.readline().strip() == "EPIN_HELD"

        rep1 = compact_evaluations(
            ws, retention_policy=EvaluationRetentionPolicy(max_records=1)
        )
        assert rep1.pruned_eval_ids == (r2.eval_id,)
        assert rep1.kept_eval_ids == (r1.eval_id, r3.eval_id)
        assert rep1.preserved_pinned == (r1.eval_id,)

        proc.stdin.write("DONE\n")
        proc.stdin.flush()
        assert proc.stdout.readline().strip() == "EPIN_RELEASED"
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()

    rep2 = compact_evaluations(
        ws, retention_policy=EvaluationRetentionPolicy(max_records=1)
    )
    assert rep2.pruned_eval_ids == (r1.eval_id,)
    assert rep2.kept_eval_ids == (r3.eval_id,)

    # Simulate crashed subprocess leaving an owned evaluation staging artifact on disk.
    crash_code = """
import sys
from pathlib import Path
from uvm.instances import acquire_evaluation_staging_lease, open_workspace

ws = open_workspace(Path(sys.argv[1]))
lease = acquire_evaluation_staging_lease(ws.evaluations_dir, eval_id="eval_crashed")
lease.staging_path.write_text('{"incomplete": true}', encoding="utf-8")
print(str(lease.staging_path), flush=True)
sys.stdin.readline()
"""
    crash_proc = _popen_py(crash_code, str(ws.root))
    assert crash_proc.stdout is not None
    crashed_tmp = Path(crash_proc.stdout.readline().strip())
    crash_proc.kill()
    crash_proc.wait(timeout=10)
    assert crashed_tmp.exists()

    rec_rep = recover_workspace_evaluations(ws)
    assert rec_rep.acquired is True
    assert crashed_tmp in rec_rep.removed_temp_files
    assert not crashed_tmp.exists()
    assert resolve_latest_evaluation(ws) is not None
    assert resolve_latest_evaluation(ws).record == r3  # type: ignore[union-attr]
