"""Cross-process integration tests for IMI-2a locks, pins, recovery, and staging."""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from uvm.instances import (
    UVMConcurrencyError,
    acquire_compaction_lock,
    acquire_registry_lock,
    acquire_writer_admission,
    cleanup_stale_staging,
    probe_pins,
    try_recovery_admission,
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
def test_cross_process_writer_admission_and_recovery_no_marker(tmp_path: Path) -> None:
    ws = tmp_path / "ws_writer"
    ws.mkdir()

    holder_code = """
import sys
from pathlib import Path
from uvm.instances import acquire_writer_admission

ws = Path(sys.argv[1])
with acquire_writer_admission(ws, timeout_seconds=0.0):
    print("WRITER_READY", flush=True)
    sys.stdin.readline()
"""
    proc = _popen_py(holder_code, str(ws))
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "WRITER_READY"

        # Contending writer fails fast with UVMConcurrencyError.
        with pytest.raises(UVMConcurrencyError):
            acquire_writer_admission(ws, timeout_seconds=0.0)

        # Recovery probe sees L1 busy, aborts cleanly, and leaves no blocking marker.
        assert try_recovery_admission(ws) is None
    finally:
        if proc.stdin is not None:
            proc.stdin.write("EXIT\n")
            proc.stdin.flush()
        proc.wait(timeout=10)

    # After clean writer exit (and even after aborted recovery), recovery & writer succeed.
    rec = try_recovery_admission(ws)
    assert rec is not None
    rec.release()
    with acquire_writer_admission(ws, timeout_seconds=0.0):
        pass


@pytest.mark.integration
def test_cross_process_persistent_pin_protection_kill_reap_and_race(tmp_path: Path) -> None:
    ws = tmp_path / "ws_pins"
    ws.mkdir()

    pin_holder_code = """
import sys
from pathlib import Path
from uvm.instances import acquire_reader_pin

ws = Path(sys.argv[1])
gen_id = int(sys.argv[2])
policy = sys.argv[3]
pin = acquire_reader_pin(
    ws, resolve_generation_fn=lambda: gen_id, policy=policy, timeout_seconds=2.0
)
print("PIN_READY:" + str(pin.pin_path), flush=True)
cmd = sys.stdin.readline().strip()
if cmd == "RELEASE":
    status = pin.release()
    print("PIN_RELEASED:" + status, flush=True)
"""
    # 1. Live snapshot pin protects generation across process kill + reap.
    proc = _popen_py(pin_holder_code, str(ws), "2", "committed_snapshot")
    assert proc.stdout is not None
    ready = proc.stdout.readline().strip()
    assert ready.startswith("PIN_READY:")
    pin_path = Path(ready.split("PIN_READY:", 1)[1])
    assert pin_path.exists()

    # Compactor in parent process observes live pin and preserves generation 2.
    with acquire_compaction_lock(ws, timeout_seconds=0.0):
        summary = probe_pins(ws / "pins")
        assert 2 in summary.live_generation_ids
        assert pin_path in summary.live_pins
        assert try_recovery_admission(ws) is None  # aborted due to live pin

    # Force-kill pin owner; retry probe under compaction lock reaps dead pin safely.
    proc.kill()
    proc.wait(timeout=10)
    reaped = False
    for _ in range(20):
        with acquire_compaction_lock(ws, timeout_seconds=0.0):
            summary2 = probe_pins(ws / "pins")
            if not summary2.live_pins and not summary2.freeze_deletions:
                reaped = True
                break
        time.sleep(0.025)
    assert reaped
    assert not pin_path.exists()

    # 2. Tight cross-process Reader release vs Compactor probe race (15 rounds across 2 processes).
    loop_reader_code = """
import sys
from pathlib import Path
from uvm.instances import acquire_reader_pin

ws = Path(sys.argv[1])
rounds = int(sys.argv[2])
for idx in range(rounds):
    pin = acquire_reader_pin(
        ws, resolve_generation_fn=lambda: 3, policy="committed_snapshot", timeout_seconds=5.0
    )
    print("READY:" + str(idx), flush=True)
    sys.stdin.readline()
    status = pin.release()
    print("DONE:" + status, flush=True)
"""
    loop_compactor_code = """
import sys
from pathlib import Path
from uvm.instances import acquire_compaction_lock, probe_pins

ws = Path(sys.argv[1])
rounds = int(sys.argv[2])
print("COMPACTOR_READY", flush=True)
for _ in range(rounds):
    sys.stdin.readline()
    with acquire_compaction_lock(ws, timeout_seconds=5.0):
        summary = probe_pins(ws / "pins")
    print(
        f"COMPACT:{int(summary.freeze_deletions)}:{len(summary.live_pins)}:{len(summary.reaped_pins)}",
        flush=True,
    )
"""
    rounds = 15
    p_reader = _popen_py(loop_reader_code, str(ws), str(rounds))
    p_comp = _popen_py(loop_compactor_code, str(ws), str(rounds))
    try:
        assert p_reader.stdout is not None and p_comp.stdout is not None
        assert p_comp.stdout.readline().strip() == "COMPACTOR_READY"
        assert p_reader.stdin is not None and p_comp.stdin is not None
        for idx in range(rounds):
            assert p_reader.stdout.readline().strip() == f"READY:{idx}"
            p_reader.stdin.write("GO\n")
            p_comp.stdin.write("GO\n")
            p_reader.stdin.flush()
            p_comp.stdin.flush()
            assert p_reader.stdout.readline().strip().startswith("DONE:")
            assert p_comp.stdout.readline().strip().startswith("COMPACT:")
        assert p_reader.wait(timeout=10) == 0
        assert p_comp.wait(timeout=10) == 0
    finally:
        if p_reader.poll() is None:
            p_reader.kill()
        if p_comp.poll() is None:
            p_comp.kill()
    assert list((ws / "pins").iterdir()) == []


@pytest.mark.integration
def test_cross_process_conservative_pin_uncertainty_and_staging_cleanup(tmp_path: Path) -> None:
    ws = tmp_path / "ws_uncertain"
    pins_dir = ws / "pins"
    pins_dir.mkdir(parents=True)
    ro_pin = pins_dir / "pin_readonly.pin"
    ro_pin.write_text('{"pin_id":"ro","generation_id":7}', encoding="utf-8")
    os.chmod(ro_pin, 0o444)
    try:
        with acquire_compaction_lock(ws, timeout_seconds=0.0):
            summary = probe_pins(pins_dir)
            # Access denied on probe freezes all deletions and leaves file untouched.
            assert summary.freeze_deletions is True
            assert ro_pin in summary.uncertain_pins
            assert ro_pin.exists()
    finally:
        os.chmod(ro_pin, 0o666)
        ro_pin.unlink()

    # Staging lock-before-mkdir across active vs crashed subprocesses + unowned preservation.
    models_root = tmp_path / "models_root"
    models_root.mkdir()
    staging_code = """
import sys
from pathlib import Path
from uvm.instances import acquire_staging_lease

root = Path(sys.argv[1])
lease = acquire_staging_lease(root, model_id=sys.argv[2])
(lease.staging_dir / "partial.txt").write_text("wip", encoding="utf-8")
print(f"STAGING_READY:{lease.staging_dir}", flush=True)
sys.stdin.readline()
"""
    active_proc = _popen_py(staging_code, str(models_root), "m_active")
    dead_proc = _popen_py(staging_code, str(models_root), "m_dead")
    try:
        assert active_proc.stdout is not None and dead_proc.stdout is not None
        active_dir = Path(active_proc.stdout.readline().strip().split("STAGING_READY:", 1)[1])
        dead_dir = Path(dead_proc.stdout.readline().strip().split("STAGING_READY:", 1)[1])

        unowned_dir = models_root / ".tmp_ws_manual_unowned"
        unowned_dir.mkdir()
        (unowned_dir / "keep.txt").write_text("do_not_delete", encoding="utf-8")

        dead_proc.kill()
        dead_proc.wait(timeout=10)

        report = cleanup_stale_staging(models_root)
        assert dead_dir in report.removed
        assert not dead_dir.exists()
        assert active_dir in report.active_skipped
        assert active_dir.exists()
        assert unowned_dir in report.unowned_preserved
        assert unowned_dir.exists()
    finally:
        if active_proc.stdin is not None:
            active_proc.stdin.write("EXIT\n")
            active_proc.stdin.flush()
        active_proc.wait(timeout=10)

    report2 = cleanup_stale_staging(models_root)
    assert active_dir in report2.removed or active_dir.exists() is False


@pytest.mark.integration
def test_cross_process_registry_crash_detection_and_eval_leaf_lock(tmp_path: Path) -> None:
    models_root = tmp_path / "reg_root"
    ws = tmp_path / "eval_ws"
    ws.mkdir()

    crash_reg_code = """
import sys
from pathlib import Path
from uvm.instances import acquire_registry_lock

root = Path(sys.argv[1])
lease = acquire_registry_lock(root, operation="crash_test", timeout_seconds=5.0)
print("REG_LOCKED", flush=True)
sys.stdin.readline()
"""
    proc = _popen_py(crash_reg_code, str(models_root))
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == "REG_LOCKED"
    proc.kill()
    proc.wait(timeout=10)

    # Next registry holder detects unclean prior transaction via .registry.lock.meta.json.
    with acquire_registry_lock(models_root, operation="recover_check", timeout_seconds=5.0) as r:
        assert r.unclean_prior_transaction is True
    assert not (models_root / ".registry.lock.meta.json").exists()

    # Two evaluator processes increment an evaluation counter strictly serialized under L_eval.
    eval_worker_code = """
import json, sys
from pathlib import Path
from uvm.instances import acquire_evaluation_lock

ws = Path(sys.argv[1])
counter_file = ws / "evaluations" / "seq_counter.json"
print("READY", flush=True)
if sys.stdin.readline().strip() != "GO":
    sys.exit(2)
with acquire_evaluation_lock(ws, timeout_seconds=5.0):
    cur = (
        json.loads(counter_file.read_text(encoding="utf-8"))["seq"]
        if counter_file.exists()
        else 0
    )
    counter_file.write_text(json.dumps({"seq": cur + 1}), encoding="utf-8")
print("DONE:" + str(cur + 1), flush=True)
"""
    p1 = _popen_py(eval_worker_code, str(ws))
    p2 = _popen_py(eval_worker_code, str(ws))
    workers = (("p1", p1), ("p2", p2))
    ready_threads: dict[str, threading.Thread] = {}
    try:
        assert p1.stdout is not None and p2.stdout is not None
        assert p1.stdin is not None and p2.stdin is not None

        ready_boxes: dict[str, list[str]] = {"p1": [], "p2": []}
        for name, worker in workers:
            box = ready_boxes[name]
            thread = threading.Thread(
                target=lambda pipe, out_box: out_box.append(pipe.readline()),
                args=(worker.stdout, box),
                daemon=True,
            )
            ready_threads[name] = thread
            thread.start()

        ready_deadline = time.monotonic() + 30.0
        for name, worker in workers:
            thread = ready_threads[name]
            remaining = max(0.0, ready_deadline - time.monotonic())
            thread.join(timeout=remaining)
            if thread.is_alive():
                worker.kill()
                worker.wait(timeout=5)
                thread.join(timeout=1.0)
                rem_out = ""
                rem_err = ""
                if not thread.is_alive():
                    rem_out, rem_err = worker.communicate(timeout=5)
                elif worker.stderr is not None:
                    rem_err = worker.stderr.read()
                raise AssertionError(
                    f"{name} timed out waiting for READY after 30.0s "
                    f"(rc={worker.returncode}, stdout={rem_out!r}, stderr={rem_err!r})"
                )
            ready_line = ready_boxes[name][0].strip() if ready_boxes[name] else ""
            if ready_line != "READY":
                if worker.poll() is None:
                    worker.kill()
                rem_out, rem_err = worker.communicate(timeout=5)
                raise AssertionError(
                    f"{name} failed before READY (got {ready_line!r}, rc={worker.returncode}, "
                    f"stdout={rem_out!r}, stderr={rem_err!r})"
                )

        p1.stdin.write("GO\n")
        p2.stdin.write("GO\n")
        p1.stdin.flush()
        p2.stdin.flush()

        outputs: list[str] = []
        for name, worker in workers:
            try:
                out, err = worker.communicate(timeout=20)
            except subprocess.TimeoutExpired as exc:
                worker.kill()
                rem_out, rem_err = worker.communicate(timeout=5)
                raise AssertionError(
                    f"{name} timed out after GO (partial_out={exc.output!r}, "
                    f"stdout={rem_out!r}, stderr={rem_err!r})"
                ) from exc
            assert worker.returncode == 0, (
                f"{name} failed with code {worker.returncode}: stdout={out!r}, stderr={err!r}"
            )
            outputs.append(out.strip())
        assert sorted(outputs) == ["DONE:1", "DONE:2"]
    finally:
        for _, worker in workers:
            with contextlib.suppress(Exception):
                if worker.poll() is None:
                    worker.kill()
            with contextlib.suppress(Exception):
                worker.wait(timeout=5)
        for name, worker in workers:
            thread = ready_threads.get(name)
            if thread is not None:
                with contextlib.suppress(Exception):
                    thread.join(timeout=1.0)
            for pipe in (worker.stdin, worker.stderr):
                with contextlib.suppress(Exception):
                    if pipe is not None and not pipe.closed:
                        pipe.close()
            if thread is None or not thread.is_alive():
                with contextlib.suppress(Exception):
                    if worker.stdout is not None and not worker.stdout.closed:
                        worker.stdout.close()
    assert (ws / "evaluations" / "seq_counter.json").read_text(encoding="utf-8") == '{"seq": 2}'


@pytest.mark.integration
def test_cross_process_dir_promotion_no_overwrite_race(tmp_path: Path) -> None:
    worker_code = """
import sys
from pathlib import Path
from uvm.core import UVMCheckpointError
from uvm.instances._fs import atomic_rename_dir_no_overwrite

base = Path(sys.argv[1])
who = sys.argv[2]
rounds = int(sys.argv[3])
print("READY", flush=True)
for idx in range(rounds):
    line = sys.stdin.readline().strip()
    if not line:
        break
    src = base / f".src_{who}_{idx}"
    dst = base / f"target_{idx}"
    src.mkdir(parents=True, exist_ok=True)
    (src / "owner.txt").write_text(who, encoding="utf-8")
    try:
        atomic_rename_dir_no_overwrite(src, dst)
        print(f"WIN:{idx}:{src.exists()}", flush=True)
    except UVMCheckpointError:
        owner_val = (src / "owner.txt").read_text(encoding="utf-8")
        print(f"LOSS:{idx}:{src.exists()}:{owner_val}", flush=True)
"""
    rounds = 6
    # First 4 rounds race on fresh destinations; last 2 rounds race onto existing empty dirs.
    for idx in (4, 5):
        (tmp_path / f"target_{idx}").mkdir()

    p1 = _popen_py(worker_code, str(tmp_path), "p1", str(rounds))
    p2 = _popen_py(worker_code, str(tmp_path), "p2", str(rounds))
    try:
        assert p1.stdout is not None and p2.stdout is not None
        assert p1.stdin is not None and p2.stdin is not None
        assert p1.stdout.readline().strip() == "READY"
        assert p2.stdout.readline().strip() == "READY"
        for idx in range(rounds):
            p1.stdin.write(f"GO:{idx}\n")
            p2.stdin.write(f"GO:{idx}\n")
            p1.stdin.flush()
            p2.stdin.flush()
            r1 = p1.stdout.readline().strip()
            r2 = p2.stdout.readline().strip()
            if idx < 4:
                outcomes = {r1.split(":")[0], r2.split(":")[0]}
                assert outcomes == {"WIN", "LOSS"}, (r1, r2)
                loser = r1 if r1.startswith("LOSS:") else r2
                winner_tag = "p2" if r1.startswith("LOSS:") else "p1"
                assert loser.endswith(":True:" + ("p1" if winner_tag == "p2" else "p2"))
                assert (tmp_path / f"target_{idx}" / "owner.txt").read_text(
                    encoding="utf-8"
                ) == winner_tag
            else:
                assert r1.startswith(f"LOSS:{idx}:True:p1")
                assert r2.startswith(f"LOSS:{idx}:True:p2")
                assert list((tmp_path / f"target_{idx}").iterdir()) == []
        assert p1.wait(timeout=10) == 0
        assert p2.wait(timeout=10) == 0
    finally:
        if p1.poll() is None:
            p1.kill()
        if p2.poll() is None:
            p2.kill()
