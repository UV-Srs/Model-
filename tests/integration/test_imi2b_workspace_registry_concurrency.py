"""Cross-process concurrency and crash-recovery tests for IMI-2b Workspace & Registry."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from uvm.instances import (
    WorkspaceRegistry,
    acquire_registry_lock,
    cleanup_stale_staging,
    create_workspace,
    open_workspace,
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
def test_cross_process_duplicate_workspace_creation_race(tmp_path: Path) -> None:
    worker_code = """
import sys
from pathlib import Path
from uvm.core import ClassVocabulary, ModelSpec, OutputSchema
from uvm.instances import UVMWorkspaceExistsError, create_workspace

root = Path(sys.argv[1])
who = sys.argv[2]
rounds = int(sys.argv[3])
spec = ModelSpec(
    architecture_name="uvm_mnist_cnn",
    architecture_config={"hidden": 16, "worker": who},
    output_schema=OutputSchema(
        task_type="classification",
        output_kind="categorical",
        fields=("logits",),
        vocabulary=ClassVocabulary(("0", "1")),
    ),
)
print("READY", flush=True)
for idx in range(rounds):
    line = sys.stdin.readline().strip()
    if not line:
        break
    mid = f"shared_ws_{idx}"
    try:
        ws = create_workspace(root, spec, model_id=mid)
        print(f"CREATED:{idx}:{ws.model_spec.architecture_config['worker']}", flush=True)
    except UVMWorkspaceExistsError:
        print(f"EXISTS:{idx}", flush=True)
"""
    rounds = 4
    p1 = _popen_py(worker_code, str(tmp_path), "p1", str(rounds))
    p2 = _popen_py(worker_code, str(tmp_path), "p2", str(rounds))
    try:
        assert p1.stdout is not None and p2.stdout is not None
        assert p1.stdin is not None and p2.stdin is not None
        assert p1.stdout.readline().strip() == "READY"
        assert p2.stdout.readline().strip() == "READY"
        for idx in range(rounds):
            p1.stdin.write("GO\n")
            p2.stdin.write("GO\n")
            p1.stdin.flush()
            p2.stdin.flush()
            r1 = p1.stdout.readline().strip()
            r2 = p2.stdout.readline().strip()
            tags = {r1.split(":")[0], r2.split(":")[0]}
            assert tags == {"CREATED", "EXISTS"}, (r1, r2)
            ws = open_workspace(tmp_path / f"shared_ws_{idx}", strict_layout=True)
            winner = r1.split(":")[2] if r1.startswith("CREATED:") else r2.split(":")[2]
            assert ws.model_spec.architecture_config["worker"] == winner
        assert p1.wait(timeout=10) == 0
        assert p2.wait(timeout=10) == 0
    finally:
        if p1.poll() is None:
            p1.kill()
        if p2.poll() is None:
            p2.kill()
    # Zero leftover temp staging directories after concurrent creations finish.
    assert [p for p in tmp_path.iterdir() if p.name.startswith(".tmp_ws_")] == []


@pytest.mark.integration
def test_cross_process_concurrent_create_and_register_with_rebuild(tmp_path: Path) -> None:
    creator_code = """
import sys
from pathlib import Path
from uvm.core import ModelSpec, OutputSchema
from uvm.instances import WorkspaceRegistry

root = Path(sys.argv[1])
who = sys.argv[2]
count = int(sys.argv[3])
reg = WorkspaceRegistry(root, timeout_seconds=10.0)
print("READY", flush=True)
sys.stdin.readline()
for idx in range(count):
    spec = ModelSpec(
        architecture_name="uvm_mnist_cnn",
        architecture_config={"hidden": 8 + idx, "who": who},
        output_schema=OutputSchema(
            task_type="regression",
            output_kind="scalar_regression",
            fields=("y",),
        ),
    )
    reg.create_and_register(spec, model_id=f"ws_{who}_{idx}")
print("DONE:" + str(count), flush=True)
"""
    rebuilder_code = """
import sys
from pathlib import Path
from uvm.instances import WorkspaceRegistry

root = Path(sys.argv[1])
reg = WorkspaceRegistry(root, timeout_seconds=10.0)
print("READY", flush=True)
sys.stdin.readline()
for _ in range(5):
    rep = reg.rebuild()
    assert not rep.invalid_workspaces, rep
    assert not rep.conflicts, rep
print("REBUILD_DONE", flush=True)
"""
    p_a = _popen_py(creator_code, str(tmp_path), "alpha", "3")
    p_b = _popen_py(creator_code, str(tmp_path), "beta", "3")
    p_r = _popen_py(rebuilder_code, str(tmp_path))
    try:
        for p in (p_a, p_b, p_r):
            assert p.stdout is not None and p.stdin is not None
            assert p.stdout.readline().strip() == "READY"
        for p in (p_a, p_b, p_r):
            p.stdin.write("GO\n")
            p.stdin.flush()
        assert p_a.stdout is not None and p_b.stdout is not None and p_r.stdout is not None
        assert p_a.stdout.readline().strip() == "DONE:3"
        assert p_b.stdout.readline().strip() == "DONE:3"
        assert p_r.stdout.readline().strip() == "REBUILD_DONE"
        assert p_a.wait(timeout=15) == 0
        assert p_b.wait(timeout=15) == 0
        assert p_r.wait(timeout=15) == 0
    finally:
        for p in (p_a, p_b, p_r):
            if p.poll() is None:
                p.kill()

    main_reg = WorkspaceRegistry(tmp_path)
    entries = main_reg.list_entries()
    assert {e.model_id for e in entries} == {
        "ws_alpha_0",
        "ws_alpha_1",
        "ws_alpha_2",
        "ws_beta_0",
        "ws_beta_1",
        "ws_beta_2",
    }


@pytest.mark.integration
def test_interrupted_staging_and_killed_registry_recovery(tmp_path: Path) -> None:
    # 1. Subprocess dies holding StagingLease -> Registry ignores .tmp_ws_*, stale GC cleans it.
    crash_stage_code = """
import sys
from pathlib import Path
from uvm.instances import acquire_staging_lease

root = Path(sys.argv[1])
lease = acquire_staging_lease(root, model_id="ws_crashed")
(lease.staging_dir / "workspace_manifest.json").write_text("{incomplete", encoding="utf-8")
print("STAGED:" + str(lease.staging_dir), flush=True)
sys.stdin.readline()
"""
    p_stage = _popen_py(crash_stage_code, str(tmp_path))
    assert p_stage.stdout is not None
    staged_path = Path(p_stage.stdout.readline().strip().split("STAGED:", 1)[1])
    p_stage.kill()
    p_stage.wait(timeout=10)

    # 2. Subprocess publishes ws_recovered then gets killed holding .registry.lock.
    crash_reg_code = """
import sys
from pathlib import Path
from uvm.instances import acquire_registry_lock

root = Path(sys.argv[1])
lease = acquire_registry_lock(root, operation="killed_tx", timeout_seconds=5.0)
print("LOCKED", flush=True)
sys.stdin.readline()
"""
    from uvm.core import ModelSpec, OutputSchema

    spec = ModelSpec(
        architecture_name="uvm_mnist_cnn",
        architecture_config={"hidden": 4},
        output_schema=OutputSchema(
            task_type="regression", output_kind="scalar_regression", fields=("v",)
        ),
    )
    create_workspace(tmp_path, spec, model_id="ws_recovered")

    p_reg = _popen_py(crash_reg_code, str(tmp_path))
    assert p_reg.stdout is not None
    assert p_reg.stdout.readline().strip() == "LOCKED"
    p_reg.kill()
    p_reg.wait(timeout=10)

    # Next registry rebuild cleans unclean lock marker, discovers ws_recovered, ignores .tmp_ws_*.
    reg = WorkspaceRegistry(tmp_path)
    report = reg.rebuild()
    assert report.unclean_prior_transaction is True
    assert report.added == ("ws_recovered",)
    assert report.invalid_workspaces == ()

    # Staging cleanup removes dead crash dir without touching valid ws_recovered.
    cleanup = cleanup_stale_staging(tmp_path)
    assert staged_path in cleanup.removed
    assert not staged_path.exists()
    assert reg.get("ws_recovered").model_id == "ws_recovered"
    # Direct confirm acquire_registry_lock left no lingering meta marker after clean exit.
    with acquire_registry_lock(tmp_path, operation="verify_clean") as check_lock:
        assert check_lock.unclean_prior_transaction is False


@pytest.mark.integration
def test_list_entries_recovers_after_killed_registry_lock_with_valid_prior_index(
    tmp_path: Path,
) -> None:
    from uvm.core import ModelSpec, OutputSchema

    spec = ModelSpec(
        architecture_name="uvm_mnist_cnn",
        architecture_config={"hidden": 8},
        output_schema=OutputSchema(
            task_type="regression", output_kind="scalar_regression", fields=("v",)
        ),
    )
    reg1 = WorkspaceRegistry(tmp_path)
    reg1.create_and_register(spec, model_id="ws_first")
    assert (tmp_path / ".uvm_registry.json").is_file()

    # Publish a second workspace, then simulate a process killed holding .registry.lock
    # after .registry.lock.meta.json was written but before .uvm_registry.json updated.
    create_workspace(tmp_path, spec, model_id="ws_second")
    crash_reg_code = """
import sys
from pathlib import Path
from uvm.instances import acquire_registry_lock

root = Path(sys.argv[1])
lease = acquire_registry_lock(root, operation="interrupted_register", timeout_seconds=5.0)
print("LOCKED", flush=True)
sys.stdin.readline()
"""
    proc = _popen_py(crash_reg_code, str(tmp_path))
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == "LOCKED"
    proc.kill()
    proc.wait(timeout=10)
    assert (tmp_path / ".registry.lock.meta.json").is_file()

    # Fresh registry instance must NOT return stale ws_first-only index via list_entries().
    entries = WorkspaceRegistry(tmp_path).list_entries()
    assert [entry.model_id for entry in entries] == ["ws_first", "ws_second"]
    assert not (tmp_path / ".registry.lock.meta.json").exists()
