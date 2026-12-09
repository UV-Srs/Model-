"""Cross-process concurrency and crash-recovery integration tests for IMI-3."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from uvm.core import (
    ClassVocabulary,
    DeterministicBatchLoader,
    ModelSpec,
    OutputSchema,
    TrainingSpec,
)
from uvm.instances import (
    ModelInstanceFactory,
    UVMConcurrencyError,
    list_evaluation_records,
)


def _mnist_spec() -> ModelSpec:
    return ModelSpec(
        architecture_name="uvm_mnist_cnn",
        architecture_config={
            "in_channels": 1,
            "num_classes": 10,
            "base_channels": 8,
            "hidden_dim": 16,
        },
        output_schema=OutputSchema(
            task_type="classification",
            output_kind="categorical",
            fields=("logits",),
            vocabulary=ClassVocabulary(tuple(str(i) for i in range(10))),
        ),
        training_spec=TrainingSpec(
            optimizer_name="adam",
            learning_rate=1e-3,
            batch_size=8,
            epochs=1,
            seed=23,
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
def test_cross_process_writer_exclusivity_snapshot_reader_and_kill_recovery(
    tmp_path: Path,
) -> None:
    factory = ModelInstanceFactory(tmp_path)
    raw_ds = [(torch.randn(1, 28, 28), torch.tensor(i % 10, dtype=torch.long)) for i in range(8)]
    ds = DeterministicBatchLoader(raw_ds, batch_size=4, shuffle=False)
    with factory.create(_mnist_spec(), model_id="ws_conc_inst") as inst:
        inst.train(ds, epochs=1, auto_checkpoint=True)

    # Child process holds an open writable ModelInstance on ws_conc_inst.
    holder_code = """
import sys
from pathlib import Path
from uvm.instances import ModelInstanceFactory

factory = ModelInstanceFactory(Path(sys.argv[1]))
with factory.resume("ws_conc_inst", selector="last", timeout_seconds=0.0) as inst:
    print("RESUME_HELD", flush=True)
    sys.stdin.readline()
print("RESUME_CLOSED", flush=True)
"""
    proc = _popen_py(holder_code, str(tmp_path))
    try:
        assert proc.stdout is not None and proc.stdin is not None
        assert proc.stdout.readline().strip() == "RESUME_HELD"

        # Contending resume and strict require_unlocked reader fail fast cleanly.
        with pytest.raises(UVMConcurrencyError):
            factory.resume("ws_conc_inst", timeout_seconds=0.0)
        with pytest.raises(UVMConcurrencyError):
            factory.load_for_evaluation(
                "ws_conc_inst",
                selector="last",
                snapshot_policy="require_unlocked",
                timeout_seconds=0.0,
            )

        # committed_snapshot reader succeeds safely while child writer stays open.
        with factory.load_for_evaluation(
            "ws_conc_inst",
            selector="last",
            snapshot_policy="committed_snapshot",
            timeout_seconds=2.0,
        ) as ro:
            assert ro(torch.randn(2, 1, 28, 28)).shape == (2, 10)

        proc.stdin.write("EXIT\n")
        proc.stdin.flush()
        assert proc.stdout.readline().strip() == "RESUME_CLOSED"
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            proc.kill()

    # Now writer is closed -> factory.record_evaluation and crash recovery work cleanly.
    factory.record_evaluation("ws_conc_inst", ds, selector="last")
    assert len(list_evaluation_records(factory.workspace_registry.get("ws_conc_inst"))) == 1

    # Simulate abrupt OS kill while child holds writable ModelInstance -> OS releases lock cleanly.
    kill_code = """
import sys
from pathlib import Path
from uvm.instances import ModelInstanceFactory

factory = ModelInstanceFactory(Path(sys.argv[1]))
inst = factory.resume("ws_conc_inst", selector="last", timeout_seconds=0.0)
print("KILL_ARMED", flush=True)
sys.stdin.readline()
"""
    killed = _popen_py(kill_code, str(tmp_path))
    assert killed.stdout is not None
    assert killed.stdout.readline().strip() == "KILL_ARMED"
    killed.kill()
    killed.wait(timeout=10)

    with factory.resume("ws_conc_inst", selector="last", timeout_seconds=2.0) as clean:
        assert clean.last_generation_id == 1


@pytest.mark.integration
def test_concurrent_multi_process_independent_instances_registry_and_weights(
    tmp_path: Path,
) -> None:
    worker_code = """
import sys
import torch
from pathlib import Path
from uvm.core import (
    ClassVocabulary,
    DeterministicBatchLoader,
    ModelSpec,
    OutputSchema,
    TrainingSpec,
)
from uvm.instances import ModelInstanceFactory

root = Path(sys.argv[1])
idx = int(sys.argv[2])
base_ch = 8 + idx * 4
spec = ModelSpec(
    architecture_name="uvm_mnist_cnn",
    architecture_config={
        "in_channels": 1,
        "num_classes": 10,
        "base_channels": base_ch,
        "hidden_dim": 16,
    },
    output_schema=OutputSchema(
        task_type="classification",
        output_kind="categorical",
        fields=("logits",),
        vocabulary=ClassVocabulary(tuple(str(i) for i in range(10))),
    ),
    training_spec=TrainingSpec(
        optimizer_name="adam", learning_rate=1e-3, batch_size=4, epochs=1, seed=100 + idx
    ),
)
gen = torch.Generator(device="cpu").manual_seed(50 + idx)
raw_ds = [
    (torch.randn(1, 28, 28, generator=gen), torch.tensor(i % 10, dtype=torch.long))
    for i in range(8)
]
ds = DeterministicBatchLoader(raw_ds, batch_size=4, shuffle=True, seed=10 + idx)
factory = ModelInstanceFactory(root)
mid = f"conc_model_{idx}"
with factory.create(spec, model_id=mid, device="cpu") as inst:
    inst.train(ds, epochs=1, auto_checkpoint=True)
    res = inst.evaluate(ds, save_record=True)
print(f"{mid}:{inst.last_generation_id}:{res.loss:.6f}", flush=True)
"""
    procs = [_popen_py(worker_code, str(tmp_path), str(i)) for i in range(3)]
    for proc in procs:
        out, err = proc.communicate(timeout=30)
        assert proc.returncode == 0, err
        assert ":1:" in out.strip()

    factory = ModelInstanceFactory(tmp_path)
    factory.workspace_registry.rebuild()
    entries = {e.model_id for e in factory.workspace_registry.list_entries()}
    assert entries == {"conc_model_0", "conc_model_1", "conc_model_2"}
    for idx in range(3):
        with factory.load_for_evaluation(f"conc_model_{idx}", selector="last") as ro:
            assert ro.spec.architecture_config["base_channels"] == 8 + idx * 4
