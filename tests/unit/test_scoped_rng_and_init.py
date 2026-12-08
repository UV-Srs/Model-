"""Unit tests for ScopedRNGContext isolation, serialization, and generator-aware init."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from uvm.core import (
    ScopedRNGContext,
    UVMConfigError,
    UVMDeviceError,
    UVMParameter,
    create_generator,
    get_rng_state,
    is_cuda_available,
    set_seed,
    validate_scoped_rng_state_dict,
)
from uvm.layers import init


@pytest.mark.unit
def test_scoped_rng_context_isolates_streams_from_global_rng(tmp_path: Path) -> None:
    set_seed(999)
    global_before = get_rng_state()

    ctx_a = ScopedRNGContext(seed=123, device="cpu")
    ctx_b = ScopedRNGContext(seed=123, device="cpu")

    # Independent draws match across identical contexts
    assert ctx_a.python_rng.random() == ctx_b.python_rng.random()
    assert float(ctx_a.numpy_rng.normal()) == float(ctx_b.numpy_rng.normal())
    t_a = torch.randn(4, 4, generator=ctx_a.torch_generator)
    t_b = torch.randn(4, 4, generator=ctx_b.torch_generator)
    assert torch.equal(t_a, t_b)

    # Mutating global RNG does not affect scoped context
    _ = torch.randn(10)
    _ = np.random.normal(size=10)
    assert ctx_a.python_rng.randint(0, 10**6) == ctx_b.python_rng.randint(0, 10**6)

    # Save / reload mid-stream via weights_only=True checkpoint
    saved_state = ctx_a.state_dict()
    ckpt_file = tmp_path / "scoped_rng.pt"
    torch.save(saved_state, ckpt_file)
    loaded_raw = torch.load(ckpt_file, map_location="cpu", weights_only=True)

    # Advance ctx_a further, then advance ctx_c restored from loaded_raw -> exact match
    expected_py = [ctx_a.python_rng.random() for _ in range(3)]
    expected_np = ctx_a.numpy_rng.random(3).tolist()
    expected_pt = torch.rand(5, generator=ctx_a.cpu_generator)

    ctx_c = ScopedRNGContext(seed=0, device="cpu")
    status = ctx_c.load_state_dict(loaded_raw)
    assert status == {"python": True, "numpy": True, "torch_cpu": True, "torch_cuda": False}
    assert ctx_c.seed == 123
    assert [ctx_c.python_rng.random() for _ in range(3)] == expected_py
    assert ctx_c.numpy_rng.random(3).tolist() == expected_np
    assert torch.equal(torch.rand(5, generator=ctx_c.cpu_generator), expected_pt)

    # Restore global RNG explicitly via set_seed(999) test check:
    # Verify ScopedRNGContext.from_state_dict never mutates global state
    set_seed(999)
    snap_before = get_rng_state()
    ctx_d = ScopedRNGContext.from_state_dict(loaded_raw)
    _ = ctx_d.python_rng.random()
    _ = ctx_d.numpy_rng.uniform()
    _ = torch.randn(3, generator=ctx_d.cpu_generator)
    snap_after = get_rng_state()
    assert torch.equal(snap_before["torch_cpu_rng_state"], snap_after["torch_cpu_rng_state"])
    assert snap_before["python_rng_state"] == snap_after["python_rng_state"]
    assert snap_before["numpy_rng_state"] == snap_after["numpy_rng_state"]
    assert global_before["deterministic_algorithms_enabled"] == snap_after[
        "deterministic_algorithms_enabled"
    ]


@pytest.mark.unit
def test_scoped_rng_context_transactional_failure_and_cross_device_policy() -> None:
    ctx = ScopedRNGContext(seed=42, device="cpu", require_exact_device_rng=True)
    baseline_py = ctx.python_rng.getstate()
    baseline_np = copy.deepcopy(ctx.numpy_rng.bit_generator.state)
    baseline_pt = ctx.cpu_generator.get_state().clone()

    # Simulate snapshot saved on CUDA device
    cuda_snapshot = ctx.state_dict()
    cuda_snapshot["device"] = "cuda:0"
    cuda_snapshot["cuda_generator_state"] = torch.zeros(16, dtype=torch.uint8)

    # Strict default rejects cross-device restore without mutating existing context streams
    with pytest.raises(UVMDeviceError, match="Cross-device ScopedRNGContext"):
        ctx.load_state_dict(cuda_snapshot)

    assert ctx.python_rng.getstate() == baseline_py
    assert ctx.numpy_rng.bit_generator.state == baseline_np
    assert torch.equal(ctx.cpu_generator.get_state(), baseline_pt)

    # Permissive opt-in restores CPU / Python / NumPy streams cleanly
    ctx_mod = ScopedRNGContext(seed=7, device="cpu", require_exact_device_rng=True)
    status = ctx_mod.load_state_dict(cuda_snapshot, require_exact_device_rng=False)
    assert status == {"python": True, "numpy": True, "torch_cpu": True, "torch_cuda": False}
    assert ctx_mod.seed == 42

    # Mismatched generator_for CUDA on CPU context raises UVMDeviceError
    with pytest.raises(UVMDeviceError):
        ctx.generator_for("cuda:0")

    # Corrupt state_dict leaves streams unmodified
    corrupt = ctx.state_dict()
    corrupt["numpy_rng_state"]["bit_generator"] = "MT19937"
    with pytest.raises(UVMConfigError):
        ctx.load_state_dict(corrupt)
    assert ctx.python_rng.getstate() == baseline_py
    assert torch.equal(ctx.cpu_generator.get_state(), baseline_pt)


@pytest.mark.cuda
def test_scoped_rng_context_cuda_roundtrip_and_cross_device() -> None:
    if not is_cuda_available():
        pytest.skip("CUDA unavailable on host")

    cuda_ctx = ScopedRNGContext(seed=55, device="cuda:0")
    snap = cuda_ctx.state_dict()
    assert snap["cuda_generator_state"] is not None
    expected = torch.randn(4, 4, device="cuda:0", generator=cuda_ctx.torch_generator)

    restored_cuda = ScopedRNGContext(seed=1, device="cuda:0")
    status = restored_cuda.load_state_dict(snap)
    assert status == {"python": True, "numpy": True, "torch_cpu": True, "torch_cuda": True}
    actual = torch.randn(4, 4, device="cuda:0", generator=restored_cuda.torch_generator)
    assert torch.equal(expected, actual)

    # CPU snapshot restored onto CUDA rejects with strict policy, succeeds with False
    cpu_snap = ScopedRNGContext(seed=11, device="cpu").state_dict()
    with pytest.raises(UVMDeviceError):
        restored_cuda.load_state_dict(cpu_snap, require_exact_device_rng=True)
    status_partial = restored_cuda.load_state_dict(cpu_snap, require_exact_device_rng=False)
    assert status_partial == {"python": True, "numpy": True, "torch_cpu": True, "torch_cuda": False}


@pytest.mark.unit
def test_initializers_support_explicit_generator_without_global_rng_mutation() -> None:
    set_seed(321)
    global_before = torch.get_rng_state().clone()

    for fn in (
        init.uniform_,
        init.normal_,
        init.xavier_uniform_,
        init.xavier_normal_,
        init.kaiming_uniform_,
        init.kaiming_normal_,
    ):
        g1 = create_generator(77, device="cpu")
        g2 = create_generator(77, device="cpu")
        p1 = UVMParameter(torch.empty(6, 4))
        p2 = UVMParameter(torch.empty(6, 4))
        fn(p1, generator=g1)
        fn(p2, generator=g2)
        assert torch.equal(p1.data, p2.data)

    # Global CPU RNG remains completely untouched by explicit-generator calls
    assert torch.equal(torch.get_rng_state(), global_before)

    # Non-generator raises UVMConfigError
    with pytest.raises(UVMConfigError):
        init.uniform_(torch.empty(2, 2), generator=123)  # type: ignore[arg-type]

    if is_cuda_available():
        cuda_gen = create_generator(5, device="cuda:0")
        with pytest.raises(UVMDeviceError):
            init.kaiming_normal_(torch.empty(4, 4, device="cpu"), generator=cuda_gen)


@pytest.mark.unit
def test_scoped_rng_strict_payload_bounds_and_interleaved_independence() -> None:
    set_seed(777)
    global_before = get_rng_state()

    ctx1 = ScopedRNGContext(seed=10, device="cpu")
    ctx2 = ScopedRNGContext(seed=10, device="cpu")
    # Interleave draws unequally across ctx1 and ctx2
    c1_py = [ctx1.python_rng.random(), ctx1.python_rng.random()]
    c1_np = [float(ctx1.numpy_rng.random()), float(ctx1.numpy_rng.random())]
    c1_t = [torch.randn(3, generator=ctx1.cpu_generator) for _ in range(2)]
    # Advance ctx1 extra steps before touching ctx2
    _ = ctx1.python_rng.random()
    _ = ctx1.numpy_rng.random()
    _ = torch.randn(3, generator=ctx1.cpu_generator)
    # ctx2 must remain identical to ctx1's initial stream
    assert [ctx2.python_rng.random(), ctx2.python_rng.random()] == c1_py
    assert [float(ctx2.numpy_rng.random()), float(ctx2.numpy_rng.random())] == c1_np
    draws2 = [torch.randn(3, generator=ctx2.cpu_generator) for _ in range(2)]
    for t1, t2 in zip(c1_t, draws2, strict=True):
        assert torch.equal(t1, t2)

    base = ctx1.state_dict()
    assert validate_scoped_rng_state_dict(base)["seed"] == 10

    # PCG64 128-bit state/inc overflow & uint32 uinteger overflow rejected as UVMConfigError
    for field_path, bad_val in (
        (("numpy_rng_state", "state", "state"), str(1 << 128)),
        (("numpy_rng_state", "state", "state"), 10**50),
        (("numpy_rng_state", "state", "inc"), str(1 << 128)),
        (("numpy_rng_state", "state", "inc"), "-1"),
        (("numpy_rng_state", "uinteger"), 1 << 32),
        (("numpy_rng_state", "has_uint32"), 2),
    ):
        bad = copy.deepcopy(base)
        cursor: Any = bad
        for key in field_path[:-1]:
            cursor = cursor[key]
        cursor[field_path[-1]] = bad_val
        with pytest.raises(UVMConfigError):
            validate_scoped_rng_state_dict(bad)
        with pytest.raises(UVMConfigError):
            ctx1.load_state_dict(bad)

    # Wrong CPU generator byte length & malformed Python RNG state fail upfront cleanly
    bad_cpu_len = copy.deepcopy(base)
    bad_cpu_len["cpu_generator_state"] = torch.zeros(16, dtype=torch.uint8)
    with pytest.raises(UVMConfigError, match="Malformed ScopedRNGContext"):
        validate_scoped_rng_state_dict(bad_cpu_len)

    bad_py = copy.deepcopy(base)
    bad_py["python_rng_state"] = (3, [1, 2, 3], None)
    with pytest.raises(UVMConfigError, match="Malformed ScopedRNGContext"):
        validate_scoped_rng_state_dict(bad_py)

    global_after = get_rng_state()
    assert torch.equal(global_before["torch_cpu_rng_state"], global_after["torch_cpu_rng_state"])
    assert global_before["python_rng_state"] == global_after["python_rng_state"]
    assert global_before["numpy_rng_state"] == global_after["numpy_rng_state"]


@pytest.mark.unit
def test_initializers_reject_non_finite_bool_and_invalid_bounds() -> None:
    p = UVMParameter(torch.empty(4, 4))
    for bad_scalar in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(UVMConfigError):
            init.uniform_(p, a=bad_scalar, b=1.0)
        with pytest.raises(UVMConfigError):
            init.uniform_(p, a=0.0, b=bad_scalar)
        with pytest.raises(UVMConfigError):
            init.normal_(p, mean=bad_scalar, std=1.0)
        with pytest.raises(UVMConfigError):
            init.normal_(p, mean=0.0, std=bad_scalar)
        with pytest.raises(UVMConfigError):
            init.xavier_uniform_(p, gain=bad_scalar)
        with pytest.raises(UVMConfigError):
            init.xavier_normal_(p, gain=bad_scalar)
        with pytest.raises(UVMConfigError):
            init.kaiming_uniform_(p, a=bad_scalar)
        with pytest.raises(UVMConfigError):
            init.kaiming_normal_(p, a=bad_scalar)

    for bad_gain in (0.0, -0.5):
        with pytest.raises(UVMConfigError):
            init.xavier_uniform_(p, gain=bad_gain)
        with pytest.raises(UVMConfigError):
            init.xavier_normal_(p, gain=bad_gain)

    with pytest.raises(UVMConfigError):
        init.kaiming_uniform_(p, mode="bad_mode")
    with pytest.raises(UVMConfigError):
        init.kaiming_normal_(p, nonlinearity=123)  # type: ignore[arg-type]

    # Legacy default generator=None remains bitwise reproducible under torch.manual_seed
    torch.manual_seed(42)
    ref = UVMParameter(torch.empty(4, 4))
    init.kaiming_normal_(ref, mode="fan_in", nonlinearity="relu")
    torch.manual_seed(42)
    again = UVMParameter(torch.empty(4, 4))
    init.kaiming_normal_(again, mode="fan_in", nonlinearity="relu")
    assert torch.equal(ref.data, again.data)
