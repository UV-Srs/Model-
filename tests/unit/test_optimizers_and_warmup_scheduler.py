"""Unit and analytical tests for param-group SGD/Adam/AdamW and WarmupLRScheduler."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch

from uvm.core import UVMCheckpointError, UVMConfigError, UVMParameter
from uvm.training import (
    SGD,
    Adam,
    AdamW,
    CosineAnnealingLR,
    MultiStepLR,
    StepLR,
    WarmupLRScheduler,
)


@pytest.mark.unit
def test_sgd_and_adam_multi_param_groups_and_state_roundtrip(device: torch.device) -> None:
    p_decay = UVMParameter(torch.tensor([2.0, -4.0], dtype=torch.float64, device=device))
    p_no_decay = UVMParameter(torch.tensor([2.0, -4.0], dtype=torch.float64, device=device))

    opt_sgd = SGD(
        [
            {"params": [p_decay], "lr": 0.1, "weight_decay": 0.5, "momentum": 0.0},
            {"params": [p_no_decay], "lr": 0.2, "weight_decay": 0.0, "momentum": 0.0},
        ],
        lr=0.1,
    )
    p_decay.grad = torch.tensor([1.0, 1.0], dtype=torch.float64, device=device)
    p_no_decay.grad = torch.tensor([1.0, 1.0], dtype=torch.float64, device=device)
    opt_sgd.step()

    # p_decay: g_eff = [2.0, -1.0], new = [2 - 0.1*2, -4 - 0.1*(-1)] = [1.8, -3.9]
    # p_no_decay: g_eff = [1.0, 1.0], new = [2 - 0.2*1, -4 - 0.2*1] = [1.8, -4.2]
    assert torch.allclose(
        p_decay.data, torch.tensor([1.8, -3.9], dtype=torch.float64, device=device), atol=1e-12
    )
    assert torch.allclose(
        p_no_decay.data, torch.tensor([1.8, -4.2], dtype=torch.float64, device=device), atol=1e-12
    )

    # Duplicate param across groups fails loudly
    with pytest.raises(UVMConfigError):
        Adam([{"params": [p_decay]}, {"params": [p_decay]}])

    # Multi-group Adam state_dict preserves group lr and weight_decay across reload
    a1 = UVMParameter(torch.tensor([1.0], dtype=torch.float64, device=device))
    a2 = UVMParameter(torch.tensor([1.0], dtype=torch.float64, device=device))
    opt1 = Adam(
        [
            {"params": [a1], "lr": 0.05, "weight_decay": 0.2},
            {"params": [a2], "lr": 0.01, "weight_decay": 0.0},
        ]
    )
    a1.grad = torch.tensor([0.3], dtype=torch.float64, device=device)
    a2.grad = torch.tensor([0.3], dtype=torch.float64, device=device)
    opt1.step()
    saved = opt1.state_dict()

    b1 = UVMParameter(a1.data.detach().clone())
    b2 = UVMParameter(a2.data.detach().clone())
    opt2 = Adam([{"params": [b1], "lr": 0.9}, {"params": [b2], "lr": 0.9}])
    opt2.load_state_dict(saved)
    assert opt2.get_lrs() == pytest.approx([0.05, 0.01])
    assert opt2.param_groups[0]["weight_decay"] == pytest.approx(0.2)
    assert opt2.param_groups[1]["weight_decay"] == pytest.approx(0.0)

    a1.grad = torch.tensor([0.4], dtype=torch.float64, device=device)
    a2.grad = torch.tensor([0.4], dtype=torch.float64, device=device)
    b1.grad = torch.tensor([0.4], dtype=torch.float64, device=device)
    b2.grad = torch.tensor([0.4], dtype=torch.float64, device=device)
    opt1.step()
    opt2.step()
    assert torch.allclose(a1.data, b1.data, atol=1e-12)
    assert torch.allclose(a2.data, b2.data, atol=1e-12)


@pytest.mark.unit
def test_adamw_decoupled_weight_decay_analytical_reference(device: torch.device) -> None:
    theta_init = torch.tensor([3.0, -2.0], dtype=torch.float64, device=device)
    p_adamw = UVMParameter(theta_init.clone())
    p_adam = UVMParameter(theta_init.clone())

    lr = 0.1
    b1, b2 = 0.9, 0.999
    eps = 1e-8
    wd = 0.05
    opt_w = AdamW([p_adamw], lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)
    opt_c = Adam([p_adam], lr=lr, betas=(b1, b2), eps=eps, weight_decay=wd)

    grads = [
        torch.tensor([0.4, -0.8], dtype=torch.float64, device=device),
        torch.tensor([-0.2, 0.6], dtype=torch.float64, device=device),
        torch.tensor([0.1, 0.3], dtype=torch.float64, device=device),
    ]

    ref_theta = theta_init.clone()
    m = torch.zeros(2, dtype=torch.float64, device=device)
    v = torch.zeros(2, dtype=torch.float64, device=device)

    for t, g in enumerate(grads, start=1):
        p_adamw.grad = g.clone()
        p_adam.grad = g.clone()
        opt_w.step()
        opt_c.step()

        # Exact closed-form AdamW equation
        ref_theta = ref_theta * (1.0 - lr * wd)
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g * g)
        m_hat = m / (1.0 - math.pow(b1, t))
        v_hat = v / (1.0 - math.pow(b2, t))
        ref_theta = ref_theta - lr * m_hat / (torch.sqrt(v_hat) + eps)

        assert torch.allclose(p_adamw.data, ref_theta, atol=1e-12, rtol=1e-12)

    # Decoupled AdamW must differ from coupled L2 Adam when weight_decay > 0
    assert not torch.allclose(p_adamw.data, p_adam.data, atol=1e-4)

    # AdamW with weight_decay=0.0 matches Adam with weight_decay=0.0 identically
    p_w0 = UVMParameter(theta_init.clone())
    p_a0 = UVMParameter(theta_init.clone())
    opt_w0 = AdamW([p_w0], lr=lr, weight_decay=0.0)
    opt_a0 = Adam([p_a0], lr=lr, weight_decay=0.0)
    for g in grads:
        p_w0.grad = g.clone()
        p_a0.grad = g.clone()
        opt_w0.step()
        opt_a0.step()
    assert torch.allclose(p_w0.data, p_a0.data, atol=1e-12)


@pytest.mark.unit
def test_warmup_scheduler_formulas_boundaries_param_groups_and_resume() -> None:
    p1 = UVMParameter(torch.tensor([1.0]))
    p2 = UVMParameter(torch.tensor([2.0]))
    opt = AdamW(
        [
            {"params": [p1], "lr": 0.1},
            {"params": [p2], "lr": 0.05},
        ]
    )

    # Validation failures before init must leave optimizer LRs untouched
    with pytest.raises(UVMConfigError):
        WarmupLRScheduler(opt, warmup_steps=4, after_scheduler="cosine", total_steps=4)
    with pytest.raises(UVMConfigError):
        WarmupLRScheduler(
            opt, warmup_steps=2, after_scheduler="cosine", total_steps=6, eta_min=0.08
        )
    assert opt.get_lrs() == pytest.approx([0.1, 0.05])

    sched = WarmupLRScheduler(
        opt,
        warmup_steps=4,
        after_scheduler="cosine",
        total_steps=8,
        start_factor=0.2,
        end_factor=1.0,
        eta_min=0.01,
    )
    # t=0 (start): [0.02, 0.01]
    assert sched.get_last_lrs() == pytest.approx([0.02, 0.01])

    observed = [sched.get_last_lrs()] + [
        (sched.step(), sched.get_last_lrs())[1] for _ in range(9)
    ]
    expected_g0 = [
        0.02,  # t=0
        0.04,  # t=1
        0.06,  # t=2
        0.08,  # t=3
        0.10,  # t=4 (warmup peak handoff -> cosine t'=0)
        0.01 + 0.5 * 0.09 * (1.0 + math.cos(math.pi * 1.0 / 4.0)),  # t=5
        0.055,  # t=6 (midpoint: 0.01 + 0.5 * 0.09)
        0.01 + 0.5 * 0.09 * (1.0 + math.cos(math.pi * 3.0 / 4.0)),  # t=7
        0.01,  # t=8 (total_steps floor)
        0.01,  # t=9 (clamped at eta_min)
    ]
    for idx, exp0 in enumerate(expected_g0):
        assert observed[idx][0] == pytest.approx(exp0, rel=1e-9, abs=1e-12)

    # Resume midway at t=3
    opt_a = AdamW([{"params": [UVMParameter(torch.tensor([1.0]))], "lr": 0.1}])
    sched_a = WarmupLRScheduler(
        opt_a,
        warmup_steps=4,
        after_scheduler="cosine",
        total_steps=8,
        start_factor=0.2,
        eta_min=0.01,
    )
    for _ in range(3):
        sched_a.step()
    saved_state = sched_a.state_dict()
    expected_tail = [sched_a.step() for _ in range(5)]

    opt_b = AdamW([{"params": [UVMParameter(torch.tensor([1.0]))], "lr": 0.999}])
    sched_b = WarmupLRScheduler(
        opt_b,
        warmup_steps=4,
        after_scheduler="cosine",
        total_steps=8,
        start_factor=0.2,
        eta_min=0.01,
    )
    sched_b.load_state_dict(saved_state)
    assert opt_b.get_lr() == pytest.approx(saved_state["last_lr"])
    assert [sched_b.step() for _ in range(5)] == pytest.approx(expected_tail)

    # Verify remaining strategies: constant, step, multistep, exponential, linear
    opt_c = SGD([UVMParameter(torch.tensor([1.0]))], lr=0.2)
    s_step = WarmupLRScheduler(
        opt_c, warmup_steps=2, after_scheduler="step", step_size=2, gamma=0.5, start_factor=0.5
    )
    assert [s_step.get_last_lr()] + [s_step.step() for _ in range(4)] == pytest.approx(
        [0.1, 0.15, 0.2, 0.2, 0.1]
    )

    opt_m = SGD([UVMParameter(torch.tensor([1.0]))], lr=0.1)
    s_multi = WarmupLRScheduler(
        opt_m,
        warmup_steps=1,
        after_scheduler="multistep",
        milestones=[1, 3],
        gamma=0.5,
        start_factor=0.5,
    )
    assert [s_multi.get_last_lr()] + [s_multi.step() for _ in range(4)] == pytest.approx(
        [0.05, 0.1, 0.05, 0.05, 0.025]
    )

    opt_e = SGD([UVMParameter(torch.tensor([1.0]))], lr=0.1)
    s_exp = WarmupLRScheduler(
        opt_e, warmup_steps=1, after_scheduler="exponential", gamma=0.5, start_factor=0.5
    )
    assert [s_exp.get_last_lr()] + [s_exp.step() for _ in range(2)] == pytest.approx(
        [0.05, 0.1, 0.05]
    )

    opt_l = SGD([UVMParameter(torch.tensor([1.0]))], lr=0.2)
    s_lin = WarmupLRScheduler(
        opt_l,
        warmup_steps=2,
        after_scheduler="linear",
        after_total_iters=2,
        start_factor=0.5,
        after_end_factor=0.25,
    )
    assert [s_lin.get_last_lr()] + [s_lin.step() for _ in range(4)] == pytest.approx(
        [0.1, 0.15, 0.2, 0.125, 0.05]
    )

    # Also verify CosineAnnealingLR multi-group base_lrs scaling
    opt_mg = SGD(
        [
            {"params": [UVMParameter(torch.tensor([1.0]))], "lr": 0.2},
            {"params": [UVMParameter(torch.tensor([2.0]))], "lr": 0.1},
        ]
    )
    cos_mg = CosineAnnealingLR(opt_mg, T_max=2, eta_min=0.0)
    cos_mg.step()
    assert cos_mg.get_last_lrs() == pytest.approx([0.1, 0.05])
    with pytest.raises(UVMCheckpointError):
        cos_mg.load_state_dict(saved_state)


@pytest.mark.unit
def test_optimizer_defaults_sync_post_load_group_device_and_invalid_state_keys(
    device: torch.device,
) -> None:
    # 1. AdamW & Adam restoration syncs defaults, param_groups, and mirror attrs
    for opt_cls in (Adam, AdamW):
        p1 = UVMParameter(torch.tensor([2.0, -1.0], dtype=torch.float64, device=device))
        p2 = UVMParameter(torch.tensor([0.5, 1.5], dtype=torch.float64, device=device))
        src = opt_cls(
            [
                {"params": [p1], "lr": 0.02, "weight_decay": 0.05},
                {"params": [p2], "lr": 0.01, "weight_decay": 0.0},
            ],
            lr=0.02,
            betas=(0.8, 0.99),
            eps=1e-6,
            weight_decay=0.05,
        )
        p1.grad = torch.tensor([0.3, -0.2], dtype=torch.float64, device=device)
        p2.grad = torch.tensor([0.1, 0.4], dtype=torch.float64, device=device)
        src.step()
        saved = src.state_dict()

        q1 = UVMParameter(p1.data.detach().clone().cpu())
        q2 = UVMParameter(p2.data.detach().clone().cpu())
        dst = opt_cls(
            [{"params": [q1]}, {"params": [q2]}],
            lr=0.9,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.99,
        )
        # Restore CPU-side then move state tensors explicitly to target device (CPU or CUDA)
        dst.load_state_dict(saved)
        assert dst.defaults["weight_decay"] == pytest.approx(0.05)
        assert dst.defaults["betas"] == (0.8, 0.99)
        assert dst.defaults["eps"] == pytest.approx(1e-6)
        assert dst.lr == pytest.approx(0.02)
        assert dst.weight_decay == pytest.approx(0.05)
        assert dst.betas == (0.8, 0.99)
        assert dst.eps == pytest.approx(1e-6)

        with torch.no_grad():
            q1.data = q1.data.to(device)
            q2.data = q2.data.to(device)
        dst.to(device)
        for st in dst.state.values():
            assert st["exp_avg"].device == device
            assert st["exp_avg_sq"].device == device

        # Adding a new group after load_state_dict inherits restored defaults (NOT stale 0.99/1e-8)
        q3 = UVMParameter(torch.tensor([1.0], dtype=torch.float64, device=device))
        dst.add_param_group({"params": [q3]})
        assert dst.param_groups[2]["lr"] == pytest.approx(0.02)
        assert dst.param_groups[2]["weight_decay"] == pytest.approx(0.05)
        assert dst.param_groups[2]["betas"] == (0.8, 0.99)
        assert dst.param_groups[2]["eps"] == pytest.approx(1e-6)

    # 2. SGD mirror attributes & defaults sync across restore + post-restore add_param_group
    s1 = UVMParameter(torch.tensor([1.0], dtype=torch.float64, device=device))
    sgd_src = SGD([s1], lr=0.05, momentum=0.9, weight_decay=0.01, dampening=0.0, nesterov=True)
    s1.grad = torch.tensor([0.2], dtype=torch.float64, device=device)
    sgd_src.step()
    sgd_saved = sgd_src.state_dict()

    s_dst = SGD(
        [UVMParameter(torch.tensor([1.0], dtype=torch.float64, device=device))],
        lr=0.5,
        momentum=0.0,
        weight_decay=0.5,
        nesterov=False,
    )
    s_dst.load_state_dict(sgd_saved)
    assert s_dst.momentum == pytest.approx(0.9)
    assert s_dst.weight_decay == pytest.approx(0.01)
    assert s_dst.nesterov is True
    s_extra = UVMParameter(torch.tensor([2.0], dtype=torch.float64, device=device))
    s_dst.add_param_group({"params": [s_extra]})
    assert s_dst.param_groups[1]["momentum"] == pytest.approx(0.9)
    assert s_dst.param_groups[1]["nesterov"] is True

    # 3. Malformed state keys/entries raise UVMCheckpointError rather than ValueError/TypeError
    probe_opt = AdamW([UVMParameter(torch.tensor([1.0]))], lr=0.01)
    probe_opt.params[0].grad = torch.tensor([0.5])
    probe_opt.step()
    base_state = probe_opt.state_dict()
    for bad_key in ("not_an_int", True, 1.5, "00", -1):
        bad = dict(base_state)
        bad["state"] = {bad_key: dict(base_state["state"][0])}
        with pytest.raises(UVMCheckpointError):
            probe_opt.load_state_dict(bad)
    bad_entry = dict(base_state)
    bad_entry["state"] = {0: "corrupt_entry"}
    with pytest.raises(UVMCheckpointError):
        probe_opt.load_state_dict(bad_entry)
    bad_step = dict(base_state)
    bad_step["state"] = {
        0: {**base_state["state"][0], "step": -1}
    }
    with pytest.raises(UVMCheckpointError):
        probe_opt.load_state_dict(bad_step)
    bad_nan_tensor = dict(base_state)
    bad_nan_tensor["state"] = {
        0: {**base_state["state"][0], "exp_avg": torch.tensor([float("nan")])}
    }
    with pytest.raises(UVMCheckpointError):
        probe_opt.load_state_dict(bad_nan_tensor)


@pytest.mark.unit
def test_optimizer_defaults_preserved_independently_of_group_lrs_and_scheduler() -> None:
    # Distinct values: default lr=0.1, group 0 lr=0.2, group 1 lr=0.05 (plus distinct wd)
    for opt_cls in (SGD, Adam, AdamW):
        p0 = UVMParameter(torch.tensor([1.0], dtype=torch.float64))
        p1 = UVMParameter(torch.tensor([2.0], dtype=torch.float64))
        src = opt_cls(
            [
                {"params": [p0], "lr": 0.2, "weight_decay": 0.05},
                {"params": [p1], "lr": 0.05, "weight_decay": 0.0},
            ],
            lr=0.1,
            weight_decay=0.03,
        )
        p0.grad = torch.tensor([0.5], dtype=torch.float64)
        p1.grad = torch.tensor([-0.5], dtype=torch.float64)
        src.step()
        saved_opt_1 = src.state_dict()
        assert saved_opt_1["defaults"]["lr"] == pytest.approx(0.1)

        # Restore into an optimizer initialized with completely different defaults & group LRs
        q0 = UVMParameter(p0.data.detach().clone())
        q1 = UVMParameter(p1.data.detach().clone())
        dst = opt_cls(
            [{"params": [q0], "lr": 0.8}, {"params": [q1], "lr": 0.7}],
            lr=0.9,
            weight_decay=0.5,
        )
        dst.load_state_dict(saved_opt_1)
        assert dst.defaults["lr"] == pytest.approx(0.1)
        assert dst.defaults["weight_decay"] == pytest.approx(0.03)
        assert dst.get_lrs() == pytest.approx([0.2, 0.05])
        assert dst.param_groups[0]["weight_decay"] == pytest.approx(0.05)
        assert dst.param_groups[1]["weight_decay"] == pytest.approx(0.0)

        # Adding a third group after restore inherits defaults (lr=0.1, wd=0.03), NOT group 0's 0.2
        q2 = UVMParameter(torch.tensor([3.0], dtype=torch.float64))
        dst.add_param_group({"params": [q2]})
        assert dst.param_groups[2]["lr"] == pytest.approx(0.1)
        assert dst.param_groups[2]["weight_decay"] == pytest.approx(0.03)

        # Attaching and stepping a scheduler updates group LRs without corrupting defaults
        sched = StepLR(dst, step_size=1, gamma=0.5)
        sched.step()
        assert dst.get_lrs() == pytest.approx([0.1, 0.025, 0.05])
        assert dst.defaults["lr"] == pytest.approx(0.1)
        assert dst.defaults["weight_decay"] == pytest.approx(0.03)

        # Save again after scheduler step & restore both optimizer and scheduler into fresh objects
        saved_opt_2 = dst.state_dict()
        saved_sched_2 = sched.state_dict()
        r0 = UVMParameter(q0.data.detach().clone())
        r1 = UVMParameter(q1.data.detach().clone())
        r2 = UVMParameter(q2.data.detach().clone())
        resumed_opt = opt_cls(
            [{"params": [r0]}, {"params": [r1]}, {"params": [r2]}],
            lr=0.99,
            weight_decay=0.99,
        )
        resumed_sched = StepLR(resumed_opt, step_size=1, gamma=0.5)
        resumed_opt.load_state_dict(saved_opt_2)
        resumed_sched.load_state_dict(saved_sched_2)

        assert resumed_opt.defaults["lr"] == pytest.approx(0.1)
        assert resumed_opt.defaults["weight_decay"] == pytest.approx(0.03)
        assert resumed_opt.get_lrs() == pytest.approx([0.1, 0.025, 0.05])
        assert resumed_sched.base_lrs == pytest.approx([0.2, 0.05, 0.1])

        # New group added after second restore still inherits preserved defaults (lr=0.1, wd=0.03)
        r3 = UVMParameter(torch.tensor([4.0], dtype=torch.float64))
        resumed_opt.add_param_group({"params": [r3]})
        assert resumed_opt.param_groups[3]["lr"] == pytest.approx(0.1)
        assert resumed_opt.param_groups[3]["weight_decay"] == pytest.approx(0.03)


@pytest.mark.unit
def test_scheduler_load_state_dict_strict_validation_and_legacy_compat() -> None:
    def _make_two_group_step_scheduler() -> tuple[SGD, StepLR]:
        opt = SGD(
            [
                {"params": [UVMParameter(torch.tensor([1.0]))], "lr": 0.2},
                {"params": [UVMParameter(torch.tensor([2.0]))], "lr": 0.1},
            ],
            lr=0.05,
        )
        return opt, StepLR(opt, step_size=2, gamma=0.5)

    opt_src, sched_src = _make_two_group_step_scheduler()
    sched_src.step()
    sched_src.step()  # last_epoch=2 -> [0.1, 0.05]
    valid_state = sched_src.state_dict()

    def _assert_rejected(corrupt_state: dict[str, Any]) -> None:
        opt_t, sched_t = _make_two_group_step_scheduler()
        with pytest.raises(UVMCheckpointError):
            sched_t.load_state_dict(corrupt_state)
        assert sched_t.last_epoch == 0
        assert sched_t.base_lrs == pytest.approx([0.2, 0.1])
        assert opt_t.get_lrs() == pytest.approx([0.2, 0.1])
        assert opt_t.defaults["lr"] == pytest.approx(0.05)

    # 1. Invalid config types or missing config key
    for bad_cfg in (None, "step_size=2", 123, [2, 0.5], True):
        bad = dict(valid_state)
        bad["config"] = bad_cfg
        _assert_rejected(bad)
    missing_cfg = dict(valid_state)
    missing_cfg.pop("config")
    _assert_rejected(missing_cfg)

    # 2. Malformed config values (bool-as-int, NaN, missing/extra keys, wrong milestones)
    for bad_cfg_map in (
        {"step_size": True, "gamma": 0.5},
        {"step_size": 2, "gamma": float("nan")},
        {"step_size": 2},
        {"step_size": 2, "gamma": 0.5, "extra": 1},
    ):
        bad = dict(valid_state)
        bad["config"] = bad_cfg_map
        _assert_rejected(bad)

    m_opt = SGD([UVMParameter(torch.tensor([1.0]))], lr=0.1)
    m_sched = MultiStepLR(m_opt, milestones=[2, 4], gamma=0.1)
    m_state = m_sched.state_dict()
    for bad_ms in ([4, 2], [2], [True, 4], "2,4"):
        bad = dict(m_state)
        bad["config"] = {"milestones": bad_ms, "gamma": 0.1}
        with pytest.raises(UVMCheckpointError):
            MultiStepLR(
                SGD([UVMParameter(torch.tensor([1.0]))], lr=0.1), milestones=[2, 4], gamma=0.1
            ).load_state_dict(bad)

    # 3. Group count & LR/base_lr validation errors
    for field, bad_val in (
        ("base_lrs", [0.2]),
        ("base_lrs", "0.2,0.1"),
        ("base_lrs", [0.2, -0.1]),
        ("base_lrs", [True, 0.1]),
        ("base_lr", 0.999),  # conflicts with base_lrs[0]
        ("last_lrs", [0.1]),
        ("last_lrs", "bad"),
        ("last_lrs", [0.1, float("nan")]),
        ("last_lrs", [0.1, True]),
        ("last_lrs", [0.1, 0.999]),  # conflicts with computed LRs
        ("last_lr", None),
        ("last_lr", -0.05),
        ("last_lr", True),
        ("last_lr", 0.999),  # conflicts with computed LR
    ):
        bad = dict(valid_state)
        bad[field] = bad_val
        _assert_rejected(bad)

    # 4. Backward compatibility: legacy v0.2 scheduler state without base_lrs or last_lrs
    legacy_v2_state = {
        "scheduler_type": "StepLR",
        "base_lr": 0.2,
        "last_epoch": 2,
        "last_lr": 0.1,
        "config": {"step_size": 2, "gamma": 0.5},
    }
    leg_opt = SGD([UVMParameter(torch.tensor([1.0]))], lr=0.9)
    leg_sched = StepLR(leg_opt, step_size=2, gamma=0.5)
    leg_sched.load_state_dict(legacy_v2_state)
    assert leg_sched.base_lrs == pytest.approx([0.2])
    assert leg_opt.get_lr() == pytest.approx(0.1)
    assert leg_opt.defaults["lr"] == pytest.approx(0.9)
