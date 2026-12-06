"""Unit tests for Core v0.2 LR schedulers and gradient clipping utilities."""

from __future__ import annotations

import math

import pytest
import torch

from uvm.core import (
    UVMCheckpointError,
    UVMConfigError,
    UVMNumericalError,
    UVMParameter,
)
from uvm.training import (
    SGD,
    Adam,
    CosineAnnealingLR,
    ExponentialLR,
    LinearLR,
    MultiStepLR,
    StepLR,
    clip_grad_norm_,
    clip_grad_value_,
)


def _make_opt(lr: float = 0.1) -> SGD:
    p = UVMParameter(torch.tensor([1.0, -2.0], dtype=torch.float32))
    return SGD([p], lr=lr)


@pytest.mark.unit
def test_step_and_multistep_and_exponential_lr_schedules() -> None:
    opt_step = _make_opt(lr=0.1)
    step_sched = StepLR(opt_step, step_size=2, gamma=0.5)
    assert opt_step.get_lr() == pytest.approx(0.1)
    assert step_sched.step() == pytest.approx(0.1)  # epoch 1
    assert step_sched.step() == pytest.approx(0.05)  # epoch 2
    assert step_sched.step() == pytest.approx(0.05)  # epoch 3
    assert step_sched.step() == pytest.approx(0.025)  # epoch 4
    assert opt_step.get_lr() == pytest.approx(0.025)

    opt_multi = _make_opt(lr=0.2)
    multi_sched = MultiStepLR(opt_multi, milestones=[2, 4], gamma=0.1)
    lrs_multi = [multi_sched.get_last_lr()] + [multi_sched.step() for _ in range(5)]
    expected_multi = [0.2, 0.2, 0.02, 0.02, 0.002, 0.002]
    assert lrs_multi == pytest.approx(expected_multi)

    opt_exp = _make_opt(lr=0.4)
    exp_sched = ExponentialLR(opt_exp, gamma=0.5)
    lrs_exp = [exp_sched.get_last_lr()] + [exp_sched.step() for _ in range(3)]
    assert lrs_exp == pytest.approx([0.4, 0.2, 0.1, 0.05])


@pytest.mark.unit
def test_cosine_annealing_and_linear_lr_schedules_and_boundaries() -> None:
    opt_cos = _make_opt(lr=1.0)
    cos_sched = CosineAnnealingLR(opt_cos, T_max=4, eta_min=0.2)
    assert cos_sched.get_last_lr() == pytest.approx(1.0)  # t=0
    assert cos_sched.step() == pytest.approx(0.2 + 0.5 * 0.8 * (1.0 + math.cos(math.pi / 4.0)))
    assert cos_sched.step() == pytest.approx(0.6)  # t=2 == T_max/2 midpoint
    assert cos_sched.step() == pytest.approx(
        0.2 + 0.5 * 0.8 * (1.0 + math.cos(3.0 * math.pi / 4.0))
    )
    assert cos_sched.step() == pytest.approx(0.2)  # t=4 == T_max boundary
    assert cos_sched.step() == pytest.approx(0.2)  # t=5 clamped cleanly at eta_min

    # LinearLR warmup then constant
    opt_lin = _make_opt(lr=0.1)
    lin_sched = LinearLR(opt_lin, start_factor=0.2, end_factor=1.0, total_iters=4)
    assert lin_sched.get_last_lr() == pytest.approx(0.02)
    lrs_lin = [lin_sched.step() for _ in range(5)]
    assert lrs_lin == pytest.approx([0.04, 0.06, 0.08, 0.10, 0.10])


@pytest.mark.unit
def test_scheduler_state_save_load_and_resume_consistency() -> None:
    opt1 = _make_opt(lr=0.2)
    sched1 = CosineAnnealingLR(opt1, T_max=6, eta_min=0.02)
    for _ in range(3):
        sched1.step()
    saved_state = sched1.state_dict()
    remaining_expected = [sched1.step() for _ in range(3)]

    opt2 = _make_opt(lr=0.999)  # intentionally different initial lr
    sched2 = CosineAnnealingLR(opt2, T_max=6, eta_min=0.02)
    sched2.load_state_dict(saved_state)
    assert opt2.get_lr() == pytest.approx(saved_state["last_lr"])
    remaining_resumed = [sched2.step() for _ in range(3)]
    assert remaining_resumed == pytest.approx(remaining_expected)

    # Corrupt / mismatched state rejection
    with pytest.raises(UVMCheckpointError):
        StepLR(_make_opt(), step_size=2).load_state_dict(saved_state)
    with pytest.raises(UVMCheckpointError):
        CosineAnnealingLR(_make_opt(0.2), T_max=10, eta_min=0.02).load_state_dict(saved_state)


@pytest.mark.unit
def test_scheduler_invalid_configs() -> None:
    opt = _make_opt(lr=0.1)
    with pytest.raises(UVMConfigError):
        StepLR("not_an_optimizer", step_size=2)  # type: ignore[arg-type]
    with pytest.raises(UVMConfigError):
        StepLR(opt, step_size=0)
    with pytest.raises(UVMConfigError):
        StepLR(opt, step_size=2, gamma=-0.1)
    with pytest.raises(UVMConfigError):
        MultiStepLR(opt, milestones=[])
    with pytest.raises(UVMConfigError):
        MultiStepLR(opt, milestones=[4, 2])
    with pytest.raises(UVMConfigError):
        MultiStepLR(opt, milestones=[2, 2])
    with pytest.raises(UVMConfigError):
        ExponentialLR(opt, gamma=0.0)
    with pytest.raises(UVMConfigError):
        CosineAnnealingLR(opt, T_max=5, eta_min=0.5)  # eta_min > base_lr
    with pytest.raises(UVMConfigError):
        LinearLR(opt, total_iters=0)


@pytest.mark.unit
def test_clip_grad_norm_math_missing_zero_and_nonfinite(device: torch.device) -> None:
    p1 = UVMParameter(torch.zeros(2, device=device))
    p2 = UVMParameter(torch.zeros(2, device=device))
    p_missing = UVMParameter(torch.zeros(2, device=device))
    p_frozen = UVMParameter(torch.zeros(2, device=device), requires_grad=False)

    # Hand-computed 3-4-5 triangle across parameters: ||g||_2 = sqrt(3^2 + 4^2) = 5.0
    p1.grad = torch.tensor([3.0, 0.0], device=device)
    p2.grad = torch.tensor([0.0, -4.0], device=device)

    stats = clip_grad_norm_([p1, p2, p_missing, p_frozen], max_norm=2.5, norm_type=2.0)
    assert stats.total_norm == pytest.approx(5.0)
    assert stats.clipped_norm == pytest.approx(2.5)
    assert stats.clip_coef == pytest.approx(0.5)
    assert stats.clipped is True
    assert stats.num_parameters_with_grad == 2
    assert stats.num_parameters_skipped == 2
    assert torch.allclose(p1.grad, torch.tensor([1.5, 0.0], device=device))
    assert torch.allclose(p2.grad, torch.tensor([0.0, -2.0], device=device))

    # When already under max_norm, no modification
    stats_noop = clip_grad_norm_([p1, p2], max_norm=3.0)
    assert stats_noop.clipped is False
    assert stats_noop.clip_coef == pytest.approx(1.0)
    assert torch.allclose(p1.grad, torch.tensor([1.5, 0.0], device=device))

    # Inf norm check
    p1.grad = torch.tensor([1.0, -4.0], device=device)
    inf_stats = clip_grad_norm_([p1], max_norm=2.0, norm_type=float("inf"))
    assert inf_stats.total_norm == pytest.approx(4.0)
    assert torch.allclose(p1.grad, torch.tensor([0.5, -2.0], device=device))

    # Zero gradients & all missing
    p1.grad = torch.zeros(2, device=device)
    zero_stats = clip_grad_norm_([p1], max_norm=1.0)
    assert zero_stats.total_norm == 0.0
    assert zero_stats.clipped is False
    empty_stats = clip_grad_norm_([p_missing], max_norm=1.0)
    assert empty_stats.num_parameters_with_grad == 0

    # Non-finite gradient must fail loudly WITHOUT modifying earlier valid gradients
    p1.grad = torch.tensor([10.0, 0.0], device=device)
    p2.grad = torch.tensor([float("nan"), 1.0], device=device)
    with pytest.raises(UVMNumericalError):
        clip_grad_norm_([p1, p2], max_norm=1.0, error_if_nonfinite=True)
    assert torch.allclose(p1.grad, torch.tensor([10.0, 0.0], device=device))

    nonfinite_stats = clip_grad_norm_([p1, p2], max_norm=1.0, error_if_nonfinite=False)
    assert nonfinite_stats.has_nonfinite is True
    assert nonfinite_stats.clipped is False


@pytest.mark.unit
def test_clip_grad_value_and_optimizer_compatibility(device: torch.device) -> None:
    p1 = UVMParameter(torch.tensor([1.0, 2.0, 3.0], device=device))
    p2 = UVMParameter(torch.tensor([-1.0], device=device))
    p_none = UVMParameter(torch.tensor([0.0], device=device))

    p1.grad = torch.tensor([-5.0, 0.25, 3.0], device=device)
    p2.grad = torch.tensor([1.5], device=device)

    stats = clip_grad_value_([p1, p2, p_none], clip_value=1.0)
    assert stats.max_abs_before == pytest.approx(5.0)
    assert stats.max_abs_after == pytest.approx(1.0)
    assert stats.num_clipped_elements == 3
    assert stats.total_elements == 4
    assert stats.clipped is True
    assert stats.num_parameters_with_grad == 2
    assert stats.num_parameters_skipped == 1
    assert torch.allclose(p1.grad, torch.tensor([-1.0, 0.25, 1.0], device=device))
    assert torch.allclose(p2.grad, torch.tensor([1.0], device=device))

    # Optimizer works seamlessly after gradient clipping
    opt = Adam([p1, p2], lr=0.1)
    opt.step()
    assert torch.all(torch.isfinite(p1.data))

    # Invalid thresholds & non-finite check
    with pytest.raises(UVMConfigError):
        clip_grad_norm_([p1], max_norm=-1.0)
    with pytest.raises(UVMConfigError):
        clip_grad_norm_([p1], max_norm=1.0, norm_type=0.0)
    with pytest.raises(UVMConfigError):
        clip_grad_value_([p1], clip_value=-0.5)
    p1.grad = torch.tensor([float("inf"), 0.0, 0.0], device=device)
    with pytest.raises(UVMNumericalError):
        clip_grad_value_([p1], clip_value=1.0)


@pytest.mark.unit
def test_cosine_annealing_invalid_eta_min_does_not_mutate_optimizer_and_corrupt_opt_lr() -> None:
    opt = _make_opt(lr=0.1)
    # Invalid eta_min > base_lr with non-default last_epoch must NOT mutate optimizer LR
    with pytest.raises(UVMConfigError):
        CosineAnnealingLR(opt, T_max=5, eta_min=0.5, last_epoch=2)
    assert opt.get_lr() == pytest.approx(0.1)
    assert opt.defaults["lr"] == pytest.approx(0.1)

    # Valid last_epoch >= 1 preserves original base_lr validation and sets decayed LR cleanly
    sched = CosineAnnealingLR(opt, T_max=4, eta_min=0.05, last_epoch=2)
    assert sched.base_lr == pytest.approx(0.1)
    assert opt.get_lr() == pytest.approx(0.075)

    # Restoring checkpoint state when optimizer's LR was decayed below eta_min
    saved = sched.state_dict()
    opt.set_lr(0.01)
    restored_sched = CosineAnnealingLR(_make_opt(lr=0.1), T_max=4, eta_min=0.05)
    restored_sched.load_state_dict(saved)
    assert restored_sched.base_lr == pytest.approx(0.1)
    assert restored_sched.optimizer.get_lr() == pytest.approx(0.075)

    # Invalid checkpoint scheduler base_lr < eta_min must raise UVMCheckpointError without mutation
    bad_sched_state = dict(saved)
    bad_sched_state["base_lr"] = 0.01
    target_opt = _make_opt(lr=0.1)
    clean_sched = CosineAnnealingLR(target_opt, T_max=4, eta_min=0.05)
    with pytest.raises(UVMCheckpointError):
        clean_sched.load_state_dict(bad_sched_state)
    assert target_opt.get_lr() == pytest.approx(0.1)

    # Optimizer.load_state_dict rejects negative, non-numeric, bool, and NaN LRs cleanly
    valid_opt = _make_opt(lr=0.25)
    valid_opt.params[0].grad = torch.tensor([1.0, 1.0])
    valid_opt.step()
    base_opt_state = valid_opt.state_dict()
    for bad_lr in (-0.1, "bad_lr", True, float("nan"), float("inf")):
        bad_state = dict(base_opt_state)
        bad_state["defaults"] = {"lr": bad_lr}
        test_opt = _make_opt(lr=0.5)
        with pytest.raises(UVMCheckpointError) as exc_info:
            test_opt.load_state_dict(bad_state)
        assert exc_info.value.__cause__ is not None
        assert test_opt.get_lr() == pytest.approx(0.5)
        assert test_opt.state == {}
