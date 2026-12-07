"""Learning-rate schedulers for UVM optimizers.

Purpose & Stepping Semantics:
    Adjust per-group ``Optimizer`` learning rates deterministically across epochs or
    optimizer updates without relying on ``torch.optim.lr_scheduler``.

    - **Stepping Contract:** ``Trainer.fit()`` steps an attached scheduler once per
      epoch by default (at epoch end, after epoch metrics are recorded) or once per
      optimizer update step when ``scheduler_step_on="batch"``. Manual training loops
      call ``scheduler.step()`` explicitly at the matching boundary.
    - When ``last_epoch == -1`` at construction, the scheduler sets the epoch-0
      learning rate(s) (``last_epoch = 0``), and the first call to ``step()`` advances to
      ``last_epoch = 1``.

Public Interfaces:
    ``LRScheduler``, ``StepLR``, ``MultiStepLR``, ``ExponentialLR``,
    ``CosineAnnealingLR``, ``LinearLR``, ``WarmupLRScheduler``.

Dependencies:
    ``math``, ``collections.abc``, ``typing``, ``uvm.core.exceptions``,
    ``uvm.training.optimizers``.

Error Conditions:
    Raises ``UVMConfigError`` on invalid scheduler hyperparameters or non-Optimizer
    inputs, and ``UVMCheckpointError`` on corrupt or mismatched ``state_dict`` payloads.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from uvm.core.exceptions import UVMCheckpointError, UVMConfigError
from uvm.training.optimizers import Optimizer

WARMUP_AFTER_STRATEGIES: tuple[str, ...] = (
    "constant",
    "cosine",
    "step",
    "multistep",
    "exponential",
    "linear",
)


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UVMConfigError(f"{name} must be a positive int, got {value!r}.")
    return value


def _validate_non_negative_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UVMConfigError(f"{name} must be a finite float, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise UVMConfigError(f"{name} must be finite and >= 0, got {value!r}.")
    return fval


def _parse_lr_sequence(raw_val: Any, *, field: str, expected_len: int) -> list[float]:
    if not isinstance(raw_val, Sequence) or isinstance(raw_val, (str, bytes)):
        raise UVMCheckpointError(f"Scheduler state_dict {field!r} must be a sequence.")
    if len(raw_val) != expected_len:
        raise UVMCheckpointError(
            f"Scheduler {field} group count mismatch: expected {expected_len}, "
            f"got {len(raw_val)}."
        )
    parsed: list[float] = []
    for idx, val in enumerate(raw_val):
        try:
            parsed.append(_validate_non_negative_float(val, f"{field}[{idx}]"))
        except UVMConfigError as exc:
            raise UVMCheckpointError(
                f"Invalid scheduler {field}[{idx}] in state_dict: {val!r}."
            ) from exc
    return parsed


def _config_values_match(saved_val: Any, expected_val: Any) -> bool:
    if expected_val is None:
        return saved_val is None
    if isinstance(expected_val, bool):
        return isinstance(saved_val, bool) and saved_val is expected_val
    if isinstance(expected_val, int):
        return not isinstance(saved_val, bool) and isinstance(saved_val, int) and (
            saved_val == expected_val
        )
    if isinstance(expected_val, float):
        if isinstance(saved_val, bool) or not isinstance(saved_val, (int, float)):
            return False
        fval = float(saved_val)
        return math.isfinite(fval) and math.isclose(
            fval, expected_val, rel_tol=1e-9, abs_tol=1e-12
        )
    if isinstance(expected_val, str):
        return isinstance(saved_val, str) and saved_val == expected_val
    if isinstance(expected_val, (list, tuple)):
        if (
            not isinstance(saved_val, Sequence)
            or isinstance(saved_val, (str, bytes))
            or len(saved_val) != len(expected_val)
        ):
            return False
        return all(
            _config_values_match(sv, ev)
            for sv, ev in zip(saved_val, expected_val, strict=True)
        )
    return type(saved_val) is type(expected_val) and bool(saved_val == expected_val)


class LRScheduler:
    """Base class for deterministic UVM learning-rate schedulers with param-group support."""

    def __init__(self, optimizer: Optimizer, last_epoch: int = -1) -> None:
        if not isinstance(optimizer, Optimizer):
            raise UVMConfigError(
                f"Scheduler requires a UVM Optimizer, got {type(optimizer).__name__}."
            )
        if isinstance(last_epoch, bool) or not isinstance(last_epoch, int) or last_epoch < -1:
            raise UVMConfigError(
                f"last_epoch must be an int >= -1, got {last_epoch!r}."
            )

        self.optimizer: Optimizer = optimizer
        base_lrs = [
            _validate_non_negative_float(lr_val, f"optimizer.param_groups[{idx}]['lr']")
            for idx, lr_val in enumerate(optimizer.get_lrs())
        ]
        for base_lr_val in base_lrs:
            self._validate_base_lr(base_lr_val)

        self.base_lrs: list[float] = base_lrs
        self.base_lr: float = base_lrs[0]
        self.last_epoch: int = 0 if last_epoch == -1 else last_epoch
        self._last_lrs: list[float] = self.compute_lrs(self.last_epoch)
        self._last_lr: float = self._last_lrs[0]
        self.optimizer.set_lrs(self._last_lrs)

    def _validate_base_lr(self, base_lr: float) -> None:
        """Validate ``base_lr`` against scheduler constraints before mutating optimizer."""

    def _compute_group_lr(self, base_lr: float, epoch: int) -> float:
        """Compute the learning rate for one group given its ``base_lr`` and ``epoch``."""
        primary_lr = float(self.compute_lr(epoch))
        if self.base_lr > 0.0:
            return base_lr * (primary_lr / self.base_lr)
        return primary_lr

    def compute_lr(self, epoch: int) -> float:
        """Compute the primary group learning rate for non-negative step ``epoch``."""
        raise NotImplementedError(f"{type(self).__name__} must implement compute_lr().")

    def compute_lrs(self, epoch: int) -> list[float]:
        """Compute per-group learning rates for non-negative step index ``epoch``."""
        return [
            _validate_non_negative_float(
                self._compute_group_lr(group_base_lr, epoch),
                f"computed_lrs[{idx}]",
            )
            for idx, group_base_lr in enumerate(self.base_lrs)
        ]

    def get_last_lr(self) -> float:
        """Return the most recently computed learning rate for parameter group 0."""
        return float(self._last_lr)

    def get_last_lrs(self) -> list[float]:
        """Return the most recently computed learning rates across all parameter groups."""
        return list(self._last_lrs)

    def step(self, epoch: int | None = None) -> float:
        """Advance scheduler by one step (or to explicit ``epoch``) and update optimizer LRs."""
        if epoch is not None:
            if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
                raise UVMConfigError(f"epoch must be a non-negative int, got {epoch!r}.")
            self.last_epoch = epoch
        else:
            self.last_epoch += 1

        new_lrs = self.compute_lrs(self.last_epoch)
        self._last_lrs = new_lrs
        self._last_lr = new_lrs[0]
        self.optimizer.set_lrs(self._last_lrs)
        return self._last_lr

    def _config_state(self) -> dict[str, Any]:
        return {}

    def state_dict(self) -> dict[str, Any]:
        """Return a serializable scheduler state dictionary for checkpointing."""
        return {
            "scheduler_type": type(self).__name__,
            "base_lr": self.base_lr,
            "base_lrs": list(self.base_lrs),
            "last_epoch": self.last_epoch,
            "last_lr": self._last_lr,
            "last_lrs": list(self._last_lrs),
            "config": self._config_state(),
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Restore scheduler state and synchronize per-group optimizer learning rates."""
        if not isinstance(state_dict, Mapping):
            raise UVMCheckpointError(
                f"Scheduler state_dict must be a Mapping, got {type(state_dict).__name__}."
            )
        if state_dict.get("scheduler_type") != type(self).__name__:
            raise UVMCheckpointError(
                f"Scheduler type mismatch: expected {type(self).__name__!r}, "
                f"got {state_dict.get('scheduler_type')!r}."
            )
        raw_last_epoch = state_dict.get("last_epoch")
        if (
            isinstance(raw_last_epoch, bool)
            or not isinstance(raw_last_epoch, int)
            or raw_last_epoch < 0
        ):
            raise UVMCheckpointError(
                f"Invalid scheduler 'last_epoch' in state_dict: {raw_last_epoch!r}."
            )

        single_base: float | None = None
        if "base_lr" in state_dict:
            raw_base_lr = state_dict["base_lr"]
            try:
                single_base = _validate_non_negative_float(raw_base_lr, "base_lr")
            except UVMConfigError as exc:
                raise UVMCheckpointError(
                    f"Invalid scheduler 'base_lr' in state_dict: {raw_base_lr!r}."
                ) from exc

        if "base_lrs" in state_dict:
            parsed_base_lrs = _parse_lr_sequence(
                state_dict["base_lrs"], field="base_lrs", expected_len=len(self.base_lrs)
            )
            if single_base is not None and not math.isclose(
                single_base, parsed_base_lrs[0], rel_tol=1e-9, abs_tol=1e-12
            ):
                raise UVMCheckpointError(
                    f"Scheduler state_dict 'base_lr' ({single_base}) conflicts with "
                    f"'base_lrs[0]' ({parsed_base_lrs[0]})."
                )
        elif single_base is not None:
            parsed_base_lrs = [single_base for _ in self.base_lrs]
        else:
            raise UVMCheckpointError("Scheduler state_dict missing 'base_lr' / 'base_lrs'.")

        expected_cfg = self._config_state()
        if "config" not in state_dict:
            raise UVMCheckpointError("Scheduler state_dict missing required 'config' mapping.")
        saved_cfg = state_dict["config"]
        if not isinstance(saved_cfg, Mapping):
            raise UVMCheckpointError(
                f"Scheduler state_dict 'config' must be a Mapping, got {type(saved_cfg).__name__}."
            )
        if set(saved_cfg.keys()) != set(expected_cfg.keys()):
            raise UVMCheckpointError(
                f"Scheduler config mismatch: expected {expected_cfg}, got {dict(saved_cfg)}."
            )
        for cfg_key, exp_val in expected_cfg.items():
            if not _config_values_match(saved_cfg[cfg_key], exp_val):
                raise UVMCheckpointError(
                    f"Scheduler config mismatch for {cfg_key!r}: "
                    f"expected {exp_val!r}, got {saved_cfg[cfg_key]!r}."
                )

        try:
            for base_val in parsed_base_lrs:
                self._validate_base_lr(base_val)
        except UVMConfigError as exc:
            raise UVMCheckpointError(
                f"Incompatible scheduler base_lr in state_dict: {exc}"
            ) from exc

        prev_base_lrs, prev_base_lr = self.base_lrs, self.base_lr
        self.base_lrs = parsed_base_lrs
        self.base_lr = parsed_base_lrs[0]
        try:
            computed_lrs = self.compute_lrs(raw_last_epoch)
        except Exception as exc:
            self.base_lrs, self.base_lr = prev_base_lrs, prev_base_lr
            raise UVMCheckpointError(
                f"Failed to compute scheduler LRs for restored state: {exc}"
            ) from exc
        finally:
            # Defer final commit until last_lr / last_lrs validations succeed too.
            saved_new_lrs, saved_new_lr = self.base_lrs, self.base_lr
            self.base_lrs, self.base_lr = prev_base_lrs, prev_base_lr

        if "last_lrs" in state_dict:
            parsed_last_lrs = _parse_lr_sequence(
                state_dict["last_lrs"], field="last_lrs", expected_len=len(self.base_lrs)
            )
            for idx, (last_val, comp_val) in enumerate(
                zip(parsed_last_lrs, computed_lrs, strict=True)
            ):
                if not math.isclose(last_val, comp_val, rel_tol=1e-9, abs_tol=1e-12):
                    raise UVMCheckpointError(
                        f"Scheduler state_dict last_lrs[{idx}] ({last_val}) conflicts with "
                        f"computed LR ({comp_val})."
                    )

        if "last_lr" in state_dict:
            raw_last_lr = state_dict["last_lr"]
            try:
                saved_last_lr = _validate_non_negative_float(raw_last_lr, "last_lr")
            except UVMConfigError as exc:
                raise UVMCheckpointError(
                    f"Invalid scheduler 'last_lr' in state_dict: {raw_last_lr!r}."
                ) from exc
            if not math.isclose(saved_last_lr, computed_lrs[0], rel_tol=1e-9, abs_tol=1e-12):
                raise UVMCheckpointError(
                    f"Scheduler state_dict 'last_lr' ({saved_last_lr}) conflicts with "
                    f"computed LR ({computed_lrs[0]})."
                )

        self.base_lrs = saved_new_lrs
        self.base_lr = saved_new_lr
        self.last_epoch = raw_last_epoch
        self._last_lrs = computed_lrs
        self._last_lr = self._last_lrs[0]
        self.optimizer.set_lrs(self._last_lrs)


class StepLR(LRScheduler):
    """Decay learning rate by ``gamma`` every ``step_size`` steps."""

    def __init__(
        self,
        optimizer: Optimizer,
        step_size: int,
        gamma: float = 0.1,
        last_epoch: int = -1,
    ) -> None:
        self.step_size = _validate_positive_int(step_size, "step_size")
        self.gamma = _validate_non_negative_float(gamma, "gamma")
        super().__init__(optimizer, last_epoch=last_epoch)

    def _compute_group_lr(self, base_lr: float, epoch: int) -> float:
        return base_lr * (self.gamma ** (epoch // self.step_size))

    def compute_lr(self, epoch: int) -> float:
        return self._compute_group_lr(self.base_lr, epoch)

    def _config_state(self) -> dict[str, Any]:
        return {"step_size": self.step_size, "gamma": self.gamma}


class MultiStepLR(LRScheduler):
    """Decay learning rate by ``gamma`` once step index reaches each milestone."""

    def __init__(
        self,
        optimizer: Optimizer,
        milestones: Iterable[int],
        gamma: float = 0.1,
        last_epoch: int = -1,
    ) -> None:
        if isinstance(milestones, (str, bytes)):
            raise UVMConfigError("milestones must be an iterable of positive integers.")
        milestone_list: list[int] = []
        for idx, item in enumerate(milestones):
            milestone_list.append(_validate_positive_int(item, f"milestones[{idx}]"))
        if not milestone_list:
            raise UVMConfigError("milestones cannot be empty.")
        if len(set(milestone_list)) != len(milestone_list):
            raise UVMConfigError(f"milestones must not contain duplicates: {milestone_list}.")
        if milestone_list != sorted(milestone_list):
            raise UVMConfigError(
                f"milestones must be strictly increasing, got {milestone_list}."
            )

        self.milestones: tuple[int, ...] = tuple(milestone_list)
        self.gamma = _validate_non_negative_float(gamma, "gamma")
        super().__init__(optimizer, last_epoch=last_epoch)

    def _compute_group_lr(self, base_lr: float, epoch: int) -> float:
        decays = sum(1 for milestone in self.milestones if milestone <= epoch)
        return base_lr * (self.gamma ** decays)

    def compute_lr(self, epoch: int) -> float:
        return self._compute_group_lr(self.base_lr, epoch)

    def _config_state(self) -> dict[str, Any]:
        return {"milestones": list(self.milestones), "gamma": self.gamma}


class ExponentialLR(LRScheduler):
    """Decay learning rate exponentially by ``gamma**epoch`` each step."""

    def __init__(
        self,
        optimizer: Optimizer,
        gamma: float,
        last_epoch: int = -1,
    ) -> None:
        gamma_val = _validate_non_negative_float(gamma, "gamma")
        if gamma_val <= 0.0:
            raise UVMConfigError(f"ExponentialLR requires gamma > 0, got {gamma!r}.")
        self.gamma = gamma_val
        super().__init__(optimizer, last_epoch=last_epoch)

    def _compute_group_lr(self, base_lr: float, epoch: int) -> float:
        return base_lr * (self.gamma ** epoch)

    def compute_lr(self, epoch: int) -> float:
        return self._compute_group_lr(self.base_lr, epoch)

    def _config_state(self) -> dict[str, Any]:
        return {"gamma": self.gamma}


class CosineAnnealingLR(LRScheduler):
    """Cosine annealing schedule smoothly decaying from ``base_lr`` down to ``eta_min``."""

    def __init__(
        self,
        optimizer: Optimizer,
        T_max: int,
        eta_min: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        self.T_max = _validate_positive_int(T_max, "T_max")
        self.eta_min = _validate_non_negative_float(eta_min, "eta_min")
        super().__init__(optimizer, last_epoch=last_epoch)

    def _validate_base_lr(self, base_lr: float) -> None:
        if self.eta_min > base_lr:
            raise UVMConfigError(
                f"eta_min ({self.eta_min}) cannot exceed optimizer base_lr ({base_lr})."
            )

    def _compute_group_lr(self, base_lr: float, epoch: int) -> float:
        progress = min(max(epoch, 0), self.T_max) / float(self.T_max)
        return self.eta_min + 0.5 * (base_lr - self.eta_min) * (
            1.0 + math.cos(math.pi * progress)
        )

    def compute_lr(self, epoch: int) -> float:
        return self._compute_group_lr(self.base_lr, epoch)

    def _config_state(self) -> dict[str, Any]:
        return {"T_max": self.T_max, "eta_min": self.eta_min}


class LinearLR(LRScheduler):
    """Linearly interpolate LR multiplier from ``start_factor`` to ``end_factor``."""

    def __init__(
        self,
        optimizer: Optimizer,
        start_factor: float = 1.0 / 3.0,
        end_factor: float = 1.0,
        total_iters: int = 5,
        last_epoch: int = -1,
    ) -> None:
        self.start_factor = _validate_non_negative_float(start_factor, "start_factor")
        self.end_factor = _validate_non_negative_float(end_factor, "end_factor")
        self.total_iters = _validate_positive_int(total_iters, "total_iters")
        super().__init__(optimizer, last_epoch=last_epoch)

    def _compute_group_lr(self, base_lr: float, epoch: int) -> float:
        if epoch >= self.total_iters:
            factor = self.end_factor
        else:
            alpha = float(epoch) / float(self.total_iters)
            factor = self.start_factor + (self.end_factor - self.start_factor) * alpha
        return base_lr * factor

    def compute_lr(self, epoch: int) -> float:
        return self._compute_group_lr(self.base_lr, epoch)

    def _config_state(self) -> dict[str, Any]:
        return {
            "start_factor": self.start_factor,
            "end_factor": self.end_factor,
            "total_iters": self.total_iters,
        }


class WarmupLRScheduler(LRScheduler):
    """Unified linear warmup followed by a post-warmup decay schedule without LR mutation.

    Because the schedule is computed analytically from untouched ``base_lrs`` captured
    once during ``super().__init__``, it never chains a second scheduler initializer that
    could overwrite the optimizer's true base learning rate(s).

    Formulas for group base rate ``b`` and peak rate ``p = b * end_factor``:
        - Warmup (``0 <= t < warmup_steps``):
          ``lr = b * (start_factor + (end_factor - start_factor) * (t / warmup_steps))``
        - Post-warmup (``t >= warmup_steps``, ``t' = t - warmup_steps``):
          * ``"constant"``: ``p``
          * ``"cosine"``: ``eta_min + 0.5 * (p - eta_min) * (1 + cos(pi * clip(t'/T_d, 0, 1)))``
            with ``T_d = total_steps - warmup_steps``
          * ``"step"``: ``p * gamma ** (t' // step_size)``
          * ``"multistep"``: ``p * gamma ** count(m <= t' for m in milestones)``
          * ``"exponential"``: ``p * (gamma ** t')``
          * ``"linear"``: linear interpolation of multiplier from ``end_factor`` toward
            ``after_end_factor`` over ``after_total_iters`` steps
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        *,
        after_scheduler: str = "cosine",
        total_steps: int | None = None,
        start_factor: float = 0.01,
        end_factor: float = 1.0,
        eta_min: float = 0.0,
        step_size: int | None = None,
        milestones: Iterable[int] | None = None,
        gamma: float = 0.1,
        after_total_iters: int | None = None,
        after_end_factor: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        self.warmup_steps = _validate_positive_int(warmup_steps, "warmup_steps")
        if not isinstance(after_scheduler, str) or not after_scheduler.strip():
            raise UVMConfigError(
                f"after_scheduler must be a non-empty strategy name, got {after_scheduler!r}."
            )
        strategy = after_scheduler.strip().lower()
        if strategy not in WARMUP_AFTER_STRATEGIES:
            raise UVMConfigError(
                f"Unsupported after_scheduler {after_scheduler!r}; "
                f"expected one of {WARMUP_AFTER_STRATEGIES}."
            )
        self.after_scheduler = strategy
        self.start_factor = _validate_non_negative_float(start_factor, "start_factor")
        self.end_factor = _validate_non_negative_float(end_factor, "end_factor")
        self.eta_min = _validate_non_negative_float(eta_min, "eta_min")
        self.gamma = _validate_non_negative_float(gamma, "gamma")
        self.after_end_factor = _validate_non_negative_float(
            after_end_factor, "after_end_factor"
        )

        self.total_steps: int | None = None
        self.step_size: int | None = None
        self.milestones: tuple[int, ...] = ()
        self.after_total_iters: int | None = None

        if strategy == "cosine":
            if total_steps is None:
                raise UVMConfigError(
                    "WarmupLRScheduler(after_scheduler='cosine') requires total_steps."
                )
            tot = _validate_positive_int(total_steps, "total_steps")
            if tot <= self.warmup_steps:
                raise UVMConfigError(
                    f"total_steps ({tot}) must be strictly greater than "
                    f"warmup_steps ({self.warmup_steps}) for cosine decay."
                )
            self.total_steps = tot
        elif strategy == "step":
            if step_size is None:
                raise UVMConfigError(
                    "WarmupLRScheduler(after_scheduler='step') requires step_size."
                )
            self.step_size = _validate_positive_int(step_size, "step_size")
        elif strategy == "multistep":
            if milestones is None or isinstance(milestones, (str, bytes)):
                raise UVMConfigError(
                    "WarmupLRScheduler(after_scheduler='multistep') requires milestones."
                )
            ms_list = [
                _validate_positive_int(item, f"milestones[{idx}]")
                for idx, item in enumerate(milestones)
            ]
            if not ms_list or len(set(ms_list)) != len(ms_list) or ms_list != sorted(ms_list):
                raise UVMConfigError(
                    f"milestones must be non-empty, unique, and strictly increasing: {ms_list}."
                )
            self.milestones = tuple(ms_list)
        elif strategy == "exponential":
            if self.gamma <= 0.0:
                raise UVMConfigError(
                    "WarmupLRScheduler(after_scheduler='exponential') requires gamma > 0, "
                    f"got {gamma!r}."
                )
        elif strategy == "linear":
            if after_total_iters is None:
                raise UVMConfigError(
                    "WarmupLRScheduler(after_scheduler='linear') requires after_total_iters."
                )
            self.after_total_iters = _validate_positive_int(
                after_total_iters, "after_total_iters"
            )

        super().__init__(optimizer, last_epoch=last_epoch)

    def _validate_base_lr(self, base_lr: float) -> None:
        if self.after_scheduler == "cosine" and self.eta_min > (base_lr * self.end_factor):
            raise UVMConfigError(
                f"eta_min ({self.eta_min}) cannot exceed post-warmup peak LR "
                f"({base_lr * self.end_factor})."
            )

    def _compute_group_lr(self, base_lr: float, epoch: int) -> float:
        if epoch < self.warmup_steps:
            alpha = float(epoch) / float(self.warmup_steps)
            factor = self.start_factor + (self.end_factor - self.start_factor) * alpha
            return base_lr * factor

        t_after = epoch - self.warmup_steps
        peak_lr = base_lr * self.end_factor

        if self.after_scheduler == "constant":
            return peak_lr
        if self.after_scheduler == "cosine":
            assert self.total_steps is not None
            decay_span = float(self.total_steps - self.warmup_steps)
            progress = min(max(float(t_after) / decay_span, 0.0), 1.0)
            return self.eta_min + 0.5 * (peak_lr - self.eta_min) * (
                1.0 + math.cos(math.pi * progress)
            )
        if self.after_scheduler == "step":
            assert self.step_size is not None
            return peak_lr * (self.gamma ** (t_after // self.step_size))
        if self.after_scheduler == "multistep":
            decays = sum(1 for m in self.milestones if m <= t_after)
            return peak_lr * (self.gamma ** decays)
        if self.after_scheduler == "exponential":
            return peak_lr * (self.gamma ** t_after)

        # strategy == "linear"
        assert self.after_total_iters is not None
        if t_after >= self.after_total_iters:
            return base_lr * self.after_end_factor
        progress = float(t_after) / float(self.after_total_iters)
        factor = self.end_factor + (self.after_end_factor - self.end_factor) * progress
        return base_lr * factor

    def compute_lr(self, epoch: int) -> float:
        return self._compute_group_lr(self.base_lr, epoch)

    def _config_state(self) -> dict[str, Any]:
        return {
            "warmup_steps": self.warmup_steps,
            "after_scheduler": self.after_scheduler,
            "total_steps": self.total_steps,
            "start_factor": self.start_factor,
            "end_factor": self.end_factor,
            "eta_min": self.eta_min,
            "step_size": self.step_size,
            "milestones": list(self.milestones),
            "gamma": self.gamma,
            "after_total_iters": self.after_total_iters,
            "after_end_factor": self.after_end_factor,
        }
