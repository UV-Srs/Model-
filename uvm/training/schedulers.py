"""Learning-rate schedulers for UVM optimizers.

Purpose & Stepping Semantics:
    Adjust ``Optimizer`` learning rates deterministically across epochs or optimizer
    updates without relying on ``torch.optim.lr_scheduler``.

    - **Stepping Contract:** ``Trainer.fit()`` steps an attached scheduler once per
      epoch by default (at epoch end, after epoch metrics are recorded) or once per
      optimizer batch update when ``scheduler_step_on="batch"``. Manual training loops
      call ``scheduler.step()`` explicitly at the matching boundary.
    - When ``last_epoch == -1`` at construction, the scheduler sets the epoch-0
      learning rate (``last_epoch = 0``), and the first call to ``step()`` advances to
      ``last_epoch = 1``.

Public Interfaces:
    ``LRScheduler``, ``StepLR``, ``MultiStepLR``, ``ExponentialLR``,
    ``CosineAnnealingLR``, ``LinearLR``.

Dependencies:
    ``math``, ``collections.abc``, ``typing``, ``uvm.core.exceptions``,
    ``uvm.training.optimizers``.

Error Conditions:
    Raises ``UVMConfigError`` on invalid scheduler hyperparameters or non-Optimizer
    inputs, and ``UVMCheckpointError`` on corrupt or mismatched ``state_dict`` payloads.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

from uvm.core.exceptions import UVMCheckpointError, UVMConfigError
from uvm.training.optimizers import Optimizer


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UVMConfigError(f"{name} must be a positive int, got {value!r}.")
    return value


def _validate_non_negative_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UVMConfigError(f"{name} must be a finite float, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise UVMConfigError(f"{name} must be finite and >= 0, got {value!r}.")
    return fval


class LRScheduler:
    """Base class for deterministic UVM learning-rate schedulers."""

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
        base_lr = _validate_non_negative_float(optimizer.get_lr(), "optimizer.lr")
        self._validate_base_lr(base_lr)
        self.base_lr: float = base_lr
        self.last_epoch: int = 0 if last_epoch == -1 else last_epoch
        self._last_lr: float = self.compute_lr(self.last_epoch)
        self.optimizer.set_lr(self._last_lr)

    def _validate_base_lr(self, base_lr: float) -> None:
        """Validate ``base_lr`` against scheduler constraints before mutating optimizer."""

    def compute_lr(self, epoch: int) -> float:
        """Compute the learning rate for non-negative step index ``epoch``."""
        raise NotImplementedError(f"{type(self).__name__} must implement compute_lr().")

    def get_last_lr(self) -> float:
        """Return the most recently computed learning rate."""
        return float(self._last_lr)

    def step(self, epoch: int | None = None) -> float:
        """Advance scheduler by one step (or to explicit ``epoch``) and update optimizer LR."""
        if epoch is not None:
            if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
                raise UVMConfigError(f"epoch must be a non-negative int, got {epoch!r}.")
            self.last_epoch = epoch
        else:
            self.last_epoch += 1

        new_lr = self.compute_lr(self.last_epoch)
        self._last_lr = _validate_non_negative_float(new_lr, "computed_lr")
        self.optimizer.set_lr(self._last_lr)
        return self._last_lr

    def _config_state(self) -> dict[str, Any]:
        return {}

    def state_dict(self) -> dict[str, Any]:
        """Return a serializable scheduler state dictionary for checkpointing."""
        return {
            "scheduler_type": type(self).__name__,
            "base_lr": self.base_lr,
            "last_epoch": self.last_epoch,
            "last_lr": self._last_lr,
            "config": self._config_state(),
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Restore scheduler state and synchronize optimizer learning rate."""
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
        raw_base_lr = state_dict.get("base_lr")
        if isinstance(raw_base_lr, bool) or not isinstance(raw_base_lr, (int, float)):
            raise UVMCheckpointError(
                f"Invalid scheduler 'base_lr' in state_dict: {raw_base_lr!r}."
            )
        base_lr = float(raw_base_lr)
        if not math.isfinite(base_lr) or base_lr < 0.0:
            raise UVMCheckpointError(f"Non-finite or negative 'base_lr': {raw_base_lr!r}.")

        expected_cfg = self._config_state()
        saved_cfg = state_dict.get("config")
        if (
            saved_cfg is not None
            and isinstance(saved_cfg, Mapping)
            and dict(saved_cfg) != expected_cfg
        ):
            raise UVMCheckpointError(
                f"Scheduler config mismatch: expected {expected_cfg}, got {dict(saved_cfg)}."
            )
        try:
            self._validate_base_lr(base_lr)
        except UVMConfigError as exc:
            raise UVMCheckpointError(
                f"Incompatible scheduler base_lr in state_dict: {exc}"
            ) from exc

        self.base_lr = base_lr
        self.last_epoch = raw_last_epoch
        self._last_lr = self.compute_lr(self.last_epoch)
        self.optimizer.set_lr(self._last_lr)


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

    def compute_lr(self, epoch: int) -> float:
        return self.base_lr * (self.gamma ** (epoch // self.step_size))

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

    def compute_lr(self, epoch: int) -> float:
        decays = sum(1 for milestone in self.milestones if milestone <= epoch)
        return self.base_lr * (self.gamma ** decays)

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

    def compute_lr(self, epoch: int) -> float:
        return self.base_lr * (self.gamma ** epoch)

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

    def compute_lr(self, epoch: int) -> float:
        progress = min(max(epoch, 0), self.T_max) / float(self.T_max)
        return self.eta_min + 0.5 * (self.base_lr - self.eta_min) * (
            1.0 + math.cos(math.pi * progress)
        )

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

    def compute_lr(self, epoch: int) -> float:
        if epoch >= self.total_iters:
            factor = self.end_factor
        else:
            alpha = float(epoch) / float(self.total_iters)
            factor = self.start_factor + (self.end_factor - self.start_factor) * alpha
        return self.base_lr * factor

    def _config_state(self) -> dict[str, Any]:
        return {
            "start_factor": self.start_factor,
            "end_factor": self.end_factor,
            "total_iters": self.total_iters,
        }
