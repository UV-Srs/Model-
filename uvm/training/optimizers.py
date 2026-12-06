"""Custom optimization algorithms implemented from first principles for UVM.

Purpose & Math:
    Manage ``UVMParameter`` updates without ``torch.optim``. Implements ``SGD`` (with
    momentum, dampening, Nesterov, L2 weight decay) and ``Adam`` (bias-corrected first
    and second moment estimates).

Public Interfaces:
    ``Optimizer``, ``SGD``, ``Adam`` with ``zero_grad``, ``step``, ``state_dict``,
    and ``load_state_dict``.

Dependencies:
    ``math``, ``torch``, ``uvm.core.exceptions``, ``uvm.core.parameter``.

Error Conditions:
    Raises ``UVMConfigError`` on invalid hyperparameters or empty parameter iterables;
    raises ``UVMNumericalError`` on NaN/Inf gradients; raises ``UVMCheckpointError`` on
    incompatible optimizer state dicts.

Known Limitations:
    Uses single parameter-group defaults in ``v0.1.0`` (per-layer param groups planned
    for ``UVM Core v0.2``).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any, Self

import torch

from uvm.core.device import devices_match, normalize_device, resolve_device
from uvm.core.exceptions import (
    UVMCheckpointError,
    UVMConfigError,
    UVMDeviceError,
    UVMNumericalError,
)
from uvm.core.parameter import UVMParameter


def _validate_non_negative_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UVMConfigError(f"{name} must be a numeric float, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise UVMConfigError(f"{name} must be finite and >= 0, got {value!r}.")
    return fval


class Optimizer:
    """Base class for all UVM parameter optimizers.

    ``Optimizer`` intentionally does not inherit from ``torch.optim.Optimizer``.
    It tracks ``UVMParameter`` references directly and maintains deterministic,
    index-keyed optimizer state for safe checkpointing.
    """

    def __init__(self, params: Iterable[UVMParameter], defaults: dict[str, Any]) -> None:
        unique_params: list[UVMParameter] = []
        seen: set[int] = set()
        for param in params:
            if not isinstance(param, UVMParameter):
                raise UVMConfigError(
                    f"Optimizer expected UVMParameter instances, got {type(param).__name__}."
                )
            if id(param) in seen:
                continue
            seen.add(id(param))
            unique_params.append(param)

        if not unique_params:
            raise UVMConfigError("Optimizer received an empty parameter list.")

        self.params: list[UVMParameter] = unique_params
        self.defaults: dict[str, Any] = dict(defaults)
        self.state: dict[int, dict[str, Any]] = {}

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear gradients for all parameters managed by this optimizer."""
        for param in self.params:
            param.zero_grad(set_to_none=set_to_none)

    def get_lr(self) -> float:
        """Return the current scalar learning rate of this optimizer."""
        if hasattr(self, "lr"):
            return float(self.lr)
        return float(self.defaults["lr"])

    def set_lr(self, lr: float) -> None:
        """Set the scalar learning rate after validating it is finite and >= 0."""
        lr_val = _validate_non_negative_float(lr, "lr")
        self.defaults["lr"] = lr_val
        if hasattr(self, "lr"):
            self.lr = lr_val

    def to(self, device: str | torch.device | None = None) -> Self:
        """Move all optimizer state tensors to ``device`` safely."""
        target = resolve_device(device)
        for idx, param_state in self.state.items():
            for key, val in list(param_state.items()):
                if isinstance(val, torch.Tensor) and normalize_device(val.device) != target:
                    try:
                        param_state[key] = val.detach().to(device=target).clone()
                    except torch.cuda.OutOfMemoryError as exc:
                        raise UVMDeviceError(
                            f"CUDA out of memory moving optimizer state {key!r} (param {idx}) "
                            f"to {target}: {exc}"
                        ) from exc
        return self

    def step(self) -> None:
        """Apply one optimization update step across all parameters."""
        raise NotImplementedError(f"{type(self).__name__} must implement step().")

    def state_dict(self) -> dict[str, Any]:
        """Serialize optimizer defaults and per-parameter state tensors."""
        serialized_state: dict[int, dict[str, Any]] = {}
        for idx, param_state in self.state.items():
            entry: dict[str, Any] = {}
            for key, val in param_state.items():
                entry[key] = val.detach().clone() if isinstance(val, torch.Tensor) else val
            serialized_state[idx] = entry
        return {
            "optimizer_type": type(self).__name__,
            "defaults": dict(self.defaults),
            "param_count": len(self.params),
            "state": serialized_state,
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Restore optimizer state with strict type and shape validation."""
        if not isinstance(state_dict, Mapping):
            raise UVMCheckpointError(
                f"Optimizer state_dict must be a Mapping, got {type(state_dict).__name__}."
            )
        if state_dict.get("optimizer_type") != type(self).__name__:
            raise UVMCheckpointError(
                f"Optimizer type mismatch: expected {type(self).__name__!r}, "
                f"got {state_dict.get('optimizer_type')!r}."
            )
        if state_dict.get("param_count") != len(self.params):
            raise UVMCheckpointError(
                f"Optimizer parameter count mismatch: expected {len(self.params)}, "
                f"got {state_dict.get('param_count')!r}."
            )
        raw_state = state_dict.get("state")
        if not isinstance(raw_state, Mapping):
            raise UVMCheckpointError("Optimizer state_dict missing valid 'state' mapping.")

        restored_lr: float | None = None
        if "defaults" in state_dict and state_dict.get("defaults") is not None:
            raw_defaults = state_dict.get("defaults")
            if not isinstance(raw_defaults, Mapping):
                raise UVMCheckpointError("Optimizer state_dict 'defaults' must be a Mapping.")
            if "lr" in raw_defaults:
                raw_lr = raw_defaults["lr"]
                try:
                    restored_lr = _validate_non_negative_float(raw_lr, "defaults['lr']")
                except UVMConfigError as exc:
                    raise UVMCheckpointError(
                        f"Invalid optimizer learning rate in state_dict defaults: {raw_lr!r}."
                    ) from exc

        restored: dict[int, dict[str, Any]] = {}
        for raw_idx, entry in raw_state.items():
            idx = int(raw_idx)
            if not (0 <= idx < len(self.params)):
                raise UVMCheckpointError(f"Optimizer state index {idx} out of bounds.")
            param = self.params[idx]
            restored_entry: dict[str, Any] = {}
            for key, val in entry.items():
                if isinstance(val, torch.Tensor):
                    if val.shape != param.shape:
                        raise UVMCheckpointError(
                            f"Optimizer state tensor shape mismatch at param {idx} ({key}): "
                            f"expected {tuple(param.shape)}, got {tuple(val.shape)}."
                        )
                    restored_entry[key] = val.detach().to(
                        device=param.device,
                        dtype=param.dtype,
                    ).clone()
                else:
                    restored_entry[key] = val
            restored[idx] = restored_entry
        if restored_lr is not None:
            self.set_lr(restored_lr)
        self.state = restored


class SGD(Optimizer):
    """Stochastic Gradient Descent optimizer with momentum, dampening, and weight decay."""

    def __init__(
        self,
        params: Iterable[UVMParameter],
        lr: float = 0.01,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        dampening: float = 0.0,
        nesterov: bool = False,
    ) -> None:
        lr_val = _validate_non_negative_float(lr, "lr")
        mom_val = _validate_non_negative_float(momentum, "momentum")
        wd_val = _validate_non_negative_float(weight_decay, "weight_decay")
        damp_val = _validate_non_negative_float(dampening, "dampening")
        if nesterov and (mom_val <= 0.0 or damp_val != 0.0):
            raise UVMConfigError("Nesterov momentum requires momentum > 0 and dampening == 0.")

        super().__init__(
            params,
            defaults={
                "lr": lr_val,
                "momentum": mom_val,
                "weight_decay": wd_val,
                "dampening": damp_val,
                "nesterov": bool(nesterov),
            },
        )
        self.lr = lr_val
        self.momentum = mom_val
        self.weight_decay = wd_val
        self.dampening = damp_val
        self.nesterov = bool(nesterov)

    def step(self) -> None:
        """Perform one SGD update step across all parameters with non-None gradients."""
        with torch.no_grad():
            for idx, param in enumerate(self.params):
                if not param.requires_grad or param.grad is None:
                    continue
                grad = param.grad
                if not devices_match(grad.device, param.device):
                    raise UVMDeviceError(
                        f"Device mismatch in SGD at param {idx}: parameter is on {param.device}, "
                        f"grad is on {grad.device}."
                    )
                if not torch.all(torch.isfinite(grad)):
                    raise UVMNumericalError(
                        f"Non-finite gradient detected in SGD at parameter index {idx}."
                    )

                update = grad
                if self.weight_decay != 0.0:
                    update = update + self.weight_decay * param.data

                if self.momentum != 0.0:
                    param_state = self.state.setdefault(idx, {})
                    buf: torch.Tensor | None = param_state.get("momentum_buffer")
                    if buf is None:
                        buf = update.detach().clone()
                        param_state["momentum_buffer"] = buf
                    else:
                        if not devices_match(buf.device, param.device):
                            raise UVMDeviceError(
                                f"Device mismatch in SGD momentum_buffer at param {idx}: "
                                f"buffer is on {buf.device}, param is on {param.device}. "
                                "Call optimizer.to(device) after moving the model."
                            )
                        buf.mul_(self.momentum).add_(update, alpha=1.0 - self.dampening)

                    update = update + self.momentum * buf if self.nesterov else buf

                param.data.add_(update, alpha=-self.lr)


class Adam(Optimizer):
    """Adaptive Moment Estimation (Adam) optimizer with bias-corrected moment estimates."""

    def __init__(
        self,
        params: Iterable[UVMParameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        lr_val = _validate_non_negative_float(lr, "lr")
        wd_val = _validate_non_negative_float(weight_decay, "weight_decay")
        eps_val = _validate_non_negative_float(eps, "eps")
        if eps_val <= 0.0:
            raise UVMConfigError(f"eps must be strictly positive, got {eps!r}.")
        if not isinstance(betas, tuple) or len(betas) != 2:
            raise UVMConfigError(f"betas must be a 2-tuple (beta1, beta2), got {betas!r}.")
        beta1 = _validate_non_negative_float(betas[0], "betas[0]")
        beta2 = _validate_non_negative_float(betas[1], "betas[1]")
        if beta1 >= 1.0 or beta2 >= 1.0:
            raise UVMConfigError(f"betas must be in [0, 1), got {(beta1, beta2)}.")

        super().__init__(
            params,
            defaults={
                "lr": lr_val,
                "betas": (beta1, beta2),
                "eps": eps_val,
                "weight_decay": wd_val,
            },
        )
        self.lr = lr_val
        self.betas = (beta1, beta2)
        self.eps = eps_val
        self.weight_decay = wd_val

    def step(self) -> None:
        """Perform one Adam update step across all parameters with non-None gradients."""
        beta1, beta2 = self.betas
        with torch.no_grad():
            for idx, param in enumerate(self.params):
                if not param.requires_grad or param.grad is None:
                    continue
                grad = param.grad
                if not devices_match(grad.device, param.device):
                    raise UVMDeviceError(
                        f"Device mismatch in Adam at param {idx}: parameter is on {param.device}, "
                        f"grad is on {grad.device}."
                    )
                if not torch.all(torch.isfinite(grad)):
                    raise UVMNumericalError(
                        f"Non-finite gradient detected in Adam at parameter index {idx}."
                    )

                g = grad
                if self.weight_decay != 0.0:
                    g = g + self.weight_decay * param.data

                param_state = self.state.setdefault(idx, {})
                if not param_state:
                    param_state["step"] = 0
                    param_state["exp_avg"] = torch.zeros_like(param.data)
                    param_state["exp_avg_sq"] = torch.zeros_like(param.data)

                step_num = int(param_state["step"]) + 1
                param_state["step"] = step_num
                exp_avg: torch.Tensor = param_state["exp_avg"]
                exp_avg_sq: torch.Tensor = param_state["exp_avg_sq"]
                if not devices_match(exp_avg.device, param.device) or not devices_match(
                    exp_avg_sq.device, param.device
                ):
                    raise UVMDeviceError(
                        f"Device mismatch in Adam state at param {idx}: "
                        f"exp_avg={exp_avg.device}, exp_avg_sq={exp_avg_sq.device}, "
                        f"param={param.device}. Call optimizer.to(device) after moving the model."
                    )

                exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                bias_correction1 = 1.0 - (beta1**step_num)
                bias_correction2 = 1.0 - (beta2**step_num)

                m_hat = exp_avg / bias_correction1
                v_hat = exp_avg_sq / bias_correction2
                denom = torch.sqrt(v_hat) + self.eps
                param.data.addcdiv_(m_hat, denom, value=-self.lr)
