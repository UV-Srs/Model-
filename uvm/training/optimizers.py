"""Custom optimization algorithms implemented from first principles for UVM.

Purpose & Math:
    Manage ``UVMParameter`` updates without ``torch.optim``. Implements parameter-group
    support across ``SGD`` (momentum, dampening, Nesterov, L2 weight decay), ``Adam``
    (coupled L2 decay + bias-corrected first/second moments), and ``AdamW`` (decoupled
    weight decay prior to bias-corrected Adam moment updates).

Public Interfaces:
    ``Optimizer``, ``SGD``, ``Adam``, ``AdamW`` with ``zero_grad``, ``get_lr``,
    ``get_lrs``, ``set_lr``, ``set_lrs``, ``add_param_group``, ``to``, ``step``,
    ``state_dict``, and ``load_state_dict``.

Dependencies:
    ``math``, ``collections.abc``, ``typing``, ``torch``, ``uvm.core.*``.

Error Conditions:
    Raises ``UVMConfigError`` on invalid hyperparameters, empty parameter iterables, or
    duplicate parameters across groups; raises ``UVMNumericalError`` on NaN/Inf gradients;
    raises ``UVMDeviceError`` on tensor/state device mismatches; raises
    ``UVMCheckpointError`` on incompatible optimizer state dicts.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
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


def _validate_non_negative_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UVMConfigError(f"{name} must be a numeric float, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise UVMConfigError(f"{name} must be finite and >= 0, got {value!r}.")
    return fval


def _validate_positive_float(value: Any, name: str) -> float:
    fval = _validate_non_negative_float(value, name)
    if fval <= 0.0:
        raise UVMConfigError(f"{name} must be strictly positive, got {value!r}.")
    return fval


def _validate_betas(betas: Any) -> tuple[float, float]:
    if not isinstance(betas, tuple) or len(betas) != 2:
        raise UVMConfigError(f"betas must be a 2-tuple (beta1, beta2), got {betas!r}.")
    beta1 = _validate_non_negative_float(betas[0], "betas[0]")
    beta2 = _validate_non_negative_float(betas[1], "betas[1]")
    if beta1 >= 1.0 or beta2 >= 1.0:
        raise UVMConfigError(f"betas must be in [0, 1), got {(beta1, beta2)}.")
    return (beta1, beta2)


class Optimizer:
    """Base class for all UVM parameter optimizers.

    ``Optimizer`` intentionally does not inherit from ``torch.optim.Optimizer``.
    It manages explicit ``param_groups`` of ``UVMParameter`` references and maintains
    deterministic, index-keyed optimizer state for safe checkpointing.
    """

    def __init__(
        self,
        params: Iterable[UVMParameter] | Iterable[Mapping[str, Any]],
        defaults: dict[str, Any],
    ) -> None:
        self.defaults: dict[str, Any] = dict(defaults)
        self.param_groups: list[dict[str, Any]] = []
        self.params: list[UVMParameter] = []
        self.state: dict[int, dict[str, Any]] = {}
        self._seen_param_ids: set[int] = set()

        items = list(params)
        if not items:
            raise UVMConfigError("Optimizer received an empty parameter list.")

        if isinstance(items[0], Mapping):
            for idx, group in enumerate(items):
                if not isinstance(group, Mapping):
                    raise UVMConfigError(
                        f"Mixed parameter and param_group entries at index {idx}: "
                        f"expected Mapping, got {type(group).__name__}."
                    )
                self.add_param_group(group)
        else:
            unique_flat: list[UVMParameter] = []
            seen: set[int] = set()
            for param in items:
                if not isinstance(param, UVMParameter):
                    raise UVMConfigError(
                        f"Optimizer expected UVMParameter instances, got {type(param).__name__}."
                    )
                if id(param) in seen:
                    continue
                seen.add(id(param))
                unique_flat.append(param)
            self.add_param_group({"params": unique_flat})

    def _validate_param_group(self, group: dict[str, Any]) -> None:
        """Validate and normalize group hyperparameters before adding the group."""
        group["lr"] = _validate_non_negative_float(group["lr"], "group['lr']")
        if "weight_decay" in group:
            group["weight_decay"] = _validate_non_negative_float(
                group["weight_decay"], "group['weight_decay']"
            )

    def add_param_group(self, param_group: Mapping[str, Any]) -> None:
        """Validate and append a parameter group inheriting defaults for omitted keys."""
        if not isinstance(param_group, Mapping):
            raise UVMConfigError(
                f"param_group must be a Mapping, got {type(param_group).__name__}."
            )
        if "params" not in param_group:
            raise UVMConfigError("param_group dictionary must contain a 'params' key.")

        raw_params = param_group["params"]
        param_list = [raw_params] if isinstance(raw_params, UVMParameter) else list(raw_params)

        unique_group_params: list[UVMParameter] = []
        local_seen: set[int] = set()
        for param in param_list:
            if not isinstance(param, UVMParameter):
                raise UVMConfigError(
                    f"Optimizer expected UVMParameter instances, got {type(param).__name__}."
                )
            pid = id(param)
            if pid in self._seen_param_ids:
                raise UVMConfigError(
                    "Some parameters appear in more than one optimizer parameter group."
                )
            if pid in local_seen:
                continue
            local_seen.add(pid)
            unique_group_params.append(param)

        if not unique_group_params:
            raise UVMConfigError("Optimizer parameter group received an empty 'params' sequence.")

        merged: dict[str, Any] = dict(self.defaults)
        for key, val in param_group.items():
            if key == "params":
                continue
            merged[key] = val
        merged["params"] = unique_group_params
        self._validate_param_group(merged)

        for param in unique_group_params:
            self._seen_param_ids.add(id(param))
            self.params.append(param)
        self.param_groups.append(merged)

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear gradients for all parameters managed by this optimizer."""
        for param in self.params:
            param.zero_grad(set_to_none=set_to_none)

    def get_lr(self, group_index: int = 0) -> float:
        """Return the scalar learning rate of parameter group ``group_index``."""
        if not (0 <= group_index < len(self.param_groups)):
            raise UVMConfigError(
                f"group_index {group_index} out of range for {len(self.param_groups)} groups."
            )
        return float(self.param_groups[group_index]["lr"])

    def get_lrs(self) -> list[float]:
        """Return the ordered list of current learning rates across all parameter groups."""
        return [float(group["lr"]) for group in self.param_groups]

    def set_lr(self, lr: float) -> None:
        """Set a uniform learning rate across defaults and all parameter groups."""
        lr_val = _validate_non_negative_float(lr, "lr")
        self.defaults["lr"] = lr_val
        for group in self.param_groups:
            group["lr"] = lr_val
        if hasattr(self, "lr"):
            self.lr = lr_val

    def set_lrs(self, lrs: Sequence[float]) -> None:
        """Set per-group learning rates explicitly (length must match ``param_groups``).

        Updates each group's ``"lr"`` entry without mutating ``self.defaults["lr"]`` so
        optimizer defaults remain independent for future ``add_param_group()`` calls.
        """
        if len(lrs) != len(self.param_groups):
            raise UVMConfigError(
                f"Expected {len(self.param_groups)} learning rates, got {len(lrs)}."
            )
        validated = [
            _validate_non_negative_float(lr_val, f"lrs[{idx}]")
            for idx, lr_val in enumerate(lrs)
        ]
        for group, lr_val in zip(self.param_groups, validated, strict=True):
            group["lr"] = lr_val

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
        """Serialize optimizer defaults, parameter-group configs, and parameter state."""
        serialized_state: dict[int, dict[str, Any]] = {}
        for idx, param_state in self.state.items():
            entry: dict[str, Any] = {}
            for key, val in param_state.items():
                entry[key] = val.detach().clone() if isinstance(val, torch.Tensor) else val
            serialized_state[idx] = entry
        serialized_groups: list[dict[str, Any]] = []
        for group in self.param_groups:
            group_meta: dict[str, Any] = {
                k: v for k, v in group.items() if k != "params"
            }
            group_meta["param_count"] = len(group["params"])
            serialized_groups.append(group_meta)
        return {
            "optimizer_type": type(self).__name__,
            "defaults": dict(self.defaults),
            "param_count": len(self.params),
            "param_groups": serialized_groups,
            "state": serialized_state,
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Restore optimizer state and group hyperparameters with strict validation."""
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

        raw_defaults = state_dict.get("defaults")
        candidate_defaults: dict[str, Any] | None = None
        restored_lr: float | None = None
        if raw_defaults is not None:
            if not isinstance(raw_defaults, Mapping):
                raise UVMCheckpointError("Optimizer state_dict 'defaults' must be a Mapping.")
            merged_defaults = dict(self.defaults)
            for key, val in raw_defaults.items():
                if key == "params":
                    continue
                merged_defaults[key] = val
            try:
                self._validate_param_group(merged_defaults)
            except UVMConfigError as exc:
                raise UVMCheckpointError(
                    f"Invalid optimizer state_dict 'defaults': {exc}"
                ) from exc
            candidate_defaults = merged_defaults
            restored_lr = float(merged_defaults["lr"])

        restored_groups: list[dict[str, Any]] | None = None
        if "param_groups" in state_dict and state_dict.get("param_groups") is not None:
            raw_groups = state_dict.get("param_groups")
            if not isinstance(raw_groups, Sequence) or isinstance(raw_groups, (str, bytes)):
                raise UVMCheckpointError("Optimizer state_dict 'param_groups' must be a list.")
            if len(raw_groups) != len(self.param_groups):
                raise UVMCheckpointError(
                    f"Optimizer param_groups count mismatch: expected {len(self.param_groups)}, "
                    f"got {len(raw_groups)}."
                )
            restored_groups = []
            for g_idx, (saved_g, target_g) in enumerate(
                zip(raw_groups, self.param_groups, strict=True)
            ):
                if not isinstance(saved_g, Mapping):
                    raise UVMCheckpointError(
                        f"Optimizer state_dict param_groups[{g_idx}] must be a Mapping."
                    )
                if saved_g.get("param_count") != len(target_g["params"]):
                    raise UVMCheckpointError(
                        f"Optimizer param_groups[{g_idx}] parameter count mismatch: "
                        f"expected {len(target_g['params'])}, got {saved_g.get('param_count')!r}."
                    )
                candidate = dict(target_g)
                for key, val in saved_g.items():
                    if key in {"params", "param_count"}:
                        continue
                    candidate[key] = val
                try:
                    self._validate_param_group(candidate)
                except UVMConfigError as exc:
                    raise UVMCheckpointError(
                        f"Invalid hyperparameters in state_dict param_groups[{g_idx}]: {exc}"
                    ) from exc
                restored_groups.append(candidate)

        restored: dict[int, dict[str, Any]] = {}
        for raw_idx, entry in raw_state.items():
            if isinstance(raw_idx, bool) or not isinstance(raw_idx, (int, str)):
                raise UVMCheckpointError(
                    f"Optimizer state key must be an integer or integer string, got {raw_idx!r}."
                )
            try:
                idx = int(raw_idx)
            except (TypeError, ValueError) as exc:
                raise UVMCheckpointError(
                    f"Invalid optimizer state key {raw_idx!r}: {exc}"
                ) from exc
            if isinstance(raw_idx, str) and str(idx) != raw_idx.strip():
                raise UVMCheckpointError(
                    f"Invalid optimizer state key string {raw_idx!r}."
                )
            if not (0 <= idx < len(self.params)):
                raise UVMCheckpointError(f"Optimizer state index {idx} out of bounds.")
            if not isinstance(entry, Mapping):
                raise UVMCheckpointError(
                    f"Optimizer state[{idx}] must be a Mapping, got {type(entry).__name__}."
                )
            param = self.params[idx]
            restored_entry: dict[str, Any] = {}
            for key, val in entry.items():
                if isinstance(val, torch.Tensor):
                    if val.shape != param.shape:
                        raise UVMCheckpointError(
                            f"Optimizer state tensor shape mismatch at param {idx} ({key}): "
                            f"expected {tuple(param.shape)}, got {tuple(val.shape)}."
                        )
                    if not bool(torch.all(torch.isfinite(val)).item()):
                        raise UVMCheckpointError(
                            f"Non-finite optimizer state tensor at param {idx} ({key})."
                        )
                    restored_entry[key] = val.detach().to(
                        device=param.device,
                        dtype=param.dtype,
                    ).clone()
                elif key == "step":
                    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                        raise UVMCheckpointError(
                            f"Invalid optimizer step counter at param {idx}: {val!r}."
                        )
                    restored_entry[key] = val
                else:
                    restored_entry[key] = val
            restored[idx] = restored_entry

        if candidate_defaults is not None:
            self.defaults = candidate_defaults
        if restored_groups is not None:
            for g_idx, candidate in enumerate(restored_groups):
                self.param_groups[g_idx] = candidate
        elif restored_lr is not None:
            self.set_lr(restored_lr)
        self._sync_attributes_from_defaults()
        self.state = restored

    def _sync_attributes_from_defaults(self) -> None:
        """Synchronize subclass hyperparameter convenience attributes from ``self.defaults``."""


class SGD(Optimizer):
    """Stochastic Gradient Descent optimizer with per-group momentum and weight decay."""

    def __init__(
        self,
        params: Iterable[UVMParameter] | Iterable[Mapping[str, Any]],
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

    def _sync_attributes_from_defaults(self) -> None:
        self.lr = float(self.defaults["lr"])
        self.momentum = float(self.defaults["momentum"])
        self.weight_decay = float(self.defaults["weight_decay"])
        self.dampening = float(self.defaults["dampening"])
        self.nesterov = bool(self.defaults["nesterov"])

    def _validate_param_group(self, group: dict[str, Any]) -> None:
        super()._validate_param_group(group)
        group["momentum"] = _validate_non_negative_float(group["momentum"], "group['momentum']")
        group["dampening"] = _validate_non_negative_float(
            group["dampening"], "group['dampening']"
        )
        group["nesterov"] = bool(group["nesterov"])
        if group["nesterov"] and (group["momentum"] <= 0.0 or group["dampening"] != 0.0):
            raise UVMConfigError("Nesterov momentum requires momentum > 0 and dampening == 0.")

    def step(self) -> None:
        """Perform one SGD update step across all parameter groups."""
        with torch.no_grad():
            idx = 0
            for group in self.param_groups:
                lr = float(group["lr"])
                momentum = float(group["momentum"])
                weight_decay = float(group["weight_decay"])
                dampening = float(group["dampening"])
                nesterov = bool(group["nesterov"])

                for param in group["params"]:
                    if not param.requires_grad or param.grad is None:
                        idx += 1
                        continue
                    grad = param.grad
                    if not devices_match(grad.device, param.device):
                        raise UVMDeviceError(
                            f"Device mismatch in SGD at param {idx}: parameter is on "
                            f"{param.device}, grad is on {grad.device}."
                        )
                    if not torch.all(torch.isfinite(grad)):
                        raise UVMNumericalError(
                            f"Non-finite gradient detected in SGD at parameter index {idx}."
                        )

                    update = grad
                    if weight_decay != 0.0:
                        update = update + weight_decay * param.data

                    if momentum != 0.0:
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
                            buf.mul_(momentum).add_(update, alpha=1.0 - dampening)

                        update = update + momentum * buf if nesterov else buf

                    param.data.add_(update, alpha=-lr)
                    idx += 1


class _BaseAdamOptimizer(Optimizer):
    """Shared bias-corrected adaptive-moment engine for ``Adam`` and ``AdamW``."""

    _decoupled_weight_decay: bool = False

    def __init__(
        self,
        params: Iterable[UVMParameter] | Iterable[Mapping[str, Any]],
        *,
        lr: float,
        betas: tuple[float, float],
        eps: float,
        weight_decay: float,
    ) -> None:
        lr_val = _validate_non_negative_float(lr, "lr")
        wd_val = _validate_non_negative_float(weight_decay, "weight_decay")
        eps_val = _validate_positive_float(eps, "eps")
        beta1, beta2 = _validate_betas(betas)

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

    def _sync_attributes_from_defaults(self) -> None:
        self.lr = float(self.defaults["lr"])
        self.betas = (float(self.defaults["betas"][0]), float(self.defaults["betas"][1]))
        self.eps = float(self.defaults["eps"])
        self.weight_decay = float(self.defaults["weight_decay"])

    def _validate_param_group(self, group: dict[str, Any]) -> None:
        super()._validate_param_group(group)
        group["betas"] = _validate_betas(group["betas"])
        group["eps"] = _validate_positive_float(group["eps"], "group['eps']")

    def step(self) -> None:
        """Perform one adaptive-moment update step across all parameter groups."""
        with torch.no_grad():
            idx = 0
            for group in self.param_groups:
                lr = float(group["lr"])
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                weight_decay = float(group["weight_decay"])

                for param in group["params"]:
                    if not param.requires_grad or param.grad is None:
                        idx += 1
                        continue
                    grad = param.grad
                    if not devices_match(grad.device, param.device):
                        raise UVMDeviceError(
                            f"Device mismatch in {type(self).__name__} at param {idx}: "
                            f"parameter is on {param.device}, grad is on {grad.device}."
                        )
                    if not torch.all(torch.isfinite(grad)):
                        raise UVMNumericalError(
                            f"Non-finite gradient detected in {type(self).__name__} at parameter "
                            f"index {idx}."
                        )

                    if self._decoupled_weight_decay and weight_decay != 0.0:
                        param.data.mul_(1.0 - lr * weight_decay)

                    g = grad
                    if not self._decoupled_weight_decay and weight_decay != 0.0:
                        g = g + weight_decay * param.data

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
                            f"Device mismatch in {type(self).__name__} state at param {idx}: "
                            f"exp_avg={exp_avg.device}, exp_avg_sq={exp_avg_sq.device}, "
                            f"param={param.device}. Call optimizer.to(device) after moving model."
                        )

                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bias_correction1 = 1.0 - (beta1**step_num)
                    bias_correction2 = 1.0 - (beta2**step_num)

                    m_hat = exp_avg / bias_correction1
                    v_hat = exp_avg_sq / bias_correction2
                    denom = torch.sqrt(v_hat) + eps
                    param.data.addcdiv_(m_hat, denom, value=-lr)
                    idx += 1


class Adam(_BaseAdamOptimizer):
    """Adaptive Moment Estimation (Adam) optimizer with coupled L2 weight decay."""

    _decoupled_weight_decay = False

    def __init__(
        self,
        params: Iterable[UVMParameter] | Iterable[Mapping[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)


class AdamW(_BaseAdamOptimizer):
    """AdamW optimizer with decoupled weight decay: ``theta <- theta*(1 - lr*wd) - ...``."""

    _decoupled_weight_decay = True

    def __init__(
        self,
        params: Iterable[UVMParameter] | Iterable[Mapping[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
