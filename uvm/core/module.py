"""UVMModule base abstraction for neural network layers and models.

Purpose:
    Manage submodules, ``UVMParameter`` weights, non-trainable buffers, ``train()``/``eval()``
    modes, device transfers, and strict ``state_dict`` serialization independently of
    ``torch.nn.Module``.

Public Interfaces:
    ``UVMModule`` with ``register_parameter``, ``register_buffer``, ``add_module``,
    ``parameters``, ``named_parameters``, ``buffers``, ``named_buffers``, ``modules``,
    ``named_modules``, ``train``, ``eval``, ``zero_grad``, ``to``, ``state_dict``,
    ``load_state_dict``, ``count_parameters``, ``forward``.

Dependencies:
    ``torch``, ``uvm.core.device``, ``uvm.core.exceptions``, ``uvm.core.parameter``.

Error Conditions:
    Raises ``UVMConfigError`` if PyTorch ``torch.nn.Module``/``Parameter`` objects are
    assigned or attribute names are invalid; raises ``UVMCheckpointError`` on strict
    state-dict key or shape mismatches.

Known Limitations:
    ``named_buffers()`` deduplicates aliased buffer references by first pre-order name.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any, Self

import torch

from uvm.core.device import normalize_device, resolve_device
from uvm.core.exceptions import UVMCheckpointError, UVMConfigError, UVMDeviceError
from uvm.core.parameter import UVMParameter


class UVMModule:
    """Base class for all UVM layers, containers, and neural network architectures.

    ``UVMModule`` intentionally does not inherit from ``torch.nn.Module``. It manages
    parameters, buffers, submodules, train/eval modes, device transfers, and strict
    state serialization directly.
    """

    training: bool
    _parameters: dict[str, UVMParameter | None]
    _buffers: dict[str, torch.Tensor | None]
    _modules: dict[str, UVMModule | None]

    def __init__(self) -> None:
        object.__setattr__(self, "training", True)
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_buffers", {})
        object.__setattr__(self, "_modules", {})

    def _validate_attr_name(self, name: str, kind: str) -> None:
        if not isinstance(name, str) or not name:
            raise UVMConfigError(f"{kind} name must be a non-empty string.")
        if "." in name:
            raise UVMConfigError(f"{kind} name {name!r} cannot contain '.'.")

    def register_parameter(self, name: str, param: UVMParameter | None) -> None:
        """Register a parameter under ``name`` on this module."""
        self._validate_attr_name(name, "Parameter")
        if param is not None and not isinstance(param, UVMParameter):
            raise UVMConfigError(
                f"Expected UVMParameter or None for {name!r}, got {type(param).__name__}."
            )
        self._modules.pop(name, None)
        self._buffers.pop(name, None)
        self._parameters[name] = param

    def register_buffer(self, name: str, tensor: torch.Tensor | None) -> None:
        """Register a non-trainable tensor buffer (e.g., running statistics)."""
        self._validate_attr_name(name, "Buffer")
        if tensor is not None and not isinstance(tensor, torch.Tensor):
            raise UVMConfigError(
                f"Expected torch.Tensor or None for buffer {name!r}, got {type(tensor).__name__}."
            )
        self._parameters.pop(name, None)
        self._modules.pop(name, None)
        self._buffers[name] = tensor.detach() if tensor is not None else None

    def add_module(self, name: str, module: UVMModule | None) -> None:
        """Register a child ``UVMModule`` under ``name``."""
        self._validate_attr_name(name, "Module")
        if module is not None and not isinstance(module, UVMModule):
            raise UVMConfigError(
                f"Expected UVMModule or None for {name!r}, got {type(module).__name__}."
            )
        self._parameters.pop(name, None)
        self._buffers.pop(name, None)
        self._modules[name] = module

    def __setattr__(self, name: str, value: Any) -> None:
        if isinstance(value, (torch.nn.Module, torch.nn.Parameter)):
            raise UVMConfigError(
                f"Cannot assign PyTorch built-in {type(value).__name__} to UVMModule attribute "
                f"{name!r}; use UVMModule and UVMParameter."
            )
        if isinstance(value, UVMParameter):
            self.register_parameter(name, value)
            return
        if isinstance(value, UVMModule):
            self.add_module(name, value)
            return
        if name in self._parameters:
            if value is None:
                self._parameters[name] = None
                return
            raise UVMConfigError(
                f"Cannot replace registered parameter {name!r} with {type(value).__name__}."
            )
        if name in self._modules:
            if value is None:
                self._modules[name] = None
                return
            raise UVMConfigError(
                f"Cannot replace registered module {name!r} with {type(value).__name__}."
            )
        if name in self._buffers:
            if value is None or isinstance(value, torch.Tensor):
                self._buffers[name] = value.detach() if value is not None else None
                return
            raise UVMConfigError(
                f"Cannot replace registered buffer {name!r} with {type(value).__name__}."
            )
        object.__setattr__(self, name, value)

    def __getattr__(self, name: str) -> Any:
        params: dict[str, UVMParameter | None] = object.__getattribute__(self, "_parameters")
        if name in params:
            return params[name]
        buffers: dict[str, torch.Tensor | None] = object.__getattribute__(self, "_buffers")
        if name in buffers:
            return buffers[name]
        modules: dict[str, UVMModule | None] = object.__getattribute__(self, "_modules")
        if name in modules:
            return modules[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __delattr__(self, name: str) -> None:
        if name in self._parameters:
            del self._parameters[name]
        elif name in self._buffers:
            del self._buffers[name]
        elif name in self._modules:
            del self._modules[name]
        else:
            object.__delattr__(self, name)

    def named_parameters(
        self,
        prefix: str = "",
        recurse: bool = True,
    ) -> Iterator[tuple[str, UVMParameter]]:
        """Yield ``(name, parameter)`` pairs across this module and optionally children."""
        seen: set[int] = set()
        targets = self.named_modules(prefix=prefix) if recurse else [(prefix, self)]
        for mod_prefix, module in targets:
            for name, param in module._parameters.items():
                if param is None or id(param) in seen:
                    continue
                seen.add(id(param))
                full_name = f"{mod_prefix}.{name}" if mod_prefix else name
                yield full_name, param

    def parameters(self, recurse: bool = True) -> Iterator[UVMParameter]:
        """Yield all registered ``UVMParameter`` instances."""
        for _, param in self.named_parameters(recurse=recurse):
            yield param

    def named_buffers(
        self,
        prefix: str = "",
        recurse: bool = True,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Yield ``(name, buffer)`` pairs across this module and optionally children."""
        seen: set[int] = set()
        targets = self.named_modules(prefix=prefix) if recurse else [(prefix, self)]
        for mod_prefix, module in targets:
            for name, buf in module._buffers.items():
                if buf is None or id(buf) in seen:
                    continue
                seen.add(id(buf))
                full_name = f"{mod_prefix}.{name}" if mod_prefix else name
                yield full_name, buf

    def buffers(self, recurse: bool = True) -> Iterator[torch.Tensor]:
        """Yield all registered tensor buffers."""
        for _, buf in self.named_buffers(recurse=recurse):
            yield buf

    def children(self) -> Iterator[UVMModule]:
        """Yield direct child modules."""
        for module in self._modules.values():
            if module is not None:
                yield module

    def named_modules(
        self,
        prefix: str = "",
        _seen: set[int] | None = None,
    ) -> Iterator[tuple[str, UVMModule]]:
        """Yield ``(name, module)`` pairs recursively starting from ``self``."""
        seen = _seen if _seen is not None else set()
        if id(self) in seen:
            return
        seen.add(id(self))
        yield prefix, self
        for name, module in self._modules.items():
            if module is None:
                continue
            sub_prefix = f"{prefix}.{name}" if prefix else name
            yield from module.named_modules(prefix=sub_prefix, _seen=seen)

    def modules(self) -> Iterator[UVMModule]:
        """Yield all modules in the hierarchy starting from ``self``."""
        for _, module in self.named_modules():
            yield module

    def train(self, mode: bool = True) -> Self:
        """Set training mode recursively for this module and all child modules."""
        if not isinstance(mode, bool):
            raise UVMConfigError(f"train(mode) expects a bool, got {type(mode).__name__}.")
        object.__setattr__(self, "training", mode)
        for child in self.children():
            child.train(mode)
        return self

    def eval(self) -> Self:
        """Set evaluation mode recursively (``training = False``)."""
        return self.train(False)

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear gradients for all parameters in this module hierarchy."""
        for param in self.parameters():
            param.zero_grad(set_to_none=set_to_none)

    def to(
        self,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        non_blocking: bool = False,
    ) -> Self:
        """Move all parameters and buffers to ``device`` and optionally cast ``dtype``."""
        resolved = resolve_device(device) if device is not None else None
        for _, module in self.named_modules():
            for param in module._parameters.values():
                if param is not None:
                    param.to(device=resolved, dtype=dtype, non_blocking=non_blocking)
            for buf_name, buf in list(module._buffers.items()):
                if buf is not None:
                    target_device = (
                        resolved if resolved is not None else normalize_device(buf.device)
                    )
                    use_cast = dtype is not None and buf.is_floating_point()
                    target_dtype = dtype if use_cast else buf.dtype
                    if target_device == normalize_device(buf.device) and target_dtype == buf.dtype:
                        continue
                    try:
                        module._buffers[buf_name] = buf.detach().to(
                            device=target_device,
                            dtype=target_dtype,
                            non_blocking=non_blocking,
                        )
                    except torch.cuda.OutOfMemoryError as exc:
                        raise UVMDeviceError(
                            f"CUDA out of memory moving buffer {buf_name!r} to "
                            f"{target_device}: {exc}"
                        ) from exc
        return self

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Return a detached cloned mapping of all parameter and buffer tensors."""
        state: dict[str, torch.Tensor] = {}
        for name, param in self.named_parameters():
            state[name] = param.data.detach().clone()
        for name, buf in self.named_buffers():
            state[name] = buf.detach().clone()
        return state

    def load_state_dict(
        self,
        state_dict: Mapping[str, torch.Tensor],
        strict: bool = True,
    ) -> tuple[list[str], list[str]]:
        """Load parameters and buffers from ``state_dict`` with shape validation.

        Args:
            state_dict: Mapping of dotted tensor names to ``torch.Tensor`` values.
            strict: If ``True``, raises ``UVMCheckpointError`` on any missing or
                unexpected keys. Shape mismatches always raise ``UVMCheckpointError``.

        Returns:
            Tuple of ``(missing_keys, unexpected_keys)``.

        Raises:
            UVMCheckpointError: If shapes mismatch or keys do not match under ``strict=True``.
        """
        if not isinstance(state_dict, Mapping):
            raise UVMCheckpointError(
                f"state_dict must be a Mapping, got {type(state_dict).__name__}."
            )

        param_map = dict(self.named_parameters())
        buffer_map = dict(self.named_buffers())
        expected_keys = set(param_map) | set(buffer_map)
        provided_keys = set(state_dict.keys())

        missing = sorted(expected_keys - provided_keys)
        unexpected = sorted(provided_keys - expected_keys)
        if strict and (missing or unexpected):
            raise UVMCheckpointError(
                f"State dict key mismatch for {type(self).__name__}: "
                f"missing={missing}, unexpected={unexpected}."
            )

        with torch.no_grad():
            for key, param in param_map.items():
                if key not in state_dict:
                    continue
                incoming = state_dict[key]
                if not isinstance(incoming, torch.Tensor):
                    raise UVMCheckpointError(
                        f"Checkpoint entry {key!r} must be a torch.Tensor, "
                        f"got {type(incoming).__name__}."
                    )
                if incoming.shape != param.shape:
                    raise UVMCheckpointError(
                        f"Shape mismatch for parameter {key!r}: "
                        f"expected {tuple(param.shape)}, got {tuple(incoming.shape)}."
                    )
                param.data.copy_(incoming.to(device=param.device, dtype=param.dtype))

            for key, buf in buffer_map.items():
                if key not in state_dict:
                    continue
                incoming = state_dict[key]
                if not isinstance(incoming, torch.Tensor):
                    raise UVMCheckpointError(
                        f"Checkpoint entry {key!r} must be a torch.Tensor, "
                        f"got {type(incoming).__name__}."
                    )
                if incoming.shape != buf.shape:
                    raise UVMCheckpointError(
                        f"Shape mismatch for buffer {key!r}: "
                        f"expected {tuple(buf.shape)}, got {tuple(incoming.shape)}."
                    )
                buf.copy_(incoming.to(device=buf.device, dtype=buf.dtype))

        return missing, unexpected

    def count_parameters(self, only_trainable: bool = False) -> int:
        """Count scalar elements across all parameters."""
        return sum(
            param.numel()
            for param in self.parameters()
            if not only_trainable or param.requires_grad
        )

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Compute the module's forward pass (implemented by subclasses)."""
        raise NotImplementedError(f"{type(self).__name__} must implement forward().")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def __repr__(self) -> str:
        children_lines = [f"  ({name}): {repr(mod)}" for name, mod in self._modules.items() if mod]
        if not children_lines:
            return f"{type(self).__name__}()"
        joined = "\n".join(children_lines)
        return f"{type(self).__name__}(\n{joined}\n)"
