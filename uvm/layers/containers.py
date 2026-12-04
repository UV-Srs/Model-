"""Module container layers for composing UVM neural networks.

Purpose:
    Compose ordered child ``UVMModule`` instances sequentially.

Public Interfaces:
    ``Sequential(*modules)`` supporting ``len()``, iteration, indexing, and ``forward(x)``.

Dependencies:
    ``collections.abc.Iterator``, ``uvm.core.exceptions``, ``uvm.core.module``.

Error Conditions:
    Raises ``UVMConfigError`` if any argument is not a ``UVMModule``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from uvm.core.exceptions import UVMConfigError
from uvm.core.module import UVMModule


class Sequential(UVMModule):
    """Sequential container executing child modules in registration order."""

    def __init__(self, *modules: UVMModule) -> None:
        super().__init__()
        for idx, mod in enumerate(modules):
            if not isinstance(mod, UVMModule):
                raise UVMConfigError(
                    f"Sequential expected UVMModule at position {idx}, got {type(mod).__name__}."
                )
            self.add_module(str(idx), mod)

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self) -> Iterator[UVMModule]:
        return iter(mod for mod in self._modules.values() if mod is not None)

    def __getitem__(self, idx: int) -> UVMModule:
        mods = [mod for mod in self._modules.values() if mod is not None]
        return mods[idx]

    def forward(self, x: Any) -> Any:
        """Pass ``x`` sequentially through every registered child module."""
        out = x
        for mod in self:
            out = mod(out)
        return out
