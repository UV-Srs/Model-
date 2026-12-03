"""UVM (Universal Vision Model) — Independently engineered AI model ecosystem."""

from __future__ import annotations

from uvm.core import UVMModule, UVMParameter, resolve_device, set_seed

__version__ = "0.1.0.dev0"

__all__ = [
    "UVMModule",
    "UVMParameter",
    "__version__",
    "resolve_device",
    "set_seed",
]
