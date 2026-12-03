"""Internal validation helpers for tensor operations."""

from __future__ import annotations

from uvm.core.exceptions import UVMConfigError


def parse_pair(value: int | tuple[int, int], name: str, minimum: int = 1) -> tuple[int, int]:
    """Validate and normalize an integer or 2-tuple hyperparameter into ``(h, w)``."""
    if isinstance(value, bool):
        raise UVMConfigError(f"{name} cannot be a bool.")
    if isinstance(value, int):
        pair = (value, value)
    elif isinstance(value, tuple) and len(value) == 2:
        h, w = value
        if isinstance(h, bool) or isinstance(w, bool) or not (
            isinstance(h, int) and isinstance(w, int)
        ):
            raise UVMConfigError(f"{name} tuple entries must be ints, got {value!r}.")
        pair = (h, w)
    else:
        raise UVMConfigError(f"{name} must be an int or tuple[int, int], got {value!r}.")

    if pair[0] < minimum or pair[1] < minimum:
        raise UVMConfigError(f"{name} values must be >= {minimum}, got {pair}.")
    return pair
