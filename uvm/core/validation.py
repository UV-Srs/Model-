"""Shared input, hyperparameter, and numerical validation primitives.

Purpose:
    Provide reusable fail-loud validation helpers shared across ``uvm.core``,
    ``uvm.ops``, ``uvm.layers``, ``uvm.training``, and ``uvm.evaluation``.

Responsibilities:
    - Normalize and validate 2D spatial hyperparameter pairs (kernel, stride, padding, dilation).
    - Verify finite tensor values (catching NaN and Inf early).

Public Interfaces:
    - ``parse_pair(value, name, minimum=1) -> tuple[int, int]``
    - ``assert_finite(tensor, name="tensor") -> torch.Tensor``

Dependencies:
    ``torch``, ``uvm.core.exceptions``.

Error Conditions:
    Raises ``UVMConfigError`` on invalid pair types/bounds and ``UVMNumericalError``
    when non-finite values (NaN or Inf) are detected.

Known Limitations:
    ``assert_finite`` performs a full-tensor reduction; intended for correctness and
    stability guards rather than bypassing hardware checks.
"""

from __future__ import annotations

import torch

from uvm.core.exceptions import UVMConfigError, UVMNumericalError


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


def assert_finite(tensor: torch.Tensor, name: str = "tensor") -> torch.Tensor:
    """Validate that every element of ``tensor`` is finite (not NaN or Inf).

    Raises:
        UVMConfigError: If ``tensor`` is not a ``torch.Tensor``.
        UVMNumericalError: If any NaN or Inf value is detected.
    """
    if not isinstance(tensor, torch.Tensor):
        raise UVMConfigError(
            f"assert_finite() expects a torch.Tensor for {name}, got {type(tensor).__name__}."
        )
    if not torch.all(torch.isfinite(tensor)):
        raise UVMNumericalError(f"Non-finite values (NaN or Inf) detected in {name}.")
    return tensor
