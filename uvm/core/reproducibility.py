"""Deterministic random seed management utilities.

Purpose:
    Provide reproducible RNG seeding across Python, NumPy, and PyTorch without
    clobbering global deterministic-algorithm settings unless explicitly requested.

Public Interfaces:
    - ``set_seed(seed, deterministic=None) -> int``

Dependencies:
    ``random``, ``numpy``, ``torch``, ``uvm.core.exceptions``.

Error Conditions:
    Raises ``UVMConfigError`` if ``seed`` is negative or not an ``int``, or if
    ``deterministic`` is not ``bool | None``.
"""

from __future__ import annotations

import random

import numpy as np
import torch

from uvm.core.exceptions import UVMConfigError


def set_seed(seed: int, deterministic: bool | None = None) -> int:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible execution.

    Args:
        seed: Non-negative integer seed.
        deterministic: Optional PyTorch deterministic-algorithms override. When
            ``None`` (default), existing global deterministic settings are preserved.
            When ``True`` or ``False``, updates ``torch.use_deterministic_algorithms``
            with ``warn_only=True``.

    Returns:
        The validated seed value.

    Raises:
        UVMConfigError: If ``seed`` is invalid or ``deterministic`` is not ``bool | None``.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise UVMConfigError(f"seed must be a non-negative integer, got {seed!r}.")
    if deterministic is not None and not isinstance(deterministic, bool):
        raise UVMConfigError(
            f"deterministic must be a bool or None, got {type(deterministic).__name__}."
        )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic is not None:
        torch.use_deterministic_algorithms(deterministic, warn_only=True)
        if torch.cuda.is_available():
            torch.backends.cudnn.deterministic = deterministic
            if deterministic:
                torch.backends.cudnn.benchmark = False
    return seed
