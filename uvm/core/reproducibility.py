"""Deterministic random seed management utilities."""

from __future__ import annotations

import random

import numpy as np
import torch

from uvm.core.exceptions import UVMConfigError


def set_seed(seed: int, deterministic: bool = False) -> int:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible execution.

    Args:
        seed: Non-negative integer seed.
        deterministic: When ``True``, enables PyTorch deterministic algorithm mode
            (with ``warn_only=True`` so unsupported ops warn instead of crashing).

    Returns:
        The validated seed value.

    Raises:
        UVMConfigError: If ``seed`` is negative or not an ``int`` (excluding ``bool``).
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise UVMConfigError(f"seed must be a non-negative integer, got {seed!r}.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    return seed
