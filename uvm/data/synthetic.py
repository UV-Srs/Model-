"""Deterministic synthetic visual pattern generator for offline tests and smoke checks.

Purpose:
    Generate reproducible 28x28 multi-class synthetic digit-pattern batches so unit and
    convergence tests do not depend on external network dataset downloads. Kept strictly
    separate from real MNIST IDX binary parsing in ``uvm.data.mnist``.

Public Interfaces:
    - ``make_synthetic_digit_batches(...) -> list[tuple[torch.Tensor, torch.Tensor]]``

Inputs & Outputs:
    Returns ``(images, labels)`` batch tuples with ``images`` shaped ``(B, 1, 28, 28)``
    in ``[0, 1]`` (``float32``) and ``labels`` shaped ``(B,)`` (``int64``).

Dependencies:
    ``torch``, ``uvm.core.exceptions``, ``uvm.core.reproducibility``.

Error Conditions:
    Raises ``UVMConfigError`` if ``samples_per_class``, ``batch_size``, or ``num_classes``
    are invalid.
"""

from __future__ import annotations

import torch

from uvm.core.exceptions import UVMConfigError
from uvm.core.reproducibility import set_seed


def make_synthetic_digit_batches(
    *,
    samples_per_class: int = 20,
    batch_size: int = 25,
    num_classes: int = 10,
    noise_std: float = 0.15,
    seed: int = 42,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Create deterministic 28x28 10-class synthetic visual pattern batches for testing."""
    if samples_per_class <= 0 or batch_size <= 0 or num_classes <= 1:
        raise UVMConfigError("samples_per_class, batch_size, and num_classes must be valid.")

    set_seed(seed)
    templates = torch.zeros((num_classes, 1, 28, 28), dtype=torch.float32)
    for cls_idx in range(num_classes):
        row = 4 + (cls_idx // 3) * 6
        col = 4 + (cls_idx % 3) * 7
        templates[cls_idx, 0, row : row + 5, col : col + 5] = 1.0
        if cls_idx % 2 == 0:
            templates[cls_idx, 0, row + 1 : row + 4, col + 1 : col + 4] = 0.25

    labels = torch.arange(num_classes, dtype=torch.int64).repeat_interleave(samples_per_class)
    images = templates[labels] + noise_std * torch.randn(
        (labels.shape[0], 1, 28, 28), dtype=torch.float32
    )
    images = torch.clamp(images, 0.0, 1.0)

    perm = torch.randperm(labels.shape[0])
    images = images[perm]
    labels = labels[perm]

    return [
        (images[i : i + batch_size], labels[i : i + batch_size])
        for i in range(0, labels.shape[0], batch_size)
    ]
