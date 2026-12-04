"""Dataset loaders and synthetic validation generators."""

from __future__ import annotations

from uvm.data.mnist import (
    load_idx_images,
    load_idx_labels,
    load_mnist_idx_dataset,
)
from uvm.data.synthetic import make_synthetic_digit_batches

__all__ = [
    "load_idx_images",
    "load_idx_labels",
    "load_mnist_idx_dataset",
    "make_synthetic_digit_batches",
]
