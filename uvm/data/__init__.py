"""Dataset loaders and synthetic validation generators."""

from __future__ import annotations

from uvm.data.mnist import (
    load_idx_images,
    load_idx_labels,
    load_mnist_idx_dataset,
)
from uvm.data.splits import (
    SPLIT_ALGORITHM_VERSIONS,
    SPLIT_MANIFEST_FORMAT_VERSION,
    SUPPORTED_SPLIT_STRATEGIES,
    DatasetSplitManifest,
    SplitStrategy,
    compute_entry_ids_hash,
    split_dataset_entries,
)
from uvm.data.synthetic import make_synthetic_digit_batches
from uvm.data.transforms import (
    ComposeTransform,
    SeededTransformProtocol,
    create_sample_generator,
    derive_sample_seed,
)

__all__ = [
    "SPLIT_ALGORITHM_VERSIONS",
    "SPLIT_MANIFEST_FORMAT_VERSION",
    "SUPPORTED_SPLIT_STRATEGIES",
    "ComposeTransform",
    "DatasetSplitManifest",
    "SeededTransformProtocol",
    "SplitStrategy",
    "compute_entry_ids_hash",
    "create_sample_generator",
    "derive_sample_seed",
    "load_idx_images",
    "load_idx_labels",
    "load_mnist_idx_dataset",
    "make_synthetic_digit_batches",
    "split_dataset_entries",
]
