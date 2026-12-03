"""MNIST IDX binary dataset loader and deterministic synthetic digit benchmark."""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np
import torch

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.reproducibility import set_seed

_IDX_IMAGE_MAGIC = 2051
_IDX_LABEL_MAGIC = 2049


def _open_idx_file(base_dir: Path, stem: str) -> bytes:
    raw_path = base_dir / stem
    gz_path = base_dir / f"{stem}.gz"
    if raw_path.is_file():
        return raw_path.read_bytes()
    if gz_path.is_file():
        with gzip.open(gz_path, "rb") as handle:
            return handle.read()
    raise UVMDataValidationError(
        f"Missing MNIST IDX file {stem!r} (or {stem}.gz) in {base_dir}."
    )


def load_idx_images(path_or_dir: Path, filename: str | None = None) -> torch.Tensor:
    """Parse an IDX3 image binary file into normalized float32 ``(N, 1, H, W)`` tensors."""
    if filename is not None:
        raw = _open_idx_file(path_or_dir, filename)
    else:
        raw = _open_idx_file(path_or_dir.parent, path_or_dir.name)
    if len(raw) < 16:
        raise UVMDataValidationError("Corrupt IDX3 image file: header shorter than 16 bytes.")
    magic, count, rows, cols = struct.unpack(">IIII", raw[:16])
    if magic != _IDX_IMAGE_MAGIC:
        raise UVMDataValidationError(
            f"Invalid IDX3 image magic number {magic}; expected {_IDX_IMAGE_MAGIC}."
        )
    expected_bytes = 16 + count * rows * cols
    if len(raw) != expected_bytes:
        raise UVMDataValidationError(
            f"IDX3 image byte length mismatch: expected {expected_bytes}, got {len(raw)}."
        )
    arr = np.frombuffer(raw, dtype=np.uint8, offset=16).copy().reshape(count, 1, rows, cols)
    return torch.from_numpy(arr).to(dtype=torch.float32) / 255.0


def load_idx_labels(path_or_dir: Path, filename: str | None = None) -> torch.Tensor:
    """Parse an IDX1 label binary file into int64 ``(N,)`` tensors."""
    if filename is not None:
        raw = _open_idx_file(path_or_dir, filename)
    else:
        raw = _open_idx_file(path_or_dir.parent, path_or_dir.name)
    if len(raw) < 8:
        raise UVMDataValidationError("Corrupt IDX1 label file: header shorter than 8 bytes.")
    magic, count = struct.unpack(">II", raw[:8])
    if magic != _IDX_LABEL_MAGIC:
        raise UVMDataValidationError(
            f"Invalid IDX1 label magic number {magic}; expected {_IDX_LABEL_MAGIC}."
        )
    expected_bytes = 8 + count
    if len(raw) != expected_bytes:
        raise UVMDataValidationError(
            f"IDX1 label byte length mismatch: expected {expected_bytes}, got {len(raw)}."
        )
    arr = np.frombuffer(raw, dtype=np.uint8, offset=8).copy()
    return torch.from_numpy(arr).to(dtype=torch.int64)


def load_mnist_idx_dataset(
    dataset_dir: str | Path,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Load local MNIST IDX train and test splits without external model/dataset libraries."""
    root = Path(dataset_dir)
    x_train = load_idx_images(root, "train-images-idx3-ubyte")
    y_train = load_idx_labels(root, "train-labels-idx1-ubyte")
    x_test = load_idx_images(root, "t10k-images-idx3-ubyte")
    y_test = load_idx_labels(root, "t10k-labels-idx1-ubyte")

    if x_train.shape[0] != y_train.shape[0]:
        raise UVMDataValidationError(
            f"MNIST train count mismatch: {x_train.shape[0]} images vs {y_train.shape[0]} labels."
        )
    if x_test.shape[0] != y_test.shape[0]:
        raise UVMDataValidationError(
            f"MNIST test count mismatch: {x_test.shape[0]} images vs {y_test.shape[0]} labels."
        )
    return (x_train, y_train), (x_test, y_test)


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
