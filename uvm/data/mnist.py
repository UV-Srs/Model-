"""MNIST IDX3/IDX1 binary dataset loader.

Purpose:
    Parse official uncompressed or gzipped MNIST IDX binary files into normalized
    PyTorch tensors without external dataset or pretrained model frameworks.

Public Interfaces:
    - ``load_idx_images(path_or_dir, filename=None) -> torch.Tensor``
    - ``load_idx_labels(path_or_dir, filename=None) -> torch.Tensor``
    - ``load_mnist_idx_dataset(dataset_dir)``

Tensor Shapes & Dtypes:
    - Images: ``(N, 1, H, W)`` ``float32`` scaled to ``[0.0, 1.0]``.
    - Labels: ``(N,)`` ``int64`` class indices.

Dependencies:
    ``gzip``, ``struct``, ``pathlib.Path``, ``numpy``, ``torch``, ``uvm.core.exceptions``.

Error Conditions:
    Raises ``UVMDataValidationError`` on missing files, bad magic numbers (``2051`` / ``2049``),
    truncated headers, byte-length mismatches, or image/label count mismatches.
"""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np
import torch

from uvm.core.exceptions import UVMDataValidationError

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
