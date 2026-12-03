"""Convergence, IDX loader, and end-to-end tests for UVMMnistCNN."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from uvm.architectures import UVMMnistCNN
from uvm.core import UVMDataValidationError, UVMShapeError, set_seed
from uvm.data import load_mnist_idx_dataset, make_synthetic_digit_batches
from uvm.evaluation import evaluate_classifier
from uvm.layers import CrossEntropyLoss
from uvm.training import SGD, Adam, Trainer


def _write_idx_files(
    directory: Path,
    images: np.ndarray,
    labels: np.ndarray,
    prefix: str,
) -> None:
    count, _, rows, cols = images.shape
    img_header = struct.pack(">IIII", 2051, count, rows, cols)
    (directory / f"{prefix}-images-idx3-ubyte").write_bytes(img_header + images.tobytes())
    lbl_header = struct.pack(">II", 2049, count)
    (directory / f"{prefix}-labels-idx1-ubyte").write_bytes(lbl_header + labels.tobytes())


@pytest.mark.unit
def test_mnist_cnn_shape_and_idx_parser(tmp_path: Path) -> None:
    model = UVMMnistCNN(in_channels=1, num_classes=10, base_channels=8, hidden_dim=32)
    x = torch.randn(3, 1, 28, 28)
    out = model(x)
    assert out.shape == (3, 10)

    with pytest.raises(UVMShapeError):
        model(torch.randn(3, 1, 32, 32))
    with pytest.raises(UVMShapeError):
        model(torch.randn(3, 3, 28, 28))

    train_imgs = np.zeros((4, 1, 28, 28), dtype=np.uint8)
    train_lbls = np.array([0, 1, 2, 3], dtype=np.uint8)
    test_imgs = np.ones((2, 1, 28, 28), dtype=np.uint8) * 255
    test_lbls = np.array([4, 5], dtype=np.uint8)
    _write_idx_files(tmp_path, train_imgs, train_lbls, "train")
    _write_idx_files(tmp_path, test_imgs, test_lbls, "t10k")

    (xt, yt), (xv, yv) = load_mnist_idx_dataset(tmp_path)
    assert xt.shape == (4, 1, 28, 28)
    assert torch.equal(yt, torch.tensor([0, 1, 2, 3], dtype=torch.int64))
    assert xv.shape == (2, 1, 28, 28)
    assert torch.allclose(xv, torch.ones((2, 1, 28, 28)))
    assert torch.equal(yv, torch.tensor([4, 5], dtype=torch.int64))

    # Corrupt magic number must raise UVMDataValidationError
    (tmp_path / "t10k-labels-idx1-ubyte").write_bytes(b"\x00\x00\x00\x00\x00\x00\x00\x01\x00")
    with pytest.raises(UVMDataValidationError):
        load_mnist_idx_dataset(tmp_path)


@pytest.mark.convergence
def test_mnist_cnn_converges_on_controlled_28x28_dataset_with_adam() -> None:
    set_seed(42)
    train_batches = make_synthetic_digit_batches(
        samples_per_class=16, batch_size=32, noise_std=0.12, seed=42
    )
    val_batches = make_synthetic_digit_batches(
        samples_per_class=8, batch_size=32, noise_std=0.12, seed=101
    )
    test_batches = make_synthetic_digit_batches(
        samples_per_class=8, batch_size=32, noise_std=0.12, seed=202
    )

    model = UVMMnistCNN(in_channels=1, num_classes=10, base_channels=8, hidden_dim=32)
    criterion = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=3e-3)
    trainer = Trainer(model, criterion, optimizer, device="cpu")

    history = trainer.fit(train_batches, epochs=8, val_loader=val_batches)
    assert history[-1].train_loss < history[0].train_loss * 0.35
    assert history[-1].val_accuracy is not None
    assert history[-1].val_accuracy >= 0.85

    test_res = evaluate_classifier(model, criterion, test_batches, device="cpu")
    assert test_res.accuracy >= 0.85
    assert len(test_res.per_class_accuracy) == 10


@pytest.mark.convergence
def test_mnist_cnn_converges_with_sgd_momentum() -> None:
    set_seed(7)
    train_batches = make_synthetic_digit_batches(
        samples_per_class=12, batch_size=30, noise_std=0.10, seed=7
    )
    test_batches = make_synthetic_digit_batches(
        samples_per_class=6, batch_size=30, noise_std=0.10, seed=8
    )

    model = UVMMnistCNN(in_channels=1, num_classes=10, base_channels=8, hidden_dim=32)
    criterion = CrossEntropyLoss()
    optimizer = SGD(model.parameters(), lr=0.05, momentum=0.9)
    trainer = Trainer(model, criterion, optimizer, device="cpu")

    history = trainer.fit(train_batches, epochs=10)
    assert history[-1].train_loss < history[0].train_loss * 0.4
    test_res = evaluate_classifier(model, criterion, test_batches, device="cpu")
    assert test_res.accuracy >= 0.85
