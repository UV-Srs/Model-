"""Train and evaluate UVMMnistCNN (custom CNN from random initialization).

Supports local MNIST IDX binary files under ``datasets/mnist/`` or a deterministic
synthetic 28x28 10-class visual benchmark when local IDX files are not present.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from uvm.architectures import UVMMnistCNN
from uvm.core import generate_model_id, get_device_info, resolve_device, set_seed
from uvm.data import load_mnist_idx_dataset, make_synthetic_digit_batches
from uvm.evaluation import evaluate_classifier
from uvm.layers import CrossEntropyLoss
from uvm.training import Adam, Trainer, save_independent_model


def _batch_tensors(
    images: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    shuffle: bool,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if shuffle:
        perm = torch.randperm(labels.shape[0])
        images = images[perm]
        labels = labels[perm]
    return [
        (images[i : i + batch_size], labels[i : i + batch_size])
        for i in range(0, labels.shape[0], batch_size)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train UVMMnistCNN from random initialization.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets/mnist"))
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic 28x28 benchmark.")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-root", type=Path, default=Path("trained_models"))
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)

    raw_idx = (args.dataset_dir / "train-images-idx3-ubyte").is_file()
    gz_idx = (args.dataset_dir / "train-images-idx3-ubyte.gz").is_file()
    if not args.synthetic and (raw_idx or gz_idx):
        (x_train, y_train), (x_test, y_test) = load_mnist_idx_dataset(args.dataset_dir)
        val_split = max(1, x_train.shape[0] // 10)
        train_samples = int(x_train.shape[0] - val_split)
        val_samples = int(val_split)
        test_samples = int(x_test.shape[0])
        train_batches = _batch_tensors(
            x_train[val_split:], y_train[val_split:], args.batch_size, shuffle=True
        )
        val_batches = _batch_tensors(
            x_train[:val_split], y_train[:val_split], args.batch_size, shuffle=False
        )
        test_batches = _batch_tensors(x_test, y_test, args.batch_size, shuffle=False)
        dataset_name = "mnist_idx"
    else:
        train_batches = make_synthetic_digit_batches(
            samples_per_class=25, batch_size=args.batch_size, seed=args.seed
        )
        val_batches = make_synthetic_digit_batches(
            samples_per_class=10, batch_size=args.batch_size, seed=args.seed + 1
        )
        test_batches = make_synthetic_digit_batches(
            samples_per_class=10, batch_size=args.batch_size, seed=args.seed + 2
        )
        train_samples = sum(int(y.shape[0]) for _, y in train_batches)
        val_samples = sum(int(y.shape[0]) for _, y in val_batches)
        test_samples = sum(int(y.shape[0]) for _, y in test_batches)
        dataset_name = "synthetic_28x28_digits"

    dev_info = get_device_info(device)
    model = UVMMnistCNN(in_channels=1, num_classes=10, base_channels=16, hidden_dim=64)
    criterion = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=args.lr)
    trainer = Trainer(model, criterion, optimizer, device=device)

    print(
        f"Dataset={dataset_name} | train={train_samples}, val={val_samples}, test={test_samples} | "
        f"seed={args.seed} | device={device} | torch={dev_info['torch_version']} | "
        f"params={model.count_parameters()}"
    )
    t_start = time.perf_counter()
    history = trainer.fit(train_batches, epochs=args.epochs, val_loader=val_batches)
    total_time = time.perf_counter() - t_start
    for row in history:
        print(
            f"Epoch {row.epoch}/{args.epochs} | "
            f"train_loss={row.train_loss:.4f} train_acc={row.train_accuracy:.4f} | "
            f"val_loss={row.val_loss:.4f} val_acc={row.val_accuracy:.4f}"
        )

    test_metrics = evaluate_classifier(model, criterion, test_batches, device=device)
    print(
        f"Held-out test ({dataset_name}): loss={test_metrics.loss:.4f}, "
        f"accuracy={test_metrics.accuracy:.4f}, samples={test_metrics.num_samples}, "
        f"total_train_time_sec={total_time:.2f}"
    )
    print(f"Per-class accuracy: {test_metrics.per_class_accuracy}")

    model_id = generate_model_id("cls", "mnist_cnn")
    bundle_dir = save_independent_model(
        args.output_root,
        model,
        model_id=model_id,
        task="classification",
        architecture_name="UVMMnistCNN",
        architecture_config=model.architecture_config(),
        labels={str(i): str(i) for i in range(10)},
        preprocessing_config={"input_shape": [1, 28, 28], "scale": "0_to_1"},
        training_metadata={
            "dataset": dataset_name,
            "train_samples": train_samples,
            "val_samples": val_samples,
            "test_samples": test_samples,
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "optimizer": "Adam",
            "lr": args.lr,
            "training_time_sec": round(total_time, 3),
            "device": str(device),
            "environment": dev_info,
        },
        evaluation_metrics={
            "test_loss": test_metrics.loss,
            "test_accuracy": test_metrics.accuracy,
            "num_samples": test_metrics.num_samples,
            "per_class_accuracy": test_metrics.per_class_accuracy,
        },
        optimizer=optimizer,
        epoch=args.epochs,
    )
    print(f"Saved independent model bundle to: {bundle_dir}")


if __name__ == "__main__":
    main()
