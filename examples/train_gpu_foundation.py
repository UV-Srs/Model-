"""GPU Foundation training & checkpoint verification script for UVM.

Demonstrates a randomly initialized ``UVMMnistCNN`` executing forward propagation,
backpropagation, custom ``Adam`` updates, CUDA memory telemetry, independent model
bundle saving, and checkpoint reload verification.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from uvm.architectures import UVMMnistCNN
from uvm.core import (
    empty_cuda_cache,
    generate_model_id,
    get_cuda_memory_stats,
    get_device_info,
    get_module_device,
    move_to_device,
    reset_cuda_peak_memory_stats,
    resolve_device,
    set_seed,
)
from uvm.data import load_mnist_idx_dataset, make_synthetic_digit_batches
from uvm.evaluation import evaluate_classifier
from uvm.layers import CrossEntropyLoss
from uvm.training import Adam, Trainer, load_checkpoint, save_independent_model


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
    parser = argparse.ArgumentParser(description="UVM GPU Foundation training example.")
    parser.add_argument("--device", type=str, default="auto", help="auto, cuda, cuda:0, or cpu")
    parser.add_argument(
        "--allow-cpu-fallback",
        action="store_true",
        help="Fall back to CPU if CUDA was requested explicitly on a CPU-only host.",
    )
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets/mnist"))
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic 28x28 digits.")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path, default=Path("trained_models"))
    args = parser.parse_args()

    set_seed(args.seed, deterministic=True)
    device = resolve_device(args.device, allow_cpu_fallback=args.allow_cpu_fallback)
    dev_info = get_device_info(device)
    print(f"Resolved device: {device} | info: {dev_info}")

    if device.type == "cuda":
        reset_cuda_peak_memory_stats(device)
        print(f"Initial CUDA memory: {get_cuda_memory_stats(device)}")

    raw_idx = (args.dataset_dir / "train-images-idx3-ubyte").is_file()
    gz_idx = (args.dataset_dir / "train-images-idx3-ubyte.gz").is_file()
    if not args.synthetic and (raw_idx or gz_idx):
        (x_train, y_train), (x_test, y_test) = load_mnist_idx_dataset(args.dataset_dir)
        val_split = max(1, x_train.shape[0] // 10)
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
        dataset_name = "synthetic_28x28_digits"

    model = UVMMnistCNN(in_channels=1, num_classes=10, base_channels=16, hidden_dim=64).to(device)
    assert get_module_device(model) == device
    criterion = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=args.lr)
    trainer = Trainer(model, criterion, optimizer, device=device)

    t0 = time.perf_counter()
    history = trainer.fit(train_batches, epochs=args.epochs, val_loader=val_batches)
    elapsed = time.perf_counter() - t0

    for row in history:
        print(
            f"Epoch {row.epoch}/{args.epochs} | "
            f"train_loss={row.train_loss:.4f} train_acc={row.train_accuracy:.4f} | "
            f"val_loss={row.val_loss:.4f} val_acc={row.val_accuracy:.4f}"
        )

    test_metrics = evaluate_classifier(model, criterion, test_batches, device=device)
    print(
        f"Test ({dataset_name}, device={device}): loss={test_metrics.loss:.4f}, "
        f"accuracy={test_metrics.accuracy:.4f}, time={elapsed:.2f}s"
    )
    if device.type == "cuda":
        print(f"Peak CUDA memory: {get_cuda_memory_stats(device)}")

    model_id = generate_model_id("cls", "gpu_foundation_cnn")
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
            "seed": args.seed,
            "epochs": args.epochs,
            "optimizer": "Adam",
            "lr": args.lr,
            "training_time_sec": round(elapsed, 3),
            "device_info": dev_info,
        },
        evaluation_metrics={
            "test_loss": test_metrics.loss,
            "test_accuracy": test_metrics.accuracy,
            "num_samples": test_metrics.num_samples,
        },
        optimizer=optimizer,
        epoch=args.epochs,
    )

    reloaded = UVMMnistCNN(**model.architecture_config())
    load_checkpoint(
        bundle_dir / "checkpoints" / "model.pt",
        reloaded,
        expected_architecture_config=model.architecture_config(),
        device=device,
    )
    probe_x = move_to_device(test_batches[0][0], device)
    model.eval()
    reloaded.eval()
    with torch.no_grad():
        max_diff = float((model(probe_x) - reloaded(probe_x)).abs().max().item())
    print(f"Checkpoint reload verified (max_abs_diff={max_diff:.2e}) at {bundle_dir}")

    if device.type == "cuda":
        empty_cuda_cache()


if __name__ == "__main__":
    main()
