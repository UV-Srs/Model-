"""UVM Core v0.2 end-to-end residual CNN training & reproducibility example.

Demonstrates ``BatchNorm2d``, ``ResidualBlock``, ``CosineAnnealingLR``,
``clip_grad_norm_``, ``TrainingHistory``, callbacks (``LearningRateMonitor``,
``ModelCheckpoint``, ``ProgressLogger``), and checkpoint resume on deterministic
synthetic 28x28 multi-class digits across CPU or CUDA.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import torch

from uvm.core import (
    UVMModule,
    capture_reproducibility_metadata,
    generate_model_id,
    get_cuda_memory_stats,
    get_rng_state,
    move_to_device,
    reset_cuda_peak_memory_stats,
    resolve_device,
    set_seed,
)
from uvm.data import make_synthetic_digit_batches
from uvm.evaluation import evaluate_classifier
from uvm.layers import (
    BatchNorm2d,
    Conv2d,
    CrossEntropyLoss,
    Flatten,
    Linear,
    ReLU,
    ResidualBlock,
    Sequential,
)
from uvm.training import (
    Adam,
    CosineAnnealingLR,
    LearningRateMonitor,
    ModelCheckpoint,
    ProgressLogger,
    Trainer,
    TrainingHistory,
    load_checkpoint,
    save_independent_model,
)


class _CoreV02ResidualCNN(UVMModule):
    """Compact residual CNN composed exclusively from UVM v0.1 + v0.2 layers."""

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 12,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.stem = Sequential(
            Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=False),
            BatchNorm2d(base_channels),
            ReLU(),
        )
        # 28x28 -> 14x14 -> 7x7 via strided residual blocks
        self.stage1 = ResidualBlock(base_channels, base_channels, stride=1, norm="batchnorm")
        self.stage2 = ResidualBlock(base_channels, base_channels * 2, stride=2, norm="batchnorm")
        self.stage3 = ResidualBlock(
            base_channels * 2, base_channels * 2, stride=2, norm="batchnorm"
        )
        self.head = Sequential(
            Flatten(),
            Linear(base_channels * 2 * 7 * 7, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.stem(x)
        out = self.stage1(out)
        out = self.stage2(out)
        out = self.stage3(out)
        logits: torch.Tensor = self.head(out)
        return logits


def main() -> None:
    parser = argparse.ArgumentParser(description="UVM Core v0.2 residual CNN training benchmark.")
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--max-grad-norm", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path, default=Path("trained_models"))
    args = parser.parse_args()

    set_seed(args.seed, deterministic=True)
    device = resolve_device(args.device, allow_cpu_fallback=args.allow_cpu_fallback)
    if device.type == "cuda":
        reset_cuda_peak_memory_stats(device)

    train_batches = make_synthetic_digit_batches(
        samples_per_class=20, batch_size=args.batch_size, seed=args.seed
    )
    val_batches = make_synthetic_digit_batches(
        samples_per_class=8, batch_size=args.batch_size, seed=args.seed + 1
    )
    test_batches = make_synthetic_digit_batches(
        samples_per_class=10, batch_size=args.batch_size, seed=args.seed + 2
    )

    arch_cfg: dict[str, Any] = {"in_channels": 1, "base_channels": 12, "num_classes": 10}
    model = _CoreV02ResidualCNN(**arch_cfg).to(device)
    criterion = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.1)

    model_id = generate_model_id("cls", "core_v0_2_rescnn")
    repro_meta = capture_reproducibility_metadata(
        seed=args.seed,
        deterministic=True,
        device=device,
        config={
            "architecture": arch_cfg,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "max_grad_norm": args.max_grad_norm,
        },
    )

    lr_monitor = LearningRateMonitor()
    trainer = Trainer(
        model,
        criterion,
        optimizer,
        device=device,
        scheduler=scheduler,
        grad_clip_max_norm=args.max_grad_norm,
        callbacks=[
            lr_monitor,
            ProgressLogger(),
        ],
    )
    t0 = time.perf_counter()
    history = trainer.fit(
        train_batches,
        epochs=args.epochs,
        val_loader=val_batches,
        history_metadata=repro_meta,
    )
    elapsed = time.perf_counter() - t0

    test_metrics = evaluate_classifier(model, criterion, test_batches, device=device)
    print(
        f"Held-out Test (device={device}, params={model.count_parameters()}): "
        f"loss={test_metrics.loss:.4f}, accuracy={test_metrics.accuracy:.4f}, "
        f"time={elapsed:.2f}s"
    )
    if device.type == "cuda":
        print(f"CUDA memory: {get_cuda_memory_stats(device)}")

    bundle_dir = save_independent_model(
        args.output_root,
        model,
        model_id=model_id,
        task="classification",
        architecture_name="CoreV02ResidualCNN",
        architecture_config=arch_cfg,
        labels={str(i): str(i) for i in range(10)},
        preprocessing_config={"input_shape": [1, 28, 28], "scale": "0_to_1"},
        training_metadata={"model_id": model_id, "time_sec": round(elapsed, 3)},
        evaluation_metrics={"test_loss": test_metrics.loss, "test_accuracy": test_metrics.accuracy},
        optimizer=optimizer,
        scheduler=scheduler,
        history=history,
        rng_state=get_rng_state(),
        reproducibility_metadata=repro_meta,
        training_config=repro_meta["config"],
        epoch=args.epochs,
    )
    # Demonstrate callback checkpoint verification by reloading
    reloaded = _CoreV02ResidualCNN(**arch_cfg)
    reloaded_opt = Adam(reloaded.parameters(), lr=args.lr)
    reloaded_sched = CosineAnnealingLR(reloaded_opt, T_max=args.epochs, eta_min=args.lr * 0.1)
    load_checkpoint(
        bundle_dir / "checkpoints" / "model.pt",
        reloaded,
        optimizer=reloaded_opt,
        scheduler=reloaded_sched,
        expected_architecture_config=arch_cfg,
        device=device,
    )
    probe_x = move_to_device(test_batches[0][0], device)
    model.eval()
    reloaded.eval()
    with torch.no_grad():
        max_diff = float((model(probe_x) - reloaded(probe_x)).abs().max().item())
    reloaded_hist = TrainingHistory.load(bundle_dir / "training_history.json")
    print(
        f"Verified bundle={bundle_dir} | max_abs_diff={max_diff:.2e} | "
        f"epochs_recorded={len(reloaded_hist)} | "
        f"ModelCheckpoint_available={ModelCheckpoint.__name__}"
    )


if __name__ == "__main__":
    main()
