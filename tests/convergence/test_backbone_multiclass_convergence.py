"""Multi-class image convergence tests for randomly initialized ``UVMBackbone``."""

from __future__ import annotations

import math

import pytest
import torch

from uvm.architectures import UVMBackbone, UVMBackboneConfig
from uvm.core import UVMModule, create_generator, set_seed
from uvm.evaluation import evaluate_classifier
from uvm.layers import CrossEntropyLoss, Linear
from uvm.training import Adam, Trainer, clip_grad_norm_


class _BackboneMultiScaleClassifierProbe(UVMModule):
    """Minimal task-level classification probe built strictly on ``UVMBackbone`` + ``Linear``."""

    def __init__(self, backbone: UVMBackbone, num_classes: int) -> None:
        super().__init__()
        self.backbone = backbone
        total_channels = sum(backbone.out_channels.values())
        self.head = Linear(total_channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        pooled = [feat.mean(dim=(2, 3)) for feat in features.values()]
        return self.head(torch.cat(pooled, dim=1))


def _make_synthetic_multiclass_rgb_batches(
    *,
    num_classes: int = 4,
    samples_per_class: int = 16,
    image_size: int = 64,
    batch_size: int = 16,
    noise_std: float = 0.20,
    seed: int = 42,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Generate deterministic multi-class ``(3, H, W)`` pattern batches with spatial jitter."""
    gen = create_generator(seed)
    images: list[torch.Tensor] = []
    labels: list[int] = []

    coords = torch.arange(image_size, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")

    for cls_id in range(num_classes):
        for _ in range(samples_per_class):
            shift_y = float(torch.randint(-6, 7, (1,), generator=gen).item())
            shift_x = float(torch.randint(-6, 7, (1,), generator=gen).item())
            cy = image_size / 2.0 + shift_y
            cx = image_size / 2.0 + shift_x

            img = torch.zeros((3, image_size, image_size), dtype=torch.float32)
            if cls_id == 0:
                # Horizontal stripe + blue/cyan channel emphasis
                mask = (yy - cy).abs() <= 5.0
                img[2, mask] = 1.0
                img[1, mask] = 0.6
            elif cls_id == 1:
                # Vertical stripe + red/amber channel emphasis
                mask = (xx - cx).abs() <= 5.0
                img[0, mask] = 1.0
                img[1, mask] = 0.5
            elif cls_id == 2:
                # Circular/ring blob + green channel emphasis
                dist = torch.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
                mask = (dist >= 6.0) & (dist <= 13.0)
                img[1, mask] = 1.0
                img[0, mask] = 0.25
            else:
                # Diagonal cross + magenta channel emphasis
                diag1 = ((yy - cy) - (xx - cx)).abs() <= 3.5
                diag2 = ((yy - cy) + (xx - cx)).abs() <= 3.5
                mask = (diag1 | diag2) & ((yy - cy).abs() <= 16.0) & ((xx - cx).abs() <= 16.0)
                img[0, mask] = 0.9
                img[2, mask] = 0.9

            noise = torch.randn(img.shape, generator=gen, dtype=torch.float32) * noise_std
            images.append((img + noise).clamp(-1.0, 2.0))
            labels.append(cls_id)

    all_images = torch.stack(images, dim=0)
    all_labels = torch.tensor(labels, dtype=torch.int64)
    perm = torch.randperm(all_labels.shape[0], generator=gen)
    all_images = all_images[perm]
    all_labels = all_labels[perm]

    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for start in range(0, all_labels.shape[0], batch_size):
        end = start + batch_size
        batches.append((all_images[start:end], all_labels[start:end]))
    return batches


@pytest.mark.convergence
def test_backbone_converges_from_random_init_on_multiclass_synthetic_images() -> None:
    set_seed(123)
    num_classes = 4
    train_batches = _make_synthetic_multiclass_rgb_batches(
        num_classes=num_classes,
        samples_per_class=16,
        batch_size=16,
        noise_std=0.22,
        seed=123,
    )
    val_batches = _make_synthetic_multiclass_rgb_batches(
        num_classes=num_classes,
        samples_per_class=8,
        batch_size=16,
        noise_std=0.22,
        seed=456,
    )
    test_batches = _make_synthetic_multiclass_rgb_batches(
        num_classes=num_classes,
        samples_per_class=8,
        batch_size=16,
        noise_std=0.22,
        seed=789,
    )

    backbone = UVMBackbone(
        UVMBackboneConfig.from_preset("micro", out_indices=(3, 4, 5), use_spp=True)
    )
    model = _BackboneMultiScaleClassifierProbe(backbone, num_classes=num_classes)
    criterion = CrossEntropyLoss()

    # Baseline check before training (~chance level 0.25 on 4 classes)
    baseline_eval = evaluate_classifier(model, criterion, test_batches, device="cpu")
    assert math.isfinite(baseline_eval.loss)

    # Single step gradient finiteness across all backbone & probe parameters
    x0, y0 = train_batches[0]
    model.train(True)
    logits0 = model(x0)
    loss0 = criterion(logits0, y0)
    assert torch.isfinite(loss0)
    loss0.backward()
    grad_stats = clip_grad_norm_(model.parameters(), max_norm=10.0, error_if_nonfinite=True)
    assert math.isfinite(grad_stats.total_norm) and grad_stats.total_norm > 0.0
    for param in model.backbone.parameters():
        assert param.grad is not None and torch.all(torch.isfinite(param.grad))

    optimizer = Adam(model.parameters(), lr=3e-3)
    optimizer.zero_grad(set_to_none=True)
    trainer = Trainer(model, criterion, optimizer, device="cpu")

    history = trainer.fit(train_batches, epochs=8, val_loader=val_batches)
    for entry in history:
        assert math.isfinite(entry.train_loss)
        assert entry.val_loss is not None and math.isfinite(entry.val_loss)

    assert history[-1].train_loss < history[0].train_loss * 0.35
    assert history[-1].val_accuracy is not None
    assert history[-1].val_accuracy >= 0.90

    test_res = evaluate_classifier(model, criterion, test_batches, device="cpu")
    assert test_res.accuracy >= 0.90
    assert test_res.accuracy > baseline_eval.accuracy + 0.30
    assert test_res.loss < baseline_eval.loss * 0.40
    assert len(test_res.per_class_accuracy) == num_classes
    assert all(acc >= 0.75 for acc in test_res.per_class_accuracy.values())
