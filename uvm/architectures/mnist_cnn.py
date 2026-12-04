"""Custom CNN architecture for 28x28 digit classification (UVM Core v0.1).

Purpose:
    Provide an original, randomly initialized 2D convolutional classifier composed
    exclusively from UVM layers (no pretrained weights or ``torch.nn`` modules).

Tensor Shapes:
    - Input: ``(N, in_channels, 28, 28)``
    - Output: ``(N, num_classes)`` raw unnormalized logits.

Public Interfaces:
    ``UVMMnistCNN(in_channels=1, num_classes=10, base_channels=16, hidden_dim=64)``
    exposing ``forward(x)`` and ``architecture_config()``.

Dependencies:
    ``torch``, ``uvm.core.exceptions``, ``uvm.core.module``, ``uvm.layers``.

Error Conditions:
    Raises ``UVMConfigError`` on invalid constructor hyperparameters or non-tensor
    inputs; raises ``UVMShapeError`` if input shape is not ``(N, in_channels, 28, 28)``.

Known Limitations:
    Fixed to 28x28 spatial inputs due to the flattened linear projection dimension.
"""

from __future__ import annotations

from typing import Any

import torch

from uvm.core.exceptions import UVMConfigError, UVMShapeError
from uvm.core.module import UVMModule
from uvm.layers import Conv2d, Flatten, Linear, MaxPool2d, ReLU, Sequential


class UVMMnistCNN(UVMModule):
    """Custom convolutional neural network built exclusively from UVM layers.

    Designed for 28x28 grayscale digit classification from random initialization.

    Shape:
        - Input: ``(N, in_channels, 28, 28)``
        - Output: ``(N, num_classes)`` unnormalized class logits
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 10,
        base_channels: int = 16,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        for name, val in (
            ("in_channels", in_channels),
            ("num_classes", num_classes),
            ("base_channels", base_channels),
            ("hidden_dim", hidden_dim),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise UVMConfigError(f"{name} must be a positive int, got {val!r}.")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.hidden_dim = hidden_dim

        c1 = base_channels
        c2 = base_channels * 2
        self.features = Sequential(
            Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1),
            ReLU(),
            MaxPool2d(kernel_size=2, stride=2),
            Conv2d(c1, c2, kernel_size=3, stride=1, padding=1),
            ReLU(),
            MaxPool2d(kernel_size=2, stride=2),
        )
        # 28x28 -> 14x14 -> 7x7 after two 2x2 pools
        self.classifier = Sequential(
            Flatten(start_dim=1, end_dim=-1),
            Linear(c2 * 7 * 7, hidden_dim),
            ReLU(),
            Linear(hidden_dim, num_classes),
        )

    def architecture_config(self) -> dict[str, Any]:
        """Return serializable architecture configuration for independent checkpoints."""
        return {
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "base_channels": self.base_channels,
            "hidden_dim": self.hidden_dim,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute classification logits for 28x28 image batch ``x``."""
        if not isinstance(x, torch.Tensor):
            raise UVMConfigError(f"UVMMnistCNN expected a torch.Tensor, got {type(x).__name__}.")
        if x.ndim != 4 or x.shape[1] != self.in_channels or x.shape[2:] != (28, 28):
            raise UVMShapeError(
                f"UVMMnistCNN expects input shape (N, {self.in_channels}, 28, 28), "
                f"got {tuple(x.shape)}."
            )
        feats = self.features(x)
        logits: torch.Tensor = self.classifier(feats)
        return logits
