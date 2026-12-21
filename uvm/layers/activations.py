"""Custom activation layer modules.

Purpose & Shapes:
    Provide composable ``UVMModule`` activation wrappers (``(*) -> (*)``) without
    wrapping ``torch.nn.*`` modules.

Public Interfaces:
    ``ReLU``, ``LeakyReLU``, ``Sigmoid``, ``SiLU``, ``GELU``, ``Softplus``, ``build_activation``.

Dependencies:
    ``math``, ``collections.abc``, ``torch``, ``uvm.core.exceptions``,
    ``uvm.core.module``, ``uvm.ops.activations``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from uvm.core.exceptions import UVMConfigError
from uvm.core.module import UVMModule
from uvm.ops.activations import gelu, leaky_relu, relu, sigmoid, silu, softplus


class ReLU(UVMModule):
    """Elementwise Rectified Linear Unit activation layer: ``max(0, x)``.

    Shape:
        - Input: ``(*)`` arbitrary floating-point tensor
        - Output: ``(*)`` identical shape
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply elementwise ReLU to ``x``."""
        return relu(x)


class LeakyReLU(UVMModule):
    """Elementwise Leaky ReLU activation layer."""

    def __init__(self, negative_slope: float = 0.01) -> None:
        super().__init__()
        if isinstance(negative_slope, bool) or not isinstance(negative_slope, (int, float)):
            raise UVMConfigError(
                f"negative_slope must be a finite float, got {negative_slope!r}."
            )
        slope = float(negative_slope)
        if not math.isfinite(slope):
            raise UVMConfigError(f"negative_slope must be finite, got {negative_slope!r}.")
        self.negative_slope = slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply elementwise LeakyReLU to ``x``."""
        return leaky_relu(x, negative_slope=self.negative_slope)

    def __repr__(self) -> str:
        return f"LeakyReLU(negative_slope={self.negative_slope})"


class Sigmoid(UVMModule):
    """Elementwise logistic sigmoid activation layer: ``1 / (1 + exp(-x))``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply elementwise sigmoid to ``x``."""
        return sigmoid(x)


class SiLU(UVMModule):
    """Elementwise Sigmoid Linear Unit (SiLU / Swish) activation layer."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply elementwise SiLU to ``x``."""
        return silu(x)


class GELU(UVMModule):
    """Elementwise Gaussian Error Linear Unit (GELU) activation layer."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply elementwise GELU to ``x``."""
        return gelu(x)


class Softplus(UVMModule):
    """Elementwise Softplus activation layer: ``(1 / beta) * log(1 + exp(beta * x))``."""

    def __init__(self, beta: float = 1.0, threshold: float = 20.0) -> None:
        super().__init__()
        if (
            isinstance(beta, bool)
            or not isinstance(beta, (int, float))
            or not math.isfinite(float(beta))
            or float(beta) <= 0.0
        ):
            raise UVMConfigError(f"beta must be a finite float > 0, got {beta!r}.")
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(float(threshold))
            or float(threshold) <= 0.0
        ):
            raise UVMConfigError(f"threshold must be a finite float > 0, got {threshold!r}.")
        self.beta = float(beta)
        self.threshold = float(threshold)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply elementwise Softplus to ``x``."""
        return softplus(x, beta=self.beta, threshold=self.threshold)

    def __repr__(self) -> str:
        return f"Softplus(beta={self.beta}, threshold={self.threshold})"


def build_activation(
    activation: str | Callable[[], UVMModule] | None,
) -> UVMModule | None:
    """Construct a fresh activation ``UVMModule`` from a name or zero-arg factory."""
    if activation is None:
        return None
    if isinstance(activation, str):
        key = activation.strip().lower()
        if key in {"none", "identity"}:
            return None
        if key == "relu":
            return ReLU()
        if key == "leaky_relu":
            return LeakyReLU()
        if key == "sigmoid":
            return Sigmoid()
        if key == "silu":
            return SiLU()
        if key == "gelu":
            return GELU()
        if key == "softplus":
            return Softplus()
        raise UVMConfigError(
            f"Unsupported activation {activation!r}; expected 'relu', 'leaky_relu', "
            "'sigmoid', 'silu', 'gelu', 'softplus', 'none', None, or a Callable[[], UVMModule]."
        )
    if callable(activation) and not isinstance(activation, UVMModule):
        module = activation()
        if not isinstance(module, UVMModule):
            raise UVMConfigError(
                f"Activation factory must return a UVMModule, got {type(module).__name__}."
            )
        return module
    raise UVMConfigError(
        "activation must be a string name, None, or a Callable[[], UVMModule] factory."
    )
