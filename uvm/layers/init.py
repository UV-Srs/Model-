"""Random parameter initialization algorithms implemented by UVM.

Purpose:
    Provide deterministic, in-place weight and bias initializers under ``torch.no_grad()``
    so all UVM models start from random initialization without pretrained weights.

Public Interfaces:
    ``calculate_fan_in_and_fan_out``, ``zeros_``, ``ones_``, ``uniform_``, ``normal_``,
    ``xavier_uniform_``, ``xavier_normal_``, ``kaiming_uniform_``, ``kaiming_normal_``.

Dependencies:
    ``math``, ``torch``, ``uvm.core.exceptions``, ``uvm.core.parameter``.

Error Conditions:
    Raises ``UVMConfigError`` on invalid bounds/gains/modes and ``UVMShapeError`` if
    fan computation receives a tensor with fewer than 2 dimensions.
"""

from __future__ import annotations

import math

import torch

from uvm.core.exceptions import UVMConfigError, UVMShapeError
from uvm.core.parameter import UVMParameter


def _unwrap_tensor(target: UVMParameter | torch.Tensor) -> torch.Tensor:
    if isinstance(target, UVMParameter):
        return target.data
    if isinstance(target, torch.Tensor):
        return target
    raise UVMConfigError(
        f"Initializer expected UVMParameter or torch.Tensor, got {type(target).__name__}."
    )


def calculate_fan_in_and_fan_out(tensor: torch.Tensor) -> tuple[int, int]:
    """Compute fan_in and fan_out for 2D linear or >=3D convolutional weight tensors."""
    if tensor.ndim < 2:
        raise UVMShapeError(
            f"Fan calculation requires >= 2 dimensions, got shape {tuple(tensor.shape)}."
        )
    num_input_fmaps = int(tensor.shape[1])
    num_output_fmaps = int(tensor.shape[0])
    receptive_field = 1
    if tensor.ndim > 2:
        for dim in tensor.shape[2:]:
            receptive_field *= int(dim)
    fan_in = num_input_fmaps * receptive_field
    fan_out = num_output_fmaps * receptive_field
    return fan_in, fan_out


_calculate_fan_in_and_fan_out = calculate_fan_in_and_fan_out


def _resolve_gain(nonlinearity: str, a: float = 0.0) -> float:
    key = nonlinearity.strip().lower()
    if key in {"linear", "conv1d", "conv2d", "conv3d", "sigmoid"}:
        return 1.0
    if key == "tanh":
        return 5.0 / 3.0
    if key == "relu":
        return math.sqrt(2.0)
    if key == "leaky_relu":
        return math.sqrt(2.0 / (1.0 + a * a))
    raise UVMConfigError(f"Unsupported nonlinearity {nonlinearity!r} for gain calculation.")


def zeros_(target: UVMParameter | torch.Tensor) -> torch.Tensor:
    """Fill target tensor in-place with zeros."""
    tensor = _unwrap_tensor(target)
    with torch.no_grad():
        return tensor.zero_()


def ones_(target: UVMParameter | torch.Tensor) -> torch.Tensor:
    """Fill target tensor in-place with ones."""
    tensor = _unwrap_tensor(target)
    with torch.no_grad():
        return tensor.fill_(1.0)


def uniform_(target: UVMParameter | torch.Tensor, a: float = 0.0, b: float = 1.0) -> torch.Tensor:
    """Fill target tensor in-place from Uniform(a, b)."""
    if a > b:
        raise UVMConfigError(f"uniform_ requires a <= b, got a={a}, b={b}.")
    tensor = _unwrap_tensor(target)
    with torch.no_grad():
        return tensor.uniform_(a, b)


def normal_(
    target: UVMParameter | torch.Tensor,
    mean: float = 0.0,
    std: float = 1.0,
) -> torch.Tensor:
    """Fill target tensor in-place from Normal(mean, std^2)."""
    if std < 0.0:
        raise UVMConfigError(f"normal_ requires std >= 0, got std={std}.")
    tensor = _unwrap_tensor(target)
    with torch.no_grad():
        return tensor.normal_(mean=mean, std=std)


def xavier_uniform_(target: UVMParameter | torch.Tensor, gain: float = 1.0) -> torch.Tensor:
    """Initialize target tensor with Glorot/Xavier uniform distribution."""
    if gain <= 0.0:
        raise UVMConfigError(f"xavier_uniform_ requires gain > 0, got gain={gain}.")
    tensor = _unwrap_tensor(target)
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
    bound = math.sqrt(3.0) * std
    with torch.no_grad():
        return tensor.uniform_(-bound, bound)


def xavier_normal_(target: UVMParameter | torch.Tensor, gain: float = 1.0) -> torch.Tensor:
    """Initialize target tensor with Glorot/Xavier normal distribution."""
    if gain <= 0.0:
        raise UVMConfigError(f"xavier_normal_ requires gain > 0, got gain={gain}.")
    tensor = _unwrap_tensor(target)
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    std = gain * math.sqrt(2.0 / float(fan_in + fan_out))
    with torch.no_grad():
        return tensor.normal_(mean=0.0, std=std)


def kaiming_uniform_(
    target: UVMParameter | torch.Tensor,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
) -> torch.Tensor:
    """Initialize target tensor with He/Kaiming uniform distribution."""
    tensor = _unwrap_tensor(target)
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    mode_key = mode.strip().lower()
    if mode_key == "fan_in":
        fan = fan_in
    elif mode_key == "fan_out":
        fan = fan_out
    else:
        raise UVMConfigError(f"mode must be 'fan_in' or 'fan_out', got {mode!r}.")

    gain = _resolve_gain(nonlinearity, a=a)
    std = gain / math.sqrt(float(fan))
    bound = math.sqrt(3.0) * std
    with torch.no_grad():
        return tensor.uniform_(-bound, bound)


def kaiming_normal_(
    target: UVMParameter | torch.Tensor,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
) -> torch.Tensor:
    """Initialize target tensor with He/Kaiming normal distribution."""
    tensor = _unwrap_tensor(target)
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    mode_key = mode.strip().lower()
    if mode_key == "fan_in":
        fan = fan_in
    elif mode_key == "fan_out":
        fan = fan_out
    else:
        raise UVMConfigError(f"mode must be 'fan_in' or 'fan_out', got {mode!r}.")

    gain = _resolve_gain(nonlinearity, a=a)
    std = gain / math.sqrt(float(fan))
    with torch.no_grad():
        return tensor.normal_(mean=0.0, std=std)
