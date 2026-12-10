"""Random parameter initialization algorithms implemented by UVM.

Purpose:
    Provide deterministic, in-place weight and bias initializers under ``torch.no_grad()``
    so all UVM models start from random initialization without pretrained weights.

Public Interfaces:
    ``calculate_fan_in_and_fan_out``, ``zeros_``, ``ones_``, ``constant_``, ``uniform_``,
    ``normal_``, ``xavier_uniform_``, ``xavier_normal_``, ``kaiming_uniform_``,
    ``kaiming_normal_``.

Dependencies:
    ``math``, ``torch``, ``uvm.core.exceptions``, ``uvm.core.parameter``.

Error Conditions:
    Raises ``UVMConfigError`` on invalid bounds/gains/modes and ``UVMShapeError`` if
    fan computation receives a tensor with fewer than 2 dimensions.
"""

from __future__ import annotations

import math

import torch

from uvm.core.device import devices_match
from uvm.core.exceptions import UVMConfigError, UVMDeviceError, UVMShapeError
from uvm.core.parameter import UVMParameter


def _unwrap_tensor(target: UVMParameter | torch.Tensor) -> torch.Tensor:
    if isinstance(target, UVMParameter):
        return target.data
    if isinstance(target, torch.Tensor):
        return target
    raise UVMConfigError(
        f"Initializer expected UVMParameter or torch.Tensor, got {type(target).__name__}."
    )


def _validate_generator(
    generator: torch.Generator | None,
    tensor: torch.Tensor,
) -> torch.Generator | None:
    if generator is None:
        return None
    if not isinstance(generator, torch.Generator):
        raise UVMConfigError(
            f"generator must be a torch.Generator or None, got {type(generator).__name__}."
        )
    if not devices_match(generator.device, tensor.device):
        raise UVMDeviceError(
            f"Generator device ({generator.device}) does not match target tensor device "
            f"({tensor.device})."
        )
    return generator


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


def _validate_finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UVMConfigError(f"{name} must be a finite real number, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise UVMConfigError(f"{name} must be finite (no NaN/Inf), got {value!r}.")
    return fval


def _resolve_gain(nonlinearity: str, a: float = 0.0) -> float:
    slope = _validate_finite_float(a, "a")
    if not isinstance(nonlinearity, str):
        raise UVMConfigError(
            f"nonlinearity must be a str, got {type(nonlinearity).__name__}."
        )
    key = nonlinearity.strip().lower()
    if key in {"linear", "conv1d", "conv2d", "conv3d", "sigmoid"}:
        return 1.0
    if key == "tanh":
        return 5.0 / 3.0
    if key == "relu":
        return math.sqrt(2.0)
    if key == "leaky_relu":
        return math.sqrt(2.0 / (1.0 + slope * slope))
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


def constant_(target: UVMParameter | torch.Tensor, value: float) -> torch.Tensor:
    """Fill target tensor in-place with finite scalar ``value``."""
    fval = _validate_finite_float(value, "value")
    tensor = _unwrap_tensor(target)
    with torch.no_grad():
        return tensor.fill_(fval)


def uniform_(
    target: UVMParameter | torch.Tensor,
    a: float = 0.0,
    b: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Fill target tensor in-place from Uniform(a, b)."""
    low = _validate_finite_float(a, "a")
    high = _validate_finite_float(b, "b")
    if low > high:
        raise UVMConfigError(f"uniform_ requires a <= b, got a={a}, b={b}.")
    tensor = _unwrap_tensor(target)
    gen = _validate_generator(generator, tensor)
    with torch.no_grad():
        return tensor.uniform_(low, high, generator=gen)


def normal_(
    target: UVMParameter | torch.Tensor,
    mean: float = 0.0,
    std: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Fill target tensor in-place from Normal(mean, std^2)."""
    mean_val = _validate_finite_float(mean, "mean")
    std_val = _validate_finite_float(std, "std")
    if std_val < 0.0:
        raise UVMConfigError(f"normal_ requires std >= 0, got std={std}.")
    tensor = _unwrap_tensor(target)
    gen = _validate_generator(generator, tensor)
    with torch.no_grad():
        return tensor.normal_(mean=mean_val, std=std_val, generator=gen)


def xavier_uniform_(
    target: UVMParameter | torch.Tensor,
    gain: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Initialize target tensor with Glorot/Xavier uniform distribution."""
    gain_val = _validate_finite_float(gain, "gain")
    if gain_val <= 0.0:
        raise UVMConfigError(f"xavier_uniform_ requires gain > 0, got gain={gain}.")
    tensor = _unwrap_tensor(target)
    gen = _validate_generator(generator, tensor)
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    std = gain_val * math.sqrt(2.0 / float(fan_in + fan_out))
    bound = math.sqrt(3.0) * std
    with torch.no_grad():
        return tensor.uniform_(-bound, bound, generator=gen)


def xavier_normal_(
    target: UVMParameter | torch.Tensor,
    gain: float = 1.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Initialize target tensor with Glorot/Xavier normal distribution."""
    gain_val = _validate_finite_float(gain, "gain")
    if gain_val <= 0.0:
        raise UVMConfigError(f"xavier_normal_ requires gain > 0, got gain={gain}.")
    tensor = _unwrap_tensor(target)
    gen = _validate_generator(generator, tensor)
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    std = gain_val * math.sqrt(2.0 / float(fan_in + fan_out))
    with torch.no_grad():
        return tensor.normal_(mean=0.0, std=std, generator=gen)


def kaiming_uniform_(
    target: UVMParameter | torch.Tensor,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Initialize target tensor with He/Kaiming uniform distribution."""
    tensor = _unwrap_tensor(target)
    gen = _validate_generator(generator, tensor)
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    if not isinstance(mode, str):
        raise UVMConfigError(f"mode must be 'fan_in' or 'fan_out', got {mode!r}.")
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
        return tensor.uniform_(-bound, bound, generator=gen)


def kaiming_normal_(
    target: UVMParameter | torch.Tensor,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Initialize target tensor with He/Kaiming normal distribution."""
    tensor = _unwrap_tensor(target)
    gen = _validate_generator(generator, tensor)
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    if not isinstance(mode, str):
        raise UVMConfigError(f"mode must be 'fan_in' or 'fan_out', got {mode!r}.")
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
        return tensor.normal_(mean=0.0, std=std, generator=gen)
