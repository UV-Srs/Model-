"""Device resolution and accelerator validation utilities.

Purpose:
    Centralize CPU and CUDA device selection and verify cross-tensor device parity.

Public Interfaces:
    ``is_cuda_available``, ``resolve_device``, ``get_device_info``, ``ensure_same_device``.

Inputs & Outputs:
    Accepts ``str | torch.device | None`` specs (``"auto"``, ``"cpu"``, ``"cuda[:idx]"``)
    and returns validated ``torch.device`` instances or metadata dictionaries.

Dependencies:
    ``platform``, ``torch``, ``uvm.core.exceptions``.

Error Conditions:
    Raises ``UVMDeviceError`` on invalid specs, unavailable CUDA hardware, out-of-range
    CUDA indices, unsupported device types, or mismatched tensor devices.

Known Limitations:
    Only ``cpu`` and ``cuda`` backends are supported in ``v0.1.0``.
"""

from __future__ import annotations

import platform
from typing import Any

import torch

from uvm.core.exceptions import UVMDeviceError


def is_cuda_available() -> bool:
    """Return True if a compatible CUDA device is available to PyTorch."""
    return bool(torch.cuda.is_available())


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve and validate a target execution device.

    Args:
        device: Target device specification. ``None`` or ``"auto"`` selects CUDA if
            available and falls back to CPU. Explicit ``"cpu"`` or ``"cuda[:index]"``
            requests are validated strictly.

    Returns:
        Validated ``torch.device`` instance.

    Raises:
        UVMDeviceError: If the device specification is unsupported, malformed, or
            explicitly requests CUDA when no compatible CUDA device is available.
    """
    if device is None or (isinstance(device, str) and device.strip().lower() == "auto"):
        return torch.device("cuda") if is_cuda_available() else torch.device("cpu")

    if isinstance(device, str):
        spec = device.strip()
        if not spec:
            raise UVMDeviceError("Device string cannot be empty.")
        try:
            target = torch.device(spec)
        except (RuntimeError, ValueError) as exc:
            raise UVMDeviceError(f"Invalid device specification {device!r}: {exc}") from exc
    elif isinstance(device, torch.device):
        target = device
    else:
        raise UVMDeviceError(
            f"Unsupported device type {type(device).__name__}; expected str, torch.device, or None."
        )

    if target.type == "cpu":
        return torch.device("cpu")

    if target.type == "cuda":
        if not is_cuda_available():
            raise UVMDeviceError(
                f"CUDA device {target} requested, but torch.cuda.is_available() is False."
            )
        device_count = torch.cuda.device_count()
        if target.index is not None and not (0 <= target.index < device_count):
            raise UVMDeviceError(
                f"CUDA device index {target.index} out of range (available count: {device_count})."
            )
        return target

    raise UVMDeviceError(
        f"Unsupported device type {target.type!r}; UVM currently supports 'cpu' and 'cuda'."
    )


def get_device_info(device: str | torch.device | None = None) -> dict[str, Any]:
    """Return hardware and runtime metadata for the resolved device."""
    resolved = resolve_device(device)
    info: dict[str, Any] = {
        "device": str(resolved),
        "device_type": resolved.type,
        "cuda_available": is_cuda_available(),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    if resolved.type == "cuda":
        index = 0 if resolved.index is None else resolved.index
        info["cuda_version"] = torch.version.cuda
        info["device_name"] = torch.cuda.get_device_name(index)
    return info


def ensure_same_device(*tensors: torch.Tensor) -> torch.device:
    """Validate that one or more tensors reside on the same device.

    Args:
        *tensors: Tensors whose devices must match.

    Returns:
        The common ``torch.device``.

    Raises:
        UVMDeviceError: If no tensors are given or any tensors reside on different devices.
    """
    if not tensors:
        raise UVMDeviceError("ensure_same_device requires at least one tensor.")
    expected = tensors[0].device
    for idx, tensor in enumerate(tensors[1:], start=1):
        if tensor.device != expected:
            raise UVMDeviceError(
                f"Device mismatch: tensor 0 is on {expected}, but tensor {idx} is on "
                f"{tensor.device}."
            )
    return expected
