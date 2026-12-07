"""Device resolution, normalization, CUDA telemetry, and safe transfer utilities.

Purpose:
    Centralize CPU and CUDA device selection, canonical device normalization
    (mapping ``cuda`` to ``cuda:<current_device>`` when CUDA is available),
    model/tensor device consistency checks, CUDA memory telemetry, optional CPU
    fallback, and OOM-safe tensor/module transfers.

Public Interfaces:
    ``is_cuda_available``, ``normalize_device``, ``devices_match``,
    ``resolve_device``, ``get_device_info``, ``ensure_same_device``,
    ``get_cuda_memory_stats``, ``reset_cuda_peak_memory_stats``, ``empty_cuda_cache``,
    ``get_module_device``, ``ensure_module_device``,
    ``ensure_model_and_tensors_on_same_device``, ``move_to_device``,
    ``move_batch_to_device``.

Inputs & Outputs:
    Accepts ``str | torch.device | None`` specs (``"auto"``, ``"cpu"``, ``"cuda[:idx]"``)
    and returns canonical ``torch.device`` instances, telemetry dicts, or transferred
    objects.

Dependencies:
    ``platform``, ``typing``, ``torch``, ``uvm.core.exceptions``.

Error Conditions:
    Raises ``UVMDeviceError`` on invalid specs, unavailable CUDA hardware (unless
    ``allow_cpu_fallback=True``), out-of-range CUDA indices, unsupported device types,
    cross-device tensor/module mismatches, or CUDA out-of-memory failures.

Known Limitations:
    Only ``cpu`` and ``cuda`` backends are supported. CUDA memory stats require an
    active CUDA-capable PyTorch build and hardware.
"""

from __future__ import annotations

import platform
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypeVar, cast

import torch

from uvm.core.exceptions import UVMDeviceError

if TYPE_CHECKING:
    from uvm.core.module import UVMModule

T = TypeVar("T")


def is_cuda_available() -> bool:
    """Return True if a compatible CUDA device is available to PyTorch."""
    return bool(torch.cuda.is_available())


def _parse_device_spec(device: str | torch.device) -> torch.device:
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

    if target.type not in {"cpu", "cuda"}:
        raise UVMDeviceError(
            f"Unsupported device type {target.type!r}; UVM currently supports 'cpu' and 'cuda'."
        )
    return target


def normalize_device(device: str | torch.device) -> torch.device:
    """Normalize a CPU or CUDA device specification to its canonical ``torch.device``.

    - ``"cpu"`` / ``torch.device("cpu", ...)`` normalizes to ``torch.device("cpu")``.
    - ``"cuda"`` (with ``index is None``) normalizes to ``torch.device("cuda", current_device)``
      when CUDA is available, without altering the user's global active CUDA device.
    - Explicit ``"cuda:<idx>"`` preserves its requested index.
    """
    target = _parse_device_spec(device)
    if target.type == "cpu":
        return torch.device("cpu")
    if target.index is not None:
        return torch.device("cuda", target.index)
    if is_cuda_available():
        return torch.device("cuda", int(torch.cuda.current_device()))
    return torch.device("cuda")


def devices_match(lhs: str | torch.device, rhs: str | torch.device) -> bool:
    """Return True if two device specifications refer to the same canonical device."""
    return normalize_device(lhs) == normalize_device(rhs)


def resolve_device(
    device: str | torch.device | None = None,
    *,
    allow_cpu_fallback: bool = False,
) -> torch.device:
    """Resolve, validate, and normalize a target execution device.

    Args:
        device: Target device specification. ``None`` or ``"auto"`` selects the active
            CUDA device (canonicalized to ``cuda:<idx>``) if available, otherwise CPU.
            Explicit ``"cpu"`` or ``"cuda[:index]"`` requests are validated strictly
            unless ``allow_cpu_fallback=True``.
        allow_cpu_fallback: When ``True`` and an explicit CUDA request cannot be
            satisfied because CUDA is unavailable, falls back to ``torch.device("cpu")``
            instead of raising ``UVMDeviceError``.

    Returns:
        Canonical validated ``torch.device`` instance.

    Raises:
        UVMDeviceError: If the device specification is unsupported, malformed, or
            explicitly requests CUDA when unavailable (and ``allow_cpu_fallback=False``).
    """
    if device is None or (isinstance(device, str) and device.strip().lower() == "auto"):
        if is_cuda_available():
            return torch.device("cuda", int(torch.cuda.current_device()))
        return torch.device("cpu")

    target = _parse_device_spec(device)
    if target.type == "cpu":
        return torch.device("cpu")

    if not is_cuda_available():
        if allow_cpu_fallback:
            return torch.device("cpu")
        raise UVMDeviceError(
            f"CUDA device {target} requested, but torch.cuda.is_available() is False."
        )

    device_count = int(torch.cuda.device_count())
    if target.index is not None and not (0 <= target.index < device_count):
        raise UVMDeviceError(
            f"CUDA device index {target.index} out of range (available count: {device_count})."
        )
    return normalize_device(target)


def get_device_info(device: str | torch.device | None = None) -> dict[str, Any]:
    """Return hardware, CUDA build, and runtime metadata for the resolved device."""
    resolved = resolve_device(device)
    cudnn_avail = bool(torch.backends.cudnn.is_available())  # type: ignore[no-untyped-call]
    cudnn_ver = (
        torch.backends.cudnn.version()  # type: ignore[no-untyped-call]
        if cudnn_avail
        else None
    )
    info: dict[str, Any] = {
        "device": str(resolved),
        "device_type": resolved.type,
        "cuda_available": is_cuda_available(),
        "cuda_device_count": int(torch.cuda.device_count()) if is_cuda_available() else 0,
        "cuda_built_version": torch.version.cuda,
        "cudnn_available": cudnn_avail,
        "cudnn_version": cudnn_ver,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
    if resolved.type == "cuda":
        index = 0 if resolved.index is None else resolved.index
        props = torch.cuda.get_device_properties(index)
        info["cuda_version"] = torch.version.cuda
        info["device_name"] = torch.cuda.get_device_name(index)
        info["total_memory_bytes"] = int(props.total_memory)
        info["compute_capability"] = (int(props.major), int(props.minor))
        info["multi_processor_count"] = int(props.multi_processor_count)
    return info


def get_cuda_memory_stats(device: str | torch.device | None = None) -> dict[str, int]:
    """Return CUDA memory allocation and availability telemetry in bytes.

    Args:
        device: Target CUDA device specification. ``None``/``"auto"`` uses current CUDA
            device if available.

    Raises:
        UVMDeviceError: If CUDA is unavailable or a CPU device is specified.
    """
    resolved = resolve_device(device)
    if resolved.type != "cuda":
        raise UVMDeviceError(
            f"get_cuda_memory_stats requires a CUDA device, resolved {resolved}."
        )
    index = 0 if resolved.index is None else resolved.index
    free_bytes, total_bytes = torch.cuda.mem_get_info(index)
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated(index)),
        "reserved_bytes": int(torch.cuda.memory_reserved(index)),
        "max_allocated_bytes": int(torch.cuda.max_memory_allocated(index)),
        "free_bytes": int(free_bytes),
        "total_bytes": int(total_bytes),
    }


def reset_cuda_peak_memory_stats(device: str | torch.device | None = None) -> None:
    """Reset peak CUDA memory tracking counters if CUDA is available."""
    if not is_cuda_available():
        return
    resolved = resolve_device(device)
    if resolved.type == "cuda":
        index = 0 if resolved.index is None else resolved.index
        torch.cuda.reset_peak_memory_stats(index)


def empty_cuda_cache() -> None:
    """Release cached unused CUDA allocator blocks when CUDA is available."""
    if is_cuda_available():
        torch.cuda.empty_cache()


def ensure_same_device(*tensors: torch.Tensor) -> torch.device:
    """Validate that one or more tensors reside on the same canonical device.

    Args:
        *tensors: Tensors whose devices must match.

    Returns:
        The common canonical ``torch.device``.

    Raises:
        UVMDeviceError: If no tensors are given or any tensors reside on different devices.
    """
    if not tensors:
        raise UVMDeviceError("ensure_same_device requires at least one tensor.")
    expected = normalize_device(tensors[0].device)
    for idx, tensor in enumerate(tensors[1:], start=1):
        actual = normalize_device(tensor.device)
        if actual != expected:
            raise UVMDeviceError(
                f"Device mismatch: tensor 0 is on {expected}, but tensor {idx} is on {actual}."
            )
    return expected


def get_module_device(module: UVMModule) -> torch.device | None:
    """Return the canonical device of all parameters/buffers in ``module``, or ``None`` if empty.

    Raises:
        UVMDeviceError: If parameters or buffers are split across multiple devices.
    """
    devices: list[tuple[str, torch.device]] = [
        (f"param:{name}", normalize_device(param.device))
        for name, param in module.named_parameters()
    ]
    devices.extend(
        (f"buffer:{name}", normalize_device(buf.device))
        for name, buf in module.named_buffers()
    )
    if not devices:
        return None
    first_name, first_dev = devices[0]
    for entry_name, dev in devices[1:]:
        if dev != first_dev:
            raise UVMDeviceError(
                f"Module {type(module).__name__} has tensors on mixed devices: "
                f"{first_name} on {first_dev}, {entry_name} on {dev}."
            )
    return first_dev


def ensure_module_device(
    module: UVMModule,
    expected_device: str | torch.device | None = None,
) -> torch.device:
    """Validate that all parameters/buffers of ``module`` reside on one canonical device."""
    actual = get_module_device(module)
    if expected_device is None:
        return actual if actual is not None else resolve_device("auto")
    expected = resolve_device(expected_device)
    if actual is not None and actual != expected:
        raise UVMDeviceError(
            f"Module {type(module).__name__} is on {actual}, expected {expected}. "
            "Call model.to(device) first."
        )
    return expected


def ensure_model_and_tensors_on_same_device(
    module: UVMModule,
    *tensors: torch.Tensor,
) -> torch.device:
    """Validate that ``module`` and all provided ``tensors`` reside on the same device."""
    tensor_device = ensure_same_device(*tensors)
    module_device = get_module_device(module)
    if module_device is not None and module_device != tensor_device:
        raise UVMDeviceError(
            f"Device mismatch: module {type(module).__name__} is on {module_device}, "
            f"but input tensors are on {tensor_device}."
        )
    return tensor_device


def _move_object_to_resolved_device(
    obj: T,
    target: torch.device,
    *,
    non_blocking: bool,
) -> T:
    from uvm.core.module import UVMModule
    from uvm.core.parameter import UVMParameter

    try:
        if isinstance(obj, torch.Tensor):
            if normalize_device(obj.device) == target:
                return obj
            return cast(T, obj.to(device=target, non_blocking=non_blocking))
        if isinstance(obj, UVMParameter):
            return cast(T, obj.to(device=target, non_blocking=non_blocking))
        if isinstance(obj, UVMModule):
            return obj.to(device=target, non_blocking=non_blocking)
        if isinstance(obj, tuple):
            moved_tuple_items: list[Any] = [
                _move_object_to_resolved_device(item, target, non_blocking=non_blocking)
                for item in obj
            ]
            if hasattr(obj, "_fields"):
                namedtuple_ctor: Any = type(obj)
                return cast(T, namedtuple_ctor(*moved_tuple_items))
            return cast(T, tuple(moved_tuple_items))
        if isinstance(obj, list):
            moved_list_items: list[Any] = [
                _move_object_to_resolved_device(item, target, non_blocking=non_blocking)
                for item in obj
            ]
            return cast(T, moved_list_items)
        if isinstance(obj, Mapping):
            moved_mapping: dict[Any, Any] = {
                k: _move_object_to_resolved_device(v, target, non_blocking=non_blocking)
                for k, v in obj.items()
            }
            return cast(T, moved_mapping)
    except torch.cuda.OutOfMemoryError as exc:
        stats = get_cuda_memory_stats(target) if target.type == "cuda" else {}
        raise UVMDeviceError(
            f"CUDA out of memory while transferring {type(obj).__name__} to {target}: "
            f"{exc}. Memory stats: {stats}"
        ) from exc
    except RuntimeError as exc:
        raise UVMDeviceError(
            f"Device transfer of {type(obj).__name__} to {target} failed: {exc}"
        ) from exc
    return obj


def move_to_device(
    obj: T,
    device: str | torch.device | None = None,
    *,
    non_blocking: bool = False,
) -> T:
    """Safely transfer a tensor, parameter, module, or nested container to ``device``.

    Raises:
        UVMDeviceError: If the target device is invalid or CUDA memory allocation fails.
    """
    target = resolve_device(device)
    return _move_object_to_resolved_device(obj, target, non_blocking=non_blocking)


def move_batch_to_device(
    batch: T,
    device: str | torch.device | None = None,
    *,
    non_blocking: bool = False,
) -> T:
    """Recursively move tensors inside arbitrarily nested batch structures to ``device``.

    Supports ``torch.Tensor``, ``dict`` / ``Mapping``, ``list``, ``tuple``, and
    ``namedtuple`` containers while passing non-tensor metadata through untouched.
    """
    target = resolve_device(device)
    return _move_object_to_resolved_device(batch, target, non_blocking=non_blocking)
