"""Core UVM engine abstractions: parameters, modules, devices, seeds, and exceptions."""

from __future__ import annotations

from uvm.core.device import (
    devices_match,
    empty_cuda_cache,
    ensure_model_and_tensors_on_same_device,
    ensure_module_device,
    ensure_same_device,
    get_cuda_memory_stats,
    get_device_info,
    get_module_device,
    is_cuda_available,
    move_to_device,
    normalize_device,
    reset_cuda_peak_memory_stats,
    resolve_device,
)
from uvm.core.exceptions import (
    UVMCheckpointError,
    UVMConfigError,
    UVMDataValidationError,
    UVMDeviceError,
    UVMError,
    UVMExportError,
    UVMNumericalError,
    UVMShapeError,
)
from uvm.core.identity import generate_model_id
from uvm.core.module import UVMModule
from uvm.core.parameter import UVMParameter
from uvm.core.reproducibility import set_seed
from uvm.core.validation import assert_finite, parse_pair

__all__ = [
    "UVMCheckpointError",
    "UVMConfigError",
    "UVMDataValidationError",
    "UVMDeviceError",
    "UVMError",
    "UVMExportError",
    "UVMModule",
    "UVMNumericalError",
    "UVMParameter",
    "UVMShapeError",
    "assert_finite",
    "devices_match",
    "empty_cuda_cache",
    "ensure_model_and_tensors_on_same_device",
    "ensure_module_device",
    "ensure_same_device",
    "generate_model_id",
    "get_cuda_memory_stats",
    "get_device_info",
    "get_module_device",
    "is_cuda_available",
    "move_to_device",
    "normalize_device",
    "parse_pair",
    "reset_cuda_peak_memory_stats",
    "resolve_device",
    "set_seed",
]
