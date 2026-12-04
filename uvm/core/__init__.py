"""Core UVM engine abstractions: parameters, modules, devices, seeds, and exceptions."""

from __future__ import annotations

from uvm.core.device import ensure_same_device, get_device_info, is_cuda_available, resolve_device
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
    "ensure_same_device",
    "generate_model_id",
    "get_device_info",
    "is_cuda_available",
    "parse_pair",
    "resolve_device",
    "set_seed",
]
