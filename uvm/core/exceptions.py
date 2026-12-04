"""Custom exception hierarchy for the UVM ecosystem.

Purpose:
    Provide explicit, domain-typed exceptions so validation, shape, device,
    data, checkpoint, export, and numerical failures always fail loudly.

Public Interfaces:
    ``UVMError``, ``UVMConfigError``, ``UVMShapeError``, ``UVMDataValidationError``,
    ``UVMDeviceError``, ``UVMCheckpointError``, ``UVMExportError``, ``UVMNumericalError``.

Dependencies:
    Standard library only.
"""

from __future__ import annotations


class UVMError(Exception):
    """Base exception for all UVM-specific errors."""


class UVMConfigError(UVMError):
    """Raised when configuration values, arguments, or schemas are invalid."""


class UVMShapeError(UVMError):
    """Raised when tensor ranks, channels, or spatial dimensions are incompatible."""


class UVMDataValidationError(UVMError):
    """Raised when dataset structures, files, or annotations fail validation."""


class UVMDeviceError(UVMError):
    """Raised when a requested device is invalid, unavailable, or mismatched."""


class UVMCheckpointError(UVMError):
    """Raised when checkpoint loading, saving, or state-dict matching fails."""


class UVMExportError(UVMError):
    """Raised when model export or ONNX numerical parity verification fails."""


class UVMNumericalError(UVMError):
    """Raised when NaN, Inf, or numerical instability is detected."""
