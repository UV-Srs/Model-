"""UVMParameter abstraction decoupling model weights from torch.nn.Parameter.

Purpose:
    Own trainable tensor metadata, leaf lifecycle, gradient clearing, and device/dtype
    migration independently of ``torch.nn.Parameter``.

Public Interfaces:
    ``UVMParameter(data, requires_grad=True)`` exposing ``.data``, ``.grad``,
    ``.requires_grad``, ``.shape``, ``.dtype``, ``.device``, ``numel()``,
    ``zero_grad()``, and ``to()``.

Dependencies:
    ``torch``, ``uvm.core.device``, ``uvm.core.exceptions``.

Error Conditions:
    Raises ``UVMConfigError`` on non-tensor values or non-floating dtypes when
    ``requires_grad=True``.

Known Limitations:
    Backward gradient storage relies on ``torch.Tensor.grad`` / PyTorch autograd in ``v0.1.0``.
"""

from __future__ import annotations

import torch

from uvm.core.device import normalize_device, resolve_device
from uvm.core.exceptions import UVMConfigError, UVMDeviceError


class UVMParameter:
    """Trainable tensor parameter managed by UVM modules and optimizers.

    ``UVMParameter`` intentionally does not inherit from ``torch.nn.Parameter`` so
    UVM owns parameter validation, metadata, device migration, and future custom
    autograd transitions behind a stable contract.
    """

    def __init__(self, data: torch.Tensor, requires_grad: bool = True) -> None:
        """Initialize a UVM parameter from a tensor.

        Args:
            data: Backing tensor. Must be floating-point when ``requires_grad=True``.
            requires_grad: Whether gradients should be tracked for this parameter.

        Raises:
            UVMConfigError: If ``data`` is not a ``torch.Tensor`` or is non-floating when
                ``requires_grad=True``.
        """
        if not isinstance(data, torch.Tensor):
            raise UVMConfigError(
                f"UVMParameter data must be a torch.Tensor, got {type(data).__name__}."
            )
        if requires_grad and not data.is_floating_point():
            raise UVMConfigError(
                f"Trainable UVMParameter requires a floating-point dtype, got {data.dtype}."
            )
        # Own a detached leaf tensor so PyTorch autograd tracks parameter gradients cleanly.
        tensor = data if data.is_leaf else data.detach()
        tensor.requires_grad_(requires_grad)
        self._data: torch.Tensor = tensor

    @property
    def data(self) -> torch.Tensor:
        """Return the underlying tensor."""
        return self._data

    @data.setter
    def data(self, new_data: torch.Tensor) -> None:
        if not isinstance(new_data, torch.Tensor):
            raise UVMConfigError(
                f"UVMParameter.data must be a torch.Tensor, got {type(new_data).__name__}."
            )
        if self._data.requires_grad and not new_data.is_floating_point():
            raise UVMConfigError(
                f"Trainable UVMParameter requires a floating-point dtype, got {new_data.dtype}."
            )
        req_grad = self._data.requires_grad
        tensor = new_data if new_data.is_leaf else new_data.detach()
        tensor.requires_grad_(req_grad)
        self._data = tensor

    @property
    def grad(self) -> torch.Tensor | None:
        """Return accumulated gradient tensor, or ``None`` if unset."""
        return self._data.grad

    @grad.setter
    def grad(self, value: torch.Tensor | None) -> None:
        self._data.grad = value

    @property
    def requires_grad(self) -> bool:
        """Return whether gradient tracking is enabled."""
        return bool(self._data.requires_grad)

    @requires_grad.setter
    def requires_grad(self, value: bool) -> None:
        if value and not self._data.is_floating_point():
            raise UVMConfigError(
                f"Trainable UVMParameter requires a floating-point dtype, got {self._data.dtype}."
            )
        self._data.requires_grad_(bool(value))

    @property
    def shape(self) -> torch.Size:
        """Return the tensor shape."""
        return self._data.shape

    @property
    def dtype(self) -> torch.dtype:
        """Return the tensor dtype."""
        return self._data.dtype

    @property
    def device(self) -> torch.device:
        """Return the tensor device."""
        return self._data.device

    def numel(self) -> int:
        """Return total number of scalar elements in the parameter."""
        return int(self._data.numel())

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear the stored gradient.

        Args:
            set_to_none: If ``True``, sets ``grad`` to ``None``; otherwise zeros in-place.
        """
        if set_to_none:
            self._data.grad = None
        elif self._data.grad is not None:
            self._data.grad.zero_()

    def to(
        self,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
        non_blocking: bool = False,
    ) -> UVMParameter:
        """Move and/or cast the parameter as a leaf tensor, preserving no-ops."""
        target_device = (
            resolve_device(device) if device is not None else normalize_device(self._data.device)
        )
        target_dtype = dtype if dtype is not None else self._data.dtype
        if self._data.requires_grad and not target_dtype.is_floating_point:
            raise UVMConfigError(
                f"Cannot cast trainable parameter to non-floating dtype {target_dtype}."
            )
        current_device = normalize_device(self._data.device)
        if target_device == current_device and target_dtype == self._data.dtype:
            return self
        try:
            moved = self._data.detach().to(
                device=target_device,
                dtype=target_dtype,
                non_blocking=non_blocking,
            )
        except torch.cuda.OutOfMemoryError as exc:
            raise UVMDeviceError(
                f"CUDA out of memory moving parameter {tuple(self._data.shape)} to "
                f"{target_device}: {exc}"
            ) from exc
        except RuntimeError as exc:
            raise UVMDeviceError(
                f"Failed to move parameter {tuple(self._data.shape)} to {target_device}: {exc}"
            ) from exc
        moved.requires_grad_(self._data.requires_grad)
        self._data = moved
        return self

    def __repr__(self) -> str:
        return (
            f"UVMParameter(shape={tuple(self._data.shape)}, "
            f"dtype={self._data.dtype}, device={self._data.device}, "
            f"requires_grad={self._data.requires_grad})"
        )
