"""Explicit runtime resource ownership, lifecycle state, and scope tracking (IMI-3).

Purpose:
    Own and validate the runtime objects bound to a single ``ModelInstance``
    (``UVMModule``, optional ``Optimizer`` / ``LRScheduler``, ``TrainableTaskProtocol``,
    ``ScopedRNGContext``, and workspace OS lock leases), enforce lifecycle states,
    prevent cross-instance aliasing without module-global mutable state, and release
    all locks cleanly on errors or closure.

Public Interfaces:
    - ``InstanceLifecycle``
    - ``ScopeCoordinator``
    - ``InstanceScope``

Dependencies:
    ``threading``, ``enum``, ``pathlib``, ``torch``, ``uvm.core.*``,
    ``uvm.training.optimizers``, ``uvm.training.schedulers``, ``uvm.instances.locks``.

Error Conditions:
    Raises ``UVMConfigError`` on use-after-close, ``FAILED`` state usage, or invalid
    resource ownership/aliasing; raises ``UVMDeviceError`` on split-device runtime
    state; raises ``UVMConcurrencyError`` on duplicate active writable workspace claims.
"""

from __future__ import annotations

import threading
from enum import StrEnum
from pathlib import Path
from typing import Any

import torch

from uvm.core.contracts import TrainableTaskProtocol
from uvm.core.device import devices_match, normalize_device
from uvm.core.exceptions import UVMConfigError, UVMDeviceError
from uvm.core.module import UVMModule
from uvm.core.parameter import UVMParameter
from uvm.core.reproducibility import ScopedRNGContext
from uvm.instances.locks import ReaderPinLease, UVMConcurrencyError, WriterAdmissionLease
from uvm.training.optimizers import Optimizer
from uvm.training.schedulers import LRScheduler


class InstanceLifecycle(StrEnum):
    """Explicit lifecycle states of a runtime ``ModelInstance``."""

    INITIALIZED = "initialized"
    TRAINING = "training"
    PAUSED = "paused"
    EVALUATED = "evaluated"
    FAILED = "failed"
    CLOSED = "closed"


def _collect_model_inventory(
    model: UVMModule,
) -> tuple[dict[int, UVMParameter], list[torch.Tensor], torch.device]:
    if not isinstance(model, UVMModule):
        raise UVMConfigError(f"model must be a UVMModule instance, got {type(model).__name__}.")
    param_map: dict[int, UVMParameter] = {}
    tensors: list[torch.Tensor] = []
    detected_device: torch.device | None = None

    for pname, param in model.named_parameters():
        if not isinstance(param, UVMParameter):
            raise UVMConfigError(
                f"Parameter {pname!r} is not a UVMParameter: {type(param).__name__}."
            )
        t = param.data
        if t.is_meta or t.layout != torch.strided:
            raise UVMConfigError(
                f"Unsupported tensor layout/meta on parameter {pname!r}: "
                f"layout={t.layout}, is_meta={t.is_meta}."
            )
        dev = normalize_device(t.device)
        if detected_device is None:
            detected_device = dev
        elif not devices_match(dev, detected_device):
            raise UVMDeviceError(
                f"Split device detected in model parameters: parameter {pname!r} is on "
                f"{dev}, expected {detected_device}."
            )
        param_map[id(param)] = param
        tensors.append(t)

    for bname, buf in model.named_buffers():
        if not isinstance(buf, torch.Tensor):
            raise UVMConfigError(f"Buffer {bname!r} is not a torch.Tensor.")
        if buf.is_meta or buf.layout != torch.strided:
            raise UVMConfigError(
                f"Unsupported tensor layout/meta on buffer {bname!r}: "
                f"layout={buf.layout}, is_meta={buf.is_meta}."
            )
        dev = normalize_device(buf.device)
        if detected_device is None:
            detected_device = dev
        elif not devices_match(dev, detected_device):
            raise UVMDeviceError(
                f"Split device detected in model buffers: buffer {bname!r} is on "
                f"{dev}, expected {detected_device}."
            )
        tensors.append(buf)

    resolved_dev = detected_device if detected_device is not None else torch.device("cpu")
    return param_map, tensors, resolved_dev


def _validate_optimizer_and_collect_tensors(
    optimizer: Optimizer | None,
    scheduler: LRScheduler | None,
    model_param_ids: set[int],
    expected_device: torch.device,
) -> list[torch.Tensor]:
    if scheduler is not None:
        if not isinstance(scheduler, LRScheduler):
            raise UVMConfigError(
                f"scheduler must be an LRScheduler or None, got {type(scheduler).__name__}."
            )
        if optimizer is None:
            raise UVMConfigError("Cannot bind an LRScheduler without an Optimizer.")
        if scheduler.optimizer is not optimizer:
            raise UVMConfigError(
                "scheduler.optimizer does not reference this instance's optimizer."
            )

    if optimizer is None:
        return []
    if not isinstance(optimizer, Optimizer):
        raise UVMConfigError(
            f"optimizer must be a UVM Optimizer or None, got {type(optimizer).__name__}."
        )

    for param in optimizer.params:
        if id(param) not in model_param_ids:
            raise UVMConfigError(
                "Optimizer contains a UVMParameter that does not belong to this instance's model."
            )
    for g_idx, group in enumerate(optimizer.param_groups):
        for param in group.get("params", ()):
            if id(param) not in model_param_ids:
                raise UVMConfigError(
                    f"Optimizer param_groups[{g_idx}] references a parameter outside this model."
                )

    opt_tensors: list[torch.Tensor] = []
    for p_idx, entry in optimizer.state.items():
        if not isinstance(entry, dict):
            continue
        for key, val in entry.items():
            if not isinstance(val, torch.Tensor):
                continue
            if val.is_meta or val.layout != torch.strided:
                raise UVMConfigError(
                    f"Unsupported optimizer state tensor layout/meta at state[{p_idx}][{key!r}]."
                )
            dev = normalize_device(val.device)
            if not devices_match(dev, expected_device):
                raise UVMDeviceError(
                    f"Split device in optimizer state[{p_idx}][{key!r}]: on {dev}, "
                    f"expected {expected_device}."
                )
            opt_tensors.append(val)
    return opt_tensors


def _storage_keys(tensors: list[torch.Tensor]) -> set[tuple[str, int, int]]:
    keys: set[tuple[str, int, int]] = set()
    for t in tensors:
        if t.numel() == 0:
            continue
        try:
            stor = t.untyped_storage()
            ptr = int(stor.data_ptr())
            nbytes = int(stor.nbytes())
        except (AttributeError, RuntimeError, TypeError, ValueError, OSError) as exc:
            raise UVMConfigError(
                f"Failed to inspect tensor storage on device {t.device} for alias detection: {exc}"
            ) from exc
        if ptr <= 0 or nbytes <= 0:
            raise UVMConfigError(
                f"Tensor storage inspection returned invalid identity (data_ptr={ptr}, "
                f"nbytes={nbytes}) for non-empty tensor of shape {tuple(t.shape)}."
            )
        dev = normalize_device(t.device)
        keys.add((f"{dev.type}:{dev.index}", ptr, nbytes))
    return keys


class ScopeCoordinator:
    """Thread-safe local tracker preventing resource aliasing across open instances.

    Maintained explicitly per ``ModelInstanceFactory`` (or passed directly by callers)
    to avoid global mutable state while catching accidental sharing of models,
    parameters, storages, optimizers, schedulers, tasks, or duplicate writable sessions.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._writable_workspaces: dict[Path, int] = {}
        self._claimed_objects: dict[int, int] = {}
        self._claimed_storages: dict[tuple[str, int, int], int] = {}
        self._scope_claims: dict[int, tuple[Path | None, set[int], set[tuple[str, int, int]]]] = {}

    def _check_conflicts_locked(
        self,
        *,
        sid: int | None,
        ws_key: Path | None,
        object_ids: set[int],
        storage_keys: set[tuple[str, int, int]],
    ) -> None:
        if ws_key is not None:
            existing_sid = self._writable_workspaces.get(ws_key)
            if existing_sid is not None and existing_sid != sid:
                raise UVMConcurrencyError(
                    f"Writable ModelInstance already open for workspace {ws_key}."
                )
        for oid in object_ids:
            holder = self._claimed_objects.get(oid)
            if holder is not None and holder != sid:
                raise UVMConfigError(
                    "Runtime resource aliasing rejected: model/parameter/optimizer/scheduler/"
                    "task object is already owned by another open ModelInstance."
                )
        for skey in storage_keys:
            holder = self._claimed_storages.get(skey)
            if holder is not None and holder != sid:
                raise UVMConfigError(
                    "Tensor storage aliasing rejected: parameter/buffer/optimizer storage "
                    "is already owned by another open ModelInstance."
                )

    def assert_unclaimed(
        self,
        *,
        model: UVMModule,
        optimizer: Optimizer | None = None,
        scheduler: LRScheduler | None = None,
        task: TrainableTaskProtocol | None = None,
    ) -> None:
        """Validate runtime objects and ensure none alias an existing open scope."""
        param_map, model_tensors, model_dev = _collect_model_inventory(model)
        param_ids = set(param_map.keys())
        opt_tensors = _validate_optimizer_and_collect_tensors(
            optimizer, scheduler, param_ids, model_dev
        )
        object_ids: set[int] = {id(model)} | param_ids
        if optimizer is not None:
            object_ids.add(id(optimizer))
        if scheduler is not None:
            object_ids.add(id(scheduler))
        if task is not None:
            object_ids.add(id(task))
        storages = _storage_keys(model_tensors + opt_tensors)
        with self._lock:
            self._check_conflicts_locked(
                sid=None,
                ws_key=None,
                object_ids=object_ids,
                storage_keys=storages,
            )

    def register(
        self,
        scope: InstanceScope,
        *,
        object_ids: set[int],
        storage_keys: set[tuple[str, int, int]],
    ) -> None:
        """Claim exclusive object/storage ownership for ``scope`` atomically."""
        sid = id(scope)
        ws_key = scope.workspace_root.resolve() if not scope.read_only else None
        with self._lock:
            self._check_conflicts_locked(
                sid=sid,
                ws_key=ws_key,
                object_ids=object_ids,
                storage_keys=storage_keys,
            )
            self._release_locked(sid)
            if ws_key is not None:
                self._writable_workspaces[ws_key] = sid
            for oid in object_ids:
                self._claimed_objects[oid] = sid
            for skey in storage_keys:
                self._claimed_storages[skey] = sid
            self._scope_claims[sid] = (ws_key, set(object_ids), set(storage_keys))

    def unregister(self, scope: InstanceScope) -> None:
        """Release all claims held by ``scope`` idempotently."""
        with self._lock:
            self._release_locked(id(scope))

    def _release_locked(self, sid: int) -> None:
        prev = self._scope_claims.pop(sid, None)
        if prev is None:
            return
        ws_key, prev_objs, prev_stors = prev
        if ws_key is not None and self._writable_workspaces.get(ws_key) == sid:
            self._writable_workspaces.pop(ws_key, None)
        for oid in prev_objs:
            if self._claimed_objects.get(oid) == sid:
                self._claimed_objects.pop(oid, None)
        for skey in prev_stors:
            if self._claimed_storages.get(skey) == sid:
                self._claimed_storages.pop(skey, None)


class InstanceScope:
    """Explicit lifecycle and resource-ownership guard for a single ``ModelInstance``."""

    def __init__(
        self,
        *,
        model_id: str,
        workspace_root: Path,
        model: UVMModule,
        rng_context: ScopedRNGContext,
        optimizer: Optimizer | None = None,
        scheduler: LRScheduler | None = None,
        task: TrainableTaskProtocol | None = None,
        writer_lease: WriterAdmissionLease | None = None,
        pin_lease: ReaderPinLease | None = None,
        read_only: bool = False,
        coordinator: ScopeCoordinator | None = None,
    ) -> None:
        if not isinstance(rng_context, ScopedRNGContext):
            raise UVMConfigError(
                f"rng_context must be ScopedRNGContext, got {type(rng_context).__name__}."
            )
        if task is not None and not isinstance(task, TrainableTaskProtocol):
            raise UVMConfigError(
                f"task must satisfy TrainableTaskProtocol, got {type(task).__name__}."
            )
        if read_only and writer_lease is not None:
            raise UVMConfigError("Read-only InstanceScope cannot hold a WriterAdmissionLease.")
        if not read_only and writer_lease is None:
            raise UVMConfigError("Writable InstanceScope requires an active WriterAdmissionLease.")
        if writer_lease is not None and writer_lease.ws_dir != workspace_root:
            raise UVMConfigError(
                f"writer_lease target {writer_lease.ws_dir} does not match {workspace_root}."
            )

        self.model_id = model_id
        self.workspace_root = workspace_root
        self.read_only = read_only
        self._model = model
        self._optimizer = optimizer
        self._scheduler = scheduler
        self._task = task
        self._rng_context = rng_context
        self._writer_lease = writer_lease
        self._pin_lease = pin_lease
        self._coordinator = coordinator
        self._lifecycle = InstanceLifecycle.INITIALIZED
        self._failure_reason: str | None = None
        self._owned_param_ids: set[int] = set()

        try:
            self._validate_and_claim(expected_param_ids=None)
        except Exception:
            self.close()
            raise

    @property
    def lifecycle(self) -> InstanceLifecycle:
        return self._lifecycle

    @property
    def is_closed(self) -> bool:
        return self._lifecycle == InstanceLifecycle.CLOSED

    @property
    def is_failed(self) -> bool:
        return self._lifecycle == InstanceLifecycle.FAILED

    @property
    def failure_reason(self) -> str | None:
        return self._failure_reason

    @property
    def writer_lease(self) -> WriterAdmissionLease | None:
        return self._writer_lease

    def set_lifecycle(self, state: InstanceLifecycle) -> None:
        if self.is_closed:
            raise UVMConfigError(f"ModelInstance {self.model_id!r} is closed.")
        if self.is_failed and state != InstanceLifecycle.CLOSED:
            raise UVMConfigError(
                f"ModelInstance {self.model_id!r} is in FAILED state ({self._failure_reason}); "
                "close it cleanly before reopening."
            )
        self._lifecycle = state

    def require_open(self) -> None:
        if self.is_closed:
            raise UVMConfigError(f"ModelInstance {self.model_id!r} has been closed.")

    def require_usable(self) -> None:
        self.require_open()
        if self.is_failed:
            raise UVMConfigError(
                f"ModelInstance {self.model_id!r} is in FAILED state ({self._failure_reason})."
            )

    def require_writable(self) -> WriterAdmissionLease:
        self.require_usable()
        if self.read_only or self._writer_lease is None or self._writer_lease._closed:
            raise UVMConfigError(
                f"ModelInstance {self.model_id!r} is read-only or lacks an active writer lease."
            )
        return self._writer_lease

    def _validate_and_claim(self, *, expected_param_ids: set[int] | None) -> torch.device:
        param_map, model_tensors, model_dev = _collect_model_inventory(self._model)
        param_ids = set(param_map.keys())
        if expected_param_ids is not None and param_ids != expected_param_ids:
            raise UVMConfigError(
                f"UVMParameter object identity changed unexpectedly on {self.model_id!r}."
            )
        opt_tensors = _validate_optimizer_and_collect_tensors(
            self._optimizer, self._scheduler, param_ids, model_dev
        )
        self._owned_param_ids = param_ids

        object_ids: set[int] = {id(self._model)} | param_ids
        if self._optimizer is not None:
            object_ids.add(id(self._optimizer))
        if self._scheduler is not None:
            object_ids.add(id(self._scheduler))
        if self._task is not None:
            object_ids.add(id(self._task))

        storages = _storage_keys(model_tensors + opt_tensors)
        if self._coordinator is not None:
            self._coordinator.register(self, object_ids=object_ids, storage_keys=storages)
        return model_dev

    def refresh_ownership(self, expected_device: torch.device | None = None) -> torch.device:
        """Re-verify parameter identities, uniform device placement, and storage ownership."""
        self.require_usable()
        actual_dev = self._validate_and_claim(expected_param_ids=self._owned_param_ids)
        if expected_device is not None and not devices_match(actual_dev, expected_device):
            raise UVMDeviceError(
                f"ModelInstance {self.model_id!r} device mismatch: tensors on {actual_dev}, "
                f"expected {expected_device}."
            )
        return actual_dev

    def mark_failed(self, reason: str) -> None:
        if not self.is_closed:
            self._lifecycle = InstanceLifecycle.FAILED
            self._failure_reason = reason

    def close(self) -> None:
        """Idempotently release coordinator claims and workspace lock leases."""
        if self.is_closed:
            return
        self._lifecycle = InstanceLifecycle.CLOSED
        first_exc: Exception | None = None
        if self._coordinator is not None:
            try:
                self._coordinator.unregister(self)
            except Exception as exc:
                first_exc = exc
        if self._writer_lease is not None:
            try:
                self._writer_lease.release()
            except Exception as exc:
                if first_exc is None:
                    first_exc = exc
            finally:
                self._writer_lease = None
        if self._pin_lease is not None:
            try:
                self._pin_lease.release()
            except Exception as exc:
                if first_exc is None:
                    first_exc = exc
            finally:
                self._pin_lease = None
        if first_exc is not None:
            raise first_exc

    def __enter__(self) -> InstanceScope:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
