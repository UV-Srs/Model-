"""Cross-platform kernel advisory locks, pin protocol, and admission gates.

Purpose:
    Coordinate cooperative multi-process access across UVM model workspaces
    using advisory kernel locks (``LockFileEx`` on Windows; ``fcntl.flock`` on
    POSIX) without lock-order cycles or blocking recovery markers.

Lock Ordering & Non-Blocking Reverse-Probe Rule:
    Blocking acquisitions must follow ascending hierarchy ``L0 -> L1 -> L2 -> L3 -> L_eval``.
    Any reverse lock-order check (such as ``acquire_writer_admission`` acquiring
    ``L1`` before checking ``L0``, ``acquire_reader_pin`` or ``acquire_compaction_lock``
    acquiring ``L2`` before checking ``L0``, ``require_unlocked`` readers checking ``L1``
    under ``L2``, or ``probe_pins`` probing ``L3`` under ``L2``) MUST remain strictly
    non-blocking (``LOCK_NB`` / ``LOCKFILE_FAIL_IMMEDIATELY``) so no deadlock cycle
    can ever form.

Public Interfaces:
    - ``UVMConcurrencyError``
    - ``PinProbeSummary``
    - ``StagingCleanupReport``
    - ``WriterAdmissionLease``
    - ``ReaderPinLease``
    - ``GenerationLockLease``
    - ``RecoveryLease``
    - ``StagingLease``
    - ``EvaluationLockLease``
    - ``EvaluationPinProbeSummary``
    - ``EvaluationPinLease``
    - ``EvaluationStagingLease``
    - ``EvaluationStagingCleanupReport``
    - ``RegistryLockLease``
    - ``acquire_writer_admission``
    - ``acquire_reader_pin``
    - ``acquire_compaction_lock``
    - ``try_recovery_admission``
    - ``probe_pins``
    - ``acquire_staging_lease``
    - ``cleanup_stale_staging``
    - ``acquire_evaluation_lock``
    - ``acquire_evaluation_read_lock``
    - ``try_acquire_evaluation_lock``
    - ``acquire_evaluation_pin``
    - ``probe_evaluation_pins``
    - ``acquire_evaluation_staging_lease``
    - ``cleanup_stale_evaluation_staging``
    - ``acquire_registry_lock``

Dependencies:
    Standard library + ``uvm.core.exceptions``, ``uvm.instances._fs``, ``_proc``.

Error Conditions:
    Raises ``UVMConcurrencyError`` (subclass of ``UVMCheckpointError``) on lock
    contention, admission rejection, or invalid lock state. Ambiguous OS pin
    errors conservatively freeze generation deletion rather than deleting live
    or uncertain state.
"""

from __future__ import annotations

import errno
import json
import os
import random
import shutil
import sys
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, TypeVar

if sys.platform == "win32":
    import ctypes
    import ctypes.wintypes as wt
else:
    import fcntl

from uvm.core.exceptions import UVMCheckpointError, UVMConfigError
from uvm.instances._fs import idempotent_unlink, read_json_file, write_atomic_json
from uvm.instances._proc import current_process_identity

if sys.platform == "win32":
    _SENTINEL_OFFSET = 0x40000000
    _WIN_INVALID_HANDLE = ctypes.c_void_p(-1).value
    _WIN_GENERIC_READ = 0x80000000
    _WIN_GENERIC_WRITE = 0x40000000
    _WIN_SHARE_ALL = 0x00000007
    _WIN_CREATE_NEW = 1
    _WIN_OPEN_EXISTING = 3
    _WIN_OPEN_ALWAYS = 4
    _WIN_FILE_ATTRIBUTE_NORMAL = 0x00000080
    _WIN_LOCKFILE_FAIL_IMMEDIATELY = 0x00000001
    _WIN_LOCKFILE_EXCLUSIVE_LOCK = 0x00000002
    _WIN_ERROR_FILE_NOT_FOUND = 2
    _WIN_ERROR_PATH_NOT_FOUND = 3
    _WIN_ERROR_ACCESS_DENIED = 5
    _WIN_ERROR_FILE_EXISTS = 80
    _WIN_ERROR_SHARING_VIOLATION = 32
    _WIN_ERROR_LOCK_VIOLATION = 33
    _WIN_ERROR_ALREADY_EXISTS = 183
    _WIN_FILE_BEGIN = 0

    _k32_lock: Any | None = None

    class _WinOverlapped(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_size_t),
            ("InternalHigh", ctypes.c_size_t),
            ("Offset", wt.DWORD),
            ("OffsetHigh", wt.DWORD),
            ("hEvent", wt.HANDLE),
        ]

    def _get_lock_kernel32() -> Any:
        global _k32_lock
        if _k32_lock is None:
            lib = ctypes.WinDLL("kernel32", use_last_error=True)
            lib.CreateFileW.restype = wt.HANDLE
            lib.CreateFileW.argtypes = [
                wt.LPCWSTR,
                wt.DWORD,
                wt.DWORD,
                ctypes.c_void_p,
                wt.DWORD,
                wt.DWORD,
                wt.HANDLE,
            ]
            lib.LockFileEx.restype = wt.BOOL
            lib.LockFileEx.argtypes = [
                wt.HANDLE,
                wt.DWORD,
                wt.DWORD,
                wt.DWORD,
                wt.DWORD,
                ctypes.POINTER(_WinOverlapped),
            ]
            lib.UnlockFileEx.restype = wt.BOOL
            lib.UnlockFileEx.argtypes = [
                wt.HANDLE,
                wt.DWORD,
                wt.DWORD,
                wt.DWORD,
                ctypes.POINTER(_WinOverlapped),
            ]
            lib.SetFilePointerEx.restype = wt.BOOL
            lib.SetFilePointerEx.argtypes = [
                wt.HANDLE,
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_int64),
                wt.DWORD,
            ]
            lib.SetEndOfFile.restype = wt.BOOL
            lib.SetEndOfFile.argtypes = [wt.HANDLE]
            lib.WriteFile.restype = wt.BOOL
            lib.WriteFile.argtypes = [
                wt.HANDLE,
                ctypes.c_void_p,
                wt.DWORD,
                ctypes.POINTER(wt.DWORD),
                ctypes.c_void_p,
            ]
            lib.FlushFileBuffers.restype = wt.BOOL
            lib.FlushFileBuffers.argtypes = [wt.HANDLE]
            lib.CloseHandle.restype = wt.BOOL
            lib.CloseHandle.argtypes = [wt.HANDLE]
            _k32_lock = lib
        return _k32_lock


class UVMConcurrencyError(UVMCheckpointError):
    """Raised when cooperative lock acquisition fails or admission is contended."""

    def __init__(
        self,
        message: str,
        *,
        lock_path: Path | None = None,
        holder_info: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.lock_path = lock_path
        self.holder_info = dict(holder_info) if holder_info is not None else None


class _TryLockStatus(StrEnum):
    ACQUIRED = "acquired"
    CONTENDED = "contended"
    MISSING = "missing"
    UNCERTAIN = "uncertain"


class _KernelLockHandle:
    """Low-level OS advisory byte-range/flock lock handle on a single path."""

    def __init__(
        self,
        path: Path,
        *,
        exclusive: bool,
        win_handle: int | None = None,
        posix_fd: int | None = None,
    ) -> None:
        self.path = path
        self.exclusive = exclusive
        self._win_handle = win_handle
        self._posix_fd = posix_fd
        self._closed = False

    def write_metadata(self, payload: Mapping[str, Any]) -> None:
        """Write JSON telemetry at byte offset 0 without touching the 0x40000000 lock byte."""
        if self._closed or not self.exclusive:
            raise UVMConcurrencyError(
                f"Cannot write lock metadata on closed or shared lock: {self.path}",
                lock_path=self.path,
            )
        raw = (
            json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        ).encode("utf-8")
        if os.name == "nt":
            assert self._win_handle is not None
            k32 = _get_lock_kernel32()
            new_pos = ctypes.c_int64()
            if not k32.SetFilePointerEx(
                self._win_handle, 0, ctypes.byref(new_pos), _WIN_FILE_BEGIN
            ):
                raise UVMCheckpointError(f"Failed seeking lock metadata in {self.path}.")
            if not k32.SetEndOfFile(self._win_handle):
                raise UVMCheckpointError(f"Failed truncating lock metadata in {self.path}.")
            buf = ctypes.create_string_buffer(raw, len(raw))
            written = wt.DWORD()
            if not k32.WriteFile(self._win_handle, buf, len(raw), ctypes.byref(written), None):
                raise UVMCheckpointError(f"Failed writing lock metadata in {self.path}.")
            if int(written.value) != len(raw):
                raise UVMCheckpointError(f"Short write on lock metadata in {self.path}.")
            k32.FlushFileBuffers(self._win_handle)
            return

        assert self._posix_fd is not None
        os.lseek(self._posix_fd, 0, os.SEEK_SET)
        os.ftruncate(self._posix_fd, 0)
        view = memoryview(raw)
        sent = 0
        while sent < len(view):
            n = os.write(self._posix_fd, view[sent:])
            if n <= 0:
                raise UVMCheckpointError(f"Short write on lock metadata in {self.path}.")
            sent += n
        os.fsync(self._posix_fd)

    def release(self) -> None:
        """Unlock and close the underlying OS handle idempotently."""
        if self._closed:
            return
        self._closed = True
        if os.name == "nt":
            if self._win_handle is not None:
                k32 = _get_lock_kernel32()
                ov = _WinOverlapped()
                ov.Offset = _SENTINEL_OFFSET
                try:
                    k32.UnlockFileEx(self._win_handle, 0, 1, 0, ctypes.byref(ov))
                finally:
                    k32.CloseHandle(self._win_handle)
                    self._win_handle = None
            return
        if sys.platform != "win32" and self._posix_fd is not None:
            try:
                fcntl.flock(self._posix_fd, fcntl.LOCK_UN)
            finally:
                os.close(self._posix_fd)
                self._posix_fd = None

    def __enter__(self) -> _KernelLockHandle:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


def _try_open_and_lock(
    path: Path,
    *,
    exclusive: bool,
    mode: Literal["open_always", "open_existing", "create_new"],
) -> tuple[_TryLockStatus, _KernelLockHandle | None, int | None]:
    if mode != "open_existing":
        path.parent.mkdir(parents=True, exist_ok=True)

    if sys.platform == "win32":
        k32 = _get_lock_kernel32()
        disp = (
            _WIN_CREATE_NEW
            if mode == "create_new"
            else (_WIN_OPEN_EXISTING if mode == "open_existing" else _WIN_OPEN_ALWAYS)
        )
        handle = k32.CreateFileW(
            os.fspath(path),
            _WIN_GENERIC_READ | _WIN_GENERIC_WRITE,
            _WIN_SHARE_ALL,
            None,
            disp,
            _WIN_FILE_ATTRIBUTE_NORMAL,
            None,
        )
        if handle == _WIN_INVALID_HANDLE:
            err = ctypes.get_last_error()
            if mode == "open_existing" and err in (
                _WIN_ERROR_FILE_NOT_FOUND,
                _WIN_ERROR_PATH_NOT_FOUND,
            ):
                return _TryLockStatus.MISSING, None, err
            if mode == "create_new" and err in (_WIN_ERROR_FILE_EXISTS, _WIN_ERROR_ALREADY_EXISTS):
                return _TryLockStatus.CONTENDED, None, err
            if err in (_WIN_ERROR_SHARING_VIOLATION, _WIN_ERROR_ACCESS_DENIED):
                return _TryLockStatus.UNCERTAIN, None, err
            return _TryLockStatus.UNCERTAIN, None, err

        ov = _WinOverlapped()
        ov.Offset = _SENTINEL_OFFSET
        flags = _WIN_LOCKFILE_FAIL_IMMEDIATELY | (
            _WIN_LOCKFILE_EXCLUSIVE_LOCK if exclusive else 0
        )
        ok = bool(k32.LockFileEx(handle, flags, 0, 1, 0, ctypes.byref(ov)))
        if ok:
            return (
                _TryLockStatus.ACQUIRED,
                _KernelLockHandle(path, exclusive=exclusive, win_handle=handle),
                None,
            )
        lerr = ctypes.get_last_error()
        k32.CloseHandle(handle)
        if lerr == _WIN_ERROR_LOCK_VIOLATION:
            return _TryLockStatus.CONTENDED, None, lerr
        return _TryLockStatus.UNCERTAIN, None, lerr

    else:
        if mode == "create_new":
            oflags = os.O_RDWR | os.O_CREAT | os.O_EXCL
        elif mode == "open_existing":
            oflags = os.O_RDWR
        else:
            oflags = os.O_RDWR | os.O_CREAT
        try:
            fd = os.open(path, oflags, 0o600)
        except FileNotFoundError as exc:
            return _TryLockStatus.MISSING, None, exc.errno
        except FileExistsError as exc:
            return _TryLockStatus.CONTENDED, None, exc.errno
        except OSError as exc:
            return _TryLockStatus.UNCERTAIN, None, exc.errno

        flock_flags = (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB
        try:
            fcntl.flock(fd, flock_flags)
        except OSError as exc:
            err_no = exc.errno
            os.close(fd)
            if err_no in (errno.EWOULDBLOCK, errno.EAGAIN):
                return _TryLockStatus.CONTENDED, None, err_no
            return _TryLockStatus.UNCERTAIN, None, err_no

        return (
            _TryLockStatus.ACQUIRED,
            _KernelLockHandle(path, exclusive=exclusive, posix_fd=fd),
            None,
        )


def _read_lock_holder_metadata(path: Path) -> dict[str, Any] | None:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _build_lock_metadata(purpose: str, *, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "purpose": purpose,
        "owner": current_process_identity().to_dict(),
        "acquired_at_utc": datetime.now(UTC).isoformat(),
    }
    if extra:
        payload.update(dict(extra))
    return payload


def _validate_timeout(timeout_seconds: float) -> float:
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise UVMConfigError(
            f"timeout_seconds must be a finite non-negative float, got {timeout_seconds!r}."
        )
    tval = float(timeout_seconds)
    if tval < 0.0 or tval != tval or tval == float("inf"):
        raise UVMConfigError(f"timeout_seconds must be finite and >= 0, got {timeout_seconds!r}.")
    return tval


def _acquire_with_backoff(
    path: Path,
    *,
    exclusive: bool,
    timeout_seconds: float,
    description: str,
) -> _KernelLockHandle:
    timeout = _validate_timeout(timeout_seconds)
    deadline = time.monotonic() + timeout
    delay = 0.005
    while True:
        status, handle, err = _try_open_and_lock(
            path, exclusive=exclusive, mode="open_always"
        )
        if status == _TryLockStatus.ACQUIRED and handle is not None:
            return handle
        holder = _read_lock_holder_metadata(path)
        if status == _TryLockStatus.UNCERTAIN:
            raise UVMConcurrencyError(
                f"Uncertain OS error {err!r} acquiring {description} at {path}.",
                lock_path=path,
                holder_info=holder,
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise UVMConcurrencyError(
                f"Lock contended acquiring {description} at {path} (err={err!r}).",
                lock_path=path,
                holder_info=holder,
            )
        time.sleep(min(remaining, delay * random.uniform(0.6, 1.4)))
        delay = min(0.05, delay * 1.5)


def _admission_recover_lock_path(ws_dir: Path) -> Path:
    return ws_dir / ".admission_recover.lock"


def _instance_lock_path(ws_dir: Path) -> Path:
    return ws_dir / ".instance.lock"


def _generations_lock_path(ws_dir: Path) -> Path:
    return ws_dir / ".generations.lock"


def _pins_dir_path(ws_dir: Path) -> Path:
    return ws_dir / "pins"


def _evaluation_lock_path(ws_dir: Path) -> Path:
    return ws_dir / "evaluations" / ".evaluation.lock"


def _eval_pins_dir_path(ws_dir: Path) -> Path:
    return ws_dir / "evaluations" / "pins"


def _eval_staging_locks_dir(evaluations_dir: Path) -> Path:
    return evaluations_dir / ".staging_locks"


def _staging_locks_dir(models_root: Path) -> Path:
    return models_root / ".staging_locks"


@dataclass(frozen=True)
class EvaluationPinProbeSummary:
    """Result of probing evaluation reader pins under exclusive ``L_eval`` lock."""

    live_eval_ids: frozenset[str]
    live_eval_seqs: frozenset[int]
    freeze_deletions: bool
    reaped_pins: tuple[Path, ...]
    live_pins: tuple[Path, ...]
    uncertain_pins: tuple[Path, ...]


@dataclass(frozen=True)
class EvaluationStagingCleanupReport:
    """Structured report of safe evaluation staging cleanup."""

    removed: tuple[Path, ...]
    active_skipped: tuple[Path, ...]
    unowned_preserved: tuple[Path, ...]
    orphan_locks_removed: tuple[Path, ...]


@dataclass(frozen=True)
class PinProbeSummary:
    """Result of probing all reader pins under exclusive Level 2 generation lock."""

    live_generation_ids: frozenset[int]
    freeze_deletions: bool
    reaped_pins: tuple[Path, ...]
    live_pins: tuple[Path, ...]
    uncertain_pins: tuple[Path, ...]


@dataclass(frozen=True)
class StagingCleanupReport:
    """Structured report of safe staging directory cleanup."""

    removed: tuple[Path, ...]
    active_skipped: tuple[Path, ...]
    unowned_preserved: tuple[Path, ...]
    orphan_locks_removed: tuple[Path, ...]


class WriterAdmissionLease:
    """Held Level 1 (EX) + Level 0 (SH) writer admission lease for a workspace."""

    def __init__(
        self,
        ws_dir: Path,
        level1: _KernelLockHandle,
        level0: _KernelLockHandle,
        *,
        nonce: str,
        purpose: str,
    ) -> None:
        self.ws_dir = ws_dir
        self._level1 = level1
        self._level0 = level0
        self.nonce = nonce
        self.purpose = purpose
        self._closed = False

    def acquire_generation_commit_lock(
        self, *, timeout_seconds: float = 5.0
    ) -> GenerationLockLease:
        """Acquire Level 2 (EX) while already holding Level 1 (EX) + Level 0 (SH)."""
        if self._closed:
            raise UVMConcurrencyError("Cannot acquire Level 2 lock on closed WriterAdmissionLease.")
        l2 = _acquire_with_backoff(
            _generations_lock_path(self.ws_dir),
            exclusive=True,
            timeout_seconds=timeout_seconds,
            description="Level 2 generation commit lock",
        )
        try:
            l2.write_metadata(
                _build_lock_metadata("generation_commit", extra={"nonce": self.nonce})
            )
        except Exception:
            l2.release()
            raise
        return GenerationLockLease(self.ws_dir, l2, level0=None)

    def release(self) -> None:
        """Release Level 0 (SH) then Level 1 (EX) cleanly."""
        if self._closed:
            return
        self._closed = True
        try:
            self._level0.release()
        finally:
            self._level1.release()

    def __enter__(self) -> WriterAdmissionLease:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


class GenerationLockLease:
    """Held Level 2 (EX) lock, optionally paired with Level 0 (SH) for compaction."""

    def __init__(
        self,
        ws_dir: Path,
        level2: _KernelLockHandle,
        *,
        level0: _KernelLockHandle | None,
    ) -> None:
        self.ws_dir = ws_dir
        self._level2 = level2
        self._level0 = level0
        self._closed = False

    def release(self) -> None:
        """Release Level 0 (if owned) then Level 2 cleanly."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._level0 is not None:
                self._level0.release()
        finally:
            self._level2.release()

    def __enter__(self) -> GenerationLockLease:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


class ReaderPinLease:
    """Persistent Level 3 reader pin protecting ``generation_id`` while held open."""

    def __init__(
        self,
        ws_dir: Path,
        pin_path: Path,
        pin_id: str,
        generation_id: int,
        policy: str,
        handle: _KernelLockHandle,
    ) -> None:
        self.ws_dir = ws_dir
        self.pin_path = pin_path
        self.pin_id = pin_id
        self.generation_id = generation_id
        self.policy = policy
        self._handle = handle
        self._closed = False

    def release(self) -> Literal["unlinked", "already_gone", "deferred_permission", "noop"]:
        """Unlock/close the pin handle and idempotently unlink the unique pin file."""
        if self._closed:
            return "noop"
        self._closed = True
        self._handle.release()
        return idempotent_unlink(self.pin_path)

    def __enter__(self) -> ReaderPinLease:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


class RecoveryLease:
    """Exclusive Level 0 + Level 1 + Level 2 lock bundle held during orphan recovery sweep."""

    def __init__(
        self,
        ws_dir: Path,
        level0: _KernelLockHandle,
        level1: _KernelLockHandle,
        level2: _KernelLockHandle,
        pin_summary: PinProbeSummary,
    ) -> None:
        self.ws_dir = ws_dir
        self._level0 = level0
        self._level1 = level1
        self._level2 = level2
        self.pin_summary = pin_summary
        self._closed = False

    def release(self) -> None:
        """Release Level 2 -> Level 1 -> Level 0 in strict reverse order."""
        if self._closed:
            return
        self._closed = True
        try:
            self._level2.release()
        finally:
            try:
                self._level1.release()
            finally:
                self._level0.release()

    def __enter__(self) -> RecoveryLease:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


class StagingLease:
    """Lock-before-mkdir lease owning a unique ``.tmp_ws_<token>/`` directory."""

    def __init__(
        self,
        models_root: Path,
        token: str,
        lock_path: Path,
        staging_dir: Path,
        handle: _KernelLockHandle,
    ) -> None:
        self.models_root = models_root
        self.token = token
        self.lock_path = lock_path
        self.staging_dir = staging_dir
        self._handle = handle
        self._closed = False

    def release(self) -> None:
        """Unlock/close staging lock and unlink its lock file."""
        if self._closed:
            return
        self._closed = True
        self._handle.release()
        idempotent_unlink(self.lock_path)

    def __enter__(self) -> StagingLease:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


class EvaluationLockLease:
    """Leaf exclusive lock on ``evaluations/.evaluation.lock``."""

    def __init__(self, ws_dir: Path, handle: _KernelLockHandle) -> None:
        self.ws_dir = ws_dir
        self._handle = handle
        self._closed = False

    def release(self) -> None:
        if not self._closed:
            self._closed = True
            self._handle.release()

    def __enter__(self) -> EvaluationLockLease:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


class EvaluationPinLease:
    """Persistent evaluation reader pin protecting ``eval_id`` / ``eval_seq`` while open."""

    def __init__(
        self,
        ws_dir: Path,
        pin_path: Path,
        pin_id: str,
        eval_seq: int,
        eval_id: str,
        handle: _KernelLockHandle,
    ) -> None:
        self.ws_dir = ws_dir
        self.pin_path = pin_path
        self.pin_id = pin_id
        self.eval_seq = eval_seq
        self.eval_id = eval_id
        self._handle = handle
        self._closed = False

    def release(self) -> Literal["unlinked", "already_gone", "deferred_permission", "noop"]:
        """Unlock/close the evaluation pin handle and idempotently unlink its pin file."""
        if self._closed:
            return "noop"
        self._closed = True
        self._handle.release()
        return idempotent_unlink(self.pin_path)

    def __enter__(self) -> EvaluationPinLease:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


class EvaluationStagingLease:
    """Lock-before-stage lease owning ``evaluations/records/.tmp_eval_<token>.json``."""

    def __init__(
        self,
        evaluations_dir: Path,
        token: str,
        lock_path: Path,
        staging_path: Path,
        handle: _KernelLockHandle,
    ) -> None:
        self.evaluations_dir = evaluations_dir
        self.token = token
        self.lock_path = lock_path
        self.staging_path = staging_path
        self._handle = handle
        self._closed = False

    def release(self) -> None:
        """Unlock/close staging lock and unlink its lock file."""
        if self._closed:
            return
        self._closed = True
        self._handle.release()
        idempotent_unlink(self.lock_path)

    def __enter__(self) -> EvaluationStagingLease:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


class RegistryLockLease:
    """Disjoint exclusive lock on ``<models_root>/.registry.lock``."""

    def __init__(
        self,
        models_root: Path,
        handle: _KernelLockHandle,
        *,
        meta_path: Path,
        unclean_prior_transaction: bool,
    ) -> None:
        self.models_root = models_root
        self._handle = handle
        self._meta_path = meta_path
        self.unclean_prior_transaction = unclean_prior_transaction
        self._closed = False

    def release(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            idempotent_unlink(self._meta_path)
        finally:
            self._handle.release()

    def __enter__(self) -> RegistryLockLease:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


def acquire_writer_admission(
    ws_dir: Path,
    *,
    purpose: str = "writer_session",
    timeout_seconds: float = 0.0,
) -> WriterAdmissionLease:
    """Acquire ``Level 1 (EX) -> non-blocking Level 0 (SH|NB)`` before workspace mutation."""
    timeout = _validate_timeout(timeout_seconds)
    deadline = time.monotonic() + timeout
    delay = 0.005
    nonce = uuid.uuid4().hex
    l0_path = _admission_recover_lock_path(ws_dir)
    l1_path = _instance_lock_path(ws_dir)

    while True:
        l1 = _acquire_with_backoff(
            l1_path,
            exclusive=True,
            timeout_seconds=max(0.0, deadline - time.monotonic()),
            description="Level 1 instance writer lock",
        )
        status, l0, err = _try_open_and_lock(l0_path, exclusive=False, mode="open_always")
        if status == _TryLockStatus.ACQUIRED and l0 is not None:
            try:
                l1.write_metadata(_build_lock_metadata(purpose, extra={"nonce": nonce}))
            except Exception:
                l0.release()
                l1.release()
                raise
            return WriterAdmissionLease(ws_dir, l1, l0, nonce=nonce, purpose=purpose)

        l1.release()
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise UVMConcurrencyError(
                f"Writer admission denied by active recovery lock at {l0_path} (err={err!r}).",
                lock_path=l0_path,
                holder_info=_read_lock_holder_metadata(l0_path),
            )
        time.sleep(min(remaining, delay * random.uniform(0.6, 1.4)))
        delay = min(0.05, delay * 1.5)


def acquire_reader_pin(
    ws_dir: Path,
    *,
    resolve_generation_fn: Callable[[], int],
    policy: Literal["require_unlocked", "committed_snapshot"] = "require_unlocked",
    timeout_seconds: float = 5.0,
) -> ReaderPinLease:
    """Acquire ``L2(SH) -> L0(SH|NB)`` and establish an exclusive persistent L3 pin."""
    if policy not in ("require_unlocked", "committed_snapshot"):
        raise UVMConfigError(
            f"Unsupported snapshot reader policy {policy!r}; expected 'require_unlocked' or "
            "'committed_snapshot'."
        )
    timeout = _validate_timeout(timeout_seconds)
    deadline = time.monotonic() + timeout
    delay = 0.005
    l0_path = _admission_recover_lock_path(ws_dir)
    l1_path = _instance_lock_path(ws_dir)
    l2_path = _generations_lock_path(ws_dir)
    pins_dir = _pins_dir_path(ws_dir)
    pins_dir.mkdir(parents=True, exist_ok=True)

    while True:
        l2 = _acquire_with_backoff(
            l2_path,
            exclusive=False,
            timeout_seconds=max(0.0, deadline - time.monotonic()),
            description="Level 2 generation read gate",
        )
        try:
            status0, l0, err0 = _try_open_and_lock(
                l0_path, exclusive=False, mode="open_always"
            )
            if status0 != _TryLockStatus.ACQUIRED or l0 is None:
                l0_holder = _read_lock_holder_metadata(l0_path)
                l2.release()
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise UVMConcurrencyError(
                        f"Reader blocked by active recovery lock at {l0_path} (err={err0!r}).",
                        lock_path=l0_path,
                        holder_info=l0_holder,
                    )
                time.sleep(min(remaining, delay * random.uniform(0.6, 1.4)))
                delay = min(0.05, delay * 1.5)
                continue

            try:
                if policy == "require_unlocked":
                    status1, l1_probe, err1 = _try_open_and_lock(
                        l1_path, exclusive=True, mode="open_always"
                    )
                    if status1 != _TryLockStatus.ACQUIRED or l1_probe is None:
                        holder1 = _read_lock_holder_metadata(l1_path)
                        l0.release()
                        l2.release()
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.0:
                            raise UVMConcurrencyError(
                                f"Strict reader rejected: workspace locked by writer {l1_path} "
                                f"(err={err1!r}).",
                                lock_path=l1_path,
                                holder_info=holder1,
                            )
                        time.sleep(min(remaining, delay * random.uniform(0.6, 1.4)))
                        delay = min(0.05, delay * 1.5)
                        continue
                    l1_probe.release()

                gen_id = resolve_generation_fn()
                if isinstance(gen_id, bool) or not isinstance(gen_id, int) or gen_id <= 0:
                    raise UVMConfigError(
                        f"Resolved generation_id must be positive int, got {gen_id!r}."
                    )

                pin_id = uuid.uuid4().hex
                pin_path = pins_dir / f"pin_{pin_id}.pin"
                status3, l3, err3 = _try_open_and_lock(
                    pin_path, exclusive=True, mode="create_new"
                )
                if status3 != _TryLockStatus.ACQUIRED or l3 is None:
                    raise UVMConcurrencyError(
                        f"Failed to lock newly created pin file {pin_path} (err={err3!r}).",
                        lock_path=pin_path,
                    )
                try:
                    l3.write_metadata(
                        {
                            "pin_id": pin_id,
                            "generation_id": gen_id,
                            "policy": policy,
                            "owner": current_process_identity().to_dict(),
                            "created_at_utc": datetime.now(UTC).isoformat(),
                        }
                    )
                except Exception:
                    l3.release()
                    idempotent_unlink(pin_path)
                    raise
                return ReaderPinLease(
                    ws_dir, pin_path, pin_id, gen_id, policy, l3
                )
            finally:
                l0.release()
        finally:
            l2.release()


_PinValueT = TypeVar("_PinValueT")


def _parse_pin_generation_id(pin_path: Path) -> int | None:
    try:
        data = read_json_file(pin_path, label="reader pin metadata")
    except UVMCheckpointError:
        return None
    if not isinstance(data, Mapping):
        return None
    raw_gen = data.get("generation_id")
    if isinstance(raw_gen, bool) or not isinstance(raw_gen, int) or raw_gen <= 0:
        return None
    return raw_gen


def _parse_eval_pin_identity(pin_path: Path) -> tuple[int, str] | None:
    try:
        data = read_json_file(pin_path, label="evaluation pin metadata")
    except UVMCheckpointError:
        return None
    if not isinstance(data, Mapping):
        return None
    raw_seq = data.get("eval_seq")
    raw_id = data.get("eval_id")
    if isinstance(raw_seq, bool) or not isinstance(raw_seq, int) or raw_seq <= 0:
        return None
    if not isinstance(raw_id, str) or not raw_id.strip():
        return None
    return (raw_seq, raw_id)


def _scan_lock_pins(
    pins_dir: Path,
    parse_metadata_fn: Callable[[Path], _PinValueT | None],
) -> tuple[list[_PinValueT], bool, tuple[Path, ...], tuple[Path, ...], tuple[Path, ...]]:
    if not pins_dir.exists():
        return [], False, (), (), ()

    live_values: list[_PinValueT] = []
    reaped: list[Path] = []
    live: list[Path] = []
    uncertain: list[Path] = []
    freeze_deletions = False

    try:
        entries = sorted(pins_dir.iterdir(), key=lambda p: p.name)
    except OSError:
        return [], True, (), (), ()

    for entry in entries:
        if entry.is_symlink() or not entry.is_file():
            freeze_deletions = True
            uncertain.append(entry)
            continue
        status, handle, _ = _try_open_and_lock(
            entry, exclusive=True, mode="open_existing"
        )
        if status == _TryLockStatus.MISSING:
            reaped.append(entry)
            continue
        if status == _TryLockStatus.CONTENDED:
            live.append(entry)
            parsed = parse_metadata_fn(entry)
            if parsed is None:
                freeze_deletions = True
            else:
                live_values.append(parsed)
            continue
        if status == _TryLockStatus.UNCERTAIN or handle is None:
            freeze_deletions = True
            uncertain.append(entry)
            continue

        # ACQUIRED exclusive lock -> original pin owner is guaranteed dead/gone.
        try:
            unlink_status = idempotent_unlink(entry)
        finally:
            handle.release()
        if unlink_status in ("unlinked", "already_gone"):
            reaped.append(entry)
        else:
            freeze_deletions = True
            uncertain.append(entry)

    return live_values, freeze_deletions, tuple(reaped), tuple(live), tuple(uncertain)


def probe_pins(pins_dir: Path) -> PinProbeSummary:
    """Probe all pins under exclusive Level 2 lock, preserving on any uncertainty."""
    live_gens, freeze, reaped, live, uncertain = _scan_lock_pins(
        pins_dir, _parse_pin_generation_id
    )
    return PinProbeSummary(
        live_generation_ids=frozenset(live_gens),
        freeze_deletions=freeze,
        reaped_pins=reaped,
        live_pins=live,
        uncertain_pins=uncertain,
    )


def probe_evaluation_pins(eval_pins_dir: Path) -> EvaluationPinProbeSummary:
    """Probe all evaluation reader pins under exclusive ``L_eval``, freezing on uncertainty."""
    live_pairs, freeze, reaped, live, uncertain = _scan_lock_pins(
        eval_pins_dir, _parse_eval_pin_identity
    )
    return EvaluationPinProbeSummary(
        live_eval_ids=frozenset(eid for _, eid in live_pairs),
        live_eval_seqs=frozenset(seq for seq, _ in live_pairs),
        freeze_deletions=freeze,
        reaped_pins=reaped,
        live_pins=live,
        uncertain_pins=uncertain,
    )


def acquire_compaction_lock(
    ws_dir: Path,
    *,
    timeout_seconds: float = 0.0,
) -> GenerationLockLease:
    """Acquire ``Level 2 (EX) -> non-blocking Level 0 (SH|NB)`` for safe generation compaction."""
    timeout = _validate_timeout(timeout_seconds)
    deadline = time.monotonic() + timeout
    delay = 0.005
    l0_path = _admission_recover_lock_path(ws_dir)
    l2_path = _generations_lock_path(ws_dir)

    while True:
        l2 = _acquire_with_backoff(
            l2_path,
            exclusive=True,
            timeout_seconds=max(0.0, deadline - time.monotonic()),
            description="Level 2 compaction lock",
        )
        status, l0, err = _try_open_and_lock(l0_path, exclusive=False, mode="open_always")
        if status == _TryLockStatus.ACQUIRED and l0 is not None:
            try:
                l2.write_metadata(_build_lock_metadata("compact"))
            except Exception:
                l0.release()
                l2.release()
                raise
            return GenerationLockLease(ws_dir, l2, level0=l0)

        l2.release()
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise UVMConcurrencyError(
                f"Compaction blocked by active recovery lock at {l0_path} (err={err!r}).",
                lock_path=l0_path,
                holder_info=_read_lock_holder_metadata(l0_path),
            )
        time.sleep(min(remaining, delay * random.uniform(0.6, 1.4)))
        delay = min(0.05, delay * 1.5)


def try_recovery_admission(ws_dir: Path) -> RecoveryLease | None:
    """Non-blocking recovery admission ``L0(EX|NB) -> L1(EX|NB) -> L2(EX|NB) -> probe_pins``.

    Returns ``None`` cleanly without leaving any blocking marker if any lock or pin is active.
    """
    l0_path = _admission_recover_lock_path(ws_dir)
    l1_path = _instance_lock_path(ws_dir)
    l2_path = _generations_lock_path(ws_dir)

    s0, l0, _ = _try_open_and_lock(l0_path, exclusive=True, mode="open_always")
    if s0 != _TryLockStatus.ACQUIRED or l0 is None:
        return None
    try:
        l0.write_metadata(_build_lock_metadata("recovery"))
        s1, l1, _ = _try_open_and_lock(l1_path, exclusive=True, mode="open_always")
        if s1 != _TryLockStatus.ACQUIRED or l1 is None:
            l0.release()
            return None
        try:
            l1.write_metadata(_build_lock_metadata("recovery_cleanup"))
            s2, l2, _ = _try_open_and_lock(l2_path, exclusive=True, mode="open_always")
            if s2 != _TryLockStatus.ACQUIRED or l2 is None:
                l1.release()
                l0.release()
                return None
            try:
                l2.write_metadata(_build_lock_metadata("recovery_cleanup"))
                pin_summary = probe_pins(_pins_dir_path(ws_dir))
                if pin_summary.live_pins or pin_summary.freeze_deletions:
                    l2.release()
                    l1.release()
                    l0.release()
                    return None
                return RecoveryLease(ws_dir, l0, l1, l2, pin_summary)
            except Exception:
                l2.release()
                raise
        except Exception:
            l1.release()
            raise
    except Exception:
        l0.release()
        raise


def acquire_staging_lease(models_root: Path, *, model_id: str) -> StagingLease:
    """Acquire exclusive kernel lease lock BEFORE calling ``mkdir`` on ``.tmp_ws_<token>``."""
    if not isinstance(model_id, str) or not model_id.strip():
        raise UVMConfigError(f"model_id must be a non-empty string, got {model_id!r}.")
    token = f"{model_id}_{uuid.uuid4().hex[:12]}"
    locks_dir = _staging_locks_dir(models_root)
    locks_dir.mkdir(parents=True, exist_ok=True)
    lock_path = locks_dir / f"{token}.lock"
    status, handle, err = _try_open_and_lock(lock_path, exclusive=True, mode="create_new")
    if status != _TryLockStatus.ACQUIRED or handle is None:
        raise UVMConcurrencyError(
            f"Failed creating staging lease lock {lock_path} (err={err!r}).",
            lock_path=lock_path,
        )
    staging_dir = models_root / f".tmp_ws_{token}"
    try:
        handle.write_metadata(
            _build_lock_metadata("staging_create", extra={"token": token, "model_id": model_id})
        )
        os.mkdir(staging_dir)
    except Exception as exc:
        handle.release()
        idempotent_unlink(lock_path)
        raise UVMCheckpointError(
            f"Failed initializing staging directory {staging_dir}: {exc}"
        ) from exc
    return StagingLease(models_root, token, lock_path, staging_dir, handle)


def cleanup_stale_staging(models_root: Path) -> StagingCleanupReport:
    """Safely clean dead staging directories without age-based blind deletion.

    Any ``.tmp_ws_*`` directory lacking a lock file in ``.staging_locks/`` or whose
    lease lock fails with an ambiguous OS error is preserved untouched in ``unowned_preserved``.
    """
    locks_dir = _staging_locks_dir(models_root)
    removed: list[Path] = []
    active_skipped: list[Path] = []
    unowned_preserved: list[Path] = []
    orphan_locks_removed: list[Path] = []

    if not models_root.exists():
        return StagingCleanupReport((), (), (), ())

    seen_tokens: set[str] = set()
    for entry in sorted(models_root.iterdir(), key=lambda p: p.name):
        if not entry.name.startswith(".tmp_ws_"):
            continue
        token = entry.name[len(".tmp_ws_") :]
        seen_tokens.add(token)
        lock_path = locks_dir / f"{token}.lock"
        status, handle, _ = _try_open_and_lock(lock_path, exclusive=True, mode="open_existing")
        if status in (_TryLockStatus.MISSING, _TryLockStatus.UNCERTAIN):
            unowned_preserved.append(entry)
            continue
        if status == _TryLockStatus.CONTENDED or handle is None:
            active_skipped.append(entry)
            continue

        try:
            shutil.rmtree(entry)
            removed.append(entry)
        finally:
            handle.release()
            idempotent_unlink(lock_path)

    if locks_dir.exists():
        for lock_entry in sorted(locks_dir.iterdir(), key=lambda p: p.name):
            if not lock_entry.is_file() or not lock_entry.name.endswith(".lock"):
                continue
            token = lock_entry.name[: -len(".lock")]
            if token in seen_tokens or (models_root / f".tmp_ws_{token}").exists():
                continue
            status, handle, _ = _try_open_and_lock(
                lock_entry, exclusive=True, mode="open_existing"
            )
            if status == _TryLockStatus.ACQUIRED and handle is not None:
                handle.release()
                if idempotent_unlink(lock_entry) == "unlinked":
                    orphan_locks_removed.append(lock_entry)

    return StagingCleanupReport(
        removed=tuple(removed),
        active_skipped=tuple(active_skipped),
        unowned_preserved=tuple(unowned_preserved),
        orphan_locks_removed=tuple(orphan_locks_removed),
    )


def acquire_evaluation_lock(
    ws_dir: Path,
    *,
    purpose: str = "record_evaluation",
    timeout_seconds: float = 5.0,
) -> EvaluationLockLease:
    """Acquire leaf exclusive lock ``<ws>/evaluations/.evaluation.lock``."""
    lock_path = _evaluation_lock_path(ws_dir)
    handle = _acquire_with_backoff(
        lock_path,
        exclusive=True,
        timeout_seconds=timeout_seconds,
        description="evaluation publication lock",
    )
    try:
        handle.write_metadata(_build_lock_metadata(purpose))
    except Exception:
        handle.release()
        raise
    return EvaluationLockLease(ws_dir, handle)


def acquire_evaluation_read_lock(
    ws_dir: Path,
    *,
    timeout_seconds: float = 5.0,
) -> EvaluationLockLease:
    """Acquire shared read gate on ``<ws>/evaluations/.evaluation.lock`` (``L_eval(SH)``)."""
    lock_path = _evaluation_lock_path(ws_dir)
    handle = _acquire_with_backoff(
        lock_path,
        exclusive=False,
        timeout_seconds=timeout_seconds,
        description="evaluation shared read gate",
    )
    return EvaluationLockLease(ws_dir, handle)


def try_acquire_evaluation_lock(
    ws_dir: Path,
    *,
    purpose: str = "recover_evaluations",
) -> EvaluationLockLease | None:
    """Try non-blocking exclusive ``<ws>/evaluations/.evaluation.lock``, returning None if busy."""
    lock_path = _evaluation_lock_path(ws_dir)
    status, handle, _ = _try_open_and_lock(lock_path, exclusive=True, mode="open_always")
    if status != _TryLockStatus.ACQUIRED or handle is None:
        return None
    try:
        handle.write_metadata(_build_lock_metadata(purpose))
    except Exception:
        handle.release()
        raise
    return EvaluationLockLease(ws_dir, handle)


def acquire_evaluation_pin(
    ws_dir: Path,
    *,
    resolve_record_fn: Callable[[], tuple[int, str]],
    timeout_seconds: float = 5.0,
) -> EvaluationPinLease:
    """Acquire ``L_eval(SH)`` read gate, resolve record, and establish an L_eval reader pin."""
    pins_dir = _eval_pins_dir_path(ws_dir)
    pins_dir.mkdir(parents=True, exist_ok=True)
    with acquire_evaluation_read_lock(ws_dir, timeout_seconds=timeout_seconds):
        eval_seq, eval_id = resolve_record_fn()
        if isinstance(eval_seq, bool) or not isinstance(eval_seq, int) or eval_seq <= 0:
            raise UVMConfigError(f"eval_seq must be positive int, got {eval_seq!r}.")
        if not isinstance(eval_id, str) or not eval_id.strip():
            raise UVMConfigError(f"eval_id must be a non-empty string, got {eval_id!r}.")

        pin_id = uuid.uuid4().hex
        pin_path = pins_dir / f"epin_{pin_id}.pin"
        status, pin_handle, err = _try_open_and_lock(
            pin_path, exclusive=True, mode="create_new"
        )
        if status != _TryLockStatus.ACQUIRED or pin_handle is None:
            raise UVMConcurrencyError(
                f"Failed to lock evaluation pin file {pin_path} (err={err!r}).",
                lock_path=pin_path,
            )
        try:
            pin_handle.write_metadata(
                {
                    "pin_id": pin_id,
                    "eval_seq": eval_seq,
                    "eval_id": eval_id,
                    "owner": current_process_identity().to_dict(),
                    "created_at_utc": datetime.now(UTC).isoformat(),
                }
            )
        except Exception:
            pin_handle.release()
            idempotent_unlink(pin_path)
            raise
        return EvaluationPinLease(ws_dir, pin_path, pin_id, eval_seq, eval_id, pin_handle)


def acquire_evaluation_staging_lease(
    evaluations_dir: Path,
    *,
    eval_id: str,
) -> EvaluationStagingLease:
    """Acquire exclusive staging lock BEFORE creating ``records/.tmp_eval_<token>.json``."""
    if not isinstance(eval_id, str) or not eval_id.strip():
        raise UVMConfigError(f"eval_id must be a non-empty string, got {eval_id!r}.")
    token = f"{eval_id}_{uuid.uuid4().hex[:12]}"
    locks_dir = _eval_staging_locks_dir(evaluations_dir)
    locks_dir.mkdir(parents=True, exist_ok=True)
    records_dir = evaluations_dir / "records"
    records_dir.mkdir(parents=True, exist_ok=True)
    lock_path = locks_dir / f"{token}.lock"
    status, handle, err = _try_open_and_lock(lock_path, exclusive=True, mode="create_new")
    if status != _TryLockStatus.ACQUIRED or handle is None:
        raise UVMConcurrencyError(
            f"Failed creating evaluation staging lock {lock_path} (err={err!r}).",
            lock_path=lock_path,
        )
    staging_path = records_dir / f".tmp_eval_{token}.json"
    try:
        handle.write_metadata(
            _build_lock_metadata("stage_evaluation", extra={"token": token, "eval_id": eval_id})
        )
    except Exception:
        handle.release()
        idempotent_unlink(lock_path)
        raise
    return EvaluationStagingLease(evaluations_dir, token, lock_path, staging_path, handle)


def cleanup_stale_evaluation_staging(
    evaluations_dir: Path,
) -> EvaluationStagingCleanupReport:
    """Clean abandoned ``.tmp_eval_<token>.json`` artifacts only when lock ownership is proven."""
    locks_dir = _eval_staging_locks_dir(evaluations_dir)
    removed: list[Path] = []
    active_skipped: list[Path] = []
    unowned_preserved: list[Path] = []
    orphan_locks_removed: list[Path] = []

    if not evaluations_dir.exists():
        return EvaluationStagingCleanupReport((), (), (), ())

    seen_tokens: set[str] = set()
    scan_dirs = [evaluations_dir / "records", evaluations_dir]
    for parent in scan_dirs:
        if not parent.is_dir():
            continue
        for entry in sorted(parent.iterdir(), key=lambda p: p.name):
            if not entry.name.startswith(".tmp_eval_") or not entry.name.endswith(".json"):
                continue
            token = entry.name[len(".tmp_eval_") : -len(".json")]
            seen_tokens.add(token)
            lock_path = locks_dir / f"{token}.lock"
            status, handle, _ = _try_open_and_lock(
                lock_path, exclusive=True, mode="open_existing"
            )
            if status in (_TryLockStatus.MISSING, _TryLockStatus.UNCERTAIN):
                unowned_preserved.append(entry)
                continue
            if status == _TryLockStatus.CONTENDED or handle is None:
                active_skipped.append(entry)
                continue
            try:
                if idempotent_unlink(entry) in ("unlinked", "already_gone"):
                    removed.append(entry)
                else:
                    unowned_preserved.append(entry)
            finally:
                handle.release()
                idempotent_unlink(lock_path)

    if locks_dir.exists():
        for lock_entry in sorted(locks_dir.iterdir(), key=lambda p: p.name):
            if lock_entry.is_symlink() or not lock_entry.is_file():
                continue
            if not lock_entry.name.endswith(".lock"):
                continue
            token = lock_entry.name[: -len(".lock")]
            tmp_records = evaluations_dir / "records" / f".tmp_eval_{token}.json"
            tmp_root = evaluations_dir / f".tmp_eval_{token}.json"
            if token in seen_tokens or tmp_records.exists() or tmp_root.exists():
                continue
            status, handle, _ = _try_open_and_lock(
                lock_entry, exclusive=True, mode="open_existing"
            )
            if status == _TryLockStatus.ACQUIRED and handle is not None:
                handle.release()
                if idempotent_unlink(lock_entry) == "unlinked":
                    orphan_locks_removed.append(lock_entry)

    return EvaluationStagingCleanupReport(
        removed=tuple(removed),
        active_skipped=tuple(active_skipped),
        unowned_preserved=tuple(unowned_preserved),
        orphan_locks_removed=tuple(orphan_locks_removed),
    )


def acquire_registry_lock(
    models_root: Path,
    *,
    operation: str = "registry_update",
    timeout_seconds: float = 5.0,
) -> RegistryLockLease:
    """Acquire disjoint exclusive lock ``<models_root>/.registry.lock`` and detect crashes."""
    lock_path = models_root / ".registry.lock"
    meta_path = models_root / ".registry.lock.meta.json"
    handle = _acquire_with_backoff(
        lock_path,
        exclusive=True,
        timeout_seconds=timeout_seconds,
        description="model registry lock",
    )
    unclean = meta_path.exists()
    try:
        handle.write_metadata(_build_lock_metadata(operation))
        write_atomic_json(meta_path, _build_lock_metadata(operation), prefix="reg_meta")
    except Exception:
        handle.release()
        raise
    return RegistryLockLease(
        models_root,
        handle,
        meta_path=meta_path,
        unclean_prior_transaction=unclean,
    )
