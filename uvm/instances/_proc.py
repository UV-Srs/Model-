"""Process identity capture and conservative PID-reuse detection for lock safety.

Purpose:
    Record OS process creation identity inside workspace lockfiles and distinguish
    live owners, dead processes, PID recycling, remote hosts, and uncertain checks
    without relying on lock timeouts to break locks.

Public Interfaces:
    - ``OwnerLiveness``
    - ``ProcessIdentity``
    - ``current_process_identity``
    - ``get_process_start_id``
    - ``inspect_pid_ownership``

Dependencies:
    Standard library only plus ``uvm.core.exceptions``.
    Windows ``ctypes.wintypes`` and kernel structures are defined strictly under
    ``if sys.platform == "win32":``.

Error Conditions:
    Raises ``UVMConfigError`` on malformed ``ProcessIdentity`` payloads.
    Ambiguous OS inspection failures conservatively classify as ``UNCERTAIN``
    rather than reporting a live or inaccessible process as dead.
"""

from __future__ import annotations

import errno
import os
import socket
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    import ctypes
    import ctypes.wintypes as wt

from uvm.core.exceptions import UVMConfigError

if sys.platform == "win32":
    _WIN_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _WIN_SYNCHRONIZE = 0x00100000
    _WIN_WAIT_OBJECT_0 = 0x00000000
    _WIN_WAIT_TIMEOUT = 0x00000102
    _WIN_ERROR_ACCESS_DENIED = 5
    _WIN_ERROR_INVALID_PARAMETER = 87
    _WIN_STILL_ACTIVE = 259

    _k32_proc: Any | None = None

    class _WinFileTime(ctypes.Structure):
        _fields_ = [
            ("dwLowDateTime", wt.DWORD),
            ("dwHighDateTime", wt.DWORD),
        ]

    def _get_proc_kernel32() -> Any:
        global _k32_proc
        if _k32_proc is None:
            lib = ctypes.WinDLL("kernel32", use_last_error=True)
            lib.OpenProcess.restype = wt.HANDLE
            lib.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
            lib.GetProcessTimes.restype = wt.BOOL
            lib.GetProcessTimes.argtypes = [
                wt.HANDLE,
                ctypes.POINTER(_WinFileTime),
                ctypes.POINTER(_WinFileTime),
                ctypes.POINTER(_WinFileTime),
                ctypes.POINTER(_WinFileTime),
            ]
            lib.GetExitCodeProcess.restype = wt.BOOL
            lib.GetExitCodeProcess.argtypes = [wt.HANDLE, ctypes.POINTER(wt.DWORD)]
            lib.WaitForSingleObject.restype = wt.DWORD
            lib.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
            lib.CloseHandle.restype = wt.BOOL
            lib.CloseHandle.argtypes = [wt.HANDLE]
            _k32_proc = lib
        return _k32_proc


class OwnerLiveness(StrEnum):
    """Classification of a lock owner's process liveness."""

    ALIVE = "alive"
    DEAD = "dead"
    PID_REUSED = "pid_reused"
    REMOTE_HOST = "remote_host"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class ProcessIdentity:
    """Immutable host and process-creation identity stored inside advisory locks."""

    pid: int
    hostname: str
    process_start_id: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.pid, bool) or not isinstance(self.pid, int) or self.pid <= 0:
            raise UVMConfigError(f"ProcessIdentity.pid must be positive int, got {self.pid!r}.")
        if not isinstance(self.hostname, str) or not self.hostname.strip():
            raise UVMConfigError(
                f"ProcessIdentity.hostname must be a non-empty string, got {self.hostname!r}."
            )
        if self.process_start_id is not None and (
            not isinstance(self.process_start_id, str) or not self.process_start_id.strip()
        ):
            raise UVMConfigError(
                "ProcessIdentity.process_start_id must be a non-empty string or None, "
                f"got {self.process_start_id!r}."
            )
        object.__setattr__(self, "hostname", self.hostname.strip())
        if self.process_start_id is not None:
            object.__setattr__(self, "process_start_id", self.process_start_id.strip())

    def to_dict(self) -> dict[str, Any]:
        """Serialize process identity to JSON-safe dictionary."""
        return {
            "pid": self.pid,
            "hostname": self.hostname,
            "process_start_id": self.process_start_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProcessIdentity:
        """Deserialize and validate ``ProcessIdentity``."""
        if not isinstance(data, Mapping):
            raise UVMConfigError(
                f"ProcessIdentity.from_dict expects a Mapping, got {type(data).__name__}."
            )
        allowed = {"pid", "hostname", "process_start_id"}
        unknown = set(data.keys()) - allowed
        if unknown:
            raise UVMConfigError(
                f"Unknown keys in ProcessIdentity payload: {sorted(unknown)!r}."
            )
        for req in ("pid", "hostname"):
            if req not in data:
                raise UVMConfigError(f"ProcessIdentity missing required key {req!r}.")
        return cls(
            pid=data["pid"],
            hostname=data["hostname"],
            process_start_id=data.get("process_start_id"),
        )


if sys.platform == "win32":

    def _inspect_windows_pid(pid: int) -> tuple[str, str | None]:
        """Return ``(status, start_id)`` where status is 'alive' | 'dead' | 'uncertain'."""
        k32 = _get_proc_kernel32()
        handle = k32.OpenProcess(
            _WIN_PROCESS_QUERY_LIMITED_INFORMATION | _WIN_SYNCHRONIZE,
            False,
            pid,
        )
        can_wait = True
        if not handle:
            err = ctypes.get_last_error()
            if err == _WIN_ERROR_INVALID_PARAMETER:
                return ("dead", None)
            if err == _WIN_ERROR_ACCESS_DENIED:
                handle = k32.OpenProcess(_WIN_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
                can_wait = False
                if not handle:
                    err2 = ctypes.get_last_error()
                    return (
                        ("dead", None)
                        if err2 == _WIN_ERROR_INVALID_PARAMETER
                        else ("uncertain", None)
                    )
            else:
                return ("uncertain", None)

        try:
            if can_wait:
                wait_res = k32.WaitForSingleObject(handle, 0)
                if wait_res == _WIN_WAIT_OBJECT_0:
                    return ("dead", None)
                if wait_res != _WIN_WAIT_TIMEOUT:
                    return ("uncertain", None)
            else:
                exit_code = wt.DWORD()
                if not k32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return ("uncertain", None)
                if exit_code.value != _WIN_STILL_ACTIVE:
                    return ("dead", None)

            creation = _WinFileTime()
            exit_ft = _WinFileTime()
            kernel_ft = _WinFileTime()
            user_ft = _WinFileTime()
            if not k32.GetProcessTimes(
                handle,
                ctypes.byref(creation),
                ctypes.byref(exit_ft),
                ctypes.byref(kernel_ft),
                ctypes.byref(user_ft),
            ):
                return ("alive", None)
            start_val = (int(creation.dwHighDateTime) << 32) | int(creation.dwLowDateTime)
            return ("alive", f"win:{start_val:016x}")
        finally:
            k32.CloseHandle(handle)
else:

    def _linux_proc_start_and_alive(pid: int) -> tuple[str, str | None]:
        stat_path = Path(f"/proc/{pid}/stat")
        try:
            stat_raw = stat_path.read_text(encoding="utf-8", errors="replace").strip()
        except FileNotFoundError:
            return ("dead", None)
        except PermissionError:
            return ("alive", None)
        except OSError:
            return ("uncertain", None)

        rparen = stat_raw.rfind(")")
        if rparen < 0:
            return ("alive", None)
        rest = stat_raw[rparen + 1 :].strip().split()
        # Field 3 is state (rest[0]), field 22 is starttime (rest[19]).
        if len(rest) <= 19:
            return ("alive", None)
        state_char = rest[0]
        if state_char == "Z":
            return ("dead", None)
        starttime = rest[19]
        try:
            boot_id = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
        except OSError:
            boot_id = "nobootid"
        return ("alive", f"linux:{boot_id}:{starttime}")

    def _inspect_posix_pid(pid: int) -> tuple[str, str | None]:
        try:
            os.kill(pid, 0)
        except OSError as exc:
            if exc.errno == errno.ESRCH:
                return ("dead", None)
            if exc.errno == errno.EPERM:
                return ("uncertain", None)
            return ("uncertain", None)

        if sys.platform.startswith("linux"):
            return _linux_proc_start_and_alive(pid)
        return ("alive", None)


def _inspect_local_pid(pid: int) -> tuple[str, str | None]:
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return ("uncertain", None)
    if sys.platform == "win32":
        return _inspect_windows_pid(pid)
    else:
        return _inspect_posix_pid(pid)


def get_process_start_id(pid: int | None = None) -> str | None:
    """Return platform process-creation identifier for ``pid`` (default current process)."""
    target_pid = os.getpid() if pid is None else pid
    status, start_id = _inspect_local_pid(target_pid)
    if status != "alive":
        return None
    return start_id


def current_process_identity() -> ProcessIdentity:
    """Capture the current process's hostname, PID, and creation identity."""
    pid = os.getpid()
    return ProcessIdentity(
        pid=pid,
        hostname=socket.gethostname(),
        process_start_id=get_process_start_id(pid),
    )


def inspect_pid_ownership(identity: ProcessIdentity) -> OwnerLiveness:
    """Determine whether ``identity`` represents an active, dead, or recycled owner.

    When a local PID is alive but either ``identity.process_start_id`` or the OS
    live creation timestamp is unavailable (``None``), this function conservatively
    returns ``OwnerLiveness.UNCERTAIN``: without creation-time verification, the OS
    may have recycled the PID to an unrelated process, yet falsely breaking a live
    lock risks concurrent corruption. Callers must treat ``UNCERTAIN`` as non-stale.
    """
    if not isinstance(identity, ProcessIdentity):
        raise UVMConfigError(
            f"inspect_pid_ownership expects ProcessIdentity, got {type(identity).__name__}."
        )
    if identity.hostname != socket.gethostname():
        return OwnerLiveness.REMOTE_HOST

    status, live_start_id = _inspect_local_pid(identity.pid)
    if status == "dead":
        return OwnerLiveness.DEAD
    if status == "uncertain":
        return OwnerLiveness.UNCERTAIN

    # Conservative policy: missing or unreadable creation start IDs never prove reuse or liveness.
    if identity.process_start_id is None or live_start_id is None:
        return OwnerLiveness.UNCERTAIN
    if live_start_id != identity.process_start_id:
        return OwnerLiveness.PID_REUSED
    return OwnerLiveness.ALIVE
