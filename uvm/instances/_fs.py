"""Low-level atomic filesystem primitives for independent UVM workspaces.

Purpose:
    Provide durable temporary file creation, atomic non-overwriting directory
    promotion, atomic file replacement with bounded Windows sharing retries,
    directory fsync best-effort confirmation, strict JSON reading, and streaming
    SHA-256 checksums.

Public Interfaces:
    - ``sha256_file``
    - ``read_json_file``
    - ``try_fsync_dir``
    - ``atomic_replace_file``
    - ``atomic_rename_dir_no_overwrite``
    - ``atomic_rename_file_no_overwrite``
    - ``write_atomic_bytes``
    - ``write_atomic_json``
    - ``idempotent_unlink``

Dependencies:
    Standard library only plus ``uvm.core.exceptions``.
    Never imports higher ``uvm`` layers or ``uvm.instances.locks`` / ``manifests``.

Error Conditions:
    Raises ``UVMCheckpointError`` on atomic write/promotion failures, existing
    target directories during non-overwriting promotion, or corrupt/non-finite JSON.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Literal

if sys.platform == "win32":
    import ctypes.wintypes as wt
else:
    import fcntl

from uvm.core.exceptions import UVMCheckpointError

_WINDOWS_RETRYABLE_WINERRORS = frozenset({5, 32})  # ACCESS_DENIED, SHARING_VIOLATION

if sys.platform == "win32":
    _WIN_INVALID_HANDLE = ctypes.c_void_p(-1).value
    # Win32 FlushFileBuffers on a directory handle requires GENERIC_WRITE;
    # GENERIC_READ is intentionally omitted as unnecessary.
    _WIN_GENERIC_WRITE = 0x40000000
    _WIN_SHARE_ALL = 0x00000007
    _WIN_OPEN_EXISTING = 3
    _WIN_FLAG_BACKUP_SEMANTICS = 0x02000000
    _k32: Any | None = None

    def _get_kernel32() -> Any:
        global _k32
        if _k32 is None:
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
            lib.FlushFileBuffers.restype = wt.BOOL
            lib.FlushFileBuffers.argtypes = [wt.HANDLE]
            lib.CloseHandle.restype = wt.BOOL
            lib.CloseHandle.argtypes = [wt.HANDLE]
            _k32 = lib
        return _k32
else:
    _AT_FDCWD = -100
    _LINUX_RENAME_NOREPLACE = 1
    _DARWIN_RENAME_EXCL = 4
    _UNSUPPORTED_NOREPLACE_ERRNOS = frozenset(
        {
            errno.ENOSYS,
            errno.EINVAL,
            getattr(errno, "EOPNOTSUPP", errno.ENOTSUP),
            getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
        }
    )
    _libc_fs: Any | None = None

    def _get_posix_libc() -> Any | None:
        global _libc_fs
        if _libc_fs is None:
            try:
                _libc_fs = ctypes.CDLL(None, use_errno=True)
            except OSError:
                return None
        return _libc_fs


def _reject_non_finite_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is not permitted.")


def read_json_file(path: Path, *, label: str = "JSON file") -> Any:
    """Read and parse UTF-8 JSON from ``path``, rejecting NaN/Infinity tokens."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise UVMCheckpointError(f"Failed to read {label} at {path}: {exc}") from exc
    try:
        return json.loads(raw, parse_constant=_reject_non_finite_json_constant)
    except (ValueError, json.JSONDecodeError) as exc:
        raise UVMCheckpointError(f"Invalid JSON in {label} at {path}: {exc}") from exc


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest for ``path``."""
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(chunk_size)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError as exc:
        raise UVMCheckpointError(f"Failed to hash file {path}: {exc}") from exc
    return digest.hexdigest()


def try_fsync_dir(dir_path: Path) -> bool:
    """Attempt best-effort directory metadata flush and return whether it succeeded.

    On POSIX, opens the directory read-only and calls ``os.fsync``. On Windows,
    opens the directory with ``GENERIC_WRITE`` and ``FILE_FLAG_BACKUP_SEMANTICS``
    and calls ``FlushFileBuffers``; if host volume permissions reject flushing, returns
    ``False`` so callers distinguish pointer visibility from confirmed durability.
    """
    if sys.platform != "win32":
        fd: int | None = None
        try:
            fd = os.open(dir_path, os.O_RDONLY)
            os.fsync(fd)
            return True
        except OSError:
            return False
        finally:
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)

    k32 = _get_kernel32()
    handle = k32.CreateFileW(
        os.fspath(dir_path),
        _WIN_GENERIC_WRITE,
        _WIN_SHARE_ALL,
        None,
        _WIN_OPEN_EXISTING,
        _WIN_FLAG_BACKUP_SEMANTICS,
        None,
    )
    if handle == _WIN_INVALID_HANDLE:
        return False
    try:
        return bool(k32.FlushFileBuffers(handle))
    except OSError:
        return False
    finally:
        k32.CloseHandle(handle)


def atomic_replace_file(
    src: Path,
    dst: Path,
    *,
    max_retries: int = 8,
    base_delay_seconds: float = 0.005,
) -> None:
    """Atomically replace ``dst`` with ``src``, retrying transient Windows share errors."""
    last_exc: OSError | None = None
    attempts = max(1, max_retries if os.name == "nt" else 1)
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError as exc:
            last_exc = exc
            winerr = getattr(exc, "winerror", None)
            if (
                os.name == "nt"
                and winerr in _WINDOWS_RETRYABLE_WINERRORS
                and attempt + 1 < attempts
            ):
                time.sleep(base_delay_seconds * (1 << min(attempt, 4)))
                continue
            break
        except OSError as exc:
            last_exc = exc
            break
    raise UVMCheckpointError(f"Failed atomic file replace {src} -> {dst}: {last_exc}") from last_exc


if sys.platform != "win32":

    def _posix_try_kernel_rename_no_replace(src_dir: Path, dst_dir: Path) -> bool:
        """Attempt kernel atomic RENAME_NOREPLACE / RENAME_EXCL; return False if unsupported."""
        libc = _get_posix_libc()
        if libc is None:
            return False

        src_b = os.fsencode(src_dir)
        dst_b = os.fsencode(dst_dir)

        if sys.platform.startswith("linux"):
            fn = getattr(libc, "renameat2", None)
            if fn is None:
                return False
            fn.argtypes = [
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_uint,
            ]
            fn.restype = ctypes.c_int
            ctypes.set_errno(0)
            rc = int(fn(_AT_FDCWD, src_b, _AT_FDCWD, dst_b, _LINUX_RENAME_NOREPLACE))
            if rc == 0:
                return True
            err = ctypes.get_errno()
            if err in _UNSUPPORTED_NOREPLACE_ERRNOS:
                return False
            if err in (errno.EEXIST, errno.ENOTEMPTY):
                raise UVMCheckpointError(f"Target directory already exists: {dst_dir}")
            raise UVMCheckpointError(
                f"Failed to promote directory {src_dir} -> {dst_dir}: {os.strerror(err)}"
            )

        if sys.platform == "darwin":
            fn = getattr(libc, "renamex_np", None)
            if fn is None:
                return False
            fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
            fn.restype = ctypes.c_int
            ctypes.set_errno(0)
            rc = int(fn(src_b, dst_b, _DARWIN_RENAME_EXCL))
            if rc == 0:
                return True
            err = ctypes.get_errno()
            if err in _UNSUPPORTED_NOREPLACE_ERRNOS:
                return False
            if err in (errno.EEXIST, errno.ENOTEMPTY):
                raise UVMCheckpointError(f"Target directory already exists: {dst_dir}")
            raise UVMCheckpointError(
                f"Failed to promote directory {src_dir} -> {dst_dir}: {os.strerror(err)}"
            )

        return False

    def _posix_cooperative_locked_rename(
        src: Path, dst: Path, *, lock_filename: str, kind_label: str
    ) -> None:
        """Cooperative fallback when kernel non-overwriting rename/link is unavailable."""
        lock_path = dst.parent / lock_filename
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                if os.path.lexists(dst):
                    raise UVMCheckpointError(f"Target {kind_label} already exists: {dst}")
                try:
                    os.rename(src, dst)
                except (FileExistsError, OSError) as exc:
                    if getattr(exc, "errno", None) in (errno.EEXIST, errno.ENOTEMPTY):
                        raise UVMCheckpointError(
                            f"Target {kind_label} already exists: {dst}"
                        ) from exc
                    raise UVMCheckpointError(
                        f"Failed to promote {kind_label} {src} -> {dst}: {exc}"
                    ) from exc
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def atomic_rename_dir_no_overwrite(src_dir: Path, dst_dir: Path) -> bool:
    """Atomically promote ``src_dir`` to ``dst_dir`` without overwriting existing targets.

    - Windows (NTFS): ``os.rename`` fails natively with ``FileExistsError`` / ``WinError 183``
      when ``dst_dir`` exists (empty or non-empty) without overwriting.
    - Linux: uses kernel ``renameat2(..., RENAME_NOREPLACE)`` so empty or non-empty existing
      destinations fail atomically with ``EEXIST`` at VFS level.
    - macOS / fallback POSIX: tries ``renamex_np(..., RENAME_EXCL)`` on macOS and otherwise
      serializes check-and-rename under ``dst_dir.parent / '.dir_promote.lock'``.

    Preserves ``src_dir`` on failure and returns ``try_fsync_dir(dst_dir.parent)`` on success.
    """
    if sys.platform == "win32":
        try:
            os.rename(src_dir, dst_dir)
        except FileExistsError as exc:
            raise UVMCheckpointError(f"Target directory already exists: {dst_dir}") from exc
        except OSError as exc:
            raise UVMCheckpointError(
                f"Failed to promote directory {src_dir} -> {dst_dir}: {exc}"
            ) from exc
        return try_fsync_dir(dst_dir.parent)
    else:
        if not _posix_try_kernel_rename_no_replace(src_dir, dst_dir):
            _posix_cooperative_locked_rename(
                src_dir,
                dst_dir,
                lock_filename=".dir_promote.lock",
                kind_label="directory",
            )
        return try_fsync_dir(dst_dir.parent)


def atomic_rename_file_no_overwrite(src_file: Path, dst_file: Path) -> bool:
    """Atomically promote regular file ``src_file`` to ``dst_file`` without overwriting.

    - Windows: ``os.rename`` fails natively with ``FileExistsError`` when ``dst_file`` exists.
    - POSIX: uses ``os.link`` + ``idempotent_unlink`` (atomic VFS no-overwrite guarantee),
      falling back to cooperative locked rename only when hardlinks are unsupported.
    """
    if os.path.lexists(dst_file):
        raise UVMCheckpointError(f"Target file already exists: {dst_file}")
    if sys.platform == "win32":
        try:
            os.rename(src_file, dst_file)
        except FileExistsError as exc:
            raise UVMCheckpointError(f"Target file already exists: {dst_file}") from exc
        except OSError as exc:
            raise UVMCheckpointError(
                f"Failed to promote file {src_file} -> {dst_file}: {exc}"
            ) from exc
        return try_fsync_dir(dst_file.parent)
    else:
        try:
            os.link(src_file, dst_file)
        except FileExistsError as exc:
            raise UVMCheckpointError(f"Target file already exists: {dst_file}") from exc
        except OSError as exc:
            if exc.errno not in (
                errno.EPERM,
                errno.EXDEV,
                *_UNSUPPORTED_NOREPLACE_ERRNOS,
            ):
                raise UVMCheckpointError(
                    f"Failed to promote file {src_file} -> {dst_file}: {exc}"
                ) from exc
            _posix_cooperative_locked_rename(
                src_file,
                dst_file,
                lock_filename=".file_promote.lock",
                kind_label="file",
            )
            return try_fsync_dir(dst_file.parent)
        idempotent_unlink(src_file)
        return try_fsync_dir(dst_file.parent)


def _create_unique_temp_fd(parent_dir: Path, prefix: str) -> tuple[int, Path]:
    parent_dir.mkdir(parents=True, exist_ok=True)
    for _ in range(16):
        tmp_path = parent_dir / f".tmp_{prefix}_{uuid.uuid4().hex}"
        try:
            fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            return fd, tmp_path
        except FileExistsError:
            continue
        except OSError as exc:
            raise UVMCheckpointError(
                f"Failed to create staging file in {parent_dir}: {exc}"
            ) from exc
    raise UVMCheckpointError(f"Exhausted temporary filenames in {parent_dir}.")


def write_atomic_bytes(
    target: Path,
    data: bytes,
    *,
    prefix: str = "atomic",
) -> bool:
    """Write ``data`` atomically to ``target`` via temp file, fsync, and replace.

    Returns ``True`` if parent directory metadata flush succeeded, ``False`` otherwise.
    """
    fd, tmp_path = _create_unique_temp_fd(target.parent, prefix)
    closed = False
    replaced = False
    try:
        view = memoryview(data)
        total = 0
        while total < len(view):
            written = os.write(fd, view[total:])
            if written <= 0:
                raise OSError(f"Short write while writing {tmp_path}.")
            total += written
        os.fsync(fd)
        os.close(fd)
        closed = True
        atomic_replace_file(tmp_path, target)
        replaced = True
    except UVMCheckpointError:
        raise
    except OSError as exc:
        raise UVMCheckpointError(f"Failed atomic write to {target}: {exc}") from exc
    finally:
        if not closed:
            with contextlib.suppress(OSError):
                os.close(fd)
        if not replaced:
            idempotent_unlink(tmp_path)
    return try_fsync_dir(target.parent)


def write_atomic_json(
    target: Path,
    payload: Any,
    *,
    prefix: str = "json",
    indent: int | None = 2,
) -> bool:
    """Serialize ``payload`` cleanly (rejecting NaN/Inf) and write atomically to ``target``."""
    try:
        serialized = json.dumps(
            payload,
            sort_keys=True,
            indent=indent,
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise UVMCheckpointError(f"Failed to serialize JSON payload for {target}: {exc}") from exc
    return write_atomic_bytes(target, (serialized + "\n").encode("utf-8"), prefix=prefix)


def idempotent_unlink(
    path: Path,
) -> Literal["unlinked", "already_gone", "deferred_permission"]:
    """Unlink ``path`` idempotently, handling Windows delete-pending/share contention."""
    try:
        os.unlink(path)
        return "unlinked"
    except FileNotFoundError:
        return "already_gone"
    except PermissionError as exc:
        winerr = getattr(exc, "winerror", None)
        if os.name == "nt" and winerr in _WINDOWS_RETRYABLE_WINERRORS:
            return "deferred_permission"
        raise UVMCheckpointError(f"Permission error unlinking {path}: {exc}") from exc
    except OSError as exc:
        raise UVMCheckpointError(f"Failed to unlink {path}: {exc}") from exc
