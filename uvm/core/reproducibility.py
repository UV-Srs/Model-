"""Deterministic random seed, RNG state, data-order, and experiment metadata utilities.

Purpose:
    Provide reproducible RNG seeding, RNG snapshot capture/restoration, deterministic
    data-order index generation, and experiment configuration/environment serialization
    across Python, NumPy, and PyTorch (CPU and CUDA) without silently clobbering
    existing global deterministic settings unless explicitly requested.

Public Interfaces:
    - ``set_seed(seed, deterministic=None) -> int``
    - ``get_rng_state() -> dict[str, Any]``
    - ``set_rng_state(state) -> None``
    - ``create_generator(seed, device=None) -> torch.Generator``
    - ``deterministic_shuffle_indices(num_samples, *, seed=None, epoch=0, ...) -> torch.Tensor``
    - ``normalize_experiment_config(config) -> dict[str, Any]``
    - ``compute_experiment_config_hash(config) -> str``
    - ``capture_reproducibility_metadata(...) -> dict[str, Any]``
    - ``REPRODUCIBILITY_LIMITATIONS``

Dependencies:
    ``hashlib``, ``json``, ``platform``, ``random``, ``datetime``, ``pathlib``,
    ``numpy``, ``torch``, ``uvm.core.device``, ``uvm.core.exceptions``.

Error Conditions:
    Raises ``UVMConfigError`` on invalid seeds, malformed RNG state dictionaries,
    unsupported config types, or invalid shuffling bounds; raises ``UVMDeviceError``
    when CUDA RNG state or generator device resolution cannot be satisfied.

Known Limitations:
    Bitwise determinism is NOT guaranteed across CPU vs. CUDA, across different GPU
    architectures or CUDA/cuDNN driver versions, or when operations use non-deterministic
    GPU atomic reductions (``torch.use_deterministic_algorithms(..., warn_only=True)``).
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from uvm.core.device import get_device_info, is_cuda_available, resolve_device
from uvm.core.exceptions import UVMConfigError, UVMDeviceError

REPRODUCIBILITY_LIMITATIONS: tuple[str, ...] = (
    "Bitwise determinism is not guaranteed across different CPU/GPU hardware or OS builds.",
    "CPU vs. CUDA execution follows distinct floating-point accumulation orders.",
    "PyTorch uses warn_only=True when deterministic=True; ops lacking deterministic CUDA kernels "
    "may emit warnings and remain non-deterministic.",
    "Data-order determinism requires passing the same seed/epoch schedule and batch size.",
)


def _validate_seed(seed: int, name: str = "seed") -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise UVMConfigError(f"{name} must be a non-negative integer, got {seed!r}.")
    return seed


def _serialize_config_value(value: Any, path: str) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, float):
        fval = float(value)
        if not math.isfinite(fval):
            raise UVMConfigError(
                f"Experiment config at {path!r} contains non-finite float {value!r}."
            )
        return fval
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (torch.device, torch.dtype)):
        return str(value)
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise UVMConfigError(
                    f"Experiment config keys must be strings at {path!r}, "
                    f"got {type(key).__name__}."
                )
            normalized[key] = _serialize_config_value(item, f"{path}.{key}" if path else key)
        return normalized
    if isinstance(value, (list, tuple)):
        return [
            _serialize_config_value(item, f"{path}[{idx}]") for idx, item in enumerate(value)
        ]
    raise UVMConfigError(
        f"Unsupported non-JSON-serializable value of type {type(value).__name__} "
        f"at config path {path!r}."
    )


def normalize_experiment_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and convert an experiment configuration mapping to JSON-safe primitives."""
    if not isinstance(config, Mapping):
        raise UVMConfigError(
            f"Experiment config must be a Mapping, got {type(config).__name__}."
        )
    result: dict[str, Any] = _serialize_config_value(config, "")
    return result


def compute_experiment_config_hash(config: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest over normalized experiment config JSON."""
    normalized = normalize_experiment_config(config)
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def set_seed(seed: int, deterministic: bool | None = None) -> int:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible execution.

    Args:
        seed: Non-negative integer seed.
        deterministic: Optional PyTorch deterministic-algorithms override. When
            ``None`` (default), existing global deterministic settings are preserved.
            When ``True`` or ``False``, updates ``torch.use_deterministic_algorithms``
            with ``warn_only=True`` and configures ``cudnn.deterministic`` / ``benchmark``.

    Returns:
        The validated seed value.

    Raises:
        UVMConfigError: If ``seed`` is invalid or ``deterministic`` is not ``bool | None``.
    """
    _validate_seed(seed, "seed")
    if deterministic is not None and not isinstance(deterministic, bool):
        raise UVMConfigError(
            f"deterministic must be a bool or None, got {type(deterministic).__name__}."
        )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if is_cuda_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic is not None:
        torch.use_deterministic_algorithms(deterministic, warn_only=True)
        if is_cuda_available():
            torch.backends.cudnn.deterministic = deterministic
            if deterministic:
                torch.backends.cudnn.benchmark = False
    return seed


def get_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, and PyTorch CPU/CUDA RNG state for safe checkpointing.

    Note:
        NumPy state arrays are converted to ``list[int]`` and PyTorch RNG states use
        cloned ``torch.ByteTensor`` objects so the returned payload remains 100%
        compatible with ``torch.load(..., weights_only=True)``.
    """
    py_ver, py_state, py_gauss = random.getstate()
    np_algo, np_keys, np_pos, np_has_gauss, np_cached_gauss = np.random.get_state()
    cuda_states = (
        [state.detach().clone() for state in torch.cuda.get_rng_state_all()]
        if is_cuda_available()
        else []
    )
    return {
        "python_rng_state": (int(py_ver), [int(x) for x in py_state], py_gauss),
        "numpy_rng_state": {
            "bit_generator": str(np_algo),
            "state": [int(x) for x in np.asarray(np_keys, dtype=np.uint32).tolist()],
            "pos": int(np_pos),
            "has_gauss": int(np_has_gauss),
            "cached_gaussian": float(np_cached_gauss),
        },
        "torch_cpu_rng_state": torch.get_rng_state().detach().clone(),
        "torch_cuda_rng_state_all": cuda_states,
        "deterministic_algorithms_enabled": bool(torch.are_deterministic_algorithms_enabled()),
    }


def set_rng_state(
    state: Mapping[str, Any],
    *,
    allow_partial_cuda_restore: bool = False,
) -> dict[str, bool]:
    """Restore Python, NumPy, and PyTorch CPU/CUDA RNG state captured by ``get_rng_state``.

    Args:
        state: Snapshot dictionary returned by ``get_rng_state()``.
        allow_partial_cuda_restore: Opt-in flag allowing CPU-only RNG restoration
            (Python, NumPy, PyTorch CPU) when the snapshot includes CUDA RNG state that
            cannot be restored on the current host (for example, CUDA unavailable or
            mismatched GPU count). Default ``False`` raises ``UVMDeviceError`` rather
            than silently dropping CUDA RNG state.

    Returns:
        Mapping of restored backends: ``{"python": True, "numpy": True, "torch_cpu": True,
        "torch_cuda": <bool>}``.
    """
    if not isinstance(state, Mapping):
        raise UVMConfigError(f"RNG state must be a Mapping, got {type(state).__name__}.")
    if not isinstance(allow_partial_cuda_restore, bool):
        raise UVMConfigError(
            "allow_partial_cuda_restore must be a bool, "
            f"got {type(allow_partial_cuda_restore).__name__}."
        )

    py_raw = state.get("python_rng_state")
    if not isinstance(py_raw, Sequence) or len(py_raw) != 3:
        raise UVMConfigError("RNG state missing valid 'python_rng_state' 3-tuple.")
    py_ver, py_internal, py_gauss = py_raw
    if isinstance(py_ver, bool) or not isinstance(py_ver, int):
        raise UVMConfigError("Invalid Python RNG state version.")
    if not isinstance(py_internal, Sequence):
        raise UVMConfigError("Invalid Python RNG internal state sequence.")

    np_raw = state.get("numpy_rng_state")
    if not isinstance(np_raw, Mapping):
        raise UVMConfigError("RNG state missing valid 'numpy_rng_state' mapping.")
    required_np_keys = {"bit_generator", "state", "pos", "has_gauss", "cached_gaussian"}
    if not required_np_keys.issubset(np_raw.keys()):
        raise UVMConfigError("numpy_rng_state missing required MT19937 fields.")

    cpu_state = state.get("torch_cpu_rng_state")
    if isinstance(cpu_state, Sequence) and not isinstance(cpu_state, (str, bytes)):
        cpu_state = torch.tensor(list(cpu_state), dtype=torch.uint8)
    if not isinstance(cpu_state, torch.Tensor) or cpu_state.dtype != torch.uint8:
        raise UVMConfigError("RNG state missing valid uint8 torch.Tensor 'torch_cpu_rng_state'.")

    cuda_raw = state.get("torch_cuda_rng_state_all", [])
    if not isinstance(cuda_raw, Sequence) or isinstance(cuda_raw, (str, bytes)):
        raise UVMConfigError("Invalid 'torch_cuda_rng_state_all' sequence.")

    parsed_cuda: list[torch.Tensor] = []
    for entry in cuda_raw:
        tensor_entry = (
            torch.tensor(list(entry), dtype=torch.uint8)
            if isinstance(entry, Sequence) and not isinstance(entry, (str, bytes))
            else entry
        )
        if not isinstance(tensor_entry, torch.Tensor) or tensor_entry.dtype != torch.uint8:
            raise UVMConfigError("Invalid uint8 tensor in 'torch_cuda_rng_state_all'.")
        parsed_cuda.append(tensor_entry.cpu().clone())

    cuda_avail = is_cuda_available()
    cuda_can_restore = False
    if parsed_cuda:
        if not cuda_avail:
            if not allow_partial_cuda_restore:
                raise UVMDeviceError(
                    "Checkpoint contains CUDA RNG state, but CUDA is unavailable on this host. "
                    "Load with restore_rng=False or pass allow_partial_cuda_restore=True to "
                    "restore Python/NumPy/PyTorch CPU RNG states only."
                )
        else:
            dev_count = int(torch.cuda.device_count())
            if len(parsed_cuda) != dev_count:
                if not allow_partial_cuda_restore:
                    raise UVMDeviceError(
                        f"CUDA RNG state count ({len(parsed_cuda)}) does not match available CUDA "
                        f"device count ({dev_count})."
                    )
            else:
                cuda_can_restore = True

    try:
        random.setstate((int(py_ver), tuple(int(x) for x in py_internal), py_gauss))
        np_keys_arr = np.array(np_raw["state"], dtype=np.uint32)
        np.random.set_state(
            (
                str(np_raw["bit_generator"]),
                np_keys_arr,
                int(np_raw["pos"]),
                int(np_raw["has_gauss"]),
                float(np_raw["cached_gaussian"]),
            )
        )
        torch.set_rng_state(cpu_state.cpu().clone())
    except (RuntimeError, TypeError, ValueError) as exc:
        raise UVMConfigError(f"Failed to restore CPU RNG state: {exc}") from exc

    if cuda_can_restore:
        torch.cuda.set_rng_state_all(parsed_cuda)

    return {
        "python": True,
        "numpy": True,
        "torch_cpu": True,
        "torch_cuda": cuda_can_restore,
    }


def create_generator(seed: int, device: str | torch.device | None = None) -> torch.Generator:
    """Create an isolated seeded ``torch.Generator`` without mutating global RNG state."""
    _validate_seed(seed, "seed")
    target = torch.device("cpu") if device is None else resolve_device(device)
    gen = torch.Generator(device=target)
    gen.manual_seed(seed)
    return gen


def deterministic_shuffle_indices(
    num_samples: int,
    *,
    seed: int | None = None,
    epoch: int = 0,
    generator: torch.Generator | None = None,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Generate a reproducible index permutation of ``0..num_samples-1``.

    When ``seed`` is provided, derives a deterministic per-epoch generator without
    touching global PyTorch RNG state.
    """
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples < 0:
        raise UVMConfigError(
            f"num_samples must be a non-negative integer, got {num_samples!r}."
        )
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise UVMConfigError(f"epoch must be a non-negative integer, got {epoch!r}.")
    if seed is not None and generator is not None:
        raise UVMConfigError("Provide either 'seed' or 'generator', not both.")

    target = torch.device("cpu") if device is None else resolve_device(device)
    if num_samples == 0:
        return torch.empty((0,), dtype=torch.int64, device=target)

    active_gen: torch.Generator | None = generator
    if seed is not None:
        _validate_seed(seed, "seed")
        derived_seed = (seed * 1_000_003 + epoch) & 0x7FFF_FFFF_FFFF_FFFF
        active_gen = create_generator(derived_seed, device=target)

    if active_gen is not None:
        return torch.randperm(num_samples, generator=active_gen, device=target, dtype=torch.int64)
    return torch.randperm(num_samples, device=target, dtype=torch.int64)


def capture_reproducibility_metadata(
    *,
    seed: int | None = None,
    deterministic: bool | None = None,
    device: str | torch.device | None = None,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture environment, determinism flags, device metadata, and experiment config."""
    if seed is not None:
        _validate_seed(seed, "seed")
    if deterministic is not None and not isinstance(deterministic, bool):
        raise UVMConfigError(
            f"deterministic must be a bool or None, got {type(deterministic).__name__}."
        )

    resolved_dev = resolve_device(device) if device is not None else resolve_device("auto")
    dev_info = get_device_info(resolved_dev)
    cuda_avail = is_cuda_available()
    cudnn_det = bool(torch.backends.cudnn.deterministic) if cuda_avail else None
    cudnn_bench = bool(torch.backends.cudnn.benchmark) if cuda_avail else None

    normalized_cfg = normalize_experiment_config(config) if config is not None else None
    cfg_hash = (
        compute_experiment_config_hash(normalized_cfg) if normalized_cfg is not None else None
    )

    return {
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "deterministic_requested": deterministic,
        "deterministic_algorithms_enabled": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_deterministic": cudnn_det,
        "cudnn_benchmark": cudnn_bench,
        "python_version": str(platform.python_version()),
        "platform": str(platform.platform()),
        "numpy_version": str(np.__version__),
        "torch_version": str(torch.__version__),
        "cuda_available": cuda_avail,
        "cuda_built_version": str(torch.version.cuda) if torch.version.cuda is not None else None,
        "device": str(dev_info["device"]),
        "device_info": normalize_experiment_config(dev_info),
        "config": normalized_cfg,
        "config_hash": cfg_hash,
        "limitations": list(REPRODUCIBILITY_LIMITATIONS),
    }
