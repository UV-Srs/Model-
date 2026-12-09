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

from uvm.core.device import devices_match, get_device_info, is_cuda_available, resolve_device
from uvm.core.exceptions import UVMConfigError, UVMDeviceError

REPRODUCIBILITY_LIMITATIONS: tuple[str, ...] = (
    "Bitwise determinism is not guaranteed across different CPU/GPU hardware or OS builds.",
    "CPU vs. CUDA execution follows distinct floating-point accumulation orders.",
    "PyTorch uses warn_only=True when deterministic=True; ops lacking deterministic CUDA kernels "
    "may emit warnings and remain non-deterministic.",
    "Data-order determinism requires passing the same seed/epoch schedule and batch size.",
)


def _validate_seed(seed: Any, name: str = "seed") -> int:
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


def _prepare_global_rng_restore(
    state: Mapping[str, Any],
    *,
    allow_partial_cuda_restore: bool = False,
) -> dict[str, Any]:
    """Validate global RNG snapshot without mutating global Python, NumPy, or PyTorch RNGs."""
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
        py_tuple = (int(py_ver), tuple(int(x) for x in py_internal), py_gauss)
        random.Random(0).setstate(py_tuple)
        np_keys_arr = np.array(np_raw["state"], dtype=np.uint32)
        np_tuple = (
            str(np_raw["bit_generator"]),
            np_keys_arr,
            int(np_raw["pos"]),
            int(np_raw["has_gauss"]),
            float(np_raw["cached_gaussian"]),
        )
        np.random.RandomState(0).set_state(np_tuple)
        cpu_cloned = cpu_state.cpu().clone()
        torch.Generator(device="cpu").set_state(cpu_cloned)
    except (RuntimeError, TypeError, ValueError, OverflowError) as exc:
        raise UVMConfigError(f"Failed to validate CPU RNG state: {exc}") from exc

    return {
        "py_tuple": py_tuple,
        "np_tuple": np_tuple,
        "cpu_state": cpu_cloned,
        "parsed_cuda": parsed_cuda,
        "cuda_can_restore": cuda_can_restore,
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
    prepared = _prepare_global_rng_restore(
        state, allow_partial_cuda_restore=allow_partial_cuda_restore
    )
    try:
        random.setstate(prepared["py_tuple"])
        np.random.set_state(prepared["np_tuple"])
        torch.set_rng_state(prepared["cpu_state"])
    except (RuntimeError, TypeError, ValueError) as exc:
        raise UVMConfigError(f"Failed to restore CPU RNG state: {exc}") from exc

    cuda_can_restore = bool(prepared["cuda_can_restore"])
    if cuda_can_restore:
        torch.cuda.set_rng_state_all(prepared["parsed_cuda"])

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


def _parse_python_rng_state(py_raw: Any) -> tuple[int, tuple[int, ...], float | None]:
    if isinstance(py_raw, (str, bytes)) or not isinstance(py_raw, Sequence) or len(py_raw) != 3:
        raise UVMConfigError("ScopedRNGContext state missing valid 'python_rng_state' 3-tuple.")
    py_ver, py_internal, py_gauss = py_raw
    if isinstance(py_ver, bool) or not isinstance(py_ver, int):
        raise UVMConfigError("Invalid Python RNG state version in ScopedRNGContext state.")
    if isinstance(py_internal, (str, bytes)) or not isinstance(py_internal, Sequence):
        raise UVMConfigError("Invalid Python RNG internal sequence in ScopedRNGContext state.")
    parsed_internal: list[int] = []
    for item in py_internal:
        if isinstance(item, bool) or not isinstance(item, int):
            raise UVMConfigError("Python RNG internal state entries must be integers.")
        parsed_internal.append(int(item))

    parsed_gauss: float | None = None
    if py_gauss is not None:
        if isinstance(py_gauss, bool) or not isinstance(py_gauss, (int, float)):
            raise UVMConfigError("Python RNG gauss state must be a finite float or None.")
        fgauss = float(py_gauss)
        if not math.isfinite(fgauss):
            raise UVMConfigError("Python RNG gauss state must be finite.")
        parsed_gauss = fgauss

    return int(py_ver), tuple(parsed_internal), parsed_gauss


_PCG64_128BIT_LIMIT = 1 << 128
_PCG64_UINT32_LIMIT = 1 << 32


def _parse_pcg64_int(value: Any, name: str, *, max_exclusive: int = _PCG64_128BIT_LIMIT) -> int:
    if isinstance(value, bool):
        raise UVMConfigError(f"PCG64 field {name!r} must not be bool.")
    if isinstance(value, int):
        ival = int(value)
    elif isinstance(value, str) and value.strip():
        try:
            ival = int(value.strip(), 10)
        except ValueError as exc:
            raise UVMConfigError(f"Invalid integer string for PCG64 field {name!r}: {exc}") from exc
    else:
        raise UVMConfigError(f"PCG64 field {name!r} must be an int or base-10 int string.")
    if ival < 0 or ival >= max_exclusive:
        raise UVMConfigError(
            f"PCG64 field {name!r} out of valid range [0, {max_exclusive}): got {ival}."
        )
    return ival


def _parse_pcg64_state(np_raw: Any) -> dict[str, Any]:
    if not isinstance(np_raw, Mapping):
        raise UVMConfigError("ScopedRNGContext state missing valid 'numpy_rng_state' mapping.")
    if np_raw.get("bit_generator") != "PCG64":
        raise UVMConfigError(
            f"Unsupported numpy bit_generator {np_raw.get('bit_generator')!r}; expected 'PCG64'."
        )
    has_uint32 = np_raw.get("has_uint32")
    uinteger = np_raw.get("uinteger")
    inner = np_raw.get("state")
    if isinstance(has_uint32, bool) or not isinstance(has_uint32, int) or has_uint32 not in {0, 1}:
        raise UVMConfigError("PCG64 state missing valid 'has_uint32' (0 or 1).")
    parsed_uinteger = _parse_pcg64_int(
        uinteger, "numpy_rng_state.uinteger", max_exclusive=_PCG64_UINT32_LIMIT
    )
    if not isinstance(inner, Mapping) or "state" not in inner or "inc" not in inner:
        raise UVMConfigError("PCG64 state missing inner {'state', 'inc'} mapping.")

    return {
        "bit_generator": "PCG64",
        "state": {
            "state": _parse_pcg64_int(
                inner["state"], "numpy_rng_state.state.state", max_exclusive=_PCG64_128BIT_LIMIT
            ),
            "inc": _parse_pcg64_int(
                inner["inc"], "numpy_rng_state.state.inc", max_exclusive=_PCG64_128BIT_LIMIT
            ),
        },
        "has_uint32": int(has_uint32),
        "uinteger": parsed_uinteger,
    }


def _parse_uint8_state_tensor(raw: Any, label: str) -> torch.Tensor:
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, int) or not (0 <= item <= 255):
                raise UVMConfigError(f"Invalid byte element in {label!r}.")
        tensor = torch.tensor(list(raw), dtype=torch.uint8)
    elif isinstance(raw, torch.Tensor):
        if raw.dtype != torch.uint8 or raw.ndim != 1:
            raise UVMConfigError(
                f"{label!r} must be a 1D uint8 torch.Tensor, "
                f"got dtype={raw.dtype}, shape={tuple(raw.shape)}."
            )
        tensor = raw.detach().cpu().clone()
    else:
        raise UVMConfigError(f"{label!r} must be a 1D uint8 torch.Tensor.")
    if tensor.ndim != 1 or tensor.numel() == 0:
        raise UVMConfigError(f"{label!r} must be a non-empty 1D uint8 torch.Tensor.")
    return tensor


def _parse_saved_rng_device(raw_device: Any) -> torch.device:
    if not isinstance(raw_device, str) or not raw_device.strip():
        raise UVMConfigError(f"ScopedRNGContext state invalid 'device': {raw_device!r}.")
    try:
        parsed = torch.device(raw_device.strip())
    except (RuntimeError, ValueError) as exc:
        raise UVMConfigError(
            f"ScopedRNGContext state invalid device specification {raw_device!r}: {exc}"
        ) from exc
    if parsed.type not in {"cpu", "cuda"}:
        raise UVMConfigError(
            f"ScopedRNGContext state unsupported device type {parsed.type!r}."
        )
    if parsed.type == "cpu":
        return torch.device("cpu")
    return parsed


def validate_scoped_rng_state_dict(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Validate structure and types of a serialized ``ScopedRNGContext`` state payload."""
    if not isinstance(state_dict, Mapping):
        raise UVMConfigError(
            f"ScopedRNGContext state_dict must be a Mapping, got {type(state_dict).__name__}."
        )
    fmt_ver = state_dict.get("format_version")
    if isinstance(fmt_ver, bool) or fmt_ver != 1:
        raise UVMConfigError(
            f"Unsupported ScopedRNGContext state_dict format_version {fmt_ver!r}; expected 1."
        )
    seed = _validate_seed(state_dict.get("seed"), "seed")
    req_exact = state_dict.get("require_exact_device_rng")
    if not isinstance(req_exact, bool):
        raise UVMConfigError(
            "ScopedRNGContext state 'require_exact_device_rng' must be a bool."
        )
    saved_dev = _parse_saved_rng_device(state_dict.get("device"))
    py_state = _parse_python_rng_state(state_dict.get("python_rng_state"))
    np_state = _parse_pcg64_state(state_dict.get("numpy_rng_state"))
    cpu_tensor = _parse_uint8_state_tensor(
        state_dict.get("cpu_generator_state"), "cpu_generator_state"
    )
    raw_cuda = state_dict.get("cuda_generator_state")
    cuda_tensor: torch.Tensor | None = None
    if raw_cuda is not None:
        cuda_tensor = _parse_uint8_state_tensor(raw_cuda, "cuda_generator_state")
    if saved_dev.type == "cuda" and cuda_tensor is None:
        raise UVMConfigError(
            "ScopedRNGContext state for CUDA device is missing 'cuda_generator_state'."
        )
    if saved_dev.type == "cpu" and cuda_tensor is not None:
        raise UVMConfigError(
            "ScopedRNGContext state for CPU device unexpectedly contains 'cuda_generator_state'."
        )

    # Probe temporary isolated RNG backends without mutating any caller or global RNG state.
    try:
        probe_py = random.Random(0)
        probe_py.setstate(py_state)

        probe_np = np.random.Generator(np.random.PCG64(0))
        probe_np.bit_generator.state = np_state

        probe_cpu = torch.Generator(device="cpu")
        probe_cpu.set_state(cpu_tensor.cpu().clone())
    except (RuntimeError, TypeError, ValueError, OverflowError) as exc:
        raise UVMConfigError(f"Malformed ScopedRNGContext CPU RNG stream state: {exc}") from exc

    if cuda_tensor is not None and is_cuda_available():
        dev_count = int(torch.cuda.device_count())
        probe_idx = 0 if saved_dev.index is None else int(saved_dev.index)
        if 0 <= probe_idx < dev_count:
            try:
                probe_cuda = create_generator(0, device=torch.device("cuda", probe_idx))
                probe_cuda.set_state(cuda_tensor.cpu().clone())
            except (RuntimeError, TypeError, ValueError, OverflowError) as exc:
                raise UVMConfigError(
                    f"Malformed ScopedRNGContext CUDA generator state: {exc}"
                ) from exc

    return {
        "format_version": 1,
        "seed": seed,
        "device": saved_dev,
        "require_exact_device_rng": req_exact,
        "python_rng_state": py_state,
        "numpy_rng_state": np_state,
        "cpu_generator_state": cpu_tensor,
        "cuda_generator_state": cuda_tensor,
    }


class ScopedRNGContext:
    """Instance-owned isolated RNG streams (Python, NumPy PCG64, PyTorch CPU/CUDA).

    Unlike ``set_seed()``, ``get_rng_state()``, and ``set_rng_state()``, this class
    never reads or mutates process-global RNG state in ``random``, ``numpy.random``,
    or ``torch``.
    """

    def __init__(
        self,
        seed: int = 0,
        *,
        device: str | torch.device | None = None,
        require_exact_device_rng: bool = True,
    ) -> None:
        self._seed: int = _validate_seed(seed, "seed")
        if not isinstance(require_exact_device_rng, bool):
            raise UVMConfigError(
                "require_exact_device_rng must be a bool, "
                f"got {type(require_exact_device_rng).__name__}."
            )
        self._device: torch.device = (
            torch.device("cpu") if device is None else resolve_device(device)
        )
        self._require_exact_device_rng: bool = require_exact_device_rng

        self._python_rng: random.Random = random.Random(self._seed)
        self._numpy_rng: np.random.Generator = np.random.Generator(np.random.PCG64(self._seed))
        self._cpu_generator: torch.Generator = create_generator(self._seed, device="cpu")
        self._cuda_generator: torch.Generator | None = (
            create_generator(self._seed, device=self._device)
            if self._device.type == "cuda"
            else None
        )

    @property
    def seed(self) -> int:
        """Return the base integer seed configured on this context."""
        return self._seed

    @property
    def device(self) -> torch.device:
        """Return the canonical target device bound to this context."""
        return self._device

    @property
    def require_exact_device_rng(self) -> bool:
        """Return whether cross-device RNG restoration raises ``UVMDeviceError``."""
        return self._require_exact_device_rng

    @property
    def python_rng(self) -> random.Random:
        """Return the instance-owned ``random.Random`` stream."""
        return self._python_rng

    @property
    def numpy_rng(self) -> np.random.Generator:
        """Return the instance-owned ``numpy.random.Generator`` (PCG64) stream."""
        return self._numpy_rng

    @property
    def cpu_generator(self) -> torch.Generator:
        """Return the instance-owned CPU ``torch.Generator``."""
        return self._cpu_generator

    @property
    def cuda_generator(self) -> torch.Generator | None:
        """Return the instance-owned CUDA ``torch.Generator`` if bound to CUDA, else None."""
        return self._cuda_generator

    @property
    def torch_generator(self) -> torch.Generator:
        """Return the primary ``torch.Generator`` matching ``self.device``."""
        if self._cuda_generator is not None:
            return self._cuda_generator
        return self._cpu_generator

    def generator_for(self, device: str | torch.device | None = None) -> torch.Generator:
        """Return an instance generator compatible with ``device`` or raise ``UVMDeviceError``."""
        if device is None:
            return self.torch_generator
        target = resolve_device(device)
        if target.type == "cpu":
            return self._cpu_generator
        if self._cuda_generator is not None and devices_match(target, self._device):
            return self._cuda_generator
        raise UVMDeviceError(
            f"ScopedRNGContext bound to device {self._device} does not have a matching "
            f"CUDA generator for target device {target}."
        )

    def state_dict(self) -> dict[str, Any]:
        """Capture pure-primitive + uint8 ByteTensor RNG snapshot compatible with weights_only."""
        py_ver, py_internal, py_gauss = self._python_rng.getstate()
        bg_state = self._numpy_rng.bit_generator.state
        return {
            "format_version": 1,
            "seed": int(self._seed),
            "device": str(self._device),
            "require_exact_device_rng": bool(self._require_exact_device_rng),
            "python_rng_state": (int(py_ver), [int(x) for x in py_internal], py_gauss),
            "numpy_rng_state": {
                "bit_generator": str(bg_state["bit_generator"]),
                "has_uint32": int(bg_state["has_uint32"]),
                "uinteger": int(bg_state["uinteger"]),
                "state": {
                    "state": str(int(bg_state["state"]["state"])),
                    "inc": str(int(bg_state["state"]["inc"])),
                },
            },
            "cpu_generator_state": self._cpu_generator.get_state().detach().cpu().clone(),
            "cuda_generator_state": (
                self._cuda_generator.get_state().detach().cpu().clone()
                if self._cuda_generator is not None
                else None
            ),
        }

    def _prepare_restore(
        self,
        state_dict: Mapping[str, Any],
        *,
        require_exact_device_rng: bool | None = None,
    ) -> tuple[dict[str, Any], dict[str, bool]]:
        """Validate and construct temporary restored RNG streams without mutating ``self``."""
        if require_exact_device_rng is not None and not isinstance(
            require_exact_device_rng, bool
        ):
            raise UVMConfigError(
                "require_exact_device_rng must be a bool or None, "
                f"got {type(require_exact_device_rng).__name__}."
            )
        exact_policy = (
            self._require_exact_device_rng
            if require_exact_device_rng is None
            else require_exact_device_rng
        )
        parsed = validate_scoped_rng_state_dict(state_dict)
        saved_dev: torch.device = parsed["device"]

        # Build temporary instances so failed validation never leaves self partially mutated.
        try:
            tmp_py = random.Random(0)
            tmp_py.setstate(parsed["python_rng_state"])

            tmp_np = np.random.Generator(np.random.PCG64(0))
            tmp_np.bit_generator.state = parsed["numpy_rng_state"]

            tmp_cpu = torch.Generator(device="cpu")
            tmp_cpu.set_state(parsed["cpu_generator_state"].cpu().clone())
        except (RuntimeError, TypeError, ValueError, OverflowError) as exc:
            raise UVMConfigError(f"Failed to restore ScopedRNGContext CPU streams: {exc}") from exc

        cuda_restored = False
        tmp_cuda: torch.Generator | None = self._cuda_generator
        same_device_type = saved_dev.type == self._device.type
        exact_cuda_match = (
            same_device_type
            and saved_dev.type == "cuda"
            and (
                saved_dev.index is None
                or self._device.index is None
                or saved_dev.index == self._device.index
            )
        )
        device_matches = (
            saved_dev.type == "cpu" and self._device.type == "cpu"
        ) or exact_cuda_match

        if not device_matches:
            if exact_policy:
                raise UVMDeviceError(
                    "Cross-device ScopedRNGContext restore rejected: snapshot was saved on "
                    f"device {str(saved_dev)!r}, current context is bound to "
                    f"{str(self._device)!r}. Pass require_exact_device_rng=False to opt in "
                    "to CPU/Python/NumPy-only restore."
                )
        elif parsed["cuda_generator_state"] is not None and self._cuda_generator is not None:
            try:
                candidate_cuda = create_generator(0, device=self._device)
                candidate_cuda.set_state(parsed["cuda_generator_state"].cpu().clone())
            except (RuntimeError, TypeError, ValueError, OverflowError) as exc:
                raise UVMDeviceError(
                    f"Failed to restore ScopedRNGContext CUDA generator on {self._device}: {exc}"
                ) from exc
            tmp_cuda = candidate_cuda
            cuda_restored = True

        prepared = {
            "seed": parsed["seed"],
            "python_rng": tmp_py,
            "numpy_rng": tmp_np,
            "cpu_generator": tmp_cpu,
            "cuda_generator": tmp_cuda,
        }
        status = {
            "python": True,
            "numpy": True,
            "torch_cpu": True,
            "torch_cuda": cuda_restored,
        }
        return prepared, status

    def _apply_prepared_restore(
        self,
        prepared: Mapping[str, Any],
        status: Mapping[str, bool],
    ) -> dict[str, bool]:
        self._seed = int(prepared["seed"])
        self._python_rng = prepared["python_rng"]
        self._numpy_rng = prepared["numpy_rng"]
        self._cpu_generator = prepared["cpu_generator"]
        self._cuda_generator = prepared["cuda_generator"]
        return dict(status)

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        *,
        require_exact_device_rng: bool | None = None,
    ) -> dict[str, bool]:
        """Validate and atomically restore isolated RNG streams without touching global RNGs."""
        prepared, status = self._prepare_restore(
            state_dict,
            require_exact_device_rng=require_exact_device_rng,
        )
        return self._apply_prepared_restore(prepared, status)

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Mapping[str, Any],
        *,
        device: str | torch.device | None = None,
        require_exact_device_rng: bool | None = None,
    ) -> ScopedRNGContext:
        """Construct a fresh ``ScopedRNGContext`` from a validated ``state_dict``."""
        parsed = validate_scoped_rng_state_dict(state_dict)
        policy = (
            parsed["require_exact_device_rng"]
            if require_exact_device_rng is None
            else require_exact_device_rng
        )
        target_device: torch.device = (
            parsed["device"] if device is None else resolve_device(device)
        )
        ctx = cls(
            seed=parsed["seed"],
            device=target_device,
            require_exact_device_rng=policy,
        )
        ctx.load_state_dict(state_dict, require_exact_device_rng=policy)
        return ctx
