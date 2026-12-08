"""Atomic checkpointing and independent model bundle persistence.

Purpose:
    Save and restore model, optimizer, scheduler, training history, RNG state, and
    reproducibility configuration atomically using ``mkstemp`` + ``os.replace``, while
    guaranteeing model independence via isolated ``<model_id>`` bundles.

Public Interfaces:
    ``CHECKPOINT_FORMAT_VERSION``, ``SUPPORTED_CHECKPOINT_FORMAT_VERSIONS``,
    ``compute_config_hash``, ``save_checkpoint``, ``load_checkpoint``,
    ``save_independent_model``.

Dependencies:
    ``json``, ``os``, ``tempfile``, ``pathlib.Path``, ``torch``,
    ``uvm.core.exceptions``, ``uvm.core.module``, ``uvm.core.reproducibility``,
    ``uvm.training.history``, ``uvm.training.optimizers``, ``uvm.training.schedulers``.

Error Conditions:
    Raises ``UVMCheckpointError`` on missing/corrupt files, unsupported format versions,
    ``architecture_hash`` mismatches, or collisions with existing ``model_id`` bundles.

Known Limitations:
    Persists checkpoints via ``torch.save`` / ``torch.load(..., weights_only=True)``;
    ``safetensors`` and ONNX export are deferred to ``UVM Deploy v0.1``.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from uvm.core.exceptions import UVMCheckpointError, UVMConfigError
from uvm.core.module import UVMModule
from uvm.core.reproducibility import (
    ScopedRNGContext,
    _prepare_global_rng_restore,
    compute_experiment_config_hash,
    normalize_experiment_config,
    set_rng_state,
    validate_scoped_rng_state_dict,
)
from uvm.core.sampling import (
    DeterministicBatchLoader,
    DeterministicEpochSampler,
    validate_sampler_state_dict,
)
from uvm.core.specs import BindingHashes
from uvm.training.history import TrainingHistory
from uvm.training.optimizers import Optimizer
from uvm.training.schedulers import LRScheduler

CHECKPOINT_FORMAT_VERSION = 3
SUPPORTED_CHECKPOINT_FORMAT_VERSIONS: tuple[int, ...] = (1, 2, 3)


def compute_config_hash(config: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest for a JSON-serializable config."""
    return compute_experiment_config_hash(config)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".pt", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(dict(payload), tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _serialize_callbacks_state(callbacks: Any) -> list[dict[str, Any]] | None:
    if callbacks is None:
        return None
    if hasattr(callbacks, "state_dict") and callable(callbacks.state_dict):
        raw = callbacks.state_dict()
        if not isinstance(raw, list):
            raise UVMCheckpointError(
                f"Callback container state_dict() must return a list, got {type(raw).__name__}."
            )
        return [dict(item) for item in raw]
    if isinstance(callbacks, Iterable) and not isinstance(callbacks, (str, bytes, Mapping)):
        states: list[dict[str, Any]] = []
        for idx, cb in enumerate(callbacks):
            if not hasattr(cb, "state_dict") or not callable(cb.state_dict):
                raise UVMConfigError(
                    f"callbacks[{idx}] lacks state_dict() for checkpoint serialization."
                )
            states.append(dict(cb.state_dict()))
        return states
    raise UVMConfigError(
        f"callbacks must be CallbackList, sequence of callbacks, or None; "
        f"got {type(callbacks).__name__}."
    )


def _normalize_instance_binding(
    binding: BindingHashes | Mapping[str, Any] | None,
    *,
    error_cls: type[UVMCheckpointError | UVMConfigError] = UVMCheckpointError,
) -> BindingHashes | None:
    if binding is None:
        return None
    if isinstance(binding, BindingHashes):
        return binding
    if isinstance(binding, Mapping):
        try:
            return BindingHashes.from_dict(binding)
        except UVMConfigError as exc:
            raise error_cls(f"Invalid checkpoint instance_binding: {exc}") from exc
    raise error_cls(
        f"instance_binding must be BindingHashes, Mapping, or None; got {type(binding).__name__}."
    )


def _serialize_scoped_rng_state(
    scoped_rng_state: ScopedRNGContext | Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if scoped_rng_state is None:
        return None
    if isinstance(scoped_rng_state, ScopedRNGContext):
        return scoped_rng_state.state_dict()
    if not isinstance(scoped_rng_state, Mapping):
        raise UVMConfigError(
            "scoped_rng_state must be ScopedRNGContext, Mapping, or None; "
            f"got {type(scoped_rng_state).__name__}."
        )
    parsed = validate_scoped_rng_state_dict(scoped_rng_state)
    py_ver, py_internal, py_gauss = parsed["python_rng_state"]
    np_raw = parsed["numpy_rng_state"]
    return {
        "format_version": 1,
        "seed": int(parsed["seed"]),
        "device": str(parsed["device"]),
        "require_exact_device_rng": bool(parsed["require_exact_device_rng"]),
        "python_rng_state": (int(py_ver), list(py_internal), py_gauss),
        "numpy_rng_state": {
            "bit_generator": "PCG64",
            "has_uint32": int(np_raw["has_uint32"]),
            "uinteger": int(np_raw["uinteger"]),
            "state": {
                "state": str(int(np_raw["state"]["state"])),
                "inc": str(int(np_raw["state"]["inc"])),
            },
        },
        "cpu_generator_state": parsed["cpu_generator_state"].detach().cpu().clone(),
        "cuda_generator_state": (
            parsed["cuda_generator_state"].detach().cpu().clone()
            if parsed["cuda_generator_state"] is not None
            else None
        ),
    }


def _serialize_sampler_state(
    sampler_state: DeterministicEpochSampler | DeterministicBatchLoader | Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if sampler_state is None:
        return None
    if isinstance(sampler_state, (DeterministicEpochSampler, DeterministicBatchLoader)):
        raw: Any = sampler_state.state_dict()
    elif isinstance(sampler_state, Mapping):
        raw = sampler_state
    else:
        raise UVMConfigError(
            "sampler_state must be DeterministicEpochSampler, DeterministicBatchLoader, "
            f"Mapping, or None; got {type(sampler_state).__name__}."
        )
    return validate_sampler_state_dict(raw)


def _restore_callbacks_state(callbacks: Any, raw_states: Any) -> None:
    if not isinstance(raw_states, list):
        raise UVMCheckpointError(
            "Checkpoint 'callbacks_state_dict' must be a list when restoring callbacks."
        )
    if hasattr(callbacks, "load_state_dict") and callable(callbacks.load_state_dict):
        callbacks.load_state_dict(raw_states)
        return
    if isinstance(callbacks, Iterable) and not isinstance(callbacks, (str, bytes, Mapping)):
        cb_list = list(callbacks)
        if len(cb_list) != len(raw_states):
            raise UVMCheckpointError(
                f"Callback count mismatch: expected {len(cb_list)}, got {len(raw_states)}."
            )
        for cb, state in zip(cb_list, raw_states, strict=True):
            cb.load_state_dict(state)
        return
    raise UVMConfigError(
        f"callbacks must be CallbackList, sequence of callbacks, or None; "
        f"got {type(callbacks).__name__}."
    )


def save_checkpoint(
    path: str | Path,
    model: UVMModule,
    *,
    model_id: str,
    task: str,
    architecture_name: str,
    architecture_config: Mapping[str, Any],
    optimizer: Optimizer | None = None,
    scheduler: LRScheduler | None = None,
    epoch: int = 0,
    global_step: int | None = None,
    metrics: Mapping[str, Any] | None = None,
    history: TrainingHistory | None = None,
    callbacks: Any | None = None,
    rng_state: Mapping[str, Any] | None = None,
    reproducibility_metadata: Mapping[str, Any] | None = None,
    training_config: Mapping[str, Any] | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
    instance_binding: BindingHashes | Mapping[str, Any] | None = None,
    scoped_rng_state: ScopedRNGContext | Mapping[str, Any] | None = None,
    sampler_state: (
        DeterministicEpochSampler | DeterministicBatchLoader | Mapping[str, Any] | None
    ) = None,
) -> Path:
    """Atomically save a UVM checkpoint with schema version and architecture hash."""
    if global_step is not None and (
        isinstance(global_step, bool) or not isinstance(global_step, int) or global_step < 0
    ):
        raise UVMConfigError(
            f"global_step must be a non-negative int or None, got {global_step!r}."
        )

    arch_hash = compute_config_hash(architecture_config)
    norm_arch_cfg = normalize_experiment_config(architecture_config)
    norm_metrics = normalize_experiment_config(metrics) if metrics is not None else {}
    norm_extra_meta = (
        normalize_experiment_config(extra_metadata) if extra_metadata is not None else {}
    )
    normalized_binding = _normalize_instance_binding(instance_binding, error_cls=UVMConfigError)
    if normalized_binding is not None and normalized_binding.architecture_hash != arch_hash:
        raise UVMCheckpointError(
            "instance_binding.architecture_hash does not match architecture_config hash: "
            f"{normalized_binding.architecture_hash} != {arch_hash}."
        )
    serialized_scoped_rng = _serialize_scoped_rng_state(scoped_rng_state)
    serialized_sampler = _serialize_sampler_state(sampler_state)

    target = Path(path)
    # Persist detached CPU tensors so checkpoints load portably on CPU or CUDA hosts
    cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    opt_state: dict[str, Any] | None = None
    if optimizer is not None:
        raw_opt = optimizer.state_dict()
        cpu_opt_state: dict[int, dict[str, Any]] = {}
        for idx, entry in raw_opt["state"].items():
            cpu_opt_state[idx] = {
                k: v.detach().cpu().clone() if isinstance(v, torch.Tensor) else v
                for k, v in entry.items()
            }
        opt_state = {
            "optimizer_type": raw_opt["optimizer_type"],
            "defaults": raw_opt["defaults"],
            "param_count": raw_opt["param_count"],
            "state": cpu_opt_state,
        }
        if "param_groups" in raw_opt and raw_opt["param_groups"] is not None:
            opt_state["param_groups"] = raw_opt["param_groups"]

    sched_state = scheduler.state_dict() if scheduler is not None else None
    hist_payload = history.to_dict() if history is not None else None
    cb_states = _serialize_callbacks_state(callbacks)
    norm_train_cfg = (
        normalize_experiment_config(training_config) if training_config is not None else None
    )
    norm_repro = (
        normalize_experiment_config(reproducibility_metadata)
        if reproducibility_metadata is not None
        else None
    )

    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "saved_at_utc": datetime.now(UTC).isoformat(),
        "model_id": model_id,
        "task": task,
        "architecture_name": architecture_name,
        "architecture_config": norm_arch_cfg,
        "architecture_hash": arch_hash,
        "epoch": epoch,
        "global_step": global_step,
        "metrics": norm_metrics,
        "extra_metadata": norm_extra_meta,
        "model_state_dict": cpu_state,
        "optimizer_state_dict": opt_state,
        "scheduler_state_dict": sched_state,
        "training_history": hist_payload,
        "callbacks_state_dict": cb_states,
        "rng_state": dict(rng_state) if rng_state is not None else None,
        "reproducibility_metadata": norm_repro,
        "training_config": norm_train_cfg,
        "instance_binding": (
            normalized_binding.to_dict() if normalized_binding is not None else None
        ),
        "scoped_rng_state": serialized_scoped_rng,
        "sampler_state": serialized_sampler,
    }
    _atomic_torch_save(target, payload)
    return target


def load_checkpoint(
    path: str | Path,
    model: UVMModule,
    *,
    optimizer: Optimizer | None = None,
    scheduler: LRScheduler | None = None,
    callbacks: Any | None = None,
    expected_architecture_config: Mapping[str, Any] | None = None,
    expected_task: str | None = None,
    expected_instance_binding: BindingHashes | Mapping[str, Any] | None = None,
    scoped_rng_context: ScopedRNGContext | None = None,
    require_exact_device_rng: bool | None = None,
    sampler: DeterministicEpochSampler | DeterministicBatchLoader | Any | None = None,
    device: str | torch.device | None = None,
    strict: bool = True,
    restore_rng: bool = False,
    allow_partial_cuda_rng_restore: bool = False,
) -> dict[str, Any]:
    """Load and validate a v1/v2/v3 UVM checkpoint into ``model`` and optional state.

    Preflight Validation & Limitations:
        Before mutating ``model``, ``optimizer``, ``scheduler``, ``callbacks``, ``sampler``,
        ``scoped_rng_context``, or global RNG state, this loader verifies format version,
        task/architecture/binding expectations, ``scoped_rng_state`` streams and cross-device
        policy, ``sampler`` compatibility, and presence/type of requested restore sections,
        while deferring global RNG restoration until all other loads succeed. Note that if an
        inner ``model.load_state_dict()`` or ``optimizer.load_state_dict()`` call fails
        mid-way (for example on an internal tensor shape mismatch), earlier model/optimizer
        tensors are not automatically rolled back.
    """
    expected_binding = _normalize_instance_binding(
        expected_instance_binding, error_cls=UVMCheckpointError
    )
    if scoped_rng_context is not None and not isinstance(scoped_rng_context, ScopedRNGContext):
        raise UVMConfigError(
            "scoped_rng_context must be a ScopedRNGContext or None, "
            f"got {type(scoped_rng_context).__name__}."
        )
    target = Path(path)
    if not target.is_file():
        raise UVMCheckpointError(f"Checkpoint file not found: {target}")

    try:
        payload = torch.load(target, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise UVMCheckpointError(f"Failed to load checkpoint {target}: {exc}") from exc

    # --- Preflight validation phase (zero caller or global state mutation) ---
    if not isinstance(payload, dict):
        raise UVMCheckpointError(f"Invalid checkpoint payload type in {target}.")
    fmt_version = payload.get("format_version")
    if fmt_version not in SUPPORTED_CHECKPOINT_FORMAT_VERSIONS:
        raise UVMCheckpointError(
            f"Unsupported checkpoint format_version {fmt_version!r}; "
            f"supported versions: {SUPPORTED_CHECKPOINT_FORMAT_VERSIONS}."
        )
    if expected_task is not None and payload.get("task") != expected_task:
        raise UVMCheckpointError(
            f"Checkpoint task mismatch: expected {expected_task!r}, got {payload.get('task')!r}."
        )
    if expected_architecture_config is not None:
        expected_hash = compute_config_hash(expected_architecture_config)
        actual_hash = payload.get("architecture_hash")
        if actual_hash != expected_hash:
            raise UVMCheckpointError(
                f"Architecture config hash mismatch: expected {expected_hash}, got {actual_hash}."
            )

    raw_binding = payload.get("instance_binding")
    parsed_binding = _normalize_instance_binding(raw_binding, error_cls=UVMCheckpointError)
    if expected_binding is not None:
        if parsed_binding is None:
            raise UVMCheckpointError(
                "Checkpoint does not contain required 'instance_binding' metadata."
            )
        mismatched = parsed_binding.mismatched_fields(expected_binding)
        if mismatched:
            joined = ", ".join(mismatched)
            raise UVMCheckpointError(
                "Checkpoint instance_binding mismatch: mismatched digest fields "
                f"[{joined}]."
            )

    model_state = payload.get("model_state_dict")
    if not isinstance(model_state, Mapping):
        raise UVMCheckpointError("Checkpoint missing valid 'model_state_dict'.")

    opt_state: Any = None
    if optimizer is not None:
        opt_state = payload.get("optimizer_state_dict")
        if not isinstance(opt_state, Mapping):
            raise UVMCheckpointError("Checkpoint missing 'optimizer_state_dict' for restore.")

    sched_state: Any = None
    if scheduler is not None:
        sched_state = payload.get("scheduler_state_dict")
        if not isinstance(sched_state, Mapping):
            raise UVMCheckpointError("Checkpoint missing 'scheduler_state_dict' for restore.")

    raw_cb_states: Any = None
    if callbacks is not None:
        raw_cb_states = payload.get("callbacks_state_dict")
        if raw_cb_states is None:
            raise UVMCheckpointError("Checkpoint missing 'callbacks_state_dict' for restore.")
        if not isinstance(raw_cb_states, list):
            raise UVMCheckpointError(
                "Checkpoint 'callbacks_state_dict' must be a list when restoring callbacks."
            )

    global_rng_state: Any = None
    if restore_rng:
        global_rng_state = payload.get("rng_state")
        if not isinstance(global_rng_state, Mapping):
            raise UVMCheckpointError("Checkpoint missing 'rng_state' for RNG restoration.")
        _prepare_global_rng_restore(
            global_rng_state,
            allow_partial_cuda_restore=allow_partial_cuda_rng_restore,
        )

    raw_scoped_rng = payload.get("scoped_rng_state")
    prepared_rng: dict[str, Any] | None = None
    scoped_rng_status: dict[str, bool] | None = None
    if raw_scoped_rng is not None:
        try:
            validate_scoped_rng_state_dict(raw_scoped_rng)
        except UVMConfigError as exc:
            raise UVMCheckpointError(
                f"Checkpoint contains invalid 'scoped_rng_state': {exc}"
            ) from exc
    if scoped_rng_context is not None:
        if raw_scoped_rng is None:
            raise UVMCheckpointError(
                "Checkpoint missing 'scoped_rng_state' for ScopedRNGContext restoration."
            )
        try:
            prepared_rng, scoped_rng_status = scoped_rng_context._prepare_restore(
                raw_scoped_rng,
                require_exact_device_rng=require_exact_device_rng,
            )
        except UVMConfigError as exc:
            raise UVMCheckpointError(
                f"Checkpoint contains invalid 'scoped_rng_state': {exc}"
            ) from exc

    raw_sampler_state = payload.get("sampler_state")
    if raw_sampler_state is not None:
        validate_sampler_state_dict(raw_sampler_state)
    if sampler is not None:
        if raw_sampler_state is None:
            raise UVMCheckpointError(
                "Checkpoint missing 'sampler_state' for deterministic sampler restoration."
            )
        if hasattr(sampler, "validate_state_dict") and callable(sampler.validate_state_dict):
            sampler.validate_state_dict(raw_sampler_state)

    raw_hist = payload.get("training_history")
    restored_history = (
        TrainingHistory.from_dict(raw_hist) if isinstance(raw_hist, Mapping) else None
    )
    raw_gs = payload.get("global_step")

    # --- State application phase (global RNG restoration deferred until last) ---
    if device is not None:
        model.to(device)

    model.load_state_dict(model_state, strict=strict)

    if optimizer is not None:
        optimizer.load_state_dict(opt_state)

    if scheduler is not None:
        scheduler.load_state_dict(sched_state)

    if callbacks is not None:
        _restore_callbacks_state(callbacks, raw_cb_states)

    if sampler is not None:
        assert raw_sampler_state is not None
        sampler.load_state_dict(raw_sampler_state)

    if scoped_rng_context is not None:
        assert prepared_rng is not None and scoped_rng_status is not None
        payload["scoped_rng_restore_status"] = scoped_rng_context._apply_prepared_restore(
            prepared_rng, scoped_rng_status
        )

    if restore_rng:
        assert global_rng_state is not None
        payload["rng_restore_status"] = set_rng_state(
            global_rng_state,
            allow_partial_cuda_restore=allow_partial_cuda_rng_restore,
        )

    payload["restored_history"] = restored_history
    payload["global_step"] = int(raw_gs) if raw_gs is not None else 0
    payload["restored_instance_binding"] = parsed_binding

    return payload


def save_independent_model(
    root_dir: str | Path,
    model: UVMModule,
    *,
    model_id: str,
    task: str,
    architecture_name: str,
    architecture_config: Mapping[str, Any],
    labels: Mapping[str, Any],
    preprocessing_config: Mapping[str, Any],
    training_metadata: Mapping[str, Any],
    evaluation_metrics: Mapping[str, Any],
    optimizer: Optimizer | None = None,
    scheduler: LRScheduler | None = None,
    history: TrainingHistory | None = None,
    rng_state: Mapping[str, Any] | None = None,
    reproducibility_metadata: Mapping[str, Any] | None = None,
    training_config: Mapping[str, Any] | None = None,
    epoch: int = 0,
    instance_binding: BindingHashes | Mapping[str, Any] | None = None,
    scoped_rng_state: ScopedRNGContext | Mapping[str, Any] | None = None,
    sampler_state: (
        DeterministicEpochSampler | DeterministicBatchLoader | Mapping[str, Any] | None
    ) = None,
) -> Path:
    """Persist a completely independent model directory under ``root_dir/<model_id>``.

    Raises:
        UVMCheckpointError: If the target ``model_id`` directory already exists, preventing
            any training run from overwriting an existing model's artifacts.
    """
    bundle_dir = Path(root_dir) / model_id
    if bundle_dir.exists():
        raise UVMCheckpointError(
            f"Refusing to overwrite existing independent model directory: {bundle_dir}"
        )

    # Preflight-validate and recursively normalize all metadata, specs, and optional state
    # before creating bundle_dir or writing any bundle artifacts.
    norm_arch_cfg = normalize_experiment_config(architecture_config)
    arch_hash = compute_config_hash(norm_arch_cfg)
    norm_labels = normalize_experiment_config(labels)
    norm_prep_cfg = normalize_experiment_config(preprocessing_config)
    norm_eval_metrics = normalize_experiment_config(evaluation_metrics)
    meta_payload = normalize_experiment_config(training_metadata)
    if reproducibility_metadata is not None:
        meta_payload["reproducibility"] = normalize_experiment_config(reproducibility_metadata)
    if training_config is not None:
        meta_payload["training_config"] = normalize_experiment_config(training_config)

    normalized_binding = _normalize_instance_binding(instance_binding, error_cls=UVMConfigError)
    if normalized_binding is not None and normalized_binding.architecture_hash != arch_hash:
        raise UVMCheckpointError(
            "instance_binding.architecture_hash does not match architecture_config hash: "
            f"{normalized_binding.architecture_hash} != {arch_hash}."
        )
    serialized_scoped_rng = _serialize_scoped_rng_state(scoped_rng_state)
    serialized_sampler = _serialize_sampler_state(sampler_state)
    if history is not None:
        _ = history.to_dict()

    bundle_dir.mkdir(parents=True, exist_ok=False)
    _atomic_write_json(
        bundle_dir / "model_config.json",
        {
            "model_id": model_id,
            "task": task,
            "architecture_name": architecture_name,
            "architecture_hash": arch_hash,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        },
    )
    _atomic_write_json(bundle_dir / "architecture_config.json", norm_arch_cfg)
    _atomic_write_json(bundle_dir / "labels.json", norm_labels)
    _atomic_write_json(bundle_dir / "preprocessing_config.json", norm_prep_cfg)
    _atomic_write_json(bundle_dir / "training_metadata.json", meta_payload)
    _atomic_write_json(bundle_dir / "evaluation_metrics.json", norm_eval_metrics)

    if history is not None:
        history.save(bundle_dir / "training_history.json")

    save_checkpoint(
        bundle_dir / "checkpoints" / "model.pt",
        model,
        model_id=model_id,
        task=task,
        architecture_name=architecture_name,
        architecture_config=norm_arch_cfg,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=epoch,
        metrics=norm_eval_metrics,
        history=history,
        rng_state=rng_state,
        reproducibility_metadata=reproducibility_metadata,
        training_config=training_config,
        instance_binding=normalized_binding,
        scoped_rng_state=serialized_scoped_rng,
        sampler_state=serialized_sampler,
    )
    return bundle_dir
