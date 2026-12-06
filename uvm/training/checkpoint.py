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
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from uvm.core.exceptions import UVMCheckpointError
from uvm.core.module import UVMModule
from uvm.core.reproducibility import (
    compute_experiment_config_hash,
    normalize_experiment_config,
    set_rng_state,
)
from uvm.training.history import TrainingHistory
from uvm.training.optimizers import Optimizer
from uvm.training.schedulers import LRScheduler

CHECKPOINT_FORMAT_VERSION = 2
SUPPORTED_CHECKPOINT_FORMAT_VERSIONS: tuple[int, ...] = (1, 2)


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
    metrics: Mapping[str, Any] | None = None,
    history: TrainingHistory | None = None,
    rng_state: Mapping[str, Any] | None = None,
    reproducibility_metadata: Mapping[str, Any] | None = None,
    training_config: Mapping[str, Any] | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically save a UVM checkpoint with schema version and architecture hash."""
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

    sched_state = scheduler.state_dict() if scheduler is not None else None
    hist_payload = history.to_dict() if history is not None else None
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
        "architecture_config": dict(architecture_config),
        "architecture_hash": compute_config_hash(architecture_config),
        "epoch": epoch,
        "metrics": dict(metrics) if metrics is not None else {},
        "extra_metadata": dict(extra_metadata) if extra_metadata is not None else {},
        "model_state_dict": cpu_state,
        "optimizer_state_dict": opt_state,
        "scheduler_state_dict": sched_state,
        "training_history": hist_payload,
        "rng_state": dict(rng_state) if rng_state is not None else None,
        "reproducibility_metadata": norm_repro,
        "training_config": norm_train_cfg,
    }
    _atomic_torch_save(target, payload)
    return target


def load_checkpoint(
    path: str | Path,
    model: UVMModule,
    *,
    optimizer: Optimizer | None = None,
    scheduler: LRScheduler | None = None,
    expected_architecture_config: Mapping[str, Any] | None = None,
    device: str | torch.device | None = None,
    strict: bool = True,
    restore_rng: bool = False,
    allow_partial_cuda_rng_restore: bool = False,
) -> dict[str, Any]:
    """Load and validate a v1/v2 UVM checkpoint into ``model`` and optional state."""
    target = Path(path)
    if not target.is_file():
        raise UVMCheckpointError(f"Checkpoint file not found: {target}")

    try:
        payload = torch.load(target, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise UVMCheckpointError(f"Failed to load checkpoint {target}: {exc}") from exc

    if not isinstance(payload, dict):
        raise UVMCheckpointError(f"Invalid checkpoint payload type in {target}.")
    fmt_version = payload.get("format_version")
    if fmt_version not in SUPPORTED_CHECKPOINT_FORMAT_VERSIONS:
        raise UVMCheckpointError(
            f"Unsupported checkpoint format_version {fmt_version!r}; "
            f"supported versions: {SUPPORTED_CHECKPOINT_FORMAT_VERSIONS}."
        )
    if expected_architecture_config is not None:
        expected_hash = compute_config_hash(expected_architecture_config)
        actual_hash = payload.get("architecture_hash")
        if actual_hash != expected_hash:
            raise UVMCheckpointError(
                f"Architecture config hash mismatch: expected {expected_hash}, got {actual_hash}."
            )

    if device is not None:
        model.to(device)

    model_state = payload.get("model_state_dict")
    if not isinstance(model_state, Mapping):
        raise UVMCheckpointError("Checkpoint missing valid 'model_state_dict'.")
    model.load_state_dict(model_state, strict=strict)

    if optimizer is not None:
        opt_state = payload.get("optimizer_state_dict")
        if not isinstance(opt_state, Mapping):
            raise UVMCheckpointError("Checkpoint missing 'optimizer_state_dict' for restore.")
        optimizer.load_state_dict(opt_state)

    if scheduler is not None:
        sched_state = payload.get("scheduler_state_dict")
        if not isinstance(sched_state, Mapping):
            raise UVMCheckpointError("Checkpoint missing 'scheduler_state_dict' for restore.")
        scheduler.load_state_dict(sched_state)

    if restore_rng:
        rng_state = payload.get("rng_state")
        if not isinstance(rng_state, Mapping):
            raise UVMCheckpointError("Checkpoint missing 'rng_state' for RNG restoration.")
        payload["rng_restore_status"] = set_rng_state(
            rng_state,
            allow_partial_cuda_restore=allow_partial_cuda_rng_restore,
        )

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

    bundle_dir.mkdir(parents=True, exist_ok=False)
    _atomic_write_json(
        bundle_dir / "model_config.json",
        {
            "model_id": model_id,
            "task": task,
            "architecture_name": architecture_name,
            "architecture_hash": compute_config_hash(architecture_config),
            "created_at_utc": datetime.now(UTC).isoformat(),
            "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        },
    )
    _atomic_write_json(bundle_dir / "architecture_config.json", architecture_config)
    _atomic_write_json(bundle_dir / "labels.json", labels)
    _atomic_write_json(bundle_dir / "preprocessing_config.json", preprocessing_config)

    meta_payload = dict(training_metadata)
    if reproducibility_metadata is not None:
        meta_payload["reproducibility"] = normalize_experiment_config(reproducibility_metadata)
    if training_config is not None:
        meta_payload["training_config"] = normalize_experiment_config(training_config)
    _atomic_write_json(bundle_dir / "training_metadata.json", meta_payload)
    _atomic_write_json(bundle_dir / "evaluation_metrics.json", evaluation_metrics)

    if history is not None:
        history.save(bundle_dir / "training_history.json")

    save_checkpoint(
        bundle_dir / "checkpoints" / "model.pt",
        model,
        model_id=model_id,
        task=task,
        architecture_name=architecture_name,
        architecture_config=architecture_config,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=epoch,
        metrics=evaluation_metrics,
        history=history,
        rng_state=rng_state,
        reproducibility_metadata=reproducibility_metadata,
        training_config=training_config,
    )
    return bundle_dir
