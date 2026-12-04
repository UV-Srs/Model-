"""Atomic checkpointing and independent model bundle persistence.

Purpose:
    Save and restore model/optimizer state atomically using ``mkstemp`` + ``os.replace``,
    and guarantee model independence by writing isolated ``<model_id>`` bundles.

Public Interfaces:
    ``CHECKPOINT_FORMAT_VERSION``, ``compute_config_hash``, ``save_checkpoint``,
    ``load_checkpoint``, ``save_independent_model``.

Dependencies:
    ``hashlib``, ``json``, ``os``, ``tempfile``, ``pathlib.Path``, ``torch``,
    ``uvm.core.exceptions``, ``uvm.core.module``, ``uvm.training.optimizers``.

Error Conditions:
    Raises ``UVMCheckpointError`` on missing/corrupt files, unsupported format versions,
    ``architecture_hash`` mismatches, or collisions with existing ``model_id`` bundles.

Known Limitations:
    Persists checkpoints via ``torch.save`` / ``torch.load(..., weights_only=True)``;
    ``safetensors`` and ONNX export are deferred to ``UVM Deploy v0.1``.
"""

from __future__ import annotations

import hashlib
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
from uvm.training.optimizers import Optimizer

CHECKPOINT_FORMAT_VERSION = 1


def compute_config_hash(config: Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest for a JSON-serializable config."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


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
    epoch: int = 0,
    metrics: Mapping[str, Any] | None = None,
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
    }
    _atomic_torch_save(target, payload)
    return target


def load_checkpoint(
    path: str | Path,
    model: UVMModule,
    *,
    optimizer: Optimizer | None = None,
    expected_architecture_config: Mapping[str, Any] | None = None,
    device: str | torch.device | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Load and validate a UVM checkpoint into ``model`` and optional ``optimizer``."""
    target = Path(path)
    if not target.is_file():
        raise UVMCheckpointError(f"Checkpoint file not found: {target}")

    try:
        payload = torch.load(target, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise UVMCheckpointError(f"Failed to load checkpoint {target}: {exc}") from exc

    if not isinstance(payload, dict):
        raise UVMCheckpointError(f"Invalid checkpoint payload type in {target}.")
    if payload.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise UVMCheckpointError(
            f"Unsupported checkpoint format_version {payload.get('format_version')!r}; "
            f"expected {CHECKPOINT_FORMAT_VERSION}."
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
    _atomic_write_json(bundle_dir / "training_metadata.json", training_metadata)
    _atomic_write_json(bundle_dir / "evaluation_metrics.json", evaluation_metrics)

    save_checkpoint(
        bundle_dir / "checkpoints" / "model.pt",
        model,
        model_id=model_id,
        task=task,
        architecture_name=architecture_name,
        architecture_config=architecture_config,
        optimizer=optimizer,
        epoch=epoch,
        metrics=evaluation_metrics,
    )
    return bundle_dir
