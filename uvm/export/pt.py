"""Portable weights-only ``.pt`` and optional ``safetensors`` exporters/loaders.

Purpose:
    Export and reload pure model weights and buffers (no optimizer, scheduler,
    callback, or RNG training state) atomically with strict architecture and
    output-schema hash verification.

Public Interfaces:
    - ``WEIGHTS_PT_FORMAT_VERSION``
    - ``is_safetensors_available``
    - ``extract_portable_state_dict``
    - ``save_portable_weights_pt``
    - ``load_portable_weights_pt``
    - ``save_portable_weights_safetensors``
    - ``load_portable_weights_safetensors``

Dependencies:
    ``importlib.util``, ``os``, ``pathlib``, ``tempfile``, ``typing``,
    ``torch``, ``uvm.core.*``, ``uvm.export.contracts``.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from uvm.core.device import resolve_device
from uvm.core.exceptions import UVMConfigError, UVMExportError
from uvm.core.module import UVMModule
from uvm.core.schema import validate_non_empty_str
from uvm.core.validation import assert_finite
from uvm.export.contracts import validate_sha256_hex

WEIGHTS_PT_FORMAT_VERSION = 1


def is_safetensors_available() -> bool:
    """Return ``True`` when the optional ``safetensors`` package is importable."""
    return importlib.util.find_spec("safetensors") is not None


def extract_portable_state_dict(model: UVMModule) -> dict[str, torch.Tensor]:
    """Extract a detached CPU-only copy of ``model.state_dict()`` with finiteness checks."""
    if not isinstance(model, UVMModule):
        raise UVMConfigError(f"model must be UVMModule, got {type(model).__name__}.")
    raw_state = model.state_dict()
    if not raw_state:
        raise UVMExportError("Cannot export a UVMModule with an empty state_dict.")
    portable: dict[str, torch.Tensor] = {}
    for key, tensor in raw_state.items():
        if not isinstance(tensor, torch.Tensor):
            raise UVMExportError(
                f"Expected torch.Tensor in model.state_dict()[{key!r}], "
                f"got {type(tensor).__name__}."
            )
        cpu_t = tensor.detach().to(device="cpu").clone().contiguous()
        assert_finite(cpu_t, name=f"state_dict[{key!r}]")
        portable[key] = cpu_t
    return portable


def save_portable_weights_pt(
    path: str | Path,
    model: UVMModule,
    *,
    model_id: str,
    architecture_name: str,
    architecture_hash: str,
    task_type: str,
    output_schema_hash: str,
) -> Path:
    """Atomically write a weights-only portable ``.pt`` deployment artifact."""
    mid = validate_non_empty_str(model_id, "model_id")
    arch = validate_non_empty_str(architecture_name, "architecture_name")
    ttype = validate_non_empty_str(task_type, "task_type")
    arch_h = validate_sha256_hex(architecture_hash, "architecture_hash")
    out_h = validate_sha256_hex(output_schema_hash, "output_schema_hash")

    cpu_state = extract_portable_state_dict(model)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": WEIGHTS_PT_FORMAT_VERSION,
        "artifact_kind": "uvm_portable_weights",
        "model_id": mid,
        "architecture_name": arch,
        "architecture_hash": arch_h,
        "task_type": ttype,
        "output_schema_hash": out_h,
        "state_dict": cpu_state,
    }
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_weights_", suffix=".pt", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def load_portable_weights_pt(
    path: str | Path,
    model: UVMModule,
    *,
    expected_architecture_hash: str | None = None,
    expected_output_schema_hash: str | None = None,
    device: str | torch.device | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Load and validate weights-only portable ``.pt`` artifact into ``model``."""
    if not isinstance(model, UVMModule):
        raise UVMConfigError(f"model must be UVMModule, got {type(model).__name__}.")
    target = Path(path)
    if target.is_symlink() or not target.is_file():
        raise UVMExportError(f"Portable weights .pt file not found or invalid: {target}")

    try:
        payload = torch.load(target, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise UVMExportError(f"Failed to load portable weights {target}: {exc}") from exc

    if not isinstance(payload, Mapping):
        raise UVMExportError(f"Invalid portable weights payload in {target}.")
    if payload.get("artifact_kind") != "uvm_portable_weights":
        raise UVMExportError(
            f"Invalid artifact_kind {payload.get('artifact_kind')!r} in {target}; "
            "expected 'uvm_portable_weights' (training checkpoints cannot be loaded as "
            "portable deployment weights)."
        )
    if payload.get("format_version") != WEIGHTS_PT_FORMAT_VERSION:
        raise UVMExportError(
            f"Unsupported portable weights format_version {payload.get('format_version')!r}; "
            f"expected {WEIGHTS_PT_FORMAT_VERSION}."
        )
    if expected_architecture_hash is not None:
        exp_arch = validate_sha256_hex(expected_architecture_hash, "expected_architecture_hash")
        if payload.get("architecture_hash") != exp_arch:
            raise UVMExportError(
                f"Portable weights architecture_hash mismatch: expected {exp_arch}, "
                f"got {payload.get('architecture_hash')!r}."
            )
    if expected_output_schema_hash is not None:
        exp_out = validate_sha256_hex(expected_output_schema_hash, "expected_output_schema_hash")
        if payload.get("output_schema_hash") != exp_out:
            raise UVMExportError(
                f"Portable weights output_schema_hash mismatch: expected {exp_out}, "
                f"got {payload.get('output_schema_hash')!r}."
            )

    raw_state = payload.get("state_dict")
    if not isinstance(raw_state, Mapping) or not raw_state:
        raise UVMExportError(f"Portable weights {target} missing valid 'state_dict'.")

    model.load_state_dict(raw_state, strict=strict)
    if device is not None:
        model.to(resolve_device(device))
    model.eval()
    return {
        "format_version": payload["format_version"],
        "model_id": payload.get("model_id"),
        "architecture_name": payload.get("architecture_name"),
        "architecture_hash": payload.get("architecture_hash"),
        "task_type": payload.get("task_type"),
        "output_schema_hash": payload.get("output_schema_hash"),
    }


def _require_safetensors() -> Any:
    if not is_safetensors_available():
        raise UVMExportError(
            "Optional dependency 'safetensors' is not installed. "
            "Install export extras (e.g. 'safetensors==0.8.0') to export/load safetensors."
        )
    return importlib.import_module("safetensors.torch")


def save_portable_weights_safetensors(
    path: str | Path,
    model: UVMModule,
    *,
    model_id: str,
    architecture_name: str,
    architecture_hash: str,
    task_type: str,
    output_schema_hash: str,
) -> Path:
    """Atomically write portable model weights in ``safetensors`` format."""
    st_torch = _require_safetensors()
    mid = validate_non_empty_str(model_id, "model_id")
    arch = validate_non_empty_str(architecture_name, "architecture_name")
    ttype = validate_non_empty_str(task_type, "task_type")
    arch_h = validate_sha256_hex(architecture_hash, "architecture_hash")
    out_h = validate_sha256_hex(output_schema_hash, "output_schema_hash")

    cpu_state = extract_portable_state_dict(model)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "artifact_kind": "uvm_portable_weights",
        "format_version": str(WEIGHTS_PT_FORMAT_VERSION),
        "model_id": mid,
        "architecture_name": arch,
        "architecture_hash": arch_h,
        "task_type": ttype,
        "output_schema_hash": out_h,
    }
    fd, tmp_name = tempfile.mkstemp(
        prefix=".tmp_weights_", suffix=".safetensors", dir=str(target.parent)
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        st_torch.save_file(cpu_state, str(tmp_path), metadata=metadata)
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def load_portable_weights_safetensors(
    path: str | Path,
    model: UVMModule,
    *,
    expected_architecture_hash: str | None = None,
    expected_output_schema_hash: str | None = None,
    device: str | torch.device | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Load and validate portable ``safetensors`` weights into ``model``."""
    if not isinstance(model, UVMModule):
        raise UVMConfigError(f"model must be UVMModule, got {type(model).__name__}.")
    st_torch = _require_safetensors()
    st_core = importlib.import_module("safetensors")

    target = Path(path)
    if target.is_symlink() or not target.is_file():
        raise UVMExportError(f"Portable safetensors file not found or invalid: {target}")

    with st_core.safe_open(str(target), framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
    if expected_architecture_hash is not None:
        exp_arch = validate_sha256_hex(expected_architecture_hash, "expected_architecture_hash")
        if meta.get("architecture_hash") != exp_arch:
            raise UVMExportError(
                f"Safetensors architecture_hash mismatch: expected {exp_arch}, "
                f"got {meta.get('architecture_hash')!r}."
            )
    if expected_output_schema_hash is not None:
        exp_out = validate_sha256_hex(expected_output_schema_hash, "expected_output_schema_hash")
        if meta.get("output_schema_hash") != exp_out:
            raise UVMExportError(
                f"Safetensors output_schema_hash mismatch: expected {exp_out}, "
                f"got {meta.get('output_schema_hash')!r}."
            )

    tensors = st_torch.load_file(str(target), device="cpu")
    model.load_state_dict(tensors, strict=strict)
    if device is not None:
        model.to(resolve_device(device))
    model.eval()
    return dict(meta)


__all__ = [
    "WEIGHTS_PT_FORMAT_VERSION",
    "extract_portable_state_dict",
    "is_safetensors_available",
    "load_portable_weights_pt",
    "load_portable_weights_safetensors",
    "save_portable_weights_pt",
    "save_portable_weights_safetensors",
]
