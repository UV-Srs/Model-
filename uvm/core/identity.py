"""Unique model and experiment identifier generation.

Purpose:
    Generate collision-free, filesystem-safe ``model_id`` strings so independent
    trained model bundles never overwrite each other.

Public Interfaces:
    ``generate_model_id(task, architecture) -> str``

Dependencies:
    ``re``, ``uuid``, ``datetime``, ``uvm.core.exceptions``.

Error Conditions:
    Raises ``UVMConfigError`` if ``task`` or ``architecture`` is empty or invalid.
"""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime

from uvm.core.exceptions import UVMConfigError

_SLUG_RE = re.compile(r"[^a-z0-9_]+")


def _slugify(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise UVMConfigError(f"{label} must be a non-empty string.")
    cleaned = _SLUG_RE.sub("_", value.strip().lower()).strip("_")
    if not cleaned:
        raise UVMConfigError(f"{label} {value!r} produced an empty identifier slug.")
    return cleaned


def generate_model_id(task: str, architecture: str) -> str:
    """Generate a unique, filesystem-safe identifier for an independent model bundle.

    Args:
        task: Short task identifier (e.g., ``"cls"`` or ``"classification"``).
        architecture: Short architecture name (e.g., ``"mnist_cnn"``).

    Returns:
        Unique identifier formatted as ``uvm_<task>_<arch>_<YYYYMMDD_HHMMSS>_<8hex>``.
    """
    task_slug = _slugify(task, "task")
    arch_slug = _slugify(architecture, "architecture")
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:8]
    return f"uvm_{task_slug}_{arch_slug}_{stamp}_{suffix}"
