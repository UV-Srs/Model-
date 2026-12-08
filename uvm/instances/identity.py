"""Immutable workspace identity validation and construction primitives (IMI-2b).

Purpose:
    Separate immutable filesystem workspace identity (``model_id``) from optional
    human-readable names/versions and model type metadata (``task_type``,
    ``architecture_name``), preventing path traversal, reserved OS filename
    collisions, and cross-platform case-folding conflicts.

Public Interfaces:
    - ``WorkspaceIdentity``
    - ``validate_workspace_id``
    - ``resolve_workspace_identity``

Dependencies:
    ``uvm.core.exceptions``, ``uvm.core.identity``, ``uvm.core.schema``,
    ``uvm.core.specs``.

Error Conditions:
    Raises ``UVMConfigError`` on invalid ``model_id`` syntax, uppercase/reserved
    OS device identifiers, path-traversal characters, or invalid metadata types.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from uvm.core.exceptions import UVMConfigError
from uvm.core.identity import generate_model_id
from uvm.core.schema import validate_non_empty_str
from uvm.core.specs import ModelSpec

_WORKSPACE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,95}$")
_WINDOWS_RESERVED_STEMS = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)


def validate_workspace_id(raw_id: Any, *, field_name: str = "model_id") -> str:
    """Validate and return an immutable, filesystem-safe lowercase ``model_id``.

    Rules:
        - Must be a ``str`` (not whitespace-padded or empty).
        - Must match ``^[a-z0-9][a-z0-9_-]{2,95}$`` (lowercase ASCII only, length 3..96).
        - Prevents leading dots, slashes, Windows drive colons, and reserved DOS device names.
    """
    if not isinstance(raw_id, str):
        raise UVMConfigError(f"{field_name} must be a str, got {type(raw_id).__name__}.")
    if raw_id != raw_id.strip():
        raise UVMConfigError(f"{field_name} must not have leading/trailing whitespace: {raw_id!r}.")
    if _WORKSPACE_ID_RE.match(raw_id) is None:
        raise UVMConfigError(
            f"{field_name} must match ^[a-z0-9][a-z0-9_-]{{2,95}}$ (lowercase ASCII, digits, "
            f"'_', '-'; no paths or uppercase), got {raw_id!r}."
        )
    if raw_id in _WINDOWS_RESERVED_STEMS:
        raise UVMConfigError(f"{field_name} {raw_id!r} is a reserved OS device identifier.")
    return raw_id


@dataclass(frozen=True)
class WorkspaceIdentity:
    """Canonical identity record separating workspace ID from model name, type, and version."""

    model_id: str
    task_type: str
    architecture_name: str
    spec_version: int = 1
    model_name: str | None = None
    model_version: str | None = None

    def __post_init__(self) -> None:
        mid = validate_workspace_id(self.model_id, field_name="WorkspaceIdentity.model_id")
        ttype = validate_non_empty_str(self.task_type, "WorkspaceIdentity.task_type")
        arch = validate_non_empty_str(
            self.architecture_name, "WorkspaceIdentity.architecture_name"
        )
        if isinstance(self.spec_version, bool) or not isinstance(self.spec_version, int) or (
            self.spec_version <= 0
        ):
            raise UVMConfigError(
                f"WorkspaceIdentity.spec_version must be positive int, got {self.spec_version!r}."
            )
        mname = (
            validate_non_empty_str(self.model_name, "WorkspaceIdentity.model_name")
            if self.model_name is not None
            else None
        )
        mver = (
            validate_non_empty_str(self.model_version, "WorkspaceIdentity.model_version")
            if self.model_version is not None
            else None
        )
        object.__setattr__(self, "model_id", mid)
        object.__setattr__(self, "task_type", ttype)
        object.__setattr__(self, "architecture_name", arch)
        object.__setattr__(self, "model_name", mname)
        object.__setattr__(self, "model_version", mver)


def _extract_optional_str_metadata(spec: ModelSpec, key: str) -> str | None:
    raw = spec.metadata.get(key)
    if raw is None:
        return None
    return validate_non_empty_str(raw, f"ModelSpec.metadata[{key!r}]")


def _extract_optional_version_metadata(spec: ModelSpec, key: str = "model_version") -> str | None:
    raw = spec.metadata.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise UVMConfigError(
            f"ModelSpec.metadata[{key!r}] must be a non-empty string or int, got bool."
        )
    if isinstance(raw, int):
        return str(raw)
    if isinstance(raw, str):
        return validate_non_empty_str(raw, f"ModelSpec.metadata[{key!r}]")
    raise UVMConfigError(
        f"ModelSpec.metadata[{key!r}] must be a non-empty string or int, "
        f"got {type(raw).__name__}."
    )


def resolve_workspace_identity(
    spec: ModelSpec,
    *,
    model_id: str | None = None,
) -> WorkspaceIdentity:
    """Resolve and validate ``WorkspaceIdentity`` from ``ModelSpec`` and optional explicit ID."""
    if not isinstance(spec, ModelSpec):
        raise UVMConfigError(f"spec must be a ModelSpec, got {type(spec).__name__}.")
    if model_id is None:
        raw_task = spec.task_type or spec.output_schema.task_type
        resolved_id = validate_workspace_id(
            generate_model_id(raw_task, spec.architecture_name)
        )
    else:
        resolved_id = validate_workspace_id(model_id)

    return WorkspaceIdentity(
        model_id=resolved_id,
        task_type=spec.task_type or spec.output_schema.task_type,
        architecture_name=spec.architecture_name,
        spec_version=spec.spec_version,
        model_name=_extract_optional_str_metadata(spec, "model_name"),
        model_version=_extract_optional_version_metadata(spec, "model_version"),
    )
