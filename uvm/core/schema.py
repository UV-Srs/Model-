"""Immutable class vocabularies, output schemas, and canonical hashing utilities.

Purpose:
    Define deeply immutable, cryptographically hashed output contracts
    (``ClassVocabulary`` and ``OutputSchema``) shared across UVM tasks, specs,
    and checkpoints.

Public Interfaces:
    - ``ClassVocabulary``
    - ``OutputSchema``
    - ``freeze_value``
    - ``unfreeze_to_json``
    - ``canonical_json_sha256``

Dependencies:
    ``hashlib``, ``json``, ``math``, ``collections.abc``, ``dataclasses``,
    ``pathlib``, ``types``, ``torch``, ``uvm.core.exceptions``.
    Never imports ``uvm.training``, ``uvm.evaluation``, ``uvm.instances``, or ``uvm.tasks``.

Error Conditions:
    Raises ``UVMConfigError`` on invalid schema fields, non-string mapping keys,
    non-finite numbers, unsupported non-JSON-serializable values, or tampered/mismatched
    canonical hashes during deserialization.
"""

from __future__ import annotations

import hashlib
import json
import math
import ntpath
import posixpath
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch

from uvm.core.exceptions import UVMConfigError

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def is_machine_specific_path(value: str) -> bool:
    """Return True if ``value`` looks like an OS-specific filesystem path or file URI."""
    lowered = value.strip().lower()
    return (
        ntpath.isabs(value)
        or posixpath.isabs(value)
        or _WINDOWS_DRIVE_RE.match(value.strip()) is not None
        or value.startswith("\\\\")
        or "\\" in value
        or lowered.startswith("file:")
    )


def _is_filesystem_specific_path_obj(path_obj: Path) -> bool:
    raw = str(path_obj)
    posix_raw = path_obj.as_posix()
    return (
        path_obj.is_absolute()
        or bool(path_obj.drive)
        or "\\" in raw
        or is_machine_specific_path(raw)
        or is_machine_specific_path(posix_raw)
    )


def validate_non_empty_str(value: Any, name: str) -> str:
    """Validate that ``value`` is a non-empty string after stripping check."""
    if not isinstance(value, str) or not value.strip():
        raise UVMConfigError(f"{name} must be a non-empty string, got {value!r}.")
    return value.strip()


def validate_positive_int(value: Any, name: str) -> int:
    """Validate that ``value`` is an integer >= 1 (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UVMConfigError(f"{name} must be a positive integer, got {value!r}.")
    return value


def validate_non_negative_int(value: Any, name: str) -> int:
    """Validate that ``value`` is an integer >= 0 (rejecting booleans)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise UVMConfigError(f"{name} must be a non-negative integer, got {value!r}.")
    return value


def validate_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    strictly_greater: bool = False,
) -> float:
    """Validate that ``value`` is a finite int/float (not bool) within optional bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UVMConfigError(f"{name} must be a finite real number, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise UVMConfigError(f"{name} must be finite (no NaN/Inf), got {value!r}.")
    if min_value is not None:
        if strictly_greater and fval <= min_value:
            raise UVMConfigError(f"{name} must be > {min_value}, got {fval!r}.")
        if not strictly_greater and fval < min_value:
            raise UVMConfigError(f"{name} must be >= {min_value}, got {fval!r}.")
    return fval


def freeze_value(value: Any, path: str = "value") -> Any:
    """Recursively validate and convert nested containers into deeply immutable forms.

    Mappings become ``MappingProxyType`` (with keys copied from string-keyed mappings)
    and lists/tuples become ``tuple``. Rejects non-finite floats, non-string dict keys,
    and non-JSON-compatible objects.
    """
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
                f"Non-finite float {value!r} is not allowed at {path!r}."
            )
        return fval
    if isinstance(value, Path):
        if _is_filesystem_specific_path_obj(value):
            raise UVMConfigError(
                f"Filesystem-specific pathlib.Path {str(value)!r} is not allowed at {path!r}."
            )
        return str(value)
    if isinstance(value, (torch.device, torch.dtype)):
        return str(value)
    if isinstance(value, Mapping):
        frozen_dict: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise UVMConfigError(
                    f"Mapping keys must be strings at {path!r}, got {type(key).__name__}."
                )
            frozen_dict[key] = freeze_value(item, f"{path}.{key}")
        return MappingProxyType(frozen_dict)
    if isinstance(value, (list, tuple)):
        return tuple(freeze_value(item, f"{path}[{idx}]") for idx, item in enumerate(value))
    raise UVMConfigError(
        f"Unsupported non-JSON-serializable value of type {type(value).__name__} at {path!r}."
    )


def freeze_mapping(value: Any, path: str = "mapping") -> Mapping[str, Any]:
    """Validate a string-keyed Mapping and return a deeply frozen ``MappingProxyType``."""
    if not isinstance(value, Mapping):
        raise UVMConfigError(f"{path} must be a Mapping, got {type(value).__name__}.")
    frozen: Mapping[str, Any] = freeze_value(value, path)
    return frozen


def unfreeze_to_json(value: Any, path: str = "value") -> Any:
    """Recursively convert frozen/immutable structures into JSON-serializable primitives."""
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
                f"Non-finite float {value!r} is not allowed at {path!r}."
            )
        return fval
    if isinstance(value, Path):
        if _is_filesystem_specific_path_obj(value):
            raise UVMConfigError(
                f"Filesystem-specific pathlib.Path {str(value)!r} is not allowed at {path!r}."
            )
        return str(value)
    if isinstance(value, (torch.device, torch.dtype)):
        return str(value)
    if isinstance(value, Mapping):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise UVMConfigError(
                    f"Mapping keys must be strings at {path!r}, got {type(key).__name__}."
                )
            normalized[key] = unfreeze_to_json(item, f"{path}.{key}")
        return normalized
    if isinstance(value, (list, tuple)):
        return [unfreeze_to_json(item, f"{path}[{idx}]") for idx, item in enumerate(value)]
    raise UVMConfigError(
        f"Unsupported non-JSON-serializable value of type {type(value).__name__} at {path!r}."
    )


def canonical_json_sha256(payload: Mapping[str, Any], *, label: str = "payload") -> str:
    """Compute a deterministic canonical SHA-256 hex digest over normalized JSON."""
    if not isinstance(payload, Mapping):
        raise UVMConfigError(f"{label} must be a Mapping, got {type(payload).__name__}.")
    normalized = unfreeze_to_json(payload, label)
    canonical = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ClassVocabulary:
    """Deeply immutable, ordered mapping between class names and integer indices."""

    classes: tuple[str, ...]
    vocabulary_version: int = 1
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    vocabulary_hash: str = field(init=False)

    def __post_init__(self) -> None:
        if isinstance(self.classes, (str, bytes)) or not isinstance(self.classes, Sequence):
            raise UVMConfigError(
                f"ClassVocabulary.classes must be a non-empty sequence of strings, "
                f"got {type(self.classes).__name__}."
            )
        if len(self.classes) == 0:
            raise UVMConfigError("ClassVocabulary.classes must contain at least one class name.")
        cleaned: list[str] = []
        seen: set[str] = set()
        for idx, raw_name in enumerate(self.classes):
            name = validate_non_empty_str(raw_name, f"ClassVocabulary.classes[{idx}]")
            if name in seen:
                raise UVMConfigError(
                    f"ClassVocabulary.classes contains duplicate label {name!r}."
                )
            seen.add(name)
            cleaned.append(name)

        version = validate_positive_int(
            self.vocabulary_version, "ClassVocabulary.vocabulary_version"
        )
        frozen_meta = freeze_mapping(self.metadata, "ClassVocabulary.metadata")

        object.__setattr__(self, "classes", tuple(cleaned))
        object.__setattr__(self, "vocabulary_version", version)
        object.__setattr__(self, "metadata", frozen_meta)
        object.__setattr__(self, "vocabulary_hash", self.compute_hash())

    def __hash__(self) -> int:
        return hash(self.vocabulary_hash)

    @property
    def num_classes(self) -> int:
        """Return total number of ordered classes."""
        return len(self.classes)

    @property
    def class_to_index(self) -> Mapping[str, int]:
        """Return an immutable mapping from class label to class index."""
        return MappingProxyType({name: idx for idx, name in enumerate(self.classes)})

    def index_for(self, label: str) -> int:
        """Return the zero-based class index for ``label``."""
        if not isinstance(label, str) or label not in self.classes:
            raise UVMConfigError(f"Unknown class label {label!r} in ClassVocabulary.")
        return self.classes.index(label)

    def label_for(self, index: int) -> str:
        """Return the class label at ``index``."""
        if isinstance(index, bool) or not isinstance(index, int):
            raise UVMConfigError(f"Class index must be an int, got {index!r}.")
        if index < 0 or index >= len(self.classes):
            raise UVMConfigError(
                f"Class index {index} out of range for vocabulary size {len(self.classes)}."
            )
        return self.classes[index]

    def _canonical_payload(self) -> dict[str, Any]:
        return {
            "vocabulary_version": self.vocabulary_version,
            "classes": list(self.classes),
            "metadata": unfreeze_to_json(self.metadata, "ClassVocabulary.metadata"),
        }

    def compute_hash(self) -> str:
        """Compute canonical SHA-256 hash excluding ``vocabulary_hash`` itself."""
        return canonical_json_sha256(self._canonical_payload(), label="ClassVocabulary")

    def to_dict(self) -> dict[str, Any]:
        """Serialize vocabulary to a JSON-safe dictionary including ``vocabulary_hash``."""
        payload = self._canonical_payload()
        payload["vocabulary_hash"] = self.vocabulary_hash
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ClassVocabulary:
        """Deserialize and cryptographically verify a ``ClassVocabulary`` mapping."""
        if not isinstance(data, Mapping):
            raise UVMConfigError(
                f"ClassVocabulary.from_dict expects a Mapping, got {type(data).__name__}."
            )
        allowed_keys = {"vocabulary_version", "classes", "metadata", "vocabulary_hash"}
        unknown = set(data.keys()) - allowed_keys
        if unknown:
            raise UVMConfigError(
                f"Unknown keys in ClassVocabulary payload: {sorted(unknown)!r}."
            )
        if "classes" not in data:
            raise UVMConfigError("ClassVocabulary payload missing required 'classes' field.")
        expected_hash = data.get("vocabulary_hash")
        if not isinstance(expected_hash, str) or not expected_hash.strip():
            raise UVMConfigError(
                "ClassVocabulary payload missing required string 'vocabulary_hash'."
            )

        instance = cls(
            classes=data["classes"],
            vocabulary_version=data.get("vocabulary_version", 1),
            metadata=data.get("metadata", {}),
        )
        if instance.vocabulary_hash != expected_hash:
            raise UVMConfigError(
                f"ClassVocabulary hash mismatch: expected {expected_hash!r}, "
                f"computed {instance.vocabulary_hash!r}."
            )
        return instance


@dataclass(frozen=True)
class OutputSchema:
    """Deeply immutable model output contract with canonical self-verifying SHA-256 hash."""

    task_type: str
    output_kind: str
    fields: tuple[str, ...]
    vocabulary: ClassVocabulary | None = None
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    schema_version: int = 1
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    schema_hash: str = field(init=False)

    def __post_init__(self) -> None:
        version = validate_positive_int(self.schema_version, "OutputSchema.schema_version")
        cleaned_task = validate_non_empty_str(self.task_type, "OutputSchema.task_type")
        cleaned_kind = validate_non_empty_str(self.output_kind, "OutputSchema.output_kind")

        if isinstance(self.fields, (str, bytes)) or not isinstance(self.fields, Sequence):
            raise UVMConfigError(
                f"OutputSchema.fields must be a non-empty sequence of strings, "
                f"got {type(self.fields).__name__}."
            )
        if len(self.fields) == 0:
            raise UVMConfigError("OutputSchema.fields must contain at least one field name.")
        cleaned_fields: list[str] = []
        seen_fields: set[str] = set()
        for idx, raw_field in enumerate(self.fields):
            fname = validate_non_empty_str(raw_field, f"OutputSchema.fields[{idx}]")
            if fname in seen_fields:
                raise UVMConfigError(f"OutputSchema.fields contains duplicate name {fname!r}.")
            seen_fields.add(fname)
            cleaned_fields.append(fname)

        if self.vocabulary is not None:
            if not isinstance(self.vocabulary, ClassVocabulary):
                raise UVMConfigError(
                    "OutputSchema.vocabulary must be a ClassVocabulary or None, "
                    f"got {type(self.vocabulary).__name__}."
                )
            if self.vocabulary.vocabulary_hash != self.vocabulary.compute_hash():
                raise UVMConfigError(
                    "OutputSchema.vocabulary failed hash integrity check."
                )

        if not isinstance(self.units, Mapping):
            raise UVMConfigError(
                f"OutputSchema.units must be a Mapping[str, str], got {type(self.units).__name__}."
            )
        cleaned_units: dict[str, str] = {}
        for k, v in self.units.items():
            uk = validate_non_empty_str(k, "OutputSchema.units key")
            uv = validate_non_empty_str(v, f"OutputSchema.units[{uk!r}]")
            cleaned_units[uk] = uv

        frozen_meta = freeze_mapping(self.metadata, "OutputSchema.metadata")

        object.__setattr__(self, "schema_version", version)
        object.__setattr__(self, "task_type", cleaned_task)
        object.__setattr__(self, "output_kind", cleaned_kind)
        object.__setattr__(self, "fields", tuple(cleaned_fields))
        object.__setattr__(self, "units", MappingProxyType(cleaned_units))
        object.__setattr__(self, "metadata", frozen_meta)
        object.__setattr__(self, "schema_hash", self.compute_hash())

    def __hash__(self) -> int:
        return hash(self.schema_hash)

    def _canonical_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "task_type": self.task_type,
            "output_kind": self.output_kind,
            "fields": list(self.fields),
            "vocabulary": (
                self.vocabulary.to_dict() if self.vocabulary is not None else None
            ),
            "units": dict(self.units),
            "metadata": unfreeze_to_json(self.metadata, "OutputSchema.metadata"),
        }

    def compute_hash(self) -> str:
        """Compute canonical SHA-256 hash excluding ``schema_hash`` itself."""
        return canonical_json_sha256(self._canonical_payload(), label="OutputSchema")

    def to_dict(self) -> dict[str, Any]:
        """Serialize schema to a JSON-safe dictionary including derived ``schema_hash``."""
        payload = self._canonical_payload()
        payload["schema_hash"] = self.schema_hash
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OutputSchema:
        """Deserialize and verify ``OutputSchema`` and nested ``ClassVocabulary`` hashes."""
        if not isinstance(data, Mapping):
            raise UVMConfigError(
                f"OutputSchema.from_dict expects a Mapping, got {type(data).__name__}."
            )
        allowed_keys = {
            "schema_version",
            "task_type",
            "output_kind",
            "fields",
            "vocabulary",
            "units",
            "metadata",
            "schema_hash",
        }
        unknown = set(data.keys()) - allowed_keys
        if unknown:
            raise UVMConfigError(f"Unknown keys in OutputSchema payload: {sorted(unknown)!r}.")

        for required in ("task_type", "output_kind", "fields", "schema_hash"):
            if required not in data:
                raise UVMConfigError(f"OutputSchema payload missing required key {required!r}.")

        expected_hash = data["schema_hash"]
        if not isinstance(expected_hash, str) or not expected_hash.strip():
            raise UVMConfigError("OutputSchema payload 'schema_hash' must be a non-empty string.")

        raw_vocab = data.get("vocabulary")
        vocab: ClassVocabulary | None = None
        if raw_vocab is not None:
            if isinstance(raw_vocab, ClassVocabulary):
                vocab = ClassVocabulary.from_dict(raw_vocab.to_dict())
            else:
                vocab = ClassVocabulary.from_dict(raw_vocab)

        units_raw = data.get("units", {})
        if units_raw is None:
            units_raw = {}
        meta_raw = data.get("metadata", {})
        if meta_raw is None:
            meta_raw = {}

        instance = cls(
            task_type=data["task_type"],
            output_kind=data["output_kind"],
            fields=data["fields"],
            vocabulary=vocab,
            units=units_raw,
            schema_version=data.get("schema_version", 1),
            metadata=meta_raw,
        )
        if instance.schema_hash != expected_hash:
            raise UVMConfigError(
                f"OutputSchema hash mismatch: expected {expected_hash!r}, "
                f"computed {instance.schema_hash!r}."
            )
        return instance
