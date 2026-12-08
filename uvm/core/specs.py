"""Deeply immutable model, dataset, preprocessing, training, and binding specs.

Purpose:
    Provide portable, JSON-serializable, hashed specifications for independent UVM
    model instances without importing ``uvm.instances``, ``uvm.training``, or ``uvm.tasks``.

Public Interfaces:
    - ``DatasetReference``
    - ``PreprocessingSpec``
    - ``TrainingSpec``
    - ``ModelSpec``
    - ``BindingHashes``

Dependencies:
    ``ntpath``, ``posixpath``, ``re``, ``collections.abc``, ``dataclasses``,
    ``types``, ``uvm.core.exceptions``, ``uvm.core.reproducibility``, ``uvm.core.schema``.

Error Conditions:
    Raises ``UVMConfigError`` on invalid specification fields, non-finite values,
    machine-specific filesystem paths in ``DatasetReference``, non-hex digest strings,
    or hash mismatches during deserialization.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from uvm.core.exceptions import UVMConfigError
from uvm.core.reproducibility import compute_experiment_config_hash
from uvm.core.schema import (
    OutputSchema,
    canonical_json_sha256,
    freeze_mapping,
    freeze_value,
    is_machine_specific_path,
    unfreeze_to_json,
    validate_finite_float,
    validate_non_empty_str,
    validate_non_negative_int,
    validate_positive_int,
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _reject_machine_path(value: Any, field_name: str) -> str:
    if isinstance(value, Path):
        raise UVMConfigError(
            f"{field_name} cannot be a pathlib.Path ({str(value)!r}); use a portable identifier."
        )
    cleaned = validate_non_empty_str(value, field_name)
    if is_machine_specific_path(cleaned):
        raise UVMConfigError(
            f"{field_name} must be a portable logical identifier without machine-specific "
            f"filesystem paths, got {value!r}."
        )
    return cleaned


def _validate_portable_metadata(value: Any, path: str) -> None:
    if isinstance(value, Path):
        raise UVMConfigError(
            f"DatasetReference metadata cannot contain pathlib.Path at {path!r} "
            f"({str(value)!r}); use portable strings instead."
        )
    if isinstance(value, str):
        if is_machine_specific_path(value):
            raise UVMConfigError(
                f"DatasetReference metadata at {path!r} contains machine-specific "
                f"filesystem path {value!r}."
            )
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            if not isinstance(k, str):
                raise UVMConfigError(
                    f"Mapping keys must be strings at {path!r}, got {type(k).__name__}."
                )
            if is_machine_specific_path(k):
                raise UVMConfigError(
                    f"DatasetReference metadata key at {path!r} contains machine-specific "
                    f"path {k!r}."
                )
            _validate_portable_metadata(v, f"{path}.{k}")
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _validate_portable_metadata(item, f"{path}[{idx}]")


def _validate_hex_digest(value: Any, name: str) -> str:
    if not isinstance(value, str) or _SHA256_HEX_RE.match(value) is None:
        raise UVMConfigError(
            f"{name} must be a 64-character lowercase SHA-256 hex digest, got {value!r}."
        )
    return value


def _validate_optional_hex_digest(value: Any, name: str) -> str | None:
    if value is None:
        return None
    return _validate_hex_digest(value, name)


@dataclass(frozen=True)
class DatasetReference:
    """Portable, path-independent dataset descriptor."""

    dataset_name: str
    split: str = "train"
    version: str = "1"
    num_samples: int | None = None
    content_hash: str | None = None
    uri: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    spec_hash: str = field(init=False)

    def __post_init__(self) -> None:
        name = _reject_machine_path(self.dataset_name, "DatasetReference.dataset_name")
        split = validate_non_empty_str(self.split, "DatasetReference.split")
        version = validate_non_empty_str(self.version, "DatasetReference.version")
        samples = (
            validate_non_negative_int(self.num_samples, "DatasetReference.num_samples")
            if self.num_samples is not None
            else None
        )
        c_hash = (
            validate_non_empty_str(self.content_hash, "DatasetReference.content_hash")
            if self.content_hash is not None
            else None
        )
        uri = (
            _reject_machine_path(self.uri, "DatasetReference.uri")
            if self.uri is not None
            else None
        )
        _validate_portable_metadata(self.metadata, "DatasetReference.metadata")
        frozen_meta = freeze_mapping(self.metadata, "DatasetReference.metadata")

        object.__setattr__(self, "dataset_name", name)
        object.__setattr__(self, "split", split)
        object.__setattr__(self, "version", version)
        object.__setattr__(self, "num_samples", samples)
        object.__setattr__(self, "content_hash", c_hash)
        object.__setattr__(self, "uri", uri)
        object.__setattr__(self, "metadata", frozen_meta)
        object.__setattr__(self, "spec_hash", self.compute_hash())

    def __hash__(self) -> int:
        return hash(self.spec_hash)

    def _canonical_payload(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "split": self.split,
            "version": self.version,
            "num_samples": self.num_samples,
            "content_hash": self.content_hash,
            "uri": self.uri,
            "metadata": unfreeze_to_json(self.metadata, "DatasetReference.metadata"),
        }

    def compute_hash(self) -> str:
        """Compute canonical SHA-256 hash excluding ``spec_hash``."""
        return canonical_json_sha256(self._canonical_payload(), label="DatasetReference")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-safe dictionary including ``spec_hash``."""
        payload = self._canonical_payload()
        payload["spec_hash"] = self.spec_hash
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DatasetReference:
        """Deserialize and validate hash of a ``DatasetReference`` mapping."""
        if not isinstance(data, Mapping):
            raise UVMConfigError(
                f"DatasetReference.from_dict expects a Mapping, got {type(data).__name__}."
            )
        allowed = {
            "dataset_name",
            "split",
            "version",
            "num_samples",
            "content_hash",
            "uri",
            "metadata",
            "spec_hash",
        }
        unknown = set(data.keys()) - allowed
        if unknown:
            raise UVMConfigError(
                f"Unknown keys in DatasetReference payload: {sorted(unknown)!r}."
            )
        if "dataset_name" not in data or "spec_hash" not in data:
            raise UVMConfigError(
                "DatasetReference payload requires 'dataset_name' and 'spec_hash'."
            )
        expected_hash = _validate_hex_digest(data["spec_hash"], "DatasetReference.spec_hash")
        instance = cls(
            dataset_name=data["dataset_name"],
            split=data.get("split", "train"),
            version=data.get("version", "1"),
            num_samples=data.get("num_samples"),
            content_hash=data.get("content_hash"),
            uri=data.get("uri"),
            metadata=data.get("metadata") or {},
        )
        if instance.spec_hash != expected_hash:
            raise UVMConfigError(
                f"DatasetReference hash mismatch: expected {expected_hash!r}, "
                f"computed {instance.spec_hash!r}."
            )
        return instance


@dataclass(frozen=True)
class PreprocessingSpec:
    """Deeply immutable preprocessing configuration contract."""

    name: str
    version: int = 1
    params: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    steps: tuple[Mapping[str, Any], ...] = ()
    spec_hash: str = field(init=False)

    def __post_init__(self) -> None:
        cleaned_name = validate_non_empty_str(self.name, "PreprocessingSpec.name")
        version = validate_positive_int(self.version, "PreprocessingSpec.version")
        frozen_params = freeze_mapping(self.params, "PreprocessingSpec.params")

        if isinstance(self.steps, (str, bytes)) or not isinstance(self.steps, Sequence):
            raise UVMConfigError(
                f"PreprocessingSpec.steps must be a sequence of Mappings, "
                f"got {type(self.steps).__name__}."
            )
        frozen_steps: list[Mapping[str, Any]] = []
        for idx, step in enumerate(self.steps):
            frozen_steps.append(freeze_mapping(step, f"PreprocessingSpec.steps[{idx}]"))

        object.__setattr__(self, "name", cleaned_name)
        object.__setattr__(self, "version", version)
        object.__setattr__(self, "params", frozen_params)
        object.__setattr__(self, "steps", tuple(frozen_steps))
        object.__setattr__(self, "spec_hash", self.compute_hash())

    def __hash__(self) -> int:
        return hash(self.spec_hash)

    def _canonical_payload(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "params": unfreeze_to_json(self.params, "PreprocessingSpec.params"),
            "steps": [
                unfreeze_to_json(step, f"PreprocessingSpec.steps[{idx}]")
                for idx, step in enumerate(self.steps)
            ],
        }

    def compute_hash(self) -> str:
        """Compute canonical SHA-256 hash excluding ``spec_hash``."""
        return canonical_json_sha256(self._canonical_payload(), label="PreprocessingSpec")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-safe dictionary including ``spec_hash``."""
        payload = self._canonical_payload()
        payload["spec_hash"] = self.spec_hash
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PreprocessingSpec:
        """Deserialize and validate hash of a ``PreprocessingSpec`` mapping."""
        if not isinstance(data, Mapping):
            raise UVMConfigError(
                f"PreprocessingSpec.from_dict expects a Mapping, got {type(data).__name__}."
            )
        allowed = {"name", "version", "params", "steps", "spec_hash"}
        unknown = set(data.keys()) - allowed
        if unknown:
            raise UVMConfigError(
                f"Unknown keys in PreprocessingSpec payload: {sorted(unknown)!r}."
            )
        if "name" not in data or "spec_hash" not in data:
            raise UVMConfigError("PreprocessingSpec payload requires 'name' and 'spec_hash'.")
        expected_hash = _validate_hex_digest(data["spec_hash"], "PreprocessingSpec.spec_hash")
        instance = cls(
            name=data["name"],
            version=data.get("version", 1),
            params=data.get("params") or {},
            steps=tuple(data.get("steps") or ()),
        )
        if instance.spec_hash != expected_hash:
            raise UVMConfigError(
                f"PreprocessingSpec hash mismatch: expected {expected_hash!r}, "
                f"computed {instance.spec_hash!r}."
            )
        return instance


@dataclass(frozen=True)
class TrainingSpec:
    """Deeply immutable training hyperparameter specification."""

    optimizer_name: str
    learning_rate: float
    batch_size: int
    epochs: int
    seed: int | None = None
    scheduler_name: str | None = None
    weight_decay: float = 0.0
    extra_config: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    spec_hash: str = field(init=False)

    def __post_init__(self) -> None:
        opt_name = validate_non_empty_str(self.optimizer_name, "TrainingSpec.optimizer_name")
        lr = validate_finite_float(
            self.learning_rate, "TrainingSpec.learning_rate", min_value=0.0, strictly_greater=True
        )
        bs = validate_positive_int(self.batch_size, "TrainingSpec.batch_size")
        ep = validate_positive_int(self.epochs, "TrainingSpec.epochs")
        seed = (
            validate_non_negative_int(self.seed, "TrainingSpec.seed")
            if self.seed is not None
            else None
        )
        sched_name = (
            validate_non_empty_str(self.scheduler_name, "TrainingSpec.scheduler_name")
            if self.scheduler_name is not None
            else None
        )
        wd = validate_finite_float(
            self.weight_decay, "TrainingSpec.weight_decay", min_value=0.0, strictly_greater=False
        )
        frozen_extra = freeze_mapping(self.extra_config, "TrainingSpec.extra_config")

        object.__setattr__(self, "optimizer_name", opt_name)
        object.__setattr__(self, "learning_rate", lr)
        object.__setattr__(self, "batch_size", bs)
        object.__setattr__(self, "epochs", ep)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "scheduler_name", sched_name)
        object.__setattr__(self, "weight_decay", wd)
        object.__setattr__(self, "extra_config", frozen_extra)
        object.__setattr__(self, "spec_hash", self.compute_hash())

    def __hash__(self) -> int:
        return hash(self.spec_hash)

    def _canonical_payload(self) -> dict[str, Any]:
        return {
            "optimizer_name": self.optimizer_name,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "seed": self.seed,
            "scheduler_name": self.scheduler_name,
            "weight_decay": self.weight_decay,
            "extra_config": unfreeze_to_json(self.extra_config, "TrainingSpec.extra_config"),
        }

    def compute_hash(self) -> str:
        """Compute canonical SHA-256 hash excluding ``spec_hash``."""
        return canonical_json_sha256(self._canonical_payload(), label="TrainingSpec")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-safe dictionary including ``spec_hash``."""
        payload = self._canonical_payload()
        payload["spec_hash"] = self.spec_hash
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainingSpec:
        """Deserialize and validate hash of a ``TrainingSpec`` mapping."""
        if not isinstance(data, Mapping):
            raise UVMConfigError(
                f"TrainingSpec.from_dict expects a Mapping, got {type(data).__name__}."
            )
        allowed = {
            "optimizer_name",
            "learning_rate",
            "batch_size",
            "epochs",
            "seed",
            "scheduler_name",
            "weight_decay",
            "extra_config",
            "spec_hash",
        }
        unknown = set(data.keys()) - allowed
        if unknown:
            raise UVMConfigError(f"Unknown keys in TrainingSpec payload: {sorted(unknown)!r}.")
        for req in ("optimizer_name", "learning_rate", "batch_size", "epochs", "spec_hash"):
            if req not in data:
                raise UVMConfigError(f"TrainingSpec payload missing required key {req!r}.")

        expected_hash = _validate_hex_digest(data["spec_hash"], "TrainingSpec.spec_hash")
        instance = cls(
            optimizer_name=data["optimizer_name"],
            learning_rate=data["learning_rate"],
            batch_size=data["batch_size"],
            epochs=data["epochs"],
            seed=data.get("seed"),
            scheduler_name=data.get("scheduler_name"),
            weight_decay=data.get("weight_decay", 0.0),
            extra_config=data.get("extra_config") or {},
        )
        if instance.spec_hash != expected_hash:
            raise UVMConfigError(
                f"TrainingSpec hash mismatch: expected {expected_hash!r}, "
                f"computed {instance.spec_hash!r}."
            )
        return instance


@dataclass(frozen=True)
class ModelSpec:
    """Deeply immutable full model specification independent of runtime instances."""

    architecture_name: str
    architecture_config: Mapping[str, Any]
    output_schema: OutputSchema
    task_type: str | None = None
    preprocessing_spec: PreprocessingSpec | None = None
    training_spec: TrainingSpec | None = None
    dataset_reference: DatasetReference | None = None
    spec_version: int = 1
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    spec_hash: str = field(init=False)

    def __post_init__(self) -> None:
        version = validate_positive_int(self.spec_version, "ModelSpec.spec_version")
        arch_name = validate_non_empty_str(self.architecture_name, "ModelSpec.architecture_name")
        frozen_arch_cfg = freeze_mapping(self.architecture_config, "ModelSpec.architecture_config")
        if not isinstance(self.output_schema, OutputSchema):
            raise UVMConfigError(
                "ModelSpec.output_schema must be an OutputSchema instance, "
                f"got {type(self.output_schema).__name__}."
            )
        if self.output_schema.schema_hash != self.output_schema.compute_hash():
            raise UVMConfigError("ModelSpec.output_schema failed hash integrity check.")
        if (
            self.output_schema.vocabulary is not None
            and self.output_schema.vocabulary.vocabulary_hash
            != self.output_schema.vocabulary.compute_hash()
        ):
            raise UVMConfigError(
                "ModelSpec.output_schema.vocabulary failed hash integrity check."
            )
        resolved_task = (
            validate_non_empty_str(self.task_type, "ModelSpec.task_type")
            if self.task_type is not None
            else self.output_schema.task_type
        )
        if resolved_task != self.output_schema.task_type:
            raise UVMConfigError(
                f"ModelSpec.task_type ({resolved_task!r}) must match "
                f"output_schema.task_type ({self.output_schema.task_type!r})."
            )
        if self.preprocessing_spec is not None:
            if not isinstance(self.preprocessing_spec, PreprocessingSpec):
                raise UVMConfigError(
                    "ModelSpec.preprocessing_spec must be PreprocessingSpec or None, "
                    f"got {type(self.preprocessing_spec).__name__}."
                )
            if self.preprocessing_spec.spec_hash != self.preprocessing_spec.compute_hash():
                raise UVMConfigError("ModelSpec.preprocessing_spec failed hash integrity check.")
        if self.training_spec is not None:
            if not isinstance(self.training_spec, TrainingSpec):
                raise UVMConfigError(
                    "ModelSpec.training_spec must be TrainingSpec or None, "
                    f"got {type(self.training_spec).__name__}."
                )
            if self.training_spec.spec_hash != self.training_spec.compute_hash():
                raise UVMConfigError("ModelSpec.training_spec failed hash integrity check.")
        if self.dataset_reference is not None:
            if not isinstance(self.dataset_reference, DatasetReference):
                raise UVMConfigError(
                    "ModelSpec.dataset_reference must be DatasetReference or None, "
                    f"got {type(self.dataset_reference).__name__}."
                )
            if self.dataset_reference.spec_hash != self.dataset_reference.compute_hash():
                raise UVMConfigError("ModelSpec.dataset_reference failed hash integrity check.")
        frozen_meta = freeze_mapping(self.metadata, "ModelSpec.metadata")

        object.__setattr__(self, "spec_version", version)
        object.__setattr__(self, "architecture_name", arch_name)
        object.__setattr__(self, "architecture_config", frozen_arch_cfg)
        object.__setattr__(self, "task_type", resolved_task)
        object.__setattr__(self, "metadata", frozen_meta)
        object.__setattr__(self, "spec_hash", self.compute_hash())

    def __hash__(self) -> int:
        return hash(self.spec_hash)

    def _canonical_payload(self) -> dict[str, Any]:
        return {
            "spec_version": self.spec_version,
            "task_type": self.task_type,
            "architecture_name": self.architecture_name,
            "architecture_config": unfreeze_to_json(
                self.architecture_config, "ModelSpec.architecture_config"
            ),
            "output_schema": self.output_schema.to_dict(),
            "preprocessing_spec": (
                self.preprocessing_spec.to_dict() if self.preprocessing_spec is not None else None
            ),
            "training_spec": (
                self.training_spec.to_dict() if self.training_spec is not None else None
            ),
            "dataset_reference": (
                self.dataset_reference.to_dict() if self.dataset_reference is not None else None
            ),
            "metadata": unfreeze_to_json(self.metadata, "ModelSpec.metadata"),
        }

    def compute_hash(self) -> str:
        """Compute canonical SHA-256 hash excluding ``spec_hash``."""
        return canonical_json_sha256(self._canonical_payload(), label="ModelSpec")

    def to_binding_hashes(self) -> BindingHashes:
        """Derive immutable ``BindingHashes`` for this specification."""
        return BindingHashes.from_model_spec(self)

    def to_dict(self) -> dict[str, Any]:
        """Serialize ``ModelSpec`` to a JSON-safe dictionary including ``spec_hash``."""
        payload = self._canonical_payload()
        payload["spec_hash"] = self.spec_hash
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelSpec:
        """Deserialize and verify ``ModelSpec`` and all nested spec hashes."""
        if not isinstance(data, Mapping):
            raise UVMConfigError(
                f"ModelSpec.from_dict expects a Mapping, got {type(data).__name__}."
            )
        allowed = {
            "spec_version",
            "task_type",
            "architecture_name",
            "architecture_config",
            "output_schema",
            "preprocessing_spec",
            "training_spec",
            "dataset_reference",
            "metadata",
            "spec_hash",
        }
        unknown = set(data.keys()) - allowed
        if unknown:
            raise UVMConfigError(f"Unknown keys in ModelSpec payload: {sorted(unknown)!r}.")
        for req in ("architecture_name", "architecture_config", "output_schema", "spec_hash"):
            if req not in data:
                raise UVMConfigError(f"ModelSpec payload missing required key {req!r}.")

        expected_hash = _validate_hex_digest(data["spec_hash"], "ModelSpec.spec_hash")
        raw_schema = data["output_schema"]
        schema = (
            raw_schema
            if isinstance(raw_schema, OutputSchema)
            else OutputSchema.from_dict(raw_schema)
        )
        raw_prep = data.get("preprocessing_spec")
        prep = (
            None
            if raw_prep is None
            else (
                raw_prep
                if isinstance(raw_prep, PreprocessingSpec)
                else PreprocessingSpec.from_dict(raw_prep)
            )
        )
        raw_train = data.get("training_spec")
        train = (
            None
            if raw_train is None
            else (
                raw_train
                if isinstance(raw_train, TrainingSpec)
                else TrainingSpec.from_dict(raw_train)
            )
        )
        raw_data_ref = data.get("dataset_reference")
        data_ref = (
            None
            if raw_data_ref is None
            else (
                raw_data_ref
                if isinstance(raw_data_ref, DatasetReference)
                else DatasetReference.from_dict(raw_data_ref)
            )
        )

        instance = cls(
            architecture_name=data["architecture_name"],
            architecture_config=freeze_value(
                data["architecture_config"], "ModelSpec.architecture_config"
            ),
            output_schema=schema,
            task_type=data.get("task_type"),
            preprocessing_spec=prep,
            training_spec=train,
            dataset_reference=data_ref,
            spec_version=data.get("spec_version", 1),
            metadata=data.get("metadata") or {},
        )
        if instance.spec_hash != expected_hash:
            raise UVMConfigError(
                f"ModelSpec hash mismatch: expected {expected_hash!r}, "
                f"computed {instance.spec_hash!r}."
            )
        return instance


@dataclass(frozen=True)
class BindingHashes:
    """Cryptographic digest bundle tying checkpoints and model instances to a ``ModelSpec``."""

    architecture_hash: str
    schema_hash: str
    spec_hash: str
    preprocessing_hash: str | None = None
    training_hash: str | None = None
    dataset_hash: str | None = None

    def __post_init__(self) -> None:
        arch = _validate_hex_digest(self.architecture_hash, "BindingHashes.architecture_hash")
        sch = _validate_hex_digest(self.schema_hash, "BindingHashes.schema_hash")
        spc = _validate_hex_digest(self.spec_hash, "BindingHashes.spec_hash")
        prep = _validate_optional_hex_digest(
            self.preprocessing_hash, "BindingHashes.preprocessing_hash"
        )
        trn = _validate_optional_hex_digest(self.training_hash, "BindingHashes.training_hash")
        ds = _validate_optional_hex_digest(self.dataset_hash, "BindingHashes.dataset_hash")

        object.__setattr__(self, "architecture_hash", arch)
        object.__setattr__(self, "schema_hash", sch)
        object.__setattr__(self, "spec_hash", spc)
        object.__setattr__(self, "preprocessing_hash", prep)
        object.__setattr__(self, "training_hash", trn)
        object.__setattr__(self, "dataset_hash", ds)

    @classmethod
    def from_model_spec(cls, spec: ModelSpec) -> BindingHashes:
        """Derive ``BindingHashes`` from a validated ``ModelSpec``."""
        if not isinstance(spec, ModelSpec):
            raise UVMConfigError(
                f"BindingHashes.from_model_spec expects ModelSpec, got {type(spec).__name__}."
            )
        arch_hash = compute_experiment_config_hash(
            unfreeze_to_json(spec.architecture_config, "ModelSpec.architecture_config")
        )
        return cls(
            architecture_hash=arch_hash,
            schema_hash=spec.output_schema.schema_hash,
            spec_hash=spec.spec_hash,
            preprocessing_hash=(
                spec.preprocessing_spec.spec_hash
                if spec.preprocessing_spec is not None
                else None
            ),
            training_hash=(
                spec.training_spec.spec_hash if spec.training_spec is not None else None
            ),
            dataset_hash=(
                spec.dataset_reference.spec_hash if spec.dataset_reference is not None else None
            ),
        )

    def mismatched_fields(self, other: BindingHashes) -> tuple[str, ...]:
        """Return ordered digest field names where ``self`` differs from ``other``."""
        if not isinstance(other, BindingHashes):
            return ("type",)
        fields = (
            "architecture_hash",
            "schema_hash",
            "spec_hash",
            "preprocessing_hash",
            "training_hash",
            "dataset_hash",
        )
        return tuple(
            field_name
            for field_name in fields
            if getattr(self, field_name) != getattr(other, field_name)
        )

    def matches(self, other: BindingHashes) -> bool:
        """Return True iff every digest matches ``other`` identically."""
        if not isinstance(other, BindingHashes):
            return False
        return len(self.mismatched_fields(other)) == 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize binding hashes to a JSON- and weights_only-safe dictionary."""
        return {
            "architecture_hash": self.architecture_hash,
            "schema_hash": self.schema_hash,
            "spec_hash": self.spec_hash,
            "preprocessing_hash": self.preprocessing_hash,
            "training_hash": self.training_hash,
            "dataset_hash": self.dataset_hash,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BindingHashes:
        """Deserialize and validate ``BindingHashes`` from a mapping."""
        if not isinstance(data, Mapping):
            raise UVMConfigError(
                f"BindingHashes.from_dict expects a Mapping, got {type(data).__name__}."
            )
        allowed = {
            "architecture_hash",
            "schema_hash",
            "spec_hash",
            "preprocessing_hash",
            "training_hash",
            "dataset_hash",
        }
        unknown = set(data.keys()) - allowed
        if unknown:
            raise UVMConfigError(f"Unknown keys in BindingHashes payload: {sorted(unknown)!r}.")
        for req in ("architecture_hash", "schema_hash", "spec_hash"):
            if req not in data:
                raise UVMConfigError(f"BindingHashes payload missing required key {req!r}.")
        return cls(
            architecture_hash=data["architecture_hash"],
            schema_hash=data["schema_hash"],
            spec_hash=data["spec_hash"],
            preprocessing_hash=data.get("preprocessing_hash"),
            training_hash=data.get("training_hash"),
            dataset_hash=data.get("dataset_hash"),
        )
