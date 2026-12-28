"""Shared UVM Vision task protocols and schema validation utilities."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from uvm.core.contracts import (
    ModelSpecAwareTaskProtocol,
    RNGScopedTaskProtocol,
    SchemaAwareTaskProtocol,
)
from uvm.core.exceptions import UVMConfigError
from uvm.core.schema import ClassVocabulary, OutputSchema, unfreeze_to_json
from uvm.vision.core import (
    VisionInputSpec,
    parse_box_format,
    parse_coordinate_system,
)
from uvm.vision.inputs import VisionImageBatch


@runtime_checkable
class VisionTaskProtocol(
    ModelSpecAwareTaskProtocol,
    SchemaAwareTaskProtocol,
    RNGScopedTaskProtocol,
    Protocol,
):
    """Minimum structural protocol shared by all UVM Vision tasks."""

    @property
    def input_spec(self) -> VisionInputSpec | None:
        """Return the expected ``VisionInputSpec`` for input validation, if bound."""

    @property
    def requires_input_spec(self) -> bool:
        """Return True when this task requires an explicit ``VisionInputSpec`` contract."""

    def validate_input_batch(self, images: VisionImageBatch) -> None:
        """Validate ``images`` against this task's input contract."""


def merge_vision_schema_metadata(
    base: Mapping[str, Any] | None,
    *,
    input_spec: VisionInputSpec | None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge caller schema metadata with reserved vision keys, rejecting conflicts loudly."""
    if base is not None and not isinstance(base, Mapping):
        raise UVMConfigError(f"metadata must be a Mapping or None, got {type(base).__name__}.")
    merged: dict[str, Any] = dict(base) if base is not None else {}

    if "vision_input_spec" in merged:
        raw_user_spec = unfreeze_to_json(
            merged["vision_input_spec"], "OutputSchema.metadata.vision_input_spec"
        )
        parsed_user_spec = VisionInputSpec.from_dict(raw_user_spec)
        if input_spec is not None:
            if not isinstance(input_spec, VisionInputSpec):
                raise UVMConfigError(
                    f"input_spec must be VisionInputSpec or None, got {type(input_spec).__name__}."
                )
            if parsed_user_spec != input_spec:
                raise UVMConfigError(
                    "Conflicting reserved OutputSchema metadata key 'vision_input_spec': "
                    "caller metadata does not match the supplied input_spec."
                )

    if input_spec is not None:
        if not isinstance(input_spec, VisionInputSpec):
            raise UVMConfigError(
                f"input_spec must be VisionInputSpec or None, got {type(input_spec).__name__}."
            )
        merged["vision_input_spec"] = input_spec.to_dict()

    if extra is not None:
        for key, expected_val in extra.items():
            if key in merged:
                existing = merged[key]
                if key == "box_format":
                    matches = parse_box_format(existing).value == expected_val
                elif key == "coordinate_system":
                    matches = parse_coordinate_system(existing).value == expected_val
                else:
                    matches = existing == expected_val
                if not matches:
                    raise UVMConfigError(
                        f"Conflicting reserved OutputSchema metadata key {key!r}: "
                        f"caller metadata specifies {existing!r}, expected {expected_val!r}."
                    )
            merged[key] = expected_val
    return merged


def validate_vision_schema_header(
    schema: OutputSchema,
    *,
    expected_task_type: str,
    expected_output_kind: str,
    expected_fields: tuple[str, ...],
    task_label: str,
    require_vocabulary: bool = True,
) -> None:
    """Validate common ``OutputSchema`` integrity, task kind, fields, vocabulary, and input spec."""
    if not isinstance(schema, OutputSchema):
        raise UVMConfigError(
            f"output_schema must be OutputSchema, got {type(schema).__name__}."
        )
    if schema.schema_hash != schema.compute_hash():
        raise UVMConfigError("OutputSchema hash integrity verification failed.")
    if schema.schema_version != 1:
        raise UVMConfigError(
            f"{task_label} requires schema_version == 1, got {schema.schema_version!r}."
        )
    if schema.task_type != expected_task_type:
        raise UVMConfigError(
            f"{task_label} requires task_type=={expected_task_type!r}, got {schema.task_type!r}."
        )
    if schema.output_kind != expected_output_kind:
        raise UVMConfigError(
            f"{task_label} requires output_kind=={expected_output_kind!r}, "
            f"got {schema.output_kind!r}."
        )
    if schema.fields != expected_fields:
        raise UVMConfigError(
            f"{task_label} requires fields=={expected_fields!r}, got {schema.fields!r}."
        )
    if require_vocabulary:
        if schema.vocabulary is None or not isinstance(schema.vocabulary, ClassVocabulary):
            raise UVMConfigError(f"{task_label} OutputSchema requires a ClassVocabulary.")
    elif schema.vocabulary is not None:
        raise UVMConfigError(
            f"{task_label} OutputSchema must not define a ClassVocabulary."
        )
    if "vision_input_spec" in schema.metadata:
        raw_spec = unfreeze_to_json(
            schema.metadata["vision_input_spec"], "OutputSchema.metadata.vision_input_spec"
        )
        VisionInputSpec.from_dict(raw_spec)
