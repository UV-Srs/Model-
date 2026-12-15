"""Dataset validation contracts, reports, and DetectionAnnotation flag helpers.

Purpose:
    Provide strict, fail-loud validation helpers for dataset indices, image/annotation
    dimensions, and reserved per-object boolean flags (``is_difficult``, ``is_crowd``)
    stored inside ``DetectionAnnotation.metadata`` without altering ``uvm.vision``.

Dependencies:
    ``collections.abc``, ``dataclasses``, ``typing``, ``torch``, ``uvm.core.*``,
    ``uvm.vision.annotations``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch

from uvm.core.device import resolve_device
from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.vision.annotations import DetectionAnnotation

DIFFICULT_METADATA_KEY: str = "is_difficult"
CROWD_METADATA_KEY: str = "is_crowd"

DatasetValidationLevel = Literal["index", "header", "decode"]
VALID_VALIDATION_LEVELS: tuple[DatasetValidationLevel, ...] = ("index", "header", "decode")


@dataclass(frozen=True, slots=True)
class DatasetValidationReport:
    """Structured summary produced by ``BaseVisionDataset.validate(...)``."""

    dataset_name: str
    split: str
    adapter_name: str
    level: DatasetValidationLevel
    num_samples: int
    verified_images: int
    content_hash: str
    config_hash: str


def parse_boolean_flag_sequence(
    raw: Any,
    *,
    num_objects: int,
    label: str,
) -> tuple[bool, ...]:
    """Strictly parse a sequence of Python ``bool`` values of exact length ``num_objects``."""
    if isinstance(num_objects, bool) or not isinstance(num_objects, int) or num_objects < 0:
        raise UVMConfigError(f"num_objects must be a non-negative int, got {num_objects!r}.")
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise UVMDataValidationError(
            f"{label} must be a sequence of booleans, got {type(raw).__name__}."
        )
    if len(raw) != num_objects:
        raise UVMDataValidationError(
            f"{label} length ({len(raw)}) must match num_objects ({num_objects})."
        )
    cleaned: list[bool] = []
    for idx, value in enumerate(raw):
        if type(value) is not bool:
            raise UVMDataValidationError(
                f"{label}[{idx}] must be an exact Python bool, got {value!r} "
                f"({type(value).__name__})."
            )
        cleaned.append(value)
    return tuple(cleaned)


def validate_detection_flag_mutual_exclusion(
    is_difficult: Sequence[bool],
    is_crowd: Sequence[bool],
    *,
    context: str = "detection annotation",
) -> None:
    """Reject any ground-truth object marked simultaneously as difficult and crowd."""
    if len(is_difficult) != len(is_crowd):
        raise UVMDataValidationError(
            f"{context} difficult/crowd flag lengths differ "
            f"({len(is_difficult)} vs {len(is_crowd)})."
        )
    for idx, (diff_v, crowd_v) in enumerate(zip(is_difficult, is_crowd, strict=True)):
        if diff_v and crowd_v:
            raise UVMDataValidationError(
                f"{context} object {idx} cannot be marked both is_difficult=True and is_crowd=True."
            )


def attach_detection_flags_metadata(
    metadata: Mapping[str, Any] | None,
    *,
    num_objects: int,
    is_difficult: Sequence[bool] | None = None,
    is_crowd: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Validate and merge JSON-safe ``is_difficult`` / ``is_crowd`` lists into metadata."""
    if metadata is not None and not isinstance(metadata, Mapping):
        raise UVMConfigError(f"metadata must be a Mapping or None, got {type(metadata).__name__}.")
    merged: dict[str, Any] = dict(metadata) if metadata is not None else {}

    diff_from_meta = (
        parse_boolean_flag_sequence(
            merged[DIFFICULT_METADATA_KEY],
            num_objects=num_objects,
            label=f"metadata[{DIFFICULT_METADATA_KEY!r}]",
        )
        if DIFFICULT_METADATA_KEY in merged
        else None
    )
    crowd_from_meta = (
        parse_boolean_flag_sequence(
            merged[CROWD_METADATA_KEY],
            num_objects=num_objects,
            label=f"metadata[{CROWD_METADATA_KEY!r}]",
        )
        if CROWD_METADATA_KEY in merged
        else None
    )

    if is_difficult is not None:
        parsed_diff = parse_boolean_flag_sequence(
            is_difficult, num_objects=num_objects, label=DIFFICULT_METADATA_KEY
        )
        if diff_from_meta is not None and diff_from_meta != parsed_diff:
            raise UVMDataValidationError(
                f"Conflicting {DIFFICULT_METADATA_KEY!r} values between metadata and argument."
            )
        merged[DIFFICULT_METADATA_KEY] = list(parsed_diff)
        eff_diff = parsed_diff
    elif diff_from_meta is not None:
        merged[DIFFICULT_METADATA_KEY] = list(diff_from_meta)
        eff_diff = diff_from_meta
    else:
        eff_diff = (False,) * num_objects

    if is_crowd is not None:
        parsed_crowd = parse_boolean_flag_sequence(
            is_crowd, num_objects=num_objects, label=CROWD_METADATA_KEY
        )
        if crowd_from_meta is not None and crowd_from_meta != parsed_crowd:
            raise UVMDataValidationError(
                f"Conflicting {CROWD_METADATA_KEY!r} values between metadata and argument."
            )
        merged[CROWD_METADATA_KEY] = list(parsed_crowd)
        eff_crowd = parsed_crowd
    elif crowd_from_meta is not None:
        merged[CROWD_METADATA_KEY] = list(crowd_from_meta)
        eff_crowd = crowd_from_meta
    else:
        eff_crowd = (False,) * num_objects

    validate_detection_flag_mutual_exclusion(
        eff_diff, eff_crowd, context="DetectionAnnotation.metadata"
    )
    return merged


def extract_detection_flags(
    annotation: DetectionAnnotation,
    *,
    device: str | torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract validated ``(is_difficult, is_crowd)`` boolean tensors from ``annotation``."""
    if not isinstance(annotation, DetectionAnnotation):
        raise UVMConfigError(
            f"annotation must be DetectionAnnotation, got {type(annotation).__name__}."
        )
    annotation.validate()
    num_obj = annotation.num_objects
    target_device = annotation.device if device is None else resolve_device(device)

    raw_meta = annotation.metadata
    diff_tuple = (
        parse_boolean_flag_sequence(
            raw_meta[DIFFICULT_METADATA_KEY],
            num_objects=num_obj,
            label=f"DetectionAnnotation.metadata[{DIFFICULT_METADATA_KEY!r}]",
        )
        if DIFFICULT_METADATA_KEY in raw_meta
        else (False,) * num_obj
    )
    crowd_tuple = (
        parse_boolean_flag_sequence(
            raw_meta[CROWD_METADATA_KEY],
            num_objects=num_obj,
            label=f"DetectionAnnotation.metadata[{CROWD_METADATA_KEY!r}]",
        )
        if CROWD_METADATA_KEY in raw_meta
        else (False,) * num_obj
    )
    validate_detection_flag_mutual_exclusion(
        diff_tuple, crowd_tuple, context="DetectionAnnotation.metadata"
    )
    diff_t = torch.tensor(diff_tuple, dtype=torch.bool, device=target_device)
    crowd_t = torch.tensor(crowd_tuple, dtype=torch.bool, device=target_device)
    return diff_t, crowd_t


__all__ = [
    "CROWD_METADATA_KEY",
    "DIFFICULT_METADATA_KEY",
    "VALID_VALIDATION_LEVELS",
    "DatasetValidationLevel",
    "DatasetValidationReport",
    "attach_detection_flags_metadata",
    "extract_detection_flags",
    "parse_boolean_flag_sequence",
    "validate_detection_flag_mutual_exclusion",
]
