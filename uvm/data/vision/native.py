"""UVM Native Dataset Format v1 for classification and object detection.

Purpose:
    Load path-portable, hash-verified UVM Native v1 datasets (``dataset.json`` +
    split JSONL manifests) into ``UVMNativeClassificationDataset`` and
    ``UVMNativeDetectionDataset`` implementing UVM's Vision dataset adapter protocols.

Format Summary:
    - ``dataset.json``: ``format="uvm_native"``, ``format_version=1``,
      ``task_type``, verified ``ClassVocabulary`` dict, optional
      ``default_box_format`` / ``default_coordinate_system``, and ``splits`` map.
    - ``splits/<split>.jsonl``: per-sample JSON records with relative POSIX
      ``image``, optional ``image_id``, optional ``height``/``width``, and either
      ``label`` (classification) or ``boxes``/``labels`` + optional ``is_difficult`` /
      ``is_crowd`` (detection).

Dependencies:
    ``collections.abc``, ``dataclasses``, ``typing``, ``torch``,
    ``uvm.core.*``, ``uvm.vision.*``, ``uvm.data.vision.*``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.schema import (
    ClassVocabulary,
    validate_finite_float,
    validate_non_empty_str,
    validate_positive_int,
)
from uvm.data.vision.contracts import (
    BaseClassificationVisionDataset,
    BaseDetectionVisionDataset,
    DatasetIndexEntry,
    VisionDatasetConfig,
    VisionTaskKind,
)
from uvm.data.vision.io import (
    load_json_mapping,
    load_jsonl_records,
    resolve_safe_path,
    sha256_file,
)
from uvm.data.vision.validation import (
    parse_boolean_flag_sequence,
    validate_detection_flag_mutual_exclusion,
)
from uvm.vision.annotations import validate_box_tensor
from uvm.vision.core import (
    BoxFormat,
    CoordinateSystem,
    parse_box_format,
    parse_coordinate_system,
    validate_image_size,
)

UVM_NATIVE_FORMAT_NAME: str = "uvm_native"
SUPPORTED_NATIVE_FORMAT_VERSIONS: tuple[int, ...] = (1,)


@dataclass(frozen=True)
class UVMNativeDatasetConfig(VisionDatasetConfig):
    """Validated configuration for ``uvm_native`` v1 datasets."""

    task_type: VisionTaskKind = "classification"
    manifest_filename: str = "dataset.json"
    vocabulary: ClassVocabulary | None = None
    box_tolerance: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.task_type not in {"classification", "detection"}:
            raise UVMConfigError(
                f"task_type must be 'classification' or 'detection', got {self.task_type!r}."
            )
        manifest = validate_non_empty_str(self.manifest_filename, "manifest_filename")
        if self.vocabulary is not None and not isinstance(self.vocabulary, ClassVocabulary):
            raise UVMConfigError(
                f"vocabulary must be ClassVocabulary or None, got {type(self.vocabulary).__name__}."
            )
        tol = validate_finite_float(
            self.box_tolerance,
            "UVMNativeDatasetConfig.box_tolerance",
            min_value=0.0,
            strictly_greater=False,
        )
        object.__setattr__(self, "manifest_filename", manifest)
        object.__setattr__(self, "box_tolerance", tol)

    def portable_config_payload(self) -> dict[str, Any]:
        payload = super().portable_config_payload()
        payload.update(
            {
                "task_type": self.task_type,
                "manifest_filename": self.manifest_filename,
                "box_tolerance": self.box_tolerance,
            }
        )
        return payload

    def format_config_payload(self) -> dict[str, Any]:
        return {
            "format": UVM_NATIVE_FORMAT_NAME,
            "format_version": 1,
            "task_type": self.task_type,
            "manifest_filename": self.manifest_filename,
            "box_tolerance": self.box_tolerance,
        }

    def __getstate__(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "dataset_name": self.dataset_name,
            "preprocessing": self.preprocessing,
            "split": self.split,
            "version": self.version,
            "hash_mode": self.hash_mode,
            "verify_images_on_init": self.verify_images_on_init,
            "task_type": self.task_type,
            "manifest_filename": self.manifest_filename,
            "vocabulary_dict": (
                self.vocabulary.to_dict() if self.vocabulary is not None else None
            ),
            "box_tolerance": self.box_tolerance,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        raw_vocab = state["vocabulary_dict"]
        vocab = ClassVocabulary.from_dict(raw_vocab) if raw_vocab is not None else None
        object.__setattr__(self, "root", state["root"])
        object.__setattr__(self, "dataset_name", state["dataset_name"])
        object.__setattr__(self, "preprocessing", state["preprocessing"])
        object.__setattr__(self, "split", state["split"])
        object.__setattr__(self, "version", state["version"])
        object.__setattr__(self, "hash_mode", state["hash_mode"])
        object.__setattr__(self, "verify_images_on_init", state["verify_images_on_init"])
        object.__setattr__(self, "task_type", state["task_type"])
        object.__setattr__(self, "manifest_filename", state["manifest_filename"])
        object.__setattr__(self, "vocabulary", vocab)
        object.__setattr__(self, "box_tolerance", state["box_tolerance"])
        self.__post_init__()


def _resolve_class_index(raw_label: Any, *, vocabulary: ClassVocabulary, context: str) -> int:
    if isinstance(raw_label, str):
        return vocabulary.index_for(raw_label)
    if type(raw_label) is int:
        if raw_label < 0 or raw_label >= vocabulary.num_classes:
            raise UVMDataValidationError(
                f"{context} class index {raw_label} out of range [0, {vocabulary.num_classes})."
            )
        return raw_label
    raise UVMDataValidationError(
        f"{context} class label must be int index or class name str, got {raw_label!r}."
    )


def _parse_recorded_size(record: Mapping[str, Any], *, context: str) -> tuple[int, int] | None:
    has_h = "height" in record and record["height"] is not None
    has_w = "width" in record and record["width"] is not None
    if not has_h and not has_w:
        return None
    if has_h != has_w:
        raise UVMDataValidationError(
            f"{context} must specify both 'height' and 'width' or neither."
        )
    return validate_image_size((record["height"], record["width"]))


def _parse_image_id(raw_id: Any, *, context: str) -> str | int | None:
    if raw_id is None:
        return None
    if isinstance(raw_id, bool) or not isinstance(raw_id, (str, int)):
        raise UVMDataValidationError(f"{context}.image_id must be str, int, or None.")
    if isinstance(raw_id, str) and not raw_id.strip():
        raise UVMDataValidationError(f"{context}.image_id cannot be empty.")
    return raw_id


def _load_native_index(
    config: UVMNativeDatasetConfig,
    root_resolved: Any,
) -> tuple[ClassVocabulary, tuple[DatasetIndexEntry, ...], dict[str, str], dict[str, Any]]:
    manifest_path, manifest_rel = resolve_safe_path(
        root_resolved, config.manifest_filename, must_exist=True, label="native dataset.json"
    )
    payload = load_json_mapping(manifest_path, label="native dataset.json")

    allowed_top = {
        "format",
        "format_version",
        "task_type",
        "dataset_name",
        "vocabulary",
        "splits",
        "default_box_format",
        "default_coordinate_system",
        "metadata",
    }
    unknown_top = sorted(set(payload.keys()) - allowed_top)
    if unknown_top:
        raise UVMDataValidationError(f"Unknown keys in native dataset.json: {unknown_top!r}.")

    if payload.get("format") != UVM_NATIVE_FORMAT_NAME:
        raise UVMDataValidationError(
            f"Unsupported native dataset format {payload.get('format')!r}; "
            f"expected {UVM_NATIVE_FORMAT_NAME!r}."
        )
    fmt_ver = payload.get("format_version")
    if type(fmt_ver) is not int or fmt_ver not in SUPPORTED_NATIVE_FORMAT_VERSIONS:
        raise UVMDataValidationError(
            f"Unsupported native dataset format_version {fmt_ver!r}; "
            f"expected {SUPPORTED_NATIVE_FORMAT_VERSIONS}."
        )
    manifest_task = payload.get("task_type")
    if manifest_task != config.task_type:
        raise UVMDataValidationError(
            f"Native manifest task_type={manifest_task!r} conflicts with config "
            f"task_type={config.task_type!r}."
        )
    if "vocabulary" not in payload:
        raise UVMDataValidationError("Native dataset.json missing required 'vocabulary'.")
    vocab = ClassVocabulary.from_dict(payload["vocabulary"])
    if config.vocabulary is not None and config.vocabulary != vocab:
        raise UVMConfigError(
            "Explicit config.vocabulary conflicts with native dataset.json ClassVocabulary."
        )

    raw_splits = payload.get("splits")
    if not isinstance(raw_splits, Mapping) or config.split not in raw_splits:
        raise UVMDataValidationError(
            f"Native dataset.json missing split {config.split!r}."
        )
    split_entry = raw_splits[config.split]
    if not isinstance(split_entry, Mapping) or "manifest" not in split_entry:
        raise UVMDataValidationError(
            f"Native dataset.json splits[{config.split!r}] must map to object with 'manifest'."
        )
    allowed_split_keys = {"manifest", "num_samples", "sha256"}
    unknown_split = sorted(set(split_entry.keys()) - allowed_split_keys)
    if unknown_split:
        raise UVMDataValidationError(
            f"Unknown keys in splits[{config.split!r}]: {unknown_split!r}."
        )

    split_path, split_rel = resolve_safe_path(
        root_resolved,
        split_entry["manifest"],
        must_exist=True,
        label=f"split {config.split!r} manifest",
    )
    split_sha = sha256_file(split_path)
    if "sha256" in split_entry and split_entry["sha256"] is not None:
        exp_sha = split_entry["sha256"]
        if not isinstance(exp_sha, str) or exp_sha != split_sha:
            raise UVMDataValidationError(
                f"Split manifest {split_rel!r} SHA-256 mismatch: expected {exp_sha!r}, "
                f"computed {split_sha!r}."
            )

    raw_records = load_jsonl_records(split_path, label=f"native split {config.split!r}")
    if "num_samples" in split_entry and split_entry["num_samples"] is not None:
        exp_count = validate_positive_int(
            split_entry["num_samples"], f"splits[{config.split!r}].num_samples"
        )
        if exp_count != len(raw_records):
            raise UVMDataValidationError(
                f"Split {split_rel!r} sample count {len(raw_records)} mismatches declared "
                f"num_samples={exp_count}."
            )
    if not raw_records:
        raise UVMDataValidationError(f"Native split manifest {split_rel!r} contains no samples.")

    default_box_fmt = parse_box_format(payload.get("default_box_format", BoxFormat.XYXY))
    default_coord = parse_coordinate_system(
        payload.get("default_coordinate_system", CoordinateSystem.ABSOLUTE)
    )

    entries: list[DatasetIndexEntry] = []
    seen_image_ids: set[str | int] = set()
    allowed_cls_keys = {"image", "label", "image_id", "height", "width", "metadata"}
    allowed_det_keys = {
        "image",
        "boxes",
        "labels",
        "box_format",
        "coordinate_system",
        "is_difficult",
        "is_crowd",
        "image_id",
        "height",
        "width",
        "metadata",
    }

    for idx, rec in enumerate(raw_records):
        ctx = f"{split_rel} record {idx}"
        allowed_rec = allowed_cls_keys if config.task_type == "classification" else allowed_det_keys
        unknown_rec = sorted(set(rec.keys()) - allowed_rec)
        if unknown_rec:
            raise UVMDataValidationError(f"Unknown fields in {ctx}: {unknown_rec!r}.")
        if "image" not in rec:
            raise UVMDataValidationError(f"{ctx} missing required 'image'.")

        img_abs, img_rel = resolve_safe_path(
            root_resolved, rec["image"], must_exist=True, label=f"{ctx}.image"
        )
        file_bytes = int(img_abs.stat().st_size)
        recorded_size = _parse_recorded_size(rec, context=ctx)
        image_id = _parse_image_id(rec.get("image_id"), context=ctx)
        if image_id is not None:
            if image_id in seen_image_ids:
                raise UVMDataValidationError(f"Duplicate image_id {image_id!r} in {ctx}.")
            seen_image_ids.add(image_id)

        raw_meta = rec.get("metadata")
        if raw_meta is not None and not isinstance(raw_meta, Mapping):
            raise UVMDataValidationError(f"{ctx}.metadata must be a mapping or None.")
        meta_items = tuple(sorted(dict(raw_meta).items())) if raw_meta is not None else ()

        if config.task_type == "classification":
            if "label" not in rec:
                raise UVMDataValidationError(f"{ctx} missing required 'label'.")
            lbl_idx = _resolve_class_index(rec["label"], vocabulary=vocab, context=ctx)
            entries.append(
                DatasetIndexEntry(
                    sample_index=idx,
                    rel_image_path=img_rel,
                    file_size_bytes=file_bytes,
                    image_id=image_id,
                    recorded_size=recorded_size,
                    label=lbl_idx,
                    metadata_items=meta_items,
                )
            )
            continue

        if "boxes" not in rec or "labels" not in rec:
            raise UVMDataValidationError(f"{ctx} missing required 'boxes' or 'labels'.")
        raw_boxes = rec["boxes"]
        raw_labels = rec["labels"]
        if isinstance(raw_boxes, (str, bytes)) or not isinstance(raw_boxes, Sequence):
            raise UVMDataValidationError(f"{ctx}.boxes must be a list of [c0, c1, c2, c3] boxes.")
        if isinstance(raw_labels, (str, bytes)) or not isinstance(raw_labels, Sequence):
            raise UVMDataValidationError(f"{ctx}.labels must be a list matching boxes.")
        if len(raw_boxes) != len(raw_labels):
            raise UVMDataValidationError(
                f"{ctx} boxes length ({len(raw_boxes)}) != labels length ({len(raw_labels)})."
            )

        rec_fmt = parse_box_format(rec.get("box_format", default_box_fmt))
        rec_coord = parse_coordinate_system(rec.get("coordinate_system", default_coord))

        cleaned_boxes: list[tuple[float, float, float, float]] = []
        for b_idx, box_row in enumerate(raw_boxes):
            if (
                isinstance(box_row, (str, bytes))
                or not isinstance(box_row, Sequence)
                or len(box_row) != 4
            ):
                raise UVMDataValidationError(f"{ctx}.boxes[{b_idx}] must have 4 coordinates.")
            coords = tuple(
                validate_finite_float(val, f"{ctx}.boxes[{b_idx}][{c_idx}]")
                for c_idx, val in enumerate(box_row)
            )
            cleaned_boxes.append((coords[0], coords[1], coords[2], coords[3]))

        cleaned_labels = tuple(
            _resolve_class_index(lbl, vocabulary=vocab, context=f"{ctx}.labels[{l_idx}]")
            for l_idx, lbl in enumerate(raw_labels)
        )
        num_obj = len(cleaned_boxes)
        diff_flags = (
            parse_boolean_flag_sequence(
                rec["is_difficult"], num_objects=num_obj, label=f"{ctx}.is_difficult"
            )
            if "is_difficult" in rec and rec["is_difficult"] is not None
            else (False,) * num_obj
        )
        crowd_flags = (
            parse_boolean_flag_sequence(
                rec["is_crowd"], num_objects=num_obj, label=f"{ctx}.is_crowd"
            )
            if "is_crowd" in rec and rec["is_crowd"] is not None
            else (False,) * num_obj
        )
        validate_detection_flag_mutual_exclusion(diff_flags, crowd_flags, context=ctx)

        if num_obj > 0:
            box_tensor = torch.tensor(cleaned_boxes, dtype=torch.float64)
            # Validate positive extents and canvas bounds upfront whenever recorded_size exists.
            check_coords = (
                rec_coord
                if (recorded_size is not None or rec_coord == CoordinateSystem.NORMALIZED)
                else None
            )
            validate_box_tensor(
                box_tensor,
                box_format=rec_fmt,
                coordinate_system=check_coords,
                image_size=recorded_size if check_coords is not None else None,
                tolerance=config.box_tolerance,
                label=ctx,
            )

        entries.append(
            DatasetIndexEntry(
                sample_index=idx,
                rel_image_path=img_rel,
                file_size_bytes=file_bytes,
                image_id=image_id,
                recorded_size=recorded_size,
                boxes=tuple(cleaned_boxes),
                box_format=rec_fmt.value,
                coordinate_system=rec_coord.value,
                labels=cleaned_labels,
                is_difficult=diff_flags,
                is_crowd=crowd_flags,
                metadata_items=meta_items,
            )
        )

    manifest_digests = {
        manifest_rel: sha256_file(manifest_path),
        split_rel: split_sha,
    }
    fmt_cfg = {
        **config.format_config_payload(),
        "default_box_format": default_box_fmt.value,
        "default_coordinate_system": default_coord.value,
    }
    return vocab, tuple(entries), manifest_digests, fmt_cfg


class UVMNativeClassificationDataset(BaseClassificationVisionDataset):
    """Single-label classification dataset loader for ``uvm_native`` v1 bundles."""

    def __init__(self, config: UVMNativeDatasetConfig) -> None:
        if not isinstance(config, UVMNativeDatasetConfig):
            raise UVMConfigError(
                f"Expected UVMNativeDatasetConfig, got {type(config).__name__}."
            )
        if config.task_type != "classification":
            raise UVMConfigError(
                "UVMNativeClassificationDataset requires task_type='classification'."
            )
        super().__init__(config)
        vocab, entries, manifests, fmt_cfg = _load_native_index(config, self._root_resolved)
        self._finalize_index(
            adapter_name="uvm_native_classification",
            task_type="classification",
            vocabulary=vocab,
            entries=entries,
            manifest_digests=manifests,
            format_config_payload=fmt_cfg,
            box_tolerance=config.box_tolerance,
        )


class UVMNativeDetectionDataset(BaseDetectionVisionDataset):
    """Object-detection dataset loader for ``uvm_native`` v1 bundles."""

    def __init__(self, config: UVMNativeDatasetConfig) -> None:
        if not isinstance(config, UVMNativeDatasetConfig):
            raise UVMConfigError(
                f"Expected UVMNativeDatasetConfig, got {type(config).__name__}."
            )
        if config.task_type != "detection":
            raise UVMConfigError(
                "UVMNativeDetectionDataset requires task_type='detection'."
            )
        super().__init__(config)
        vocab, entries, manifests, fmt_cfg = _load_native_index(config, self._root_resolved)
        self._finalize_index(
            adapter_name="uvm_native_detection",
            task_type="detection",
            vocabulary=vocab,
            entries=entries,
            manifest_digests=manifests,
            format_config_payload=fmt_cfg,
            box_tolerance=config.box_tolerance,
        )


__all__ = [
    "SUPPORTED_NATIVE_FORMAT_VERSIONS",
    "UVM_NATIVE_FORMAT_NAME",
    "UVMNativeClassificationDataset",
    "UVMNativeDatasetConfig",
    "UVMNativeDetectionDataset",
]
