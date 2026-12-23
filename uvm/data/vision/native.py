"""UVM Native Dataset Format v1 for vision tasks.

Purpose:
    Load path-portable, hash-verified UVM Native v1 datasets (``dataset.json`` +
    split JSONL manifests) into ``UVMNativeClassificationDataset``,
    ``UVMNativeDetectionDataset``, ``UVMNativeSegmentationDataset``,
    ``UVMNativeRegressionDataset``, and ``UVMNativeCountingDataset`` implementing
    UVM's Vision dataset adapter protocols.

Format Summary:
    - ``dataset.json``: ``format="uvm_native"``, ``format_version=1``,
      ``task_type``, task metadata (``vocabulary``, ``ignore_index``,
      ``target_names``/``units``, ``unit``), optional ``default_box_format`` /
      ``default_coordinate_system``, and ``splits`` map.
    - ``splits/<split>.jsonl``: per-sample JSON records with relative POSIX
      ``image``, optional ``image_id``, optional ``height``/``width``, and task
      targets (``label``, ``boxes``/``labels``, ``mask``, ``targets``/``valid_mask``,
      or ``count``).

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
    BaseCountingVisionDataset,
    BaseDetectionVisionDataset,
    BaseRegressionVisionDataset,
    BaseSegmentationVisionDataset,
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
    ignore_index: int | None = None
    target_names: tuple[str, ...] | None = None
    units: Mapping[str, str] | None = None
    unit: str = "objects"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.task_type not in {
            "classification",
            "detection",
            "semantic_segmentation",
            "regression",
            "counting",
        }:
            raise UVMConfigError(
                "task_type must be one of 'classification', 'detection', "
                "'semantic_segmentation', 'regression', or 'counting', "
                f"got {self.task_type!r}."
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
        if self.ignore_index is not None:
            if type(self.ignore_index) is not int or self.ignore_index < 0:
                raise UVMConfigError(
                    f"ignore_index must be a non-negative int or None, got {self.ignore_index!r}."
                )
            if (
                self.task_type == "semantic_segmentation"
                and self.vocabulary is not None
                and 0 <= self.ignore_index < self.vocabulary.num_classes
            ):
                raise UVMConfigError(
                    f"ignore_index={self.ignore_index} cannot overlap "
                    f"[0, {self.vocabulary.num_classes})."
                )
        cleaned_target_names: tuple[str, ...] | None = None
        if self.target_names is not None:
            if isinstance(self.target_names, (str, bytes)) or not isinstance(
                self.target_names, Sequence
            ):
                raise UVMConfigError("target_names must be a sequence of non-empty strings.")
            names = [
                validate_non_empty_str(name, f"target_names[{idx}]")
                for idx, name in enumerate(self.target_names)
            ]
            if not names or len(set(names)) != len(names):
                raise UVMConfigError("target_names must be non-empty and unique.")
            cleaned_target_names = tuple(names)
        cleaned_units: dict[str, str] | None = None
        if self.units is not None:
            if not isinstance(self.units, Mapping):
                raise UVMConfigError("units must be a mapping of target name to unit string.")
            cleaned_units = {
                validate_non_empty_str(k, "units key"): validate_non_empty_str(v, "units value")
                for k, v in self.units.items()
            }
            if cleaned_target_names is not None:
                unknown_units = sorted(set(cleaned_units.keys()) - set(cleaned_target_names))
                if unknown_units:
                    raise UVMConfigError(
                        "units contains unknown target names not in target_names: "
                        f"{unknown_units!r}."
                    )
        cleaned_unit = validate_non_empty_str(self.unit, "UVMNativeDatasetConfig.unit")
        object.__setattr__(self, "manifest_filename", manifest)
        object.__setattr__(self, "box_tolerance", tol)
        object.__setattr__(self, "target_names", cleaned_target_names)
        object.__setattr__(self, "units", cleaned_units)
        object.__setattr__(self, "unit", cleaned_unit)

    def portable_config_payload(self) -> dict[str, Any]:
        payload = super().portable_config_payload()
        payload.update(
            {
                "task_type": self.task_type,
                "manifest_filename": self.manifest_filename,
                "box_tolerance": self.box_tolerance,
                "ignore_index": self.ignore_index,
                "target_names": list(self.target_names) if self.target_names is not None else None,
                "units": dict(self.units) if self.units is not None else None,
                "unit": self.unit,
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
            "ignore_index": self.ignore_index,
            "target_names": list(self.target_names) if self.target_names is not None else None,
            "units": dict(self.units) if self.units is not None else None,
            "unit": self.unit,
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
            "ignore_index": self.ignore_index,
            "target_names": self.target_names,
            "units": dict(self.units) if self.units is not None else None,
            "unit": self.unit,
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
        object.__setattr__(self, "ignore_index", state.get("ignore_index"))
        object.__setattr__(self, "target_names", state.get("target_names"))
        object.__setattr__(self, "units", state.get("units"))
        object.__setattr__(self, "unit", state.get("unit", "objects"))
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


def _validate_record_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
) -> float:
    try:
        return validate_finite_float(
            value, name, min_value=min_value, strictly_greater=False
        )
    except UVMConfigError as exc:
        raise UVMDataValidationError(str(exc)) from exc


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


@dataclass(frozen=True)
class _NativeIndexResult:
    vocabulary: ClassVocabulary | None
    entries: tuple[DatasetIndexEntry, ...]
    manifest_digests: dict[str, str]
    format_config_payload: dict[str, Any]
    ignore_index: int
    target_names: tuple[str, ...]
    units: dict[str, str]
    count_unit: str


def _load_native_index(
    config: UVMNativeDatasetConfig,
    root_resolved: Any,
) -> _NativeIndexResult:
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
        "ignore_index",
        "target_names",
        "units",
        "unit",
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

    vocab: ClassVocabulary | None = None
    if config.task_type in {"classification", "detection", "semantic_segmentation"}:
        if "vocabulary" not in payload:
            raise UVMDataValidationError("Native dataset.json missing required 'vocabulary'.")
        vocab = ClassVocabulary.from_dict(payload["vocabulary"])
        if config.vocabulary is not None and config.vocabulary != vocab:
            raise UVMConfigError(
                "Explicit config.vocabulary conflicts with native dataset.json ClassVocabulary."
            )
    else:
        if "vocabulary" in payload and payload["vocabulary"] is not None:
            vocab = ClassVocabulary.from_dict(payload["vocabulary"])
        if config.vocabulary is not None:
            if vocab is None:
                raise UVMConfigError(
                    "Explicit config.vocabulary conflicts with native dataset.json "
                    "without vocabulary."
                )
            if config.vocabulary != vocab:
                raise UVMConfigError(
                    "Explicit config.vocabulary conflicts with native dataset.json ClassVocabulary."
                )

    ignore_index = config.ignore_index if config.ignore_index is not None else 255
    if config.task_type == "semantic_segmentation":
        assert vocab is not None
        if "ignore_index" in payload and payload["ignore_index"] is not None:
            manifest_ignore = payload["ignore_index"]
            if type(manifest_ignore) is not int or manifest_ignore < 0:
                raise UVMDataValidationError(
                    "dataset.json ignore_index must be a non-negative int, "
                    f"got {manifest_ignore!r}."
                )
            if config.ignore_index is not None and config.ignore_index != manifest_ignore:
                raise UVMConfigError(
                    f"Explicit config.ignore_index={config.ignore_index} conflicts with "
                    f"dataset.json ignore_index={manifest_ignore}."
                )
            ignore_index = manifest_ignore
        if 0 <= ignore_index < vocab.num_classes:
            raise UVMDataValidationError(
                f"ignore_index={ignore_index} cannot overlap [0, {vocab.num_classes})."
            )

    target_names: tuple[str, ...] = ()
    units: dict[str, str] = {}
    if config.task_type == "regression":
        raw_target_names = payload.get("target_names")
        if (
            isinstance(raw_target_names, (str, bytes))
            or not isinstance(raw_target_names, Sequence)
            or not raw_target_names
        ):
            raise UVMDataValidationError(
                "Regression dataset.json requires non-empty 'target_names' list."
            )
        cleaned_names = [
            validate_non_empty_str(name, f"dataset.json target_names[{idx}]")
            for idx, name in enumerate(raw_target_names)
        ]
        if len(set(cleaned_names)) != len(cleaned_names):
            raise UVMDataValidationError("dataset.json target_names must be unique.")
        target_names = tuple(cleaned_names)
        if config.target_names is not None and config.target_names != target_names:
            raise UVMConfigError(
                "Explicit config.target_names conflicts with native dataset.json target_names."
            )
        raw_units = payload.get("units")
        if raw_units is not None:
            if not isinstance(raw_units, Mapping):
                raise UVMDataValidationError("dataset.json 'units' must be a mapping.")
            units = {
                validate_non_empty_str(k, "dataset.json units key"): validate_non_empty_str(
                    v, "dataset.json units value"
                )
                for k, v in raw_units.items()
            }
            unknown_units = sorted(set(units.keys()) - set(target_names))
            if unknown_units:
                raise UVMDataValidationError(
                    "dataset.json units contains unknown target names not in target_names: "
                    f"{unknown_units!r}."
                )
        if config.units is not None and dict(config.units) != units:
            raise UVMConfigError(
                "Explicit config.units conflicts with native dataset.json units."
            )

    count_unit = config.unit
    if config.task_type == "counting" and "unit" in payload and payload["unit"] is not None:
        manifest_unit = validate_non_empty_str(payload["unit"], "dataset.json unit")
        if config.unit != "objects" and config.unit != manifest_unit:
            raise UVMConfigError(
                f"config.unit={config.unit!r} conflicts with "
                f"dataset.json unit={manifest_unit!r}."
            )
        count_unit = manifest_unit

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
    allowed_seg_keys = {"image", "mask", "image_id", "height", "width", "metadata"}
    allowed_reg_keys = {"image", "targets", "valid_mask", "image_id", "height", "width", "metadata"}
    allowed_cnt_keys = {"image", "count", "image_id", "height", "width", "metadata"}
    allowed_by_task = {
        "classification": allowed_cls_keys,
        "detection": allowed_det_keys,
        "semantic_segmentation": allowed_seg_keys,
        "regression": allowed_reg_keys,
        "counting": allowed_cnt_keys,
    }

    for idx, rec in enumerate(raw_records):
        ctx = f"{split_rel} record {idx}"
        allowed_rec = allowed_by_task[config.task_type]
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
            assert vocab is not None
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

        if config.task_type == "semantic_segmentation":
            if "mask" not in rec:
                raise UVMDataValidationError(f"{ctx} missing required 'mask'.")
            _, mask_rel = resolve_safe_path(
                root_resolved, rec["mask"], must_exist=True, label=f"{ctx}.mask"
            )
            entries.append(
                DatasetIndexEntry(
                    sample_index=idx,
                    rel_image_path=img_rel,
                    file_size_bytes=file_bytes,
                    image_id=image_id,
                    recorded_size=recorded_size,
                    rel_mask_path=mask_rel,
                    metadata_items=meta_items,
                )
            )
            continue

        if config.task_type == "regression":
            if "targets" not in rec:
                raise UVMDataValidationError(f"{ctx} missing required 'targets'.")
            raw_targets = rec["targets"]
            if isinstance(raw_targets, (str, bytes)) or not isinstance(raw_targets, Sequence):
                raise UVMDataValidationError(f"{ctx}.targets must be a sequence of numbers.")
            if len(raw_targets) != len(target_names):
                raise UVMDataValidationError(
                    f"{ctx}.targets length ({len(raw_targets)}) != "
                    f"len(target_names) ({len(target_names)})."
                )
            has_valid_mask = "valid_mask" in rec and rec["valid_mask"] is not None
            if has_valid_mask:
                raw_vm = rec["valid_mask"]
                if isinstance(raw_vm, (str, bytes)) or not isinstance(raw_vm, Sequence):
                    raise UVMDataValidationError(f"{ctx}.valid_mask must be a sequence of bools.")
                if len(raw_vm) != len(raw_targets):
                    raise UVMDataValidationError(
                        f"{ctx}.valid_mask length ({len(raw_vm)}) != "
                        f"targets length ({len(raw_targets)})."
                    )
                cleaned_mask_list: list[bool] = []
                for m_idx, flag in enumerate(raw_vm):
                    if type(flag) is not bool:
                        raise UVMDataValidationError(
                            f"{ctx}.valid_mask[{m_idx}] must be strict bool, got {flag!r}."
                        )
                    cleaned_mask_list.append(flag)
                cleaned_mask = tuple(cleaned_mask_list)
            else:
                cleaned_mask = (True,) * len(raw_targets)

            cleaned_targets_list: list[float] = []
            for t_idx, val in enumerate(raw_targets):
                if cleaned_mask[t_idx]:
                    if isinstance(val, bool):
                        raise UVMDataValidationError(
                            f"{ctx}.targets[{t_idx}] must be finite number, got bool."
                        )
                    cleaned_targets_list.append(
                        _validate_record_float(val, f"{ctx}.targets[{t_idx}]")
                    )
                else:
                    if val is None:
                        cleaned_targets_list.append(0.0)
                    elif isinstance(val, bool):
                        raise UVMDataValidationError(
                            f"{ctx}.targets[{t_idx}] cannot be bool even when masked out."
                        )
                    elif isinstance(val, (int, float)):
                        cleaned_targets_list.append(
                            float(val) if torch.isfinite(torch.tensor(float(val))).item() else 0.0
                        )
                    else:
                        raise UVMDataValidationError(
                            f"{ctx}.targets[{t_idx}] masked value must be null or number, "
                            f"got {type(val).__name__}."
                        )

            entries.append(
                DatasetIndexEntry(
                    sample_index=idx,
                    rel_image_path=img_rel,
                    file_size_bytes=file_bytes,
                    image_id=image_id,
                    recorded_size=recorded_size,
                    regression_targets=tuple(cleaned_targets_list),
                    regression_valid_mask=cleaned_mask,
                    metadata_items=meta_items,
                )
            )
            continue

        if config.task_type == "counting":
            if "count" not in rec:
                raise UVMDataValidationError(f"{ctx} missing required 'count'.")
            raw_count = rec["count"]
            if isinstance(raw_count, bool):
                raise UVMDataValidationError(f"{ctx}.count must be non-boolean number, got bool.")
            cleaned_count = _validate_record_float(
                raw_count, f"{ctx}.count", min_value=0.0
            )
            entries.append(
                DatasetIndexEntry(
                    sample_index=idx,
                    rel_image_path=img_rel,
                    file_size_bytes=file_bytes,
                    image_id=image_id,
                    recorded_size=recorded_size,
                    count=cleaned_count,
                    metadata_items=meta_items,
                )
            )
            continue

        assert vocab is not None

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
        "ignore_index": ignore_index,
        "target_names": list(target_names),
        "units": units,
        "count_unit": count_unit,
    }
    return _NativeIndexResult(
        vocabulary=vocab,
        entries=tuple(entries),
        manifest_digests=manifest_digests,
        format_config_payload=fmt_cfg,
        ignore_index=ignore_index,
        target_names=target_names,
        units=units,
        count_unit=count_unit,
    )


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
        res = _load_native_index(config, self._root_resolved)
        self._finalize_index(
            adapter_name="uvm_native_classification",
            task_type="classification",
            vocabulary=res.vocabulary,
            entries=res.entries,
            manifest_digests=res.manifest_digests,
            format_config_payload=res.format_config_payload,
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
        res = _load_native_index(config, self._root_resolved)
        self._finalize_index(
            adapter_name="uvm_native_detection",
            task_type="detection",
            vocabulary=res.vocabulary,
            entries=res.entries,
            manifest_digests=res.manifest_digests,
            format_config_payload=res.format_config_payload,
            box_tolerance=config.box_tolerance,
        )


class UVMNativeSegmentationDataset(BaseSegmentationVisionDataset):
    """Semantic segmentation dataset loader for ``uvm_native`` v1 bundles."""

    def __init__(self, config: UVMNativeDatasetConfig) -> None:
        if not isinstance(config, UVMNativeDatasetConfig):
            raise UVMConfigError(
                f"Expected UVMNativeDatasetConfig, got {type(config).__name__}."
            )
        if config.task_type != "semantic_segmentation":
            raise UVMConfigError(
                "UVMNativeSegmentationDataset requires task_type='semantic_segmentation'."
            )
        super().__init__(config)
        res = _load_native_index(config, self._root_resolved)
        self._finalize_index(
            adapter_name="uvm_native_segmentation",
            task_type="semantic_segmentation",
            vocabulary=res.vocabulary,
            entries=res.entries,
            manifest_digests=res.manifest_digests,
            format_config_payload=res.format_config_payload,
            ignore_index=res.ignore_index,
        )


class UVMNativeRegressionDataset(BaseRegressionVisionDataset):
    """Continuous image-level regression dataset loader for ``uvm_native`` v1 bundles."""

    def __init__(self, config: UVMNativeDatasetConfig) -> None:
        if not isinstance(config, UVMNativeDatasetConfig):
            raise UVMConfigError(
                f"Expected UVMNativeDatasetConfig, got {type(config).__name__}."
            )
        if config.task_type != "regression":
            raise UVMConfigError(
                "UVMNativeRegressionDataset requires task_type='regression'."
            )
        super().__init__(config)
        res = _load_native_index(config, self._root_resolved)
        self._finalize_index(
            adapter_name="uvm_native_regression",
            task_type="regression",
            vocabulary=res.vocabulary,
            entries=res.entries,
            manifest_digests=res.manifest_digests,
            format_config_payload=res.format_config_payload,
            target_names=res.target_names,
            units=res.units,
        )


class UVMNativeCountingDataset(BaseCountingVisionDataset):
    """Direct object-counting dataset loader for ``uvm_native`` v1 bundles."""

    def __init__(self, config: UVMNativeDatasetConfig) -> None:
        if not isinstance(config, UVMNativeDatasetConfig):
            raise UVMConfigError(
                f"Expected UVMNativeDatasetConfig, got {type(config).__name__}."
            )
        if config.task_type != "counting":
            raise UVMConfigError(
                "UVMNativeCountingDataset requires task_type='counting'."
            )
        super().__init__(config)
        res = _load_native_index(config, self._root_resolved)
        self._finalize_index(
            adapter_name="uvm_native_counting",
            task_type="counting",
            vocabulary=res.vocabulary,
            entries=res.entries,
            manifest_digests=res.manifest_digests,
            format_config_payload=res.format_config_payload,
            count_unit=res.count_unit,
        )


__all__ = [
    "SUPPORTED_NATIVE_FORMAT_VERSIONS",
    "UVM_NATIVE_FORMAT_NAME",
    "UVMNativeClassificationDataset",
    "UVMNativeCountingDataset",
    "UVMNativeDatasetConfig",
    "UVMNativeDetectionDataset",
    "UVMNativeRegressionDataset",
    "UVMNativeSegmentationDataset",
]
