"""Core configuration, index, reproducibility hash, and base dataset contracts.

Purpose:
    Define portable, deterministic, picklable dataset contracts for
    ``uvm.data.vision`` reusing ``VisionInputSpec``, ``ClassVocabulary``,
    ``DatasetReference``, and the existing adapter protocols in
    ``uvm.vision.adapters``.

Dependencies:
    ``collections.abc``, ``dataclasses``, ``pathlib``, ``typing``, ``torch``,
    ``uvm.core.*``, ``uvm.vision.*``, ``uvm.data.vision.{io,transforms,validation}``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.schema import (
    ClassVocabulary,
    canonical_json_sha256,
    unfreeze_to_json,
    validate_finite_float,
    validate_non_empty_str,
)
from uvm.core.specs import DatasetReference
from uvm.data.vision.io import (
    AlphaHandling,
    decode_image_file,
    inspect_image_header,
    sha256_file,
)
from uvm.data.vision.transforms import (
    EXIFAnnotationSpace,
    InterpolationMode,
    LetterboxAlignment,
    ResizeMode,
    apply_sample_pipeline,
)
from uvm.data.vision.validation import (
    VALID_VALIDATION_LEVELS,
    DatasetValidationLevel,
    DatasetValidationReport,
    attach_detection_flags_metadata,
)
from uvm.vision.adapters import (
    AdaptedClassificationSample,
    AdaptedDetectionSample,
    validate_classification_adapter_sample,
    validate_detection_adapter_sample,
)
from uvm.vision.core import (
    DTYPE_BY_NAME,
    SUPPORTED_FLOAT_DTYPES,
    UNNORMALIZED_FLOAT_BOUNDS,
    BoxFormat,
    CoordinateSystem,
    PixelRangePolicy,
    VisionInputSpec,
    validate_image_size,
)

DatasetHashMode = Literal["metadata", "sha256"]
VisionTaskKind = Literal["classification", "detection"]


def _validate_pad_value_for_spec(pad_value: Any, input_spec: VisionInputSpec) -> float:
    fval = validate_finite_float(pad_value, "VisionImagePreprocessingConfig.pad_value")
    if input_spec.range_policy == PixelRangePolicy.UINT8_0_255:
        if fval < 0.0 or fval > 255.0:
            raise UVMConfigError(
                f"pad_value={fval} out of uint8_0_255 bounds [0, 255]."
            )
        return float(int(round(fval)))
    if input_spec.range_policy == PixelRangePolicy.NORMALIZED_FLOAT:
        assert input_spec.normalization is not None
        low, high = UNNORMALIZED_FLOAT_BOUNDS[input_spec.normalization.source_range]
    else:
        low, high = UNNORMALIZED_FLOAT_BOUNDS[input_spec.range_policy]
    if fval < low or fval > high:
        raise UVMConfigError(
            f"pad_value={fval} violates source bounds [{low}, {high}] for "
            f"range_policy={input_spec.range_policy.value!r}."
        )
    return fval


@dataclass(frozen=True)
class VisionImagePreprocessingConfig:
    """Immutable sample orientation, decoding, resizing, and VisionInputSpec config."""

    input_spec: VisionInputSpec
    apply_exif_transpose: bool = True
    exif_annotation_space: EXIFAnnotationSpace = "raw_pixels"
    alpha_handling: AlphaHandling = "strip"
    resize_mode: ResizeMode = "none"
    target_size: tuple[int, int] | None = None
    letterbox_alignment: LetterboxAlignment = "center"
    interpolation: InterpolationMode = "bilinear"
    pad_value: float = 0.0
    float_dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        if not isinstance(self.input_spec, VisionInputSpec):
            raise UVMConfigError(
                "VisionImagePreprocessingConfig.input_spec must be VisionInputSpec, "
                f"got {type(self.input_spec).__name__}."
            )
        if not isinstance(self.apply_exif_transpose, bool):
            raise UVMConfigError("apply_exif_transpose must be a bool.")
        if self.exif_annotation_space not in {"raw_pixels", "display_oriented"}:
            raise UVMConfigError(
                f"Unsupported exif_annotation_space {self.exif_annotation_space!r}; "
                "expected 'raw_pixels' or 'display_oriented'."
            )
        if not self.apply_exif_transpose and self.exif_annotation_space != "raw_pixels":
            raise UVMConfigError(
                "exif_annotation_space='display_oriented' requires apply_exif_transpose=True."
            )
        if self.alpha_handling not in {"strip", "reject"}:
            raise UVMConfigError(
                f"Unsupported alpha_handling {self.alpha_handling!r}; expected 'strip' or 'reject'."
            )
        if self.resize_mode not in {"none", "direct", "letterbox"}:
            raise UVMConfigError(
                f"Unsupported resize_mode {self.resize_mode!r}; "
                "expected 'none', 'direct', or 'letterbox'."
            )
        if self.letterbox_alignment not in {"center", "top_left"}:
            raise UVMConfigError(
                f"Unsupported letterbox_alignment {self.letterbox_alignment!r}; "
                "expected 'center' or 'top_left'."
            )
        if self.interpolation not in {"nearest", "bilinear", "bicubic"}:
            raise UVMConfigError(
                f"Unsupported interpolation {self.interpolation!r}; "
                "expected 'nearest', 'bilinear', or 'bicubic'."
            )

        cleaned_target: tuple[int, int] | None = None
        if self.resize_mode == "none":
            if self.target_size is not None:
                raise UVMConfigError(
                    "target_size must be None when resize_mode='none'."
                )
        else:
            if self.target_size is None:
                raise UVMConfigError(
                    f"target_size is required when resize_mode={self.resize_mode!r}."
                )
            cleaned_target = validate_image_size(self.target_size)
            exp_h = self.input_spec.expected_height
            exp_w = self.input_spec.expected_width
            div = self.input_spec.size_divisibility
            if exp_h is not None and cleaned_target[0] != exp_h:
                raise UVMConfigError(
                    f"target_size[0]={cleaned_target[0]} mismatches "
                    f"input_spec.expected_height={exp_h}."
                )
            if exp_w is not None and cleaned_target[1] != exp_w:
                raise UVMConfigError(
                    f"target_size[1]={cleaned_target[1]} mismatches "
                    f"input_spec.expected_width={exp_w}."
                )
            if div is not None and (cleaned_target[0] % div != 0 or cleaned_target[1] % div != 0):
                raise UVMConfigError(
                    f"target_size={cleaned_target} must be divisible by size_divisibility={div}."
                )

        if (
            not isinstance(self.float_dtype, torch.dtype)
            or self.float_dtype not in SUPPORTED_FLOAT_DTYPES
        ):
            raise UVMConfigError(
                f"float_dtype must be in {SUPPORTED_FLOAT_DTYPES}, got {self.float_dtype!r}."
            )
        cleaned_pad = _validate_pad_value_for_spec(self.pad_value, self.input_spec)

        object.__setattr__(self, "target_size", cleaned_target)
        object.__setattr__(self, "pad_value", cleaned_pad)

    def to_dict(self) -> dict[str, Any]:
        """Serialize preprocessing configuration to deterministic JSON primitives."""
        return {
            "input_spec": self.input_spec.to_dict(),
            "apply_exif_transpose": self.apply_exif_transpose,
            "exif_annotation_space": self.exif_annotation_space,
            "alpha_handling": self.alpha_handling,
            "resize_mode": self.resize_mode,
            "target_size": list(self.target_size) if self.target_size is not None else None,
            "letterbox_alignment": self.letterbox_alignment,
            "interpolation": self.interpolation,
            "pad_value": self.pad_value,
            "float_dtype": str(self.float_dtype),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> VisionImagePreprocessingConfig:
        """Deserialize and validate a ``VisionImagePreprocessingConfig`` dictionary."""
        if not isinstance(payload, Mapping):
            raise UVMConfigError(
                "VisionImagePreprocessingConfig payload must be a Mapping, "
                f"got {type(payload).__name__}."
            )
        allowed = {
            "input_spec",
            "apply_exif_transpose",
            "exif_annotation_space",
            "alpha_handling",
            "resize_mode",
            "target_size",
            "letterbox_alignment",
            "interpolation",
            "pad_value",
            "float_dtype",
        }
        unknown = sorted(set(payload.keys()) - allowed)
        if unknown:
            raise UVMConfigError(
                f"Unknown keys in VisionImagePreprocessingConfig payload: {unknown!r}."
            )
        if "input_spec" not in payload:
            raise UVMConfigError("VisionImagePreprocessingConfig payload requires 'input_spec'.")
        raw_spec = payload["input_spec"]
        spec = (
            raw_spec
            if isinstance(raw_spec, VisionInputSpec)
            else VisionInputSpec.from_dict(raw_spec)
        )
        raw_target = payload.get("target_size")
        if raw_target is not None:
            if isinstance(raw_target, (str, bytes)) or not isinstance(raw_target, (tuple, list)):
                raise UVMConfigError("target_size must be a 2-element tuple/list or None.")
            raw_target = tuple(raw_target)
        raw_dtype = payload.get("float_dtype", "torch.float32")
        if isinstance(raw_dtype, torch.dtype):
            dtype_val = raw_dtype
        elif isinstance(raw_dtype, str) and raw_dtype in DTYPE_BY_NAME:
            dtype_val = DTYPE_BY_NAME[raw_dtype]
        else:
            raise UVMConfigError(f"Unsupported serialized float_dtype {raw_dtype!r}.")
        return cls(
            input_spec=spec,
            apply_exif_transpose=payload.get("apply_exif_transpose", True),
            exif_annotation_space=payload.get("exif_annotation_space", "raw_pixels"),
            alpha_handling=payload.get("alpha_handling", "strip"),
            resize_mode=payload.get("resize_mode", "none"),
            target_size=raw_target,
            letterbox_alignment=payload.get("letterbox_alignment", "center"),
            interpolation=payload.get("interpolation", "bilinear"),
            pad_value=payload.get("pad_value", 0.0),
            float_dtype=dtype_val,
        )

    def compute_hash(self) -> str:
        """Compute canonical SHA-256 digest over preprocessing semantics."""
        return canonical_json_sha256(self.to_dict(), label="VisionImagePreprocessingConfig")


@dataclass(frozen=True)
class VisionDatasetConfig:
    """Base configuration shared by UVM Vision dataset adapters."""

    root: Path
    dataset_name: str
    preprocessing: VisionImagePreprocessingConfig
    split: str = "train"
    version: str = "1"
    hash_mode: DatasetHashMode = "metadata"
    verify_images_on_init: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.root, (str, Path)):
            raise UVMConfigError(
                f"VisionDatasetConfig.root must be str or Path, got {type(self.root).__name__}."
            )
        if isinstance(self.root, str) and not self.root.strip():
            raise UVMConfigError("VisionDatasetConfig.root cannot be an empty string.")
        root_path = Path(self.root)
        # Validate dataset_name, split, version portability via DatasetReference rules.
        DatasetReference(
            dataset_name=self.dataset_name,
            split=self.split,
            version=self.version,
        )
        cleaned_name = validate_non_empty_str(self.dataset_name, "dataset_name")
        cleaned_split = validate_non_empty_str(self.split, "split")
        cleaned_ver = validate_non_empty_str(self.version, "version")
        if not isinstance(self.preprocessing, VisionImagePreprocessingConfig):
            raise UVMConfigError(
                "preprocessing must be VisionImagePreprocessingConfig, "
                f"got {type(self.preprocessing).__name__}."
            )
        if self.hash_mode not in {"metadata", "sha256"}:
            raise UVMConfigError(
                f"hash_mode must be 'metadata' or 'sha256', got {self.hash_mode!r}."
            )
        if not isinstance(self.verify_images_on_init, bool):
            raise UVMConfigError("verify_images_on_init must be a bool.")

        object.__setattr__(self, "root", root_path)
        object.__setattr__(self, "dataset_name", cleaned_name)
        object.__setattr__(self, "split", cleaned_split)
        object.__setattr__(self, "version", cleaned_ver)

    def portable_config_payload(self) -> dict[str, Any]:
        """Return machine-path-free dictionary of sample-affecting dataset settings."""
        return {
            "dataset_name": self.dataset_name,
            "split": self.split,
            "version": self.version,
            "preprocessing": self.preprocessing.to_dict(),
        }

    def to_dict(self, *, include_local_paths: bool = False) -> dict[str, Any]:
        """Serialize config, excluding local filesystem paths by default."""
        payload = self.portable_config_payload()
        payload["hash_mode"] = self.hash_mode
        payload["verify_images_on_init"] = self.verify_images_on_init
        if include_local_paths:
            payload["root"] = str(self.root)
        return payload


@dataclass(frozen=True, slots=True)
class DatasetIndexEntry:
    """Picklable, immutable index record describing one sample inside a dataset split."""

    sample_index: int
    rel_image_path: str
    file_size_bytes: int
    image_id: str | int | None
    recorded_size: tuple[int, int] | None = None
    label: int | None = None
    boxes: tuple[tuple[float, float, float, float], ...] | None = None
    box_format: str | None = None
    coordinate_system: str | None = None
    labels: tuple[int, ...] | None = None
    is_difficult: tuple[bool, ...] | None = None
    is_crowd: tuple[bool, ...] | None = None
    metadata_items: tuple[tuple[str, Any], ...] = ()

    @property
    def metadata_dict(self) -> dict[str, Any]:
        return dict(self.metadata_items)


@dataclass(frozen=True)
class _WorkerPayload:
    """Internal picklable representation transferred across DataLoader workers."""

    tensor: torch.Tensor
    spec_dict: dict[str, Any]
    sample_metadata: dict[str, Any]
    task_type: VisionTaskKind
    valid_region: tuple[int, int, int, int]
    label: int | None = None
    annotation_dict: dict[str, Any] | None = None


class BaseVisionDataset:
    """Picklable lazy-loading base dataset shared by UVM Vision format adapters."""

    def __init__(self, config: VisionDatasetConfig) -> None:
        if not isinstance(config, VisionDatasetConfig):
            raise UVMConfigError(
                f"config must be VisionDatasetConfig, got {type(config).__name__}."
            )
        self._config = config
        self._root_resolved = config.root.resolve()
        if not self._root_resolved.is_dir():
            raise UVMDataValidationError(
                f"Dataset root directory does not exist: {str(self._root_resolved)!r}."
            )
        self._adapter_name: str = ""
        self._task_type: VisionTaskKind = "classification"
        self._vocab_dict: dict[str, Any] = {}
        self._entries: tuple[DatasetIndexEntry, ...] = ()
        self._content_hash: str = ""
        self._config_hash: str = ""
        self._last_valid_regions: dict[int, tuple[int, int, int, int]] = {}

    def _finalize_index(
        self,
        *,
        adapter_name: str,
        task_type: VisionTaskKind,
        vocabulary: ClassVocabulary,
        entries: tuple[DatasetIndexEntry, ...],
        manifest_digests: Mapping[str, str],
        format_config_payload: Mapping[str, Any],
        box_tolerance: float = 0.0,
    ) -> None:
        if not entries:
            raise UVMDataValidationError(
                f"Dataset {self._config.dataset_name!r} split={self._config.split!r} is empty."
            )
        if not isinstance(vocabulary, ClassVocabulary):
            raise UVMConfigError(
                f"vocabulary must be ClassVocabulary, got {type(vocabulary).__name__}."
            )
        self._adapter_name = validate_non_empty_str(adapter_name, "adapter_name")
        self._task_type = task_type
        # Store serialized vocabulary dict so instance stays pickle-safe in Python 3.11.
        self._vocab_dict = vocabulary.to_dict()
        self._entries = entries
        self._box_tolerance = float(box_tolerance)
        self._manifest_digests = dict(manifest_digests)
        self._format_config_payload = unfreeze_to_json(
            format_config_payload, "format_config_payload"
        )
        self._content_hash = self._compute_content_hash()
        self._config_hash = canonical_json_sha256(
            {
                "adapter_name": self._adapter_name,
                "task_type": self._task_type,
                "dataset": self._config.portable_config_payload(),
                "vocabulary": self._vocab_dict,
                "format_config": self._format_config_payload,
            },
            label="VisionDatasetConfigHash",
        )
        if self._config.verify_images_on_init:
            self.validate(level="header")

    def _compute_content_hash(self) -> str:
        hash_mode = self._config.hash_mode
        image_records: list[dict[str, Any]] = []
        for entry in sorted(self._entries, key=lambda item: item.rel_image_path):
            rec: dict[str, Any] = {
                "path": entry.rel_image_path,
                "size_bytes": entry.file_size_bytes,
            }
            if hash_mode == "sha256":
                full_img_path = self._root_resolved.joinpath(*entry.rel_image_path.split("/"))
                rec["sha256"] = sha256_file(full_img_path)
            image_records.append(rec)
        payload = {
            "adapter_name": self._adapter_name,
            "task_type": self._task_type,
            "dataset_name": self._config.dataset_name,
            "split": self._config.split,
            "version": self._config.version,
            "hash_mode": hash_mode,
            "manifests": {k: self._manifest_digests[k] for k in sorted(self._manifest_digests)},
            "images": image_records,
        }
        return canonical_json_sha256(payload, label="VisionDatasetContentHash")

    def __getstate__(self) -> dict[str, Any]:
        return {
            "config": self._config,
            "root_resolved": self._root_resolved,
            "adapter_name": self._adapter_name,
            "task_type": self._task_type,
            "vocab_dict": self._vocab_dict,
            "entries": self._entries,
            "box_tolerance": self._box_tolerance,
            "manifest_digests": self._manifest_digests,
            "format_config_payload": self._format_config_payload,
            "content_hash": self._content_hash,
            "config_hash": self._config_hash,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._config = state["config"]
        self._root_resolved = state["root_resolved"]
        self._adapter_name = state["adapter_name"]
        self._task_type = state["task_type"]
        self._vocab_dict = state["vocab_dict"]
        self._entries = state["entries"]
        self._box_tolerance = state["box_tolerance"]
        self._manifest_digests = state["manifest_digests"]
        self._format_config_payload = state["format_config_payload"]
        self._content_hash = state["content_hash"]
        self._config_hash = state["config_hash"]
        self._last_valid_regions = {}

    @property
    def adapter_name(self) -> str:
        return self._adapter_name

    @property
    def dataset_name(self) -> str:
        return self._config.dataset_name

    @property
    def split(self) -> str:
        return self._config.split

    @property
    def config(self) -> VisionDatasetConfig:
        return self._config

    @property
    def input_spec(self) -> VisionInputSpec:
        return self._config.preprocessing.input_spec

    @property
    def vocabulary(self) -> ClassVocabulary:
        return ClassVocabulary.from_dict(self._vocab_dict)

    @property
    def content_hash(self) -> str:
        return self._content_hash

    @property
    def config_hash(self) -> str:
        return self._config_hash

    def __len__(self) -> int:
        return len(self._entries)

    def _normalize_index(self, index: Any) -> int:
        if isinstance(index, bool) or not isinstance(index, int):
            raise UVMConfigError(f"Dataset index must be an int, got {index!r}.")
        n = len(self._entries)
        norm = index + n if index < 0 else index
        if norm < 0 or norm >= n:
            raise IndexError(f"Dataset index {index} out of range for dataset size {n}.")
        return norm

    def to_dataset_reference(self) -> DatasetReference:
        """Build a machine-path-free ``DatasetReference`` carrying both dataset hashes."""
        return DatasetReference(
            dataset_name=self._config.dataset_name,
            split=self._config.split,
            version=self._config.version,
            num_samples=len(self._entries),
            content_hash=self._content_hash,
            metadata={
                "adapter_name": self._adapter_name,
                "task_type": self._task_type,
                "hash_mode": self._config.hash_mode,
                "config_hash": self._config_hash,
                "vocabulary_hash": str(self._vocab_dict["vocabulary_hash"]),
            },
        )

    def _load_decoded(self, entry: DatasetIndexEntry) -> Any:
        preproc = self._config.preprocessing
        img_path = self._root_resolved.joinpath(*entry.rel_image_path.split("/"))
        decoded = decode_image_file(
            img_path,
            channel_semantics=preproc.input_spec.channel_semantics,
            apply_exif_transpose=preproc.apply_exif_transpose,
            alpha_handling=preproc.alpha_handling,
        )
        return decoded

    def _load_classification_sample_with_region(
        self, index: int
    ) -> tuple[AdaptedClassificationSample, tuple[int, int, int, int]]:
        norm_idx = self._normalize_index(index)
        entry = self._entries[norm_idx]
        if entry.label is None:
            raise UVMDataValidationError(
                f"Entry {norm_idx} in classification dataset has missing label."
            )
        decoded = self._load_decoded(entry)
        preproc = self._config.preprocessing
        sample_meta: dict[str, Any] = dict(entry.metadata_items)
        if entry.image_id is not None:
            sample_meta["image_id"] = entry.image_id
        sample_meta["sample_index"] = norm_idx
        sample_meta["exif_orientation"] = decoded.exif_orientation
        vision_img, _, valid_region = apply_sample_pipeline(
            decoded,
            input_spec=preproc.input_spec,
            apply_exif_transpose=preproc.apply_exif_transpose,
            exif_annotation_space=preproc.exif_annotation_space,
            resize_mode=preproc.resize_mode,
            target_size=preproc.target_size,
            letterbox_alignment=preproc.letterbox_alignment,
            interpolation=preproc.interpolation,
            pad_value=preproc.pad_value,
            float_dtype=preproc.float_dtype,
            sample_metadata=sample_meta,
            recorded_size=entry.recorded_size,
        )
        final_meta = dict(vision_img.metadata)
        final_meta["valid_region"] = list(valid_region)
        from uvm.vision.inputs import VisionImage

        vision_img = VisionImage(
            tensor=vision_img.tensor,
            channel_semantics=vision_img.channel_semantics,
            range_policy=vision_img.range_policy,
            layout=vision_img.layout,
            normalization=vision_img.normalization,
            metadata=final_meta,
        )
        sample = AdaptedClassificationSample(image=vision_img, label=entry.label)
        validate_classification_adapter_sample(
            sample, input_spec=self.input_spec, vocabulary=self.vocabulary
        )
        return sample, valid_region

    def _load_detection_sample_with_region(
        self, index: int
    ) -> tuple[AdaptedDetectionSample, tuple[int, int, int, int]]:
        norm_idx = self._normalize_index(index)
        entry = self._entries[norm_idx]
        if (
            entry.boxes is None
            or entry.labels is None
            or entry.box_format is None
            or entry.coordinate_system is None
        ):
            raise UVMDataValidationError(
                f"Entry {norm_idx} in detection dataset is missing bounding-box payload."
            )
        decoded = self._load_decoded(entry)
        preproc = self._config.preprocessing
        vocab = self.vocabulary
        num_obj = len(entry.boxes)
        boxes_t = (
            torch.zeros((0, 4), dtype=preproc.float_dtype)
            if num_obj == 0
            else torch.tensor(entry.boxes, dtype=preproc.float_dtype)
        )
        labels_t = torch.tensor(entry.labels, dtype=torch.int64)
        ann_meta = attach_detection_flags_metadata(
            entry.metadata_dict,
            num_objects=num_obj,
            is_difficult=entry.is_difficult,
            is_crowd=entry.is_crowd,
        )
        sample_meta: dict[str, Any] = {
            "sample_index": norm_idx,
            "exif_orientation": decoded.exif_orientation,
        }
        if entry.image_id is not None:
            sample_meta["image_id"] = entry.image_id

        vision_img, annotation, valid_region = apply_sample_pipeline(
            decoded,
            input_spec=preproc.input_spec,
            apply_exif_transpose=preproc.apply_exif_transpose,
            exif_annotation_space=preproc.exif_annotation_space,
            resize_mode=preproc.resize_mode,
            target_size=preproc.target_size,
            letterbox_alignment=preproc.letterbox_alignment,
            interpolation=preproc.interpolation,
            pad_value=preproc.pad_value,
            float_dtype=preproc.float_dtype,
            sample_metadata=sample_meta,
            recorded_size=entry.recorded_size,
            raw_boxes=boxes_t,
            raw_labels=labels_t,
            box_format=BoxFormat(entry.box_format),
            coordinate_system=CoordinateSystem(entry.coordinate_system),
            image_id=entry.image_id,
            num_classes=vocab.num_classes,
            annotation_metadata=ann_meta,
            box_tolerance=self._box_tolerance,
        )
        assert annotation is not None
        final_meta = dict(vision_img.metadata)
        final_meta["valid_region"] = list(valid_region)
        from uvm.vision.inputs import VisionImage

        vision_img = VisionImage(
            tensor=vision_img.tensor,
            channel_semantics=vision_img.channel_semantics,
            range_policy=vision_img.range_policy,
            layout=vision_img.layout,
            normalization=vision_img.normalization,
            metadata=final_meta,
        )
        sample = AdaptedDetectionSample(image=vision_img, annotation=annotation)
        validate_detection_adapter_sample(
            sample, input_spec=self.input_spec, vocabulary=vocab
        )
        return sample, valid_region

    def validate(self, level: DatasetValidationLevel = "index") -> DatasetValidationReport:
        """Validate dataset integrity at ``'index'``, ``'header'``, or ``'decode'`` depth."""
        if level not in VALID_VALIDATION_LEVELS:
            raise UVMConfigError(
                f"Validation level must be one of {VALID_VALIDATION_LEVELS}, got {level!r}."
            )
        verified_images = 0
        preproc = self._config.preprocessing
        if level == "header":
            for entry in self._entries:
                img_path = self._root_resolved.joinpath(*entry.rel_image_path.split("/"))
                raw_hw, post_hw, _ = inspect_image_header(
                    img_path, apply_exif_transpose=preproc.apply_exif_transpose
                )
                expected = (
                    post_hw
                    if (
                        preproc.apply_exif_transpose
                        and preproc.exif_annotation_space == "display_oriented"
                    )
                    else raw_hw
                )
                if entry.recorded_size is not None and entry.recorded_size != expected:
                    raise UVMDataValidationError(
                        f"Header size mismatch for {entry.rel_image_path!r}: "
                        f"recorded {entry.recorded_size} vs image {expected}."
                    )
                verified_images += 1
        elif level == "decode":
            for idx in range(len(self._entries)):
                if self._task_type == "classification":
                    self._load_classification_sample_with_region(idx)
                else:
                    self._load_detection_sample_with_region(idx)
                verified_images += 1

        return DatasetValidationReport(
            dataset_name=self._config.dataset_name,
            split=self._config.split,
            adapter_name=self._adapter_name,
            level=level,
            num_samples=len(self._entries),
            verified_images=verified_images,
            content_hash=self._content_hash,
            config_hash=self._config_hash,
        )


class BaseClassificationVisionDataset(BaseVisionDataset):
    """Concrete base class implementing ``ClassificationDatasetAdapterProtocol``."""

    def get_sample(self, index: int) -> AdaptedClassificationSample:
        sample, _ = self._load_classification_sample_with_region(index)
        return sample

    def __getitem__(self, index: int) -> AdaptedClassificationSample:
        return self.get_sample(index)


class BaseDetectionVisionDataset(BaseVisionDataset):
    """Concrete base class implementing ``DetectionDatasetAdapterProtocol``."""

    def get_sample(self, index: int) -> AdaptedDetectionSample:
        sample, _ = self._load_detection_sample_with_region(index)
        return sample

    def __getitem__(self, index: int) -> AdaptedDetectionSample:
        return self.get_sample(index)


class WorkerVisionDataset:
    """Multiprocessing-safe picklable wrapper for ``torch.utils.data.DataLoader`` workers.

    In Python 3.11, ``VisionImage`` and ``DetectionAnnotation`` carry frozen
    ``types.MappingProxyType`` metadata which cannot be directly pickled across spawned
    DataLoader worker pipes. Wrapping a ``BaseVisionDataset`` with ``as_worker_dataset()``
    transfers plain tensor/dict payloads across worker processes cleanly while preserving
    identical sample reconstruction on the consumer side.
    """

    def __init__(self, dataset: BaseVisionDataset) -> None:
        if not isinstance(dataset, BaseVisionDataset):
            raise UVMConfigError(
                f"WorkerVisionDataset requires BaseVisionDataset, got {type(dataset).__name__}."
            )
        self._dataset = dataset

    @property
    def dataset(self) -> BaseVisionDataset:
        return self._dataset

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> _WorkerPayload:
        if isinstance(self._dataset, BaseClassificationVisionDataset):
            sample, valid_region = self._dataset._load_classification_sample_with_region(index)
            return _WorkerPayload(
                tensor=sample.image.tensor,
                spec_dict=self._dataset.input_spec.to_dict(),
                sample_metadata=unfreeze_to_json(sample.image.metadata, "sample_metadata"),
                task_type="classification",
                valid_region=valid_region,
                label=sample.label,
            )
        if isinstance(self._dataset, BaseDetectionVisionDataset):
            sample_d, valid_region = self._dataset._load_detection_sample_with_region(index)
            return _WorkerPayload(
                tensor=sample_d.image.tensor,
                spec_dict=self._dataset.input_spec.to_dict(),
                sample_metadata=unfreeze_to_json(sample_d.image.metadata, "sample_metadata"),
                task_type="detection",
                valid_region=valid_region,
                annotation_dict=sample_d.annotation.to_dict(),
            )
        raise UVMConfigError(f"Unsupported dataset type {type(self._dataset).__name__}.")


def as_worker_dataset(dataset: BaseVisionDataset) -> WorkerVisionDataset:
    """Wrap ``dataset`` for spawned ``torch.utils.data.DataLoader(num_workers > 0)``."""
    return WorkerVisionDataset(dataset)


def reconstruct_worker_sample(
    payload: Any,
) -> AdaptedClassificationSample | AdaptedDetectionSample:
    """Reconstruct validated ``Adapted*Sample`` from a ``WorkerVisionDataset`` item."""
    if not isinstance(payload, _WorkerPayload):
        raise UVMConfigError(
            f"Expected _WorkerPayload, got {type(payload).__name__}."
        )
    spec = VisionInputSpec.from_dict(payload.spec_dict)
    sample_layout = spec.layout
    from uvm.vision.core import ImageLayout

    unbatched_layout = (
        ImageLayout.CHW if sample_layout == ImageLayout.NCHW else ImageLayout.HWC
    )
    from uvm.vision.inputs import VisionImage

    img = VisionImage(
        tensor=payload.tensor,
        channel_semantics=spec.channel_semantics,
        range_policy=spec.range_policy,
        layout=unbatched_layout,
        normalization=spec.normalization,
        metadata=payload.sample_metadata,
    )
    if payload.task_type == "classification":
        assert payload.label is not None
        return AdaptedClassificationSample(image=img, label=payload.label)
    assert payload.annotation_dict is not None
    from uvm.vision.annotations import DetectionAnnotation

    ann = DetectionAnnotation.from_dict(payload.annotation_dict, device=img.device)
    return AdaptedDetectionSample(image=img, annotation=ann)


__all__ = [
    "BaseClassificationVisionDataset",
    "BaseDetectionVisionDataset",
    "BaseVisionDataset",
    "DatasetHashMode",
    "DatasetIndexEntry",
    "VisionDatasetConfig",
    "VisionImagePreprocessingConfig",
    "VisionTaskKind",
    "WorkerVisionDataset",
    "as_worker_dataset",
    "reconstruct_worker_sample",
]
