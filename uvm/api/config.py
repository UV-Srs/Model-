"""Immutable, validated, JSON/YAML-serializable configuration contracts for ``uvm.api``.

Purpose:
    Provide strict, canonical configuration objects for dataset preparation,
    training runs, and evaluation runs, reusing existing Core, Vision, Data, and
    Evaluation contracts without duplicating domain logic or using pickle.

Public Interfaces:
    - ``API_CONFIG_SCHEMA_VERSION``
    - ``DatasetPreparationConfig``
    - ``TrainingRunConfig``
    - ``EvaluationRunConfig``
    - ``save_config_json``
    - ``load_config_json``

Dependencies:
    ``collections.abc``, ``dataclasses``, ``json``, ``pathlib``, ``types``,
    ``typing``, ``uvm.core.*``, ``uvm.data.*``, ``uvm.evaluation.*``, ``uvm.vision.*``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from uvm.core.exceptions import UVMConfigError
from uvm.core.schema import (
    ClassVocabulary,
    canonical_json_sha256,
    freeze_mapping,
    unfreeze_to_json,
    validate_finite_float,
    validate_non_empty_str,
    validate_non_negative_int,
    validate_positive_int,
)
from uvm.core.specs import TrainingSpec
from uvm.data.splits import DatasetSplitManifest, SplitStrategy
from uvm.data.vision import (
    FORMAT_CAPABILITIES,
    SUPPORTED_VISION_FORMATS,
    VALID_VALIDATION_LEVELS,
    DatasetHashMode,
    DatasetValidationLevel,
    VisionAugmentationPipeline,
    VisionCollationConfig,
    VisionDatasetFormat,
    VisionImagePreprocessingConfig,
    VisionTaskKind,
)
from uvm.evaluation.diagnostics import MetricSpec
from uvm.tasks import (
    TargetNormalization,
    VisionCountingLossConfig,
    VisionRegressionLossConfig,
    VisionSegmentationLossConfig,
)
from uvm.vision.core import VisionInputSpec
from uvm.vision.metrics import DetectionEvaluationConfig

API_CONFIG_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class DatasetPreparationConfig:
    """Validated configuration for loading, validating, and splitting a Vision dataset."""

    source_root: Path | str
    dataset_format: VisionDatasetFormat
    task_type: VisionTaskKind
    dataset_name: str
    input_spec: VisionInputSpec
    split: str = "train"
    version: str = "1"
    split_ratios: Mapping[str, float] | None = None
    split_strategy: SplitStrategy = "random"
    split_seed: int = 0
    split_manifest: DatasetSplitManifest | None = None
    allow_reordered: bool = False
    groups: Sequence[Any] | None = None
    stratify_labels: Sequence[Any] | None = None
    hash_mode: DatasetHashMode = "metadata"
    validation_level: DatasetValidationLevel | None = "header"
    preprocessing: VisionImagePreprocessingConfig | None = None
    data_yaml: str | None = None
    images_dir: str | None = None
    labels_dir: str | None = None
    classes_file: str | None = None
    annotation_file: str | None = None
    split_file: str | None = None
    annotations_dir: str | None = None
    vocabulary: ClassVocabulary | None = None
    classes: tuple[str, ...] | None = None
    ignore_index: int = 255
    target_names: tuple[str, ...] | None = None
    units: Mapping[str, str] | None = None
    unit: str = "objects"
    schema_version: int = API_CONFIG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != API_CONFIG_SCHEMA_VERSION:
            raise UVMConfigError(
                f"Unsupported DatasetPreparationConfig schema_version {self.schema_version!r}; "
                f"expected {API_CONFIG_SCHEMA_VERSION}."
            )
        if not isinstance(self.source_root, (str, Path)) or (
            isinstance(self.source_root, str) and not self.source_root.strip()
        ):
            raise UVMConfigError("source_root must be a non-empty str or Path.")
        if self.dataset_format not in SUPPORTED_VISION_FORMATS:
            raise UVMConfigError(
                f"Unsupported dataset_format {self.dataset_format!r}; "
                f"expected one of {SUPPORTED_VISION_FORMATS}."
            )
        if self.task_type not in (
            "classification",
            "detection",
            "semantic_segmentation",
            "regression",
            "counting",
        ):
            raise UVMConfigError(
                "task_type must be 'classification', 'detection', 'semantic_segmentation', "
                f"'regression', or 'counting', got {self.task_type!r}."
            )
        caps = FORMAT_CAPABILITIES[self.dataset_format]
        if self.task_type not in caps.supported_tasks:
            raise UVMConfigError(
                f"Format {self.dataset_format!r} does not support task_type={self.task_type!r}."
            )
        ign_val = validate_non_negative_int(
            self.ignore_index, "DatasetPreparationConfig.ignore_index"
        )
        cleaned_target_names: tuple[str, ...] | None = None
        if self.target_names is not None:
            if isinstance(self.target_names, (str, bytes)) or not isinstance(
                self.target_names, Sequence
            ):
                raise UVMConfigError("target_names must be a sequence of strings or None.")
            cleaned_target_names = tuple(
                validate_non_empty_str(t, f"DatasetPreparationConfig.target_names[{idx}]")
                for idx, t in enumerate(self.target_names)
            )
            if not cleaned_target_names:
                raise UVMConfigError("target_names must not be empty when provided.")
            if len(set(cleaned_target_names)) != len(cleaned_target_names):
                raise UVMConfigError("target_names must not contain duplicates.")
        frozen_units: Mapping[str, str] | None = None
        if self.units is not None:
            if not isinstance(self.units, Mapping):
                raise UVMConfigError("units must be a Mapping[str, str] or None.")
            frozen_units = MappingProxyType(
                {
                    validate_non_empty_str(k, "DatasetPreparationConfig.units key"): (
                        validate_non_empty_str(v, f"DatasetPreparationConfig.units[{k!r}]")
                    )
                    for k, v in self.units.items()
                }
            )
        unit_val = validate_non_empty_str(self.unit, "DatasetPreparationConfig.unit")
        name = validate_non_empty_str(self.dataset_name, "DatasetPreparationConfig.dataset_name")
        if not isinstance(self.input_spec, VisionInputSpec):
            raise UVMConfigError(
                f"input_spec must be VisionInputSpec, got {type(self.input_spec).__name__}."
            )
        split_val = validate_non_empty_str(self.split, "DatasetPreparationConfig.split")
        ver_val = validate_non_empty_str(self.version, "DatasetPreparationConfig.version")
        seed_val = validate_non_negative_int(self.split_seed, "DatasetPreparationConfig.split_seed")
        if not isinstance(self.allow_reordered, bool):
            raise UVMConfigError("allow_reordered must be a bool.")
        if self.hash_mode not in ("metadata", "sha256"):
            raise UVMConfigError(
                f"hash_mode must be 'metadata' or 'sha256', got {self.hash_mode!r}."
            )
        if (
            self.validation_level is not None
            and self.validation_level not in VALID_VALIDATION_LEVELS
        ):
            raise UVMConfigError(
                f"validation_level must be in {VALID_VALIDATION_LEVELS} or None, "
                f"got {self.validation_level!r}."
            )
        if self.split_manifest is not None:
            if not isinstance(self.split_manifest, DatasetSplitManifest):
                raise UVMConfigError("split_manifest must be DatasetSplitManifest or None.")
            if self.split_ratios is not None:
                raise UVMConfigError("Provide either split_manifest or split_ratios, not both.")

        frozen_ratios: Mapping[str, float] | None = None
        if self.split_ratios is not None:
            if not isinstance(self.split_ratios, Mapping) or len(self.split_ratios) == 0:
                raise UVMConfigError("split_ratios must be a non-empty Mapping[str, float].")
            frozen_ratios = MappingProxyType(
                {
                    validate_non_empty_str(k, "split_ratios key"): validate_finite_float(
                        v, f"split_ratios[{k!r}]"
                    )
                    for k, v in self.split_ratios.items()
                }
            )

        preproc = (
            VisionImagePreprocessingConfig(input_spec=self.input_spec)
            if self.preprocessing is None
            else self.preprocessing
        )
        if not isinstance(preproc, VisionImagePreprocessingConfig):
            raise UVMConfigError("preprocessing must be VisionImagePreprocessingConfig or None.")
        if preproc.input_spec != self.input_spec:
            raise UVMConfigError(
                "preprocessing.input_spec conflicts with DatasetPreparationConfig.input_spec."
            )

        object.__setattr__(self, "source_root", Path(self.source_root))
        object.__setattr__(self, "dataset_name", name)
        object.__setattr__(self, "split", split_val)
        object.__setattr__(self, "version", ver_val)
        object.__setattr__(self, "split_ratios", frozen_ratios)
        object.__setattr__(self, "split_seed", seed_val)
        object.__setattr__(self, "preprocessing", preproc)
        object.__setattr__(self, "ignore_index", ign_val)
        object.__setattr__(self, "target_names", cleaned_target_names)
        object.__setattr__(self, "units", frozen_units)
        object.__setattr__(self, "unit", unit_val)


@dataclass(frozen=True)
class TrainingRunConfig:
    """Validated configuration for end-to-end model training via ``uvm.api.train_model``."""

    model_id: str
    architecture_name: str
    architecture_config: Mapping[str, Any]
    training_spec: TrainingSpec
    workspace_root: Path | str = Path("trained_models")
    train_split: str = "train"
    val_split: str | None = "val"
    num_workers: int = 0
    persistent_workers: bool = False
    augmentation: VisionAugmentationPipeline | None = None
    augmentation_seed: int | None = None
    collation: VisionCollationConfig | None = None
    device: str | None = None
    auto_checkpoint: bool = True
    gradient_accumulation_steps: int = 1
    grad_clip_max_norm: float | None = None
    resume: bool = False
    resume_selector: Literal["last", "best"] | int = "last"
    target_normalization: TargetNormalization | None = None
    segmentation_loss_config: VisionSegmentationLossConfig | None = None
    regression_loss_config: VisionRegressionLossConfig | None = None
    counting_loss_config: VisionCountingLossConfig | None = None
    ignore_index: int | None = None
    unit: str | None = None
    schema_version: int = API_CONFIG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != API_CONFIG_SCHEMA_VERSION:
            raise UVMConfigError(
                f"Unsupported TrainingRunConfig schema_version {self.schema_version!r}; "
                f"expected {API_CONFIG_SCHEMA_VERSION}."
            )
        mid = validate_non_empty_str(self.model_id, "TrainingRunConfig.model_id")
        arch = validate_non_empty_str(self.architecture_name, "TrainingRunConfig.architecture_name")
        frozen_arch = freeze_mapping(
            self.architecture_config, "TrainingRunConfig.architecture_config"
        )
        if not isinstance(self.training_spec, TrainingSpec):
            raise UVMConfigError(
                f"training_spec must be TrainingSpec, got {type(self.training_spec).__name__}."
            )
        if not isinstance(self.workspace_root, (str, Path)) or (
            isinstance(self.workspace_root, str) and not self.workspace_root.strip()
        ):
            raise UVMConfigError("workspace_root must be a non-empty str or Path.")
        tr_split = validate_non_empty_str(self.train_split, "TrainingRunConfig.train_split")
        val_sp = (
            validate_non_empty_str(self.val_split, "TrainingRunConfig.val_split")
            if self.val_split is not None
            else None
        )
        nw = validate_non_negative_int(self.num_workers, "TrainingRunConfig.num_workers")
        if not isinstance(self.persistent_workers, bool):
            raise UVMConfigError("persistent_workers must be a bool.")
        if self.persistent_workers and nw == 0:
            raise UVMConfigError("persistent_workers=True requires num_workers > 0.")
        if self.augmentation is not None and not isinstance(
            self.augmentation, VisionAugmentationPipeline
        ):
            raise UVMConfigError("augmentation must be VisionAugmentationPipeline or None.")
        aug_seed = (
            validate_non_negative_int(self.augmentation_seed, "TrainingRunConfig.augmentation_seed")
            if self.augmentation_seed is not None
            else None
        )
        if self.collation is not None and not isinstance(self.collation, VisionCollationConfig):
            raise UVMConfigError("collation must be VisionCollationConfig or None.")
        if not isinstance(self.auto_checkpoint, bool):
            raise UVMConfigError("auto_checkpoint must be a bool.")
        if not isinstance(self.resume, bool):
            raise UVMConfigError("resume must be a bool.")
        grad_acc = validate_positive_int(
            self.gradient_accumulation_steps, "TrainingRunConfig.gradient_accumulation_steps"
        )
        if self.grad_clip_max_norm is not None:
            validate_finite_float(
                self.grad_clip_max_norm,
                "TrainingRunConfig.grad_clip_max_norm",
                min_value=0.0,
                strictly_greater=True,
            )
        if self.target_normalization is not None and not isinstance(
            self.target_normalization, TargetNormalization
        ):
            raise UVMConfigError("target_normalization must be TargetNormalization or None.")
        if self.segmentation_loss_config is not None and not isinstance(
            self.segmentation_loss_config, VisionSegmentationLossConfig
        ):
            raise UVMConfigError(
                "segmentation_loss_config must be VisionSegmentationLossConfig or None."
            )
        if self.regression_loss_config is not None and not isinstance(
            self.regression_loss_config, VisionRegressionLossConfig
        ):
            raise UVMConfigError(
                "regression_loss_config must be VisionRegressionLossConfig or None."
            )
        if self.counting_loss_config is not None and not isinstance(
            self.counting_loss_config, VisionCountingLossConfig
        ):
            raise UVMConfigError(
                "counting_loss_config must be VisionCountingLossConfig or None."
            )
        ign_override = (
            validate_non_negative_int(self.ignore_index, "TrainingRunConfig.ignore_index")
            if self.ignore_index is not None
            else None
        )
        unit_override = (
            validate_non_empty_str(self.unit, "TrainingRunConfig.unit")
            if self.unit is not None
            else None
        )

        object.__setattr__(self, "model_id", mid)
        object.__setattr__(self, "architecture_name", arch)
        object.__setattr__(self, "architecture_config", frozen_arch)
        object.__setattr__(self, "workspace_root", Path(self.workspace_root))
        object.__setattr__(self, "train_split", tr_split)
        object.__setattr__(self, "val_split", val_sp)
        object.__setattr__(self, "num_workers", nw)
        object.__setattr__(self, "augmentation_seed", aug_seed)
        object.__setattr__(self, "gradient_accumulation_steps", grad_acc)
        object.__setattr__(self, "ignore_index", ign_override)
        object.__setattr__(self, "unit", unit_override)

    def to_dict(self) -> dict[str, Any]:
        """Serialize portable training configuration to deterministic JSON primitives."""
        if self.augmentation is not None:
            raise UVMConfigError(
                "TrainingRunConfig with live augmentation objects cannot be serialized to JSON; "
                "set augmentation=None for portable config export."
            )
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "architecture_name": self.architecture_name,
            "architecture_config": unfreeze_to_json(
                self.architecture_config, "TrainingRunConfig.architecture_config"
            ),
            "training_spec": self.training_spec.to_dict(),
            "train_split": self.train_split,
            "val_split": self.val_split,
            "num_workers": self.num_workers,
            "persistent_workers": self.persistent_workers,
            "augmentation_seed": self.augmentation_seed,
            "collation": self.collation.to_dict() if self.collation is not None else None,
            "device": self.device,
            "auto_checkpoint": self.auto_checkpoint,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "grad_clip_max_norm": self.grad_clip_max_norm,
            "resume": self.resume,
            "resume_selector": self.resume_selector,
            "target_normalization": (
                self.target_normalization.to_dict()
                if self.target_normalization is not None
                else None
            ),
            "segmentation_loss_config": (
                {
                    "ce_weight": self.segmentation_loss_config.ce_weight,
                    "dice_weight": self.segmentation_loss_config.dice_weight,
                    "include_absent_classes": (
                        self.segmentation_loss_config.include_absent_classes
                    ),
                    "dice_eps": self.segmentation_loss_config.dice_eps,
                }
                if self.segmentation_loss_config is not None
                else None
            ),
            "regression_loss_config": (
                {
                    "loss_type": self.regression_loss_config.loss_type,
                    "huber_delta": self.regression_loss_config.huber_delta,
                }
                if self.regression_loss_config is not None
                else None
            ),
            "counting_loss_config": (
                {
                    "loss_type": self.counting_loss_config.loss_type,
                    "huber_delta": self.counting_loss_config.huber_delta,
                }
                if self.counting_loss_config is not None
                else None
            ),
            "ignore_index": self.ignore_index,
            "unit": self.unit,
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        workspace_root: str | Path = "trained_models",
    ) -> TrainingRunConfig:
        """Deserialize and validate a ``TrainingRunConfig`` from JSON primitives."""
        if not isinstance(payload, Mapping):
            raise UVMConfigError(
                f"TrainingRunConfig payload must be a Mapping, got {type(payload).__name__}."
            )
        allowed = {
            "schema_version",
            "model_id",
            "architecture_name",
            "architecture_config",
            "training_spec",
            "train_split",
            "val_split",
            "num_workers",
            "persistent_workers",
            "augmentation_seed",
            "collation",
            "device",
            "auto_checkpoint",
            "gradient_accumulation_steps",
            "grad_clip_max_norm",
            "resume",
            "resume_selector",
            "target_normalization",
            "segmentation_loss_config",
            "regression_loss_config",
            "counting_loss_config",
            "ignore_index",
            "unit",
        }
        unknown = set(payload.keys()) - allowed
        if unknown:
            raise UVMConfigError(f"Unknown TrainingRunConfig fields: {sorted(unknown)!r}.")
        raw_col = payload.get("collation")
        raw_tn = payload.get("target_normalization")
        raw_seg = payload.get("segmentation_loss_config")
        raw_reg = payload.get("regression_loss_config")
        raw_cnt = payload.get("counting_loss_config")
        def _parse_loss_cfg(raw: Any, cls_type: type[Any], field_name: str) -> Any:
            if raw is None:
                return None
            if not isinstance(raw, Mapping):
                raise UVMConfigError(f"{field_name} payload must be a Mapping.")
            try:
                return cls_type(**raw)
            except TypeError as exc:
                raise UVMConfigError(f"Invalid {field_name} payload: {exc}.") from exc

        return cls(
            schema_version=payload.get("schema_version", -1),
            model_id=payload.get("model_id", ""),
            architecture_name=payload.get("architecture_name", ""),
            architecture_config=payload.get("architecture_config", {}),
            training_spec=TrainingSpec.from_dict(payload.get("training_spec", {})),
            workspace_root=workspace_root,
            train_split=payload.get("train_split", "train"),
            val_split=payload.get("val_split", "val"),
            num_workers=payload.get("num_workers", 0),
            persistent_workers=payload.get("persistent_workers", False),
            augmentation_seed=payload.get("augmentation_seed"),
            collation=(
                VisionCollationConfig.from_dict(raw_col) if raw_col is not None else None
            ),
            device=payload.get("device"),
            auto_checkpoint=payload.get("auto_checkpoint", True),
            gradient_accumulation_steps=payload.get("gradient_accumulation_steps", 1),
            grad_clip_max_norm=payload.get("grad_clip_max_norm"),
            resume=payload.get("resume", False),
            resume_selector=payload.get("resume_selector", "last"),
            target_normalization=(
                TargetNormalization.from_dict(raw_tn) if raw_tn is not None else None
            ),
            segmentation_loss_config=_parse_loss_cfg(
                raw_seg, VisionSegmentationLossConfig, "segmentation_loss_config"
            ),
            regression_loss_config=_parse_loss_cfg(
                raw_reg, VisionRegressionLossConfig, "regression_loss_config"
            ),
            counting_loss_config=_parse_loss_cfg(
                raw_cnt, VisionCountingLossConfig, "counting_loss_config"
            ),
            ignore_index=payload.get("ignore_index"),
            unit=payload.get("unit"),
        )

    def compute_hash(self) -> str:
        """Compute canonical SHA-256 hash over semantic training run configuration."""
        return canonical_json_sha256(self.to_dict(), label="TrainingRunConfig")


@dataclass(frozen=True)
class EvaluationRunConfig:
    """Validated configuration for model evaluation and optional T4 diagnostics."""

    model_id: str
    workspace_root: Path | str = Path("trained_models")
    eval_split: str = "val"
    batch_size: int = 8
    num_workers: int = 0
    device: str | None = None
    save_record: bool = True
    run_diagnostics: bool = True
    metric_specs: Mapping[str, MetricSpec] = field(default_factory=lambda: MappingProxyType({}))
    min_samples_warning: int = 30
    detection_eval_config: DetectionEvaluationConfig | None = None
    collation: VisionCollationConfig | None = None
    schema_version: int = API_CONFIG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != API_CONFIG_SCHEMA_VERSION:
            raise UVMConfigError(
                f"Unsupported EvaluationRunConfig schema_version {self.schema_version!r}; "
                f"expected {API_CONFIG_SCHEMA_VERSION}."
            )
        mid = validate_non_empty_str(self.model_id, "EvaluationRunConfig.model_id")
        if not isinstance(self.workspace_root, (str, Path)) or (
            isinstance(self.workspace_root, str) and not self.workspace_root.strip()
        ):
            raise UVMConfigError("workspace_root must be a non-empty str or Path.")
        ev_split = validate_non_empty_str(self.eval_split, "EvaluationRunConfig.eval_split")
        bs = validate_positive_int(self.batch_size, "EvaluationRunConfig.batch_size")
        nw = validate_non_negative_int(self.num_workers, "EvaluationRunConfig.num_workers")
        min_n = validate_positive_int(
            self.min_samples_warning, "EvaluationRunConfig.min_samples_warning"
        )
        if not isinstance(self.save_record, bool):
            raise UVMConfigError("save_record must be a bool.")
        if not isinstance(self.run_diagnostics, bool):
            raise UVMConfigError("run_diagnostics must be a bool.")
        if not isinstance(self.metric_specs, Mapping):
            raise UVMConfigError("metric_specs must be a Mapping[str, MetricSpec].")
        cleaned_metric_specs: dict[str, MetricSpec] = {}
        for raw_key, raw_spec in self.metric_specs.items():
            m_key = validate_non_empty_str(raw_key, "EvaluationRunConfig.metric_specs key")
            if not isinstance(raw_spec, MetricSpec):
                raise UVMConfigError(
                    f"EvaluationRunConfig.metric_specs[{m_key!r}] must be MetricSpec, "
                    f"got {type(raw_spec).__name__}."
                )
            cleaned_metric_specs[m_key] = raw_spec
        if self.detection_eval_config is not None and not isinstance(
            self.detection_eval_config, DetectionEvaluationConfig
        ):
            raise UVMConfigError(
                "detection_eval_config must be DetectionEvaluationConfig or None."
            )
        if self.collation is not None and not isinstance(self.collation, VisionCollationConfig):
            raise UVMConfigError("collation must be VisionCollationConfig or None.")

        object.__setattr__(self, "model_id", mid)
        object.__setattr__(self, "workspace_root", Path(self.workspace_root))
        object.__setattr__(self, "eval_split", ev_split)
        object.__setattr__(self, "batch_size", bs)
        object.__setattr__(self, "num_workers", nw)
        object.__setattr__(self, "min_samples_warning", min_n)
        object.__setattr__(self, "metric_specs", MappingProxyType(cleaned_metric_specs))


def save_config_json(config: TrainingRunConfig, path: str | Path) -> Path:
    """Save a ``TrainingRunConfig`` deterministically as UTF-8 JSON (never pickle)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(config.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return out


def load_config_json(
    path: str | Path,
    *,
    workspace_root: str | Path = "trained_models",
) -> TrainingRunConfig:
    """Load and validate a ``TrainingRunConfig`` from JSON."""
    p = Path(path)
    if not p.is_file():
        raise UVMConfigError(f"Config JSON file not found: {str(p)!r}.")
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise UVMConfigError(f"Failed loading config JSON {str(p)!r}: {exc}.") from exc
    return TrainingRunConfig.from_dict(payload, workspace_root=workspace_root)


__all__ = [
    "API_CONFIG_SCHEMA_VERSION",
    "DatasetPreparationConfig",
    "EvaluationRunConfig",
    "TrainingRunConfig",
    "load_config_json",
    "save_config_json",
]
