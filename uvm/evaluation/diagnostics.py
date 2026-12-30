"""General-purpose evaluation diagnostics, model comparison, and generalization-gap analysis.

Purpose:
    Provide immutable, compatibility-checked evaluation analysis across tasks
    without importing ``uvm.vision``, ``uvm.instances``, ``uvm.data``, or
    ``uvm.architectures``.

Public Interfaces:
    - ``MetricDirection``
    - ``MetricSpec``
    - ``KNOWN_METRIC_SPECS``
    - ``EvaluationSnapshot``
    - ``MetricDiagnostic``
    - ``ClassificationDiagnostics``
    - ``DetectionDiagnostics``
    - ``SegmentationDiagnostics``
    - ``RegressionDiagnostics``
    - ``CountingDiagnostics``
    - ``EvaluationDiagnosticReport``
    - ``ModelComparisonEntry``
    - ``ModelComparisonReport``
    - ``GeneralizationGapReport``
    - ``analyze_evaluation``
    - ``compare_evaluations``
    - ``analyze_generalization_gap``

Dependencies:
    ``collections.abc``, ``dataclasses``, ``math``, ``types``, ``typing``,
    ``uvm.core.*``, ``uvm.evaluation.evaluator``, ``uvm.training.history``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable

from uvm.core.contracts import TaskEvalResult
from uvm.core.exceptions import UVMConfigError, UVMDataValidationError, UVMNumericalError
from uvm.core.schema import (
    ClassVocabulary,
    OutputSchema,
    canonical_json_sha256,
    validate_non_empty_str,
    validate_positive_int,
)
from uvm.core.specs import DatasetReference
from uvm.evaluation.evaluator import EvaluationResult


@runtime_checkable
class _EpochRecordProtocol(Protocol):
    @property
    def epoch(self) -> int: ...
    @property
    def train_loss(self) -> float: ...
    @property
    def train_accuracy(self) -> float | None: ...
    @property
    def val_loss(self) -> float | None: ...
    @property
    def val_accuracy(self) -> float | None: ...
    @property
    def train_metrics(self) -> Mapping[str, float]: ...
    @property
    def val_metrics(self) -> Mapping[str, float]: ...


@runtime_checkable
class TrainingHistoryProtocol(Protocol):
    """Structural protocol for training history objects (avoids importing ``uvm.training``)."""

    @property
    def epochs(self) -> Sequence[_EpochRecordProtocol]: ...

MetricDirection = Literal["higher_is_better", "lower_is_better"]
ComparisonOutcome = Literal["baseline", "improved", "regressed", "tie"]

_DEFAULT_ZERO_DENOM_EPS = 1e-12


@dataclass(frozen=True)
class MetricSpec:
    """Explicit semantic specification for an evaluation metric."""

    name: str
    direction: MetricDirection
    aggregation: str = "mean"
    valid_range: tuple[float | None, float | None] = (None, None)
    semantics: str = ""

    def __post_init__(self) -> None:
        cleaned_name = validate_non_empty_str(self.name, "MetricSpec.name")
        if self.direction not in ("higher_is_better", "lower_is_better"):
            raise UVMConfigError(
                f"MetricSpec.direction must be 'higher_is_better' or 'lower_is_better', "
                f"got {self.direction!r}."
            )
        agg = validate_non_empty_str(self.aggregation, "MetricSpec.aggregation")
        if not isinstance(self.valid_range, tuple) or len(self.valid_range) != 2:
            raise UVMConfigError("MetricSpec.valid_range must be a (low, high) tuple.")
        low, high = self.valid_range
        if low is not None and (isinstance(low, bool) or not math.isfinite(float(low))):
            raise UVMConfigError(f"MetricSpec.valid_range[0] must be finite or None, got {low!r}.")
        if high is not None and (isinstance(high, bool) or not math.isfinite(float(high))):
            raise UVMConfigError(
                f"MetricSpec.valid_range[1] must be finite or None, got {high!r}."
            )
        if low is not None and high is not None and float(low) > float(high):
            raise UVMConfigError(
                f"MetricSpec.valid_range low ({low}) cannot exceed high ({high})."
            )
        object.__setattr__(self, "name", cleaned_name)
        object.__setattr__(self, "aggregation", agg)
        object.__setattr__(
            self,
            "valid_range",
            (float(low) if low is not None else None, float(high) if high is not None else None),
        )


KNOWN_METRIC_SPECS: Mapping[str, MetricSpec] = MappingProxyType(
    {
        "loss": MetricSpec(
            name="loss",
            direction="lower_is_better",
            aggregation="mean",
            valid_range=(0.0, None),
            semantics="mean_sample_loss",
        ),
        "accuracy": MetricSpec(
            name="accuracy",
            direction="higher_is_better",
            aggregation="mean",
            valid_range=(0.0, 1.0),
            semantics="top1_single_label_accuracy",
        ),
        "macro_precision": MetricSpec(
            name="macro_precision",
            direction="higher_is_better",
            aggregation="macro",
            valid_range=(0.0, 1.0),
            semantics="macro_class_precision",
        ),
        "macro_recall": MetricSpec(
            name="macro_recall",
            direction="higher_is_better",
            aggregation="macro",
            valid_range=(0.0, 1.0),
            semantics="macro_class_recall",
        ),
        "macro_f1": MetricSpec(
            name="macro_f1",
            direction="higher_is_better",
            aggregation="macro",
            valid_range=(0.0, 1.0),
            semantics="macro_class_f1",
        ),
        "weighted_f1": MetricSpec(
            name="weighted_f1",
            direction="higher_is_better",
            aggregation="weighted",
            valid_range=(0.0, 1.0),
            semantics="support_weighted_f1",
        ),
        "map": MetricSpec(
            name="map",
            direction="higher_is_better",
            aggregation="ap",
            valid_range=(0.0, 1.0),
            semantics="mean_average_precision",
        ),
        "map_50": MetricSpec(
            name="map_50",
            direction="higher_is_better",
            aggregation="ap",
            valid_range=(0.0, 1.0),
            semantics="average_precision_iou_0_50",
        ),
        "mean_iou": MetricSpec(
            name="mean_iou",
            direction="higher_is_better",
            aggregation="mean_tp",
            valid_range=(0.0, 1.0),
            semantics="matched_true_positive_mean_iou",
        ),
        "seg_mean_iou": MetricSpec(
            name="seg_mean_iou",
            direction="higher_is_better",
            aggregation="macro_present",
            valid_range=(0.0, 1.0),
            semantics="dataset_confusion_matrix_mean_iou",
        ),
        "mean_dice": MetricSpec(
            name="mean_dice",
            direction="higher_is_better",
            aggregation="macro_present",
            valid_range=(0.0, 1.0),
            semantics="dataset_confusion_matrix_mean_dice",
        ),
        "pixel_accuracy": MetricSpec(
            name="pixel_accuracy",
            direction="higher_is_better",
            aggregation="micro",
            valid_range=(0.0, 1.0),
            semantics="valid_pixel_accuracy",
        ),
        "mae": MetricSpec(
            name="mae",
            direction="lower_is_better",
            aggregation="macro",
            valid_range=(0.0, None),
            semantics="mean_absolute_error_original_units",
        ),
        "mse": MetricSpec(
            name="mse",
            direction="lower_is_better",
            aggregation="macro",
            valid_range=(0.0, None),
            semantics="mean_squared_error_original_units",
        ),
        "rmse": MetricSpec(
            name="rmse",
            direction="lower_is_better",
            aggregation="macro",
            valid_range=(0.0, None),
            semantics="root_mean_squared_error_original_units",
        ),
        "r2": MetricSpec(
            name="r2",
            direction="higher_is_better",
            aggregation="macro",
            valid_range=(None, 1.0),
            semantics="coefficient_of_determination",
        ),
        "count_mae": MetricSpec(
            name="count_mae",
            direction="lower_is_better",
            aggregation="mean",
            valid_range=(0.0, None),
            semantics="counting_mean_absolute_error",
        ),
        "count_rmse": MetricSpec(
            name="count_rmse",
            direction="lower_is_better",
            aggregation="rms",
            valid_range=(0.0, None),
            semantics="counting_root_mean_squared_error",
        ),
        "zero_scene_mae": MetricSpec(
            name="zero_scene_mae",
            direction="lower_is_better",
            aggregation="mean",
            valid_range=(0.0, None),
            semantics="zero_count_scene_mean_absolute_error",
        ),
        "non_zero_mape": MetricSpec(
            name="non_zero_mape",
            direction="lower_is_better",
            aggregation="mean",
            valid_range=(0.0, None),
            semantics="positive_count_mean_absolute_percentage_error",
        ),
    }
)


@dataclass(frozen=True)
class EvaluationSnapshot:
    """Immutable, provenance-carrying evaluation snapshot for diagnostics and comparisons."""

    eval_id: str
    model_id: str
    task_type: str
    metrics: Mapping[str, float]
    dataset_ref: DatasetReference | None = None
    output_schema: OutputSchema | None = None
    vocabulary: ClassVocabulary | None = None
    preprocessing_hash: str | None = None
    eval_config_hash: str | None = None
    num_samples: int | None = None
    generation_id: int | None = None
    metric_specs: Mapping[str, MetricSpec] = field(default_factory=lambda: MappingProxyType({}))
    details: Any = None

    def __post_init__(self) -> None:
        eid = validate_non_empty_str(self.eval_id, "EvaluationSnapshot.eval_id")
        mid = validate_non_empty_str(self.model_id, "EvaluationSnapshot.model_id")
        ttype = validate_non_empty_str(self.task_type, "EvaluationSnapshot.task_type")
        if not isinstance(self.metrics, Mapping) or len(self.metrics) == 0:
            raise UVMConfigError("EvaluationSnapshot.metrics must be a non-empty Mapping.")
        cleaned_metrics: dict[str, float] = {}
        for k, v in self.metrics.items():
            key = validate_non_empty_str(k, "EvaluationSnapshot.metrics key")
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise UVMConfigError(
                    f"EvaluationSnapshot.metrics[{key!r}] must be numeric, got {v!r}."
                )
            cleaned_metrics[key] = float(v)

        if self.dataset_ref is not None and not isinstance(self.dataset_ref, DatasetReference):
            raise UVMConfigError("dataset_ref must be DatasetReference or None.")
        if self.output_schema is not None and not isinstance(self.output_schema, OutputSchema):
            raise UVMConfigError("output_schema must be OutputSchema or None.")
        if self.vocabulary is not None and not isinstance(self.vocabulary, ClassVocabulary):
            raise UVMConfigError("vocabulary must be ClassVocabulary or None.")
        if self.num_samples is not None:
            if isinstance(self.num_samples, bool) or not isinstance(self.num_samples, int):
                raise UVMConfigError("num_samples must be an int or None.")
            if self.num_samples < 0:
                raise UVMDataValidationError(
                    f"num_samples cannot be negative, got {self.num_samples}."
                )
        if self.generation_id is not None:
            validate_positive_int(self.generation_id, "EvaluationSnapshot.generation_id")

        if not isinstance(self.metric_specs, Mapping):
            raise UVMConfigError("metric_specs must be a Mapping[str, MetricSpec].")
        cleaned_specs: dict[str, MetricSpec] = {}
        for k, spec in self.metric_specs.items():
            key = validate_non_empty_str(k, "metric_specs key")
            if not isinstance(spec, MetricSpec):
                raise UVMConfigError(
                    f"metric_specs[{key!r}] must be MetricSpec, got {type(spec).__name__}."
                )
            cleaned_specs[key] = spec

        object.__setattr__(self, "eval_id", eid)
        object.__setattr__(self, "model_id", mid)
        object.__setattr__(self, "task_type", ttype)
        object.__setattr__(self, "metrics", MappingProxyType(cleaned_metrics))
        object.__setattr__(self, "metric_specs", MappingProxyType(cleaned_specs))

    @classmethod
    def from_task_eval_result(
        cls,
        result: TaskEvalResult,
        *,
        eval_id: str,
        model_id: str,
        task_type: str,
        dataset_ref: DatasetReference | None = None,
        output_schema: OutputSchema | None = None,
        vocabulary: ClassVocabulary | None = None,
        preprocessing_hash: str | None = None,
        eval_config_hash: str | None = None,
        num_samples: int | None = None,
        generation_id: int | None = None,
        metric_specs: Mapping[str, MetricSpec] | None = None,
    ) -> EvaluationSnapshot:
        """Construct an ``EvaluationSnapshot`` from a ``TaskEvalResult``."""
        if not isinstance(result, TaskEvalResult):
            raise UVMConfigError(
                f"result must be TaskEvalResult, got {type(result).__name__}."
            )
        metrics: dict[str, float] = {
            "loss": result.loss,
            result.primary_metric_name: result.primary_metric_value,
        }
        for k, v in result.metrics.items():
            metrics.setdefault(k, v)

        resolved_n = num_samples
        resolved_cfg_hash = eval_config_hash
        details = result.details
        if resolved_n is None and details is not None:
            if hasattr(details, "num_samples"):
                resolved_n = int(details.num_samples)
            elif hasattr(details, "num_images"):
                resolved_n = int(details.num_images)
        if resolved_n is None and dataset_ref is not None:
            resolved_n = dataset_ref.num_samples

        if resolved_cfg_hash is None and details is not None and hasattr(details, "config"):
            cfg = details.config
            if hasattr(cfg, "compute_hash"):
                resolved_cfg_hash = str(cfg.compute_hash())
            elif hasattr(cfg, "to_dict"):
                resolved_cfg_hash = canonical_json_sha256(
                    cfg.to_dict(), label="EvalConfigHash"
                )

        return cls(
            eval_id=eval_id,
            model_id=model_id,
            task_type=task_type,
            metrics=metrics,
            dataset_ref=dataset_ref,
            output_schema=output_schema,
            vocabulary=vocabulary,
            preprocessing_hash=preprocessing_hash,
            eval_config_hash=resolved_cfg_hash,
            num_samples=resolved_n,
            generation_id=generation_id,
            metric_specs=metric_specs or {},
            details=details,
        )


@dataclass(frozen=True)
class MetricDiagnostic:
    """Diagnostic evaluation of a single metric value."""

    name: str
    value: float
    direction: MetricDirection | None
    aggregation: str | None
    semantics: str | None
    valid_range: tuple[float | None, float | None]
    is_finite: bool
    in_valid_range: bool
    known_semantics: bool


@dataclass(frozen=True)
class ClassificationDiagnostics:
    """Structured per-class classification diagnostics extracted from evaluation details."""

    num_classes: int
    per_class_precision: tuple[float, ...] | None
    per_class_recall: tuple[float, ...] | None
    per_class_f1: tuple[float, ...] | None
    per_class_accuracy: Mapping[int, float] | None
    per_class_support: tuple[int, ...] | None
    missing_classes: tuple[int, ...]
    imbalance_ratio: float | None
    best_class: int | None
    worst_class: int | None


@dataclass(frozen=True)
class DetectionDiagnostics:
    """Structured detection diagnostics extracted from evaluation details."""

    num_classes: int
    num_images: int
    per_class_ap: Mapping[int, float | None]
    missing_classes: tuple[int, ...]
    best_class: int | None
    worst_class: int | None
    class_ap_spread: float | None
    eval_preset: str | None
    matching_policy: str | None
    ap_mode: str | None


@dataclass(frozen=True)
class SegmentationDiagnostics:
    """Structured semantic segmentation diagnostics extracted from evaluation details."""

    num_classes: int
    class_names: tuple[str, ...] | None
    pixel_accuracy: float
    seg_mean_iou: float
    mean_dice: float
    per_class_iou: Mapping[int, float | None]
    per_class_dice: Mapping[int, float | None]
    missing_classes: tuple[int, ...]
    best_class: int | None
    worst_class: int | None
    valid_pixel_count: int
    confusion_matrix_shape: tuple[int, int] | None


@dataclass(frozen=True)
class RegressionDiagnostics:
    """Structured continuous regression diagnostics extracted from evaluation details."""

    target_dim: int
    target_names: tuple[str, ...] | None
    units: Mapping[str, str]
    mae: float
    mse: float
    rmse: float
    r2: float
    r2_defined: bool
    per_target_mae: tuple[float | None, ...]
    per_target_mse: tuple[float | None, ...]
    per_target_rmse: tuple[float | None, ...]
    per_target_r2: tuple[float | None, ...]
    valid_counts: tuple[int, ...]
    undefined_r2_targets: tuple[int, ...]
    worst_target: int | None


@dataclass(frozen=True)
class CountingDiagnostics:
    """Structured direct object-counting diagnostics extracted from evaluation details."""

    unit: str | None
    count_mae: float
    count_rmse: float
    mean_count_error: float
    zero_scene_mae: float | None
    non_zero_mape: float | None
    num_samples: int
    num_zero_scenes: int


@dataclass(frozen=True)
class EvaluationDiagnosticReport:
    """Immutable diagnostic report for a single evaluation snapshot."""

    eval_id: str
    model_id: str
    task_type: str
    dataset_ref: DatasetReference | None
    eval_config_hash: str | None
    num_samples: int | None
    metric_diagnostics: Mapping[str, MetricDiagnostic]
    classification_diagnostics: ClassificationDiagnostics | None
    detection_diagnostics: DetectionDiagnostics | None
    warnings: tuple[str, ...]
    limitations: tuple[str, ...]
    is_valid: bool
    segmentation_diagnostics: SegmentationDiagnostics | None = None
    regression_diagnostics: RegressionDiagnostics | None = None
    counting_diagnostics: CountingDiagnostics | None = None


@dataclass(frozen=True)
class ModelComparisonEntry:
    """Comparison entry for a single model evaluation relative to the baseline."""

    eval_id: str
    model_id: str
    metric_value: float
    absolute_diff: float
    relative_pct_change: float | None
    outcome: ComparisonOutcome


@dataclass(frozen=True)
class ModelComparisonReport:
    """Immutable compatibility-validated comparison across two or more evaluations."""

    metric_name: str
    metric_spec: MetricSpec
    task_type: str
    baseline_eval_id: str
    entries: tuple[ModelComparisonEntry, ...]
    ranked_eval_ids: tuple[str, ...]
    tie_tolerance: float
    warnings: tuple[str, ...]
    limitations: tuple[str, ...]


@dataclass(frozen=True)
class GeneralizationGapReport:
    """Immutable generalization-gap report pairing compatible train and eval metrics."""

    model_id: str
    task_type: str
    metric_name: str
    metric_spec: MetricSpec
    split_role: str
    final_train_value: float
    eval_value: float
    gap: float
    best_val_epoch: int | None
    best_val_value: float | None
    final_val_epoch: int | None
    final_val_value: float | None
    divergence_signal: Literal["none", "moderate", "strong", "insufficient_evidence"]
    warnings: tuple[str, ...]
    limitations: tuple[str, ...]


def _resolve_metric_spec(
    snapshot: EvaluationSnapshot,
    metric_name: str,
    explicit_spec: MetricSpec | None,
) -> MetricSpec | None:
    if explicit_spec is not None:
        if explicit_spec.name != metric_name:
            raise UVMConfigError(
                f"MetricSpec.name ({explicit_spec.name!r}) mismatches "
                f"metric_name ({metric_name!r})."
            )
        return explicit_spec
    if metric_name in snapshot.metric_specs:
        return snapshot.metric_specs[metric_name]
    return KNOWN_METRIC_SPECS.get(metric_name)


def _analyze_classification_details(
    details: Any,
    *,
    imbalance_ratio_threshold: float,
    warnings: list[str],
) -> ClassificationDiagnostics | None:
    if isinstance(details, EvaluationResult):
        per_cls = MappingProxyType(dict(details.per_class_accuracy))
        best_c = max(per_cls, key=lambda k: per_cls[k]) if per_cls else None
        worst_c = min(per_cls, key=lambda k: per_cls[k]) if per_cls else None
        return ClassificationDiagnostics(
            num_classes=len(per_cls),
            per_class_precision=None,
            per_class_recall=None,
            per_class_f1=None,
            per_class_accuracy=per_cls,
            per_class_support=None,
            missing_classes=(),
            imbalance_ratio=None,
            best_class=best_c,
            worst_class=worst_c,
        )

    required = (
        "num_classes",
        "per_class_precision",
        "per_class_recall",
        "per_class_f1",
        "per_class_support",
    )
    if details is None or not all(hasattr(details, attr) for attr in required):
        return None

    num_c = int(details.num_classes)
    prec = tuple(float(x) for x in details.per_class_precision)
    rec = tuple(float(x) for x in details.per_class_recall)
    f1 = tuple(float(x) for x in details.per_class_f1)
    supp = tuple(int(x) for x in details.per_class_support)
    missing = tuple(i for i, s in enumerate(supp) if s == 0)
    if missing:
        warnings.append(f"Classification evaluation has zero support for classes: {missing}.")

    pos_supp = [s for s in supp if s > 0]
    imb_ratio: float | None = None
    if len(pos_supp) >= 2:
        imb_ratio = float(max(pos_supp)) / float(min(pos_supp))
        if imb_ratio >= imbalance_ratio_threshold:
            warnings.append(
                f"Class imbalance ratio {imb_ratio:.2f} >= {imbalance_ratio_threshold:.2f}."
            )

    present = [i for i, s in enumerate(supp) if s > 0]
    best_c = max(present, key=lambda i: f1[i]) if present else None
    worst_c = min(present, key=lambda i: f1[i]) if present else None
    return ClassificationDiagnostics(
        num_classes=num_c,
        per_class_precision=prec,
        per_class_recall=rec,
        per_class_f1=f1,
        per_class_accuracy=None,
        per_class_support=supp,
        missing_classes=missing,
        imbalance_ratio=imb_ratio,
        best_class=best_c,
        worst_class=worst_c,
    )


def _analyze_detection_details(
    details: Any,
    *,
    warnings: list[str],
) -> DetectionDiagnostics | None:
    required = ("num_classes", "num_images", "per_class_ap")
    if details is None or not all(hasattr(details, attr) for attr in required):
        return None
    per_ap = {int(k): (None if v is None else float(v)) for k, v in details.per_class_ap.items()}
    missing = tuple(sorted(k for k, v in per_ap.items() if v is None))
    if missing:
        warnings.append(f"Detection evaluation has undefined AP for classes: {missing}.")
    valid_cls = [k for k, v in per_ap.items() if v is not None]
    best_c = max(valid_cls, key=lambda k: float(per_ap[k])) if valid_cls else None  # type: ignore[arg-type]
    worst_c = min(valid_cls, key=lambda k: float(per_ap[k])) if valid_cls else None  # type: ignore[arg-type]
    spread = (
        float(per_ap[best_c]) - float(per_ap[worst_c])  # type: ignore[arg-type]
        if best_c is not None and worst_c is not None
        else None
    )
    cfg = getattr(details, "config", None)
    return DetectionDiagnostics(
        num_classes=int(details.num_classes),
        num_images=int(details.num_images),
        per_class_ap=MappingProxyType(per_ap),
        missing_classes=missing,
        best_class=best_c,
        worst_class=worst_c,
        class_ap_spread=spread,
        eval_preset=getattr(cfg, "preset", None) if cfg is not None else None,
        matching_policy=getattr(cfg, "matching_policy", None) if cfg is not None else None,
        ap_mode=getattr(cfg, "ap_mode", None) if cfg is not None else None,
    )


def _analyze_segmentation_details(
    details: Any,
    *,
    vocabulary: ClassVocabulary | None,
    warnings: list[str],
) -> SegmentationDiagnostics | None:
    required = (
        "pixel_accuracy",
        "seg_mean_iou",
        "mean_dice",
        "per_class_iou",
        "per_class_dice",
        "valid_pixel_count",
    )
    if details is None or not all(hasattr(details, attr) for attr in required):
        return None
    per_iou = {
        int(k): (None if v is None else float(v)) for k, v in details.per_class_iou.items()
    }
    per_dice = {
        int(k): (None if v is None else float(v)) for k, v in details.per_class_dice.items()
    }
    missing = tuple(sorted(k for k, v in per_iou.items() if v is None))
    if missing:
        warnings.append(
            f"Segmentation evaluation has absent/unpredicted classes with undefined IoU: {missing}."
        )
    valid_cls = [k for k, v in per_iou.items() if v is not None]
    best_c = max(valid_cls, key=lambda k: float(per_iou[k])) if valid_cls else None  # type: ignore[arg-type]
    worst_c = min(valid_cls, key=lambda k: float(per_iou[k])) if valid_cls else None  # type: ignore[arg-type]
    cm = getattr(details, "confusion_matrix", None)
    cm_shape: tuple[int, int] | None = None
    if cm is not None and hasattr(cm, "shape") and len(cm.shape) == 2:
        cm_shape = (int(cm.shape[0]), int(cm.shape[1]))
    num_classes = len(per_iou) if per_iou else (vocabulary.num_classes if vocabulary else 0)
    return SegmentationDiagnostics(
        num_classes=num_classes,
        class_names=vocabulary.classes if vocabulary is not None else None,
        pixel_accuracy=float(details.pixel_accuracy),
        seg_mean_iou=float(details.seg_mean_iou),
        mean_dice=float(details.mean_dice),
        per_class_iou=MappingProxyType(per_iou),
        per_class_dice=MappingProxyType(per_dice),
        missing_classes=missing,
        best_class=best_c,
        worst_class=worst_c,
        valid_pixel_count=int(details.valid_pixel_count),
        confusion_matrix_shape=cm_shape,
    )


def _analyze_regression_details(
    details: Any,
    *,
    output_schema: OutputSchema | None,
    warnings: list[str],
) -> RegressionDiagnostics | None:
    required = (
        "mae",
        "mse",
        "rmse",
        "r2",
        "r2_defined",
        "per_target_mae",
        "per_target_mse",
        "per_target_rmse",
        "per_target_r2",
        "valid_counts",
    )
    if details is None or not all(hasattr(details, attr) for attr in required):
        return None
    pt_mae = tuple(None if v is None else float(v) for v in details.per_target_mae)
    pt_mse = tuple(None if v is None else float(v) for v in details.per_target_mse)
    pt_rmse = tuple(None if v is None else float(v) for v in details.per_target_rmse)
    pt_r2 = tuple(None if v is None else float(v) for v in details.per_target_r2)
    counts = tuple(int(c) for c in details.valid_counts)
    undef_r2 = tuple(idx for idx, val in enumerate(pt_r2) if val is None)
    if not bool(details.r2_defined):
        warnings.append("Regression R2 is undefined across all targets.")
    elif undef_r2:
        warnings.append(f"Regression R2 is undefined for targets at indices {undef_r2}.")
    valid_dims = [idx for idx, val in enumerate(pt_mae) if val is not None]
    worst_t = max(valid_dims, key=lambda idx: float(pt_mae[idx])) if valid_dims else None  # type: ignore[arg-type]
    target_names = output_schema.fields if output_schema is not None else None
    units = dict(output_schema.units) if output_schema is not None else {}
    return RegressionDiagnostics(
        target_dim=len(pt_mae),
        target_names=target_names,
        units=MappingProxyType(units),
        mae=float(details.mae),
        mse=float(details.mse),
        rmse=float(details.rmse),
        r2=float(details.r2),
        r2_defined=bool(details.r2_defined),
        per_target_mae=pt_mae,
        per_target_mse=pt_mse,
        per_target_rmse=pt_rmse,
        per_target_r2=pt_r2,
        valid_counts=counts,
        undefined_r2_targets=undef_r2,
        worst_target=worst_t,
    )


def _analyze_counting_details(
    details: Any,
    *,
    output_schema: OutputSchema | None,
    warnings: list[str],
) -> CountingDiagnostics | None:
    required = (
        "count_mae",
        "count_rmse",
        "mean_count_error",
        "zero_scene_mae",
        "non_zero_mape",
        "num_samples",
        "num_zero_scenes",
    )
    if details is None or not all(hasattr(details, attr) for attr in required):
        return None
    unit: str | None = None
    if output_schema is not None:
        raw_u = output_schema.metadata.get("unit") or output_schema.units.get("count")
        if isinstance(raw_u, str) and raw_u.strip():
            unit = raw_u
    n_zero = int(details.num_zero_scenes)
    nz_mape = None if details.non_zero_mape is None else float(details.non_zero_mape)
    if n_zero > 0 and nz_mape is None:
        warnings.append("Counting evaluation contains only zero-count scenes; MAPE undefined.")
    return CountingDiagnostics(
        unit=unit,
        count_mae=float(details.count_mae),
        count_rmse=float(details.count_rmse),
        mean_count_error=float(details.mean_count_error),
        zero_scene_mae=None if details.zero_scene_mae is None else float(details.zero_scene_mae),
        non_zero_mape=nz_mape,
        num_samples=int(details.num_samples),
        num_zero_scenes=n_zero,
    )


def analyze_evaluation(
    snapshot: EvaluationSnapshot,
    *,
    min_samples_warning: int = 30,
    imbalance_ratio_threshold: float = 5.0,
) -> EvaluationDiagnosticReport:
    """Analyze a single ``EvaluationSnapshot`` and return an immutable diagnostic report."""
    if not isinstance(snapshot, EvaluationSnapshot):
        raise UVMConfigError(
            f"snapshot must be EvaluationSnapshot, got {type(snapshot).__name__}."
        )
    min_n = validate_positive_int(min_samples_warning, "min_samples_warning")
    if isinstance(imbalance_ratio_threshold, bool) or imbalance_ratio_threshold <= 1.0:
        raise UVMConfigError("imbalance_ratio_threshold must be > 1.0.")

    warnings: list[str] = []
    limitations: list[str] = []
    is_valid = True

    if snapshot.num_samples is None:
        limitations.append("num_samples unavailable; sample-size adequacy could not be verified.")
    elif snapshot.num_samples == 0:
        is_valid = False
        warnings.append("Evaluation ran on 0 samples.")
    elif snapshot.num_samples < min_n:
        warnings.append(
            f"Low evaluation sample count ({snapshot.num_samples} < {min_n}); "
            "metrics may have high variance."
        )

    if snapshot.dataset_ref is None:
        limitations.append("dataset_ref missing; dataset identity and split are unverified.")
    if snapshot.eval_config_hash is None:
        limitations.append(
            "eval_config_hash missing; evaluator configuration provenance unrecorded."
        )

    metric_diags: dict[str, MetricDiagnostic] = {}
    for m_name, m_val in snapshot.metrics.items():
        spec = _resolve_metric_spec(snapshot, m_name, None)
        finite = math.isfinite(m_val)
        if not finite:
            is_valid = False
            warnings.append(f"Metric {m_name!r} is non-finite ({m_val!r}).")

        in_range = True
        v_range: tuple[float | None, float | None] = (None, None)
        if spec is not None:
            v_range = spec.valid_range
            low, high = v_range
            if finite:
                if low is not None and m_val < low:
                    in_range = False
                if high is not None and m_val > high:
                    in_range = False
                if not in_range:
                    is_valid = False
                    warnings.append(
                        f"Metric {m_name!r}={m_val} falls outside valid range {v_range}."
                    )
        else:
            limitations.append(
                f"Metric {m_name!r} has no explicit MetricSpec; direction and range are unknown."
            )

        metric_diags[m_name] = MetricDiagnostic(
            name=m_name,
            value=m_val,
            direction=spec.direction if spec is not None else None,
            aggregation=spec.aggregation if spec is not None else None,
            semantics=spec.semantics if spec is not None else None,
            valid_range=v_range,
            is_finite=finite,
            in_valid_range=in_range,
            known_semantics=spec is not None,
        )

    cls_diag = _analyze_classification_details(
        snapshot.details,
        imbalance_ratio_threshold=imbalance_ratio_threshold,
        warnings=warnings,
    )
    det_diag = _analyze_detection_details(snapshot.details, warnings=warnings)
    seg_diag = _analyze_segmentation_details(
        snapshot.details, vocabulary=snapshot.vocabulary, warnings=warnings
    )
    reg_diag = _analyze_regression_details(
        snapshot.details, output_schema=snapshot.output_schema, warnings=warnings
    )
    cnt_diag = _analyze_counting_details(
        snapshot.details, output_schema=snapshot.output_schema, warnings=warnings
    )
    if (
        cls_diag is None
        and det_diag is None
        and seg_diag is None
        and reg_diag is None
        and cnt_diag is None
    ):
        limitations.append("Detailed per-class metrics unavailable on snapshot.details.")

    return EvaluationDiagnosticReport(
        eval_id=snapshot.eval_id,
        model_id=snapshot.model_id,
        task_type=snapshot.task_type,
        dataset_ref=snapshot.dataset_ref,
        eval_config_hash=snapshot.eval_config_hash,
        num_samples=snapshot.num_samples,
        metric_diagnostics=MappingProxyType(metric_diags),
        classification_diagnostics=cls_diag,
        detection_diagnostics=det_diag,
        warnings=tuple(warnings),
        limitations=tuple(limitations),
        is_valid=is_valid,
        segmentation_diagnostics=seg_diag,
        regression_diagnostics=reg_diag,
        counting_diagnostics=cnt_diag,
    )


def _validate_comparison_compatibility(
    evaluations: Sequence[EvaluationSnapshot],
    *,
    metric_name: str,
    explicit_spec: MetricSpec | None,
) -> tuple[MetricSpec, list[str]]:
    if isinstance(evaluations, (str, bytes)) or not isinstance(evaluations, Sequence):
        raise UVMConfigError("evaluations must be a Sequence[EvaluationSnapshot].")
    if len(evaluations) < 2:
        raise UVMConfigError("compare_evaluations requires at least 2 EvaluationSnapshot objects.")
    for idx, snap in enumerate(evaluations):
        if not isinstance(snap, EvaluationSnapshot):
            raise UVMConfigError(
                f"evaluations[{idx}] must be EvaluationSnapshot, got {type(snap).__name__}."
            )

    ref = evaluations[0]
    warnings: list[str] = []

    # 1. Task type
    for idx, snap in enumerate(evaluations[1:], start=1):
        if snap.task_type != ref.task_type:
            raise UVMDataValidationError(
                f"Incompatible task_type at index {idx}: {ref.task_type!r} vs {snap.task_type!r}."
            )

    # 2. Dataset identity, version, split, content_hash
    if any(s.dataset_ref is None for s in evaluations):
        raise UVMDataValidationError(
            "All compared evaluations must provide dataset_ref for dataset/split compatibility."
        )
    ref_ds = ref.dataset_ref
    assert ref_ds is not None
    for idx, snap in enumerate(evaluations[1:], start=1):
        ds = snap.dataset_ref
        assert ds is not None
        if (
            ds.dataset_name != ref_ds.dataset_name
            or ds.version != ref_ds.version
            or ds.split != ref_ds.split
        ):
            raise UVMDataValidationError(
                f"Incompatible dataset/split at index {idx}: "
                f"({ref_ds.dataset_name!r}, v{ref_ds.version!r}, {ref_ds.split!r}) vs "
                f"({ds.dataset_name!r}, v{ds.version!r}, {ds.split!r})."
            )
        if ref_ds.content_hash != ds.content_hash:
            raise UVMDataValidationError(
                f"Incompatible dataset content_hash at index {idx}: "
                f"{ref_ds.content_hash!r} vs {ds.content_hash!r}."
            )

    # 3. Vocabulary / OutputSchema / Preprocessing / EvalConfig / NumSamples
    if any(s.vocabulary is not None for s in evaluations):
        if any(s.vocabulary is None for s in evaluations):
            raise UVMDataValidationError(
                "Vocabulary compatibility requires all evaluations to declare ClassVocabulary."
            )
        for idx, snap in enumerate(evaluations[1:], start=1):
            if snap.vocabulary != ref.vocabulary:
                raise UVMDataValidationError(
                    f"Incompatible ClassVocabulary or class ordering at index {idx}."
                )

    if any(s.output_schema is not None for s in evaluations):
        if any(s.output_schema is None for s in evaluations):
            raise UVMDataValidationError(
                "OutputSchema compatibility requires all evaluations to declare OutputSchema."
            )
        assert ref.output_schema is not None
        for idx, snap in enumerate(evaluations[1:], start=1):
            assert snap.output_schema is not None
            if snap.output_schema.schema_hash != ref.output_schema.schema_hash:
                raise UVMDataValidationError(
                    f"Incompatible OutputSchema at index {idx}: "
                    f"{ref.output_schema.schema_hash!r} vs {snap.output_schema.schema_hash!r}."
                )

    if any(s.preprocessing_hash is not None for s in evaluations):
        if any(s.preprocessing_hash is None for s in evaluations):
            raise UVMDataValidationError(
                "Preprocessing compatibility requires all evaluations to declare "
                "preprocessing_hash."
            )
        for idx, snap in enumerate(evaluations[1:], start=1):
            if snap.preprocessing_hash != ref.preprocessing_hash:
                raise UVMDataValidationError(
                    f"Incompatible preprocessing_hash at index {idx}: "
                    f"{ref.preprocessing_hash!r} vs {snap.preprocessing_hash!r}."
                )

    if any(s.eval_config_hash is not None for s in evaluations):
        if any(s.eval_config_hash is None for s in evaluations):
            raise UVMDataValidationError(
                "Evaluation config compatibility requires all evaluations to declare "
                "eval_config_hash."
            )
        for idx, snap in enumerate(evaluations[1:], start=1):
            if snap.eval_config_hash != ref.eval_config_hash:
                raise UVMDataValidationError(
                    f"Incompatible eval_config_hash at index {idx}: "
                    f"{ref.eval_config_hash!r} vs {snap.eval_config_hash!r}."
                )

    if any(s.num_samples is not None for s in evaluations):
        if any(s.num_samples is None for s in evaluations):
            raise UVMDataValidationError(
                "Sample-count compatibility requires all evaluations to declare num_samples."
            )
        for idx, snap in enumerate(evaluations[1:], start=1):
            if snap.num_samples != ref.num_samples:
                raise UVMDataValidationError(
                    f"Incompatible num_samples at index {idx}: "
                    f"{ref.num_samples} vs {snap.num_samples}."
                )
        if ref.num_samples is not None and ref.num_samples < 30:
            warnings.append(
                f"Small evaluation sample count (num_samples={ref.num_samples}); "
                "observed differences may not be statistically significant."
            )

    # 4. Metric presence, finiteness, and semantic spec consistency
    resolved_specs: list[MetricSpec] = []
    for idx, snap in enumerate(evaluations):
        if metric_name not in snap.metrics:
            raise UVMDataValidationError(
                f"Metric {metric_name!r} missing from evaluation {snap.eval_id!r} (index {idx})."
            )
        val = snap.metrics[metric_name]
        if not math.isfinite(val):
            raise UVMNumericalError(
                f"Metric {metric_name!r} in evaluation {snap.eval_id!r} is non-finite ({val!r})."
            )
        spec = _resolve_metric_spec(snap, metric_name, explicit_spec)
        if spec is None:
            raise UVMConfigError(
                f"Metric {metric_name!r} has unknown semantics; pass explicit MetricSpec."
            )
        resolved_specs.append(spec)

    base_spec = resolved_specs[0]
    for idx, spec in enumerate(resolved_specs[1:], start=1):
        if (
            spec.direction != base_spec.direction
            or spec.aggregation != base_spec.aggregation
            or spec.semantics != base_spec.semantics
        ):
            raise UVMConfigError(
                f"Incompatible MetricSpec for {metric_name!r} at index {idx}: "
                f"{base_spec} vs {spec}."
            )

    return base_spec, warnings


def compare_evaluations(
    evaluations: Sequence[EvaluationSnapshot],
    *,
    metric_name: str,
    metric_spec: MetricSpec | None = None,
    tie_tolerance: float = 1e-9,
) -> ModelComparisonReport:
    """Compare two or more compatible ``EvaluationSnapshot``s on ``metric_name``."""
    cleaned_metric = validate_non_empty_str(metric_name, "metric_name")
    if isinstance(tie_tolerance, bool) or not math.isfinite(tie_tolerance) or tie_tolerance < 0.0:
        raise UVMConfigError(f"tie_tolerance must be finite >= 0.0, got {tie_tolerance!r}.")

    spec, warnings = _validate_comparison_compatibility(
        evaluations, metric_name=cleaned_metric, explicit_spec=metric_spec
    )
    baseline = evaluations[0]
    base_val = baseline.metrics[cleaned_metric]

    entries: list[ModelComparisonEntry] = []
    for idx, snap in enumerate(evaluations):
        val = snap.metrics[cleaned_metric]
        diff = val - base_val
        rel_pct: float | None = None
        if abs(base_val) > _DEFAULT_ZERO_DENOM_EPS:
            rel_pct = (diff / abs(base_val)) * 100.0
        if idx == 0:
            outcome: ComparisonOutcome = "baseline"
        elif abs(diff) <= tie_tolerance:
            outcome = "tie"
        elif (spec.direction == "higher_is_better" and diff > tie_tolerance) or (
            spec.direction == "lower_is_better" and diff < -tie_tolerance
        ):
            outcome = "improved"
        else:
            outcome = "regressed"
        entries.append(
            ModelComparisonEntry(
                eval_id=snap.eval_id,
                model_id=snap.model_id,
                metric_value=val,
                absolute_diff=diff,
                relative_pct_change=rel_pct,
                outcome=outcome,
            )
        )

    reverse_sort = spec.direction == "higher_is_better"
    ranked = tuple(
        e.eval_id
        for e in sorted(entries, key=lambda item: item.metric_value, reverse=reverse_sort)
    )
    limitations = (
        "Point-estimate metric differences do not establish statistical significance.",
    )
    return ModelComparisonReport(
        metric_name=cleaned_metric,
        metric_spec=spec,
        task_type=baseline.task_type,
        baseline_eval_id=baseline.eval_id,
        entries=tuple(entries),
        ranked_eval_ids=ranked,
        tie_tolerance=float(tie_tolerance),
        warnings=tuple(warnings),
        limitations=limitations,
    )


def _extract_history_series(
    history: TrainingHistoryProtocol,
    *,
    metric_name: str,
    prefix: Literal["train", "val"],
) -> list[tuple[int, float]]:
    out: list[tuple[int, float]] = []
    for rec in history.epochs:
        val: float | None = None
        if metric_name == "loss":
            val = rec.train_loss if prefix == "train" else rec.val_loss
        elif metric_name == "accuracy":
            val = rec.train_accuracy if prefix == "train" else rec.val_accuracy
        else:
            src_map = rec.train_metrics if prefix == "train" else rec.val_metrics
            if metric_name in src_map:
                val = src_map[metric_name]
        if val is not None:
            out.append((rec.epoch, float(val)))
    return out


def analyze_generalization_gap(
    history: TrainingHistoryProtocol,
    eval_snapshot: EvaluationSnapshot,
    *,
    metric_name: str,
    metric_spec: MetricSpec | None = None,
    split_role: str = "val",
    moderate_gap_threshold: float = 0.05,
    strong_gap_threshold: float = 0.15,
) -> GeneralizationGapReport:
    """Analyze train-to-eval generalization gap for compatible training history & eval."""
    if not isinstance(history, TrainingHistoryProtocol):
        raise UVMConfigError(
            f"history must satisfy TrainingHistoryProtocol, got {type(history).__name__}."
        )
    if not isinstance(eval_snapshot, EvaluationSnapshot):
        raise UVMConfigError(
            f"eval_snapshot must be EvaluationSnapshot, got {type(eval_snapshot).__name__}."
        )
    if len(history.epochs) == 0:
        raise UVMDataValidationError("TrainingHistory contains 0 epochs.")
    cleaned_metric = validate_non_empty_str(metric_name, "metric_name")
    cleaned_role = validate_non_empty_str(split_role, "split_role")
    if cleaned_role == "train":
        raise UVMConfigError("split_role for generalization-gap evaluation cannot be 'train'.")
    if eval_snapshot.dataset_ref is not None and eval_snapshot.dataset_ref.split == "train":
        raise UVMDataValidationError(
            "Cannot compute generalization gap against eval_snapshot on the 'train' split."
        )
    if cleaned_metric not in eval_snapshot.metrics:
        raise UVMDataValidationError(
            f"Metric {cleaned_metric!r} missing from eval_snapshot {eval_snapshot.eval_id!r}."
        )
    eval_val = eval_snapshot.metrics[cleaned_metric]
    if not math.isfinite(eval_val):
        raise UVMNumericalError(
            f"eval_snapshot metric {cleaned_metric!r} is non-finite ({eval_val!r})."
        )

    spec = _resolve_metric_spec(eval_snapshot, cleaned_metric, metric_spec)
    if spec is None:
        raise UVMConfigError(
            f"Metric {cleaned_metric!r} has unknown semantics; pass explicit MetricSpec."
        )

    train_series = _extract_history_series(history, metric_name=cleaned_metric, prefix="train")
    if not train_series:
        raise UVMDataValidationError(
            f"TrainingHistory does not contain training metric {cleaned_metric!r}."
        )
    val_series = _extract_history_series(history, metric_name=cleaned_metric, prefix="val")

    final_train_val = train_series[-1][1]
    gap = eval_val - final_train_val

    best_val_epoch: int | None = None
    best_val_val: float | None = None
    final_val_epoch: int | None = None
    final_val_val: float | None = None
    if val_series:
        final_val_epoch, final_val_val = val_series[-1]
        best_pair = (
            max(val_series, key=lambda p: p[1])
            if spec.direction == "higher_is_better"
            else min(val_series, key=lambda p: p[1])
        )
        best_val_epoch, best_val_val = best_pair

    warnings: list[str] = []
    limitations: list[str] = [
        "TrainingHistory does not record dataset_ref or output_schema hashes; "
        "compatibility with eval_snapshot is assumed from matching model_id and metric_name.",
        "A train-to-eval gap alone does not prove overfitting without confirming "
        "validation-curve divergence or data-distribution equivalence.",
    ]
    if eval_snapshot.num_samples is not None and eval_snapshot.num_samples < 30:
        warnings.append(
            f"Small evaluation sample count ({eval_snapshot.num_samples}); gap estimate is noisy."
        )

    # Degradation relative to train in the metric's unfavorable direction
    degradation = -gap if spec.direction == "higher_is_better" else gap
    if not val_series or (eval_snapshot.num_samples is not None and eval_snapshot.num_samples < 10):
        signal: Literal["none", "moderate", "strong", "insufficient_evidence"] = (
            "insufficient_evidence"
        )
    elif degradation >= strong_gap_threshold:
        signal = "strong"
    elif degradation >= moderate_gap_threshold:
        signal = "moderate"
    else:
        signal = "none"

    return GeneralizationGapReport(
        model_id=eval_snapshot.model_id,
        task_type=eval_snapshot.task_type,
        metric_name=cleaned_metric,
        metric_spec=spec,
        split_role=cleaned_role,
        final_train_value=final_train_val,
        eval_value=eval_val,
        gap=gap,
        best_val_epoch=best_val_epoch,
        best_val_value=best_val_val,
        final_val_epoch=final_val_epoch,
        final_val_value=final_val_val,
        divergence_signal=signal,
        warnings=tuple(warnings),
        limitations=tuple(limitations),
    )


__all__ = [
    "KNOWN_METRIC_SPECS",
    "ClassificationDiagnostics",
    "ComparisonOutcome",
    "DetectionDiagnostics",
    "EvaluationDiagnosticReport",
    "EvaluationSnapshot",
    "GeneralizationGapReport",
    "MetricDiagnostic",
    "MetricDirection",
    "MetricSpec",
    "ModelComparisonEntry",
    "ModelComparisonReport",
    "analyze_evaluation",
    "analyze_generalization_gap",
    "compare_evaluations",
]
