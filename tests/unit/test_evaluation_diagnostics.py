"""Unit tests for UVM Trainer v0.1 Stage T4 (evaluation diagnostics & comparisons)."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from uvm.core.contracts import TaskEvalResult
from uvm.core.exceptions import UVMConfigError, UVMDataValidationError, UVMNumericalError
from uvm.core.schema import ClassVocabulary, OutputSchema
from uvm.core.specs import DatasetReference
from uvm.evaluation import (
    EvaluationSnapshot,
    MetricSpec,
    analyze_evaluation,
    analyze_generalization_gap,
    compare_evaluations,
)
from uvm.training.history import TrainingHistory
from uvm.vision.metrics import (
    ClassificationMetrics,
    DetectionEvaluationConfig,
    DetectionMetrics,
)


def _ds_ref(
    *,
    name: str = "ppe",
    split: str = "val",
    version: str = "1",
    content_hash: str = "a" * 64,
    num_samples: int = 50,
) -> DatasetReference:
    return DatasetReference(
        dataset_name=name,
        split=split,
        version=version,
        num_samples=num_samples,
        content_hash=content_hash,
    )


def _schema(num_classes: int = 2, task_type: str = "classification") -> OutputSchema:
    return OutputSchema(
        task_type=task_type,
        output_kind="logits" if task_type == "classification" else "detections",
        fields=("logits",) if task_type == "classification" else ("boxes", "scores", "labels"),
        vocabulary=ClassVocabulary([f"c{i}" for i in range(num_classes)]),
    )


def _snap(
    eval_id: str = "eval_1",
    model_id: str = "m1",
    *,
    task_type: str = "classification",
    metrics: dict[str, float] | None = None,
    dataset_ref: DatasetReference | None = None,
    vocabulary: ClassVocabulary | None = None,
    output_schema: OutputSchema | None = None,
    preprocessing_hash: str | None = "p" * 64,
    eval_config_hash: str | None = "e" * 64,
    num_samples: int | None = 50,
    metric_specs: dict[str, MetricSpec] | None = None,
    details: object = None,
) -> EvaluationSnapshot:
    return EvaluationSnapshot(
        eval_id=eval_id,
        model_id=model_id,
        task_type=task_type,
        metrics={"loss": 0.4, "accuracy": 0.85} if metrics is None else metrics,
        dataset_ref=_ds_ref() if dataset_ref is None else dataset_ref,
        vocabulary=ClassVocabulary(("cat", "dog")) if vocabulary is None else vocabulary,
        output_schema=_schema(2, task_type) if output_schema is None else output_schema,
        preprocessing_hash=preprocessing_hash,
        eval_config_hash=eval_config_hash,
        num_samples=num_samples,
        metric_specs=metric_specs or {},
        details=details,
    )


@pytest.mark.unit
def test_analyze_evaluation_classification_detection_and_validity() -> None:
    cls_details = ClassificationMetrics(
        num_classes=3,
        num_samples=12,
        accuracy=0.75,
        per_class_precision=(0.8, 0.7, 0.0),
        per_class_recall=(0.9, 0.6, 0.0),
        per_class_f1=(0.85, 0.65, 0.0),
        per_class_support=(10, 2, 0),
        macro_precision=0.5,
        macro_recall=0.5,
        macro_f1=0.5,
        micro_precision=0.75,
        micro_recall=0.75,
        micro_f1=0.75,
        weighted_precision=0.78,
        weighted_recall=0.75,
        weighted_f1=0.81,
        confusion_matrix=((9, 1, 0), (1, 1, 0), (0, 0, 0)),
    )
    cls_task_res = TaskEvalResult(
        loss=0.35,
        primary_metric_name="accuracy",
        primary_metric_value=0.75,
        metrics={"accuracy": 0.75, "macro_f1": 0.5, "custom_x": 4.2},
        details=cls_details,
    )
    cls_snap = EvaluationSnapshot.from_task_eval_result(
        cls_task_res,
        eval_id="ev_cls",
        model_id="m_cls",
        task_type="classification",
        dataset_ref=_ds_ref(num_samples=12),
    )
    report = analyze_evaluation(cls_snap, min_samples_warning=30, imbalance_ratio_threshold=4.0)
    assert report.is_valid is True
    assert report.classification_diagnostics is not None
    assert report.classification_diagnostics.missing_classes == (2,)
    assert report.classification_diagnostics.imbalance_ratio == pytest.approx(5.0)
    assert report.classification_diagnostics.best_class == 0
    assert report.classification_diagnostics.worst_class == 1
    assert any("Low evaluation sample count" in w for w in report.warnings)
    assert any("zero support" in w for w in report.warnings)
    assert any("imbalance ratio" in w for w in report.warnings)
    assert any("custom_x" in lim for lim in report.limitations)

    # Detection diagnostics
    det_cfg = DetectionEvaluationConfig.coco_style()
    det_details = DetectionMetrics(
        config=det_cfg,
        num_classes=2,
        num_images=40,
        map=0.6,
        map_50=0.8,
        map_by_threshold={0.5: 0.8},
        per_class_ap={0: 0.75, 1: None},
        per_class_ap_by_threshold={0.5: {0: 0.75, 1: None}},
        mean_iou=0.7,
        mean_iou_num_tp=20,
        mean_iou_threshold=0.5,
        per_class_precision_at_mean_iou_thresh={0: 0.8, 1: 0.0},
        per_class_recall_at_mean_iou_thresh={0: 0.9, 1: 0.0},
        per_class_f1_at_mean_iou_thresh={0: 0.85, 1: 0.0},
        per_class_support={0: 5, 1: 0},
    )
    det_snap = EvaluationSnapshot.from_task_eval_result(
        TaskEvalResult(
            loss=0.5,
            primary_metric_name="map",
            primary_metric_value=0.6,
            metrics={"map": 0.6, "map_50": 0.8},
            details=det_details,
        ),
        eval_id="ev_det",
        model_id="m_det",
        task_type="detection",
        dataset_ref=_ds_ref(num_samples=40),
    )
    det_rep = analyze_evaluation(det_snap)
    assert det_rep.is_valid is True
    assert det_rep.detection_diagnostics is not None
    assert det_rep.detection_diagnostics.missing_classes == (1,)
    assert det_rep.detection_diagnostics.eval_preset == "coco_style"

    # Non-finite and out-of-range metrics mark is_valid=False
    bad_snap = _snap(metrics={"loss": float("nan"), "accuracy": 1.25})
    bad_rep = analyze_evaluation(bad_snap)
    assert bad_rep.is_valid is False
    assert bad_rep.metric_diagnostics["loss"].is_finite is False
    assert bad_rep.metric_diagnostics["accuracy"].in_valid_range is False


@pytest.mark.unit
def test_compare_evaluations_rejects_all_incompatible_dimensions() -> None:
    base = _snap(eval_id="base", model_id="m0")

    # 1. Task type
    with pytest.raises(UVMDataValidationError, match="task_type"):
        compare_evaluations([base, _snap(eval_id="c", task_type="detection")], metric_name="loss")

    # 2. Dataset name / version / split / content_hash
    with pytest.raises(UVMDataValidationError, match="dataset/split"):
        compare_evaluations(
            [base, _snap(eval_id="c", dataset_ref=_ds_ref(name="other"))], metric_name="accuracy"
        )
    with pytest.raises(UVMDataValidationError, match="dataset/split"):
        compare_evaluations(
            [base, _snap(eval_id="c", dataset_ref=_ds_ref(version="2"))], metric_name="accuracy"
        )
    with pytest.raises(UVMDataValidationError, match="dataset/split"):
        compare_evaluations(
            [base, _snap(eval_id="c", dataset_ref=_ds_ref(split="test"))], metric_name="accuracy"
        )
    with pytest.raises(UVMDataValidationError, match="content_hash"):
        compare_evaluations(
            [base, _snap(eval_id="c", dataset_ref=_ds_ref(content_hash="b" * 64))],
            metric_name="accuracy",
        )

    # 3. Vocabulary order
    with pytest.raises(UVMDataValidationError, match="ClassVocabulary"):
        compare_evaluations(
            [base, _snap(eval_id="c", vocabulary=ClassVocabulary(("dog", "cat")))],
            metric_name="accuracy",
        )

    # 4. OutputSchema
    with pytest.raises(UVMDataValidationError, match="OutputSchema"):
        compare_evaluations(
            [base, _snap(eval_id="c", output_schema=_schema(3))], metric_name="accuracy"
        )

    # 5. Preprocessing / EvalConfig / NumSamples
    with pytest.raises(UVMDataValidationError, match="preprocessing_hash"):
        compare_evaluations(
            [base, _snap(eval_id="c", preprocessing_hash="z" * 64)], metric_name="accuracy"
        )
    with pytest.raises(UVMDataValidationError, match="eval_config_hash"):
        compare_evaluations(
            [base, _snap(eval_id="c", eval_config_hash="z" * 64)], metric_name="accuracy"
        )
    with pytest.raises(UVMDataValidationError, match="num_samples"):
        compare_evaluations([base, _snap(eval_id="c", num_samples=49)], metric_name="accuracy")

    # 6. Metric direction / aggregation / semantics mismatch
    s1 = _snap(
        eval_id="c1",
        metrics={"custom": 0.5},
        metric_specs={"custom": MetricSpec("custom", "higher_is_better", aggregation="macro")},
    )
    s2 = _snap(
        eval_id="c2",
        metrics={"custom": 0.6},
        metric_specs={"custom": MetricSpec("custom", "lower_is_better", aggregation="macro")},
    )
    s3 = _snap(
        eval_id="c3",
        metrics={"custom": 0.6},
        metric_specs={"custom": MetricSpec("custom", "higher_is_better", aggregation="weighted")},
    )
    with pytest.raises(UVMConfigError, match="Incompatible MetricSpec"):
        compare_evaluations([s1, s2], metric_name="custom")
    with pytest.raises(UVMConfigError, match="Incompatible MetricSpec"):
        compare_evaluations([s1, s3], metric_name="custom")

    # 7. Missing & non-finite metrics
    with pytest.raises(UVMDataValidationError, match="missing"):
        compare_evaluations(
            [base, _snap(eval_id="c", metrics={"loss": 0.3})], metric_name="accuracy"
        )
    with pytest.raises(UVMNumericalError, match="non-finite"):
        compare_evaluations(
            [base, _snap(eval_id="c", metrics={"accuracy": float("inf"), "loss": 0.3})],
            metric_name="accuracy",
        )


@pytest.mark.unit
def test_compare_evaluations_math_ties_zero_denom_and_multi_ranking() -> None:
    # Higher-is-better across 3 models (improved, tie within tol, regressed)
    b = _snap(eval_id="e0", model_id="m0", metrics={"accuracy": 0.80, "loss": 0.50})
    c_imp = _snap(eval_id="e1", model_id="m1", metrics={"accuracy": 0.88, "loss": 0.30})
    c_tie = _snap(eval_id="e2", model_id="m2", metrics={"accuracy": 0.80 + 1e-6, "loss": 0.50})
    c_reg = _snap(eval_id="e3", model_id="m3", metrics={"accuracy": 0.72, "loss": 0.70})

    rep_acc = compare_evaluations(
        [b, c_imp, c_tie, c_reg], metric_name="accuracy", tie_tolerance=1e-4
    )
    assert rep_acc.entries[0].outcome == "baseline"
    assert rep_acc.entries[1].outcome == "improved"
    assert rep_acc.entries[1].relative_pct_change == pytest.approx(10.0)
    assert rep_acc.entries[2].outcome == "tie"
    assert rep_acc.entries[3].outcome == "regressed"
    assert rep_acc.ranked_eval_ids == ("e1", "e2", "e0", "e3")

    # Lower-is-better ranking
    rep_loss = compare_evaluations([b, c_imp, c_reg], metric_name="loss")
    assert rep_loss.entries[1].outcome == "improved"
    assert rep_loss.entries[2].outcome == "regressed"
    assert rep_loss.ranked_eval_ids == ("e1", "e0", "e3")

    # Zero denominator avoids ZeroDivisionError and returns relative_pct_change=None
    z0 = _snap(eval_id="z0", metrics={"loss": 0.0})
    z1 = _snap(eval_id="z1", metrics={"loss": 0.2})
    rep_zero = compare_evaluations([z0, z1], metric_name="loss")
    assert rep_zero.entries[1].relative_pct_change is None
    assert rep_zero.entries[1].outcome == "regressed"


@pytest.mark.unit
def test_analyze_generalization_gap_compatibility_and_signals() -> None:
    history = TrainingHistory()
    history.record(
        epoch=1, train_loss=0.60, train_accuracy=0.70, val_loss=0.65, val_accuracy=0.68
    )
    history.record(
        epoch=2, train_loss=0.30, train_accuracy=0.90, val_loss=0.45, val_accuracy=0.80
    )
    history.record(
        epoch=3, train_loss=0.15, train_accuracy=0.96, val_loss=0.50, val_accuracy=0.78
    )

    eval_snap = _snap(eval_id="ev", model_id="m0", metrics={"loss": 0.50, "accuracy": 0.78})
    gap_acc = analyze_generalization_gap(history, eval_snap, metric_name="accuracy")
    assert gap_acc.final_train_value == pytest.approx(0.96)
    assert gap_acc.eval_value == pytest.approx(0.78)
    assert gap_acc.gap == pytest.approx(-0.18)
    assert gap_acc.best_val_epoch == 2
    assert gap_acc.best_val_value == pytest.approx(0.80)
    assert gap_acc.final_val_epoch == 3
    assert gap_acc.divergence_signal == "strong"

    gap_loss = analyze_generalization_gap(history, eval_snap, metric_name="loss")
    assert gap_loss.best_val_epoch == 2
    assert gap_loss.best_val_value == pytest.approx(0.45)
    assert gap_loss.divergence_signal == "strong"

    # Train split rejected
    with pytest.raises(UVMDataValidationError, match="train"):
        analyze_generalization_gap(
            history, replace(eval_snap, dataset_ref=_ds_ref(split="train")), metric_name="accuracy"
        )

    # Insufficient evidence when num_samples is tiny
    tiny_snap = replace(eval_snap, num_samples=5)
    gap_tiny = analyze_generalization_gap(history, tiny_snap, metric_name="accuracy")
    assert gap_tiny.divergence_signal == "insufficient_evidence"
    assert len(gap_tiny.warnings) >= 1
    assert torch.isfinite(torch.tensor(gap_tiny.gap))
