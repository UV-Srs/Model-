"""Unit tests for UVM Vision v0.3-A3-3 evaluation diagnostics integration."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.schema import ClassVocabulary
from uvm.core.specs import DatasetReference
from uvm.evaluation import (
    KNOWN_METRIC_SPECS,
    CountingDiagnostics,
    EvaluationSnapshot,
    RegressionDiagnostics,
    SegmentationDiagnostics,
    analyze_evaluation,
    compare_evaluations,
)
from uvm.tasks import (
    TargetNormalization,
    build_vision_counting_schema,
    build_vision_regression_schema,
    build_vision_segmentation_schema,
)
from uvm.vision.task_metrics import (
    compute_counting_metrics,
    compute_regression_metrics,
    compute_segmentation_metrics,
)

pytestmark = pytest.mark.unit


def _ds_ref(name: str = "eval_ds") -> DatasetReference:
    return DatasetReference(
        dataset_name=name,
        split="val",
        version="1.0",
        num_samples=4,
        content_hash="b" * 64,
    )


def test_known_metric_specs_contains_all_a3_metrics() -> None:
    expected_higher = ("seg_mean_iou", "mean_dice", "pixel_accuracy", "r2")
    expected_lower = (
        "mae",
        "mse",
        "rmse",
        "count_mae",
        "count_rmse",
        "zero_scene_mae",
        "non_zero_mape",
    )
    for name in expected_higher:
        assert name in KNOWN_METRIC_SPECS
        assert KNOWN_METRIC_SPECS[name].direction == "higher_is_better"
    for name in expected_lower:
        assert name in KNOWN_METRIC_SPECS
        assert KNOWN_METRIC_SPECS[name].direction == "lower_is_better"
    # Signed bias and diagnostic flags must not be registered with monotonic direction
    assert "mean_count_error" not in KNOWN_METRIC_SPECS
    assert "r2_defined" not in KNOWN_METRIC_SPECS


def test_segmentation_diagnostics_absent_class_ignore_and_comparison() -> None:
    vocab = ClassVocabulary(classes=("background", "pipe", "defect"))
    schema = build_vision_segmentation_schema(vocab, ignore_index=255)

    # Independent hand-computed confusion matrix:
    # 2x2 image (class 2 is absent from both GT and preds -> missing_classes=(2,))
    # GT = [[0, 1], [0, 255]], Pred = [[0, 0], [0, 1]]
    # Valid pixels (3): (0,0)->TP0, (0,1)->GT=1,Pred=0 (FN1, FP0), (1,0)->TP0
    # Class 0: TP=2, FP=1, FN=0 -> IoU=2/3, Dice=4/5
    # Class 1: TP=0, FP=0, FN=1 -> IoU=0/1=0.0, Dice=0.0
    # Class 2: absent -> None
    # pixel_acc = 2/3, mean_iou = (2/3 + 0)/2 = 1/3, mean_dice = (4/5 + 0)/2 = 2/5
    preds = torch.tensor([[[0, 0], [0, 1]]], dtype=torch.int64)
    targets = torch.tensor([[[0, 1], [0, 255]]], dtype=torch.int64)
    seg_m = compute_segmentation_metrics(preds, targets, num_classes=3, ignore_index=255)

    snap_a = EvaluationSnapshot(
        eval_id="seg_a",
        model_id="m_a",
        task_type="semantic_segmentation",
        metrics={
            "seg_mean_iou": seg_m.seg_mean_iou,
            "mean_dice": seg_m.mean_dice,
            "pixel_accuracy": seg_m.pixel_accuracy,
        },
        dataset_ref=_ds_ref("seg"),
        output_schema=schema,
        vocabulary=vocab,
        eval_config_hash="c" * 64,
        num_samples=4,
        details=seg_m,
    )
    report = analyze_evaluation(snap_a, min_samples_warning=2)
    assert report.is_valid
    assert isinstance(report.segmentation_diagnostics, SegmentationDiagnostics)
    sd = report.segmentation_diagnostics
    assert sd.class_names == ("background", "pipe", "defect")
    assert sd.missing_classes == (2,)
    assert sd.valid_pixel_count == 3
    assert sd.confusion_matrix_shape == (3, 3)
    assert abs(sd.pixel_accuracy - (2.0 / 3.0)) < 1e-6
    assert abs(sd.seg_mean_iou - (1.0 / 3.0)) < 1e-6
    assert abs(sd.mean_dice - (2.0 / 5.0)) < 1e-6
    assert sd.best_class == 0
    assert sd.worst_class == 1

    # Compare against improved model B (higher seg_mean_iou wins)
    snap_b = EvaluationSnapshot(
        eval_id="seg_b",
        model_id="m_b",
        task_type="semantic_segmentation",
        metrics={"seg_mean_iou": 0.85, "mean_dice": 0.90, "pixel_accuracy": 0.92},
        dataset_ref=_ds_ref("seg"),
        output_schema=schema,
        vocabulary=vocab,
        eval_config_hash="c" * 64,
        num_samples=4,
    )
    cmp_rep = compare_evaluations([snap_a, snap_b], metric_name="seg_mean_iou")
    assert cmp_rep.ranked_eval_ids == ("seg_b", "seg_a")
    assert cmp_rep.entries[1].outcome == "improved"


def test_regression_diagnostics_per_target_denorm_undefined_r2_and_comparison() -> None:
    norm = TargetNormalization(mean=(10.0, 5.0), std=(2.0, 1.0))
    schema = build_vision_regression_schema(
        ("diameter_mm", "wall_mm"),
        units={"diameter_mm": "mm", "wall_mm": "mm"},
        target_normalization=norm,
    )
    # Denormalized predictions vs original targets:
    # Target 0: preds=[12, 14], targets=[10, 14] -> abs err=[2, 0] -> MAE=1.0, MSE=2.0, RMSE=sqrt(2)
    #   mean(targets)=12 -> SS_tot = 4 + 4 = 8, SS_res = 4 -> R2 = 1 - 4/8 = 0.5
    # Target 1: constant target [5, 5], masked out 3rd row -> R2 undefined (None)
    raw_preds = torch.tensor([[1.0, 1.0], [2.0, 0.0], [0.0, 99.0]], dtype=torch.float32)
    denorm_preds = norm.denormalize(raw_preds)
    targets = torch.tensor([[10.0, 5.0], [14.0, 5.0], [10.0, float("nan")]], dtype=torch.float32)
    mask = torch.tensor([[True, True], [True, True], [False, False]], dtype=torch.bool)
    reg_m = compute_regression_metrics(denorm_preds, targets, mask=mask)

    snap_a = EvaluationSnapshot(
        eval_id="reg_a",
        model_id="m_a",
        task_type="regression",
        metrics={"mae": reg_m.mae, "mse": reg_m.mse, "rmse": reg_m.rmse, "r2": reg_m.r2},
        dataset_ref=_ds_ref("reg"),
        output_schema=schema,
        eval_config_hash="d" * 64,
        num_samples=3,
        details=reg_m,
    )
    report = analyze_evaluation(snap_a, min_samples_warning=2)
    assert report.is_valid
    assert isinstance(report.regression_diagnostics, RegressionDiagnostics)
    rd = report.regression_diagnostics
    assert rd.target_names == ("diameter_mm", "wall_mm")
    assert rd.units == {"diameter_mm": "mm", "wall_mm": "mm"}
    assert rd.undefined_r2_targets == (1,)
    assert rd.valid_counts == (2, 2)
    assert abs(rd.per_target_mae[0] - 1.0) < 1e-6  # type: ignore[operator]
    assert abs(rd.per_target_r2[0] - 0.5) < 1e-6  # type: ignore[operator]
    assert rd.per_target_r2[1] is None

    # Compare regression snapshots: lower MAE is better
    snap_b = EvaluationSnapshot(
        eval_id="reg_b",
        model_id="m_b",
        task_type="regression",
        metrics={"mae": 0.2, "mse": 0.05, "rmse": 0.22, "r2": 0.9},
        dataset_ref=_ds_ref("reg"),
        output_schema=schema,
        eval_config_hash="d" * 64,
        num_samples=3,
    )
    cmp_rep = compare_evaluations([snap_a, snap_b], metric_name="mae")
    assert cmp_rep.ranked_eval_ids == ("reg_b", "reg_a")
    assert cmp_rep.entries[1].outcome == "improved"


def test_counting_diagnostics_zero_scenes_invalid_and_import_boundaries() -> None:
    schema = build_vision_counting_schema(unit="pipes")
    # Independent calculation: preds=[0.5, 3.0], targets=[0.0, 4.0]
    # errors = [0.5, -1.0] -> MAE=0.75, RMSE=sqrt((0.25+1.0)/2)=sqrt(0.625), MCE=-0.25
    # zero_scene_mae = 0.5, non_zero_mape = 1.0/4.0 = 0.25
    cnt_m = compute_counting_metrics(
        torch.tensor([0.5, 3.0], dtype=torch.float32),
        torch.tensor([0.0, 4.0], dtype=torch.float32),
    )
    snap = EvaluationSnapshot(
        eval_id="cnt_a",
        model_id="m_c",
        task_type="counting",
        metrics={
            "count_mae": cnt_m.count_mae,
            "count_rmse": cnt_m.count_rmse,
            "mean_count_error": cnt_m.mean_count_error,
            "zero_scene_mae": float(cnt_m.zero_scene_mae or 0.0),
            "non_zero_mape": float(cnt_m.non_zero_mape or 0.0),
        },
        dataset_ref=_ds_ref("cnt"),
        output_schema=schema,
        eval_config_hash="e" * 64,
        num_samples=2,
        details=cnt_m,
    )
    report = analyze_evaluation(snap, min_samples_warning=2)
    assert report.is_valid
    assert isinstance(report.counting_diagnostics, CountingDiagnostics)
    cd = report.counting_diagnostics
    assert cd.unit == "pipes"
    assert abs(cd.count_mae - 0.75) < 1e-6
    assert abs(cd.count_rmse - (0.625**0.5)) < 1e-6
    assert abs(cd.mean_count_error - (-0.25)) < 1e-6
    assert cd.num_zero_scenes == 1

    # Invalid zero-sample & out-of-range metric flagged
    bad_snap = EvaluationSnapshot(
        eval_id="bad",
        model_id="m_bad",
        task_type="counting",
        metrics={"count_mae": -0.5},
        num_samples=0,
    )
    bad_report = analyze_evaluation(bad_snap)
    assert not bad_report.is_valid

    # Cross-task comparison rejected
    seg_snap = EvaluationSnapshot(
        eval_id="seg",
        model_id="m_s",
        task_type="semantic_segmentation",
        metrics={"count_mae": 0.1},
        dataset_ref=_ds_ref("cnt"),
    )
    with pytest.raises(UVMDataValidationError, match="Incompatible task_type"):
        compare_evaluations([snap, seg_snap], metric_name="count_mae")

    # Import boundary protection via AST
    import uvm.evaluation.diagnostics as diag_mod

    tree = ast.parse(Path(diag_mod.__file__).read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.append(node.module)
    for forbidden in ("uvm.vision", "uvm.tasks", "uvm.instances", "uvm.data", "uvm.api"):
        assert not any(m == forbidden or m.startswith(f"{forbidden}.") for m in imported)


def test_counting_all_zero_scenes_and_no_misleading_bias_ranking() -> None:
    schema = build_vision_counting_schema(unit="pipes")
    cnt_m = compute_counting_metrics(
        torch.tensor([0.5, 1.5], dtype=torch.float32),
        torch.tensor([0.0, 0.0], dtype=torch.float32),
    )
    snap_a = EvaluationSnapshot(
        eval_id="cnt_zero_a",
        model_id="m_za",
        task_type="counting",
        metrics={
            "count_mae": cnt_m.count_mae,
            "count_rmse": cnt_m.count_rmse,
            "mean_count_error": cnt_m.mean_count_error,
        },
        dataset_ref=_ds_ref("cnt_zero"),
        output_schema=schema,
        eval_config_hash="f" * 64,
        num_samples=2,
        details=cnt_m,
    )
    report = analyze_evaluation(snap_a, min_samples_warning=2)
    assert report.is_valid
    assert isinstance(report.counting_diagnostics, CountingDiagnostics)
    cd = report.counting_diagnostics
    assert cd.num_zero_scenes == cd.num_samples == 2
    assert cd.non_zero_mape is None
    assert abs(cd.count_mae - 1.0) < 1e-6
    assert abs(cd.count_rmse - (((0.25 + 2.25) / 2.0) ** 0.5)) < 1e-6
    assert abs(cd.mean_count_error - 1.0) < 1e-6
    assert any("only zero-count scenes" in w for w in report.warnings)
    assert report.metric_diagnostics["mean_count_error"].known_semantics is False
    assert report.metric_diagnostics["mean_count_error"].direction is None

    snap_b = EvaluationSnapshot(
        eval_id="cnt_zero_b",
        model_id="m_zb",
        task_type="counting",
        metrics={"count_mae": 0.2, "count_rmse": 0.2, "mean_count_error": -0.2},
        dataset_ref=_ds_ref("cnt_zero"),
        output_schema=schema,
        eval_config_hash="f" * 64,
        num_samples=2,
    )
    with pytest.raises(UVMConfigError, match="MetricSpec"):
        compare_evaluations([snap_a, snap_b], metric_name="mean_count_error")
    cmp_mae = compare_evaluations([snap_a, snap_b], metric_name="count_mae")
    assert cmp_mae.ranked_eval_ids == ("cnt_zero_b", "cnt_zero_a")


def test_regression_all_undefined_r2_and_comparison() -> None:
    schema = build_vision_regression_schema(
        ("diameter_mm", "wall_mm"),
        units={"diameter_mm": "mm", "wall_mm": "mm"},
    )
    reg_m = compute_regression_metrics(
        torch.tensor([[11.0, 4.5], [9.0, 5.5]], dtype=torch.float32),
        torch.tensor([[10.0, 5.0], [10.0, 5.0]], dtype=torch.float32),
    )
    snap_a = EvaluationSnapshot(
        eval_id="reg_undef_a",
        model_id="m_ua",
        task_type="regression",
        metrics={
            "mae": reg_m.mae,
            "mse": reg_m.mse,
            "rmse": reg_m.rmse,
            "r2": reg_m.r2,
            "r2_defined": 0.0,
        },
        dataset_ref=_ds_ref("reg_undef"),
        output_schema=schema,
        eval_config_hash="1" * 64,
        num_samples=2,
        details=reg_m,
    )
    report = analyze_evaluation(snap_a, min_samples_warning=2)
    assert report.is_valid
    assert isinstance(report.regression_diagnostics, RegressionDiagnostics)
    rd = report.regression_diagnostics
    assert rd.r2_defined is False
    assert rd.target_names == ("diameter_mm", "wall_mm")
    assert rd.undefined_r2_targets == (0, 1)
    assert rd.per_target_r2 == (None, None)
    assert any("R2 is undefined across all targets" in w for w in report.warnings)
    assert report.metric_diagnostics["r2_defined"].known_semantics is False
    assert report.metric_diagnostics["r2_defined"].direction is None

    snap_b = EvaluationSnapshot(
        eval_id="reg_undef_b",
        model_id="m_ub",
        task_type="regression",
        metrics={"mae": 0.1, "mse": 0.02, "rmse": 0.14, "r2": 0.85, "r2_defined": 1.0},
        dataset_ref=_ds_ref("reg_undef"),
        output_schema=schema,
        eval_config_hash="1" * 64,
        num_samples=2,
    )
    with pytest.raises(UVMConfigError, match="MetricSpec"):
        compare_evaluations([snap_a, snap_b], metric_name="r2_defined")
    cmp_r2 = compare_evaluations([snap_a, snap_b], metric_name="r2")
    assert cmp_r2.ranked_eval_ids == ("reg_undef_b", "reg_undef_a")
