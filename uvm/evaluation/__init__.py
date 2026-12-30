"""Scientific model evaluation utilities."""

from __future__ import annotations

from uvm.evaluation.diagnostics import (
    KNOWN_METRIC_SPECS,
    ClassificationDiagnostics,
    ComparisonOutcome,
    CountingDiagnostics,
    DetectionDiagnostics,
    EvaluationDiagnosticReport,
    EvaluationSnapshot,
    GeneralizationGapReport,
    MetricDiagnostic,
    MetricDirection,
    MetricSpec,
    ModelComparisonEntry,
    ModelComparisonReport,
    RegressionDiagnostics,
    SegmentationDiagnostics,
    analyze_evaluation,
    analyze_generalization_gap,
    compare_evaluations,
)
from uvm.evaluation.evaluator import EvaluationResult, evaluate_classifier
from uvm.evaluation.tasks import LegacyClassificationTask

__all__ = [
    "KNOWN_METRIC_SPECS",
    "ClassificationDiagnostics",
    "ComparisonOutcome",
    "CountingDiagnostics",
    "DetectionDiagnostics",
    "EvaluationDiagnosticReport",
    "EvaluationResult",
    "EvaluationSnapshot",
    "GeneralizationGapReport",
    "LegacyClassificationTask",
    "MetricDiagnostic",
    "MetricDirection",
    "MetricSpec",
    "ModelComparisonEntry",
    "ModelComparisonReport",
    "RegressionDiagnostics",
    "SegmentationDiagnostics",
    "analyze_evaluation",
    "analyze_generalization_gap",
    "compare_evaluations",
    "evaluate_classifier",
]
