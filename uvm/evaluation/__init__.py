"""Scientific model evaluation utilities."""

from __future__ import annotations

from uvm.evaluation.evaluator import EvaluationResult, evaluate_classifier
from uvm.evaluation.tasks import LegacyClassificationTask

__all__ = [
    "EvaluationResult",
    "LegacyClassificationTask",
    "evaluate_classifier",
]
