"""Unified high-level public API for UVM Trainer v0.1 (``uvm.api``)."""

from __future__ import annotations

from uvm.api.config import (
    API_CONFIG_SCHEMA_VERSION,
    DatasetPreparationConfig,
    EvaluationRunConfig,
    TrainingRunConfig,
    load_config_json,
    save_config_json,
)
from uvm.api.data import PreparedDatasetBundle, prepare_dataset
from uvm.api.evaluation import EvaluationRunResult, compare_models, evaluate_model
from uvm.api.training import TrainingRunResult, train_model

__all__ = [
    "API_CONFIG_SCHEMA_VERSION",
    "DatasetPreparationConfig",
    "EvaluationRunConfig",
    "EvaluationRunResult",
    "PreparedDatasetBundle",
    "TrainingRunConfig",
    "TrainingRunResult",
    "compare_models",
    "evaluate_model",
    "load_config_json",
    "prepare_dataset",
    "save_config_json",
    "train_model",
]
