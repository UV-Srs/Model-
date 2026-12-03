"""Training, optimization, evaluation, and checkpointing subsystem."""

from __future__ import annotations

from uvm.layers.losses import CrossEntropyLoss
from uvm.training.checkpoint import (
    CHECKPOINT_FORMAT_VERSION,
    compute_config_hash,
    load_checkpoint,
    save_checkpoint,
    save_independent_model,
)
from uvm.training.optimizers import SGD, Adam, Optimizer
from uvm.training.trainer import EpochMetrics, Trainer, train_one_epoch

__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "Adam",
    "CrossEntropyLoss",
    "EpochMetrics",
    "Optimizer",
    "SGD",
    "Trainer",
    "compute_config_hash",
    "load_checkpoint",
    "save_checkpoint",
    "save_independent_model",
    "train_one_epoch",
]
