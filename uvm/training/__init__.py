"""Training, optimization, scheduling, clipping, history, callbacks, and checkpointing."""

from __future__ import annotations

from uvm.layers.losses import CrossEntropyLoss
from uvm.training.callbacks import (
    BatchMetrics,
    Callback,
    CallbackContext,
    CallbackList,
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    ProgressLogger,
)
from uvm.training.checkpoint import (
    CHECKPOINT_FORMAT_VERSION,
    SUPPORTED_CHECKPOINT_FORMAT_VERSIONS,
    compute_config_hash,
    load_checkpoint,
    save_checkpoint,
    save_independent_model,
)
from uvm.training.clipping import (
    GradNormStats,
    GradValueStats,
    clip_grad_norm_,
    clip_grad_value_,
)
from uvm.training.history import HISTORY_FORMAT_VERSION, EpochMetrics, TrainingHistory
from uvm.training.optimizers import SGD, Adam, AdamW, Optimizer
from uvm.training.schedulers import (
    CosineAnnealingLR,
    ExponentialLR,
    LinearLR,
    LRScheduler,
    MultiStepLR,
    StepLR,
    WarmupLRScheduler,
)
from uvm.training.trainer import Trainer, train_one_epoch

__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "HISTORY_FORMAT_VERSION",
    "SUPPORTED_CHECKPOINT_FORMAT_VERSIONS",
    "Adam",
    "AdamW",
    "BatchMetrics",
    "Callback",
    "CallbackContext",
    "CallbackList",
    "CosineAnnealingLR",
    "CrossEntropyLoss",
    "EarlyStopping",
    "EpochMetrics",
    "ExponentialLR",
    "GradNormStats",
    "GradValueStats",
    "LRScheduler",
    "LearningRateMonitor",
    "LinearLR",
    "ModelCheckpoint",
    "MultiStepLR",
    "Optimizer",
    "ProgressLogger",
    "SGD",
    "StepLR",
    "Trainer",
    "TrainingHistory",
    "WarmupLRScheduler",
    "clip_grad_norm_",
    "clip_grad_value_",
    "compute_config_hash",
    "load_checkpoint",
    "save_checkpoint",
    "save_independent_model",
    "train_one_epoch",
]
