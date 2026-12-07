"""Structured, dataset-agnostic training history tracking and JSON persistence.

Purpose:
    Track losses, primary & custom scalar metrics, learning rates, and epoch durations
    with strict schema/finiteness validation, structured series export, and atomic save/load.

Public Interfaces:
    ``HISTORY_FORMAT_VERSION``, ``EpochMetrics``, ``TrainingHistory``.

Dependencies:
    ``json``, ``math``, ``os``, ``tempfile``, ``dataclasses``, ``collections.abc``,
    ``pathlib``, ``uvm.core.exceptions``, ``uvm.core.reproducibility``.

Error Conditions:
    Raises ``UVMConfigError`` for inconsistent metric schemas, non-monotonic epochs, or
    invalid types; ``UVMNumericalError`` for NaN/Inf metric values; ``UVMCheckpointError``
    for corrupt or incompatible saved history files.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, overload

from uvm.core.exceptions import UVMCheckpointError, UVMConfigError, UVMNumericalError
from uvm.core.reproducibility import normalize_experiment_config

HISTORY_FORMAT_VERSION = 1


def _validate_finite_scalar(value: float, name: str, *, non_negative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UVMConfigError(f"Metric {name!r} must be numeric, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise UVMNumericalError(f"Non-finite value detected for {name!r}: {value!r}.")
    if non_negative and fval < 0.0:
        raise UVMConfigError(f"Metric {name!r} must be >= 0, got {value!r}.")
    return fval


def _validate_metric_dict(
    metrics: Mapping[str, float] | None,
    section: str,
) -> dict[str, float]:
    if metrics is None:
        return {}
    if not isinstance(metrics, Mapping):
        raise UVMConfigError(
            f"{section} must be a Mapping[str, float], got {type(metrics).__name__}."
        )
    validated: dict[str, float] = {}
    for key, val in metrics.items():
        if not isinstance(key, str) or not key.strip():
            raise UVMConfigError(f"{section} metric key must be a non-empty string, got {key!r}.")
        validated[key] = _validate_finite_scalar(val, f"{section}.{key}")
    return validated


@dataclass(frozen=True)
class EpochMetrics:
    """Metrics and telemetry recorded after completing a training epoch."""

    epoch: int
    train_loss: float
    train_accuracy: float | None = None
    val_loss: float | None = None
    val_accuracy: float | None = None
    learning_rate: float | None = None  # Group-0 LR active at epoch entry (pre-step).
    epoch_duration_seconds: float | None = None
    train_metrics: dict[str, float] = field(default_factory=dict)
    val_metrics: dict[str, float] = field(default_factory=dict)
    custom_metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this epoch record to a JSON-compatible dictionary."""
        return {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "train_accuracy": self.train_accuracy,
            "val_loss": self.val_loss,
            "val_accuracy": self.val_accuracy,
            "learning_rate": self.learning_rate,
            "epoch_duration_seconds": self.epoch_duration_seconds,
            "train_metrics": dict(self.train_metrics),
            "val_metrics": dict(self.val_metrics),
            "custom_metrics": dict(self.custom_metrics),
        }


class TrainingHistory(Sequence[EpochMetrics]):
    """Dataset-agnostic container for per-epoch training history and structured export.

    Implements ``collections.abc.Sequence[EpochMetrics]`` so existing code that inspects
    ``len(history)``, ``history[-1]``, or iterates ``for row in history`` works
    seamlessly alongside ``.to_dict()``, ``.get_series()``, ``.save()``, and ``.load()``.
    """

    def __init__(self, metadata: Mapping[str, Any] | None = None) -> None:
        self._records: list[EpochMetrics] = []
        self.metadata: dict[str, Any] = (
            normalize_experiment_config(metadata) if metadata is not None else {}
        )
        self._expected_has_train_acc: bool | None = None
        self._expected_has_val: bool | None = None
        self._expected_has_lr: bool | None = None
        self._expected_has_duration: bool | None = None
        self._expected_train_keys: frozenset[str] | None = None
        self._expected_val_keys: frozenset[str] | None = None
        self._expected_custom_keys: frozenset[str] | None = None

    def __len__(self) -> int:
        return len(self._records)

    @overload
    def __getitem__(self, index: int) -> EpochMetrics: ...

    @overload
    def __getitem__(self, index: slice) -> list[EpochMetrics]: ...

    def __getitem__(self, index: int | slice) -> EpochMetrics | list[EpochMetrics]:
        return self._records[index]

    def __iter__(self) -> Iterator[EpochMetrics]:
        return iter(self._records)

    @property
    def epochs(self) -> tuple[EpochMetrics, ...]:
        """Return an immutable snapshot tuple of recorded epoch entries."""
        return tuple(self._records)

    def latest(self) -> EpochMetrics | None:
        """Return the most recent ``EpochMetrics``, or ``None`` if empty."""
        return self._records[-1] if self._records else None

    def record(
        self,
        epoch: int,
        *,
        train_loss: float,
        train_accuracy: float | None = None,
        val_loss: float | None = None,
        val_accuracy: float | None = None,
        learning_rate: float | None = None,
        epoch_duration_seconds: float | None = None,
        train_metrics: Mapping[str, float] | None = None,
        val_metrics: Mapping[str, float] | None = None,
        custom_metrics: Mapping[str, float] | None = None,
    ) -> EpochMetrics:
        """Validate and append one epoch of training, validation, and custom metrics."""
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch <= 0:
            raise UVMConfigError(f"epoch must be a positive integer, got {epoch!r}.")
        if self._records and epoch <= self._records[-1].epoch:
            raise UVMConfigError(
                "Epoch numbers must strictly increase: "
                f"got {epoch} after {self._records[-1].epoch}."
            )

        t_loss = _validate_finite_scalar(train_loss, "train_loss")
        t_metrics = _validate_metric_dict(train_metrics, "train_metrics")
        v_metrics = _validate_metric_dict(val_metrics, "val_metrics")
        c_metrics = _validate_metric_dict(custom_metrics, "custom_metrics")

        t_acc: float | None = None
        if train_accuracy is not None:
            t_acc = _validate_finite_scalar(train_accuracy, "train_accuracy")
            t_metrics.setdefault("accuracy", t_acc)
        elif "accuracy" in t_metrics:
            t_acc = t_metrics["accuracy"]

        v_loss: float | None = None
        if val_loss is not None:
            v_loss = _validate_finite_scalar(val_loss, "val_loss")

        v_acc: float | None = None
        if val_accuracy is not None:
            v_acc = _validate_finite_scalar(val_accuracy, "val_accuracy")
            v_metrics.setdefault("accuracy", v_acc)
        elif "accuracy" in v_metrics:
            v_acc = v_metrics["accuracy"]

        if (v_loss is None) != (v_acc is None) and v_loss is not None and not v_metrics:
            # Allowing val_loss without val_accuracy for non-accuracy tasks is valid;
            # only enforce consistency across epochs.
            pass

        lr_val: float | None = None
        if learning_rate is not None:
            lr_val = _validate_finite_scalar(learning_rate, "learning_rate", non_negative=True)

        dur_val: float | None = None
        if epoch_duration_seconds is not None:
            dur_val = _validate_finite_scalar(
                epoch_duration_seconds, "epoch_duration_seconds", non_negative=True
            )

        has_train_acc = t_acc is not None
        has_val = v_loss is not None
        has_lr = lr_val is not None
        has_dur = dur_val is not None
        t_keys = frozenset(t_metrics.keys())
        v_keys = frozenset(v_metrics.keys())
        c_keys = frozenset(c_metrics.keys())

        if not self._records:
            self._expected_has_train_acc = has_train_acc
            self._expected_has_val = has_val
            self._expected_has_lr = has_lr
            self._expected_has_duration = has_dur
            self._expected_train_keys = t_keys
            self._expected_val_keys = v_keys
            self._expected_custom_keys = c_keys
        else:
            if has_train_acc != self._expected_has_train_acc:
                raise UVMConfigError(
                    f"Inconsistent train_accuracy presence at epoch {epoch}: "
                    f"expected has_train_acc={self._expected_has_train_acc}, got {has_train_acc}."
                )
            if has_val != self._expected_has_val:
                raise UVMConfigError(
                    f"Inconsistent val_loss presence at epoch {epoch}: "
                    f"expected has_val={self._expected_has_val}, got {has_val}."
                )
            if has_lr != self._expected_has_lr:
                raise UVMConfigError(
                    f"Inconsistent learning_rate presence at epoch {epoch}: "
                    f"expected has_lr={self._expected_has_lr}, got {has_lr}."
                )
            if has_dur != self._expected_has_duration:
                raise UVMConfigError(
                    f"Inconsistent epoch_duration_seconds presence at epoch {epoch}: "
                    f"expected has_duration={self._expected_has_duration}, got {has_dur}."
                )
            if t_keys != self._expected_train_keys:
                raise UVMConfigError(
                    f"Inconsistent train_metrics keys at epoch {epoch}: "
                    f"expected {sorted(self._expected_train_keys or ())}, got {sorted(t_keys)}."
                )
            if v_keys != self._expected_val_keys:
                raise UVMConfigError(
                    f"Inconsistent val_metrics keys at epoch {epoch}: "
                    f"expected {sorted(self._expected_val_keys or ())}, got {sorted(v_keys)}."
                )
            if c_keys != self._expected_custom_keys:
                raise UVMConfigError(
                    f"Inconsistent custom_metrics keys at epoch {epoch}: "
                    f"expected {sorted(self._expected_custom_keys or ())}, got {sorted(c_keys)}."
                )

        entry = EpochMetrics(
            epoch=epoch,
            train_loss=t_loss,
            train_accuracy=t_acc,
            val_loss=v_loss,
            val_accuracy=v_acc,
            learning_rate=lr_val,
            epoch_duration_seconds=dur_val,
            train_metrics=t_metrics,
            val_metrics=v_metrics,
            custom_metrics=c_metrics,
        )
        self._records.append(entry)
        return entry

    def get_series(self, metric: str) -> list[float]:
        """Return the per-epoch list of float values for a named metric series."""
        if not self._records:
            raise UVMConfigError("TrainingHistory is empty; no metric series available.")

        if metric in {
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy",
            "learning_rate",
            "epoch_duration_seconds",
        }:
            values: list[float] = []
            for row in self._records:
                raw = getattr(row, metric)
                if raw is None:
                    raise UVMConfigError(
                        f"Metric {metric!r} is missing (None) at epoch {row.epoch}."
                    )
                values.append(float(raw))
            return values

        if metric.startswith("train."):
            key = metric.removeprefix("train.")
            if key in self._records[0].train_metrics:
                return [row.train_metrics[key] for row in self._records]
        elif metric.startswith("val."):
            key = metric.removeprefix("val.")
            if key in self._records[0].val_metrics:
                return [row.val_metrics[key] for row in self._records]
        elif metric.startswith("custom."):
            key = metric.removeprefix("custom.")
            if key in self._records[0].custom_metrics:
                return [row.custom_metrics[key] for row in self._records]
        else:
            if metric in self._records[0].custom_metrics:
                return [row.custom_metrics[metric] for row in self._records]
            if metric in self._records[0].val_metrics:
                return [row.val_metrics[metric] for row in self._records]
            if metric in self._records[0].train_metrics:
                return [row.train_metrics[metric] for row in self._records]

        raise UVMConfigError(f"Metric {metric!r} not found in TrainingHistory.")

    def best_epoch(self, metric: str = "val_loss", mode: str = "min") -> EpochMetrics:
        """Return the ``EpochMetrics`` achieving the best value for ``metric``."""
        if mode not in {"min", "max"}:
            raise UVMConfigError(f"mode must be 'min' or 'max', got {mode!r}.")
        series = self.get_series(metric)
        best_idx = 0
        for idx, val in enumerate(series[1:], start=1):
            if (mode == "min" and val < series[best_idx]) or (
                mode == "max" and val > series[best_idx]
            ):
                best_idx = idx
        return self._records[best_idx]

    def to_dict(self) -> dict[str, Any]:
        """Export the full history into a structured, JSON-serializable dictionary."""
        series: dict[str, list[Any]] = {
            "epoch": [row.epoch for row in self._records],
            "train_loss": [row.train_loss for row in self._records],
        }
        if self._records and self._expected_has_train_acc:
            series["train_accuracy"] = [row.train_accuracy for row in self._records]
        if self._records and self._expected_has_val:
            series["val_loss"] = [row.val_loss for row in self._records]
            if "accuracy" in (self._expected_val_keys or ()):
                series["val_accuracy"] = [row.val_accuracy for row in self._records]
        if self._records and self._expected_has_lr:
            series["learning_rate"] = [row.learning_rate for row in self._records]
        if self._records and self._expected_has_duration:
            series["epoch_duration_seconds"] = [
                row.epoch_duration_seconds for row in self._records
            ]
        for key in sorted(self._expected_train_keys or ()):
            series[f"train.{key}"] = [row.train_metrics[key] for row in self._records]
        for key in sorted(self._expected_val_keys or ()):
            series[f"val.{key}"] = [row.val_metrics[key] for row in self._records]
        for key in sorted(self._expected_custom_keys or ()):
            series[f"custom.{key}"] = [row.custom_metrics[key] for row in self._records]

        return {
            "format_version": HISTORY_FORMAT_VERSION,
            "metadata": dict(self.metadata),
            "num_epochs": len(self._records),
            "epochs": [row.to_dict() for row in self._records],
            "series": series,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TrainingHistory:
        """Reconstruct and validate a ``TrainingHistory`` from a serialized dict."""
        if not isinstance(payload, Mapping):
            raise UVMCheckpointError(
                f"TrainingHistory payload must be a Mapping, got {type(payload).__name__}."
            )
        if payload.get("format_version") != HISTORY_FORMAT_VERSION:
            raise UVMCheckpointError(
                f"Unsupported history format_version {payload.get('format_version')!r}; "
                f"expected {HISTORY_FORMAT_VERSION}."
            )
        raw_metadata = payload.get("metadata", {})
        if not isinstance(raw_metadata, Mapping):
            raise UVMCheckpointError("TrainingHistory payload has invalid 'metadata'.")
        raw_epochs = payload.get("epochs")
        if not isinstance(raw_epochs, list):
            raise UVMCheckpointError("TrainingHistory payload missing valid 'epochs' list.")

        history = cls(metadata=raw_metadata)
        for idx, entry in enumerate(raw_epochs):
            if not isinstance(entry, Mapping):
                raise UVMCheckpointError(
                    f"TrainingHistory epoch entry {idx} must be a Mapping."
                )
            if "epoch" not in entry or "train_loss" not in entry:
                raise UVMCheckpointError(
                    f"TrainingHistory epoch entry {idx} missing required 'epoch' or 'train_loss'."
                )
            try:
                history.record(
                    entry["epoch"],
                    train_loss=entry["train_loss"],
                    train_accuracy=entry.get("train_accuracy"),
                    val_loss=entry.get("val_loss"),
                    val_accuracy=entry.get("val_accuracy"),
                    learning_rate=entry.get("learning_rate"),
                    epoch_duration_seconds=entry.get("epoch_duration_seconds"),
                    train_metrics=entry.get("train_metrics"),
                    val_metrics=entry.get("val_metrics"),
                    custom_metrics=entry.get("custom_metrics"),
                )
            except (UVMConfigError, UVMNumericalError) as exc:
                raise UVMCheckpointError(
                    f"Invalid TrainingHistory entry at index {idx}: {exc}"
                ) from exc
        return history

    def save(self, path: str | Path) -> Path:
        """Atomically save the training history as UTF-8 JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_hist_", suffix=".json", dir=str(target.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, target)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return target

    @classmethod
    def load(cls, path: str | Path) -> TrainingHistory:
        """Load and strictly validate a ``TrainingHistory`` JSON file."""
        target = Path(path)
        if not target.is_file():
            raise UVMCheckpointError(f"TrainingHistory file not found: {target}")
        try:
            with target.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except Exception as exc:
            raise UVMCheckpointError(
                f"Failed to read TrainingHistory JSON {target}: {exc}"
            ) from exc
        return cls.from_dict(payload)
