"""Unit tests for LegacyClassificationTask, schema enforcement, and DAG independence."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from uvm.core import (
    ClassVocabulary,
    DeterministicBatchLoader,
    OutputSchema,
    RNGScopedTaskProtocol,
    SchemaAwareTaskProtocol,
    ScopedRNGContext,
    TrainableTaskProtocol,
    UVMConfigError,
    UVMModule,
    UVMShapeError,
)
from uvm.evaluation import LegacyClassificationTask
from uvm.layers import CrossEntropyLoss, Linear


class _TinyLinearClassifier(UVMModule):
    def __init__(self, in_features: int, num_classes: int) -> None:
        super().__init__()
        self.head = Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.head(x)
        return out


@pytest.mark.unit
def test_legacy_classification_task_protocols_and_schema_validation() -> None:
    criterion = CrossEntropyLoss()
    vocab = ClassVocabulary(classes=("zero", "one", "two"))
    valid_schema = OutputSchema(
        task_type="classification",
        output_kind="categorical",
        fields=("logits",),
        vocabulary=vocab,
        schema_version=1,
    )
    rng_ctx = ScopedRNGContext(seed=17, device="cpu")

    task = LegacyClassificationTask(
        criterion,
        output_schema=valid_schema,
        rng_context=rng_ctx,
    )
    assert isinstance(task, TrainableTaskProtocol)
    assert isinstance(task, SchemaAwareTaskProtocol)
    assert isinstance(task, RNGScopedTaskProtocol)
    assert task.output_schema == valid_schema
    assert task.rng_context is rng_ctx

    model_ok = _TinyLinearClassifier(4, 3)
    x = torch.randn(5, 4)
    y = torch.tensor([0, 1, 2, 1, 0], dtype=torch.int64)
    step = task.train_step(model_ok, (x, y))
    assert step.batch_size == 5
    assert step.primary_metric is not None
    eval_res = task.evaluate(model_ok, [(x, y)], torch.device("cpu"))
    assert eval_res.primary_metric_name == "accuracy"

    # Shape mismatch against vocabulary.num_classes fails loudly
    model_bad = _TinyLinearClassifier(4, 5)
    with pytest.raises(UVMShapeError):
        task.train_step(model_bad, (x, y))
    with pytest.raises(UVMShapeError):
        task.evaluate(model_bad, [(x, y)], torch.device("cpu"))

    # Legacy schema-less mode preserves original behavior
    legacy_task = LegacyClassificationTask(criterion)
    assert legacy_task.output_schema is None
    assert legacy_task.train_step(model_bad, (x, y)).batch_size == 5

    # Invalid OutputSchema variants rejected cleanly
    invalid_schemas = [
        OutputSchema(
            task_type="classification",
            output_kind="categorical",
            fields=("logits",),
            vocabulary=vocab,
            schema_version=2,
        ),
        OutputSchema(
            task_type="detection",
            output_kind="categorical",
            fields=("logits",),
            vocabulary=vocab,
        ),
        OutputSchema(
            task_type="classification",
            output_kind="continuous",
            fields=("logits",),
            vocabulary=vocab,
        ),
        OutputSchema(
            task_type="classification",
            output_kind="categorical",
            fields=("probs",),
            vocabulary=vocab,
        ),
        OutputSchema(
            task_type="classification",
            output_kind="categorical",
            fields=("logits",),
            vocabulary=vocab,
            units={"logits": "dimensionless"},
        ),
        OutputSchema(
            task_type="classification",
            output_kind="categorical",
            fields=("logits",),
            vocabulary=None,
        ),
    ]
    for bad_schema in invalid_schemas:
        with pytest.raises(UVMConfigError):
            LegacyClassificationTask(criterion, output_schema=bad_schema)


@pytest.mark.unit
def test_uvm_evaluation_has_no_dependency_on_uvm_training() -> None:
    eval_dir = Path(__file__).resolve().parents[2] / "uvm" / "evaluation"
    for py_file in eval_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("uvm.training"), (
                        f"evaluation/{py_file.name} imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not node.module.startswith("uvm.training"), (
                    f"evaluation/{py_file.name} imports {node.module}"
                )


@pytest.mark.unit
def test_batch_loader_state_dict_and_sampler_advance_epoch() -> None:
    samples = [(torch.full((2,), float(i)), i % 2) for i in range(6)]
    loader_a = DeterministicBatchLoader(samples, batch_size=2, shuffle=True, seed=13)
    loader_a.sampler.advance_epoch(2)
    assert loader_a.sampler.epoch == 2
    saved = loader_a.state_dict()

    loader_b = DeterministicBatchLoader(samples, batch_size=2, shuffle=True, seed=13)
    loader_b.load_state_dict(saved)
    assert loader_b.sampler.epoch == 2
    for b_a, b_b in zip(loader_a, loader_b, strict=True):
        assert torch.equal(b_a[0], b_b[0])
        assert torch.equal(b_a[1], b_b[1])
