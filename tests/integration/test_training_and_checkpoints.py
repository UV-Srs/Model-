"""Integration tests for training loop, evaluation, checkpoints, and model independence."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from uvm.core import UVMCheckpointError, UVMModule, generate_model_id, set_seed
from uvm.evaluation import evaluate_classifier
from uvm.layers import CrossEntropyLoss, Flatten, Linear, ReLU, Sequential
from uvm.training import (
    Adam,
    Trainer,
    load_checkpoint,
    save_checkpoint,
    save_independent_model,
)


def _make_mlp(hidden_dim: int = 16) -> tuple[UVMModule, dict[str, int]]:
    cfg = {"in_dim": 8, "hidden_dim": hidden_dim, "num_classes": 3}
    model = Sequential(
        Flatten(),
        Linear(8, hidden_dim),
        ReLU(),
        Linear(hidden_dim, 3),
    )
    return model, cfg


def _synthetic_batches(seed: int = 7) -> list[tuple[torch.Tensor, torch.Tensor]]:
    set_seed(seed)
    centers = torch.tensor(
        [
            [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(4):
        y = torch.arange(3).repeat_interleave(8)
        x = centers[y] + 0.15 * torch.randn(24, 8)
        batches.append((x, y))
    return batches


@pytest.mark.integration
def test_trainer_evaluator_and_checkpoint_prediction_equivalence(tmp_path: Path) -> None:
    set_seed(42)
    train_data = _synthetic_batches(seed=10)
    val_data = _synthetic_batches(seed=99)

    model, arch_cfg = _make_mlp(hidden_dim=16)
    criterion = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=0.05)
    trainer = Trainer(model, criterion, optimizer, device="cpu")

    history = trainer.fit(train_data, epochs=12, val_loader=val_data)
    assert len(history) == 12
    assert history[-1].train_loss < history[0].train_loss
    assert history[-1].val_accuracy is not None
    assert history[-1].val_accuracy > 0.9

    eval_before = evaluate_classifier(model, criterion, val_data, device="cpu")
    probe_x = val_data[0][0]
    model.eval()
    with torch.no_grad():
        preds_before = model(probe_x)

    ckpt_path = tmp_path / "ckpt.pt"
    model_id = generate_model_id("cls", "tiny_mlp")
    save_checkpoint(
        ckpt_path,
        model,
        model_id=model_id,
        task="classification",
        architecture_name="tiny_mlp",
        architecture_config=arch_cfg,
        optimizer=optimizer,
        epoch=12,
        metrics={"val_accuracy": eval_before.accuracy},
    )

    reloaded, _ = _make_mlp(hidden_dim=16)
    reloaded_opt = Adam(reloaded.parameters(), lr=0.05)
    payload = load_checkpoint(
        ckpt_path,
        reloaded,
        optimizer=reloaded_opt,
        expected_architecture_config=arch_cfg,
    )
    assert payload["model_id"] == model_id
    assert payload["epoch"] == 12

    reloaded.eval()
    with torch.no_grad():
        preds_after = reloaded(probe_x)
    assert torch.allclose(preds_before, preds_after, atol=0.0, rtol=0.0)

    eval_after = evaluate_classifier(reloaded, criterion, val_data, device="cpu")
    assert eval_after.accuracy == pytest.approx(eval_before.accuracy)
    assert eval_after.loss == pytest.approx(eval_before.loss)

    # Architecture mismatch must raise UVMCheckpointError
    wrong_model, wrong_cfg = _make_mlp(hidden_dim=32)
    with pytest.raises(UVMCheckpointError):
        load_checkpoint(ckpt_path, wrong_model, expected_architecture_config=wrong_cfg)


@pytest.mark.integration
def test_independent_model_bundles_never_overwrite(tmp_path: Path) -> None:
    model_a, cfg_a = _make_mlp(hidden_dim=16)
    model_b, cfg_b = _make_mlp(hidden_dim=16)
    id_a = generate_model_id("cls", "mlp_a")
    id_b = generate_model_id("cls", "mlp_b")

    dir_a = save_independent_model(
        tmp_path,
        model_a,
        model_id=id_a,
        task="classification",
        architecture_name="mlp_a",
        architecture_config=cfg_a,
        labels={"0": "zero", "1": "one", "2": "two"},
        preprocessing_config={"input_dim": 8},
        training_metadata={"seed": 1},
        evaluation_metrics={"accuracy": 0.9},
    )
    dir_b = save_independent_model(
        tmp_path,
        model_b,
        model_id=id_b,
        task="classification",
        architecture_name="mlp_b",
        architecture_config=cfg_b,
        labels={"0": "zero", "1": "one", "2": "two"},
        preprocessing_config={"input_dim": 8},
        training_metadata={"seed": 2},
        evaluation_metrics={"accuracy": 0.95},
    )

    assert dir_a != dir_b
    for expected_file in (
        "model_config.json",
        "architecture_config.json",
        "labels.json",
        "preprocessing_config.json",
        "training_metadata.json",
        "evaluation_metrics.json",
        "checkpoints/model.pt",
    ):
        assert (dir_a / expected_file).is_file()
        assert (dir_b / expected_file).is_file()

    with pytest.raises(UVMCheckpointError):
        save_independent_model(
            tmp_path,
            model_a,
            model_id=id_a,
            task="classification",
            architecture_name="mlp_a",
            architecture_config=cfg_a,
            labels={"0": "zero"},
            preprocessing_config={},
            training_metadata={},
            evaluation_metrics={},
        )
