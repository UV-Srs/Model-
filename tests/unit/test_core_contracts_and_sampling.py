"""Unit tests for core task contracts, recursive batch transfer, and deterministic sampling."""

from __future__ import annotations

from collections import namedtuple
from typing import Any

import pytest
import torch

from uvm.core import (
    LOSS_REDUCTION_MODES,
    DeterministicBatchLoader,
    DeterministicEpochSampler,
    TaskEvalResult,
    TaskStepResult,
    TrainableTaskProtocol,
    UVMCheckpointError,
    UVMConfigError,
    UVMModule,
    UVMNumericalError,
    collate_batch,
    get_rng_state,
    move_batch_to_device,
    set_seed,
)

_NamedSample = namedtuple("_NamedSample", ["image", "meta"])


class _ValidDummyTask:
    task_name = "dummy_vision"

    def move_batch_to_device(self, batch: Any, device: torch.device) -> Any:
        return move_batch_to_device(batch, device)

    def train_step(self, model: UVMModule, batch: Any) -> TaskStepResult:
        loss = torch.tensor(0.5, requires_grad=True)
        return TaskStepResult(loss=loss, batch_size=2, primary_metric=None, metrics={"aux": 1.0})

    def evaluate(
        self, model: UVMModule, dataloader: Any, device: torch.device
    ) -> TaskEvalResult:
        return TaskEvalResult(
            loss=0.4,
            primary_metric_name="mAP50",
            primary_metric_value=0.75,
            metrics={"mAP50": 0.75, "mIoU": 0.6},
        )


class _BrokenTask:
    task_name = "missing_eval"


@pytest.mark.unit
def test_task_contracts_validation_and_protocol_conformance() -> None:
    assert LOSS_REDUCTION_MODES == ("mean", "sum", "step_mean", "none")
    assert isinstance(_ValidDummyTask(), TrainableTaskProtocol)
    assert not isinstance(_BrokenTask(), TrainableTaskProtocol)

    step = TaskStepResult(
        loss=torch.tensor(1.25),
        batch_size=4,
        primary_metric=None,
        metrics={"loss_cls": 0.75, "loss_box": 0.5},
        loss_reduction="mean",
    )
    assert step.primary_metric is None
    assert step.metrics == {"loss_cls": 0.75, "loss_box": 0.5}

    eval_res = TaskEvalResult(
        loss=0.3,
        primary_metric_name="mAP50",
        primary_metric_value=0.82,
        metrics={"mAP50": 0.82},
    )
    assert eval_res.primary_metric_name == "mAP50"

    # Invalid step results fail loudly
    with pytest.raises(UVMConfigError):
        TaskStepResult(loss=1.0, batch_size=2)  # type: ignore[arg-type]
    with pytest.raises(UVMConfigError):
        TaskStepResult(loss=torch.tensor([1.0, 2.0]), batch_size=2)
    with pytest.raises(UVMConfigError):
        TaskStepResult(loss=torch.tensor(1), batch_size=2)  # integer loss
    with pytest.raises(UVMNumericalError):
        TaskStepResult(loss=torch.tensor(float("nan")), batch_size=2)
    with pytest.raises(UVMConfigError):
        TaskStepResult(loss=torch.tensor(1.0), batch_size=-1)
    with pytest.raises(UVMConfigError):
        TaskStepResult(loss=torch.tensor(1.0), batch_size=2, loss_reduction="invalid")
    with pytest.raises(UVMNumericalError):
        TaskStepResult(loss=torch.tensor(1.0), batch_size=2, metrics={"x": float("inf")})

    with pytest.raises(UVMConfigError):
        TaskEvalResult(loss=0.1, primary_metric_name=" ", primary_metric_value=0.5)
    with pytest.raises(UVMNumericalError):
        TaskEvalResult(loss=float("nan"), primary_metric_name="mAP50", primary_metric_value=0.5)


@pytest.mark.unit
def test_move_batch_to_device_recursive_structures(device: torch.device) -> None:
    nested = {
        "images": torch.randn(2, 3, 4, 4),
        "targets": [
            {"boxes": torch.zeros(3, 4), "labels": torch.tensor([1, 0, 2])},
            {"boxes": torch.ones(1, 4), "labels": torch.tensor([0])},
        ],
        "pair": (torch.tensor([1.0, 2.0]), "metadata_tag", 42),
        "named": _NamedSample(image=torch.ones(2, 2), meta={"id": "img_1"}),
        "flag": None,
    }
    moved = move_batch_to_device(nested, device)

    assert moved["images"].device == device
    assert moved["targets"][0]["boxes"].device == device
    assert moved["targets"][1]["labels"].device == device
    assert isinstance(moved["pair"], tuple)
    assert moved["pair"][0].device == device
    assert moved["pair"][1] == "metadata_tag"
    assert moved["pair"][2] == 42
    assert isinstance(moved["named"], _NamedSample)
    assert moved["named"].image.device == device
    assert moved["named"].meta == {"id": "img_1"}
    assert moved["flag"] is None


@pytest.mark.unit
def test_deterministic_epoch_sampler_and_batch_loader() -> None:
    set_seed(111)
    rng_before = get_rng_state()["torch_cpu_rng_state"]

    sampler = DeterministicEpochSampler(10, shuffle=True, seed=77, epoch=0, drop_last=False)
    e0_first = sampler.indices_for_epoch(0)
    e0_second = sampler.indices_for_epoch(0)
    e1 = sampler.indices_for_epoch(1)
    assert e0_first == e0_second
    assert sorted(e0_first) == list(range(10))
    assert e0_first != e1

    # Global PyTorch RNG untouched
    rng_after = get_rng_state()["torch_cpu_rng_state"]
    assert torch.equal(rng_before, rng_after)

    # Batches and drop_last behavior
    batches_keep = list(sampler.iter_batches(4, epoch=0))
    assert [len(b) for b in batches_keep] == [4, 4, 2]
    sampler_drop = DeterministicEpochSampler(10, shuffle=True, seed=77, drop_last=True)
    batches_drop = list(sampler_drop.iter_batches(4, epoch=0))
    assert [len(b) for b in batches_drop] == [4, 4]

    # Sampler state_dict / load_state_dict
    sampler.set_epoch(5)
    saved = sampler.state_dict()
    sampler2 = DeterministicEpochSampler(10, shuffle=True, seed=77)
    sampler2.load_state_dict(saved)
    assert sampler2.epoch == 5
    with pytest.raises(UVMCheckpointError):
        DeterministicEpochSampler(11, shuffle=True, seed=77).load_state_dict(saved)

    with pytest.raises(UVMConfigError):
        DeterministicEpochSampler(10, shuffle=True, seed=None)

    # Collate variable shapes + fixed shapes + nested tuples
    samples = [
        {
            "img": torch.full((3, 4, 4), float(idx)),
            "boxes": torch.zeros((idx + 1, 4)),
            "meta": _NamedSample(image=torch.tensor([idx]), meta=f"id_{idx}"),
        }
        for idx in range(5)
    ]
    loader = DeterministicBatchLoader(samples, batch_size=2, shuffle=True, seed=19)
    loader.set_epoch(2)
    ep2_run1 = list(loader)
    ep2_run2 = list(loader.iter_epoch(2))
    assert len(ep2_run1) == 3
    assert ep2_run1[0]["img"].shape == (2, 3, 4, 4)
    assert ep2_run1[2]["img"].shape == (1, 3, 4, 4)
    assert isinstance(ep2_run1[0]["boxes"], list)
    assert torch.equal(ep2_run1[0]["img"], ep2_run2[0]["img"])
    assert collate_batch([torch.ones(2), torch.zeros(2)]).shape == (2, 2)


@pytest.mark.unit
def test_sampler_restoration_validation_and_resume_reproducibility() -> None:
    base = DeterministicEpochSampler(9, shuffle=True, seed=42, epoch=0, drop_last=True)
    uninterrupted_epochs = [list(base.iter_batches(4, epoch=ep)) for ep in range(4)]

    # Advance through epochs 0 and 1, save at epoch 2, restore and continue epochs 2 and 3
    first_half = [list(base.iter_batches(4, epoch=0)), list(base.iter_batches(4, epoch=1))]
    base.set_epoch(2)
    saved = base.state_dict()

    resumed = DeterministicEpochSampler(9, shuffle=True, seed=42, epoch=0, drop_last=True)
    resumed.load_state_dict(saved)
    assert resumed.epoch == 2
    second_half = [list(resumed.iter_batches(4)), list(resumed.iter_batches(4, epoch=3))]
    assert first_half + second_half == uninterrupted_epochs

    # Every incompatible field must raise UVMCheckpointError rather than silently restoring
    with pytest.raises(UVMCheckpointError, match="seed"):
        DeterministicEpochSampler(9, shuffle=True, seed=99, drop_last=True).load_state_dict(saved)
    with pytest.raises(UVMCheckpointError, match="num_samples"):
        DeterministicEpochSampler(8, shuffle=True, seed=42, drop_last=True).load_state_dict(saved)
    with pytest.raises(UVMCheckpointError, match="shuffle"):
        DeterministicEpochSampler(9, shuffle=False, seed=None, drop_last=True).load_state_dict(
            saved
        )
    with pytest.raises(UVMCheckpointError, match="drop_last"):
        DeterministicEpochSampler(9, shuffle=True, seed=42, drop_last=False).load_state_dict(
            saved
        )

    for bad_patch in (
        {"drop_last": 1},
        {"shuffle": 1},
        {"num_samples": True},
        {"epoch": -1},
        {"epoch": "bad"},
        {"epoch": True},
    ):
        corrupt = dict(saved)
        corrupt.update(bad_patch)
        with pytest.raises(UVMCheckpointError):
            DeterministicEpochSampler(9, shuffle=True, seed=42, drop_last=True).load_state_dict(
                corrupt
            )
    missing_epoch = dict(saved)
    missing_epoch.pop("epoch")
    with pytest.raises(UVMCheckpointError):
        DeterministicEpochSampler(9, shuffle=True, seed=42, drop_last=True).load_state_dict(
            missing_epoch
        )
