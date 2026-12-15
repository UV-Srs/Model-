"""Unit tests for Vision v0.2-E factory schedulers, failure state, samplers, and callbacks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from uvm.core import (
    ClassVocabulary,
    DeterministicEpochSampler,
    ModelSpec,
    TrainingSpec,
    UVMCheckpointError,
    UVMConfigError,
    UVMModule,
)
from uvm.evaluation import LegacyClassificationTask
from uvm.instances import ModelBuilderRegistry, ModelInstanceFactory
from uvm.instances.factory import _build_scheduler_from_spec
from uvm.instances.scope import InstanceLifecycle
from uvm.layers import CrossEntropyLoss, Linear
from uvm.tasks import build_vision_classification_schema
from uvm.training import (
    SGD,
    Callback,
    CallbackContext,
    EarlyStopping,
    LearningRateMonitor,
    LinearLR,
    ModelCheckpoint,
    MultiStepLR,
    ProgressLogger,
    WarmupLRScheduler,
)


class _TinyMLP(UVMModule):
    def __init__(self, in_features: int = 4, num_classes: int = 2) -> None:
        super().__init__()
        self.fc = Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def _tiny_spec(
    *, scheduler_name: str | None = None, extra_config: dict[str, Any] | None = None
) -> ModelSpec:
    return ModelSpec(
        architecture_name="tiny_mlp",
        architecture_config={"in_features": 4, "num_classes": 2},
        output_schema=build_vision_classification_schema(ClassVocabulary(("c0", "c1"))),
        training_spec=TrainingSpec(
            optimizer_name="adamw",
            learning_rate=1e-2,
            weight_decay=0.0,
            batch_size=4,
            epochs=4,
            scheduler_name=scheduler_name,
            extra_config=extra_config or {},
        ),
    )


def _tiny_registry() -> ModelBuilderRegistry:
    reg = ModelBuilderRegistry(register_builtins=False)
    reg.register("tiny_mlp", lambda spec, dev: _TinyMLP())
    return reg


@pytest.mark.unit
def test_build_scheduler_from_spec_supports_linear_multistep_and_warmup() -> None:
    model = _TinyMLP()
    opt = SGD(model.parameters(), lr=0.1)

    for alias in ("linear_lr", "linearlr", "linear"):
        sched = _build_scheduler_from_spec(
            opt,
            TrainingSpec(
                optimizer_name="sgd",
                learning_rate=0.1,
                batch_size=4,
                epochs=5,
                scheduler_name=alias,
                extra_config={"start_factor": 0.2, "end_factor": 0.8, "total_iters": 4},
            ),
        )
        assert isinstance(sched, LinearLR)
        assert sched.start_factor == pytest.approx(0.2)
        assert sched.end_factor == pytest.approx(0.8)
        assert sched.total_iters == 4

    for alias in ("multistep_lr", "multisteplr", "multistep"):
        sched = _build_scheduler_from_spec(
            opt,
            TrainingSpec(
                optimizer_name="sgd",
                learning_rate=0.1,
                batch_size=4,
                epochs=6,
                scheduler_name=alias,
                extra_config={"milestones": [2, 4], "gamma": 0.5},
            ),
        )
        assert isinstance(sched, MultiStepLR)
        assert list(sched.milestones) == [2, 4]
        assert sched.gamma == pytest.approx(0.5)

    for alias in ("warmup_lr", "warmuplr", "warmup", "warmup_lr_scheduler"):
        sched = _build_scheduler_from_spec(
            opt,
            TrainingSpec(
                optimizer_name="sgd",
                learning_rate=0.1,
                batch_size=4,
                epochs=6,
                scheduler_name=alias,
                extra_config={
                    "warmup_steps": 2,
                    "after_scheduler": "multistep",
                    "milestones": [3, 5],
                    "gamma": 0.25,
                    "start_factor": 0.1,
                },
            ),
        )
        assert isinstance(sched, WarmupLRScheduler)
        assert sched.warmup_steps == 2
        assert sched.after_scheduler == "multistep"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("scheduler_name", "extra_config"),
    [
        ("multistep_lr", {}),
        ("multistep_lr", {"milestones": "2,4"}),
        ("multistep_lr", {"milestones": [True, 3]}),
        ("warmup_lr", {}),
        ("warmup_lr", {"warmup_steps": True}),
        ("warmup_lr", {"warmup_steps": 2, "after_scheduler": 123}),
        ("linear_lr", {"total_iters": True}),
        ("linear_lr", {"start_factor": -0.5}),
        ("unknown_sched", {}),
    ],
)
def test_build_scheduler_from_spec_rejects_invalid_configs(
    scheduler_name: str, extra_config: dict[str, Any]
) -> None:
    model = _TinyMLP()
    opt = SGD(model.parameters(), lr=0.1)
    spec = TrainingSpec(
        optimizer_name="sgd",
        learning_rate=0.1,
        batch_size=4,
        epochs=4,
        scheduler_name=scheduler_name,
        extra_config=extra_config,
    )
    with pytest.raises(UVMConfigError):
        _build_scheduler_from_spec(opt, spec)


@pytest.mark.unit
def test_model_instance_train_syncs_completed_progress_on_later_epoch_failure(
    tmp_path: Path,
) -> None:
    class _FailOnEpochTwoCallback(Callback):
        def on_epoch_begin(self, epoch: int, context: CallbackContext) -> None:
            if epoch == 2:
                raise RuntimeError("simulated epoch 2 failure")

    factory = ModelInstanceFactory(tmp_path / "instances", builder_registry=_tiny_registry())
    instance = factory.create(
        _tiny_spec(),
        model_id="tiny_mlp_fail_test",
        task=LegacyClassificationTask(CrossEntropyLoss()),
        seed=11,
    )
    batches = [
        (torch.randn(3, 4), torch.tensor([0, 1, 0])),
        (torch.randn(3, 4), torch.tensor([1, 0, 1])),
    ]

    with pytest.raises(RuntimeError, match="simulated epoch 2 failure"):
        instance.train(
            batches,
            epochs=3,
            callbacks=[_FailOnEpochTwoCallback()],
        )

    assert instance.current_epoch == 1
    assert instance.global_step == 2
    assert len(instance.history) == 1
    assert instance.scope.lifecycle == InstanceLifecycle.PAUSED

    # Subsequent training continues cleanly from epoch 2.
    history = instance.train(batches, epochs=1)
    assert instance.current_epoch == 2
    assert instance.global_step == 4
    assert len(history) == 2
    instance.close()


@pytest.mark.unit
def test_factory_checkpoint_and_resume_with_callbacks_and_dataloader_sampler(
    tmp_path: Path,
) -> None:
    factory = ModelInstanceFactory(tmp_path / "instances", builder_registry=_tiny_registry())
    spec = _tiny_spec(
        scheduler_name="linear_lr",
        extra_config={"start_factor": 0.5, "end_factor": 1.0, "total_iters": 4},
    )
    ds = TensorDataset(torch.randn(8, 4), torch.tensor([0, 1, 0, 1, 0, 1, 0, 1]))
    sampler1 = DeterministicEpochSampler(len(ds), shuffle=True, seed=42)
    loader1 = DataLoader(ds, batch_size=4, sampler=sampler1)

    lr_mon = LearningRateMonitor()
    early_stop = EarlyStopping(monitor="train_loss", mode="min", patience=5)
    instance = factory.create(
        spec,
        model_id="tiny_mlp_cb_test",
        task=LegacyClassificationTask(CrossEntropyLoss()),
        seed=7,
    )
    instance.train(
        loader1,
        epochs=2,
        callbacks=[lr_mon, early_stop],
        auto_checkpoint=True,
    )
    assert len(lr_mon.records) == 2
    saved_sampler_epoch = sampler1.epoch
    instance.close()

    # Resume with restored callbacks & DataLoader sampler.
    sampler2 = DeterministicEpochSampler(len(ds), shuffle=True, seed=42)
    loader2 = DataLoader(ds, batch_size=4, sampler=sampler2)
    lr_mon2 = LearningRateMonitor()
    early_stop2 = EarlyStopping(monitor="train_loss", mode="min", patience=5)
    resumed = factory.resume(
        "tiny_mlp_cb_test",
        task=LegacyClassificationTask(CrossEntropyLoss()),
        sampler=loader2,
        callbacks=[lr_mon2, early_stop2],
    )
    assert sampler2.epoch == saved_sampler_epoch + 1
    assert lr_mon2.state_dict() == lr_mon.state_dict()
    resumed.close()

    # Backward compatibility: resume without callbacks succeeds even when state exists.
    resumed_no_cb = factory.resume(
        "tiny_mlp_cb_test", task=LegacyClassificationTask(CrossEntropyLoss())
    )
    assert resumed_no_cb.current_epoch == 2
    resumed_no_cb.close()


@pytest.mark.unit
def test_factory_rejects_unsupported_non_deterministic_sampler(tmp_path: Path) -> None:
    factory = ModelInstanceFactory(tmp_path / "instances", builder_registry=_tiny_registry())
    spec = _tiny_spec()
    instance = factory.create(
        spec,
        model_id="tiny_mlp_bad_sampler",
        task=LegacyClassificationTask(CrossEntropyLoss()),
        seed=3,
    )
    batches = [(torch.randn(4, 4), torch.tensor([0, 1, 0, 1]))]
    instance.train(batches, epochs=1, auto_checkpoint=True)

    bad_loader = DataLoader(
        TensorDataset(torch.randn(4, 4), torch.tensor([0, 1, 0, 1])), shuffle=True
    )
    with pytest.raises(UVMConfigError, match="non-deterministic sampler"):
        instance.checkpoint(sampler=bad_loader)
    instance.close()

    with pytest.raises(UVMConfigError, match="non-deterministic sampler"):
        factory.resume(
            "tiny_mlp_bad_sampler",
            task=LegacyClassificationTask(CrossEntropyLoss()),
            sampler=bad_loader,
        )

    with pytest.raises(UVMConfigError, match="unsupported sampler type"):
        factory.resume(
            "tiny_mlp_bad_sampler",
            task=LegacyClassificationTask(CrossEntropyLoss()),
            sampler="not_a_sampler",
        )


@pytest.mark.unit
def test_model_instance_train_preserves_partial_epoch_steps_with_grad_accumulation(
    tmp_path: Path,
) -> None:
    # 4 batches per epoch with gradient_accumulation_steps=2 -> 2 optimizer steps per epoch.
    batches = [
        (torch.randn(2, 4), torch.tensor([0, 1])),
        (torch.randn(2, 4), torch.tensor([1, 0])),
        (torch.randn(2, 4), torch.tensor([0, 0])),
        (torch.randn(2, 4), torch.tensor([1, 1])),
    ]

    # Case A: callback fails right after epoch 2's first optimizer step (step 3).
    class _FailAfterStepInEpoch2Callback(Callback):
        def on_batch_end(
            self, batch_idx: int, batch_metrics: Any, context: CallbackContext
        ) -> None:
            if context.current_epoch == 2 and context.global_step == 3:
                raise RuntimeError("callback failure after step 3")

    factory = ModelInstanceFactory(tmp_path / "instances", builder_registry=_tiny_registry())
    inst_a = factory.create(
        _tiny_spec(),
        model_id="partial_epoch_cb_fail",
        task=LegacyClassificationTask(CrossEntropyLoss()),
        seed=19,
    )
    with pytest.raises(RuntimeError, match="callback failure after step 3"):
        inst_a.train(
            batches,
            epochs=3,
            gradient_accumulation_steps=2,
            callbacks=[_FailAfterStepInEpoch2Callback()],
        )

    assert inst_a.current_epoch == 1
    assert inst_a.global_step == 3
    assert len(inst_a.history) == 1
    assert inst_a.scope.lifecycle == InstanceLifecycle.PAUSED

    hist_a = inst_a.train(batches, epochs=1, gradient_accumulation_steps=2)
    assert inst_a.current_epoch == 2
    assert inst_a.global_step == 5
    assert len(hist_a) == 2
    inst_a.close()

    # Case B: subsequent micro-batch fails before completing the next optimizer step.
    class _FailOnThirdBatchEpoch2Iterable:
        def __init__(self, items: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
            self._items = items
            self._epoch = 0

        def __iter__(self):
            self._epoch += 1
            for idx, item in enumerate(self._items):
                if self._epoch == 2 and idx == 2:
                    raise ValueError("corrupt micro-batch in epoch 2")
                yield item

    inst_b = factory.create(
        _tiny_spec(),
        model_id="partial_epoch_batch_fail",
        task=LegacyClassificationTask(CrossEntropyLoss()),
        seed=23,
    )
    with pytest.raises(ValueError, match="corrupt micro-batch in epoch 2"):
        inst_b.train(
            _FailOnThirdBatchEpoch2Iterable(batches),
            epochs=3,
            gradient_accumulation_steps=2,
        )

    # Batch 0 & 1 completed optimizer step 3; batch 2 failed before step 4.
    assert inst_b.current_epoch == 1
    assert inst_b.global_step == 3
    assert len(inst_b.history) == 1
    assert inst_b.scope.lifecycle == InstanceLifecycle.PAUSED

    hist_b = inst_b.train(batches, epochs=1, gradient_accumulation_steps=2)
    assert inst_b.current_epoch == 2
    assert inst_b.global_step == 5
    assert len(hist_b) == 2
    inst_b.close()


@pytest.mark.unit
def test_callback_state_dict_compatibility_validation_and_legacy_support(tmp_path: Path) -> None:
    # 1. EarlyStopping: matching restores; mismatched patience or min_delta rejected; legacy works.
    es_src = EarlyStopping(monitor="val_loss", patience=4, min_delta=0.05, mode="min")
    es_src.best_score = 0.42
    es_src.best_epoch = 2
    es_src.wait = 1
    es_state = es_src.state_dict()

    es_match = EarlyStopping(monitor="val_loss", patience=4, min_delta=0.05, mode="min")
    es_match.load_state_dict(es_state)
    assert es_match.best_score == pytest.approx(0.42)
    assert es_match.wait == 1

    with pytest.raises(UVMCheckpointError, match="patience"):
        EarlyStopping(monitor="val_loss", patience=5, min_delta=0.05, mode="min").load_state_dict(
            es_state
        )
    with pytest.raises(UVMCheckpointError, match="min_delta"):
        EarlyStopping(monitor="val_loss", patience=4, min_delta=0.1, mode="min").load_state_dict(
            es_state
        )

    es_legacy = EarlyStopping(monitor="val_loss", patience=9, min_delta=0.2, mode="min")
    es_legacy.load_state_dict(
        {
            "callback_type": "EarlyStopping",
            "monitor": "val_loss",
            "mode": "min",
            "best_score": 0.3,
            "best_epoch": 1,
            "wait": 2,
            "stopped_epoch": None,
        }
    )
    assert es_legacy.best_score == pytest.approx(0.3)
    assert es_legacy.wait == 2

    # 2. LearningRateMonitor: matching restores; mismatched record_batches rejected; legacy works.
    lr_src = LearningRateMonitor(record_batches=True)
    lr_src.records = [
        {"boundary": "batch", "epoch": 1, "batch_idx": 0, "global_step": 1, "lr": 0.1}
    ]
    lr_state = lr_src.state_dict()

    lr_match = LearningRateMonitor(record_batches=True)
    lr_match.load_state_dict(lr_state)
    assert lr_match.records == lr_src.records

    with pytest.raises(UVMCheckpointError, match="record_batches"):
        LearningRateMonitor(record_batches=False).load_state_dict(lr_state)

    lr_legacy = LearningRateMonitor(record_batches=False)
    lr_legacy.load_state_dict(
        {
            "callback_type": "LearningRateMonitor",
            "records": [{"boundary": "epoch", "epoch": 1, "global_step": 1, "lr": 0.1}],
        }
    )
    assert len(lr_legacy.records) == 1

    # 3. ProgressLogger: matching restores; mismatched log_every_epoch rejected; legacy works.
    pl_src = ProgressLogger(log_fn=lambda _msg: None, log_every_epoch=2)
    pl_src.messages = ["Epoch 2/4 | train_loss=0.5000"]
    pl_state = pl_src.state_dict()

    pl_match = ProgressLogger(log_fn=lambda _msg: None, log_every_epoch=2)
    pl_match.load_state_dict(pl_state)
    assert pl_match.messages == pl_src.messages

    with pytest.raises(UVMCheckpointError, match="log_every_epoch"):
        ProgressLogger(log_fn=lambda _msg: None, log_every_epoch=1).load_state_dict(pl_state)

    pl_legacy = ProgressLogger(log_fn=lambda _msg: None, log_every_epoch=3)
    pl_legacy.load_state_dict(
        {"callback_type": "ProgressLogger", "messages": ["Epoch 1/2 | train_loss=0.9000"]}
    )
    assert pl_legacy.messages == ["Epoch 1/2 | train_loss=0.9000"]

    # 4. ModelCheckpoint: matching restores; mismatched save_* or identity rejected; legacy works.
    mc_kwargs: dict[str, Any] = {
        "model_id": "m1",
        "task": "classification",
        "architecture_name": "tiny_mlp",
        "architecture_config": {"in_features": 4, "num_classes": 2},
        "monitor": "val_loss",
        "mode": "min",
        "save_best_only": True,
        "save_optimizer": True,
        "save_scheduler": False,
        "save_history": True,
        "save_rng_state": True,
    }
    mc_src = ModelCheckpoint(tmp_path / "mc", **mc_kwargs)
    mc_src.best_score = 0.25
    mc_src.best_epoch = 3
    mc_state = mc_src.state_dict()

    mc_match = ModelCheckpoint(tmp_path / "mc2", **mc_kwargs)
    mc_match.load_state_dict(mc_state)
    assert mc_match.best_score == pytest.approx(0.25)
    assert mc_match.best_epoch == 3

    for field, bad_val in (
        ("save_best_only", False),
        ("save_optimizer", False),
        ("save_scheduler", True),
        ("save_history", False),
        ("save_rng_state", False),
        ("model_id", "m2"),
        ("task", "detection"),
        ("architecture_name", "other_arch"),
    ):
        bad_kwargs = dict(mc_kwargs)
        bad_kwargs[field] = bad_val
        with pytest.raises(UVMCheckpointError, match=field):
            ModelCheckpoint(tmp_path / "mc_bad", **bad_kwargs).load_state_dict(mc_state)

    mc_legacy = ModelCheckpoint(tmp_path / "mc_legacy", **mc_kwargs)
    mc_legacy.load_state_dict(
        {
            "callback_type": "ModelCheckpoint",
            "monitor": "val_loss",
            "mode": "min",
            "best_score": 0.15,
            "best_epoch": 2,
            "last_saved_path": None,
        }
    )
    assert mc_legacy.best_score == pytest.approx(0.15)
    assert mc_legacy.best_epoch == 2
