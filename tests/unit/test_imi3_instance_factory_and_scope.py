"""Unit tests for IMI-3 ModelInstance, ModelInstanceFactory, and InstanceScope."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest
import torch

from uvm.architectures import UVMBackboneConfig, UVMMnistCNN
from uvm.core import (
    ClassVocabulary,
    DeterministicBatchLoader,
    ModelSpec,
    OutputSchema,
    TaskEvalResult,
    TaskStepResult,
    TrainingSpec,
    UVMCheckpointError,
    UVMConfigError,
    UVMDeviceError,
    UVMParameter,
)
from uvm.core.module import UVMModule
from uvm.instances import (
    InstanceLifecycle,
    InstanceScope,
    ModelBuilderRegistry,
    ModelInstanceFactory,
    UVMConcurrencyError,
    UVMInstanceCreationError,
    UVMWorkspaceNotFoundError,
    WriterAdmissionLease,
    acquire_writer_admission,
    list_evaluation_records,
    open_workspace,
    resolve_latest_evaluation,
)
from uvm.layers import Linear
from uvm.training import SGD, Adam


def _mnist_spec(*, base_channels: int = 8, lr: float = 1e-3, opt: str = "adam") -> ModelSpec:
    vocab = ClassVocabulary(tuple(str(i) for i in range(10)))
    schema = OutputSchema(
        task_type="classification",
        output_kind="categorical",
        fields=("logits",),
        vocabulary=vocab,
    )
    return ModelSpec(
        architecture_name="uvm_mnist_cnn",
        architecture_config={
            "in_channels": 1,
            "num_classes": 10,
            "base_channels": base_channels,
            "hidden_dim": 16,
        },
        output_schema=schema,
        training_spec=TrainingSpec(
            optimizer_name=opt,
            learning_rate=lr,
            batch_size=8,
            epochs=2,
            seed=17,
            scheduler_name="step_lr",
            extra_config={"step_size": 1, "gamma": 0.5},
        ),
    )


def _toy_cls_loader(seed: int = 11) -> DeterministicBatchLoader:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ds = [
        (torch.randn(1, 28, 28, generator=gen), torch.tensor(i % 10, dtype=torch.long))
        for i in range(16)
    ]
    return DeterministicBatchLoader(ds, batch_size=8, shuffle=True, seed=seed)


class _SimpleRegressor(UVMModule):
    def __init__(self, in_features: int = 4) -> None:
        super().__init__()
        self.proj = Linear(in_features, 1)

    def architecture_config(self) -> dict[str, Any]:
        return {"in_features": self.proj.in_features}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _RegressionTask:
    task_name: str = "regression"

    def move_batch_to_device(
        self, batch: tuple[torch.Tensor, torch.Tensor], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return batch[0].to(device), batch[1].to(device)

    def train_step(
        self, model: UVMModule, batch: tuple[torch.Tensor, torch.Tensor]
    ) -> TaskStepResult:
        x, y = batch
        preds = model(x)
        loss = torch.mean((preds - y) ** 2)
        return TaskStepResult(loss=loss, batch_size=int(x.shape[0]), loss_reduction="mean")

    def evaluate(
        self, model: UVMModule, dataloader: Iterable[Any], device: torch.device
    ) -> TaskEvalResult:
        total = 0.0
        n = 0
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                for x, y in dataloader:
                    xt, yt = x.to(device), y.to(device)
                    preds = model(xt)
                    bs = int(xt.shape[0])
                    total += float(torch.mean((preds - yt) ** 2).item()) * bs
                    n += bs
        finally:
            model.train(was_training)
        mse = total / max(1, n)
        return TaskEvalResult(
            loss=mse,
            primary_metric_name="mse",
            primary_metric_value=mse,
            metrics={"mse": mse},
        )


def _reg_spec() -> ModelSpec:
    schema = OutputSchema(
        task_type="regression",
        output_kind="scalar_regression",
        fields=("score",),
        vocabulary=None,
    )
    return ModelSpec(
        architecture_name="simple_reg",
        architecture_config={"in_features": 4},
        output_schema=schema,
        training_spec=TrainingSpec(
            optimizer_name="sgd", learning_rate=1e-2, batch_size=4, epochs=1, seed=5
        ),
    )


@pytest.mark.unit
def test_instance_creation_resume_isolation_and_use_after_close(tmp_path: Path) -> None:
    factory = ModelInstanceFactory(tmp_path)
    loader_a = _toy_cls_loader(seed=3)
    loader_b = _toy_cls_loader(seed=9)

    inst_a = factory.create(_mnist_spec(base_channels=8, lr=1e-2), model_id="model_a", device="cpu")
    inst_b = factory.create(
        _mnist_spec(base_channels=12, lr=5e-3, opt="sgd"), model_id="model_b", device="cpu"
    )
    assert inst_a.lifecycle == InstanceLifecycle.INITIALIZED
    assert inst_b.lifecycle == InstanceLifecycle.INITIALIZED
    assert not inst_a.read_only

    # Snapshot B's initial parameter bytes so we can assert complete isolation during A's training.
    b_init_weights = {k: v.clone() for k, v in inst_b.model.state_dict().items()}

    # Train A for 2 epochs with auto_checkpoint + evaluate(save_record=True).
    hist_a = inst_a.train(loader_a, epochs=2, auto_checkpoint=True)
    assert len(hist_a) == 2
    assert inst_a.current_epoch == 2
    assert inst_a.global_step == len(loader_a) * 2
    assert inst_a.last_generation_id == 1
    assert inst_a.lifecycle == InstanceLifecycle.PAUSED

    eval_a = inst_a.evaluate(loader_a, save_record=True)
    assert eval_a.primary_metric_name == "accuracy"
    assert inst_a.lifecycle == InstanceLifecycle.EVALUATED
    assert resolve_latest_evaluation(inst_a.workspace) is not None

    # B remains untouched across model parameters, optimizer state, history, and evaluations.
    for k, v in b_init_weights.items():
        assert torch.equal(v, inst_b.model.state_dict()[k])
    assert len(inst_b.history) == 0
    assert inst_b.last_generation_id is None
    assert resolve_latest_evaluation(inst_b.workspace) is None
    inst_b.close()

    # Closing A releases its writer lock and rejects subsequent use cleanly.
    weights_before_close = {k: v.clone() for k, v in inst_a.model.state_dict().items()}
    inst_a.close()
    inst_a.close()  # Idempotent close.
    assert inst_a.is_closed
    assert inst_a.lifecycle == InstanceLifecycle.CLOSED
    for bad_call in (
        lambda: inst_a.model,
        lambda: inst_a.optimizer,
        lambda: inst_a.forward(torch.randn(1, 1, 28, 28)),
        lambda: inst_a.train(loader_a, epochs=1),
        lambda: inst_a.checkpoint(),
        lambda: inst_a.evaluate(loader_a),
        lambda: inst_a.to("cpu"),
    ):
        with pytest.raises(UVMConfigError):
            bad_call()

    # Read-only load_for_evaluation enforces read-only boundaries and preserves forward pass.
    ro = factory.load_for_evaluation("model_a", selector="last", device="cpu")
    try:
        assert ro.read_only is True
        logits = ro(torch.randn(2, 1, 28, 28))
        assert logits.shape == (2, 10)
        with pytest.raises(UVMConfigError):
            ro.train(loader_a, epochs=1)
        with pytest.raises(UVMConfigError):
            ro.checkpoint()
        with pytest.raises(UVMConfigError):
            ro.evaluate(loader_a, save_record=True)
    finally:
        ro.close()

    # Record standalone evaluation via factory, then resume writable session and confirm continuity.
    rec2 = factory.record_evaluation("model_a", loader_a, selector="last")
    assert rec2.eval_seq == 2
    assert len(list_evaluation_records(factory.workspace_registry.get("model_a"))) == 2

    with factory.resume("model_a", selector="last", device="cpu") as resumed:
        assert resumed.current_epoch == 2
        assert resumed.global_step == len(loader_a) * 2
        assert len(resumed.history) == 2
        for k, v in weights_before_close.items():
            assert torch.allclose(v, resumed.model.state_dict()[k], atol=1e-7)
        resumed.train(loader_b, epochs=1, auto_checkpoint=True)
        assert resumed.current_epoch == 3
        assert resumed.last_generation_id == 2


@pytest.mark.unit
def test_builder_registry_class_independent_contract_and_aliasing_guards(
    tmp_path: Path,
) -> None:
    builders = ModelBuilderRegistry()
    builders.register(
        "simple_reg",
        lambda spec, _dev: _SimpleRegressor(
            in_features=int(spec.architecture_config["in_features"])
        ),
    )
    assert "uvm_backbone" in builders.registered_names()
    assert "uvm_mnist_cnn" in builders.registered_names()

    # Verify built-in UVMBackbone instantiation contract works without pretrained weights.
    bb_cfg = UVMBackboneConfig(preset="micro", out_indices=(3, 4))
    bb_spec = ModelSpec(
        architecture_name="uvm_backbone",
        architecture_config=bb_cfg.to_dict(),
        output_schema=OutputSchema(
            task_type="features",
            output_kind="spatial_dense",
            fields=("c3", "c4"),
        ),
    )
    bb_model = builders.build_model(bb_spec)
    assert len(list(bb_model.parameters())) > 0

    factory = ModelInstanceFactory(tmp_path, builder_registry=builders)
    reg_spec = _reg_spec()
    reg_ds = [(torch.randn(4, 4), torch.randn(4, 1)) for _ in range(2)]

    # Class-independent non-classification models MUST reject task=None at create() upfront.
    with pytest.raises(UVMConfigError, match="Task instance is required"):
        factory.create(reg_spec, model_id="reg_no_task", task=None)
    assert not (tmp_path / "reg_no_task").exists()

    # Valid non-classification workflow using caller-supplied task.
    with factory.create(reg_spec, model_id="reg_ok", task=_RegressionTask()) as inst:
        inst.train(reg_ds, epochs=1, auto_checkpoint=True)
        res = inst.evaluate(reg_ds, save_record=True)
        assert res.primary_metric_name == "mse"

        # Passing an active instance's model/optimizer/task into another create() fails cleanly
        # BEFORE creating a new workspace directory!
        with pytest.raises(UVMConfigError, match="aliasing"):
            factory.create(
                reg_spec,
                model_id="reg_alias_model",
                model=inst.model,
                task=_RegressionTask(),
            )
        assert not (tmp_path / "reg_alias_model").exists()

        fresh_reg = _SimpleRegressor(4)
        with pytest.raises(UVMConfigError, match="parameter outside|does not belong"):
            factory.create(
                reg_spec,
                model_id="reg_wrong_opt",
                model=fresh_reg,
                optimizer=inst.optimizer,
                task=_RegressionTask(),
            )
        assert not (tmp_path / "reg_wrong_opt").exists()

    # Read-only load_for_evaluation(task=None) allows forward only; evaluate & record reject.
    ro = factory.load_for_evaluation("reg_ok", selector="last", task=None)
    try:
        out = ro(torch.randn(2, 4))
        assert out.shape == (2, 1)
        with pytest.raises(UVMConfigError):
            ro.evaluate(reg_ds)
    finally:
        ro.close()

    with pytest.raises(UVMConfigError, match="Task instance is required"):
        factory.record_evaluation("reg_ok", reg_ds, task=None)


@pytest.mark.unit
def test_failures_compatibility_and_device_rollback_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = ModelInstanceFactory(tmp_path)

    with pytest.raises(UVMWorkspaceNotFoundError):
        factory.resume("missing_ws")

    spec = _mnist_spec()
    # Incompatible caller model config hash fails BEFORE workspace creation.
    bad_model = UVMMnistCNN(in_channels=1, num_classes=10, base_channels=32, hidden_dim=16)
    with pytest.raises(UVMConfigError, match="hash"):
        factory.create(spec, model_id="ws_bad_cfg", model=bad_model)
    assert not (tmp_path / "ws_bad_cfg").exists()

    with factory.create(spec, model_id="ws_fail_test", device="cpu") as inst:
        loader = _toy_cls_loader(seed=5)
        with pytest.raises(UVMCheckpointError):
            inst.evaluate(loader, save_record=True)

        # Duplicate writable resume in same process fails cleanly with UVMConcurrencyError.
        with pytest.raises(UVMConcurrencyError):
            factory.resume("ws_fail_test", timeout_seconds=0.0)

        inst.train(loader, epochs=1, auto_checkpoint=True)

        # Simulated device-move failure with clean rollback keeps instance usable.
        orig_to = inst.optimizer.to  # type: ignore[union-attr]
        calls = {"n": 0}

        def _fail_first_then_ok(dev: Any) -> Any:
            calls["n"] += 1
            if calls["n"] == 1:
                raise UVMDeviceError("simulated OOM")
            return orig_to(dev)

        monkeypatch.setattr(
            "uvm.instances.factory.resolve_device", lambda _d: torch.device("cpu:0")
        )
        monkeypatch.setattr("uvm.instances.factory.devices_match", lambda a, b: False)
        monkeypatch.setattr(inst.optimizer, "to", _fail_first_then_ok)
        with pytest.raises(UVMDeviceError, match="simulated OOM"):
            inst.to("cpu")

        monkeypatch.undo()
        assert inst.lifecycle != InstanceLifecycle.FAILED

        # Simulated unrecoverable rollback transitions to FAILED, while close() still releases lock!
        def _always_fail(_dev: Any) -> Any:
            raise RuntimeError("unrecoverable tensor failure")

        monkeypatch.setattr("uvm.instances.factory.devices_match", lambda a, b: False)
        monkeypatch.setattr(inst.model, "to", _always_fail)
        with pytest.raises(UVMDeviceError, match="FAILED"):
            inst.to("cpu")
        monkeypatch.undo()
        assert inst.lifecycle == InstanceLifecycle.FAILED
        with pytest.raises(UVMConfigError, match="FAILED"):
            inst.checkpoint()

    # After context exit from FAILED state, lock was released -> resume succeeds cleanly!
    with factory.resume("ws_fail_test", selector="last") as resumed:
        assert resumed.last_generation_id == 1

    # Simulated failure inside load_generation_snapshot during resume releases writer lock cleanly.
    monkeypatch.setattr(
        "uvm.instances.factory.load_generation_snapshot",
        lambda *_a, **_kw: (_ for _ in ()).throw(UVMCheckpointError("injected resume fault")),
    )
    with pytest.raises(UVMCheckpointError, match="injected resume fault"):
        factory.resume("ws_fail_test")
    monkeypatch.undo()

    with factory.resume("ws_fail_test", selector="last") as recovered:
        assert recovered.last_generation_id == 1

    # Also verify non-model parameter rejection inside ScopeCoordinator / InstanceScope.
    unrelated_param = UVMParameter(torch.randn(2, 2))
    bad_opt = Adam([unrelated_param], lr=1e-3)
    with pytest.raises(UVMConfigError, match="does not belong|parameter outside"):
        factory.create(
            spec,
            model_id="ws_bad_opt",
            model=UVMMnistCNN(in_channels=1, num_classes=10, base_channels=8, hidden_dim=16),
            optimizer=bad_opt,
        )
    assert not (tmp_path / "ws_bad_opt").exists()
    # Explicitly assert unrelated SGD import doesn't go unused and builds cleanly.
    assert isinstance(SGD([unrelated_param], lr=1e-2), SGD)


@pytest.mark.unit
def test_create_post_publication_failure_preserves_workspace_and_leases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = ModelInstanceFactory(tmp_path)
    spec = _mnist_spec()

    # Pre-publication error fails before workspace creation (not UVMInstanceCreationError).
    with pytest.raises(UVMConfigError):
        factory.create("not-a-spec")  # type: ignore[arg-type]

    # Case A: writer admission acquisition fails AFTER workspace publication.
    def _fail_admission(*_args: Any, **_kwargs: Any) -> Any:
        raise UVMConcurrencyError("simulated admission lock contention")

    monkeypatch.setattr("uvm.instances.factory.acquire_writer_admission", _fail_admission)
    custom_model = UVMMnistCNN(in_channels=1, num_classes=10, base_channels=8, hidden_dim=16)
    with pytest.raises(UVMInstanceCreationError) as exc_info:
        factory.create(spec, model_id="ws_m1_recover", model=custom_model)
    monkeypatch.undo()

    err = exc_info.value
    assert err.workspace_published is True
    assert err.model_id == "ws_m1_recover"
    assert err.workspace_path == tmp_path / "ws_m1_recover"
    assert isinstance(err.__cause__, UVMConcurrencyError)

    # Published workspace remains intact, discoverable, valid, and unlocked.
    assert err.workspace_path.is_dir()
    assert open_workspace(err.workspace_path).model_id == "ws_m1_recover"
    assert factory.workspace_registry.get("ws_m1_recover").root == err.workspace_path
    with acquire_writer_admission(err.workspace_path, timeout_seconds=0.0) as check_lease:
        assert check_lease.ws_dir == err.workspace_path

    # No coordinator claim leaked for custom_model -> can still bind it into another workspace.
    with factory.create(spec, model_id="ws_m1_reuse", model=custom_model) as reused:
        assert reused.model is custom_model

    # Case B: post-admission scope/ModelInstance failure releases writer_lease ONCE, zero leaks.
    release_count = {"n": 0}
    orig_release = WriterAdmissionLease.release

    def _tracked_release(self_lease: WriterAdmissionLease) -> None:
        release_count["n"] += 1
        orig_release(self_lease)

    monkeypatch.setattr(WriterAdmissionLease, "release", _tracked_release)
    monkeypatch.setattr(
        "uvm.instances.factory.ModelInstance",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("post-scope constructor boom")),
    )
    second_model = UVMMnistCNN(in_channels=1, num_classes=10, base_channels=8, hidden_dim=16)
    with pytest.raises(UVMInstanceCreationError) as exc_b:
        factory.create(spec, model_id="ws_m1_release_once", model=second_model)
    monkeypatch.undo()

    assert exc_b.value.workspace_published is True
    assert isinstance(exc_b.value.__cause__, RuntimeError)
    assert release_count["n"] == 1
    assert open_workspace(tmp_path / "ws_m1_release_once").model_id == "ws_m1_release_once"
    with acquire_writer_admission(tmp_path / "ws_m1_release_once", timeout_seconds=0.0):
        pass
    with factory.create(spec, model_id="ws_m1_reuse2", model=second_model):
        pass

    # Case C: cleanup exception in scope.close() does NOT mask original exception & still
    # runs remaining temp_lease.release(), attaching cleanup failure diagnostically.
    orig_scope_close = InstanceScope.close
    lease_released_on_close_fault = {"n": 0}
    orig_lease_release = WriterAdmissionLease.release

    def _failing_scope_close(self_scope: InstanceScope) -> None:
        # Simulate scope.close failing before releasing writer lease cleanly.
        self_scope._coordinator.unregister(self_scope)  # type: ignore[union-attr]
        self_scope._lifecycle = InstanceLifecycle.CLOSED
        raise OSError("injected scope cleanup fault")

    def _counting_release(self_lease: WriterAdmissionLease) -> None:
        lease_released_on_close_fault["n"] += 1
        orig_lease_release(self_lease)

    monkeypatch.setattr(InstanceScope, "close", _failing_scope_close)
    monkeypatch.setattr(WriterAdmissionLease, "release", _counting_release)
    monkeypatch.setattr(
        "uvm.instances.factory.ModelInstance",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("primary creation error")),
    )
    third_model = UVMMnistCNN(in_channels=1, num_classes=10, base_channels=8, hidden_dim=16)
    with pytest.raises(UVMInstanceCreationError) as exc_c:
        factory.create(spec, model_id="ws_m1_cleanup_fault", model=third_model)
    monkeypatch.setattr(InstanceScope, "close", orig_scope_close)
    monkeypatch.undo()

    err_c = exc_c.value
    assert err_c.workspace_published is True
    assert err_c.model_id == "ws_m1_cleanup_fault"
    assert isinstance(err_c.__cause__, RuntimeError)
    assert "primary creation error" in str(err_c.__cause__)
    assert len(err_c.cleanup_errors) == 1
    assert "injected scope cleanup fault" in err_c.cleanup_errors[0]
    assert any("injected scope cleanup fault" in note for note in getattr(err_c, "__notes__", []))
    assert lease_released_on_close_fault["n"] == 1
    assert open_workspace(tmp_path / "ws_m1_cleanup_fault").model_id == "ws_m1_cleanup_fault"
    with acquire_writer_admission(tmp_path / "ws_m1_cleanup_fault", timeout_seconds=0.0):
        pass


class _BrokenStorageTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, data: torch.Tensor) -> _BrokenStorageTensor:
        return torch.Tensor._make_subclass(cls, data, require_grad=True)  # type: ignore[arg-type]

    def untyped_storage(self) -> Any:
        raise RuntimeError("injected untyped_storage failure")


@pytest.mark.unit
def test_storage_inspection_failure_and_different_offset_view_aliasing(
    tmp_path: Path,
) -> None:
    reg_spec = _reg_spec()
    builders = ModelBuilderRegistry()
    builders.register(
        "simple_reg",
        lambda spec, _dev: _SimpleRegressor(
            in_features=int(spec.architecture_config["in_features"])
        ),
    )
    factory = ModelInstanceFactory(tmp_path, builder_registry=builders)

    # L-1: Broken storage inspection must fail closed with UVMConfigError, never skip silently.
    broken_model = _SimpleRegressor(4)
    broken_param = UVMParameter(_BrokenStorageTensor(torch.randn(1, 4)))
    broken_model.proj.register_parameter("weight", broken_param)
    with pytest.raises(UVMConfigError, match="Failed to inspect tensor storage"):
        factory.create(
            reg_spec,
            model_id="ws_broken_storage",
            model=broken_model,
            task=_RegressionTask(),
        )
    assert not (tmp_path / "ws_broken_storage").exists()

    # Shared backing storage across two distinct views at different offsets & values!
    shared_backing = torch.arange(32, dtype=torch.float32)
    m1 = _SimpleRegressor(4)
    m2 = _SimpleRegressor(4)
    v1 = shared_backing[0:4].view(1, 4)
    v2 = shared_backing[16:20].view(1, 4)
    assert not torch.equal(v1, v2)
    assert v1.data_ptr() != v2.data_ptr()
    assert v1.untyped_storage().data_ptr() == v2.untyped_storage().data_ptr()

    m1.proj.register_parameter("weight", UVMParameter(v1))
    m2.proj.register_parameter("weight", UVMParameter(v2))

    inst1 = factory.create(
        reg_spec, model_id="ws_view_owner", model=m1, task=_RegressionTask()
    )
    try:
        with pytest.raises(UVMConfigError, match="Tensor storage aliasing rejected"):
            factory.create(
                reg_spec, model_id="ws_view_alias", model=m2, task=_RegressionTask()
            )
        assert not (tmp_path / "ws_view_alias").exists()
    finally:
        inst1.close()

    # Once inst1 closes, m2 can cleanly claim its view storage.
    with factory.create(
        reg_spec, model_id="ws_view_after_close", model=m2, task=_RegressionTask()
    ) as inst2:
        assert inst2.model is m2
