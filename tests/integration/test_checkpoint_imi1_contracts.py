"""Integration tests for IMI-1 checkpoint instance bindings, scoped RNG, and sampler state."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import MappingProxyType

import pytest
import torch

from uvm.core import (
    BindingHashes,
    ClassVocabulary,
    DeterministicEpochSampler,
    ModelSpec,
    OutputSchema,
    PreprocessingSpec,
    ScopedRNGContext,
    TrainingSpec,
    UVMCheckpointError,
    UVMConfigError,
    UVMDeviceError,
    UVMModule,
    create_generator,
    get_rng_state,
    set_seed,
)
from uvm.evaluation import LegacyClassificationTask
from uvm.layers import CrossEntropyLoss, Flatten, Linear, ReLU, Sequential, init
from uvm.training import (
    CHECKPOINT_FORMAT_VERSION,
    SGD,
    EarlyStopping,
    StepLR,
    load_checkpoint,
    save_checkpoint,
    save_independent_model,
)


class _UntrustedPicklePayload:
    pass


class _SimpleClassifier(UVMModule):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, seed: int) -> None:
        super().__init__()
        gen = create_generator(seed, device="cpu")
        l1 = Linear(in_dim, hidden_dim)
        l2 = Linear(hidden_dim, num_classes)
        init.kaiming_uniform_(l1.weight, nonlinearity="relu", generator=gen)
        init.zeros_(l1.bias)
        init.xavier_uniform_(l2.weight, generator=gen)
        init.zeros_(l2.bias)
        self.net = Sequential(Flatten(), l1, ReLU(), l2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x)
        return out


def _build_spec_and_binding() -> tuple[ModelSpec, BindingHashes]:
    schema = OutputSchema(
        task_type="classification",
        output_kind="categorical",
        fields=("logits",),
        vocabulary=ClassVocabulary(classes=("0", "1", "2")),
    )
    spec = ModelSpec(
        architecture_name="simple_mlp",
        architecture_config={"in_dim": 4, "hidden_dim": 8, "num_classes": 3},
        output_schema=schema,
        preprocessing_spec=PreprocessingSpec(name="identity_norm", params={"scale": 1.0}),
        training_spec=TrainingSpec(
            optimizer_name="SGD", learning_rate=0.05, batch_size=4, epochs=4, seed=7
        ),
    )
    return spec, spec.to_binding_hashes()


@pytest.mark.integration
def test_checkpoint_v3_instance_binding_scoped_rng_and_sampler_resume_equivalence(
    tmp_path: Path,
) -> None:
    spec, binding = _build_spec_and_binding()
    task = LegacyClassificationTask(CrossEntropyLoss(), output_schema=spec.output_schema)

    data_x = torch.randn(12, 4, generator=create_generator(100))
    data_y = torch.tensor([i % 3 for i in range(12)], dtype=torch.int64)

    # Run A: uninterrupted 4 epochs
    model_a = _SimpleClassifier(4, 8, 3, seed=55)
    opt_a = SGD(model_a.parameters(), lr=0.05)
    rng_a = ScopedRNGContext(seed=7, device="cpu")
    sampler_a = DeterministicEpochSampler(12, shuffle=True, seed=7, epoch=0)

    ckpt_path = tmp_path / "imi1_resume.pt"
    rng_draws_a: list[float] = []
    for epoch_idx in range(4):
        sampler_a.set_epoch(epoch_idx)
        for idx_batch in sampler_a.iter_batches(4):
            batch = (data_x[idx_batch], data_y[idx_batch])
            opt_a.zero_grad()
            res = task.train_step(model_a, batch)
            res.loss.backward()
            opt_a.step()
            rng_draws_a.append(rng_a.python_rng.random())
        if epoch_idx == 1:
            # Advance sampler cursor cleanly to next epoch before saving mid-run checkpoint
            sampler_a.advance_epoch(1)
            save_checkpoint(
                ckpt_path,
                model_a,
                model_id="imi1_probe",
                task=task.task_name,
                architecture_name=spec.architecture_name,
                architecture_config=spec.architecture_config,
                optimizer=opt_a,
                epoch=epoch_idx + 1,
                instance_binding=binding,
                scoped_rng_state=rng_a,
                sampler_state=sampler_a,
            )

    # Confirm strict weights_only=True inspection succeeds directly
    raw_loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert raw_loaded["format_version"] == CHECKPOINT_FORMAT_VERSION
    assert isinstance(raw_loaded["instance_binding"], dict)
    assert isinstance(raw_loaded["scoped_rng_state"], dict)
    assert isinstance(raw_loaded["sampler_state"], dict)

    # Run B: restore checkpoint at epoch 2 and finish epochs 2..3
    model_b = _SimpleClassifier(4, 8, 3, seed=999)
    opt_b = SGD(model_b.parameters(), lr=0.05)
    rng_b = ScopedRNGContext(seed=0, device="cpu")
    sampler_b = DeterministicEpochSampler(12, shuffle=True, seed=7, epoch=0)

    payload = load_checkpoint(
        ckpt_path,
        model_b,
        optimizer=opt_b,
        expected_architecture_config=spec.architecture_config,
        expected_task=task.task_name,
        expected_instance_binding=binding,
        scoped_rng_context=rng_b,
        sampler=sampler_b,
    )
    assert payload["restored_instance_binding"] == binding
    assert payload["scoped_rng_restore_status"] == {
        "python": True,
        "numpy": True,
        "torch_cpu": True,
        "torch_cuda": False,
    }
    assert sampler_b.epoch == 2

    rng_draws_b: list[float] = []
    for epoch_idx in (sampler_b.epoch, 3):
        sampler_b.set_epoch(epoch_idx)
        for idx_batch in sampler_b.iter_batches(4):
            batch = (data_x[idx_batch], data_y[idx_batch])
            opt_b.zero_grad()
            res = task.train_step(model_b, batch)
            res.loss.backward()
            opt_b.step()
            rng_draws_b.append(rng_b.python_rng.random())

    assert rng_draws_b == rng_draws_a[len(rng_draws_a) // 2 :]
    for (ka, va), (kb, vb) in zip(
        model_a.state_dict().items(), model_b.state_dict().items(), strict=True
    ):
        assert ka == kb
        assert torch.allclose(va, vb, atol=0.0, rtol=0.0)


@pytest.mark.integration
def test_checkpoint_binding_validation_rejects_mismatches_and_keeps_legacy_compat(
    tmp_path: Path,
) -> None:
    spec, binding = _build_spec_and_binding()
    model = _SimpleClassifier(4, 8, 3, seed=5)
    unbound_path = tmp_path / "legacy_v2_or_v3.pt"
    save_checkpoint(
        unbound_path,
        model,
        model_id="legacy_model",
        task="classification",
        architecture_name=spec.architecture_name,
        architecture_config=spec.architecture_config,
        epoch=1,
    )

    # Backward-compatible load when expected_instance_binding=None works across v1/v2/v3
    for fmt_ver in (1, 2, 3):
        ver_path = tmp_path / f"legacy_v{fmt_ver}.pt"
        raw = torch.load(unbound_path, map_location="cpu", weights_only=True)
        raw["format_version"] = fmt_ver
        torch.save(raw, ver_path)
        target = _SimpleClassifier(4, 8, 3, seed=9)
        loaded = load_checkpoint(ver_path, target, expected_instance_binding=None)
        assert loaded["format_version"] == fmt_ver
        assert loaded["restored_instance_binding"] is None

        # Requiring instance binding against unbound v1/v2/v3 fails loudly before mutating model
        before_weight = target.state_dict()["net.1.weight"].clone()
        with pytest.raises(UVMCheckpointError, match="instance_binding"):
            load_checkpoint(ver_path, target, expected_instance_binding=binding)
        assert torch.equal(target.state_dict()["net.1.weight"], before_weight)

    # Bound v3 checkpoint rejects mismatched schema/training/preprocessing/dataset bindings
    bound_path = tmp_path / "bound_v3.pt"
    rng_ctx = ScopedRNGContext(seed=10, device="cpu")
    save_checkpoint(
        bound_path,
        model,
        model_id="bound_model",
        task="classification",
        architecture_name=spec.architecture_name,
        architecture_config=spec.architecture_config,
        instance_binding=binding,
        scoped_rng_state=rng_ctx,
    )

    alt_binding = BindingHashes(
        architecture_hash=binding.architecture_hash,
        schema_hash="f" * 64,
        spec_hash=binding.spec_hash,
        preprocessing_hash=binding.preprocessing_hash,
        training_hash=binding.training_hash,
        dataset_hash=binding.dataset_hash,
    )
    probe = _SimpleClassifier(4, 8, 3, seed=12)
    initial_w = probe.state_dict()["net.1.weight"].clone()
    with pytest.raises(UVMCheckpointError, match="mismatch"):
        load_checkpoint(bound_path, probe, expected_instance_binding=alt_binding)
    assert torch.equal(probe.state_dict()["net.1.weight"], initial_w)

    # Corrupt scoped_rng_state or sampler_state rejected cleanly
    corrupt_ckpt = tmp_path / "corrupt_scoped_rng.pt"
    bad_raw = torch.load(bound_path, map_location="cpu", weights_only=True)
    bad_raw["scoped_rng_state"]["format_version"] = 99
    torch.save(bad_raw, corrupt_ckpt)
    with pytest.raises(UVMCheckpointError, match="scoped_rng_state"):
        load_checkpoint(bound_path.with_name("corrupt_scoped_rng.pt"), probe)

    # Cross-device scoped_rng_state enforcement inside load_checkpoint
    cuda_ckpt = tmp_path / "cuda_scoped_rng.pt"
    raw_cuda = torch.load(bound_path, map_location="cpu", weights_only=True)
    raw_cuda["scoped_rng_state"]["device"] = "cuda:0"
    raw_cuda["scoped_rng_state"]["cuda_generator_state"] = torch.zeros(16, dtype=torch.uint8)
    torch.save(raw_cuda, cuda_ckpt)

    restore_ctx = ScopedRNGContext(seed=0, device="cpu", require_exact_device_rng=True)
    with pytest.raises(UVMDeviceError):
        load_checkpoint(cuda_ckpt, probe, scoped_rng_context=restore_ctx)
    ok_payload = load_checkpoint(
        cuda_ckpt,
        probe,
        scoped_rng_context=restore_ctx,
        require_exact_device_rng=False,
    )
    assert ok_payload["scoped_rng_restore_status"]["torch_cuda"] is False


@pytest.mark.integration
def test_recursive_serialization_of_frozen_specs_in_checkpoint_and_bundle(tmp_path: Path) -> None:
    schema = OutputSchema(
        task_type="classification",
        output_kind="categorical",
        fields=("logits",),
        vocabulary=ClassVocabulary(classes=("0", "1", "2")),
    )
    spec = ModelSpec(
        architecture_name="simple_mlp",
        architecture_config={
            "in_dim": 4,
            "hidden_dim": 8,
            "num_classes": 3,
            "stages": [{"width": 8, "tags": ["a", "b"]}],
        },
        output_schema=schema,
        preprocessing_spec=PreprocessingSpec(
            name="norm",
            params={"channel_stats": {"mean": [0.1, 0.2], "std": [0.5, 0.6]}},
        ),
    )
    binding = spec.to_binding_hashes()
    model = _SimpleClassifier(4, 8, 3, seed=5)
    opt = SGD(model.parameters(), lr=0.05)

    nested_metrics = MappingProxyType({"eval": MappingProxyType({"scores": (0.9, 0.95)})})
    nested_extra = MappingProxyType({"nested": MappingProxyType({"items": (1, 2, 3)})})
    nested_labels = MappingProxyType({"classes": schema.vocabulary.classes})  # type: ignore[union-attr]

    ckpt_path = tmp_path / "frozen_spec_ckpt.pt"
    save_checkpoint(
        ckpt_path,
        model,
        model_id="frozen_ckpt",
        task="classification",
        architecture_name=spec.architecture_name,
        architecture_config=spec.architecture_config,
        optimizer=opt,
        metrics=nested_metrics,
        extra_metadata=nested_extra,
        instance_binding=binding,
    )

    reloaded = _SimpleClassifier(4, 8, 3, seed=99)
    loaded = load_checkpoint(
        ckpt_path,
        reloaded,
        expected_architecture_config=spec.architecture_config,
        expected_instance_binding=binding,
    )
    assert loaded["architecture_config"] == {
        "in_dim": 4,
        "hidden_dim": 8,
        "num_classes": 3,
        "stages": [{"width": 8, "tags": ["a", "b"]}],
    }
    assert loaded["metrics"] == {"eval": {"scores": [0.9, 0.95]}}
    assert loaded["extra_metadata"] == {"nested": {"items": [1, 2, 3]}}

    bundle_root = tmp_path / "bundles"
    bundle_dir = save_independent_model(
        bundle_root,
        model,
        model_id="frozen_bundle",
        task="classification",
        architecture_name=spec.architecture_name,
        architecture_config=spec.architecture_config,
        labels=nested_labels,
        preprocessing_config=spec.preprocessing_spec.params,  # type: ignore[union-attr]
        training_metadata={"spec": spec.to_dict()},
        evaluation_metrics=nested_metrics,
        optimizer=opt,
        instance_binding=binding,
    )
    assert json.loads((bundle_dir / "preprocessing_config.json").read_text(encoding="utf-8")) == {
        "channel_stats": {"mean": [0.1, 0.2], "std": [0.5, 0.6]}
    }
    assert json.loads((bundle_dir / "labels.json").read_text(encoding="utf-8")) == {
        "classes": ["0", "1", "2"]
    }
    bundle_reloaded = _SimpleClassifier(4, 8, 3, seed=101)
    bundle_payload = load_checkpoint(
        bundle_dir / "checkpoints" / "model.pt",
        bundle_reloaded,
        expected_architecture_config=spec.architecture_config,
        expected_instance_binding=binding,
    )
    assert bundle_payload["restored_instance_binding"] == binding


@pytest.mark.integration
def test_load_checkpoint_preflight_prevents_all_state_mutation_on_failure(tmp_path: Path) -> None:
    spec, binding = _build_spec_and_binding()
    set_seed(123)
    src_model = _SimpleClassifier(4, 8, 3, seed=11)
    src_opt = SGD(src_model.parameters(), lr=0.02)
    src_sched = StepLR(src_opt, step_size=2, gamma=0.5)
    src_sched.step()
    src_cb = EarlyStopping(monitor="val_loss", patience=4)
    src_cb.wait_count = 3
    src_rng = ScopedRNGContext(seed=21, device="cpu")
    _ = src_rng.python_rng.random()
    src_sampler = DeterministicEpochSampler(12, shuffle=True, seed=7, epoch=2)
    global_saved = get_rng_state()

    valid_ckpt = tmp_path / "valid_all.pt"
    save_checkpoint(
        valid_ckpt,
        src_model,
        model_id="preflight_probe",
        task="classification",
        architecture_name=spec.architecture_name,
        architecture_config=spec.architecture_config,
        optimizer=src_opt,
        scheduler=src_sched,
        callbacks=[src_cb],
        rng_state=global_saved,
        instance_binding=binding,
        scoped_rng_state=src_rng,
        sampler_state=src_sampler,
    )

    def _snapshot_targets() -> tuple[
        _SimpleClassifier,
        SGD,
        StepLR,
        EarlyStopping,
        ScopedRNGContext,
        DeterministicEpochSampler,
        dict[str, torch.Tensor],
        dict[str, object],
        dict[str, object],
        dict[str, object],
        dict[str, object],
        int,
        dict[str, object],
    ]:
        tgt_model = _SimpleClassifier(4, 8, 3, seed=99)
        tgt_opt = SGD(tgt_model.parameters(), lr=0.5)
        tgt_sched = StepLR(tgt_opt, step_size=3, gamma=0.2)
        tgt_cb = EarlyStopping(monitor="val_loss", patience=4)
        tgt_cb.wait_count = 1
        tgt_rng = ScopedRNGContext(seed=88, device="cpu")
        tgt_sampler = DeterministicEpochSampler(12, shuffle=True, seed=7, epoch=0)
        set_seed(999)
        return (
            tgt_model,
            tgt_opt,
            tgt_sched,
            tgt_cb,
            tgt_rng,
            tgt_sampler,
            {k: v.clone() for k, v in tgt_model.state_dict().items()},
            copy.deepcopy(tgt_opt.state_dict()),
            copy.deepcopy(tgt_sched.state_dict()),
            copy.deepcopy(tgt_cb.state_dict()),
            tgt_rng.state_dict(),
            tgt_sampler.epoch,
            get_rng_state(),
        )

    def _assert_unchanged(
        tgt_model: _SimpleClassifier,
        tgt_opt: SGD,
        tgt_sched: StepLR,
        tgt_cb: EarlyStopping,
        tgt_rng: ScopedRNGContext,
        tgt_sampler: DeterministicEpochSampler,
        m_snap: dict[str, torch.Tensor],
        opt_snap: dict[str, object],
        sched_snap: dict[str, object],
        cb_snap: dict[str, object],
        rng_snap: dict[str, object],
        sampler_ep: int,
        global_snap: dict[str, object],
    ) -> None:
        for k, v in tgt_model.state_dict().items():
            assert torch.equal(v, m_snap[k])
        assert tgt_opt.state_dict() == opt_snap
        assert tgt_sched.state_dict() == sched_snap
        assert tgt_cb.state_dict() == cb_snap
        cur_rng = tgt_rng.state_dict()
        assert cur_rng["seed"] == rng_snap["seed"]
        assert cur_rng["python_rng_state"] == rng_snap["python_rng_state"]
        assert cur_rng["numpy_rng_state"] == rng_snap["numpy_rng_state"]
        assert torch.equal(cur_rng["cpu_generator_state"], rng_snap["cpu_generator_state"])  # type: ignore[arg-type]
        assert tgt_sampler.epoch == sampler_ep
        cur_global = get_rng_state()
        assert cur_global["python_rng_state"] == global_snap["python_rng_state"]
        assert cur_global["numpy_rng_state"] == global_snap["numpy_rng_state"]
        assert torch.equal(cur_global["torch_cpu_rng_state"], global_snap["torch_cpu_rng_state"])  # type: ignore[arg-type]

    # 1. Sampler config mismatch must fail before ANY mutation
    (
        m, opt, sched, cb, rng, _samp,
        m_snap, opt_snap, sched_snap, cb_snap, rng_snap, _, g_snap,
    ) = _snapshot_targets()
    bad_sampler = DeterministicEpochSampler(99, shuffle=True, seed=7, epoch=0)
    with pytest.raises(UVMCheckpointError, match="num_samples mismatch"):
        load_checkpoint(
            valid_ckpt,
            m,
            optimizer=opt,
            scheduler=sched,
            callbacks=[cb],
            scoped_rng_context=rng,
            sampler=bad_sampler,
            restore_rng=True,
        )
    _assert_unchanged(
        m, opt, sched, cb, rng, bad_sampler,
        m_snap, opt_snap, sched_snap, cb_snap, rng_snap, 0, g_snap,
    )

    # 2. Cross-device RNG policy failure must fail before ANY mutation
    cuda_ckpt = tmp_path / "cuda_preflight.pt"
    raw = torch.load(valid_ckpt, map_location="cpu", weights_only=True)
    raw["scoped_rng_state"]["device"] = "cuda:0"
    raw["scoped_rng_state"]["cuda_generator_state"] = torch.zeros(16, dtype=torch.uint8)
    torch.save(raw, cuda_ckpt)
    (
        m, opt, sched, cb, rng, samp,
        m_snap, opt_snap, sched_snap, cb_snap, rng_snap, ep_snap, g_snap,
    ) = _snapshot_targets()
    with pytest.raises(UVMDeviceError, match="Cross-device ScopedRNGContext"):
        load_checkpoint(
            cuda_ckpt,
            m,
            optimizer=opt,
            scheduler=sched,
            callbacks=[cb],
            scoped_rng_context=rng,
            sampler=samp,
            restore_rng=True,
        )
    _assert_unchanged(
        m, opt, sched, cb, rng, samp,
        m_snap, opt_snap, sched_snap, cb_snap, rng_snap, ep_snap, g_snap,
    )

    # 3. Malformed CPU generator state byte length must fail before ANY mutation
    bad_gen_ckpt = tmp_path / "bad_cpu_gen_len.pt"
    raw_bad = torch.load(valid_ckpt, map_location="cpu", weights_only=True)
    raw_bad["scoped_rng_state"]["cpu_generator_state"] = torch.zeros(16, dtype=torch.uint8)
    torch.save(raw_bad, bad_gen_ckpt)
    (
        m, opt, sched, cb, rng, samp,
        m_snap, opt_snap, sched_snap, cb_snap, rng_snap, ep_snap, g_snap,
    ) = _snapshot_targets()
    with pytest.raises(UVMCheckpointError, match="scoped_rng_state"):
        load_checkpoint(
            bad_gen_ckpt,
            m,
            optimizer=opt,
            scheduler=sched,
            callbacks=[cb],
            scoped_rng_context=rng,
            sampler=samp,
            restore_rng=True,
        )
    _assert_unchanged(
        m, opt, sched, cb, rng, samp,
        m_snap, opt_snap, sched_snap, cb_snap, rng_snap, ep_snap, g_snap,
    )

    # 4. Binding mismatch reports exact differing digest fields without mutation
    alt_binding = BindingHashes(
        architecture_hash=binding.architecture_hash,
        schema_hash="e" * 64,
        spec_hash=binding.spec_hash,
        preprocessing_hash=binding.preprocessing_hash,
        training_hash="d" * 64,
        dataset_hash=binding.dataset_hash,
    )
    (
        m, opt, sched, cb, rng, samp,
        m_snap, opt_snap, sched_snap, cb_snap, rng_snap, ep_snap, g_snap,
    ) = _snapshot_targets()
    with pytest.raises(UVMCheckpointError, match="schema_hash, training_hash"):
        load_checkpoint(
            valid_ckpt,
            m,
            optimizer=opt,
            scheduler=sched,
            callbacks=[cb],
            expected_instance_binding=alt_binding,
            scoped_rng_context=rng,
            sampler=samp,
            restore_rng=True,
        )
    _assert_unchanged(
        m, opt, sched, cb, rng, samp,
        m_snap, opt_snap, sched_snap, cb_snap, rng_snap, ep_snap, g_snap,
    )


@pytest.mark.integration
def test_save_independent_model_prevalidation_and_weights_only_safety(tmp_path: Path) -> None:
    spec, binding = _build_spec_and_binding()
    model = _SimpleClassifier(4, 8, 3, seed=3)
    bundle_root = tmp_path / "bundles"

    bad_binding = BindingHashes(
        architecture_hash="0" * 64,
        schema_hash=binding.schema_hash,
        spec_hash=binding.spec_hash,
    )
    with pytest.raises(UVMCheckpointError, match="architecture_hash"):
        save_independent_model(
            bundle_root,
            model,
            model_id="bad_binding_model",
            task="classification",
            architecture_name=spec.architecture_name,
            architecture_config=spec.architecture_config,
            labels={"0": "zero"},
            preprocessing_config={},
            training_metadata={},
            evaluation_metrics={},
            instance_binding=bad_binding,
        )
    assert not (bundle_root / "bad_binding_model").exists()

    with pytest.raises(UVMConfigError):
        save_independent_model(
            bundle_root,
            model,
            model_id="bad_rng_model",
            task="classification",
            architecture_name=spec.architecture_name,
            architecture_config=spec.architecture_config,
            labels={"0": "zero"},
            preprocessing_config={},
            training_metadata={},
            evaluation_metrics={},
            scoped_rng_state={"format_version": 99},
        )
    assert not (bundle_root / "bad_rng_model").exists()

    with pytest.raises(UVMCheckpointError):
        save_independent_model(
            bundle_root,
            model,
            model_id="bad_sampler_model",
            task="classification",
            architecture_name=spec.architecture_name,
            architecture_config=spec.architecture_config,
            labels={"0": "zero"},
            preprocessing_config={},
            training_metadata={},
            evaluation_metrics={},
            sampler_state={"epoch": -1},
        )
    assert not (bundle_root / "bad_sampler_model").exists()

    with pytest.raises(UVMConfigError):
        save_independent_model(
            bundle_root,
            model,
            model_id="bad_metric_model",
            task="classification",
            architecture_name=spec.architecture_name,
            architecture_config=spec.architecture_config,
            labels={"0": "zero"},
            preprocessing_config={},
            training_metadata={},
            evaluation_metrics={"acc": float("nan")},
        )
    assert not (bundle_root / "bad_metric_model").exists()

    # Arbitrary pickled Python objects are rejected by weights_only=True
    untrusted_ckpt = tmp_path / "untrusted_obj.pt"
    torch.save({"custom": _UntrustedPicklePayload()}, untrusted_ckpt)
    with pytest.raises(UVMCheckpointError, match="Failed to load checkpoint"):
        load_checkpoint(untrusted_ckpt, model)
