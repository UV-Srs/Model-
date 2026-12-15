"""End-to-end hardening tests for UVM Vision v0.2-E training, evaluation, and resume."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from uvm.architectures import (
    UVMBackboneConfig,
    UVMClassifierConfig,
    UVMFCOSDetectorConfig,
    UVMPANNeckConfig,
)
from uvm.core.sampling import DeterministicBatchLoader, DeterministicEpochSampler
from uvm.core.schema import ClassVocabulary
from uvm.core.specs import ModelSpec, TrainingSpec
from uvm.data.vision import (
    UVMNativeClassificationDataset,
    UVMNativeDatasetConfig,
    UVMNativeDetectionDataset,
    VisionImagePreprocessingConfig,
    as_worker_dataset,
    make_classification_collate_fn,
    make_detection_collate_fn,
    sha256_file,
)
from uvm.instances import ModelInstanceFactory
from uvm.instances.scope import InstanceLifecycle
from uvm.tasks import (
    VisionClassificationTask,
    VisionFCOSDetectionTask,
    build_vision_classification_schema,
    build_vision_detection_schema,
)
from uvm.training import (
    Callback,
    CallbackContext,
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    ProgressLogger,
)
from uvm.vision import ChannelSemantics, ImageLayout, PixelRangePolicy, VisionInputSpec


def _rgb_spec() -> VisionInputSpec:
    return VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )


def _write_png(path: Path, size_hw: tuple[int, int], rgb: tuple[int, int, int]) -> None:
    h, w = size_hw
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, :] = np.array(rgb, dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def _cls_arch_config(num_classes: int) -> dict[str, Any]:
    return UVMClassifierConfig(
        backbone=UVMBackboneConfig(
            in_channels=3,
            stem_channels=8,
            stage_channels=(8, 16, 24, 32),
            stage_depths=(1, 1, 1, 1),
            out_indices=(5,),
            use_spp=False,
            min_input_size=64,
            max_stride=32,
        ),
        num_classes=num_classes,
    ).to_dict()


def _det_arch_config(num_classes: int) -> dict[str, Any]:
    return UVMFCOSDetectorConfig(
        backbone=UVMBackboneConfig(
            in_channels=3,
            stem_channels=8,
            stage_channels=(8, 16, 24, 32),
            stage_depths=(1, 1, 1, 1),
            out_indices=(3, 4, 5),
            use_spp=False,
            min_input_size=64,
            max_stride=32,
        ),
        neck=UVMPANNeckConfig(
            in_channels=(16, 24, 32),
            out_channels=16,
        ),
        num_classes=num_classes,
    ).to_dict()


def _write_native_manifest_and_split(
    root: Path,
    *,
    task_type: str,
    vocab: ClassVocabulary,
    records: list[dict[str, Any]],
    split: str = "train",
) -> None:
    split_rel = f"splits/{split}.jsonl"
    split_path = root / split_rel
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(
        "".join(json.dumps(rec) + "\n" for rec in records),
        encoding="utf-8",
    )
    manifest = {
        "format": "uvm_native",
        "format_version": 1,
        "task_type": task_type,
        "vocabulary": vocab.to_dict(),
        "splits": {
            split: {
                "manifest": split_rel,
                "num_samples": len(records),
                "sha256": sha256_file(split_path),
            }
        },
        "default_box_format": "xyxy",
        "default_coordinate_system": "absolute",
    }
    (root / "dataset.json").write_text(json.dumps(manifest), encoding="utf-8")


def _create_native_cls_dataset(
    root: Path,
    vocab: ClassVocabulary,
    num_samples: int = 8,
) -> UVMNativeClassificationDataset:
    records: list[dict[str, Any]] = []
    for idx in range(num_samples):
        cls_id = idx % len(vocab.classes)
        rel_path = f"images/sample_{idx:02d}.png"
        color = (220, 40, 40) if cls_id == 0 else (40, 40, 220)
        _write_png(root / rel_path, (64, 64), color)
        records.append(
            {
                "image_id": f"cls_{idx:02d}",
                "image": rel_path,
                "width": 64,
                "height": 64,
                "label": cls_id,
            }
        )
    _write_native_manifest_and_split(
        root, task_type="classification", vocab=vocab, records=records, split="train"
    )
    cfg = UVMNativeDatasetConfig(
        root=root,
        dataset_name="cls_native_test",
        split="train",
        task_type="classification",
        vocabulary=vocab,
        preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
    )
    return UVMNativeClassificationDataset(cfg)


def _create_native_det_dataset(
    root: Path,
    vocab: ClassVocabulary,
    *,
    include_empty_positive: bool = False,
) -> UVMNativeDetectionDataset:
    records: list[dict[str, Any]] = []
    sample_specs = [
        ("det_0", (200, 40, 40), [[8.0, 8.0, 32.0, 32.0]], [0]),
        ("det_1", (40, 200, 40), [[24.0, 24.0, 56.0, 56.0]], [1]),
        ("det_2", (200, 120, 40), [[10.0, 12.0, 36.0, 42.0]], [0]),
        ("det_3", (40, 120, 200), [[16.0, 18.0, 48.0, 52.0]], [1]),
    ]
    if include_empty_positive:
        sample_specs.extend(
            [
                ("det_empty_0", (30, 30, 30), [], []),
                ("det_empty_1", (60, 60, 60), [], []),
            ]
        )
    for sid, color, boxes, labels in sample_specs:
        rel_path = f"images/{sid}.png"
        _write_png(root / rel_path, (64, 64), color)
        records.append(
            {
                "image_id": sid,
                "image": rel_path,
                "width": 64,
                "height": 64,
                "boxes": boxes,
                "labels": labels,
            }
        )
    _write_native_manifest_and_split(
        root, task_type="detection", vocab=vocab, records=records, split="train"
    )
    cfg = UVMNativeDatasetConfig(
        root=root,
        dataset_name="det_native_test",
        split="train",
        task_type="detection",
        vocabulary=vocab,
        preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
    )
    return UVMNativeDetectionDataset(cfg)


def _assert_state_dicts_equal(lhs: dict[str, torch.Tensor], rhs: dict[str, torch.Tensor]) -> None:
    assert lhs.keys() == rhs.keys()
    for key in lhs:
        assert torch.allclose(lhs[key].cpu(), rhs[key].cpu(), atol=1e-6, rtol=1e-6), (
            f"Mismatch for parameter/buffer {key!r}"
        )


@pytest.mark.integration
def test_vision_classification_hardening_and_resume_parity(tmp_path: Path) -> None:
    vocab = ClassVocabulary(("cat", "dog"))
    train_ds = _create_native_cls_dataset(tmp_path / "cls_train", vocab, num_samples=8)
    val_ds = _create_native_cls_dataset(tmp_path / "cls_val", vocab, num_samples=4)
    collate_fn = make_classification_collate_fn(pad_to_max=True, pad_to_divisible=32)
    val_batches = [collate_fn([val_ds[i] for i in range(len(val_ds))])]

    model_spec_a = ModelSpec(
        architecture_name="uvm_classifier",
        output_schema=build_vision_classification_schema(vocab, input_spec=_rgb_spec()),
        architecture_config=_cls_arch_config(len(vocab.classes)),
        preprocessing_spec=_rgb_spec().to_preprocessing_spec(),
        training_spec=TrainingSpec(
            optimizer_name="adamw",
            learning_rate=1e-3,
            weight_decay=1e-4,
            batch_size=2,
            epochs=3,
            scheduler_name="warmup_lr",
            extra_config={
                "warmup_steps": 1,
                "after_scheduler": "cosine",
                "total_steps": 3,
                "eta_min": 1e-5,
            },
        ),
    )
    model_spec_b = model_spec_a

    task = VisionClassificationTask(vocabulary=vocab, input_spec=_rgb_spec())
    factory_a = ModelInstanceFactory(tmp_path / "inst_a")
    factory_b = ModelInstanceFactory(tmp_path / "inst_b")

    # Run A: uninterrupted 3 epochs with DataLoader(num_workers=2) + sampler + callbacks.
    sampler_a = DeterministicEpochSampler(len(train_ds), shuffle=True, seed=101)
    loader_a = DataLoader(
        as_worker_dataset(train_ds),
        batch_size=2,
        sampler=sampler_a,
        num_workers=2,
        collate_fn=collate_fn,
        timeout=30,
    )
    lr_mon_a = LearningRateMonitor()
    early_a = EarlyStopping(monitor="val_loss", mode="min", patience=10)
    ckpt_cb_a = ModelCheckpoint(
        tmp_path / "cb_ckpt_a",
        monitor="val_loss",
        mode="min",
        model_id="cls_uninterrupted",
        task="classification",
        architecture_name="uvm_classifier",
        architecture_config=model_spec_a.architecture_config,
    )
    prog_a = ProgressLogger(log_fn=lambda _msg: None)
    torch.manual_seed(77)
    inst_a = factory_a.create(model_spec_a, model_id="cls_uninterrupted", task=task, seed=77)
    hist_a = inst_a.train(
        loader_a,
        epochs=3,
        val_loader=val_batches,
        gradient_accumulation_steps=2,
        grad_clip_max_norm=1.0,
        callbacks=[lr_mon_a, early_a, ckpt_cb_a, prog_a],
        auto_checkpoint=True,
    )
    state_a = {k: v.clone() for k, v in inst_a.model.state_dict().items()}
    inst_a.close()

    # Run B: 2 epochs -> auto_checkpoint -> resume with callbacks & sampler -> 1 more epoch.
    sampler_b1 = DeterministicEpochSampler(len(train_ds), shuffle=True, seed=101)
    loader_b1 = DataLoader(
        as_worker_dataset(train_ds),
        batch_size=2,
        sampler=sampler_b1,
        num_workers=2,
        collate_fn=collate_fn,
        timeout=30,
    )
    lr_mon_b = LearningRateMonitor()
    early_b = EarlyStopping(monitor="val_loss", mode="min", patience=10)
    ckpt_cb_b = ModelCheckpoint(
        tmp_path / "cb_ckpt_b",
        monitor="val_loss",
        mode="min",
        model_id="cls_resumed",
        task="classification",
        architecture_name="uvm_classifier",
        architecture_config=model_spec_b.architecture_config,
    )
    prog_b = ProgressLogger(log_fn=lambda _msg: None)
    torch.manual_seed(77)
    inst_b = factory_b.create(model_spec_b, model_id="cls_resumed", task=task, seed=77)
    inst_b.train(
        loader_b1,
        epochs=2,
        val_loader=val_batches,
        gradient_accumulation_steps=2,
        grad_clip_max_norm=1.0,
        callbacks=[lr_mon_b, early_b, ckpt_cb_b, prog_b],
        auto_checkpoint=True,
    )
    inst_b.close()

    sampler_b2 = DeterministicEpochSampler(len(train_ds), shuffle=True, seed=101)
    loader_b2 = DataLoader(
        as_worker_dataset(train_ds),
        batch_size=2,
        sampler=sampler_b2,
        num_workers=2,
        collate_fn=collate_fn,
        timeout=30,
    )
    lr_mon_b_res = LearningRateMonitor()
    early_b_res = EarlyStopping(monitor="val_loss", mode="min", patience=10)
    ckpt_cb_b_res = ModelCheckpoint(
        tmp_path / "cb_ckpt_b",
        monitor="val_loss",
        mode="min",
        model_id="cls_resumed",
        task="classification",
        architecture_name="uvm_classifier",
        architecture_config=model_spec_b.architecture_config,
    )
    prog_b_res = ProgressLogger(log_fn=lambda _msg: None)
    inst_b_res = factory_b.resume(
        "cls_resumed",
        task=task,
        sampler=loader_b2,
        callbacks=[lr_mon_b_res, early_b_res, ckpt_cb_b_res, prog_b_res],
    )
    hist_b = inst_b_res.train(
        loader_b2,
        epochs=1,
        val_loader=val_batches,
        gradient_accumulation_steps=2,
        grad_clip_max_norm=1.0,
        callbacks=[lr_mon_b_res, early_b_res, ckpt_cb_b_res, prog_b_res],
        auto_checkpoint=True,
    )
    state_b = {k: v.clone() for k, v in inst_b_res.model.state_dict().items()}
    inst_b_res.close()

    _assert_state_dicts_equal(state_a, state_b)
    assert len(hist_a) == 3
    assert len(hist_b) == 3
    assert lr_mon_a.state_dict() == lr_mon_b_res.state_dict()
    assert sampler_a.epoch == sampler_b2.epoch
    assert hist_b.epochs[-1].val_accuracy is not None


@pytest.mark.integration
def test_vision_detection_hardening_empty_positives_failure_and_resume_parity(
    tmp_path: Path,
) -> None:
    vocab = ClassVocabulary(("helmet", "vest"))
    train_ds = _create_native_det_dataset(
        tmp_path / "det_train",
        vocab,
        include_empty_positive=True,
    )
    val_ds = _create_native_det_dataset(
        tmp_path / "det_val",
        vocab,
        include_empty_positive=False,
    )
    collate_fn = make_detection_collate_fn(pad_to_max=True, pad_to_divisible=32)
    val_batches = [collate_fn([val_ds[i] for i in range(len(val_ds))])]

    spec_a = ModelSpec(
        architecture_name="uvm_fcos_detector",
        output_schema=build_vision_detection_schema(
            vocab, input_spec=_rgb_spec(), box_format="xyxy"
        ),
        architecture_config=_det_arch_config(len(vocab.classes)),
        preprocessing_spec=_rgb_spec().to_preprocessing_spec(),
        training_spec=TrainingSpec(
            optimizer_name="adamw",
            learning_rate=1e-3,
            weight_decay=1e-4,
            batch_size=2,
            epochs=3,
            scheduler_name="warmup_lr",
            extra_config={
                "warmup_steps": 1,
                "after_scheduler": "linear",
                "after_total_iters": 2,
                "after_end_factor": 0.2,
            },
        ),
    )
    spec_b = spec_a

    task = VisionFCOSDetectionTask(vocabulary=vocab, input_spec=_rgb_spec())
    factory_a = ModelInstanceFactory(tmp_path / "det_inst_a")
    factory_b = ModelInstanceFactory(tmp_path / "det_inst_b")

    # Also exercise DeterministicBatchLoader parity alongside DataLoader(num_workers=2).
    det_loader_a = DeterministicBatchLoader(
        [train_ds[i] for i in range(len(train_ds))],
        batch_size=2,
        shuffle=True,
        seed=55,
        collate_fn=collate_fn,
    )
    lr_a = LearningRateMonitor()
    early_a = EarlyStopping(monitor="val_loss", mode="min", patience=10)
    torch.manual_seed(88)
    inst_a = factory_a.create(spec_a, model_id="det_uninterrupted", task=task, seed=88)
    hist_a = inst_a.train(
        det_loader_a,
        epochs=3,
        val_loader=val_batches,
        gradient_accumulation_steps=2,
        grad_clip_max_norm=2.0,
        callbacks=[lr_a, early_a],
        auto_checkpoint=True,
    )
    state_a = {k: v.clone() for k, v in inst_a.model.state_dict().items()}
    inst_a.close()

    det_loader_b1 = DeterministicBatchLoader(
        [train_ds[i] for i in range(len(train_ds))],
        batch_size=2,
        shuffle=True,
        seed=55,
        collate_fn=collate_fn,
    )
    lr_b = LearningRateMonitor()
    early_b = EarlyStopping(monitor="val_loss", mode="min", patience=10)
    torch.manual_seed(88)
    inst_b = factory_b.create(spec_b, model_id="det_resumed", task=task, seed=88)
    inst_b.train(
        det_loader_b1,
        epochs=1,
        val_loader=val_batches,
        gradient_accumulation_steps=2,
        grad_clip_max_norm=2.0,
        callbacks=[lr_b, early_b],
        auto_checkpoint=True,
    )
    inst_b.close()

    det_loader_b2 = DeterministicBatchLoader(
        [train_ds[i] for i in range(len(train_ds))],
        batch_size=2,
        shuffle=True,
        seed=55,
        collate_fn=collate_fn,
    )
    lr_b_res = LearningRateMonitor()
    early_b_res = EarlyStopping(monitor="val_loss", mode="min", patience=10)
    inst_b_res = factory_b.resume(
        "det_resumed",
        task=task,
        sampler=det_loader_b2,
        callbacks=[lr_b_res, early_b_res],
    )
    hist_b = inst_b_res.train(
        det_loader_b2,
        epochs=2,
        val_loader=val_batches,
        gradient_accumulation_steps=2,
        grad_clip_max_norm=2.0,
        callbacks=[lr_b_res, early_b_res],
        auto_checkpoint=True,
    )
    state_b = {k: v.clone() for k, v in inst_b_res.model.state_dict().items()}
    inst_b_res.close()

    _assert_state_dicts_equal(state_a, state_b)
    assert len(hist_a) == 3
    assert len(hist_b) == 3
    assert lr_a.state_dict() == lr_b_res.state_dict()
    assert "map" in hist_b.epochs[-1].val_metrics
    assert "map_50" in hist_b.epochs[-1].val_metrics

    # Verify mid-run failure during epoch 2 preserves epoch 1 progress without corrupting state.
    class _FailEpoch2(Callback):
        def on_epoch_begin(self, epoch: int, context: CallbackContext) -> None:
            if epoch == 2:
                raise RuntimeError("det epoch 2 failure")

    fail_factory = ModelInstanceFactory(tmp_path / "det_fail")
    fail_spec = spec_a
    fail_loader = DataLoader(
        as_worker_dataset(train_ds),
        batch_size=3,
        sampler=DeterministicEpochSampler(len(train_ds), shuffle=True, seed=9),
        num_workers=2,
        collate_fn=collate_fn,
        timeout=30,
    )
    fail_inst = fail_factory.create(fail_spec, model_id="det_fail_midrun", task=task, seed=88)
    with pytest.raises(RuntimeError, match="det epoch 2 failure"):
        fail_inst.train(
            fail_loader,
            epochs=3,
            gradient_accumulation_steps=2,
            callbacks=[_FailEpoch2()],
        )
    assert fail_inst.current_epoch == 1
    assert fail_inst.global_step == 1
    fail_inst.close()


@pytest.mark.cuda
@pytest.mark.integration
def test_vision_training_hardening_cuda_smoke(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable on host")
    vocab = ClassVocabulary(("cat", "dog"))
    train_ds = _create_native_cls_dataset(tmp_path / "cls_cuda", vocab, num_samples=4)
    collate_fn = make_classification_collate_fn(pad_to_max=True, pad_to_divisible=32)
    batches = [collate_fn([train_ds[i] for i in range(len(train_ds))])]
    spec = ModelSpec(
        architecture_name="uvm_classifier",
        output_schema=build_vision_classification_schema(vocab, input_spec=_rgb_spec()),
        architecture_config=_cls_arch_config(len(vocab.classes)),
        preprocessing_spec=_rgb_spec().to_preprocessing_spec(),
        training_spec=TrainingSpec(
            optimizer_name="adamw",
            learning_rate=1e-3,
            batch_size=4,
            epochs=2,
            scheduler_name="linear_lr",
        ),
    )
    task = VisionClassificationTask(vocabulary=vocab, input_spec=_rgb_spec())
    factory = ModelInstanceFactory(tmp_path / "inst_cuda")
    inst = factory.create(spec, model_id="cls_cuda_smoke", task=task, device="cuda", seed=17)
    hist = inst.train(batches, epochs=2, auto_checkpoint=True)
    assert len(hist) == 2
    inst.close()


@pytest.mark.integration
def test_vision_partial_epoch_failure_preserves_completed_steps_and_resumes(
    tmp_path: Path,
) -> None:
    vocab = ClassVocabulary(("cat", "dog"))
    train_ds = _create_native_cls_dataset(tmp_path / "cls_partial", vocab, num_samples=8)
    collate_fn = make_classification_collate_fn(pad_to_max=True, pad_to_divisible=32)
    batches = [
        collate_fn([train_ds[0], train_ds[1]]),
        collate_fn([train_ds[2], train_ds[3]]),
        collate_fn([train_ds[4], train_ds[5]]),
        collate_fn([train_ds[6], train_ds[7]]),
    ]

    class _FailAfterFirstStepInEpoch2:
        def __init__(self, items: list[Any]) -> None:
            self._items = items
            self._epoch = 0

        def __iter__(self):
            self._epoch += 1
            for idx, item in enumerate(self._items):
                if self._epoch == 2 and idx == 2:
                    raise RuntimeError("partial epoch 2 batch failure")
                yield item

    spec = ModelSpec(
        architecture_name="uvm_classifier",
        output_schema=build_vision_classification_schema(vocab, input_spec=_rgb_spec()),
        architecture_config=_cls_arch_config(len(vocab.classes)),
        preprocessing_spec=_rgb_spec().to_preprocessing_spec(),
        training_spec=TrainingSpec(
            optimizer_name="adamw",
            learning_rate=1e-3,
            batch_size=2,
            epochs=3,
            scheduler_name="linear_lr",
        ),
    )
    task = VisionClassificationTask(vocabulary=vocab, input_spec=_rgb_spec())
    factory = ModelInstanceFactory(tmp_path / "inst_partial")
    inst = factory.create(spec, model_id="cls_partial_fail", task=task, seed=41)

    with pytest.raises(RuntimeError, match="partial epoch 2 batch failure"):
        inst.train(
            _FailAfterFirstStepInEpoch2(batches),
            epochs=3,
            gradient_accumulation_steps=2,
        )

    assert inst.current_epoch == 1
    assert inst.global_step == 3
    assert len(inst.history) == 1
    assert inst.scope.lifecycle == InstanceLifecycle.PAUSED

    hist = inst.train(batches, epochs=1, gradient_accumulation_steps=2)
    assert inst.current_epoch == 2
    assert inst.global_step == 5
    assert len(hist) == 2
    inst.close()
