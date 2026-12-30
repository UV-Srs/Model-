"""End-to-end public API integration tests for UVM Vision v0.3 A3-4."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from uvm.api import (
    DatasetPreparationConfig,
    EvaluationRunConfig,
    TrainingRunConfig,
    compare_models,
    evaluate_model,
    load_config_json,
    prepare_dataset,
    save_config_json,
    train_model,
)
from uvm.architectures import (
    UVMCounterConfig,
    UVMRegressorConfig,
    UVMSegmenterConfig,
)
from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.schema import ClassVocabulary
from uvm.core.specs import TrainingSpec
from uvm.data.vision import sha256_file
from uvm.evaluation.diagnostics import (
    CountingDiagnostics,
    RegressionDiagnostics,
    SegmentationDiagnostics,
)
from uvm.instances.factory import ModelInstanceFactory
from uvm.tasks import (
    TargetNormalization,
    VisionCountingLossConfig,
    VisionCountingTask,
    VisionRegressionLossConfig,
    VisionRegressionTask,
    VisionSegmentationLossConfig,
    VisionSegmentationTask,
)
from uvm.vision.core import ChannelSemantics, ImageLayout, PixelRangePolicy, VisionInputSpec
from uvm.vision.inputs import VisionImageBatch

pytestmark = pytest.mark.integration


def _make_input_spec() -> VisionInputSpec:
    return VisionInputSpec(
        num_channels=3,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )


def _write_rgb_png(path: Path, value: int, *, size: tuple[int, int] = (64, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0], 3), value, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def _write_mask_png(
    path: Path,
    *,
    class_id: int,
    ignore_index: int | None = None,
    size: tuple[int, int] = (64, 64),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0]), dtype=np.uint8)
    arr[:, size[0] // 2 :] = class_id
    if ignore_index is not None:
        arr[0:4, 0:4] = ignore_index
    Image.fromarray(arr, mode="L").save(path, format="PNG")


def _make_training_spec(*, batch_size: int = 2, epochs: int = 2, seed: int = 13) -> TrainingSpec:
    return TrainingSpec(
        optimizer_name="adam",
        learning_rate=1e-3,
        batch_size=batch_size,
        epochs=epochs,
        seed=seed,
    )


def _write_native_manifest(
    root: Path,
    *,
    task_type: str,
    records: list[dict[str, Any]],
    extra_manifest: dict[str, Any] | None = None,
) -> None:
    sp = root / "splits" / "train.jsonl"
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    manifest: dict[str, Any] = {
        "format": "uvm_native",
        "format_version": 1,
        "task_type": task_type,
        "splits": {
            "train": {
                "manifest": "splits/train.jsonl",
                "num_samples": len(records),
                "sha256": sha256_file(sp),
            }
        },
    }
    if extra_manifest:
        manifest.update(extra_manifest)
    (root / "dataset.json").write_text(json.dumps(manifest), encoding="utf-8")


def _create_native_segmentation_dataset(root: Path, *, num_samples: int = 6) -> ClassVocabulary:
    vocab = ClassVocabulary(classes=("background", "foreground"))
    records: list[dict[str, Any]] = []
    for idx in range(num_samples):
        img_rel = f"images/img_{idx}.png"
        mask_rel = f"masks/mask_{idx}.png"
        _write_rgb_png(root / img_rel, 40 + idx * 15)
        _write_mask_png(
            root / mask_rel,
            class_id=1,
            ignore_index=255 if idx % 2 == 0 else None,
        )
        records.append(
            {
                "image_id": f"seg_{idx}",
                "image": img_rel,
                "mask": mask_rel,
                "height": 64,
                "width": 64,
            }
        )
    _write_native_manifest(
        root,
        task_type="semantic_segmentation",
        records=records,
        extra_manifest={"ignore_index": 255, "vocabulary": vocab.to_dict()},
    )
    return vocab


def _create_native_regression_dataset(root: Path, *, num_samples: int = 6) -> None:
    records: list[dict[str, Any]] = []
    for idx in range(num_samples):
        img_rel = f"images/reg_{idx}.png"
        _write_rgb_png(root / img_rel, 30 + idx * 20)
        t0 = 10.0 + float(idx)
        t1 = 0.0 if idx == 0 else (20.0 + 2.0 * float(idx))
        rec: dict[str, Any] = {
            "image_id": f"reg_{idx}",
            "image": img_rel,
            "targets": [t0, t1],
        }
        if idx == 0:
            rec["valid_mask"] = [True, False]
        records.append(rec)
    _write_native_manifest(
        root,
        task_type="regression",
        records=records,
        extra_manifest={
            "target_names": ["width_mm", "height_mm"],
            "units": {"width_mm": "mm", "height_mm": "mm"},
        },
    )


def _create_native_counting_dataset(root: Path, *, num_samples: int = 6) -> None:
    records: list[dict[str, Any]] = []
    for idx in range(num_samples):
        img_rel = f"images/cnt_{idx}.png"
        _write_rgb_png(root / img_rel, 20 + idx * 25)
        count_val = 0.0 if idx == 0 else float(idx * 2)
        records.append(
            {
                "image_id": f"cnt_{idx}",
                "image": img_rel,
                "count": count_val,
            }
        )
    _write_native_manifest(
        root,
        task_type="counting",
        records=records,
        extra_manifest={"unit": "bolts"},
    )


def test_api_e2e_semantic_segmentation_lifecycle_and_compare(tmp_path: Path) -> None:
    ds_root = tmp_path / "seg_ds"
    ws_root = tmp_path / "workspaces"
    vocab = _create_native_segmentation_dataset(ds_root)
    input_spec = _make_input_spec()

    bundle = prepare_dataset(
        DatasetPreparationConfig(
            source_root=ds_root,
            dataset_format="uvm_native",
            task_type="semantic_segmentation",
            dataset_name="seg_toy",
            input_spec=input_spec,
            split_ratios={"train": 0.67, "val": 0.33},
            split_seed=7,
            vocabulary=vocab,
            ignore_index=255,
        )
    )
    assert bundle.vocabulary == vocab
    assert bundle.ignore_index == 255

    arch_cfg_a = UVMSegmenterConfig(preset="tiny", num_classes=2).to_dict()
    arch_cfg_b = UVMSegmenterConfig(preset="tiny", num_classes=2, activation="relu").to_dict()
    seg_loss = VisionSegmentationLossConfig(ce_weight=1.0, dice_weight=0.5)

    for model_id, arch_cfg in (("seg_a", arch_cfg_a), ("seg_b", arch_cfg_b)):
        tr_cfg = TrainingRunConfig(
            model_id=model_id,
            architecture_name="uvm_segmenter",
            architecture_config=arch_cfg,
            training_spec=_make_training_spec(),
            workspace_root=ws_root,
            segmentation_loss_config=seg_loss,
            ignore_index=255,
        )
        tr_res = train_model(tr_cfg, bundle)
        assert tr_res.final_epoch == 2
        assert tr_res.model_spec.task_type == "semantic_segmentation"

        ev_res = evaluate_model(
            EvaluationRunConfig(
                model_id=model_id,
                workspace_root=ws_root,
                eval_split="val",
                batch_size=2,
            ),
            bundle,
        )
        assert ev_res.diagnostic_report is not None
        assert isinstance(
            ev_res.diagnostic_report.segmentation_diagnostics, SegmentationDiagnostics
        )
        assert "seg_mean_iou" in ev_res.eval_result.metrics
        assert "pixel_accuracy" in ev_res.eval_result.metrics

    val_ref = bundle.splits["val"].to_dataset_reference()
    cmp_report = compare_models(
        metric_name="seg_mean_iou",
        workspace_root=ws_root,
        model_ids=["seg_a", "seg_b"],
        dataset_refs={"seg_a": val_ref, "seg_b": val_ref},
    )
    assert cmp_report.entries[0].model_id in ("seg_a", "seg_b")

    # Reload checkpoint and run task prediction
    factory = ModelInstanceFactory(ws_root)
    eval_task = VisionSegmentationTask(vocabulary=vocab, ignore_index=255, input_spec=input_spec)
    inst = factory.load_for_evaluation("seg_a", selector="best", task=eval_task)
    try:
        sample = bundle.splits["val"][0]
        batch_imgs = VisionImageBatch.from_images([sample.image])
        pred = eval_task.predict(inst.model, batch_imgs)
        assert tuple(pred.predicted_masks.shape) == (1, 64, 64)
    finally:
        inst.close()


def test_api_e2e_regression_with_normalization_and_nan_masking(tmp_path: Path) -> None:
    ds_root = tmp_path / "reg_ds"
    ws_root = tmp_path / "workspaces"
    _create_native_regression_dataset(ds_root)
    input_spec = _make_input_spec()

    bundle = prepare_dataset(
        DatasetPreparationConfig(
            source_root=ds_root,
            dataset_format="uvm_native",
            task_type="regression",
            dataset_name="reg_toy",
            input_spec=input_spec,
            split_ratios={"train": 0.67, "val": 0.33},
            split_seed=11,
            target_names=("width_mm", "height_mm"),
            units={"width_mm": "mm", "height_mm": "mm"},
        )
    )
    assert bundle.vocabulary is None
    assert bundle.target_names == ("width_mm", "height_mm")
    assert bundle.units == {"width_mm": "mm", "height_mm": "mm"}

    norm = TargetNormalization(mean=(12.0, 24.0), std=(2.0, 4.0))
    reg_loss = VisionRegressionLossConfig(loss_type="huber", huber_delta=1.0)

    tr_cfg_a = TrainingRunConfig(
        model_id="reg_a",
        architecture_name="uvm_regressor",
        architecture_config=UVMRegressorConfig(preset="tiny", target_dim=2).to_dict(),
        training_spec=_make_training_spec(),
        workspace_root=ws_root,
        target_normalization=norm,
        regression_loss_config=reg_loss,
    )
    # Verify JSON round-trip preserves TargetNormalization & VisionRegressionLossConfig
    cfg_path = tmp_path / "reg_cfg.json"
    save_config_json(tr_cfg_a, cfg_path)
    loaded_cfg = load_config_json(cfg_path, workspace_root=ws_root)
    assert loaded_cfg.target_normalization == norm
    assert loaded_cfg.regression_loss_config == reg_loss

    tr_res_a = train_model(loaded_cfg, bundle)
    assert "target_normalization" in tr_res_a.model_spec.output_schema.metadata

    tr_cfg_b = TrainingRunConfig(
        model_id="reg_b",
        architecture_name="uvm_regressor",
        architecture_config=UVMRegressorConfig(
            preset="tiny", target_dim=2, activation="relu"
        ).to_dict(),
        training_spec=_make_training_spec(),
        workspace_root=ws_root,
        target_normalization=norm,
        regression_loss_config=reg_loss,
    )
    train_model(tr_cfg_b, bundle)

    reg_metric = ""
    for mid in ("reg_a", "reg_b"):
        ev_res = evaluate_model(
            EvaluationRunConfig(
                model_id=mid,
                workspace_root=ws_root,
                eval_split="val",
                batch_size=2,
            ),
            bundle,
        )
        assert ev_res.diagnostic_report is not None
        assert isinstance(
            ev_res.diagnostic_report.regression_diagnostics, RegressionDiagnostics
        )
        reg_metric = ev_res.eval_result.primary_metric_name
        assert math.isfinite(ev_res.eval_result.primary_metric_value)

    val_ref = bundle.splits["val"].to_dataset_reference()
    cmp_report = compare_models(
        metric_name=reg_metric,
        workspace_root=ws_root,
        model_ids=["reg_a", "reg_b"],
        dataset_refs={"reg_a": val_ref, "reg_b": val_ref},
    )
    assert cmp_report.entries[0].model_id in ("reg_a", "reg_b")

    # Verify reload + predict returns denormalized predictions
    factory = ModelInstanceFactory(ws_root)
    pred_task = VisionRegressionTask(
        target_names=("width_mm", "height_mm"),
        units={"width_mm": "mm", "height_mm": "mm"},
        target_normalization=norm,
        input_spec=input_spec,
    )
    inst = factory.load_for_evaluation("reg_a", selector="best", task=pred_task)
    try:
        sample = bundle.splits["val"][0]
        batch_imgs = VisionImageBatch.from_images([sample.image])
        pred = pred_task.predict(inst.model, batch_imgs)
        assert tuple(pred.values.shape) == (1, 2)
        assert pred.units == {"width_mm": "mm", "height_mm": "mm"}
    finally:
        inst.close()


def test_api_e2e_counting_lifecycle_and_spawn_workers(tmp_path: Path) -> None:
    ds_root = tmp_path / "cnt_ds"
    ws_root = tmp_path / "workspaces"
    _create_native_counting_dataset(ds_root)
    input_spec = _make_input_spec()

    bundle = prepare_dataset(
        DatasetPreparationConfig(
            source_root=ds_root,
            dataset_format="uvm_native",
            task_type="counting",
            dataset_name="cnt_toy",
            input_spec=input_spec,
            split_ratios={"train": 0.67, "val": 0.33},
            split_seed=19,
            unit="bolts",
        )
    )
    assert bundle.vocabulary is None
    assert bundle.unit == "bolts"

    cnt_loss = VisionCountingLossConfig(loss_type="l1")
    for mid, act in (("cnt_a", "silu"), ("cnt_b", "relu")):
        tr_cfg = TrainingRunConfig(
            model_id=mid,
            architecture_name="uvm_counter",
            architecture_config=UVMCounterConfig(preset="tiny", activation=act).to_dict(),
            training_spec=_make_training_spec(),
            workspace_root=ws_root,
            counting_loss_config=cnt_loss,
            unit="bolts",
        )
        tr_res = train_model(tr_cfg, bundle)
        assert tr_res.model_spec.output_schema.units == {"count": "bolts"}

        ev_res = evaluate_model(
            EvaluationRunConfig(
                model_id=mid,
                workspace_root=ws_root,
                eval_split="val",
                batch_size=2,
            ),
            bundle,
        )
        assert ev_res.diagnostic_report is not None
        assert isinstance(ev_res.diagnostic_report.counting_diagnostics, CountingDiagnostics)
        assert "count_mae" in ev_res.eval_result.metrics

    val_ref = bundle.splits["val"].to_dataset_reference()
    cmp_report = compare_models(
        metric_name="count_mae",
        workspace_root=ws_root,
        model_ids=["cnt_a", "cnt_b"],
        dataset_refs={"cnt_a": val_ref, "cnt_b": val_ref},
    )
    assert cmp_report.entries[0].model_id in ("cnt_a", "cnt_b")

    # Windows spawn num_workers=2 smoke check on unsplit BaseVisionDataset
    full_bundle = prepare_dataset(
        DatasetPreparationConfig(
            source_root=ds_root,
            dataset_format="uvm_native",
            task_type="counting",
            dataset_name="cnt_full",
            input_spec=input_spec,
            unit="bolts",
        )
    )
    tr_workers = TrainingRunConfig(
        model_id="cnt_workers",
        architecture_name="uvm_counter",
        architecture_config=UVMCounterConfig(preset="tiny").to_dict(),
        training_spec=_make_training_spec(epochs=1),
        workspace_root=ws_root,
        train_split="train",
        val_split=None,
        num_workers=2,
    )
    train_model(tr_workers, full_bundle)
    ev_workers = evaluate_model(
        EvaluationRunConfig(
            model_id="cnt_workers",
            workspace_root=ws_root,
            eval_split="train",
            batch_size=2,
            num_workers=2,
        ),
        full_bundle,
        selector="last",
    )
    assert math.isfinite(ev_workers.eval_result.loss)

    # Verify reload + predict on counting
    factory = ModelInstanceFactory(ws_root)
    cnt_task = VisionCountingTask(unit="bolts", input_spec=input_spec)
    inst = factory.load_for_evaluation("cnt_a", selector="best", task=cnt_task)
    try:
        sample = bundle.splits["val"][0]
        batch_imgs = VisionImageBatch.from_images([sample.image])
        pred = cnt_task.predict(inst.model, batch_imgs)
        assert pred.unit == "bolts"
        assert tuple(pred.raw_counts.shape) == (1,)
    finally:
        inst.close()


def test_api_a3_negative_validations(tmp_path: Path) -> None:
    input_spec = _make_input_spec()
    with pytest.raises(UVMConfigError, match="does not support task_type"):
        DatasetPreparationConfig(
            source_root=tmp_path,
            dataset_format="yolo",
            task_type="semantic_segmentation",
            dataset_name="bad",
            input_spec=input_spec,
        )

    with pytest.raises(UVMConfigError, match="does not support task_type"):
        DatasetPreparationConfig(
            source_root=tmp_path,
            dataset_format="coco",
            task_type="regression",
            dataset_name="bad",
            input_spec=input_spec,
        )

    with pytest.raises(UVMConfigError, match="Unknown TrainingRunConfig fields"):
        TrainingRunConfig.from_dict({"unknown_field": 1})

    # Incompatible task comparison must fail loudly
    seg_root = tmp_path / "seg_ds"
    cnt_root = tmp_path / "cnt_ds"
    ws_root = tmp_path / "workspaces"
    vocab = _create_native_segmentation_dataset(seg_root, num_samples=4)
    _create_native_counting_dataset(cnt_root, num_samples=4)

    seg_bundle = prepare_dataset(
        DatasetPreparationConfig(
            source_root=seg_root,
            dataset_format="uvm_native",
            task_type="semantic_segmentation",
            dataset_name="seg",
            input_spec=input_spec,
            vocabulary=vocab,
        )
    )
    cnt_bundle = prepare_dataset(
        DatasetPreparationConfig(
            source_root=cnt_root,
            dataset_format="uvm_native",
            task_type="counting",
            dataset_name="cnt",
            input_spec=input_spec,
        )
    )

    train_model(
        TrainingRunConfig(
            model_id="m_seg",
            architecture_name="uvm_segmenter",
            architecture_config=UVMSegmenterConfig(preset="tiny", num_classes=2).to_dict(),
            training_spec=_make_training_spec(epochs=1),
            workspace_root=ws_root,
            val_split=None,
        ),
        seg_bundle,
    )
    train_model(
        TrainingRunConfig(
            model_id="m_cnt",
            architecture_name="uvm_counter",
            architecture_config=UVMCounterConfig(preset="tiny").to_dict(),
            training_spec=_make_training_spec(epochs=1),
            workspace_root=ws_root,
            val_split=None,
        ),
        cnt_bundle,
    )
    ev_seg = evaluate_model(
        EvaluationRunConfig(model_id="m_seg", workspace_root=ws_root, eval_split="train"),
        seg_bundle,
        selector="last",
    )
    ev_cnt = evaluate_model(
        EvaluationRunConfig(model_id="m_cnt", workspace_root=ws_root, eval_split="train"),
        cnt_bundle,
        selector="last",
    )
    with pytest.raises(UVMDataValidationError):
        compare_models(metric_name="loss", snapshots=[ev_seg.snapshot, ev_cnt.snapshot])


def test_api_e2e_split_subset_windows_spawn_workers(tmp_path: Path) -> None:
    """TEST A: Split-subset worker safety for train_model (val_split, aug=None) and evaluate."""
    ds_root = tmp_path / "cnt_split_ds"
    ws_root = tmp_path / "workspaces"
    _create_native_counting_dataset(ds_root, num_samples=6)
    input_spec = _make_input_spec()

    bundle = prepare_dataset(
        DatasetPreparationConfig(
            source_root=ds_root,
            dataset_format="uvm_native",
            task_type="counting",
            dataset_name="cnt_split",
            input_spec=input_spec,
            split_ratios={"train": 0.67, "val": 0.33},
            split_seed=23,
            unit="bolts",
        )
    )
    assert len(bundle.splits["train"]) == 4
    assert len(bundle.splits["val"]) == 2

    tr_res = train_model(
        TrainingRunConfig(
            model_id="cnt_split_workers",
            architecture_name="uvm_counter",
            architecture_config=UVMCounterConfig(preset="tiny").to_dict(),
            training_spec=_make_training_spec(batch_size=2, epochs=1),
            workspace_root=ws_root,
            train_split="train",
            val_split="val",
            augmentation=None,
            num_workers=2,
            unit="bolts",
        ),
        bundle,
    )
    assert tr_res.final_epoch == 1

    ev_res = evaluate_model(
        EvaluationRunConfig(
            model_id="cnt_split_workers",
            workspace_root=ws_root,
            eval_split="val",
            batch_size=2,
            num_workers=2,
        ),
        bundle,
        selector="best",
    )
    assert ev_res.snapshot.num_samples == len(bundle.splits["val"])
    assert math.isfinite(ev_res.eval_result.loss)


def test_api_e2e_task_specific_resume(tmp_path: Path) -> None:
    """TEST B: Resume=True for segmentation, regression (TargetNormalization), and counting."""
    ws_root = tmp_path / "workspaces"
    input_spec = _make_input_spec()

    # 1. Semantic segmentation resume
    seg_root = tmp_path / "seg_ds"
    vocab = _create_native_segmentation_dataset(seg_root, num_samples=6)
    seg_bundle = prepare_dataset(
        DatasetPreparationConfig(
            source_root=seg_root,
            dataset_format="uvm_native",
            task_type="semantic_segmentation",
            dataset_name="seg_res",
            input_spec=input_spec,
            split_ratios={"train": 0.67, "val": 0.33},
            split_seed=5,
            vocabulary=vocab,
            ignore_index=255,
        )
    )
    train_model(
        TrainingRunConfig(
            model_id="seg_resume",
            architecture_name="uvm_segmenter",
            architecture_config=UVMSegmenterConfig(preset="tiny", num_classes=2).to_dict(),
            training_spec=_make_training_spec(epochs=1),
            workspace_root=ws_root,
        ),
        seg_bundle,
    )
    seg_resumed = train_model(
        TrainingRunConfig(
            model_id="seg_resume",
            architecture_name="uvm_segmenter",
            architecture_config=UVMSegmenterConfig(preset="tiny", num_classes=2).to_dict(),
            training_spec=_make_training_spec(epochs=1),
            workspace_root=ws_root,
            resume=True,
            resume_selector="last",
        ),
        seg_bundle,
    )
    assert seg_resumed.final_epoch == 2

    # 2. Regression resume preserving TargetNormalization
    reg_root = tmp_path / "reg_ds"
    _create_native_regression_dataset(reg_root, num_samples=6)
    reg_bundle = prepare_dataset(
        DatasetPreparationConfig(
            source_root=reg_root,
            dataset_format="uvm_native",
            task_type="regression",
            dataset_name="reg_res",
            input_spec=input_spec,
            split_ratios={"train": 0.67, "val": 0.33},
            split_seed=5,
            target_names=("width_mm", "height_mm"),
            units={"width_mm": "mm", "height_mm": "mm"},
        )
    )
    norm = TargetNormalization(mean=(12.0, 24.0), std=(2.0, 4.0))
    train_model(
        TrainingRunConfig(
            model_id="reg_resume",
            architecture_name="uvm_regressor",
            architecture_config=UVMRegressorConfig(preset="tiny", target_dim=2).to_dict(),
            training_spec=_make_training_spec(epochs=1),
            workspace_root=ws_root,
            target_normalization=norm,
        ),
        reg_bundle,
    )
    reg_resumed = train_model(
        TrainingRunConfig(
            model_id="reg_resume",
            architecture_name="uvm_regressor",
            architecture_config=UVMRegressorConfig(preset="tiny", target_dim=2).to_dict(),
            training_spec=_make_training_spec(epochs=1),
            workspace_root=ws_root,
            target_normalization=norm,
            resume=True,
            resume_selector="last",
        ),
        reg_bundle,
    )
    assert reg_resumed.final_epoch == 2
    assert reg_resumed.model_spec.output_schema.metadata["target_normalization"] == {
        "mean": (12.0, 24.0),
        "std": (2.0, 4.0),
    }

    # 3. Counting resume
    cnt_root = tmp_path / "cnt_ds"
    _create_native_counting_dataset(cnt_root, num_samples=6)
    cnt_bundle = prepare_dataset(
        DatasetPreparationConfig(
            source_root=cnt_root,
            dataset_format="uvm_native",
            task_type="counting",
            dataset_name="cnt_res",
            input_spec=input_spec,
            split_ratios={"train": 0.67, "val": 0.33},
            split_seed=5,
            unit="bolts",
        )
    )
    train_model(
        TrainingRunConfig(
            model_id="cnt_resume",
            architecture_name="uvm_counter",
            architecture_config=UVMCounterConfig(preset="tiny").to_dict(),
            training_spec=_make_training_spec(epochs=1),
            workspace_root=ws_root,
            unit="bolts",
        ),
        cnt_bundle,
    )
    cnt_resumed = train_model(
        TrainingRunConfig(
            model_id="cnt_resume",
            architecture_name="uvm_counter",
            architecture_config=UVMCounterConfig(preset="tiny").to_dict(),
            training_spec=_make_training_spec(epochs=1),
            workspace_root=ws_root,
            unit="bolts",
            resume=True,
            resume_selector="last",
        ),
        cnt_bundle,
    )
    assert cnt_resumed.final_epoch == 2


def test_api_from_dict_rejects_unknown_loss_config_keys() -> None:
    """TEST C: Unknown keys in task loss configs raise UVMConfigError (not TypeError)."""
    base_payload: dict[str, Any] = {
        "schema_version": 1,
        "model_id": "m_bad_loss",
        "architecture_name": "uvm_segmenter",
        "architecture_config": {},
        "training_spec": _make_training_spec(epochs=1).to_dict(),
    }
    for field_name in (
        "segmentation_loss_config",
        "regression_loss_config",
        "counting_loss_config",
    ):
        bad_payload = dict(base_payload)
        bad_payload[field_name] = {"unknown_key": 123}
        with pytest.raises(UVMConfigError, match=f"Invalid {field_name} payload"):
            TrainingRunConfig.from_dict(bad_payload)


def test_api_evaluate_model_rejects_metadata_mismatch(tmp_path: Path) -> None:
    """TEST D: evaluate_model fails loudly when persisted ModelSpec conflicts with bundle."""
    ws_root = tmp_path / "workspaces"
    input_spec = _make_input_spec()

    # Segmentation vocabulary mismatch
    seg_root_a = tmp_path / "seg_a"
    seg_root_b = tmp_path / "seg_b"
    vocab_a = _create_native_segmentation_dataset(seg_root_a, num_samples=4)
    vocab_b = ClassVocabulary(classes=("bg", "fg"))
    _write_native_manifest(
        seg_root_b,
        task_type="semantic_segmentation",
        records=[
            {
                "image_id": f"seg_{idx}",
                "image": f"images/img_{idx}.png",
                "mask": f"masks/mask_{idx}.png",
                "height": 64,
                "width": 64,
            }
            for idx in range(4)
        ],
        extra_manifest={"ignore_index": 255, "vocabulary": vocab_b.to_dict()},
    )
    for idx in range(4):
        _write_rgb_png(seg_root_b / f"images/img_{idx}.png", 50)
        _write_mask_png(seg_root_b / f"masks/mask_{idx}.png", class_id=1)

    bundle_a = prepare_dataset(
        DatasetPreparationConfig(
            source_root=seg_root_a,
            dataset_format="uvm_native",
            task_type="semantic_segmentation",
            dataset_name="seg_a",
            input_spec=input_spec,
            vocabulary=vocab_a,
        )
    )
    bundle_b = prepare_dataset(
        DatasetPreparationConfig(
            source_root=seg_root_b,
            dataset_format="uvm_native",
            task_type="semantic_segmentation",
            dataset_name="seg_b",
            input_spec=input_spec,
            vocabulary=vocab_b,
        )
    )
    train_model(
        TrainingRunConfig(
            model_id="seg_meta_check",
            architecture_name="uvm_segmenter",
            architecture_config=UVMSegmenterConfig(preset="tiny", num_classes=2).to_dict(),
            training_spec=_make_training_spec(epochs=1),
            workspace_root=ws_root,
            val_split=None,
        ),
        bundle_a,
    )
    with pytest.raises(UVMConfigError):
        evaluate_model(
            EvaluationRunConfig(
                model_id="seg_meta_check",
                workspace_root=ws_root,
                eval_split="train",
            ),
            bundle_b,
            selector="last",
        )

    # Regression target_names mismatch
    reg_root_a = tmp_path / "reg_a"
    reg_root_b = tmp_path / "reg_b"
    _create_native_regression_dataset(reg_root_a, num_samples=4)
    _write_native_manifest(
        reg_root_b,
        task_type="regression",
        records=[
            {
                "image_id": f"reg_{idx}",
                "image": f"images/reg_{idx}.png",
                "targets": [10.0 + idx, 20.0 + idx],
            }
            for idx in range(4)
        ],
        extra_manifest={
            "target_names": ["dx_mm", "dy_mm"],
            "units": {"dx_mm": "mm", "dy_mm": "mm"},
        },
    )
    for idx in range(4):
        _write_rgb_png(reg_root_b / f"images/reg_{idx}.png", 40 + idx * 10)
    reg_bundle_a = prepare_dataset(
        DatasetPreparationConfig(
            source_root=reg_root_a,
            dataset_format="uvm_native",
            task_type="regression",
            dataset_name="reg_a",
            input_spec=input_spec,
            target_names=("width_mm", "height_mm"),
            units={"width_mm": "mm", "height_mm": "mm"},
        )
    )
    reg_bundle_b = prepare_dataset(
        DatasetPreparationConfig(
            source_root=reg_root_b,
            dataset_format="uvm_native",
            task_type="regression",
            dataset_name="reg_b",
            input_spec=input_spec,
            target_names=("dx_mm", "dy_mm"),
            units={"dx_mm": "mm", "dy_mm": "mm"},
        )
    )
    train_model(
        TrainingRunConfig(
            model_id="reg_meta_check",
            architecture_name="uvm_regressor",
            architecture_config=UVMRegressorConfig(preset="tiny", target_dim=2).to_dict(),
            training_spec=_make_training_spec(epochs=1),
            workspace_root=ws_root,
            val_split=None,
        ),
        reg_bundle_a,
    )
    with pytest.raises(UVMConfigError):
        evaluate_model(
            EvaluationRunConfig(
                model_id="reg_meta_check",
                workspace_root=ws_root,
                eval_split="train",
            ),
            reg_bundle_b,
            selector="last",
        )
