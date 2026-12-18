"""End-to-end lifecycle and AST boundary tests for UVM Trainer v0.1 Stage T5 (``uvm.api``)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from uvm.api import (
    DatasetPreparationConfig,
    EvaluationRunConfig,
    TrainingRunConfig,
    compare_models,
    evaluate_model,
    prepare_dataset,
    train_model,
)
from uvm.architectures import UVMClassifierConfig, UVMFCOSDetectorConfig
from uvm.core.exceptions import UVMCheckpointError, UVMConfigError, UVMDataValidationError
from uvm.core.schema import ClassVocabulary
from uvm.core.specs import TrainingSpec
from uvm.data.vision import (
    RandomBrightness,
    RandomHorizontalFlip,
    Resize,
    VisionAugmentationPipeline,
    sha256_file,
)
from uvm.instances.factory import ModelInstanceFactory
from uvm.tasks import VisionClassificationTask
from uvm.vision import (
    ChannelSemantics,
    ImageLayout,
    PixelRangePolicy,
    VisionInputSpec,
)
from uvm.vision.metrics import DetectionEvaluationConfig


def _collect_imports(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
    return imported


def _write_png(path: Path, size_hw: tuple[int, int], rgb: tuple[int, int, int]) -> None:
    arr = np.zeros((*size_hw, 3), dtype=np.uint8)
    arr[:, :, :] = np.array(rgb, dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def _make_cls_dataset(root: Path, *, name: str = "cls_e2e") -> Path:
    vocab = ClassVocabulary(("cat", "dog"))
    records: list[dict[str, Any]] = []
    for idx in range(6):
        rel = f"images/{idx}.png"
        _write_png(root / rel, (64, 64), (idx * 35 + 10, 40, 20))
        records.append({"image": rel, "label": idx % 2, "image_id": f"{name}_{idx}"})
    sp = root / "splits/train.jsonl"
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    manifest = {
        "format": "uvm_native",
        "format_version": 1,
        "task_type": "classification",
        "vocabulary": vocab.to_dict(),
        "splits": {
            "train": {
                "manifest": "splits/train.jsonl",
                "num_samples": len(records),
                "sha256": sha256_file(sp),
            }
        },
    }
    (root / "dataset.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _make_det_dataset(root: Path) -> Path:
    vocab = ClassVocabulary(("pipe", "bolt"))
    records: list[dict[str, Any]] = []
    for idx in range(4):
        rel = f"images/{idx}.png"
        _write_png(root / rel, (64, 64), (idx * 40 + 20, 60, 80))
        records.append(
            {
                "image": rel,
                "image_id": f"det_{idx}",
                "height": 64,
                "width": 64,
                "boxes": [[8.0, 8.0, 36.0, 36.0]],
                "labels": [idx % 2],
                "box_format": "xyxy",
                "coordinate_system": "absolute",
            }
        )
    sp = root / "splits/train.jsonl"
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    manifest = {
        "format": "uvm_native",
        "format_version": 1,
        "task_type": "detection",
        "vocabulary": vocab.to_dict(),
        "splits": {
            "train": {
                "manifest": "splits/train.jsonl",
                "num_samples": len(records),
                "sha256": sha256_file(sp),
            }
        },
    }
    (root / "dataset.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


@pytest.mark.integration
def test_api_classification_train_resume_evaluate_and_compare_e2e(tmp_path: Path) -> None:
    ds_root = _make_cls_dataset(tmp_path / "cls_data")
    spec = VisionInputSpec(
        num_channels=3,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )
    bundle = prepare_dataset(
        DatasetPreparationConfig(
            source_root=ds_root,
            dataset_format="uvm_native",
            task_type="classification",
            dataset_name="cls_e2e",
            input_spec=spec,
            split_ratios={"train": 2.0 / 3.0, "val": 1.0 / 3.0},
            split_strategy="stratified",
            split_seed=12,
        )
    )

    ws_root = tmp_path / "workspaces"
    aug = VisionAugmentationPipeline(
        [RandomHorizontalFlip(p=0.5), RandomBrightness(0.15, p=0.5), Resize((64, 64))]
    )
    # Train Model A with Windows spawn + persistent_workers=True + T3 augmentation
    res_a = train_model(
        TrainingRunConfig(
            model_id="cls_model_a",
            workspace_root=ws_root,
            architecture_name="uvm_classifier",
            architecture_config=UVMClassifierConfig(
                preset="tiny", num_classes=2, use_neck=False
            ).to_dict(),
            training_spec=TrainingSpec(
                optimizer_name="adam",
                learning_rate=1e-3,
                batch_size=2,
                epochs=1,
                seed=10,
            ),
            num_workers=2,
            persistent_workers=True,
            augmentation=aug,
        ),
        bundle,
    )
    assert res_a.final_epoch == 1
    assert res_a.last_generation_id is not None

    # Resume Model A for 1 more epoch
    res_a_resumed = train_model(
        TrainingRunConfig(
            model_id="cls_model_a",
            workspace_root=ws_root,
            architecture_name="uvm_classifier",
            architecture_config=UVMClassifierConfig(
                preset="tiny", num_classes=2, use_neck=False
            ).to_dict(),
            training_spec=TrainingSpec(
                optimizer_name="adam",
                learning_rate=1e-3,
                batch_size=2,
                epochs=1,
                seed=10,
            ),
            resume=True,
        ),
        bundle,
    )
    assert res_a_resumed.final_epoch == 2

    # Train independent Model B
    res_b = train_model(
        TrainingRunConfig(
            model_id="cls_model_b",
            workspace_root=ws_root,
            architecture_name="uvm_classifier",
            architecture_config=UVMClassifierConfig(
                preset="tiny", num_classes=2, use_neck=False
            ).to_dict(),
            training_spec=TrainingSpec(
                optimizer_name="sgd",
                learning_rate=1e-2,
                batch_size=2,
                epochs=1,
                seed=20,
            ),
        ),
        bundle,
    )
    assert res_b.workspace_path != res_a.workspace_path

    # Verify evaluate_model does not mutate model weights
    factory = ModelInstanceFactory(ws_root)
    eval_task = VisionClassificationTask(vocabulary=bundle.vocabulary, input_spec=spec)
    inst_before = factory.load_for_evaluation("cls_model_a", task=eval_task)
    weights_before = {k: v.clone() for k, v in inst_before.model.state_dict().items()}
    inst_before.close()

    eval_a = evaluate_model(
        EvaluationRunConfig(model_id="cls_model_a", workspace_root=ws_root, eval_split="val"),
        bundle,
    )
    assert eval_a.saved_record is not None
    assert eval_a.diagnostic_report is not None

    inst_after = factory.load_for_evaluation("cls_model_a", task=eval_task)
    for k, v in inst_after.model.state_dict().items():
        assert torch.equal(weights_before[k], v)
    inst_after.close()

    # Missing evaluation record for Model B raises UVMCheckpointError in compare_models
    with pytest.raises(UVMCheckpointError, match="no persisted EvaluationRecord"):
        compare_models(
            metric_name="accuracy",
            workspace_root=ws_root,
            model_ids=["cls_model_a", "cls_model_b"],
        )

    eval_b = evaluate_model(
        EvaluationRunConfig(model_id="cls_model_b", workspace_root=ws_root, eval_split="val"),
        bundle,
    )
    assert eval_b.saved_record is not None

    # Compare using snapshots (with full dataset_ref / eval_config_hash provenance)
    cmp_rep = compare_models(
        metric_name="accuracy",
        snapshots=[eval_a.snapshot, eval_b.snapshot],
    )
    assert len(cmp_rep.entries) == 2
    assert set(cmp_rep.ranked_eval_ids) == {eval_a.snapshot.eval_id, eval_b.snapshot.eval_id}

    # Compare from persisted records with explicit val DatasetReference
    val_ref = bundle.splits["val"].to_dataset_reference()
    cmp_persisted = compare_models(
        metric_name="loss",
        workspace_root=ws_root,
        model_ids=["cls_model_a", "cls_model_b"],
        dataset_refs={"cls_model_a": val_ref, "cls_model_b": val_ref},
    )
    assert len(cmp_persisted.entries) == 2

    # R1-M1: Without explicit dataset_refs, compare_models must NOT silently substitute
    # the training ModelSpec.dataset_reference when records were evaluated on val.
    with pytest.raises(UVMDataValidationError, match="Cannot verify evaluation DatasetReference"):
        compare_models(
            metric_name="loss",
            workspace_root=ws_root,
            model_ids=["cls_model_a", "cls_model_b"],
        )

    # R1-M1: Explicit dataset_refs with mismatched hash vs persisted EvaluationRecord is rejected.
    train_ref = bundle.splits["train"].to_dataset_reference()
    with pytest.raises(UVMDataValidationError, match="does not match persisted EvaluationRecord"):
        compare_models(
            metric_name="loss",
            workspace_root=ws_root,
            model_ids=["cls_model_a", "cls_model_b"],
            dataset_refs={"cls_model_a": train_ref, "cls_model_b": val_ref},
        )


@pytest.mark.integration
def test_compare_models_rejects_different_eval_splits_and_allows_shared_heldout(
    tmp_path: Path,
) -> None:
    spec = VisionInputSpec(
        num_channels=3,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )
    ds_root_1 = _make_cls_dataset(tmp_path / "cls_ds_1", name="ds1")
    ds_root_2 = _make_cls_dataset(tmp_path / "cls_ds_2", name="ds2")

    bundle_1 = prepare_dataset(
        DatasetPreparationConfig(
            source_root=ds_root_1,
            dataset_format="uvm_native",
            task_type="classification",
            dataset_name="ds1",
            input_spec=spec,
            split_ratios={"train": 2.0 / 3.0, "val": 1.0 / 3.0},
            split_strategy="stratified",
            split_seed=1,
        )
    )
    bundle_2 = prepare_dataset(
        DatasetPreparationConfig(
            source_root=ds_root_2,
            dataset_format="uvm_native",
            task_type="classification",
            dataset_name="ds2",
            input_spec=spec,
            split_ratios={"train": 2.0 / 3.0, "val": 1.0 / 3.0},
            split_strategy="stratified",
            split_seed=2,
        )
    )

    ws_root = tmp_path / "ws_prov"
    arch_cfg = UVMClassifierConfig(preset="tiny", num_classes=2, use_neck=False).to_dict()
    ts = TrainingSpec(optimizer_name="adam", learning_rate=1e-3, batch_size=2, epochs=1, seed=4)

    train_model(
        TrainingRunConfig(
            model_id="m_same_train_1",
            workspace_root=ws_root,
            architecture_name="uvm_classifier",
            architecture_config=arch_cfg,
            training_spec=ts,
        ),
        bundle_1,
    )
    train_model(
        TrainingRunConfig(
            model_id="m_same_train_2",
            workspace_root=ws_root,
            architecture_name="uvm_classifier",
            architecture_config=arch_cfg,
            training_spec=ts,
        ),
        bundle_1,
    )
    train_model(
        TrainingRunConfig(
            model_id="m_diff_train",
            workspace_root=ws_root,
            architecture_name="uvm_classifier",
            architecture_config=arch_cfg,
            training_spec=ts,
        ),
        bundle_2,
    )

    # Evaluate m_same_train_1 on bundle_1 val, and m_same_train_2 / m_diff_train on bundle_2 val
    evaluate_model(
        EvaluationRunConfig(model_id="m_same_train_1", workspace_root=ws_root, eval_split="val"),
        bundle_1,
    )
    evaluate_model(
        EvaluationRunConfig(model_id="m_same_train_2", workspace_root=ws_root, eval_split="val"),
        bundle_2,
    )
    evaluate_model(
        EvaluationRunConfig(model_id="m_diff_train", workspace_root=ws_root, eval_split="val"),
        bundle_2,
    )

    val_ref_1 = bundle_1.splits["val"].to_dataset_reference()
    val_ref_2 = bundle_2.splits["val"].to_dataset_reference()

    # Same training dataset, different evaluation splits -> rejected
    with pytest.raises(UVMDataValidationError, match="Cannot verify evaluation DatasetReference"):
        compare_models(
            metric_name="accuracy",
            workspace_root=ws_root,
            model_ids=["m_same_train_1", "m_same_train_2"],
        )
    with pytest.raises(UVMDataValidationError, match="Incompatible dataset/split"):
        compare_models(
            metric_name="accuracy",
            workspace_root=ws_root,
            model_ids=["m_same_train_1", "m_same_train_2"],
            dataset_refs={"m_same_train_1": val_ref_1, "m_same_train_2": val_ref_2},
        )

    # Different training datasets, same held-out evaluation dataset -> allowed
    rep = compare_models(
        metric_name="accuracy",
        workspace_root=ws_root,
        model_ids=["m_same_train_2", "m_diff_train"],
        dataset_refs={"m_same_train_2": val_ref_2, "m_diff_train": val_ref_2},
    )
    assert len(rep.entries) == 2


@pytest.mark.integration
def test_api_detection_lifecycle_and_error_guards(tmp_path: Path) -> None:
    det_root = _make_det_dataset(tmp_path / "det_data")
    spec = VisionInputSpec(
        num_channels=3,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
        size_divisibility=32,
    )
    bundle = prepare_dataset(
        DatasetPreparationConfig(
            source_root=det_root,
            dataset_format="uvm_native",
            task_type="detection",
            dataset_name="det_e2e",
            input_spec=spec,
            split_ratios={"train": 0.5, "val": 0.5},
            split_seed=5,
        )
    )

    ws_root = tmp_path / "det_ws"
    train_res = train_model(
        TrainingRunConfig(
            model_id="det_model_1",
            workspace_root=ws_root,
            architecture_name="uvm_fcos_detector",
            architecture_config=UVMFCOSDetectorConfig(
                preset="tiny", num_classes=2
            ).to_dict(),
            training_spec=TrainingSpec(
                optimizer_name="adam",
                learning_rate=1e-3,
                batch_size=2,
                epochs=1,
                seed=7,
            ),
        ),
        bundle,
    )
    assert train_res.final_epoch == 1

    eval_res = evaluate_model(
        EvaluationRunConfig(
            model_id="det_model_1",
            workspace_root=ws_root,
            eval_split="val",
            detection_eval_config=DetectionEvaluationConfig.coco_style(),
        ),
        bundle,
    )
    assert eval_res.snapshot.task_type == "detection"
    assert eval_res.diagnostic_report is not None

    # Unknown builder rejected before workspace creation
    with pytest.raises(UVMConfigError, match="Unknown architecture_name"):
        train_model(
            TrainingRunConfig(
                model_id="bad_arch_model",
                workspace_root=ws_root,
                architecture_name="nonexistent_arch",
                architecture_config={},
                training_spec=TrainingSpec("adam", 1e-3, 2, 1, seed=0),
            ),
            bundle,
        )
    assert not (ws_root / "bad_arch_model").exists()

    # Missing split rejected
    with pytest.raises(UVMDataValidationError, match="not found"):
        evaluate_model(
            EvaluationRunConfig(model_id="det_model_1", workspace_root=ws_root, eval_split="test"),
            bundle,
        )


@pytest.mark.integration
def test_t5_api_dependency_boundaries() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    lower_pkgs = (
        "core",
        "ops",
        "layers",
        "architectures",
        "vision",
        "data",
        "evaluation",
        "training",
        "tasks",
        "instances",
        "geometry",
    )
    for pkg in lower_pkgs:
        for py_file in (repo_root / "uvm" / pkg).rglob("*.py"):
            for mod in _collect_imports(py_file):
                assert not mod.startswith("uvm.api"), f"{pkg}/{py_file.name} imports {mod}"
