"""End-to-end deployment lifecycle tests for UVM Deploy v0.1 (train -> export -> predict)."""

from __future__ import annotations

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
    evaluate_model,
    export_for_deployment,
    load_deployed_model,
    predict_deployed,
    prepare_dataset,
    train_model,
)
from uvm.architectures import UVMClassifierConfig, UVMFCOSDetectorConfig
from uvm.core.schema import ClassVocabulary
from uvm.core.specs import TrainingSpec
from uvm.data.vision import sha256_file
from uvm.export import ExportConfig, validate_deployment_bundle
from uvm.inference import ClassificationInferenceOutput, DetectionInferenceOutput
from uvm.vision import (
    ChannelSemantics,
    ImageLayout,
    PixelRangePolicy,
    VisionInputSpec,
)


def _write_png(path: Path, size_hw: tuple[int, int], rgb: tuple[int, int, int]) -> None:
    arr = np.zeros((*size_hw, 3), dtype=np.uint8)
    arr[:, :, :] = np.array(rgb, dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def _make_cls_dataset(root: Path) -> Path:
    vocab = ClassVocabulary(("cat", "dog"))
    records: list[dict[str, Any]] = []
    for idx in range(6):
        rel = f"images/{idx}.png"
        _write_png(root / rel, (64, 64), (idx * 35 + 10, 40, 20))
        records.append({"image": rel, "label": idx % 2, "image_id": f"c_{idx}"})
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
                "image_id": f"d_{idx}",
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
def test_deploy_e2e_classification_and_detection_lifecycle(tmp_path: Path) -> None:
    ws_root = tmp_path / "workspaces"
    cls_ds = _make_cls_dataset(tmp_path / "cls_ds")
    cls_spec = VisionInputSpec(
        num_channels=3,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )
    cls_bundle = prepare_dataset(
        DatasetPreparationConfig(
            source_root=cls_ds,
            dataset_format="uvm_native",
            task_type="classification",
            dataset_name="cls_deploy",
            input_spec=cls_spec,
            split_ratios={"train": 2.0 / 3.0, "val": 1.0 / 3.0},
            split_strategy="stratified",
            split_seed=7,
        )
    )
    train_model(
        TrainingRunConfig(
            model_id="deploy_cls_1",
            workspace_root=ws_root,
            architecture_name="uvm_classifier",
            architecture_config=UVMClassifierConfig(
                preset="tiny", num_classes=2, use_neck=False
            ).to_dict(),
            training_spec=TrainingSpec("adam", 1e-3, 2, 1, seed=1),
        ),
        cls_bundle,
    )
    evaluate_model(
        EvaluationRunConfig(model_id="deploy_cls_1", workspace_root=ws_root, eval_split="val"),
        cls_bundle,
    )

    cls_export_dir = tmp_path / "exported_cls"
    cls_rep = export_for_deployment(
        model_id="deploy_cls_1",
        output_dir=cls_export_dir,
        workspace_root=ws_root,
        config=ExportConfig(formats=("pt", "onnx")),
    )
    assert cls_rep.formats == ("pt", "onnx")
    validate_deployment_bundle(cls_export_dir)

    sample_cls = torch.rand(2, 3, 64, 64)
    pt_cls_out = predict_deployed(cls_export_dir, sample_cls, backend="pt")
    onnx_cls_out = predict_deployed(cls_export_dir, sample_cls, backend="onnx")
    assert isinstance(pt_cls_out, ClassificationInferenceOutput)
    assert isinstance(onnx_cls_out, ClassificationInferenceOutput)
    assert torch.allclose(pt_cls_out.logits, onnx_cls_out.logits, atol=1e-4, rtol=1e-3)
    assert pt_cls_out.predicted_labels == onnx_cls_out.predicted_labels

    # Detection E2E
    det_ds = _make_det_dataset(tmp_path / "det_ds")
    det_spec = VisionInputSpec(
        num_channels=3,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
        size_divisibility=32,
    )
    det_bundle = prepare_dataset(
        DatasetPreparationConfig(
            source_root=det_ds,
            dataset_format="uvm_native",
            task_type="detection",
            dataset_name="det_deploy",
            input_spec=det_spec,
            split_ratios={"train": 0.5, "val": 0.5},
            split_seed=3,
        )
    )
    train_model(
        TrainingRunConfig(
            model_id="deploy_det_1",
            workspace_root=ws_root,
            architecture_name="uvm_fcos_detector",
            architecture_config=UVMFCOSDetectorConfig(preset="tiny", num_classes=2).to_dict(),
            training_spec=TrainingSpec("adam", 1e-3, 2, 1, seed=2),
        ),
        det_bundle,
    )
    det_export_dir = tmp_path / "exported_det"
    det_rep = export_for_deployment(
        model_id="deploy_det_1",
        output_dir=det_export_dir,
        workspace_root=ws_root,
        config=ExportConfig(formats=("pt", "onnx")),
    )
    assert det_rep.formats == ("pt", "onnx")

    sample_det = torch.rand(1, 3, 64, 64)
    with load_deployed_model(det_export_dir, backend="pt") as det_pt:
        res_pt = det_pt.predict(sample_det)
    with load_deployed_model(det_export_dir, backend="onnx") as det_onnx:
        res_onnx = det_onnx.predict(sample_det)
    assert isinstance(res_pt, DetectionInferenceOutput)
    assert isinstance(res_onnx, DetectionInferenceOutput)
    assert torch.equal(res_pt[0].labels, res_onnx[0].labels)
