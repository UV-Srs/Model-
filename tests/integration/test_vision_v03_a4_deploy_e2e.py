"""End-to-end deployment lifecycle tests for UVM Vision v0.3 A4."""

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
    TrainingRunConfig,
    export_for_deployment,
    load_deployed_model,
    predict_deployed,
    prepare_dataset,
    train_model,
)
from uvm.architectures import (
    UVMCounterConfig,
    UVMRegressorConfig,
    UVMSegmenterConfig,
)
from uvm.core.schema import ClassVocabulary
from uvm.core.specs import TrainingSpec
from uvm.data.vision import sha256_file
from uvm.export import ExportConfig, is_onnx_available, is_onnxruntime_available
from uvm.inference import CountingPrediction, RegressionPrediction, SegmentationPrediction
from uvm.tasks import TargetNormalization
from uvm.vision.core import ChannelSemantics, ImageLayout, PixelRangePolicy, VisionInputSpec

pytestmark = pytest.mark.integration


def _make_input_spec() -> VisionInputSpec:
    return VisionInputSpec(
        num_channels=3,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )


def _make_training_spec() -> TrainingSpec:
    return TrainingSpec(
        optimizer_name="adam",
        learning_rate=1e-3,
        batch_size=2,
        epochs=1,
        seed=17,
    )


def _write_rgb_png(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((64, 64, 3), value, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def _write_mask_png(path: Path, class_id: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((64, 64), dtype=np.uint8)
    arr[:, 32:] = class_id
    Image.fromarray(arr, mode="L").save(path, format="PNG")


def _write_native_manifest(
    root: Path,
    *,
    task_type: str,
    records: list[dict[str, Any]],
    extra_manifest: dict[str, Any],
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
        **extra_manifest,
    }
    (root / "dataset.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_a4_e2e_segmentation_regression_counting_export_and_predict(tmp_path: Path) -> None:
    ws_root = tmp_path / "workspaces"
    export_root = tmp_path / "bundles"
    input_spec = _make_input_spec()

    formats: tuple[str, ...] = (
        ("pt", "onnx") if (is_onnx_available() and is_onnxruntime_available()) else ("pt",)
    )
    export_cfg = ExportConfig(formats=formats, strict_optional_dependencies=False)

    # 1. Semantic Segmentation E2E
    seg_ds = tmp_path / "seg_ds"
    vocab = ClassVocabulary(classes=("bg", "fg"))
    seg_records = []
    for i in range(4):
        _write_rgb_png(seg_ds / f"images/{i}.png", 30 + i * 20)
        _write_mask_png(seg_ds / f"masks/{i}.png", 1)
        seg_records.append(
            {
                "image_id": f"s_{i}",
                "image": f"images/{i}.png",
                "mask": f"masks/{i}.png",
                "height": 64,
                "width": 64,
            }
        )
    _write_native_manifest(
        seg_ds,
        task_type="semantic_segmentation",
        records=seg_records,
        extra_manifest={"ignore_index": 255, "vocabulary": vocab.to_dict()},
    )
    seg_bundle = prepare_dataset(
        DatasetPreparationConfig(
            source_root=seg_ds,
            dataset_format="uvm_native",
            task_type="semantic_segmentation",
            dataset_name="seg_e2e",
            input_spec=input_spec,
            vocabulary=vocab,
        )
    )
    train_model(
        TrainingRunConfig(
            model_id="e2e_seg",
            architecture_name="uvm_segmenter",
            architecture_config=UVMSegmenterConfig(preset="tiny", num_classes=2).to_dict(),
            training_spec=_make_training_spec(),
            workspace_root=ws_root,
            val_split=None,
        ),
        seg_bundle,
    )
    seg_dir = export_root / "e2e_seg"
    export_for_deployment(
        model_id="e2e_seg",
        output_dir=seg_dir,
        workspace_root=ws_root,
        selector="last",
        config=export_cfg,
    )

    # 2. Regression E2E with TargetNormalization
    reg_ds = tmp_path / "reg_ds"
    reg_records = []
    for i in range(4):
        _write_rgb_png(reg_ds / f"images/{i}.png", 40 + i * 20)
        reg_records.append(
            {"image_id": f"r_{i}", "image": f"images/{i}.png", "targets": [10.0 + i, 20.0 + i]}
        )
    _write_native_manifest(
        reg_ds,
        task_type="regression",
        records=reg_records,
        extra_manifest={"target_names": ["w", "h"], "units": {"w": "mm", "h": "mm"}},
    )
    reg_bundle = prepare_dataset(
        DatasetPreparationConfig(
            source_root=reg_ds,
            dataset_format="uvm_native",
            task_type="regression",
            dataset_name="reg_e2e",
            input_spec=input_spec,
            target_names=("w", "h"),
            units={"w": "mm", "h": "mm"},
        )
    )
    norm = TargetNormalization(mean=(11.5, 21.5), std=(2.0, 4.0))
    train_model(
        TrainingRunConfig(
            model_id="e2e_reg",
            architecture_name="uvm_regressor",
            architecture_config=UVMRegressorConfig(preset="tiny", target_dim=2).to_dict(),
            training_spec=_make_training_spec(),
            workspace_root=ws_root,
            target_normalization=norm,
            val_split=None,
        ),
        reg_bundle,
    )
    reg_dir = export_root / "e2e_reg"
    export_for_deployment(
        model_id="e2e_reg",
        output_dir=reg_dir,
        workspace_root=ws_root,
        selector="last",
        config=export_cfg,
    )

    # 3. Counting E2E
    cnt_ds = tmp_path / "cnt_ds"
    cnt_records = []
    for i in range(4):
        _write_rgb_png(cnt_ds / f"images/{i}.png", 50 + i * 20)
        cnt_records.append(
            {"image_id": f"c_{i}", "image": f"images/{i}.png", "count": float(i * 3)}
        )
    _write_native_manifest(
        cnt_ds,
        task_type="counting",
        records=cnt_records,
        extra_manifest={"unit": "bolts"},
    )
    cnt_bundle = prepare_dataset(
        DatasetPreparationConfig(
            source_root=cnt_ds,
            dataset_format="uvm_native",
            task_type="counting",
            dataset_name="cnt_e2e",
            input_spec=input_spec,
            unit="bolts",
        )
    )
    train_model(
        TrainingRunConfig(
            model_id="e2e_cnt",
            architecture_name="uvm_counter",
            architecture_config=UVMCounterConfig(preset="tiny").to_dict(),
            training_spec=_make_training_spec(),
            workspace_root=ws_root,
            val_split=None,
            unit="bolts",
        ),
        cnt_bundle,
    )
    cnt_dir = export_root / "e2e_cnt"
    export_for_deployment(
        model_id="e2e_cnt",
        output_dir=cnt_dir,
        workspace_root=ws_root,
        selector="last",
        config=export_cfg,
    )

    x_in = torch.rand((2, 3, 64, 64), dtype=torch.float32)
    for backend in formats:
        seg_out = predict_deployed(seg_dir, x_in, backend=backend)  # type: ignore[arg-type]
        assert isinstance(seg_out, SegmentationPrediction)
        assert tuple(seg_out.predicted_masks.shape) == (2, 64, 64)
        assert seg_out.vocabulary == vocab

        with load_deployed_model(reg_dir, backend=backend) as reg_pred:  # type: ignore[arg-type]
            reg_out = reg_pred.predict(x_in)
            assert isinstance(reg_out, RegressionPrediction)
            assert reg_out.target_names == ("w", "h")
            assert torch.allclose(reg_out.values, norm.denormalize(reg_out.raw_values), atol=1e-5)

        cnt_out = predict_deployed(cnt_dir, x_in, backend=backend)  # type: ignore[arg-type]
        assert isinstance(cnt_out, CountingPrediction)
        assert cnt_out.unit == "bolts"
        assert tuple(cnt_out.raw_counts.shape) == (2,)
        assert bool((cnt_out.raw_counts >= 0.0).all().item())
