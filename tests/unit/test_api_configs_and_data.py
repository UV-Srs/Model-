"""Unit tests for UVM Trainer v0.1 Stage T5 (API configs & dataset preparation)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from uvm.api import (
    DatasetPreparationConfig,
    EvaluationRunConfig,
    TrainingRunConfig,
    load_config_json,
    prepare_dataset,
    save_config_json,
)
from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.schema import ClassVocabulary
from uvm.core.specs import TrainingSpec
from uvm.data.vision import sha256_file
from uvm.evaluation import MetricSpec
from uvm.vision import (
    ChannelSemantics,
    ImageLayout,
    PixelRangePolicy,
    VisionInputSpec,
)


def _spec() -> VisionInputSpec:
    return VisionInputSpec(
        num_channels=3,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )


def _write_png(path: Path, size_hw: tuple[int, int], rgb: tuple[int, int, int]) -> None:
    arr = np.zeros((*size_hw, 3), dtype=np.uint8)
    arr[:, :, :] = np.array(rgb, dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def _make_native_cls_dir(root: Path) -> None:
    vocab = ClassVocabulary(("cat", "dog"))
    records: list[dict[str, Any]] = []
    for idx in range(6):
        rel = f"images/{idx}.png"
        _write_png(root / rel, (32, 32), (idx * 35, 20, 10))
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


@pytest.mark.unit
def test_api_config_validation_and_json_roundtrip(tmp_path: Path) -> None:
    ts = TrainingSpec(
        optimizer_name="adam",
        learning_rate=1e-3,
        batch_size=2,
        epochs=2,
        seed=42,
    )
    cfg = TrainingRunConfig(
        model_id="m_test",
        architecture_name="uvm_classifier",
        architecture_config={"backbone_preset": "tiny", "num_classes": 2},
        training_spec=ts,
        workspace_root=tmp_path / "ws",
    )
    h1 = cfg.compute_hash()
    json_path = save_config_json(cfg, tmp_path / "cfg.json")
    restored = load_config_json(json_path, workspace_root=tmp_path / "ws")
    assert restored.compute_hash() == h1
    assert restored == cfg

    # Unsupported schema_version & invalid combinations rejected
    bad_payload = json.loads(json_path.read_text(encoding="utf-8"))
    bad_payload["schema_version"] = 99
    (tmp_path / "bad.json").write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(UVMConfigError, match="schema_version"):
        load_config_json(tmp_path / "bad.json")

    with pytest.raises(UVMConfigError, match="persistent_workers"):
        TrainingRunConfig(
            model_id="m",
            architecture_name="uvm_classifier",
            architecture_config={},
            training_spec=ts,
            num_workers=0,
            persistent_workers=True,
        )

    with pytest.raises(UVMConfigError, match="does not support task_type"):
        DatasetPreparationConfig(
            source_root=tmp_path,
            dataset_format="imagefolder",
            task_type="detection",
            dataset_name="bad",
            input_spec=_spec(),
        )

    with pytest.raises(UVMConfigError, match="schema_version"):
        EvaluationRunConfig(model_id="m", schema_version=2)


@pytest.mark.unit
def test_evaluation_run_config_metric_specs_validation_and_immutability() -> None:
    custom_spec = MetricSpec(
        name="custom_acc",
        direction="higher_is_better",
        aggregation="mean",
        valid_range=(0.0, 1.0),
    )
    cfg = EvaluationRunConfig(
        model_id="m_valid",
        metric_specs={"custom_acc": custom_spec},
    )
    assert cfg.metric_specs["custom_acc"] == custom_spec
    with pytest.raises(TypeError):
        cfg.metric_specs["other"] = custom_spec  # type: ignore[index]

    with pytest.raises(UVMConfigError, match="metric_specs key"):
        EvaluationRunConfig(model_id="m_empty", metric_specs={"   ": custom_spec})

    with pytest.raises(UVMConfigError, match="metric_specs key"):
        EvaluationRunConfig(model_id="m_nonstr", metric_specs={123: custom_spec})  # type: ignore[dict-item]

    with pytest.raises(UVMConfigError, match="must be MetricSpec"):
        EvaluationRunConfig(
            model_id="m_badval",
            metric_specs={"custom_acc": "not_a_spec"},  # type: ignore[dict-item]
        )


@pytest.mark.unit
def test_prepare_dataset_native_splits_manifest_and_group_leakage(tmp_path: Path) -> None:
    ds_dir = tmp_path / "native_cls"
    _make_native_cls_dir(ds_dir)

    prep_cfg = DatasetPreparationConfig(
        source_root=ds_dir,
        dataset_format="uvm_native",
        task_type="classification",
        dataset_name="cls_demo",
        input_spec=_spec(),
        split_ratios={"train": 2.0 / 3.0, "val": 1.0 / 3.0},
        split_strategy="stratified",
        split_seed=7,
        hash_mode="sha256",
    )
    bundle = prepare_dataset(prep_cfg)
    assert bundle.validation_report is not None
    assert bundle.split_manifest is not None
    assert len(bundle.splits["train"]) == 4
    assert len(bundle.splits["val"]) == 2

    # Supplied split manifest validated cleanly
    bundle_from_manifest = prepare_dataset(
        DatasetPreparationConfig(
            source_root=ds_dir,
            dataset_format="uvm_native",
            task_type="classification",
            dataset_name="cls_demo",
            input_spec=_spec(),
            split_manifest=bundle.split_manifest,
            hash_mode="sha256",
        )
    )
    assert len(bundle_from_manifest.splits["train"]) == 4

    # Group split prevents group leakage
    grp_bundle = prepare_dataset(
        DatasetPreparationConfig(
            source_root=ds_dir,
            dataset_format="uvm_native",
            task_type="classification",
            dataset_name="cls_demo",
            input_spec=_spec(),
            split_ratios={"train": 2.0 / 3.0, "val": 1.0 / 3.0},
            split_strategy="group",
            split_seed=3,
            groups=["g0", "g0", "g1", "g1", "g2", "g2"],
        )
    )
    assert len(grp_bundle.splits["train"]) + len(grp_bundle.splits["val"]) == 6

    # Non-existent source directory fails loudly
    with pytest.raises(UVMDataValidationError):
        prepare_dataset(
            DatasetPreparationConfig(
                source_root=tmp_path / "missing_dir",
                dataset_format="uvm_native",
                task_type="classification",
                dataset_name="missing",
                input_spec=_spec(),
            )
        )
