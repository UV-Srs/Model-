"""End-to-end tests linking C1/C2 datasets, Vision task runtimes, and IMI-3 ModelInstance."""

from __future__ import annotations

import ast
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
from uvm.core.exceptions import UVMConfigError
from uvm.core.sampling import DeterministicBatchLoader
from uvm.core.schema import ClassVocabulary
from uvm.core.specs import ModelSpec, TrainingSpec
from uvm.data.vision import (
    COCODatasetConfig,
    COCODetectionDataset,
    VisionCollationConfig,
    VisionImagePreprocessingConfig,
    VOCDatasetConfig,
    VOCDetectionDataset,
    YOLOClassificationDataset,
    YOLODatasetConfig,
    as_worker_dataset,
    make_classification_collate_fn,
    make_detection_collate_fn,
)
from uvm.instances import ModelBuilderRegistry, ModelInstanceFactory
from uvm.instances.evaluations import list_evaluation_records
from uvm.instances.snapshots import verify_generation_snapshot
from uvm.tasks import (
    ClassificationPrediction,
    DetectionPrediction,
    VisionClassificationTask,
    VisionFCOSDetectionTask,
    build_vision_classification_schema,
)
from uvm.vision import (
    ChannelSemantics,
    ImageLayout,
    PixelRangePolicy,
    VisionImage,
    VisionInputSpec,
)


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
        neck=UVMPANNeckConfig(in_channels=(16, 24, 32), out_channels=16),
        num_classes=num_classes,
    ).to_dict()


def _collect_imports(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            mods.add(node.module)
    return mods


@pytest.mark.integration
def test_v02_d_dependency_boundaries_and_builtin_builders() -> None:
    repo_root = Path(__file__).resolve().parents[2]

    for py_file in (repo_root / "uvm" / "instances").glob("*.py"):
        imports = _collect_imports(py_file)
        for mod in imports:
            for forbidden in ("uvm.vision", "uvm.tasks", "uvm.data"):
                assert not mod.startswith(forbidden), (
                    f"uvm/instances/{py_file.name} illegally imports {mod}"
                )

    for py_file in (repo_root / "uvm" / "core").glob("*.py"):
        imports = _collect_imports(py_file)
        for mod in imports:
            for forbidden in (
                "uvm.vision",
                "uvm.tasks",
                "uvm.architectures",
                "uvm.data",
                "uvm.instances",
            ):
                assert not mod.startswith(forbidden), (
                    f"uvm/core/{py_file.name} illegally imports {mod}"
                )

    # Built-in builders register uvm_classifier and uvm_fcos_detector without global state.
    default_reg = ModelBuilderRegistry()
    assert "uvm_classifier" in default_reg.registered_names()
    assert "uvm_fcos_detector" in default_reg.registered_names()

    empty_reg = ModelBuilderRegistry(register_builtins=False)
    assert empty_reg.registered_names() == ()

    # Task type & num_classes validation enforced by built-in builders.
    vocab2 = ClassVocabulary(("a", "b"))
    spec = _rgb_spec()
    bad_cls_spec = ModelSpec(
        architecture_name="uvm_classifier",
        architecture_config=_cls_arch_config(3),
        output_schema=build_vision_classification_schema(vocab2, input_spec=spec),
        preprocessing_spec=spec.to_preprocessing_spec(),
    )
    with pytest.raises(UVMConfigError, match="mismatches"):
        default_reg.build_model(bad_cls_spec)

    bad_det_spec = ModelSpec(
        architecture_name="uvm_fcos_detector",
        architecture_config=_det_arch_config(2),
        output_schema=build_vision_classification_schema(vocab2, input_spec=spec),
        preprocessing_spec=spec.to_preprocessing_spec(),
    )
    with pytest.raises(UVMConfigError, match="task_type == 'detection'"):
        default_reg.build_model(bad_det_spec)


@pytest.mark.integration
def test_multi_instance_vision_runtime_e2e_and_auto_checkpoint_metrics(
    tmp_path: Path,
    device: torch.device,
) -> None:
    spec = _rgb_spec()
    preproc = VisionImagePreprocessingConfig(input_spec=spec)

    # 1. Build independent datasets: YOLO cls (2 classes), COCO det (2), VOC det (3).
    yolo_root = tmp_path / "yolo_cls_data"
    cls_samples = (
        ("cat", (200, 20, 20)),
        ("dog", (20, 200, 20)),
        ("cat", (180, 40, 40)),
        ("dog", (40, 180, 40)),
    )
    for idx, (cls_name, rgb) in enumerate(cls_samples):
        _write_png(yolo_root / f"train/{cls_name}/c_{idx}.png", (64, 64), rgb)
    yolo_ds = YOLOClassificationDataset(
        YOLODatasetConfig(
            root=yolo_root,
            dataset_name="pets_cls",
            split="train",
            task_type="classification",
            preprocessing=preproc,
        )
    )
    cls_collate = make_classification_collate_fn(pad_to_max=True, pad_to_divisible=32)
    cls_loader = list(
        DeterministicBatchLoader(yolo_ds, batch_size=2, shuffle=False, collate_fn=cls_collate)
    )

    coco_root = tmp_path / "coco_ppe"
    coco_imgs = []
    coco_anns = []
    for idx in range(2):
        rel = f"images/p_{idx}.png"
        _write_png(coco_root / rel, (64, 64), (30 + idx * 40, 60, 90))
        coco_imgs.append({"id": idx + 1, "file_name": rel, "width": 64, "height": 64})
        coco_anns.append(
            {
                "id": idx + 1,
                "image_id": idx + 1,
                "category_id": 10 if idx == 0 else 20,
                "bbox": [8, 8, 32, 32],
            }
        )
    (coco_root / "annotations").mkdir(parents=True)
    (coco_root / "annotations/instances_train.json").write_text(
        json.dumps(
            {
                "images": coco_imgs,
                "categories": [{"id": 10, "name": "helmet"}, {"id": 20, "name": "vest"}],
                "annotations": coco_anns,
            }
        ),
        encoding="utf-8",
    )
    coco_ds = COCODetectionDataset(
        COCODatasetConfig(
            root=coco_root, dataset_name="coco_ppe", split="train", preprocessing=preproc
        )
    )

    voc_root = tmp_path / "voc_signs"
    (voc_root / "ImageSets/Main").mkdir(parents=True)
    (voc_root / "Annotations").mkdir(parents=True)
    for stem, cls_name in (("s0", "stop"), ("s1", "yield"), ("s2", "speed")):
        _write_png(voc_root / f"JPEGImages/{stem}.png", (48, 48), (60, 80, 100))
        (voc_root / f"Annotations/{stem}.xml").write_text(
            "<annotation><size><width>48</width><height>48</height><depth>3</depth></size>"
            f"<object><name>{cls_name}</name><difficult>0</difficult>"
            "<bndbox><xmin>5</xmin><ymin>5</ymin><xmax>40</xmax><ymax>40</ymax></bndbox></object>"
            "</annotation>",
            encoding="utf-8",
        )
    (voc_root / "ImageSets/Main/train.txt").write_text("s0\ns1\ns2\n", encoding="utf-8")
    voc_ds = VOCDetectionDataset(
        VOCDatasetConfig(
            root=voc_root, dataset_name="voc_signs", split="train", preprocessing=preproc
        )
    )

    det_collate = make_detection_collate_fn(
        VisionCollationConfig(pad_to_max=True, pad_to_divisible=32)
    )
    coco_loader = DataLoader(
        as_worker_dataset(coco_ds),
        batch_size=2,
        shuffle=False,
        num_workers=0,
        collate_fn=det_collate,
    )
    voc_loader = list(
        DeterministicBatchLoader(voc_ds, batch_size=2, shuffle=False, collate_fn=det_collate)
    )

    factory = ModelInstanceFactory(tmp_path / "workspaces")

    # 2. Train independent classifier instance using built-in uvm_classifier.
    cls_task = VisionClassificationTask(vocabulary=yolo_ds.vocabulary, input_spec=spec)
    cls_spec = ModelSpec(
        architecture_name="uvm_classifier",
        architecture_config=_cls_arch_config(yolo_ds.vocabulary.num_classes),
        output_schema=cls_task.output_schema,
        preprocessing_spec=spec.to_preprocessing_spec(),
        training_spec=TrainingSpec(
            optimizer_name="adamw", learning_rate=1e-3, batch_size=2, epochs=1, seed=11
        ),
        dataset_reference=yolo_ds.to_dataset_reference(),
    )
    with factory.create(cls_spec, model_id="pets_cls_v1", task=cls_task, device=device) as cls_inst:
        cls_inst.train(cls_loader, epochs=1, val_loader=cls_loader, auto_checkpoint=True)
        cls_pred = cls_inst.predict(
            VisionImage(
                tensor=torch.rand((3, 64, 64), device=device),
                channel_semantics=ChannelSemantics.RGB,
                range_policy=PixelRangePolicy.FLOAT_0_1,
            )
        )
        assert isinstance(cls_pred, ClassificationPrediction)
        assert cls_pred.vocabulary == yolo_ds.vocabulary

    # 3. Train 2 independent detection instances with different vocabularies.
    ppe_task = VisionFCOSDetectionTask(vocabulary=coco_ds.vocabulary, input_spec=spec)
    ppe_spec = ModelSpec(
        architecture_name="uvm_fcos_detector",
        architecture_config=_det_arch_config(coco_ds.vocabulary.num_classes),
        output_schema=ppe_task.output_schema,
        preprocessing_spec=spec.to_preprocessing_spec(),
        training_spec=TrainingSpec(
            optimizer_name="adamw", learning_rate=1e-3, batch_size=2, epochs=1, seed=21
        ),
        dataset_reference=coco_ds.to_dataset_reference(),
    )
    signs_task = VisionFCOSDetectionTask(vocabulary=voc_ds.vocabulary, input_spec=spec)
    signs_spec = ModelSpec(
        architecture_name="uvm_fcos_detector",
        architecture_config=_det_arch_config(voc_ds.vocabulary.num_classes),
        output_schema=signs_task.output_schema,
        preprocessing_spec=spec.to_preprocessing_spec(),
        training_spec=TrainingSpec(
            optimizer_name="adamw", learning_rate=1e-3, batch_size=2, epochs=1, seed=31
        ),
        dataset_reference=voc_ds.to_dataset_reference(),
    )

    with factory.create(
        ppe_spec,
        model_id="ppe_det_v1",
        task=ppe_task,
        device=device,
        best_metric_name="map",
        best_metric_mode="max",
    ) as ppe_inst:
        ppe_batches = list(coco_loader)
        ppe_inst.train(
            ppe_batches,
            epochs=1,
            val_loader=ppe_batches,
            auto_checkpoint=True,
            checkpoint_metrics={"map_50": 0.999},  # explicit override preserved
        )
        assert ppe_inst.last_generation_id == 1
        snap_meta = verify_generation_snapshot(ppe_inst.workspace, 1)
        # Auto-forwarded 'map' from val_metrics, preserved explicit caller 'map_50'.
        assert "map" in snap_meta.metrics
        assert snap_meta.metrics["map_50"] == pytest.approx(0.999)
        assert "val_loss" in snap_meta.metrics
        ppe_weights_before = {k: v.clone() for k, v in ppe_inst.model.state_dict().items()}

    with factory.create(
        signs_spec,
        model_id="signs_det_v1",
        task=signs_task,
        device=device,
    ) as signs_inst:
        signs_inst.train(voc_loader, epochs=1, auto_checkpoint=True)
        assert signs_inst.spec.output_schema.vocabulary == voc_ds.vocabulary

    # 4. Resume ppe_det_v1 & verify weight fidelity + vocabulary mismatch guard.
    with pytest.raises(UVMConfigError, match="vocabulary"):
        factory.resume(
            "ppe_det_v1",
            selector="last",
            task=VisionFCOSDetectionTask(vocabulary=voc_ds.vocabulary, input_spec=spec),
            device=device,
        )

    ppe_resume_task = VisionFCOSDetectionTask(vocabulary=coco_ds.vocabulary, input_spec=spec)
    with factory.resume("ppe_det_v1", selector="last", task=ppe_resume_task, device=device) as res:
        for key, prev_tensor in ppe_weights_before.items():
            assert torch.allclose(prev_tensor, res.model.state_dict()[key])

    # 5. Read-only evaluation & ModelInstance.predict() + closed guard + record_evaluation.
    with factory.load_for_evaluation(
        "ppe_det_v1", selector="best", task=ppe_resume_task, device=device
    ) as ro:
        assert ro.read_only is True
        ro_pred = ro.predict(
            VisionImage(
                tensor=torch.rand((3, 64, 64), device=device),
                channel_semantics=ChannelSemantics.RGB,
                range_policy=PixelRangePolicy.FLOAT_0_1,
            )
        )
        assert isinstance(ro_pred, DetectionPrediction)
        assert ro_pred.vocabulary == coco_ds.vocabulary
    with pytest.raises(UVMConfigError):
        ro.predict(
            VisionImage(
                tensor=torch.rand((3, 64, 64), device=device),
                channel_semantics=ChannelSemantics.RGB,
                range_policy=PixelRangePolicy.FLOAT_0_1,
            )
        )

    rec = factory.record_evaluation(
        "ppe_det_v1",
        list(coco_loader),
        selector="best",
        task=ppe_resume_task,
        device=device,
        dataset_ref=coco_ds.to_dataset_reference(),
    )
    assert rec.dataset_ref_hash == coco_ds.to_dataset_reference().spec_hash
    assert len(list_evaluation_records(factory.workspace_registry.get("ppe_det_v1"))) == 1


@pytest.mark.integration
def test_custom_builder_injection_with_register_builtins_false() -> None:
    builders = ModelBuilderRegistry(register_builtins=False)
    assert builders.registered_names() == ()
    vocab = ClassVocabulary(("x", "y"))
    spec = _rgb_spec()
    cls_spec = ModelSpec(
        architecture_name="uvm_classifier",
        architecture_config=_cls_arch_config(2),
        output_schema=build_vision_classification_schema(vocab, input_spec=spec),
        preprocessing_spec=spec.to_preprocessing_spec(),
    )
    with pytest.raises(UVMConfigError, match="No registered architecture builder"):
        builders.build_model(cls_spec)
