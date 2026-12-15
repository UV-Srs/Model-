"""Integration, spawn worker, loader resume, and AST boundary tests for v0.2-C2."""

from __future__ import annotations

import ast
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from uvm.architectures import (
    UVMBackboneConfig,
    UVMClassifier,
    UVMClassifierConfig,
    UVMFCOSDetector,
    UVMFCOSDetectorConfig,
    UVMPANNeckConfig,
)
from uvm.core.sampling import DeterministicBatchLoader
from uvm.core.schema import ClassVocabulary
from uvm.data.vision import (
    COCODatasetConfig,
    COCODetectionDataset,
    VisionCollationConfig,
    VisionImagePreprocessingConfig,
    VOCDatasetConfig,
    VOCDetectionDataset,
    YOLOClassificationDataset,
    YOLODatasetConfig,
    YOLODetectionDataset,
    as_worker_dataset,
    make_classification_collate_fn,
    make_detection_collate_fn,
)
from uvm.ops import assign_fcos_targets, generate_grid_points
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


def _collect_imports(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    return modules


@pytest.mark.integration
def test_vision_external_adapters_dependency_boundaries() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    data_vision_dir = repo_root / "uvm" / "data" / "vision"
    forbidden = (
        "pycocotools",
        "pydantic",
        "torchvision",
        "timm",
        "ultralytics",
        "uvm.tasks",
        "uvm.architectures",
        "uvm.layers",
        "uvm.ops",
        "uvm.training",
        "uvm.evaluation",
        "uvm.instances",
        "uvm.api",
    )
    adapter_modules = {
        "uvm.data.vision.native",
        "uvm.data.vision.yolo",
        "uvm.data.vision.coco",
        "uvm.data.vision.voc",
    }
    py_files = sorted(data_vision_dir.glob("*.py"))
    names = {p.name for p in py_files}
    assert {"yolo.py", "coco.py", "voc.py", "native.py"}.issubset(names)
    for py_file in py_files:
        imports = _collect_imports(py_file)
        for mod in imports:
            for bad in forbidden:
                assert not mod.startswith(bad), (
                    f"uvm/data/vision/{py_file.name} illegally imports {mod}"
                )
        if py_file.stem in {"native", "yolo", "coco", "voc"}:
            self_mod = f"uvm.data.vision.{py_file.stem}"
            siblings = adapter_modules - {self_mod}
            for sib in siblings:
                assert sib not in imports, f"{self_mod} illegally cross-imports {sib}"


def _build_yolo_cls_and_det(
    tmp_path: Path,
) -> tuple[YOLOClassificationDataset, YOLODetectionDataset]:
    cls_root = tmp_path / "yolo_cls"
    for idx, (cls_name, hw, rgb) in enumerate(
        (
            ("helmet", (48, 48), (200, 10, 10)),
            ("vest", (56, 40), (10, 200, 10)),
            ("helmet", (40, 56), (180, 30, 30)),
            ("vest", (60, 60), (30, 180, 30)),
        )
    ):
        _write_png(cls_root / f"train/{cls_name}/img_{idx}.png", hw, rgb)
    yolo_cls = YOLOClassificationDataset(
        YOLODatasetConfig(
            root=cls_root,
            dataset_name="yolo_cls_it",
            split="train",
            task_type="classification",
            vocabulary=ClassVocabulary(("helmet", "vest")),
            preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
        )
    )

    det_root = tmp_path / "yolo_det"
    (det_root / "labels/train").mkdir(parents=True, exist_ok=True)
    for idx, hw in enumerate(((48, 52), (64, 64), (50, 40), (60, 62))):
        _write_png(det_root / f"images/train/d_{idx}.png", hw, (20, 40 + idx * 25, 80))
        lbl = "" if idx == 2 else "0 0.5 0.5 0.5 0.5\n"
        (det_root / f"labels/train/d_{idx}.txt").write_text(lbl, encoding="utf-8")
    (det_root / "data.yaml").write_text(
        "train: images/train\nnames:\n  - box\n",
        encoding="utf-8",
    )
    yolo_det = YOLODetectionDataset(
        YOLODatasetConfig(
            root=det_root,
            dataset_name="yolo_det_it",
            split="train",
            task_type="detection",
            vocabulary=ClassVocabulary(("box",)),
            preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
        )
    )
    return yolo_cls, yolo_det


def _build_coco_det(tmp_path: Path) -> COCODetectionDataset:
    root = tmp_path / "coco_det"
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for idx, (h, w) in enumerate(((48, 52), (64, 64), (50, 40), (60, 62))):
        rel = f"images/c_{idx}.png"
        _write_png(root / rel, (h, w), (30 + idx * 20, 60, 90))
        images.append({"id": idx + 10, "file_name": rel, "width": w, "height": h})
        if idx != 2:
            annotations.append(
                {
                    "id": idx + 1,
                    "image_id": idx + 10,
                    "category_id": 5,
                    "bbox": [4.0, 4.0, 20.0, 20.0],
                    "iscrowd": int(idx == 1),
                }
            )
    (root / "annotations").mkdir(parents=True, exist_ok=True)
    (root / "annotations/instances_train.json").write_text(
        json.dumps(
            {
                "images": images,
                "categories": [{"id": 5, "name": "box"}],
                "annotations": annotations,
            }
        ),
        encoding="utf-8",
    )
    return COCODetectionDataset(
        COCODatasetConfig(
            root=root,
            dataset_name="coco_det_it",
            split="train",
            vocabulary=ClassVocabulary(("box",)),
            preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
        )
    )


def _build_voc_det(tmp_path: Path) -> VOCDetectionDataset:
    root = tmp_path / "voc_det"
    (root / "ImageSets/Main").mkdir(parents=True, exist_ok=True)
    (root / "Annotations").mkdir(parents=True, exist_ok=True)
    stems: list[str] = []
    for idx, (h, w) in enumerate(((48, 52), (64, 64), (50, 40), (60, 62))):
        stem = f"v_{idx}"
        stems.append(stem)
        _write_png(root / f"JPEGImages/{stem}.png", (h, w), (50, 20 + idx * 30, 70))
        obj = (
            ""
            if idx == 2
            else (
                "<object><name>box</name>"
                f"<difficult>{int(idx == 1)}</difficult>"
                "<bndbox><xmin>5</xmin><ymin>5</ymin><xmax>24</xmax><ymax>24</ymax></bndbox>"
                "</object>"
            )
        )
        (root / f"Annotations/{stem}.xml").write_text(
            f"<annotation><size><width>{w}</width><height>{h}</height><depth>3</depth></size>"
            f"{obj}</annotation>",
            encoding="utf-8",
        )
    (root / "ImageSets/Main/train.txt").write_text("\n".join(stems) + "\n", encoding="utf-8")
    return VOCDetectionDataset(
        VOCDatasetConfig(
            root=root,
            dataset_name="voc_det_it",
            split="train",
            vocabulary=ClassVocabulary(("box",)),
            preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
        )
    )


@pytest.mark.integration
def test_external_adapters_spawn_workers_resume_and_model_smoke(tmp_path: Path) -> None:
    yolo_cls, yolo_det = _build_yolo_cls_and_det(tmp_path)
    coco_det = _build_coco_det(tmp_path)
    voc_det = _build_voc_det(tmp_path)

    for ds in (yolo_cls, yolo_det, coco_det, voc_det):
        restored = pickle.loads(pickle.dumps(ds))
        assert restored.content_hash == ds.content_hash
        assert restored.config_hash == ds.config_hash

    cls_collate = make_classification_collate_fn(pad_to_max=True, pad_to_divisible=32)
    cls_loader_a = DeterministicBatchLoader(
        yolo_cls, batch_size=2, shuffle=True, seed=29, collate_fn=cls_collate
    )
    cls_loader_a.sampler.advance_epoch(1)
    saved = cls_loader_a.state_dict()
    cls_batches_a = list(cls_loader_a)

    cls_loader_b = DeterministicBatchLoader(
        yolo_cls, batch_size=2, shuffle=True, seed=29, collate_fn=cls_collate
    )
    cls_loader_b.load_state_dict(saved)
    cls_batches_b = list(cls_loader_b)
    for b1, b2 in zip(cls_batches_a, cls_batches_b, strict=True):
        assert torch.equal(b1.images.tensor, b2.images.tensor)
        assert torch.equal(b1.labels, b2.labels)
        assert torch.equal(b1.valid_pixel_mask, b2.valid_pixel_mask)

    # Spawn worker DataLoader parity for YOLO, COCO, and VOC detection adapters.
    det_collate = make_detection_collate_fn(
        VisionCollationConfig(pad_to_max=True, pad_to_divisible=32)
    )
    sample_det_batch = None
    for det_ds in (yolo_det, coco_det, voc_det):
        single_batches = list(
            DeterministicBatchLoader(det_ds, batch_size=2, shuffle=False, collate_fn=det_collate)
        )
        worker_loader = DataLoader(
            as_worker_dataset(det_ds),
            batch_size=2,
            shuffle=False,
            num_workers=2,
            timeout=30,
            collate_fn=det_collate,
        )
        multi_batches = list(worker_loader)
        assert len(multi_batches) == len(single_batches) == 2
        for sb, mb in zip(single_batches, multi_batches, strict=True):
            assert torch.equal(sb.images.tensor, mb.images.tensor)
            assert torch.equal(sb.valid_pixel_mask, mb.valid_pixel_mask)
            assert sb.original_sizes == mb.original_sizes
            assert sb.valid_regions == mb.valid_regions
            for ann_s, ann_m in zip(sb.targets.annotations, mb.targets.annotations, strict=True):
                assert torch.equal(ann_s.boxes.boxes, ann_m.boxes.boxes)
                assert torch.equal(ann_s.labels, ann_m.labels)
        if sample_det_batch is None:
            sample_det_batch = single_batches[0]

    classifier = UVMClassifier(
        UVMClassifierConfig(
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
            num_classes=2,
        )
    )
    classifier.eval()
    with torch.no_grad():
        logits = classifier(cls_batches_a[0].images.tensor)
    assert logits.shape == (2, 2)

    assert sample_det_batch is not None
    detector = UVMFCOSDetector(
        UVMFCOSDetectorConfig(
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
            num_classes=1,
        )
    )
    detector.eval()
    with torch.no_grad():
        det_out = detector(sample_det_batch.images.tensor)
    pts, strides = generate_grid_points(det_out.feature_shapes, det_out.strides)
    ann0 = sample_det_batch.targets.annotations[0]
    _, _, _, pos_mask, _, _ = assign_fcos_targets(
        pts,
        strides,
        ((0.0, 64.0), (64.0, 128.0), (128.0, float("inf"))),
        ann0.boxes.boxes,
        ann0.labels,
        num_classes=1,
        gt_is_ignored=sample_det_batch.gt_is_ignored[0],
    )
    vx0, vy0, vx1, vy1 = sample_det_batch.valid_regions[0]
    valid_pts = (pts[:, 0] >= vx0) & (pts[:, 0] < vx1) & (pts[:, 1] >= vy0) & (pts[:, 1] < vy1)
    assert not bool(torch.any(pos_mask & (~valid_pts)).item())
