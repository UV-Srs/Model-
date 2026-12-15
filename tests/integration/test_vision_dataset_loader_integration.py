"""Integration, multiprocessing worker, loader resume, and AST boundary tests for v0.2-C1."""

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
    UVMNativeClassificationDataset,
    UVMNativeDatasetConfig,
    UVMNativeDetectionDataset,
    VisionCollationConfig,
    VisionImagePreprocessingConfig,
    as_worker_dataset,
    make_classification_collate_fn,
    make_detection_collate_fn,
    sha256_file,
)
from uvm.ops.fcos import assign_fcos_targets, generate_grid_points
from uvm.vision import (
    ChannelSemantics,
    ImageLayout,
    PixelRangePolicy,
    VisionInputSpec,
)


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


def _make_native_cls_dataset(root: Path) -> UVMNativeClassificationDataset:
    vocab = ClassVocabulary(("a", "b"))
    records: list[dict[str, Any]] = []
    for idx in range(4):
        rel = f"images/{idx}.png"
        _write_png(root / rel, (64 if idx % 2 == 0 else 50, 64), (idx * 40, 20, 10))
        records.append({"image": rel, "label": idx % 2, "image_id": f"c_{idx}"})
    split_path = root / "splits/train.jsonl"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    manifest = {
        "format": "uvm_native",
        "format_version": 1,
        "task_type": "classification",
        "vocabulary": vocab.to_dict(),
        "splits": {
            "train": {
                "manifest": "splits/train.jsonl",
                "num_samples": len(records),
                "sha256": sha256_file(split_path),
            }
        },
    }
    (root / "dataset.json").write_text(json.dumps(manifest), encoding="utf-8")
    spec = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )
    return UVMNativeClassificationDataset(
        UVMNativeDatasetConfig(
            root=root,
            dataset_name="worker_cls",
            preprocessing=VisionImagePreprocessingConfig(input_spec=spec),
            task_type="classification",
        )
    )


def _make_native_det_dataset(root: Path) -> UVMNativeDetectionDataset:
    vocab = ClassVocabulary(("box",))
    records = []
    for idx, (h, w) in enumerate(((48, 52), (64, 64), (50, 40), (60, 62))):
        rel = f"images/d_{idx}.png"
        _write_png(root / rel, (h, w), (20, 30 + idx * 30, 50))
        records.append(
            {
                "image": rel,
                "image_id": f"d_{idx}",
                "height": h,
                "width": w,
                "boxes": [[4.0, 4.0, 24.0, 24.0]] if idx != 2 else [],
                "labels": [0] if idx != 2 else [],
                "is_difficult": [idx == 1] if idx != 2 else [],
                "is_crowd": [False] if idx != 2 else [],
            }
        )
    split_path = root / "splits/train.jsonl"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    manifest = {
        "format": "uvm_native",
        "format_version": 1,
        "task_type": "detection",
        "vocabulary": vocab.to_dict(),
        "splits": {
            "train": {
                "manifest": "splits/train.jsonl",
                "num_samples": len(records),
                "sha256": sha256_file(split_path),
            }
        },
    }
    (root / "dataset.json").write_text(json.dumps(manifest), encoding="utf-8")
    spec = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )
    return UVMNativeDetectionDataset(
        UVMNativeDatasetConfig(
            root=root,
            dataset_name="worker_det",
            preprocessing=VisionImagePreprocessingConfig(input_spec=spec),
            task_type="detection",
        )
    )


@pytest.mark.integration
def test_vision_dataset_dependency_boundaries() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    data_vision_dir = repo_root / "uvm" / "data" / "vision"
    forbidden = (
        "torch.nn",
        "torch.optim",
        "torchvision",
        "timm",
        "ultralytics",
        "segmentation_models_pytorch",
        "transformers",
        "pycocotools",
        "pydantic",
        "uvm.tasks",
        "uvm.architectures",
        "uvm.layers",
        "uvm.ops",
        "uvm.training",
        "uvm.evaluation",
        "uvm.instances",
        "uvm.export",
        "uvm.inference",
        "uvm.api",
    )
    py_files = list(data_vision_dir.glob("*.py"))
    assert py_files, "Expected uvm/data/vision modules to exist."
    for py_file in py_files:
        imports = _collect_imports(py_file)
        for mod in imports:
            for bad in forbidden:
                assert not mod.startswith(bad), (
                    f"uvm/data/vision/{py_file.name} illegally imports {mod}"
                )
        if py_file.name == "io.py":
            for higher in (
                "uvm.data.vision.transforms",
                "uvm.data.vision.contracts",
                "uvm.data.vision.collate",
                "uvm.data.vision.native",
            ):
                assert higher not in imports
        if py_file.name == "validation.py":
            for sibling in (
                "uvm.data.vision.io",
                "uvm.data.vision.transforms",
                "uvm.data.vision.contracts",
                "uvm.data.vision.collate",
                "uvm.data.vision.native",
            ):
                assert sibling not in imports


@pytest.mark.integration
def test_deterministic_loader_resume_and_spawn_worker_parity(tmp_path: Path) -> None:
    cls_ds = _make_native_cls_dataset(tmp_path / "cls")
    det_ds = _make_native_det_dataset(tmp_path / "det")

    # Direct dataset pickling must succeed cleanly across Windows spawn.
    restored_cls = pickle.loads(pickle.dumps(cls_ds))
    restored_det = pickle.loads(pickle.dumps(det_ds))
    assert restored_cls.content_hash == cls_ds.content_hash
    assert restored_det.content_hash == det_ds.content_hash

    cls_collate = make_classification_collate_fn(pad_to_max=True, pad_to_divisible=32)
    loader_a = DeterministicBatchLoader(
        cls_ds, batch_size=2, shuffle=True, seed=17, collate_fn=cls_collate
    )
    loader_a.sampler.advance_epoch(1)
    saved_state = loader_a.state_dict()
    batches_a = list(loader_a)

    loader_b = DeterministicBatchLoader(
        cls_ds, batch_size=2, shuffle=True, seed=17, collate_fn=cls_collate
    )
    loader_b.load_state_dict(saved_state)
    batches_b = list(loader_b)
    for b1, b2 in zip(batches_a, batches_b, strict=True):
        assert torch.equal(b1.images.tensor, b2.images.tensor)
        assert torch.equal(b1.labels, b2.labels)
        assert b1.valid_regions == b2.valid_regions

    # Multi-worker DataLoader parity against single-process collation (Windows spawn context)
    det_collate = make_detection_collate_fn(
        VisionCollationConfig(pad_to_max=True, pad_to_divisible=32)
    )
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

    # Smoke compatibility with Stage v0.2-B architectures and FCOS target valid-region masking.
    cls_batch = single_cls = list(
        DeterministicBatchLoader(cls_ds, batch_size=2, shuffle=False, collate_fn=cls_collate)
    )[0]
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
        logits = classifier(single_cls.images.tensor)
    assert logits.shape == (2, 2)
    assert cls_batch.valid_pixel_mask.shape[0] == 2

    det_batch = single_batches[0]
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
        det_out = detector(det_batch.images.tensor)
    pts, strides = generate_grid_points(det_out.feature_shapes, det_out.strides)
    ann0 = det_batch.targets.annotations[0]
    _, _, _, pos_mask, _, _ = assign_fcos_targets(
        pts,
        strides,
        ((0.0, 64.0), (64.0, 128.0), (128.0, float("inf"))),
        ann0.boxes.boxes,
        ann0.labels,
        num_classes=1,
        gt_is_ignored=det_batch.gt_is_ignored[0],
    )
    vx0, vy0, vx1, vy1 = det_batch.valid_regions[0]
    valid_pts = (pts[:, 0] >= vx0) & (pts[:, 0] < vx1) & (pts[:, 1] >= vy0) & (pts[:, 1] < vy1)
    assert not bool(torch.any(pos_mask & (~valid_pts)).item())


@pytest.mark.integration
def test_native_explicit_vocabulary_spawn_worker_parity(tmp_path: Path) -> None:
    root = tmp_path / "det_explicit"
    base_ds = _make_native_det_dataset(root)
    explicit_vocab = ClassVocabulary(("box",))
    spec = base_ds.config.preprocessing.input_spec
    det_ds = UVMNativeDetectionDataset(
        UVMNativeDatasetConfig(
            root=root,
            dataset_name="worker_det_explicit",
            preprocessing=VisionImagePreprocessingConfig(input_spec=spec),
            task_type="detection",
            vocabulary=explicit_vocab,
        )
    )
    restored_cfg = pickle.loads(pickle.dumps(det_ds.config))
    assert restored_cfg.vocabulary == explicit_vocab

    det_collate = make_detection_collate_fn(
        VisionCollationConfig(pad_to_max=True, pad_to_divisible=32)
    )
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
