"""Integration tests for multiprocessing, Windows spawn, persistent workers, and AST rules."""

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

from uvm.core.sampling import DeterministicEpochSampler
from uvm.core.schema import ClassVocabulary
from uvm.data.vision import (
    AugmentedVisionDataset,
    EpochAwareSampler,
    RandomBrightness,
    RandomHorizontalFlip,
    RandomResizedCrop,
    UVMNativeDatasetConfig,
    UVMNativeDetectionDataset,
    VisionAugmentationPipeline,
    VisionCollationConfig,
    VisionImagePreprocessingConfig,
    make_detection_collate_fn,
    sha256_file,
)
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


def _make_native_det_dataset(root: Path) -> UVMNativeDetectionDataset:
    vocab = ClassVocabulary(("pipe", "bolt"))
    records: list[dict[str, Any]] = []
    for idx in range(4):
        rel = f"images/{idx}.png"
        _write_png(root / rel, (48, 64), (idx * 40 + 10, 50, 90))
        records.append(
            {
                "image": rel,
                "image_id": f"det_{idx}",
                "height": 48,
                "width": 64,
                "boxes": [[6.0 + idx, 8.0, 28.0 + idx, 32.0]],
                "labels": [idx % 2],
                "box_format": "xyxy",
                "coordinate_system": "absolute",
            }
        )
    split_path = root / "splits/train.jsonl"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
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
        num_channels=3,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )
    return UVMNativeDetectionDataset(
        UVMNativeDatasetConfig(
            root=root,
            dataset_name="spawn_aug_det",
            preprocessing=VisionImagePreprocessingConfig(input_spec=spec),
            split="train",
            task_type="detection",
        )
    )


@pytest.mark.integration
def test_augmented_dataloader_spawn_persistent_workers_and_resume(tmp_path: Path) -> None:
    base_ds = _make_native_det_dataset(tmp_path / "det_ds")
    pipeline = VisionAugmentationPipeline(
        [
            RandomHorizontalFlip(p=0.5),
            RandomResizedCrop((32, 32), scale=(0.6, 1.0), min_box_size=1.0),
            RandomBrightness(brightness=0.25, p=1.0),
        ]
    )
    aug_ds = AugmentedVisionDataset(base_ds, pipeline, base_seed=2026)
    collate_fn = make_detection_collate_fn(
        VisionCollationConfig(input_spec=base_ds.input_spec)
    )

    def _run_epoch(
        loader: DataLoader[Any], sampler: EpochAwareSampler, epoch: int
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        sampler.set_epoch(epoch)
        out: list[tuple[torch.Tensor, torch.Tensor]] = []
        for batch in loader:
            boxes_cat = (
                torch.cat([ann.boxes.boxes for ann in batch.targets.annotations], dim=0)
                if batch.targets.annotations
                else torch.zeros((0, 4))
            )
            out.append((batch.images.tensor.clone(), boxes_cat.clone()))
        return out

    # 1. num_workers=0 baseline
    s_zero = EpochAwareSampler(DeterministicEpochSampler(len(aug_ds), shuffle=True, seed=99))
    dl_zero = DataLoader(aug_ds, batch_size=2, sampler=s_zero, num_workers=0, collate_fn=collate_fn)
    ep0_zero = _run_epoch(dl_zero, s_zero, 0)
    ep1_zero = _run_epoch(dl_zero, s_zero, 1)

    # 2. num_workers=2 with persistent_workers=True (Windows spawn)
    s_mp = EpochAwareSampler(DeterministicEpochSampler(len(aug_ds), shuffle=True, seed=99))
    dl_mp = DataLoader(
        aug_ds,
        batch_size=2,
        sampler=s_mp,
        num_workers=2,
        persistent_workers=True,
        collate_fn=collate_fn,
    )
    ep0_mp = _run_epoch(dl_mp, s_mp, 0)
    ep1_mp = _run_epoch(dl_mp, s_mp, 1)

    for (img0, box0), (img_m, box_m) in zip(ep0_zero, ep0_mp, strict=True):
        assert torch.equal(img0, img_m)
        assert torch.equal(box0, box_m)
    for (img1, box1), (img_m1, box_m1) in zip(ep1_zero, ep1_mp, strict=True):
        assert torch.equal(img1, img_m1)
        assert torch.equal(box1, box_m1)
    # Epoch 1 must differ from Epoch 0 even with persistent workers
    assert any(not torch.equal(a[0], b[0]) for a, b in zip(ep0_mp, ep1_mp, strict=True))

    # 3. Checkpoint / resume via EpochAwareSampler state_dict
    saved_state = s_mp.state_dict()
    s_resume = EpochAwareSampler(DeterministicEpochSampler(len(aug_ds), shuffle=True, seed=99))
    s_resume.load_state_dict(saved_state)
    dl_resume = DataLoader(
        aug_ds, batch_size=2, sampler=s_resume, num_workers=2, collate_fn=collate_fn
    )
    ep1_resumed = [
        (
            b.images.tensor.clone(),
            torch.cat([ann.boxes.boxes for ann in b.targets.annotations], dim=0),
        )
        for b in dl_resume
    ]
    for (img1, box1), (img_r, box_r) in zip(ep1_zero, ep1_resumed, strict=True):
        assert torch.equal(img1, img_r)
        assert torch.equal(box1, box_r)


@pytest.mark.integration
def test_augmentation_module_dependency_boundaries() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    aug_file = repo_root / "uvm" / "data" / "vision" / "augmentations.py"
    tree = ast.parse(aug_file.read_text(encoding="utf-8"), filename=str(aug_file))
    forbidden = (
        "torch.nn",
        "uvm.tasks",
        "uvm.training",
        "uvm.architectures",
        "uvm.evaluation",
        "uvm.instances",
        "uvm.geometry",
        "uvm.api",
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                for bad in forbidden:
                    assert not alias.name.startswith(bad), f"Illegal import {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            for bad in forbidden:
                assert not node.module.startswith(bad), f"Illegal import {node.module}"
