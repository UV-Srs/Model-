"""Integration tests for V3-A2 Windows spawn DataLoader determinism and collation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from uvm.core.sampling import DeterministicEpochSampler
from uvm.core.schema import ClassVocabulary
from uvm.data.vision import (
    AugmentedVisionDataset,
    CollatedCountingBatch,
    CollatedRegressionBatch,
    CollatedSegmentationBatch,
    EpochAwareSampler,
    RandomHorizontalFlip,
    RandomVerticalFlip,
    UVMNativeCountingDataset,
    UVMNativeDatasetConfig,
    UVMNativeRegressionDataset,
    UVMNativeSegmentationDataset,
    VisionAugmentationPipeline,
    VisionCollationConfig,
    VisionImagePreprocessingConfig,
    make_counting_collate_fn,
    make_regression_collate_fn,
    make_segmentation_collate_fn,
    sha256_file,
)
from uvm.vision.core import ChannelSemantics, ImageLayout, PixelRangePolicy, VisionInputSpec

pytestmark = pytest.mark.integration


def _make_preproc() -> VisionImagePreprocessingConfig:
    return VisionImagePreprocessingConfig(
        input_spec=VisionInputSpec(
            num_channels=3,
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
            layout=ImageLayout.NCHW,
        ),
        resize_mode="none",
    )


def _write_rgb_png(path: Path, hw: tuple[int, int], idx: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = hw
    img = Image.new("RGB", (w, h), color=(20 + idx * 10, 40, 80))
    img.putpixel((0, 0), (255, 255, 255))
    img.save(path, format="PNG")


def _write_mask_png(path: Path, hw: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    m = torch.zeros(hw, dtype=torch.uint8)
    m[0, 0] = 1
    Image.fromarray(m.numpy(), mode="L").save(path, format="PNG")


def _write_native_bundle(
    root: Path,
    *,
    task_type: str,
    records: list[dict[str, object]],
    extra: dict[str, object] | None = None,
) -> None:
    sp = root / "splits" / "train.jsonl"
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    manifest: dict[str, object] = {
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
    if extra:
        manifest.update(extra)
    (root / "dataset.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_spawn_dataloader_segmentation_determinism(tmp_path: Path) -> None:
    vocab = ClassVocabulary(classes=("bg", "pipe"))
    records = []
    for i in range(4):
        _write_rgb_png(tmp_path / "images" / f"{i}.png", (8, 8), i)
        _write_mask_png(tmp_path / "masks" / f"{i}.png", (8, 8))
        records.append({"image": f"images/{i}.png", "mask": f"masks/{i}.png", "image_id": f"s_{i}"})
    _write_native_bundle(
        tmp_path,
        task_type="semantic_segmentation",
        records=records,
        extra={"vocabulary": vocab.to_dict(), "ignore_index": 255},
    )

    ds = UVMNativeSegmentationDataset(
        UVMNativeDatasetConfig(
            root=tmp_path,
            dataset_name="seg_spawn",
            preprocessing=_make_preproc(),
            task_type="semantic_segmentation",
        )
    )
    aug_ds = AugmentedVisionDataset(
        ds,
        pipeline=VisionAugmentationPipeline(
            [RandomHorizontalFlip(p=0.5), RandomVerticalFlip(p=0.5)]
        ),
        base_seed=123,
    )
    sampler = EpochAwareSampler(DeterministicEpochSampler(len(aug_ds), shuffle=True, seed=123))
    loader = DataLoader(
        aug_ds,
        batch_sampler=None,
        batch_size=2,
        sampler=sampler,
        num_workers=2,
        multiprocessing_context="spawn",
        persistent_workers=True,
        collate_fn=make_segmentation_collate_fn(VisionCollationConfig(pad_to_max=True)),
    )

    sampler.set_epoch(0)
    run_a = list(loader)
    sampler.set_epoch(0)
    run_b = list(loader)
    assert len(run_a) == 2
    for b_a, b_b in zip(run_a, run_b, strict=True):
        assert isinstance(b_a, CollatedSegmentationBatch)
        assert isinstance(b_b, CollatedSegmentationBatch)
        assert torch.equal(b_a.images.tensor, b_b.images.tensor)
        assert torch.equal(b_a.masks, b_b.masks)
        assert b_a.image_ids == b_b.image_ids

    sampler.set_epoch(1)
    run_ep1 = list(loader)
    assert len(run_ep1) == 2
    ep0_ids = [item for b in run_a for item in b.image_ids]
    ep1_ids = [item for b in run_ep1 for item in b.image_ids]
    assert ep0_ids != ep1_ids or any(
        not torch.equal(b0.images.tensor, b1.images.tensor)
        for b0, b1 in zip(run_a, run_ep1, strict=True)
    )


def test_spawn_dataloader_regression_and_counting(tmp_path: Path) -> None:
    reg_root = tmp_path / "reg"
    cnt_root = tmp_path / "cnt"
    reg_records = []
    cnt_records = []
    for i in range(4):
        _write_rgb_png(reg_root / "images" / f"{i}.png", (8, 8), i)
        _write_rgb_png(cnt_root / "images" / f"{i}.png", (8, 8), i)
        reg_records.append(
            {"image": f"images/{i}.png", "targets": [10.0 + i, 2.0], "image_id": f"r_{i}"}
        )
        cnt_records.append({"image": f"images/{i}.png", "count": i, "image_id": f"c_{i}"})
    _write_native_bundle(
        reg_root,
        task_type="regression",
        records=reg_records,
        extra={"target_names": ["d_mm", "t_mm"]},
    )
    _write_native_bundle(
        cnt_root, task_type="counting", records=cnt_records, extra={"unit": "objects"}
    )

    reg_ds = AugmentedVisionDataset(
        UVMNativeRegressionDataset(
            UVMNativeDatasetConfig(
                root=reg_root,
                dataset_name="r",
                preprocessing=_make_preproc(),
                task_type="regression",
            )
        ),
        pipeline=VisionAugmentationPipeline([RandomHorizontalFlip(p=0.5)]),
        base_seed=7,
    )
    reg_loader = DataLoader(
        reg_ds,
        batch_size=2,
        sampler=EpochAwareSampler(DeterministicEpochSampler(len(reg_ds), shuffle=False, seed=7)),
        num_workers=2,
        multiprocessing_context="spawn",
        collate_fn=make_regression_collate_fn(),
    )
    reg_batches = list(reg_loader)
    assert len(reg_batches) == 2
    assert isinstance(reg_batches[0], CollatedRegressionBatch)
    assert reg_batches[0].targets.shape == (2, 2)

    cnt_ds = AugmentedVisionDataset(
        UVMNativeCountingDataset(
            UVMNativeDatasetConfig(
                root=cnt_root, dataset_name="c", preprocessing=_make_preproc(), task_type="counting"
            )
        ),
        pipeline=VisionAugmentationPipeline([RandomHorizontalFlip(p=0.5)]),
        base_seed=7,
    )
    cnt_loader = DataLoader(
        cnt_ds,
        batch_size=2,
        sampler=EpochAwareSampler(DeterministicEpochSampler(len(cnt_ds), shuffle=False, seed=7)),
        num_workers=2,
        multiprocessing_context="spawn",
        collate_fn=make_counting_collate_fn(),
    )
    cnt_batches = list(cnt_loader)
    assert len(cnt_batches) == 2
    assert isinstance(cnt_batches[0], CollatedCountingBatch)
    assert cnt_batches[0].counts.tolist() == [0.0, 1.0]
