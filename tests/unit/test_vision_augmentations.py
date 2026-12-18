"""Unit tests for UVM Trainer v0.1 Stage T3 (deterministic Vision augmentations)."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from uvm.core.exceptions import UVMConfigError
from uvm.core.sampling import DeterministicEpochSampler
from uvm.data.vision import (
    EpochAwareSampler,
    RandomBrightness,
    RandomContrast,
    RandomGrayscale,
    RandomHorizontalFlip,
    RandomResizedCrop,
    RandomRotate90,
    RandomSaturation,
    RandomVerticalFlip,
    Resize,
    VisionAugmentationPipeline,
)
from uvm.vision import (
    AdaptedClassificationSample,
    AdaptedDetectionSample,
    BoundingBoxes,
    BoxFormat,
    ChannelSemantics,
    CoordinateSystem,
    DetectionAnnotation,
    ImageLayout,
    ImageNormalization,
    PixelRangePolicy,
    VisionImage,
)


def _make_det_sample(
    *,
    h: int = 40,
    w: int = 60,
    boxes: list[list[float]] | None = None,
    labels: list[int] | None = None,
    is_difficult: list[bool] | None = None,
    is_crowd: list[bool] | None = None,
    box_format: BoxFormat = BoxFormat.XYXY,
    coord_sys: CoordinateSystem = CoordinateSystem.ABSOLUTE,
    layout: ImageLayout = ImageLayout.CHW,
    range_policy: PixelRangePolicy = PixelRangePolicy.FLOAT_0_1,
) -> AdaptedDetectionSample:
    img_t = torch.arange(3 * h * w, dtype=torch.float32).reshape(3, h, w) / float(3 * h * w)
    if range_policy == PixelRangePolicy.UINT8_0_255:
        img_t = (img_t * 255.0).round().to(torch.uint8)
    elif range_policy == PixelRangePolicy.FLOAT_MINUS_1_1:
        img_t = img_t * 2.0 - 1.0
    if layout == ImageLayout.HWC:
        img_t = img_t.permute(1, 2, 0).contiguous()

    img = VisionImage(
        tensor=img_t,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=range_policy,
        layout=layout,
    )
    box_list = [[10.0, 5.0, 30.0, 25.0], [35.0, 15.0, 55.0, 35.0]] if boxes is None else boxes
    lbl_list = [0, 1] if labels is None else labels
    b_t = (
        torch.zeros((0, 4), dtype=torch.float32)
        if len(box_list) == 0
        else torch.tensor(box_list, dtype=torch.float32)
    )
    meta: dict[str, object] = {}
    if is_difficult is not None:
        meta["is_difficult"] = is_difficult
    if is_crowd is not None:
        meta["is_crowd"] = is_crowd
    ann = DetectionAnnotation(
        boxes=BoundingBoxes(
            boxes=b_t,
            box_format=box_format,
            coordinate_system=coord_sys,
            image_size=(h, w),
        ),
        labels=torch.tensor(lbl_list, dtype=torch.int64),
        num_classes=2,
        metadata=meta,
    )
    return AdaptedDetectionSample(image=img, annotation=ann)


@pytest.mark.unit
def test_augmentation_determinism_epoch_sample_and_global_rng_isolation() -> None:
    sample = _make_det_sample(is_difficult=[True, False], is_crowd=[False, True])
    pipe = VisionAugmentationPipeline(
        [
            RandomHorizontalFlip(p=0.5),
            RandomVerticalFlip(p=0.5),
            RandomRotate90(p=0.5),
            RandomBrightness(brightness=0.3, p=0.8),
            RandomContrast(contrast=0.3, p=0.8),
            RandomSaturation(saturation=0.3, p=0.8),
            RandomGrayscale(p=0.3),
        ]
    )

    # Perturb global RNGs between identical calls
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    out_a = pipe.apply_for_sample(sample, base_seed=42, epoch=0, sample_id="img_001")

    random.seed(99999)
    np.random.seed(99999)
    torch.manual_seed(99999)
    _ = torch.randn(100)
    out_b = pipe.apply_for_sample(sample, base_seed=42, epoch=0, sample_id="img_001")

    assert torch.equal(out_a.image.tensor, out_b.image.tensor)
    assert torch.equal(out_a.annotation.boxes.boxes, out_b.annotation.boxes.boxes)
    assert torch.equal(out_a.annotation.labels, out_b.annotation.labels)

    # Different epochs and different sample IDs produce independent streams
    diffs_epoch = [
        not torch.equal(
            out_a.image.tensor,
            pipe.apply_for_sample(sample, base_seed=42, epoch=ep, sample_id="img_001").image.tensor,
        )
        for ep in range(1, 6)
    ]
    assert any(diffs_epoch)

    diffs_id = [
        not torch.equal(
            out_a.image.tensor,
            pipe.apply_for_sample(
                sample, base_seed=42, epoch=0, sample_id=f"other_{i}"
            ).image.tensor,
        )
        for i in range(5)
    ]
    assert any(diffs_id)


@pytest.mark.unit
def test_geometric_transforms_preserve_boxes_labels_flags_and_empty_samples() -> None:
    sample = _make_det_sample(
        h=40,
        w=60,
        boxes=[[10.0, 5.0, 30.0, 25.0]],
        labels=[1],
        is_difficult=[True],
        is_crowd=[False],
    )
    gen = torch.Generator(device="cpu").manual_seed(0)

    # Horizontal flip: [10, 5, 30, 25] on W=60 -> [30, 5, 50, 25]
    hflip = RandomHorizontalFlip(p=1.0).apply(sample, gen)
    assert torch.allclose(
        hflip.annotation.boxes.boxes, torch.tensor([[30.0, 5.0, 50.0, 25.0]])
    )
    assert hflip.annotation.metadata["is_difficult"] == (True,)

    # Vertical flip: [10, 5, 30, 25] on H=40 -> [10, 15, 30, 35]
    vflip = RandomVerticalFlip(p=1.0).apply(sample, gen)
    assert torch.allclose(
        vflip.annotation.boxes.boxes, torch.tensor([[10.0, 15.0, 30.0, 35.0]])
    )

    # Rotate 90 CCW (k=1): (40, 60) -> (60, 40), [10, 5, 30, 25] -> [5, 30, 25, 50]
    rot90 = RandomRotate90(p=1.0, k_choices=(1,)).apply(sample, gen)
    assert rot90.image.spatial_size == (60, 40)
    assert torch.allclose(
        rot90.annotation.boxes.boxes, torch.tensor([[5.0, 30.0, 25.0, 50.0]])
    )

    # Resize (40, 60) -> (80, 120): scales boxes by 2x
    resized = Resize((80, 120)).apply(sample, gen)
    assert resized.image.spatial_size == (80, 120)
    assert torch.allclose(
        resized.annotation.boxes.boxes, torch.tensor([[20.0, 10.0, 60.0, 50.0]])
    )

    # RandomResizedCrop clips/filters boxes and keeps labels & flags aligned
    two_box = _make_det_sample(
        h=40,
        w=60,
        boxes=[[0.0, 0.0, 4.0, 4.0], [15.0, 10.0, 45.0, 30.0]],
        labels=[0, 1],
        is_difficult=[True, False],
        is_crowd=[False, True],
    )
    cropped = RandomResizedCrop(
        (32, 32), scale=(0.5, 0.8), min_box_size=1.0, min_visibility=0.1
    ).apply(two_box, gen)
    assert cropped.image.spatial_size == (32, 32)
    assert cropped.annotation.image_size == (32, 32)
    n_kept = cropped.annotation.num_objects
    assert len(cropped.annotation.labels) == n_kept
    assert len(cropped.annotation.metadata["is_difficult"]) == n_kept
    assert len(cropped.annotation.metadata["is_crowd"]) == n_kept

    # Empty detection sample preserved cleanly
    empty_sample = _make_det_sample(boxes=[], labels=[])
    empty_out = VisionAugmentationPipeline(
        [RandomHorizontalFlip(p=1.0), Resize((32, 32)), RandomResizedCrop((24, 24))]
    ).apply_for_sample(empty_sample, base_seed=7, epoch=0, sample_id="empty")
    assert empty_out.annotation.num_objects == 0
    assert empty_out.image.spatial_size == (24, 24)


@pytest.mark.unit
def test_classification_hwc_photometrics_and_validation_rejections() -> None:
    # HWC uint8 classification sample preserves layout & policy across pipeline
    hwc_t = torch.full((24, 24, 3), 120, dtype=torch.uint8)
    cls_sample = AdaptedClassificationSample(
        image=VisionImage(
            tensor=hwc_t,
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.UINT8_0_255,
            layout=ImageLayout.HWC,
        ),
        label=1,
    )
    pipe = VisionAugmentationPipeline(
        [
            RandomHorizontalFlip(p=1.0),
            RandomBrightness(brightness=0.2, p=1.0),
            RandomContrast(contrast=0.2, p=1.0),
            RandomSaturation(saturation=0.2, p=1.0),
            RandomGrayscale(p=1.0),
            Resize((32, 32)),
        ]
    )
    cls_out = pipe.apply_for_sample(cls_sample, base_seed=5, epoch=1, sample_id="cls_0")
    assert cls_out.image.layout == ImageLayout.HWC
    assert cls_out.image.range_policy == PixelRangePolicy.UINT8_0_255
    assert cls_out.image.spatial_size == (32, 32)
    assert cls_out.label == 1

    # Invalid configs rejected
    with pytest.raises(UVMConfigError):
        RandomHorizontalFlip(p=1.5)
    with pytest.raises(UVMConfigError):
        RandomRotate90(k_choices=(4,))
    with pytest.raises(UVMConfigError):
        RandomResizedCrop((32, 32), scale=(0.8, 0.5))
    with pytest.raises(UVMConfigError):
        VisionAugmentationPipeline(["not_an_op"])  # type: ignore[list-item]

    # Photometric op rejects NORMALIZED_FLOAT
    norm_img = VisionImage(
        tensor=torch.zeros((3, 16, 16), dtype=torch.float32),
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.NORMALIZED_FLOAT,
        layout=ImageLayout.CHW,
        normalization=ImageNormalization(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            source_range=PixelRangePolicy.FLOAT_0_1,
        ),
    )
    gen = torch.Generator(device="cpu").manual_seed(0)
    with pytest.raises(UVMConfigError, match="denormalize"):
        RandomBrightness(p=1.0).apply(norm_img, gen)
    # Geometric op still works on NORMALIZED_FLOAT
    assert RandomHorizontalFlip(p=1.0).apply(norm_img, gen).range_policy == (
        PixelRangePolicy.NORMALIZED_FLOAT
    )

    # RandomSaturation rejects GRAYSCALE
    gray_img = VisionImage(
        tensor=torch.zeros((1, 16, 16), dtype=torch.float32),
        channel_semantics=ChannelSemantics.GRAYSCALE,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.CHW,
    )
    with pytest.raises(UVMConfigError, match="GRAYSCALE"):
        RandomSaturation(p=1.0).apply(gray_img, gen)


@pytest.mark.unit
def test_epoch_aware_sampler_advance_epoch_syncs_wrapped_sampler() -> None:
    base = DeterministicEpochSampler(6, shuffle=True, seed=11, epoch=0)
    sampler = EpochAwareSampler(base)
    assert sampler.epoch == 0
    assert sampler.sampler.epoch == 0

    ep1 = sampler.advance_epoch(1)
    assert ep1 == 1
    assert sampler.epoch == 1
    assert sampler.sampler.epoch == 1

    ep3 = sampler.advance_epoch(2)
    assert ep3 == 3
    assert sampler.epoch == 3
    assert sampler.sampler.epoch == 3
    assert list(sampler) == [(idx, 3) for idx in sampler.indices_for_epoch(3)]

    state = sampler.state_dict()
    assert state["epoch"] == 3

    restored_base = DeterministicEpochSampler(6, shuffle=True, seed=11, epoch=0)
    restored = EpochAwareSampler(restored_base)
    restored.load_state_dict(state)
    assert restored.epoch == 3
    assert restored.sampler.epoch == 3
    assert list(restored) == list(sampler)
