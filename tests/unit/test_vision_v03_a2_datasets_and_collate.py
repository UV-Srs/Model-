"""Unit tests for UVM Vision v0.3-A2 dataset contracts, native adapters, collation, and augs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageOps

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError, UVMShapeError
from uvm.core.schema import ClassVocabulary
from uvm.data.transforms import create_sample_generator
from uvm.data.vision import (
    CollatedCountingBatch,
    CollatedRegressionBatch,
    CollatedSegmentationBatch,
    RandomBrightness,
    RandomHorizontalFlip,
    RandomResizedCrop,
    RandomRotate90,
    RandomVerticalFlip,
    Resize,
    UVMNativeClassificationDataset,
    UVMNativeCountingDataset,
    UVMNativeDatasetConfig,
    UVMNativeRegressionDataset,
    UVMNativeSegmentationDataset,
    VisionAugmentationPipeline,
    VisionCollationConfig,
    VisionImagePreprocessingConfig,
    collate_counting_samples,
    collate_regression_samples,
    collate_segmentation_samples,
    compute_vision_order_independent_content_hash,
    make_counting_collate_fn,
    make_regression_collate_fn,
    make_segmentation_collate_fn,
    sha256_file,
    transform_mask_for_exif,
)
from uvm.vision import (
    AdaptedCountingSample,
    AdaptedRegressionSample,
    AdaptedSegmentationSample,
)
from uvm.vision.core import ChannelSemantics, ImageLayout, PixelRangePolicy, VisionInputSpec

pytestmark = pytest.mark.unit


def _make_preproc(
    *,
    apply_exif_transpose: bool = False,
    exif_annotation_space: str = "raw_pixels",
) -> VisionImagePreprocessingConfig:
    spec = VisionInputSpec(
        num_channels=3,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )
    return VisionImagePreprocessingConfig(
        input_spec=spec,
        apply_exif_transpose=apply_exif_transpose,
        exif_annotation_space=exif_annotation_space,  # type: ignore[arg-type]
        resize_mode="none",
    )


def _write_rgb_png(
    path: Path, hw: tuple[int, int], color: tuple[int, int, int] = (30, 60, 90)
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = hw
    Image.new("RGB", (w, h), color=color).save(path, format="PNG")


def _write_mask_png(path: Path, arr_hw: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr_hw.to(torch.uint8).numpy(), mode="L").save(path, format="PNG")


def _write_native_bundle(
    root: Path,
    *,
    task_type: str,
    records: list[dict[str, object]],
    extra_manifest: dict[str, object] | None = None,
) -> None:
    split_path = root / "splits" / "train.jsonl"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    manifest: dict[str, object] = {
        "format": "uvm_native",
        "format_version": 1,
        "task_type": task_type,
        "splits": {
            "train": {
                "manifest": "splits/train.jsonl",
                "num_samples": len(records),
                "sha256": sha256_file(split_path),
            }
        },
    }
    if extra_manifest:
        manifest.update(extra_manifest)
    (root / "dataset.json").write_text(json.dumps(manifest), encoding="utf-8")


# ---------------------------------------------------------------------------
# Segmentation Native Dataset + Collation + Augmentations
# ---------------------------------------------------------------------------


def test_native_segmentation_dataset_valid_and_collate_with_padding(tmp_path: Path) -> None:
    vocab = ClassVocabulary(classes=("background", "pipe"))
    _write_rgb_png(tmp_path / "images" / "0.png", (6, 8), (10, 20, 30))
    _write_rgb_png(tmp_path / "images" / "1.png", (10, 12), (40, 50, 60))

    m0 = torch.zeros((6, 8), dtype=torch.uint8)
    m0[1:4, 2:6] = 1
    m0[0, 0] = 255
    _write_mask_png(tmp_path / "masks" / "0.png", m0)

    m1 = torch.ones((10, 12), dtype=torch.uint8)
    m1[0:2, 0:2] = 0
    _write_mask_png(tmp_path / "masks" / "1.png", m1)

    _write_native_bundle(
        tmp_path,
        task_type="semantic_segmentation",
        records=[
            {
                "image": "images/0.png",
                "mask": "masks/0.png",
                "image_id": "s0",
                "height": 6,
                "width": 8,
            },
            {
                "image": "images/1.png",
                "mask": "masks/1.png",
                "image_id": "s1",
                "height": 10,
                "width": 12,
            },
        ],
        extra_manifest={"ignore_index": 255, "vocabulary": vocab.to_dict()},
    )
    cfg = UVMNativeDatasetConfig(
        root=tmp_path,
        dataset_name="seg_test",
        preprocessing=_make_preproc(),
        split="train",
        task_type="semantic_segmentation",
    )
    ds = UVMNativeSegmentationDataset(cfg)
    assert len(ds) == 2
    assert ds.ignore_index == 255
    assert ds.vocabulary == vocab
    ds.validate(level="decode")
    ref = ds.to_dataset_reference()
    assert ref.num_samples == 2

    s0 = ds[0]
    assert isinstance(s0, AdaptedSegmentationSample)
    assert s0.mask.tensor.shape == (6, 8)
    assert int(s0.mask.tensor[0, 0].item()) == 255

    collate_fn = make_segmentation_collate_fn(
        VisionCollationConfig(pad_to_max=True, pad_to_divisible=8, pad_value=0.0)
    )
    batch = collate_fn([ds[0], ds[1]])
    assert isinstance(batch, CollatedSegmentationBatch)
    assert batch.images.spatial_size == (16, 16)
    assert batch.masks.shape == (2, 16, 16)
    assert batch.masks.dtype == torch.int64
    assert torch.all(batch.masks[0, 6:, :] == 255)
    assert torch.all(batch.masks[0, :, 8:] == 255)
    assert torch.all(batch.valid_pixel_mask[0, :6, :8])
    assert not torch.any(batch.valid_pixel_mask[0, 6:, :])
    batch.validate_against_vocabulary(vocab)


def test_native_segmentation_rejects_corrupt_non_png_mismatched_and_invalid_index(
    tmp_path: Path,
) -> None:
    vocab = ClassVocabulary(classes=("bg", "fg"))

    # 1. Non-PNG mask (JPEG bytes saved with .png extension)
    d1 = tmp_path / "non_png"
    _write_rgb_png(d1 / "images" / "0.png", (8, 8))
    (d1 / "masks").mkdir(parents=True, exist_ok=True)
    Image.new("L", (8, 8), color=0).save(d1 / "masks" / "0.png", format="JPEG")
    _write_native_bundle(
        d1,
        task_type="semantic_segmentation",
        records=[{"image": "images/0.png", "mask": "masks/0.png"}],
        extra_manifest={"vocabulary": vocab.to_dict()},
    )
    ds1 = UVMNativeSegmentationDataset(
        UVMNativeDatasetConfig(
            root=d1,
            dataset_name="d1",
            preprocessing=_make_preproc(),
            task_type="semantic_segmentation",
        )
    )
    with pytest.raises(UVMDataValidationError, match="PNG"):
        _ = ds1[0]

    # 2. Spatial mismatch
    d2 = tmp_path / "mismatch"
    _write_rgb_png(d2 / "images" / "0.png", (8, 8))
    _write_mask_png(d2 / "masks" / "0.png", torch.zeros((6, 8), dtype=torch.uint8))
    _write_native_bundle(
        d2,
        task_type="semantic_segmentation",
        records=[{"image": "images/0.png", "mask": "masks/0.png"}],
        extra_manifest={"vocabulary": vocab.to_dict()},
    )
    ds2 = UVMNativeSegmentationDataset(
        UVMNativeDatasetConfig(
            root=d2,
            dataset_name="d2",
            preprocessing=_make_preproc(),
            task_type="semantic_segmentation",
        )
    )
    with pytest.raises(UVMDataValidationError, match="mismatch"):
        _ = ds2[0]

    # 3. Invalid class index (3 not in {0, 1, 255})
    d3 = tmp_path / "bad_idx"
    _write_rgb_png(d3 / "images" / "0.png", (8, 8))
    bad_mask = torch.zeros((8, 8), dtype=torch.uint8)
    bad_mask[2, 2] = 3
    _write_mask_png(d3 / "masks" / "0.png", bad_mask)
    _write_native_bundle(
        d3,
        task_type="semantic_segmentation",
        records=[{"image": "images/0.png", "mask": "masks/0.png"}],
        extra_manifest={"vocabulary": vocab.to_dict()},
    )
    ds3 = UVMNativeSegmentationDataset(
        UVMNativeDatasetConfig(
            root=d3,
            dataset_name="d3",
            preprocessing=_make_preproc(),
            task_type="semantic_segmentation",
        )
    )
    with pytest.raises(UVMDataValidationError):
        _ = ds3[0]


def test_native_segmentation_rejects_traversal_and_symlink_escape(tmp_path: Path) -> None:
    vocab = ClassVocabulary(classes=("bg", "fg"))
    ds_root = tmp_path / "ds"
    _write_rgb_png(ds_root / "images" / "0.png", (8, 8))
    outside_mask = tmp_path / "outside.png"
    _write_mask_png(outside_mask, torch.zeros((8, 8), dtype=torch.uint8))

    # Path traversal
    _write_native_bundle(
        ds_root,
        task_type="semantic_segmentation",
        records=[{"image": "images/0.png", "mask": "../outside.png"}],
        extra_manifest={"vocabulary": vocab.to_dict()},
    )
    with pytest.raises(UVMDataValidationError):
        UVMNativeSegmentationDataset(
            UVMNativeDatasetConfig(
                root=ds_root,
                dataset_name="trav",
                preprocessing=_make_preproc(),
                task_type="semantic_segmentation",
            )
        )

    # Symlink escape
    (ds_root / "masks").mkdir(parents=True, exist_ok=True)
    link_mask = ds_root / "masks" / "escape.png"
    try:
        os.symlink(outside_mask, link_mask)
    except OSError as exc:
        pytest.skip(f"Symlink creation unavailable on this host: {exc}")

    _write_native_bundle(
        ds_root,
        task_type="semantic_segmentation",
        records=[{"image": "images/0.png", "mask": "masks/escape.png"}],
        extra_manifest={"vocabulary": vocab.to_dict()},
    )
    with pytest.raises(UVMDataValidationError):
        UVMNativeSegmentationDataset(
            UVMNativeDatasetConfig(
                root=ds_root,
                dataset_name="sym",
                preprocessing=_make_preproc(),
                task_type="semantic_segmentation",
            )
        )


def test_native_segmentation_exif_mask_alignment(tmp_path: Path) -> None:
    vocab = ClassVocabulary(classes=("bg", "fg"))
    # Create raw 4x6 image (H=4, W=6) with EXIF orientation 6 (90 deg CW -> display H=6, W=4).
    img_path = tmp_path / "images" / "0.jpg"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    raw_img = Image.new("RGB", (6, 4), color=(0, 0, 0))
    raw_img.putpixel((0, 0), (255, 0, 0))
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 CW (270 CCW)
    raw_img.save(img_path, format="JPEG", exif=exif.tobytes())

    # Raw mask matches raw image (H=4, W=6) with top-left pixel = 1
    raw_mask = torch.zeros((4, 6), dtype=torch.uint8)
    raw_mask[0, 0] = 1
    _write_mask_png(tmp_path / "masks" / "0.png", raw_mask)

    _write_native_bundle(
        tmp_path,
        task_type="semantic_segmentation",
        records=[{"image": "images/0.jpg", "mask": "masks/0.png"}],
        extra_manifest={"vocabulary": vocab.to_dict()},
    )
    ds = UVMNativeSegmentationDataset(
        UVMNativeDatasetConfig(
            root=tmp_path,
            dataset_name="exif_seg",
            preprocessing=_make_preproc(
                apply_exif_transpose=True, exif_annotation_space="raw_pixels"
            ),
            task_type="semantic_segmentation",
        )
    )
    sample = ds[0]
    assert sample.image.spatial_size == (6, 4)
    assert sample.mask.spatial_size == (6, 4)
    # After 90 deg CW rotation, raw (y=0, x=0) maps to display (y=0, x=3)
    assert int(sample.mask.tensor[0, 3].item()) == 1
    assert int(sample.mask.tensor[0, 0].item()) == 0


def test_segmentation_augmentations_preserve_nearest_neighbor_labels(tmp_path: Path) -> None:
    vocab = ClassVocabulary(classes=("bg", "a", "b"))
    _write_rgb_png(tmp_path / "images" / "0.png", (12, 16), (120, 140, 160))
    mask_t = torch.zeros((12, 16), dtype=torch.uint8)
    mask_t[2:6, 2:6] = 1
    mask_t[6:10, 8:14] = 2
    mask_t[0, 0] = 255
    _write_mask_png(tmp_path / "masks" / "0.png", mask_t)
    _write_native_bundle(
        tmp_path,
        task_type="semantic_segmentation",
        records=[{"image": "images/0.png", "mask": "masks/0.png"}],
        extra_manifest={"vocabulary": vocab.to_dict()},
    )
    ds = UVMNativeSegmentationDataset(
        UVMNativeDatasetConfig(
            root=tmp_path,
            dataset_name="aug_seg",
            preprocessing=_make_preproc(),
            task_type="semantic_segmentation",
        )
    )
    sample = ds[0]
    pipeline = VisionAugmentationPipeline(
        [
            RandomHorizontalFlip(p=1.0),
            RandomVerticalFlip(p=1.0),
            RandomRotate90(p=1.0, k_choices=(1,)),
            Resize(target_size=(20, 24), interpolation="bilinear"),
            RandomResizedCrop(target_size=(16, 16), scale=(0.6, 0.9), interpolation="bilinear"),
            RandomBrightness(brightness=0.1, p=1.0),
        ]
    )
    gen = create_sample_generator(42, epoch=0, sample_id="s0")
    aug = pipeline.apply(sample, gen)
    assert isinstance(aug, AdaptedSegmentationSample)
    assert aug.image.spatial_size == (16, 16)
    assert aug.mask.spatial_size == (16, 16)
    unique_vals = set(aug.mask.tensor.unique().tolist())
    assert unique_vals.issubset({0, 1, 2, 255})


# ---------------------------------------------------------------------------
# Regression Native Dataset + Collation + Augmentations
# ---------------------------------------------------------------------------


def test_native_regression_dataset_null_masking_collate_and_augs(tmp_path: Path) -> None:
    _write_rgb_png(tmp_path / "images" / "0.png", (8, 8))
    _write_rgb_png(tmp_path / "images" / "1.png", (8, 8))
    _write_native_bundle(
        tmp_path,
        task_type="regression",
        records=[
            {
                "image": "images/0.png",
                "targets": [42.5, 3.1],
                "valid_mask": [True, True],
                "image_id": "r0",
            },
            {
                "image": "images/1.png",
                "targets": [38.0, None],
                "valid_mask": [True, False],
                "image_id": "r1",
            },
        ],
        extra_manifest={
            "target_names": ["inner_diameter_mm", "wall_thickness_mm"],
            "units": {"inner_diameter_mm": "mm", "wall_thickness_mm": "mm"},
        },
    )
    ds = UVMNativeRegressionDataset(
        UVMNativeDatasetConfig(
            root=tmp_path,
            dataset_name="reg_ds",
            preprocessing=_make_preproc(),
            task_type="regression",
        )
    )
    assert ds.target_names == ("inner_diameter_mm", "wall_thickness_mm")
    assert ds.units == {"inner_diameter_mm": "mm", "wall_thickness_mm": "mm"}
    assert ds.vocabulary is None

    s1 = ds[1]
    assert isinstance(s1, AdaptedRegressionSample)
    assert torch.allclose(s1.targets, torch.tensor([38.0, 0.0], dtype=torch.float32))
    assert s1.valid_mask is not None
    assert s1.valid_mask.tolist() == [True, False]

    aug_sample = Resize(target_size=(10, 10)).apply(
        s1, create_sample_generator(1, epoch=0, sample_id="r1")
    )
    assert isinstance(aug_sample, AdaptedRegressionSample)
    assert torch.equal(aug_sample.targets, s1.targets)

    batch = make_regression_collate_fn()([ds[0], ds[1]])
    assert isinstance(batch, CollatedRegressionBatch)
    assert batch.targets.shape == (2, 2)
    assert batch.targets.dtype == torch.float32
    assert batch.valid_target_mask.dtype == torch.bool
    assert batch.valid_target_mask[1].tolist() == [True, False]


def test_native_regression_rejects_invalid_targets_and_masks(tmp_path: Path) -> None:
    _write_rgb_png(tmp_path / "images" / "0.png", (8, 8))

    # null without valid_mask
    d1 = tmp_path / "null_nomask"
    _write_rgb_png(d1 / "images" / "0.png", (8, 8))
    _write_native_bundle(
        d1,
        task_type="regression",
        records=[{"image": "images/0.png", "targets": [1.0, None]}],
        extra_manifest={"target_names": ["a", "b"]},
    )
    with pytest.raises(UVMDataValidationError):
        UVMNativeRegressionDataset(
            UVMNativeDatasetConfig(
                root=d1, dataset_name="d1", preprocessing=_make_preproc(), task_type="regression"
            )
        )

    # boolean target
    d2 = tmp_path / "bool_target"
    _write_rgb_png(d2 / "images" / "0.png", (8, 8))
    _write_native_bundle(
        d2,
        task_type="regression",
        records=[{"image": "images/0.png", "targets": [True, 1.0]}],
        extra_manifest={"target_names": ["a", "b"]},
    )
    with pytest.raises(UVMDataValidationError):
        UVMNativeRegressionDataset(
            UVMNativeDatasetConfig(
                root=d2, dataset_name="d2", preprocessing=_make_preproc(), task_type="regression"
            )
        )


# ---------------------------------------------------------------------------
# Counting Native Dataset + Collation + Augmentations
# ---------------------------------------------------------------------------


def test_native_counting_dataset_collate_and_rejects_invalid(tmp_path: Path) -> None:
    d_ok = tmp_path / "ok"
    _write_rgb_png(d_ok / "images" / "0.png", (8, 8))
    _write_rgb_png(d_ok / "images" / "1.png", (8, 8))
    _write_native_bundle(
        d_ok,
        task_type="counting",
        records=[
            {"image": "images/0.png", "count": 0, "image_id": "c0"},
            {"image": "images/1.png", "count": 7, "image_id": "c1"},
        ],
        extra_manifest={"unit": "pipes"},
    )
    ds = UVMNativeCountingDataset(
        UVMNativeDatasetConfig(
            root=d_ok, dataset_name="cnt", preprocessing=_make_preproc(), task_type="counting"
        )
    )
    assert ds.unit == "pipes"
    assert ds.vocabulary is None
    assert ds[0].count == 0.0
    assert ds[1].count == 7.0

    aug_c = RandomHorizontalFlip(p=1.0).apply(
        ds[1], create_sample_generator(2, epoch=0, sample_id="c1")
    )
    assert isinstance(aug_c, AdaptedCountingSample)
    assert aug_c.count == 7.0

    batch = make_counting_collate_fn()([ds[0], ds[1]])
    assert isinstance(batch, CollatedCountingBatch)
    assert batch.counts.shape == (2,)
    assert batch.counts.dtype == torch.float32
    assert batch.counts.tolist() == [0.0, 7.0]

    # Negative count rejected
    d_neg = tmp_path / "neg"
    _write_rgb_png(d_neg / "images" / "0.png", (8, 8))
    _write_native_bundle(
        d_neg,
        task_type="counting",
        records=[{"image": "images/0.png", "count": -1}],
    )
    with pytest.raises(UVMDataValidationError):
        UVMNativeCountingDataset(
            UVMNativeDatasetConfig(
                root=d_neg, dataset_name="neg", preprocessing=_make_preproc(), task_type="counting"
            )
        )

    # Boolean count rejected
    d_bool = tmp_path / "bool"
    _write_rgb_png(d_bool / "images" / "0.png", (8, 8))
    _write_native_bundle(
        d_bool,
        task_type="counting",
        records=[{"image": "images/0.png", "count": True}],
    )
    with pytest.raises(UVMDataValidationError):
        UVMNativeCountingDataset(
            UVMNativeDatasetConfig(
                root=d_bool,
                dataset_name="bool",
                preprocessing=_make_preproc(),
                task_type="counting",
            )
        )

    # Empty sequence rejected by collate functions
    with pytest.raises(UVMDataValidationError):
        collate_segmentation_samples([])
    with pytest.raises(UVMDataValidationError):
        collate_regression_samples([])
    with pytest.raises(UVMDataValidationError):
        collate_counting_samples([])
    with pytest.raises(UVMConfigError):
        collate_counting_samples([ds[0].image])  # type: ignore[list-item]
    with pytest.raises(UVMShapeError):
        # Mismatched target counts
        r_a = AdaptedRegressionSample(image=ds[0].image, targets=torch.tensor([1.0]))
        r_b = AdaptedRegressionSample(image=ds[1].image, targets=torch.tensor([1.0, 2.0]))
        collate_regression_samples([r_a, r_b])


def test_segmentation_mask_hashing_m1(tmp_path: Path) -> None:
    vocab = ClassVocabulary(classes=("bg", "fg"))
    m0 = torch.zeros((8, 8), dtype=torch.uint8)
    m0[1:3, 1:3] = 1
    m1 = torch.zeros((8, 8), dtype=torch.uint8)
    m1[2:5, 2:5] = 1

    # 1. Identical datasets -> identical hashes
    for name in ("ds_a", "ds_b"):
        root = tmp_path / name
        _write_rgb_png(root / "images" / "0.png", (8, 8))
        _write_rgb_png(root / "images" / "1.png", (8, 8))
        _write_mask_png(root / "masks" / "0.png", m0)
        _write_mask_png(root / "masks" / "1.png", m1)
        _write_native_bundle(
            root,
            task_type="semantic_segmentation",
            records=[
                {"image": "images/0.png", "mask": "masks/0.png", "image_id": "s0"},
                {"image": "images/1.png", "mask": "masks/1.png", "image_id": "s1"},
            ],
            extra_manifest={"vocabulary": vocab.to_dict()},
        )
    ds_a = UVMNativeSegmentationDataset(
        UVMNativeDatasetConfig(
            root=tmp_path / "ds_a",
            dataset_name="seg_hash",
            preprocessing=_make_preproc(),
            hash_mode="sha256",
            task_type="semantic_segmentation",
        )
    )
    ds_b = UVMNativeSegmentationDataset(
        UVMNativeDatasetConfig(
            root=tmp_path / "ds_b",
            dataset_name="seg_hash",
            preprocessing=_make_preproc(),
            hash_mode="sha256",
            task_type="semantic_segmentation",
        )
    )
    assert ds_a.content_hash == ds_b.content_hash
    h_ord_a = compute_vision_order_independent_content_hash(ds_a)
    assert h_ord_a == compute_vision_order_independent_content_hash(ds_b)

    # 2. Reordered JSONL entries -> identical order-independent hash
    root_reord = tmp_path / "ds_reord"
    _write_rgb_png(root_reord / "images" / "0.png", (8, 8))
    _write_rgb_png(root_reord / "images" / "1.png", (8, 8))
    _write_mask_png(root_reord / "masks" / "0.png", m0)
    _write_mask_png(root_reord / "masks" / "1.png", m1)
    _write_native_bundle(
        root_reord,
        task_type="semantic_segmentation",
        records=[
            {"image": "images/1.png", "mask": "masks/1.png", "image_id": "s1"},
            {"image": "images/0.png", "mask": "masks/0.png", "image_id": "s0"},
        ],
        extra_manifest={"vocabulary": vocab.to_dict()},
    )
    ds_reord = UVMNativeSegmentationDataset(
        UVMNativeDatasetConfig(
            root=root_reord,
            dataset_name="seg_hash",
            preprocessing=_make_preproc(),
            hash_mode="sha256",
            task_type="semantic_segmentation",
        )
    )
    assert compute_vision_order_independent_content_hash(ds_reord) == h_ord_a

    # 3. Changing only mask PNG bytes (without changing JSONL) alters hashes
    m0_mod = m0.clone()
    m0_mod[0, 0] = 1
    _write_mask_png(tmp_path / "ds_b" / "masks" / "0.png", m0_mod)
    ds_b_mod = UVMNativeSegmentationDataset(
        UVMNativeDatasetConfig(
            root=tmp_path / "ds_b",
            dataset_name="seg_hash",
            preprocessing=_make_preproc(),
            hash_mode="sha256",
            task_type="semantic_segmentation",
        )
    )
    assert ds_b_mod.content_hash != ds_a.content_hash
    assert compute_vision_order_independent_content_hash(ds_b_mod) != h_ord_a

    # 4. Changing mask path with identical pixels alters hashes
    root_path = tmp_path / "ds_path"
    _write_rgb_png(root_path / "images" / "0.png", (8, 8))
    _write_rgb_png(root_path / "images" / "1.png", (8, 8))
    _write_mask_png(root_path / "masks" / "0_alt.png", m0)
    _write_mask_png(root_path / "masks" / "1.png", m1)
    _write_native_bundle(
        root_path,
        task_type="semantic_segmentation",
        records=[
            {"image": "images/0.png", "mask": "masks/0_alt.png", "image_id": "s0"},
            {"image": "images/1.png", "mask": "masks/1.png", "image_id": "s1"},
        ],
        extra_manifest={"vocabulary": vocab.to_dict()},
    )
    ds_path = UVMNativeSegmentationDataset(
        UVMNativeDatasetConfig(
            root=root_path,
            dataset_name="seg_hash",
            preprocessing=_make_preproc(),
            hash_mode="sha256",
            task_type="semantic_segmentation",
        )
    )
    assert ds_path.content_hash != ds_a.content_hash
    assert compute_vision_order_independent_content_hash(ds_path) != h_ord_a

    # 5. Existing classification hashing remains deterministic
    cls_root = tmp_path / "cls_ok"
    _write_rgb_png(cls_root / "images" / "0.png", (8, 8))
    _write_native_bundle(
        cls_root,
        task_type="classification",
        records=[{"image": "images/0.png", "label": 0, "image_id": "c0"}],
        extra_manifest={"vocabulary": vocab.to_dict()},
    )
    cls_ds1 = UVMNativeClassificationDataset(
        UVMNativeDatasetConfig(
            root=cls_root,
            dataset_name="cls_hash",
            preprocessing=_make_preproc(),
            hash_mode="sha256",
            task_type="classification",
        )
    )
    cls_ds2 = UVMNativeClassificationDataset(
        UVMNativeDatasetConfig(
            root=cls_root,
            dataset_name="cls_hash",
            preprocessing=_make_preproc(),
            hash_mode="sha256",
            task_type="classification",
        )
    )
    assert cls_ds1.content_hash == cls_ds2.content_hash
    assert compute_vision_order_independent_content_hash(
        cls_ds1
    ) == compute_vision_order_independent_content_hash(cls_ds2)


def test_segmentation_header_validation_l1(tmp_path: Path) -> None:
    vocab = ClassVocabulary(classes=("bg", "fg"))

    # Missing mask deleted after init
    d_miss = tmp_path / "miss"
    _write_rgb_png(d_miss / "images" / "0.png", (8, 8))
    _write_mask_png(d_miss / "masks" / "0.png", torch.zeros((8, 8), dtype=torch.uint8))
    _write_native_bundle(
        d_miss,
        task_type="semantic_segmentation",
        records=[{"image": "images/0.png", "mask": "masks/0.png"}],
        extra_manifest={"vocabulary": vocab.to_dict()},
    )
    ds_miss = UVMNativeSegmentationDataset(
        UVMNativeDatasetConfig(
            root=d_miss,
            dataset_name="miss",
            preprocessing=_make_preproc(),
            task_type="semantic_segmentation",
        )
    )
    ds_miss.validate(level="header")
    (d_miss / "masks" / "0.png").unlink()
    with pytest.raises(UVMDataValidationError):
        ds_miss.validate(level="header")

    # Non-PNG mask rejected at header level
    d_jpg = tmp_path / "jpg_mask"
    _write_rgb_png(d_jpg / "images" / "0.png", (8, 8))
    (d_jpg / "masks").mkdir(parents=True, exist_ok=True)
    Image.new("L", (8, 8), color=0).save(d_jpg / "masks" / "0.png", format="JPEG")
    _write_native_bundle(
        d_jpg,
        task_type="semantic_segmentation",
        records=[{"image": "images/0.png", "mask": "masks/0.png"}],
        extra_manifest={"vocabulary": vocab.to_dict()},
    )
    ds_jpg = UVMNativeSegmentationDataset(
        UVMNativeDatasetConfig(
            root=d_jpg,
            dataset_name="jpg",
            preprocessing=_make_preproc(),
            task_type="semantic_segmentation",
        )
    )
    with pytest.raises(UVMDataValidationError, match="PNG"):
        ds_jpg.validate(level="header")

    # Dimension-mismatched mask rejected at header level
    d_dim = tmp_path / "dim_mask"
    _write_rgb_png(d_dim / "images" / "0.png", (8, 8))
    _write_mask_png(d_dim / "masks" / "0.png", torch.zeros((6, 8), dtype=torch.uint8))
    _write_native_bundle(
        d_dim,
        task_type="semantic_segmentation",
        records=[{"image": "images/0.png", "mask": "masks/0.png"}],
        extra_manifest={"vocabulary": vocab.to_dict()},
    )
    ds_dim = UVMNativeSegmentationDataset(
        UVMNativeDatasetConfig(
            root=d_dim,
            dataset_name="dim",
            preprocessing=_make_preproc(),
            task_type="semantic_segmentation",
        )
    )
    with pytest.raises(UVMDataValidationError, match="mismatches"):
        ds_dim.validate(level="header")


def test_regression_units_and_all_invalid_mask_l2(tmp_path: Path) -> None:
    # Config rejects unknown units key
    with pytest.raises(UVMConfigError, match="unknown target names"):
        UVMNativeDatasetConfig(
            root=tmp_path,
            dataset_name="bad_cfg_units",
            preprocessing=_make_preproc(),
            task_type="regression",
            target_names=("a", "b"),
            units={"a": "mm", "unknown": "mm"},
        )

    # Manifest rejects unknown units key
    d_bad = tmp_path / "bad_manifest_units"
    _write_rgb_png(d_bad / "images" / "0.png", (8, 8))
    _write_native_bundle(
        d_bad,
        task_type="regression",
        records=[{"image": "images/0.png", "targets": [1.0, 2.0]}],
        extra_manifest={"target_names": ["a", "b"], "units": {"c": "mm"}},
    )
    with pytest.raises(UVMDataValidationError, match="unknown target names"):
        UVMNativeRegressionDataset(
            UVMNativeDatasetConfig(
                root=d_bad,
                dataset_name="bad_u",
                preprocessing=_make_preproc(),
                task_type="regression",
            )
        )

    # All-invalid regression target mask [False, False]
    d_all_inv = tmp_path / "all_invalid"
    _write_rgb_png(d_all_inv / "images" / "0.png", (8, 8))
    _write_native_bundle(
        d_all_inv,
        task_type="regression",
        records=[{"image": "images/0.png", "targets": [None, None], "valid_mask": [False, False]}],
        extra_manifest={"target_names": ["a", "b"], "units": {"a": "mm"}},
    )
    ds_inv = UVMNativeRegressionDataset(
        UVMNativeDatasetConfig(
            root=d_all_inv,
            dataset_name="all_inv",
            preprocessing=_make_preproc(),
            task_type="regression",
        )
    )
    batch = make_regression_collate_fn()([ds_inv[0]])
    assert batch.valid_target_mask.tolist() == [[False, False]]
    assert batch.targets.tolist() == [[0.0, 0.0]]


def test_explicit_ignore_index_configuration_l3(tmp_path: Path) -> None:
    vocab = ClassVocabulary(classes=("bg", "fg"))
    _write_rgb_png(tmp_path / "images" / "0.png", (8, 8))
    m = torch.zeros((8, 8), dtype=torch.uint8)
    m[0, 0] = 100
    _write_mask_png(tmp_path / "masks" / "0.png", m)
    _write_native_bundle(
        tmp_path,
        task_type="semantic_segmentation",
        records=[{"image": "images/0.png", "mask": "masks/0.png"}],
        extra_manifest={"ignore_index": 100, "vocabulary": vocab.to_dict()},
    )

    # 1. Default ignore_index=None adopts manifest 100
    ds_default = UVMNativeSegmentationDataset(
        UVMNativeDatasetConfig(
            root=tmp_path,
            dataset_name="ign_def",
            preprocessing=_make_preproc(),
            task_type="semantic_segmentation",
        )
    )
    assert ds_default.ignore_index == 100

    # 2. Explicit ignore_index=255 conflicts with manifest 100
    with pytest.raises(UVMConfigError, match="ignore_index=255 conflicts"):
        UVMNativeSegmentationDataset(
            UVMNativeDatasetConfig(
                root=tmp_path,
                dataset_name="ign_255",
                preprocessing=_make_preproc(),
                task_type="semantic_segmentation",
                ignore_index=255,
            )
        )

    # 3. Explicit ignore_index=100 matches manifest 100
    ds_match = UVMNativeSegmentationDataset(
        UVMNativeDatasetConfig(
            root=tmp_path,
            dataset_name="ign_100",
            preprocessing=_make_preproc(),
            task_type="semantic_segmentation",
            ignore_index=100,
        )
    )
    assert ds_match.ignore_index == 100


def test_all_exif_orientations_palette_mask_and_letterbox(tmp_path: Path) -> None:
    # 1. All EXIF orientations 1..8 match PIL ImageOps.exif_transpose
    raw_mask = torch.arange(24, dtype=torch.uint8).reshape(4, 6)
    pil_raw = Image.fromarray(raw_mask.numpy(), mode="L")
    for orientation in range(1, 9):
        exif = Image.Exif()
        exif[274] = orientation
        pil_with_exif = pil_raw.copy()
        pil_with_exif.info["exif"] = exif.tobytes()
        expected = torch.from_numpy(
            __import__("numpy").array(ImageOps.exif_transpose(pil_with_exif))
        ).to(torch.int64)
        actual = transform_mask_for_exif(raw_mask.to(torch.int64), orientation=orientation)
        assert torch.equal(actual, expected), f"EXIF orientation {orientation} mismatch"

    # 2. Palette ('P') PNG mask + letterbox resizing
    vocab = ClassVocabulary(classes=("bg", "fg"))
    _write_rgb_png(tmp_path / "images" / "0.png", (6, 12))
    p_img = Image.new("P", (12, 6), color=0)
    p_img.putpalette([0, 0, 0, 255, 0, 0] + [0] * (254 * 3))
    p_img.putpixel((2, 2), 1)
    (tmp_path / "masks").mkdir(parents=True, exist_ok=True)
    p_img.save(tmp_path / "masks" / "0.png", format="PNG")
    _write_native_bundle(
        tmp_path,
        task_type="semantic_segmentation",
        records=[{"image": "images/0.png", "mask": "masks/0.png"}],
        extra_manifest={"vocabulary": vocab.to_dict(), "ignore_index": 255},
    )
    preproc_lb = VisionImagePreprocessingConfig(
        input_spec=VisionInputSpec(
            num_channels=3,
            channel_semantics=ChannelSemantics.RGB,
            range_policy=PixelRangePolicy.FLOAT_0_1,
            layout=ImageLayout.NCHW,
        ),
        resize_mode="letterbox",
        target_size=(16, 16),
        letterbox_alignment="center",
    )
    ds_lb = UVMNativeSegmentationDataset(
        UVMNativeDatasetConfig(
            root=tmp_path,
            dataset_name="palette_lb",
            preprocessing=preproc_lb,
            task_type="semantic_segmentation",
        )
    )
    sample = ds_lb[0]
    assert sample.image.spatial_size == (16, 16)
    assert sample.mask.spatial_size == (16, 16)
    # 6x12 letterboxed to 16x16 -> scaled 8x16 centered vertically at rows [4:12]
    assert torch.all(sample.mask.tensor[:4, :] == 255)
    assert torch.all(sample.mask.tensor[12:, :] == 255)
    assert bool((sample.mask.tensor[4:12, :] == 1).any().item())
