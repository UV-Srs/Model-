"""Unit tests for COCO JSON object-detection dataset adapter."""

from __future__ import annotations

import dataclasses
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.schema import ClassVocabulary
from uvm.core.specs import DatasetReference
from uvm.data.vision import (
    COCODatasetConfig,
    COCODetectionDataset,
    VisionImagePreprocessingConfig,
    extract_detection_flags,
)
from uvm.vision import (
    ChannelSemantics,
    DetectionDatasetAdapterProtocol,
    ImageLayout,
    PixelRangePolicy,
    VisionInputSpec,
)


def _rgb_spec() -> VisionInputSpec:
    return VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )


def _save_png(
    path: Path,
    *,
    size_hw: tuple[int, int],
    rgb: tuple[int, int, int],
    exif_orientation: int | None = None,
) -> None:
    h, w = size_hw
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, :] = np.array(rgb, dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(arr, mode="RGB")
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[274] = exif_orientation
        img.save(path, format="PNG", exif=exif.tobytes())
    else:
        img.save(path, format="PNG")


def _write_coco_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.unit
def test_coco_detection_noncontiguous_category_ids_flags_and_negative_images(
    tmp_path: Path,
) -> None:
    root = tmp_path / "coco_ds"
    _save_png(root / "images/a.png", size_hw=(40, 60), rgb=(20, 40, 60))
    _save_png(root / "images/b_neg.png", size_hw=(32, 32), rgb=(60, 40, 20))

    ann_path = root / "annotations/instances_train.json"
    _write_coco_json(
        ann_path,
        {
            "images": [
                {"id": 100, "file_name": "a.png", "width": 60, "height": 40},
                {"id": 101, "file_name": "b_neg.png", "width": 32, "height": 32},
            ],
            "categories": [
                {"id": 10, "name": "helmet"},
                {"id": 3, "name": "vest"},
                {"id": 7, "name": "boots"},
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 100,
                    "category_id": 10,
                    "bbox": [4.0, 5.0, 20.0, 10.0],
                    "iscrowd": 0,
                },
                {
                    "id": 2,
                    "image_id": 100,
                    "category_id": 3,
                    "bbox": [10.0, 12.0, 8.0, 6.0],
                    "iscrowd": True,
                    "ignore": 1,
                },
                {
                    "id": 3,
                    "image_id": 100,
                    "category_id": 7,
                    "bbox": [30.0, 20.0, 10.0, 10.0],
                    "iscrowd": 0,
                    "ignore": 1,
                },
            ],
        },
    )

    cfg = COCODatasetConfig(
        root=root,
        dataset_name="coco_ppe",
        split="train",
        images_dir="images",
        allow_ignored_as_difficult=True,
        preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
    )
    ds = COCODetectionDataset(cfg)
    assert isinstance(ds, DetectionDatasetAdapterProtocol)
    assert ds.vocabulary.classes == ("vest", "boots", "helmet")
    assert ds.vocabulary.metadata["coco_category_ids"] == (3, 7, 10)
    assert ds.category_id_to_index == {3: 0, 7: 1, 10: 2}
    assert ds.index_to_category_id == {0: 3, 1: 7, 2: 10}
    assert len(ds) == 2

    s0 = ds[0]
    assert s0.image.tensor.shape == (3, 40, 60)
    expected_boxes = torch.tensor(
        [
            [4.0, 5.0, 24.0, 15.0],
            [10.0, 12.0, 18.0, 18.0],
            [30.0, 20.0, 40.0, 30.0],
        ],
        dtype=torch.float32,
    )
    assert torch.allclose(s0.annotation.boxes.boxes, expected_boxes)
    assert torch.equal(s0.annotation.labels, torch.tensor([2, 0, 1], dtype=torch.long))
    is_diff, is_crowd = extract_detection_flags(s0.annotation)
    # Row 0: normal; Row 1: iscrowd overrides ignore (mutual exclusion); Row 2: ignore->diff.
    assert torch.equal(is_diff, torch.tensor([False, False, True]))
    assert torch.equal(is_crowd, torch.tensor([False, True, False]))

    s1 = ds[1]
    assert s1.image.tensor.shape == (3, 32, 32)
    assert s1.annotation.boxes.boxes.shape == (0, 4)
    assert s1.annotation.labels.shape == (0,)
    assert isinstance(ds.to_dataset_reference(), DatasetReference)
    ds.validate(level="decode")

    # Explicit matching vocabulary accepted; mismatched vocabulary rejected loudly.
    ds_explicit = COCODetectionDataset(
        COCODatasetConfig(
            root=root,
            dataset_name="coco_ppe",
            split="train",
            images_dir="images",
            allow_ignored_as_difficult=True,
            vocabulary=ClassVocabulary(("vest", "boots", "helmet")),
            preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
        )
    )
    assert ds_explicit.vocabulary.classes == ds.vocabulary.classes

    # Reordered bijective explicit vocabulary remaps labels deterministically.
    ds_reordered = COCODetectionDataset(
        COCODatasetConfig(
            root=root,
            dataset_name="coco_ppe",
            split="train",
            images_dir="images",
            allow_ignored_as_difficult=True,
            vocabulary=ClassVocabulary(("helmet", "vest", "boots")),
            preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
        )
    )
    assert ds_reordered.category_id_to_index == {10: 0, 3: 1, 7: 2}
    assert torch.equal(
        ds_reordered[0].annotation.labels, torch.tensor([0, 1, 2], dtype=torch.long)
    )

    # Non-bijective explicit vocabulary rejected loudly.
    with pytest.raises(UVMConfigError, match="bijectively"):
        COCODetectionDataset(
            COCODatasetConfig(
                root=root,
                dataset_name="coco_ppe",
                split="train",
                images_dir="images",
                allow_ignored_as_difficult=True,
                vocabulary=ClassVocabulary(("helmet", "vest", "gloves")),
                preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
            )
        )


@pytest.mark.unit
@pytest.mark.parametrize("bad_flag", ["1", "true", 1.0, 0.0, None, 2, -1])
def test_coco_strict_binary_flags_reject_invalid_values(tmp_path: Path, bad_flag: Any) -> None:
    for field_name in ("iscrowd", "ignore"):
        root = tmp_path / f"bad_{field_name}"
        _save_png(root / "a.png", size_hw=(32, 32), rgb=(10, 20, 30))
        ann: dict[str, Any] = {
            "id": 1,
            "image_id": 1,
            "category_id": 1,
            "bbox": [1.0, 2.0, 10.0, 10.0],
        }
        ann[field_name] = bad_flag
        _write_coco_json(
            root / "annotations/instances_train.json",
            {
                "images": [{"id": 1, "file_name": "a.png", "width": 32, "height": 32}],
                "categories": [{"id": 1, "name": "box"}],
                "annotations": [ann],
            },
        )
        with pytest.raises(UVMDataValidationError, match=field_name):
            COCODetectionDataset(
                COCODatasetConfig(
                    root=root,
                    dataset_name="bad_flags",
                    split="train",
                    allow_ignored_as_difficult=True,
                    preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
                )
            )


@pytest.mark.unit
def test_coco_validation_errors_policy_guards_and_exif_pickle(tmp_path: Path) -> None:
    # allow_crowd=False and allow_ignored_as_difficult=False reject crowd/ignore flags.
    policy_root = tmp_path / "coco_policies"
    _save_png(policy_root / "a.png", size_hw=(32, 32), rgb=(1, 2, 3))
    _write_coco_json(
        policy_root / "annotations/crowd.json",
        {
            "images": [{"id": 1, "file_name": "a.png", "width": 32, "height": 32}],
            "categories": [{"id": 1, "name": "box"}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 5, 5], "iscrowd": 1}
            ],
        },
    )
    with pytest.raises(UVMDataValidationError, match="allow_crowd=False"):
        COCODetectionDataset(
            COCODatasetConfig(
                root=policy_root,
                dataset_name="no_crowd",
                annotation_file="annotations/crowd.json",
                allow_crowd=False,
                preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
            )
        )

    _write_coco_json(
        policy_root / "annotations/ignore.json",
        {
            "images": [{"id": 1, "file_name": "a.png", "width": 32, "height": 32}],
            "categories": [{"id": 1, "name": "box"}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 1, 5, 5], "ignore": 1}
            ],
        },
    )
    with pytest.raises(UVMDataValidationError, match="allow_ignored_as_difficult=False"):
        COCODetectionDataset(
            COCODatasetConfig(
                root=policy_root,
                dataset_name="no_ignore",
                annotation_file="annotations/ignore.json",
                allow_ignored_as_difficult=False,
                preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
            )
        )

    # Orphan image_id and invalid bbox rejected loudly.
    _write_coco_json(
        policy_root / "annotations/orphan.json",
        {
            "images": [{"id": 1, "file_name": "a.png", "width": 32, "height": 32}],
            "categories": [{"id": 1, "name": "box"}],
            "annotations": [{"id": 1, "image_id": 999, "category_id": 1, "bbox": [1, 1, 5, 5]}],
        },
    )
    with pytest.raises(UVMDataValidationError, match="unknown image_id"):
        COCODetectionDataset(
            COCODatasetConfig(
                root=policy_root,
                dataset_name="orphan",
                annotation_file="annotations/orphan.json",
                preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
            )
        )

    # EXIF orientation=6 transforms raw XYWH -> rotated XYXY, and display_oriented preserves.
    exif_root = tmp_path / "coco_exif"
    _save_png(
        exif_root / "rot.png",
        size_hw=(20, 40),
        rgb=(30, 60, 90),
        exif_orientation=6,
    )
    _write_coco_json(
        exif_root / "annotations/instances_train.json",
        {
            "images": [{"id": 1, "file_name": "rot.png", "width": 40, "height": 20}],
            "categories": [{"id": 5, "name": "box"}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 5, "bbox": [10.0, 0.0, 20.0, 10.0]}
            ],
        },
    )
    ds_raw = COCODetectionDataset(
        COCODatasetConfig(
            root=exif_root,
            dataset_name="coco_exif_raw",
            preprocessing=VisionImagePreprocessingConfig(
                input_spec=_rgb_spec(),
                exif_annotation_space="raw_pixels",
            ),
        )
    )
    s_raw = ds_raw[0]
    assert s_raw.image.tensor.shape == (3, 40, 20)
    assert torch.allclose(
        s_raw.annotation.boxes.boxes,
        torch.tensor([[10.0, 10.0, 20.0, 30.0]], dtype=torch.float32),
    )

    vocab = ClassVocabulary(("box",))
    cfg = COCODatasetConfig(
        root=exif_root,
        dataset_name="coco_pickle",
        vocabulary=vocab,
        preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
    )
    restored = pickle.loads(pickle.dumps(cfg))
    assert restored == cfg
    assert restored.vocabulary == vocab
    with pytest.raises(dataclasses.FrozenInstanceError):
        restored.vocabulary = ClassVocabulary(("other",))  # type: ignore[misc]
