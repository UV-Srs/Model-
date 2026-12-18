"""Unit and round-trip tests for UVM Trainer v0.1 Stage T2 (Vision dataset conversion)."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.schema import ClassVocabulary
from uvm.data.vision import (
    FORMAT_CAPABILITIES,
    COCODatasetConfig,
    COCODetectionDataset,
    UVMNativeClassificationDataset,
    UVMNativeDatasetConfig,
    UVMNativeDetectionDataset,
    VisionImagePreprocessingConfig,
    VOCDatasetConfig,
    VOCDetectionDataset,
    YOLOClassificationDataset,
    YOLODatasetConfig,
    YOLODetectionDataset,
    convert_vision_dataset,
    sha256_file,
)
from uvm.vision import (
    ChannelSemantics,
    ImageLayout,
    PixelRangePolicy,
    VisionInputSpec,
)


def _input_spec() -> VisionInputSpec:
    return VisionInputSpec(
        num_channels=3,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )


def _preproc() -> VisionImagePreprocessingConfig:
    return VisionImagePreprocessingConfig(input_spec=_input_spec())


def _write_png(path: Path, size_hw: tuple[int, int], rgb: tuple[int, int, int]) -> None:
    arr = np.zeros((*size_hw, 3), dtype=np.uint8)
    arr[:, :, :] = np.array(rgb, dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def _make_native_cls(root: Path) -> UVMNativeClassificationDataset:
    vocab = ClassVocabulary(("cat", "dog"))
    records: list[dict[str, Any]] = []
    for idx in range(4):
        rel = f"images/{idx}.png"
        _write_png(root / rel, (32, 40), (idx * 40, 20, 10))
        records.append({"image": rel, "label": idx % 2, "image_id": f"cls_{idx}"})
    split_path = root / "splits/train.jsonl"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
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
    return UVMNativeClassificationDataset(
        UVMNativeDatasetConfig(
            root=root,
            dataset_name="native_cls",
            preprocessing=_preproc(),
            split="train",
        )
    )


def _make_native_det(
    root: Path,
    *,
    with_difficult: bool = False,
    with_crowd: bool = False,
    with_empty: bool = True,
) -> UVMNativeDetectionDataset:
    vocab = ClassVocabulary(("pipe", "bolt"))
    records: list[dict[str, Any]] = [
        {
            "image": "images/0.png",
            "image_id": "img_0",
            "height": 40,
            "width": 60,
            "boxes": [[4.0, 5.0, 24.0, 25.0], [30.0, 10.0, 50.0, 35.0]],
            "labels": [0, 1],
            "box_format": "xyxy",
            "coordinate_system": "absolute",
            "is_difficult": [with_difficult, False],
            "is_crowd": [False, with_crowd],
        }
    ]
    _write_png(root / "images/0.png", (40, 60), (10, 20, 30))
    if with_empty:
        _write_png(root / "images/1.png", (40, 60), (50, 60, 70))
        records.append(
            {
                "image": "images/1.png",
                "image_id": "img_1",
                "height": 40,
                "width": 60,
                "boxes": [],
                "labels": [],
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
    return UVMNativeDetectionDataset(
        UVMNativeDatasetConfig(
            root=root,
            dataset_name="native_det",
            preprocessing=_preproc(),
            split="train",
            task_type="detection",
        )
    )


def _make_coco_non_contiguous(
    root: Path, *, with_segmentation: bool = False
) -> COCODetectionDataset:
    _write_png(root / "images/a.png", (40, 60), (120, 30, 40))
    _write_png(root / "images/b.png", (40, 60), (20, 80, 90))
    ann: dict[str, Any] = {
        "id": 101,
        "image_id": 10,
        "category_id": 5,
        "bbox": [6.0, 8.0, 20.0, 12.0],
        "area": 240.0,
        "iscrowd": 0,
    }
    if with_segmentation:
        ann["segmentation"] = [[6.0, 8.0, 26.0, 8.0, 26.0, 20.0, 6.0, 20.0]]
    payload = {
        "images": [
            {"id": 10, "file_name": "a.png", "height": 40, "width": 60},
            {"id": 20, "file_name": "b.png", "height": 40, "width": 60},
        ],
        "categories": [
            {"id": 2, "name": "helmet"},
            {"id": 5, "name": "vest"},
        ],
        "annotations": [ann],
    }
    ann_path = root / "annotations/instances_train.json"
    ann_path.parent.mkdir(parents=True, exist_ok=True)
    ann_path.write_text(json.dumps(payload), encoding="utf-8")
    return COCODetectionDataset(
        COCODatasetConfig(
            root=root,
            dataset_name="coco_noncontig",
            preprocessing=_preproc(),
            split="train",
            images_dir="images",
        )
    )


@pytest.mark.unit
def test_native_and_imagefolder_classification_roundtrip(tmp_path: Path) -> None:
    native_ds = _make_native_cls(tmp_path / "native_src")
    img_dir = tmp_path / "to_imgfolder"
    rep_to_if = convert_vision_dataset(
        native_ds, target_format="imagefolder", target_root=img_dir
    )
    assert rep_to_if.information_loss_occurred is False
    assert rep_to_if.num_images == 4
    assert FORMAT_CAPABILITIES["imagefolder"].supported_tasks == frozenset({"classification"})

    if_ds = YOLOClassificationDataset(
        YOLODatasetConfig(
            root=img_dir,
            dataset_name="if_loaded",
            preprocessing=_preproc(),
            split="train",
            task_type="classification",
            images_dir="train",
            vocabulary=native_ds.vocabulary,
        )
    )
    assert len(if_ds) == 4

    back_dir = tmp_path / "back_to_native"
    rep_back = convert_vision_dataset(if_ds, target_format="uvm_native", target_root=back_dir)
    assert rep_back.information_loss_occurred is False
    back_ds = UVMNativeClassificationDataset(
        UVMNativeDatasetConfig(
            root=back_dir,
            dataset_name="if_loaded",
            preprocessing=_preproc(),
            split="train",
        )
    )
    assert [back_ds[i].label for i in range(4)] == [if_ds[i].label for i in range(4)]


@pytest.mark.unit
def test_native_yolo_coco_voc_detection_roundtrips_and_coordinates(tmp_path: Path) -> None:
    # 1. Native (no difficult/crowd, with empty image) <-> YOLO
    native_clean = _make_native_det(tmp_path / "native_clean", with_empty=True)
    yolo_dir = tmp_path / "to_yolo"
    rep_yolo = convert_vision_dataset(native_clean, target_format="yolo", target_root=yolo_dir)
    assert rep_yolo.information_loss_occurred is False
    assert rep_yolo.num_images == 2
    assert rep_yolo.num_annotations == 2

    yolo_ds = YOLODetectionDataset(
        YOLODatasetConfig(
            root=yolo_dir,
            dataset_name="yolo_det",
            preprocessing=_preproc(),
            split="train",
            task_type="detection",
            data_yaml="data.yaml",
        )
    )
    assert len(yolo_ds) == 2
    assert torch.allclose(
        yolo_ds[0].annotation.boxes.boxes,
        native_clean[0].annotation.boxes.boxes,
        atol=1e-4,
    )
    assert yolo_ds[1].annotation.boxes.boxes.shape == (0, 4)

    native_from_yolo_dir = tmp_path / "from_yolo"
    convert_vision_dataset(yolo_ds, target_format="uvm_native", target_root=native_from_yolo_dir)
    native_from_yolo = UVMNativeDetectionDataset(
        UVMNativeDatasetConfig(
            root=native_from_yolo_dir,
            dataset_name="yolo_det",
            preprocessing=_preproc(),
            split="train",
            task_type="detection",
        )
    )
    assert torch.allclose(
        native_from_yolo[0].annotation.boxes.boxes,
        native_clean[0].annotation.boxes.boxes,
        atol=1e-4,
    )

    # 2. Native (with crowd) <-> COCO
    native_crowd = _make_native_det(tmp_path / "native_crowd", with_crowd=True, with_empty=True)
    coco_dir = tmp_path / "to_coco"
    rep_coco = convert_vision_dataset(native_crowd, target_format="coco", target_root=coco_dir)
    assert rep_coco.information_loss_occurred is False
    coco_ds = COCODetectionDataset(
        COCODatasetConfig(
            root=coco_dir,
            dataset_name="coco_det",
            preprocessing=_preproc(),
            split="train",
            images_dir="images",
        )
    )
    assert len(coco_ds) == 2
    assert torch.allclose(
        coco_ds[0].annotation.boxes.boxes, native_crowd[0].annotation.boxes.boxes
    )
    assert coco_ds[0].annotation.metadata["is_crowd"] == (False, True)

    # 3. Native (with difficult) <-> Pascal VOC (exact 1-based inclusive round-trip)
    native_diff = _make_native_det(tmp_path / "native_diff", with_difficult=True, with_empty=True)
    voc_dir = tmp_path / "to_voc"
    rep_voc = convert_vision_dataset(native_diff, target_format="voc", target_root=voc_dir)
    assert rep_voc.information_loss_occurred is False
    voc_ds = VOCDetectionDataset(
        VOCDatasetConfig(
            root=voc_dir,
            dataset_name="voc_det",
            preprocessing=_preproc(),
            split="train",
            vocabulary=native_diff.vocabulary,
        )
    )
    assert len(voc_ds) == 2
    assert torch.allclose(
        voc_ds[0].annotation.boxes.boxes, native_diff[0].annotation.boxes.boxes
    )
    assert voc_ds[0].annotation.metadata["is_difficult"] == (True, False)
    assert voc_ds[1].annotation.boxes.boxes.shape == (0, 4)


@pytest.mark.unit
def test_strict_rejections_and_explicitly_lossy_reports(tmp_path: Path) -> None:
    native_diff = _make_native_det(tmp_path / "src_diff", with_difficult=True)
    native_crowd = _make_native_det(tmp_path / "src_crowd", with_crowd=True)

    # Detection -> ImageFolder rejected
    with pytest.raises(UVMDataValidationError, match="does not support task_type='detection'"):
        convert_vision_dataset(
            native_diff, target_format="imagefolder", target_root=tmp_path / "bad_if"
        )

    # is_difficult -> COCO or YOLO rejected in strict mode
    with pytest.raises(UVMDataValidationError, match="is_difficult"):
        convert_vision_dataset(
            native_diff, target_format="coco", target_root=tmp_path / "bad_coco"
        )
    assert not (tmp_path / "bad_coco").exists()

    with pytest.raises(UVMDataValidationError, match="is_difficult"):
        convert_vision_dataset(
            native_diff, target_format="yolo", target_root=tmp_path / "bad_yolo_d"
        )

    # is_crowd -> VOC or YOLO rejected in strict mode
    with pytest.raises(UVMDataValidationError, match="is_crowd"):
        convert_vision_dataset(
            native_crowd, target_format="voc", target_root=tmp_path / "bad_voc"
        )
    with pytest.raises(UVMDataValidationError, match="is_crowd"):
        convert_vision_dataset(
            native_crowd, target_format="yolo", target_root=tmp_path / "bad_yolo_c"
        )

    # Non-contiguous COCO category IDs & segmentation -> YOLO rejected strictly
    coco_nc = _make_coco_non_contiguous(tmp_path / "coco_nc", with_segmentation=True)
    with pytest.raises(UVMDataValidationError, match="non-contiguous category IDs"):
        convert_vision_dataset(
            coco_nc, target_format="yolo", target_root=tmp_path / "bad_nc_yolo"
        )

    # Explicitly lossy COCO -> YOLO records dropped fields & remapped category IDs
    lossy_dir = tmp_path / "lossy_coco_to_yolo"
    rep_lossy = convert_vision_dataset(
        coco_nc,
        target_format="yolo",
        target_root=lossy_dir,
        conversion_mode="explicitly_lossy",
    )
    assert rep_lossy.information_loss_occurred is True
    assert set(rep_lossy.dropped_fields) == {"annotation_ids", "segmentation"}
    assert dict(rep_lossy.remapped_category_ids) == {2: 0, 5: 1}
    assert len(rep_lossy.warnings) >= 2

    # COCO -> COCO preserves non-contiguous category IDs & annotation IDs losslessly
    coco_copy_dir = tmp_path / "coco_preserve"
    rep_preserve = convert_vision_dataset(coco_nc, target_format="coco", target_root=coco_copy_dir)
    assert rep_preserve.information_loss_occurred is False
    raw_out = json.loads(
        (coco_copy_dir / "annotations/instances_train.json").read_text(encoding="utf-8")
    )
    assert [c["id"] for c in raw_out["categories"]] == [2, 5]
    assert raw_out["annotations"][0]["id"] == 101


@pytest.mark.unit
def test_conversion_safety_and_non_corruption(tmp_path: Path) -> None:
    native_cls = _make_native_cls(tmp_path / "src_safe")

    # Cannot overwrite or write inside source_root (or overwrite parent of source_root)
    with pytest.raises(UVMConfigError, match="overlaps unsafely"):
        convert_vision_dataset(
            native_cls, target_format="imagefolder", target_root=tmp_path / "src_safe/nested"
        )
    with pytest.raises(UVMConfigError, match="overlaps unsafely"):
        convert_vision_dataset(
            native_cls, target_format="imagefolder", target_root=tmp_path / "src_safe"
        )
    with pytest.raises(UVMConfigError, match="overlaps unsafely"):
        convert_vision_dataset(
            native_cls,
            target_format="imagefolder",
            target_root=tmp_path,
            overwrite=True,
        )

    # Existing non-empty target rejected when overwrite=False
    existing = tmp_path / "existing_target"
    existing.mkdir()
    (existing / "keep.txt").write_text("do not delete", encoding="utf-8")
    with pytest.raises(UVMConfigError, match="already exists and is non-empty"):
        convert_vision_dataset(
            native_cls, target_format="imagefolder", target_root=existing, overwrite=False
        )
    assert (existing / "keep.txt").read_text(encoding="utf-8") == "do not delete"

    # Source dataset remains unchanged after valid conversion
    src_hash_before = native_cls.content_hash
    valid_target = tmp_path / "valid_out"
    convert_vision_dataset(native_cls, target_format="imagefolder", target_root=valid_target)
    reloaded_src = UVMNativeClassificationDataset(native_cls.config)
    assert reloaded_src.content_hash == src_hash_before


@pytest.mark.unit
def test_conversion_path_traversal_symlink_and_stage_cleanup(tmp_path: Path) -> None:
    native_cls = _make_native_cls(tmp_path / "src_trav")

    # 1. Path traversal in source entry rejected without leaving staging/target dirs
    bad_entry = replace(native_cls._entries[0], rel_image_path="../outside.png")
    native_cls._entries = (bad_entry, *native_cls._entries[1:])
    trav_target = tmp_path / "trav_out"
    with pytest.raises(UVMDataValidationError, match="traversal"):
        convert_vision_dataset(
            native_cls, target_format="imagefolder", target_root=trav_target
        )
    assert not trav_target.exists()
    assert list(tmp_path.glob(".uvm_conv_stage_*")) == []

    # 2. Failed mid-conversion write cleans up staging dir and leaves no partial target
    native_det = _make_native_det(tmp_path / "src_midfail", with_empty=True)
    # Remove second image after index load to trigger mid-stage copy failure
    (tmp_path / "src_midfail/images/1.png").unlink()
    mid_target = tmp_path / "mid_out"
    with pytest.raises(UVMDataValidationError):
        convert_vision_dataset(native_det, target_format="yolo", target_root=mid_target)
    assert not mid_target.exists()
    assert list(tmp_path.glob(".uvm_conv_stage_*")) == []

    # 3. Symlink escape outside dataset root rejected (skip if Windows privilege unavailable)
    outside_img = tmp_path / "outside_secret.png"
    _write_png(outside_img, (32, 40), (1, 2, 3))
    sym_ds = _make_native_cls(tmp_path / "src_sym")
    sym_path = tmp_path / "src_sym/images/escape.png"
    try:
        os.symlink(outside_img, sym_path)
    except OSError as exc:
        pytest.skip(f"Symlink creation unavailable on host: {exc}")
    sym_entry = replace(sym_ds._entries[0], rel_image_path="images/escape.png")
    sym_ds._entries = (sym_entry, *sym_ds._entries[1:])
    with pytest.raises(UVMDataValidationError, match="escapes"):
        convert_vision_dataset(
            sym_ds, target_format="imagefolder", target_root=tmp_path / "sym_out"
        )
    assert not (tmp_path / "sym_out").exists()
    assert list(tmp_path.glob(".uvm_conv_stage_*")) == []
