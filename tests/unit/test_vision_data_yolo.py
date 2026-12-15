"""Unit tests for YOLO classification and detection dataset adapters."""

from __future__ import annotations

import dataclasses
import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.schema import ClassVocabulary
from uvm.core.specs import DatasetReference
from uvm.data.vision import (
    VisionImagePreprocessingConfig,
    YOLOClassificationDataset,
    YOLODatasetConfig,
    YOLODetectionDataset,
)
from uvm.vision import (
    ChannelSemantics,
    ClassificationDatasetAdapterProtocol,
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


@pytest.mark.unit
def test_yolo_classification_imagefolder_loading_validation_and_hashes(tmp_path: Path) -> None:
    root = tmp_path / "yolo_cls"
    _save_png(root / "train/dog/d1.png", size_hw=(24, 32), rgb=(10, 200, 10))
    _save_png(root / "train/cat/c1.png", size_hw=(32, 24), rgb=(200, 10, 10))
    _save_png(root / "val/cat/c2.png", size_hw=(28, 28), rgb=(150, 20, 20))
    _save_png(root / "val/dog/d2.png", size_hw=(28, 28), rgb=(20, 150, 20))

    cfg = YOLODatasetConfig(
        root=root,
        dataset_name="pet_cls",
        split="train",
        task_type="classification",
        preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
    )
    ds = YOLOClassificationDataset(cfg)
    assert isinstance(ds, ClassificationDatasetAdapterProtocol)
    assert ds.vocabulary == ClassVocabulary(("cat", "dog"))
    assert len(ds) == 2

    s0 = ds[0]
    s1 = ds[1]
    assert s0.label == 0
    assert s1.label == 1
    assert s0.image.tensor.shape == (3, 32, 24)
    assert s1.image.tensor.shape == (3, 24, 32)
    ref = ds.to_dataset_reference()
    assert isinstance(ref, DatasetReference)
    assert ref.num_samples == 2
    assert ref.content_hash == ds.content_hash

    ds_val = YOLOClassificationDataset(
        YOLODatasetConfig(
            root=root,
            dataset_name="pet_cls",
            split="val",
            task_type="classification",
            preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
            vocabulary=ClassVocabulary(("cat", "dog")),
        )
    )
    assert ds_val.vocabulary == ds.vocabulary
    assert ds_val.config_hash != ds.config_hash

    # Disk class missing from explicit vocabulary rejected loudly.
    with pytest.raises(UVMDataValidationError, match="Unknown YOLO classification directory"):
        YOLOClassificationDataset(
            YOLODatasetConfig(
                root=root,
                dataset_name="pet_cls",
                split="train",
                task_type="classification",
                preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
                vocabulary=ClassVocabulary(("cat", "bird")),
            )
        )

    # Explicit vocabulary conflicting with classes_file raises UVMConfigError.
    (root / "classes.txt").write_text("cat\ndog\n", encoding="utf-8")
    with pytest.raises(UVMConfigError, match="conflicts"):
        YOLOClassificationDataset(
            YOLODatasetConfig(
                root=root,
                dataset_name="pet_cls",
                split="train",
                task_type="classification",
                classes_file="classes.txt",
                preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
                vocabulary=ClassVocabulary(("cat", "bird")),
            )
        )

    # Labels-dir config is rejected on classification tasks.
    with pytest.raises(UVMConfigError):
        YOLODatasetConfig(
            root=root,
            dataset_name="pet_cls",
            task_type="classification",
            labels_dir="labels",
            preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
        )

    # Empty split directory rejected loudly.
    empty_split_root = tmp_path / "yolo_cls_empty"
    (empty_split_root / "train").mkdir(parents=True)
    with pytest.raises(UVMDataValidationError):
        YOLOClassificationDataset(
            YOLODatasetConfig(
                root=empty_split_root,
                dataset_name="empty",
                split="train",
                task_type="classification",
                preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
            )
        )


@pytest.mark.unit
def test_yolo_detection_data_yaml_classes_txt_negative_and_missing_labels(
    tmp_path: Path,
) -> None:
    root = tmp_path / "yolo_det_yaml"
    _save_png(root / "images/train/img_pos.png", size_hw=(20, 40), rgb=(25, 50, 75))
    _save_png(root / "images/train/img_neg.png", size_hw=(20, 40), rgb=(75, 50, 25))
    _save_png(root / "images/val/img_val.png", size_hw=(20, 40), rgb=(10, 10, 10))

    (root / "labels/train").mkdir(parents=True)
    (root / "labels/val").mkdir(parents=True)
    # CXCYWH normalized: center (0.5, 0.5), size (0.5, 0.5) on (W=40, H=20) -> XYXY [10, 5, 30, 15]
    (root / "labels/train/img_pos.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    # Existing empty label file represents a valid negative image.
    (root / "labels/train/img_neg.txt").write_text("", encoding="utf-8")
    (root / "labels/val/img_val.txt").write_text("1 0.25 0.5 0.25 0.5\n", encoding="utf-8")

    (root / "data.yaml").write_text(
        "train: images/train\nval: images/val\nnames:\n  0: helmet\n  1: vest\n",
        encoding="utf-8",
    )

    ds = YOLODetectionDataset(
        YOLODatasetConfig(
            root=root,
            dataset_name="ppe_yolo",
            split="train",
            task_type="detection",
            data_yaml="data.yaml",
            preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
        )
    )
    assert isinstance(ds, DetectionDatasetAdapterProtocol)
    assert ds.vocabulary == ClassVocabulary(("helmet", "vest"))
    assert len(ds) == 2

    s_neg = ds[0]
    assert s_neg.image.tensor.shape == (3, 20, 40)
    assert s_neg.annotation.boxes.boxes.shape == (0, 4)
    assert s_neg.annotation.labels.shape == (0,)

    s_pos = ds[1]
    assert s_pos.image.tensor.shape == (3, 20, 40)
    assert torch.allclose(
        s_pos.annotation.boxes.boxes,
        torch.tensor([[10.0, 5.0, 30.0, 15.0]], dtype=torch.float32),
    )
    assert torch.equal(s_pos.annotation.labels, torch.tensor([0], dtype=torch.long))

    ds.validate(level="decode")

    # classes.txt + list YAML fallback without data.yaml
    txt_root = tmp_path / "yolo_det_txt"
    _save_png(txt_root / "images/a.png", size_hw=(20, 40), rgb=(5, 10, 15))
    (txt_root / "labels").mkdir(parents=True)
    (txt_root / "labels/a.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    (txt_root / "classes.txt").write_text("helmet\n", encoding="utf-8")
    ds_txt = YOLODetectionDataset(
        YOLODatasetConfig(
            root=txt_root,
            dataset_name="ppe_txt",
            split="train",
            task_type="detection",
            images_dir="images",
            labels_dir="labels",
            classes_file="classes.txt",
            preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
        )
    )
    assert ds_txt.vocabulary == ClassVocabulary(("helmet",))
    s_txt = ds_txt[0]
    assert torch.allclose(
        s_txt.annotation.boxes.boxes,
        torch.tensor([[10.0, 5.0, 30.0, 15.0]], dtype=torch.float32),
    )

    # Missing label file fails when allow_missing_label_files=False, passes as negative when True.
    missing_lbl_root = tmp_path / "yolo_missing_lbl"
    _save_png(missing_lbl_root / "images/a.png", size_hw=(20, 40), rgb=(1, 2, 3))
    (missing_lbl_root / "labels").mkdir(parents=True)
    (missing_lbl_root / "classes.txt").write_text("helmet\n", encoding="utf-8")

    with pytest.raises(UVMDataValidationError, match="Missing YOLO label file"):
        YOLODetectionDataset(
            YOLODatasetConfig(
                root=missing_lbl_root,
                dataset_name="missing_lbl",
                split="train",
                task_type="detection",
                images_dir="images",
                labels_dir="labels",
                classes_file="classes.txt",
                preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
                allow_missing_label_files=False,
            )
        )

    ds_allowed_missing = YOLODetectionDataset(
        YOLODatasetConfig(
            root=missing_lbl_root,
            dataset_name="missing_lbl",
            split="train",
            task_type="detection",
            images_dir="images",
            labels_dir="labels",
            classes_file="classes.txt",
            preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
            allow_missing_label_files=True,
        )
    )
    s_missing = ds_allowed_missing[0]
    assert s_missing.annotation.boxes.boxes.shape == (0, 4)

    # Invalid normalized bounds, non-contiguous names dict, and missing vocab config fail loudly.
    bad_norm_root = tmp_path / "yolo_bad_norm"
    _save_png(bad_norm_root / "images/a.png", size_hw=(20, 40), rgb=(1, 2, 3))
    (bad_norm_root / "labels").mkdir(parents=True)
    (bad_norm_root / "classes.txt").write_text("helmet\n", encoding="utf-8")
    (bad_norm_root / "labels/a.txt").write_text("0 0.9 0.5 0.5 0.5\n", encoding="utf-8")
    with pytest.raises(UVMConfigError, match="requires ClassVocabulary"):
        YOLODetectionDataset(
            YOLODatasetConfig(
                root=bad_norm_root,
                dataset_name="no_vocab",
                split="train",
                task_type="detection",
                images_dir="images",
                labels_dir="labels",
                preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
            )
        )
    with pytest.raises(UVMDataValidationError):
        YOLODetectionDataset(
            YOLODatasetConfig(
                root=bad_norm_root,
                dataset_name="bad_norm",
                split="train",
                task_type="detection",
                images_dir="images",
                labels_dir="labels",
                classes_file="classes.txt",
                preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
            )
        )

    bad_class_root = tmp_path / "yolo_bad_class"
    _save_png(bad_class_root / "images/a.png", size_hw=(20, 40), rgb=(1, 2, 3))
    (bad_class_root / "labels").mkdir(parents=True)
    (bad_class_root / "classes.txt").write_text("helmet\n", encoding="utf-8")
    (bad_class_root / "labels/a.txt").write_text("3 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    with pytest.raises(UVMDataValidationError, match="out of range"):
        YOLODetectionDataset(
            YOLODatasetConfig(
                root=bad_class_root,
                dataset_name="bad_cls",
                split="train",
                task_type="detection",
                images_dir="images",
                labels_dir="labels",
                classes_file="classes.txt",
                preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
            )
        )


@pytest.mark.unit
def test_yolo_exif_orientation_annotation_alignment(tmp_path: Path) -> None:
    root = tmp_path / "yolo_exif"
    # Raw (H=20, W=40); EXIF orientation=6 rotates 90 CW to display (H=40, W=20).
    _save_png(
        root / "images/rot.png",
        size_hw=(20, 40),
        rgb=(30, 60, 90),
        exif_orientation=6,
    )
    (root / "labels").mkdir(parents=True)
    (root / "classes.txt").write_text("helmet\n", encoding="utf-8")
    # Raw CXCYWH (0.5, 0.25, 0.5, 0.5) -> raw XYXY [10, 0, 30, 10] -> display XYXY [10, 10, 20, 30]
    (root / "labels/rot.txt").write_text("0 0.5 0.25 0.5 0.5\n", encoding="utf-8")

    ds_raw = YOLODetectionDataset(
        YOLODatasetConfig(
            root=root,
            dataset_name="yolo_exif_raw",
            split="train",
            task_type="detection",
            images_dir="images",
            labels_dir="labels",
            classes_file="classes.txt",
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

    # Display-oriented annotations use display dimensions (W=20, H=40) without re-rotating boxes.
    root_disp = tmp_path / "yolo_exif_disp"
    _save_png(
        root_disp / "images/rot.png",
        size_hw=(20, 40),
        rgb=(30, 60, 90),
        exif_orientation=6,
    )
    (root_disp / "labels").mkdir(parents=True)
    (root_disp / "classes.txt").write_text("helmet\n", encoding="utf-8")
    # Display (W=20, H=40) -> CXCYWH (0.5, 0.5, 0.5, 0.25) -> [5, 15, 15, 25]
    (root_disp / "labels/rot.txt").write_text("0 0.5 0.5 0.5 0.25\n", encoding="utf-8")
    ds_disp = YOLODetectionDataset(
        YOLODatasetConfig(
            root=root_disp,
            dataset_name="yolo_exif_disp",
            split="train",
            task_type="detection",
            images_dir="images",
            labels_dir="labels",
            classes_file="classes.txt",
            preprocessing=VisionImagePreprocessingConfig(
                input_spec=_rgb_spec(),
                exif_annotation_space="display_oriented",
            ),
        )
    )
    s_disp = ds_disp[0]
    assert s_disp.image.tensor.shape == (3, 40, 20)
    assert torch.allclose(
        s_disp.annotation.boxes.boxes,
        torch.tensor([[5.0, 15.0, 15.0, 25.0]], dtype=torch.float32),
    )


@pytest.mark.unit
def test_yolo_config_explicit_vocabulary_pickle(tmp_path: Path) -> None:
    vocab = ClassVocabulary(("helmet", "vest"))
    cfg = YOLODatasetConfig(
        root=tmp_path,
        dataset_name="yolo_pickled",
        split="train",
        task_type="detection",
        vocabulary=vocab,
        preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
    )
    restored = pickle.loads(pickle.dumps(cfg))
    assert restored == cfg
    assert restored.vocabulary == vocab
    with pytest.raises(dataclasses.FrozenInstanceError):
        restored.vocabulary = ClassVocabulary(("other",))  # type: ignore[misc]
