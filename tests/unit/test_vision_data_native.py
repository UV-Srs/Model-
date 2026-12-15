"""Unit tests for UVM Native Dataset Format v1 classification and detection datasets."""

from __future__ import annotations

import dataclasses
import json
import pickle
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError, UVMError
from uvm.core.schema import ClassVocabulary
from uvm.core.specs import DatasetReference
from uvm.data.vision import (
    UVMNativeClassificationDataset,
    UVMNativeDatasetConfig,
    UVMNativeDetectionDataset,
    VisionCollationConfig,
    VisionImagePreprocessingConfig,
    sha256_file,
)
from uvm.vision import (
    ChannelSemantics,
    ClassificationDatasetAdapterProtocol,
    DetectionDatasetAdapterProtocol,
    ImageLayout,
    PixelRangePolicy,
    VisionInputSpec,
)


def _save_solid_png(path: Path, *, size_hw: tuple[int, int], rgb: tuple[int, int, int]) -> None:
    h, w = size_hw
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :, :] = np.array(rgb, dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def _write_native_bundle(
    root: Path,
    *,
    task_type: str,
    vocab: ClassVocabulary,
    records: list[dict[str, Any]],
    split: str = "train",
    with_split_sha: bool = True,
) -> None:
    split_rel = f"splits/{split}.jsonl"
    split_path = root / split_rel
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(
        "".join(json.dumps(rec) + "\n" for rec in records),
        encoding="utf-8",
    )
    split_meta: dict[str, Any] = {
        "manifest": split_rel,
        "num_samples": len(records),
    }
    if with_split_sha:
        split_meta["sha256"] = sha256_file(split_path)

    manifest = {
        "format": "uvm_native",
        "format_version": 1,
        "task_type": task_type,
        "vocabulary": vocab.to_dict(),
        "splits": {split: split_meta},
        "default_box_format": "xyxy",
        "default_coordinate_system": "absolute",
    }
    (root / "dataset.json").write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.unit
def test_uvm_native_classification_dataset_and_hash_semantics(tmp_path: Path) -> None:
    root_a = tmp_path / "cls_a"
    _save_solid_png(root_a / "images/cat_0.png", size_hw=(32, 32), rgb=(200, 10, 10))
    _save_solid_png(root_a / "images/dog_1.png", size_hw=(32, 32), rgb=(10, 200, 10))
    vocab = ClassVocabulary(("cat", "dog"))
    _write_native_bundle(
        root_a,
        task_type="classification",
        vocab=vocab,
        records=[
            {
                "image": "images/cat_0.png",
                "label": 0,
                "image_id": "img_0",
                "height": 32,
                "width": 32,
            },
            {"image": "images/dog_1.png", "label": "dog", "image_id": "img_1"},
        ],
    )

    spec = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )
    preproc = VisionImagePreprocessingConfig(input_spec=spec)
    cfg_a = UVMNativeDatasetConfig(
        root=root_a,
        dataset_name="pets_cls",
        preprocessing=preproc,
        task_type="classification",
        hash_mode="metadata",
    )
    ds_a = UVMNativeClassificationDataset(cfg_a)
    assert isinstance(ds_a, ClassificationDatasetAdapterProtocol)
    assert len(ds_a) == 2
    assert ds_a.vocabulary == vocab
    s0 = ds_a.get_sample(0)
    s1 = ds_a[-1]
    assert s0.label == 0 and s1.label == 1
    assert s0.image.range_policy == PixelRangePolicy.FLOAT_0_1
    report = ds_a.validate(level="decode")
    assert report.verified_images == 2

    # Portability: same bundle copied to root_b yields identical hashes and DatasetReference.
    root_b = tmp_path / "cls_b"
    shutil.copytree(root_a, root_b)
    cfg_b = UVMNativeDatasetConfig(
        root=root_b,
        dataset_name="pets_cls",
        preprocessing=preproc,
        task_type="classification",
        hash_mode="metadata",
    )
    ds_b = UVMNativeClassificationDataset(cfg_b)
    assert ds_b.content_hash == ds_a.content_hash
    assert ds_b.config_hash == ds_a.config_hash
    ref_a = ds_a.to_dataset_reference()
    assert isinstance(ref_a, DatasetReference)
    assert ref_a.spec_hash == ds_b.to_dataset_reference().spec_hash

    # Uncompressed binary pixel edit preserving file byte size:
    # metadata content_hash stays identical while sha256 content_hash detects the byte change.
    raw_ppm_root = tmp_path / "ppm_hash_test"
    ppm_path = raw_ppm_root / "images/sample.ppm"
    ppm_path.parent.mkdir(parents=True, exist_ok=True)
    header = b"P6\n4 4\n255\n"
    ppm_path.write_bytes(header + bytes([10] * 48))
    _write_native_bundle(
        raw_ppm_root,
        task_type="classification",
        vocab=vocab,
        records=[{"image": "images/sample.ppm", "label": 0}],
    )
    ds_meta_before = UVMNativeClassificationDataset(
        UVMNativeDatasetConfig(
            root=raw_ppm_root,
            dataset_name="ppm_ds",
            preprocessing=preproc,
            task_type="classification",
            hash_mode="metadata",
        )
    )
    ds_sha_before = UVMNativeClassificationDataset(
        UVMNativeDatasetConfig(
            root=raw_ppm_root,
            dataset_name="ppm_ds",
            preprocessing=preproc,
            task_type="classification",
            hash_mode="sha256",
        )
    )
    ppm_path.write_bytes(header + bytes([200] * 48))  # Identical file size, modified pixels!
    ds_meta_after = UVMNativeClassificationDataset(
        UVMNativeDatasetConfig(
            root=raw_ppm_root,
            dataset_name="ppm_ds",
            preprocessing=preproc,
            task_type="classification",
            hash_mode="metadata",
        )
    )
    ds_sha_after = UVMNativeClassificationDataset(
        UVMNativeDatasetConfig(
            root=raw_ppm_root,
            dataset_name="ppm_ds",
            preprocessing=preproc,
            task_type="classification",
            hash_mode="sha256",
        )
    )
    assert ds_meta_after.content_hash == ds_meta_before.content_hash
    assert ds_sha_after.content_hash != ds_sha_before.content_hash

    # Changing sample preprocessing updates config_hash without altering content_hash;
    # collation config hash stays independent of both.
    resized_preproc = VisionImagePreprocessingConfig(
        input_spec=spec, resize_mode="direct", target_size=(64, 64)
    )
    ds_resized = UVMNativeClassificationDataset(
        UVMNativeDatasetConfig(
            root=root_a,
            dataset_name="pets_cls",
            preprocessing=resized_preproc,
            task_type="classification",
            hash_mode="metadata",
        )
    )
    assert ds_resized.content_hash == ds_a.content_hash
    assert ds_resized.config_hash != ds_a.config_hash
    col_cfg = VisionCollationConfig(pad_to_max=True, pad_to_divisible=32)
    assert col_cfg.compute_hash() not in {ds_a.content_hash, ds_a.config_hash}


@pytest.mark.unit
def test_uvm_native_detection_dataset_and_fail_loud_errors(tmp_path: Path) -> None:
    root = tmp_path / "det"
    _save_solid_png(root / "images/0.png", size_hw=(32, 48), rgb=(120, 80, 40))
    _save_solid_png(root / "images/1.png", size_hw=(32, 48), rgb=(40, 80, 120))
    vocab = ClassVocabulary(("helmet", "vest"))
    _write_native_bundle(
        root,
        task_type="detection",
        vocab=vocab,
        records=[
            {
                "image": "images/0.png",
                "image_id": "d0",
                "height": 32,
                "width": 48,
                "boxes": [[2.0, 4.0, 20.0, 28.0], [22.0, 10.0, 40.0, 30.0]],
                "labels": ["helmet", 1],
                "is_difficult": [True, False],
                "is_crowd": [False, False],
            },
            {
                "image": "images/1.png",
                "image_id": "d1",
                "height": 32,
                "width": 48,
                "boxes": [],
                "labels": [],
            },
        ],
    )
    spec = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )
    cfg = UVMNativeDatasetConfig(
        root=root,
        dataset_name="ppe_det",
        preprocessing=VisionImagePreprocessingConfig(input_spec=spec),
        task_type="detection",
        verify_images_on_init=True,
    )
    ds = UVMNativeDetectionDataset(cfg)
    assert isinstance(ds, DetectionDatasetAdapterProtocol)
    assert len(ds) == 2

    s0 = ds.get_sample(0)
    s1 = ds.get_sample(1)
    assert s0.annotation.num_objects == 2
    assert torch.equal(s0.annotation.labels, torch.tensor([0, 1], dtype=torch.int64))
    assert s1.annotation.is_empty

    # Corrupt image rejected cleanly on decode
    corrupt_root = tmp_path / "det_corrupt"
    shutil.copytree(root, corrupt_root)
    (corrupt_root / "images/1.png").write_bytes(b"not-a-png")
    ds_corrupt = UVMNativeDetectionDataset(
        UVMNativeDatasetConfig(
            root=corrupt_root,
            dataset_name="ppe_det",
            preprocessing=VisionImagePreprocessingConfig(input_spec=spec),
            task_type="detection",
        )
    )
    with pytest.raises(UVMDataValidationError):
        ds_corrupt.validate(level="decode")

    # Tampered split manifest SHA rejected loudly
    tamper_root = tmp_path / "det_tamper"
    shutil.copytree(root, tamper_root)
    (tamper_root / "splits/train.jsonl").write_text(
        (tamper_root / "splits/train.jsonl").read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    # Modified split manifest bytes trigger SHA-256 mismatch error.
    with pytest.raises(UVMDataValidationError, match="SHA-256"):
        UVMNativeDetectionDataset(
            UVMNativeDatasetConfig(
                root=tamper_root,
                dataset_name="ppe_det",
                preprocessing=VisionImagePreprocessingConfig(input_spec=spec),
                task_type="detection",
            )
        )

    # Duplicate image_id rejected loudly
    dup_root = tmp_path / "det_dup"
    _save_solid_png(dup_root / "images/0.png", size_hw=(32, 48), rgb=(1, 2, 3))
    _save_solid_png(dup_root / "images/1.png", size_hw=(32, 48), rgb=(1, 2, 3))
    _write_native_bundle(
        dup_root,
        task_type="detection",
        vocab=vocab,
        records=[
            {"image": "images/0.png", "image_id": "dup", "boxes": [], "labels": []},
            {"image": "images/1.png", "image_id": "dup", "boxes": [], "labels": []},
        ],
    )
    with pytest.raises(UVMDataValidationError, match="Duplicate image_id"):
        UVMNativeDetectionDataset(
            UVMNativeDatasetConfig(
                root=dup_root,
                dataset_name="ppe_det",
                preprocessing=VisionImagePreprocessingConfig(input_spec=spec),
                task_type="detection",
            )
        )

    # Conflicting explicit vocabulary rejected with UVMConfigError
    with pytest.raises(UVMConfigError):
        UVMNativeDetectionDataset(
            UVMNativeDatasetConfig(
                root=root,
                dataset_name="ppe_det",
                preprocessing=VisionImagePreprocessingConfig(input_spec=spec),
                task_type="detection",
                vocabulary=ClassVocabulary(("other",)),
            )
        )


@pytest.mark.unit
def test_uvm_native_config_explicit_vocabulary_pickle_and_frozen_semantics(
    tmp_path: Path,
) -> None:
    root = tmp_path / "det_explicit_vocab"
    _save_solid_png(root / "images/a.png", size_hw=(32, 48), rgb=(10, 20, 30))
    _save_solid_png(root / "images/b.png", size_hw=(32, 48), rgb=(40, 50, 60))
    vocab = ClassVocabulary(("helmet", "vest"))
    _write_native_bundle(
        root,
        task_type="detection",
        vocab=vocab,
        records=[
            {
                "image": "images/a.png",
                "image_id": "a",
                "boxes": [[2.0, 2.0, 12.0, 14.0]],
                "labels": [0],
            },
            {"image": "images/b.png", "image_id": "b", "boxes": [], "labels": []},
        ],
    )
    spec = VisionInputSpec(
        channel_semantics=ChannelSemantics.RGB,
        num_channels=3,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )
    cfg = UVMNativeDatasetConfig(
        root=root,
        dataset_name="explicit_vocab_det",
        preprocessing=VisionImagePreprocessingConfig(input_spec=spec),
        task_type="detection",
        vocabulary=vocab,
    )

    restored_cfg = pickle.loads(pickle.dumps(cfg))
    assert restored_cfg == cfg
    assert isinstance(restored_cfg.vocabulary, ClassVocabulary)
    assert restored_cfg.vocabulary.classes == vocab.classes
    assert restored_cfg.vocabulary.vocabulary_hash == vocab.vocabulary_hash
    with pytest.raises(dataclasses.FrozenInstanceError):
        restored_cfg.vocabulary = ClassVocabulary(("other",))  # type: ignore[misc]

    ds = UVMNativeDetectionDataset(cfg)
    restored_ds = pickle.loads(pickle.dumps(ds))
    assert restored_ds.vocabulary.vocabulary_hash == ds.vocabulary.vocabulary_hash
    assert restored_ds.content_hash == ds.content_hash
    assert restored_ds.config_hash == ds.config_hash
    assert restored_ds.to_dataset_reference() == ds.to_dataset_reference()
    s0 = restored_ds[0]
    s0_orig = ds[0]
    assert torch.equal(s0.image.tensor, s0_orig.image.tensor)
    assert torch.equal(s0.annotation.boxes.boxes, s0_orig.annotation.boxes.boxes)
    assert torch.equal(s0.annotation.labels, s0_orig.annotation.labels)

    bad_state = cfg.__getstate__()
    bad_state["vocabulary_dict"] = {
        **vocab.to_dict(),
        "vocabulary_hash": "0" * 64,
    }
    blank = UVMNativeDatasetConfig.__new__(UVMNativeDatasetConfig)
    with pytest.raises(UVMError):
        blank.__setstate__(bad_state)
