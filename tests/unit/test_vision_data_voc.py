"""Unit tests for Pascal VOC XML object-detection dataset adapter."""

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
    PASCAL_VOC_CLASSES,
    VisionImagePreprocessingConfig,
    VOCDatasetConfig,
    VOCDetectionDataset,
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


def _write_voc_xml(
    path: Path,
    *,
    width: int,
    height: int,
    objects: list[tuple[str, tuple[float, float, float, float], int]],
) -> None:
    objs_xml = []
    for name, (xmin, ymin, xmax, ymax), difficult in objects:
        objs_xml.append(
            "<object>"
            f"<name>{name}</name>"
            f"<difficult>{difficult}</difficult>"
            "<bndbox>"
            f"<xmin>{xmin}</xmin>"
            f"<ymin>{ymin}</ymin>"
            f"<xmax>{xmax}</xmax>"
            f"<ymax>{ymax}</ymax>"
            "</bndbox>"
            "</object>"
        )
    xml_text = (
        "<annotation>"
        f"<size><width>{width}</width><height>{height}</height><depth>3</depth></size>"
        + "".join(objs_xml)
        + "</annotation>"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml_text, encoding="utf-8")


@pytest.mark.unit
def test_voc_one_based_inclusive_and_zero_based_coordinates(tmp_path: Path) -> None:
    root = tmp_path / "voc_coords"
    _save_png(root / "JPEGImages/sample.png", size_hw=(10, 20), rgb=(15, 25, 35))
    (root / "ImageSets/Main").mkdir(parents=True, exist_ok=True)
    (root / "ImageSets/Main/train.txt").write_text("sample\n", encoding="utf-8")

    # Single-pixel [5,6,5,6], origin [1,1,1,1], max corner [20,10,20,10], full [1,1,20,10].
    _write_voc_xml(
        root / "Annotations/sample.xml",
        width=20,
        height=10,
        objects=[
            ("person", (5, 6, 5, 6), 0),
            ("car", (1, 1, 1, 1), 0),
            ("dog", (20, 10, 20, 10), 1),
            ("person", (1, 1, 20, 10), 0),
        ],
    )

    ds = VOCDetectionDataset(
        VOCDatasetConfig(
            root=root,
            dataset_name="voc_1based",
            split="train",
            preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
        )
    )
    assert isinstance(ds, DetectionDatasetAdapterProtocol)
    assert ds.vocabulary == ClassVocabulary(("car", "dog", "person"))
    s0 = ds[0]
    assert s0.image.tensor.shape == (3, 10, 20)
    expected = torch.tensor(
        [
            [4.0, 5.0, 5.0, 6.0],
            [0.0, 0.0, 1.0, 1.0],
            [19.0, 9.0, 20.0, 10.0],
            [0.0, 0.0, 20.0, 10.0],
        ],
        dtype=torch.float32,
    )
    assert torch.allclose(s0.annotation.boxes.boxes, expected)
    is_diff, is_crowd = extract_detection_flags(s0.annotation)
    assert torch.equal(is_diff, torch.tensor([False, False, True, False]))
    assert torch.equal(is_crowd, torch.tensor([False, False, False, False]))

    # Zero-based 1-based violation rejected cleanly.
    bad_root = tmp_path / "voc_bad_1based"
    _save_png(bad_root / "JPEGImages/bad.png", size_hw=(10, 20), rgb=(1, 2, 3))
    (bad_root / "ImageSets/Main").mkdir(parents=True, exist_ok=True)
    (bad_root / "ImageSets/Main/train.txt").write_text("bad\n", encoding="utf-8")
    _write_voc_xml(
        bad_root / "Annotations/bad.xml",
        width=20,
        height=10,
        objects=[("person", (0, 1, 5, 5), 0)],
    )
    with pytest.raises(UVMDataValidationError, match="1-based inclusive VOC box"):
        VOCDetectionDataset(
            VOCDatasetConfig(
                root=bad_root,
                dataset_name="voc_bad_1based",
                split="train",
                preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
            )
        )

    # Zero-based half-open compatibility mode when one_based_coordinates=False.
    ds_zero = VOCDetectionDataset(
        VOCDatasetConfig(
            root=bad_root,
            dataset_name="voc_0based",
            split="train",
            one_based_coordinates=False,
            preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
        )
    )
    s_zero = ds_zero[0]
    assert torch.allclose(
        s_zero.annotation.boxes.boxes,
        torch.tensor([[0.0, 1.0, 5.0, 5.0]], dtype=torch.float32),
    )


@pytest.mark.unit
def test_voc_split_vocabulary_stability_and_explicit_classes(tmp_path: Path) -> None:
    root = tmp_path / "voc_splits"
    for stem, cls_name in (("tr1", "dog"), ("va1", "cat"), ("te1", "bird")):
        _save_png(root / f"JPEGImages/{stem}.png", size_hw=(24, 32), rgb=(20, 40, 60))
        _write_voc_xml(
            root / f"Annotations/{stem}.xml",
            width=32,
            height=24,
            objects=[(cls_name, (2, 2, 12, 12), 0)],
        )
    (root / "ImageSets/Main").mkdir(parents=True, exist_ok=True)
    (root / "ImageSets/Main/train.txt").write_text("tr1\n", encoding="utf-8")
    (root / "ImageSets/Main/val.txt").write_text("va1\n", encoding="utf-8")
    (root / "ImageSets/Main/test.txt").write_text("te1\n", encoding="utf-8")

    # Auto-discovery scans shared Annotations/ and assigns identical vocabulary to every split.
    datasets = {
        split: VOCDetectionDataset(
            VOCDatasetConfig(
                root=root,
                dataset_name="voc_multi",
                split=split,  # type: ignore[arg-type]
                preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
            )
        )
        for split in ("train", "val", "test")
    }
    expected_vocab = ClassVocabulary(("bird", "cat", "dog"))
    for split_ds in datasets.values():
        assert split_ds.vocabulary == expected_vocab
        assert split_ds.vocabulary.vocabulary_hash == expected_vocab.vocabulary_hash

    assert int(datasets["train"][0].annotation.labels[0].item()) == expected_vocab.index_for(
        "dog"
    )
    assert int(datasets["val"][0].annotation.labels[0].item()) == expected_vocab.index_for("cat")
    assert int(datasets["test"][0].annotation.labels[0].item()) == expected_vocab.index_for(
        "bird"
    )

    # Explicit classes and explicit vocabulary options work and are mutually exclusive.
    ds_voc20 = VOCDetectionDataset(
        VOCDatasetConfig(
            root=root,
            dataset_name="voc20",
            split="train",
            classes=PASCAL_VOC_CLASSES,
            preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
        )
    )
    assert ds_voc20.vocabulary.classes == PASCAL_VOC_CLASSES

    with pytest.raises(UVMConfigError, match="not both"):
        VOCDatasetConfig(
            root=root,
            dataset_name="conflict",
            vocabulary=expected_vocab,
            classes=("bird", "cat", "dog"),
            preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
        )

    # XML containing a class absent from explicit vocabulary is rejected loudly.
    with pytest.raises(UVMDataValidationError, match="not in VOC ClassVocabulary"):
        VOCDetectionDataset(
            VOCDatasetConfig(
                root=root,
                dataset_name="unknown_cls",
                split="train",
                classes=("bird", "cat"),
                preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
            )
        )


@pytest.mark.unit
def test_voc_difficult_flags_negative_xml_missing_xml_xxe_and_exif(tmp_path: Path) -> None:
    root = tmp_path / "voc_flags"
    _save_png(root / "JPEGImages/pos.png", size_hw=(24, 32), rgb=(10, 20, 30))
    _save_png(root / "JPEGImages/neg.png", size_hw=(24, 32), rgb=(40, 50, 60))
    (root / "ImageSets/Main").mkdir(parents=True, exist_ok=True)
    (root / "ImageSets/Main/train.txt").write_text("pos\nneg\n", encoding="utf-8")
    _write_voc_xml(
        root / "Annotations/pos.xml",
        width=32,
        height=24,
        objects=[("cat", (2, 2, 10, 10), 1)],
    )
    _write_voc_xml(root / "Annotations/neg.xml", width=32, height=24, objects=[])

    ds = VOCDetectionDataset(
        VOCDatasetConfig(
            root=root,
            dataset_name="voc_neg",
            split="train",
            classes=("cat",),
            preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
        )
    )
    assert isinstance(ds.to_dataset_reference(), DatasetReference)
    s_pos = ds[0]
    assert s_pos.annotation.boxes.boxes.shape == (1, 4)
    is_diff_pos, is_crowd_pos = extract_detection_flags(s_pos.annotation)
    assert torch.equal(is_diff_pos, torch.tensor([True]))
    assert torch.equal(is_crowd_pos, torch.tensor([False]))
    s_neg = ds[1]
    assert s_neg.annotation.boxes.boxes.shape == (0, 4)
    ds.validate(level="decode")

    # allow_difficult=False rejects <difficult>1</difficult>.
    with pytest.raises(UVMDataValidationError, match="allow_difficult=False"):
        VOCDetectionDataset(
            VOCDatasetConfig(
                root=root,
                dataset_name="voc_no_diff",
                split="train",
                classes=("cat",),
                allow_difficult=False,
                preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
            )
        )

    # Missing XML fails unless allow_missing_annotations=True.
    (root / "Annotations/neg.xml").unlink()
    with pytest.raises(UVMDataValidationError, match="Missing VOC annotation XML"):
        VOCDetectionDataset(
            VOCDatasetConfig(
                root=root,
                dataset_name="voc_missing",
                split="train",
                classes=("cat",),
                preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
            )
        )
    ds_allow_missing = VOCDetectionDataset(
        VOCDatasetConfig(
            root=root,
            dataset_name="voc_missing_ok",
            split="train",
            classes=("cat",),
            allow_missing_annotations=True,
            preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
        )
    )
    assert ds_allow_missing[1].annotation.boxes.boxes.shape == (0, 4)

    # XXE/DOCTYPE XML payload rejected safely.
    xxe_root = tmp_path / "voc_xxe"
    _save_png(xxe_root / "JPEGImages/a.png", size_hw=(16, 16), rgb=(1, 2, 3))
    (xxe_root / "ImageSets/Main").mkdir(parents=True, exist_ok=True)
    (xxe_root / "ImageSets/Main/train.txt").write_text("a\n", encoding="utf-8")
    (xxe_root / "Annotations").mkdir(parents=True, exist_ok=True)
    (xxe_root / "Annotations/a.xml").write_text(
        '<!DOCTYPE foo [<!ENTITY xxe "bad">]><annotation></annotation>',
        encoding="utf-8",
    )
    with pytest.raises(UVMDataValidationError):
        VOCDetectionDataset(
            VOCDatasetConfig(
                root=xxe_root,
                dataset_name="voc_xxe",
                split="train",
                classes=("cat",),
                preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
            )
        )

    # EXIF orientation=6 + explicit vocabulary pickle round-trip.
    exif_root = tmp_path / "voc_exif"
    _save_png(
        exif_root / "JPEGImages/rot.png",
        size_hw=(20, 40),
        rgb=(30, 60, 90),
        exif_orientation=6,
    )
    (exif_root / "ImageSets/Main").mkdir(parents=True, exist_ok=True)
    (exif_root / "ImageSets/Main/train.txt").write_text("rot\n", encoding="utf-8")
    # 1-based inclusive [11, 1, 30, 10] -> raw XYXY [10, 0, 30, 10] -> display [10, 10, 20, 30]
    _write_voc_xml(
        exif_root / "Annotations/rot.xml",
        width=40,
        height=20,
        objects=[("cat", (11, 1, 30, 10), 0)],
    )
    vocab = ClassVocabulary(("cat",))
    cfg = VOCDatasetConfig(
        root=exif_root,
        dataset_name="voc_exif",
        split="train",
        vocabulary=vocab,
        preprocessing=VisionImagePreprocessingConfig(
            input_spec=_rgb_spec(),
            exif_annotation_space="raw_pixels",
        ),
    )
    restored_cfg = pickle.loads(pickle.dumps(cfg))
    assert restored_cfg == cfg
    assert restored_cfg.vocabulary == vocab
    with pytest.raises(dataclasses.FrozenInstanceError):
        restored_cfg.vocabulary = ClassVocabulary(("other",))  # type: ignore[misc]

    ds_exif = VOCDetectionDataset(cfg)
    s_exif = ds_exif[0]
    assert s_exif.image.tensor.shape == (3, 40, 20)
    assert torch.allclose(
        s_exif.annotation.boxes.boxes,
        torch.tensor([[10.0, 10.0, 20.0, 30.0]], dtype=torch.float32),
    )


@pytest.mark.unit
def test_voc_discovery_rejects_external_xml_symlink(tmp_path: Path) -> None:
    outside_xml = tmp_path / "outside_secret.xml"
    _write_voc_xml(
        outside_xml,
        width=16,
        height=16,
        objects=[("secret", (2, 2, 10, 10), 0)],
    )

    root = tmp_path / "voc_symlink"
    _save_png(root / "JPEGImages/a.png", size_hw=(16, 16), rgb=(10, 20, 30))
    (root / "ImageSets/Main").mkdir(parents=True, exist_ok=True)
    (root / "ImageSets/Main/train.txt").write_text("a\n", encoding="utf-8")
    _write_voc_xml(
        root / "Annotations/a.xml",
        width=16,
        height=16,
        objects=[("cat", (2, 2, 10, 10), 0)],
    )

    symlink_xml = root / "Annotations/escape.xml"
    try:
        symlink_xml.symlink_to(outside_xml)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Symlink creation unavailable on host: {exc}")

    with pytest.raises(UVMDataValidationError, match="escapes dataset root"):
        VOCDetectionDataset(
            VOCDatasetConfig(
                root=root,
                dataset_name="voc_symlink_escape",
                split="train",
                preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
            )
        )


@pytest.mark.unit
def test_voc_discovery_rejects_resolved_path_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside_xml = tmp_path / "outside_secret.xml"
    _write_voc_xml(
        outside_xml,
        width=16,
        height=16,
        objects=[("secret", (2, 2, 10, 10), 0)],
    )

    root = tmp_path / "voc_resolved_escape"
    _save_png(root / "JPEGImages/a.png", size_hw=(16, 16), rgb=(10, 20, 30))
    (root / "ImageSets/Main").mkdir(parents=True, exist_ok=True)
    (root / "ImageSets/Main/train.txt").write_text("a\n", encoding="utf-8")
    _write_voc_xml(
        root / "Annotations/a.xml",
        width=16,
        height=16,
        objects=[("cat", (2, 2, 10, 10), 0)],
    )
    escape_xml = root / "Annotations/escape.xml"
    escape_xml.write_text("", encoding="utf-8")

    # Explicit vocabulary/classes do not invoke XML directory auto-discovery.
    ds_explicit = VOCDetectionDataset(
        VOCDatasetConfig(
            root=root,
            dataset_name="voc_explicit_with_extra_xml",
            split="train",
            classes=("cat",),
            preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
        )
    )
    assert ds_explicit.vocabulary == ClassVocabulary(("cat",))

    orig_resolve = Path.resolve

    def _patched_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "escape.xml":
            return outside_xml
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _patched_resolve)
    with pytest.raises(UVMDataValidationError, match="escapes dataset root"):
        VOCDetectionDataset(
            VOCDatasetConfig(
                root=root,
                dataset_name="voc_resolved_escape",
                split="train",
                preprocessing=VisionImagePreprocessingConfig(input_spec=_rgb_spec()),
            )
        )
