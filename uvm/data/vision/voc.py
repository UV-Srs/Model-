"""Pascal VOC XML object-detection dataset adapter.

Purpose:
    Load Pascal VOCdevkit XML object-detection datasets (``ImageSets/Main/<split>.txt``,
    ``JPEGImages/``, ``Annotations/*.xml``) with split-stable vocabulary construction,
    default 1-based inclusive to zero-based half-open ``XYXY`` conversion, optional
    zero-based compatibility mode, ``<difficult>`` flag handling, XXE/DTD-safe XML
    parsing, and C1 EXIF / hashing / worker contracts.

Dependencies:
    ``collections.abc``, ``dataclasses``, ``pathlib``, ``typing``, ``xml.etree.ElementTree``,
    ``torch``, ``uvm.core.*``, ``uvm.vision.*``, ``uvm.data.vision.*``.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.schema import (
    ClassVocabulary,
    validate_finite_float,
    validate_non_empty_str,
)
from uvm.data.vision.contracts import (
    BaseDetectionVisionDataset,
    DatasetIndexEntry,
    VisionDatasetConfig,
)
from uvm.data.vision.io import (
    normalize_relative_posix_path,
    parse_safe_xml_file,
    resolve_safe_path,
    sha256_file,
)
from uvm.vision.annotations import validate_box_tensor
from uvm.vision.core import BoxFormat, CoordinateSystem

PASCAL_VOC_CLASSES: tuple[str, ...] = (
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
)
DEFAULT_VOC_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp")


@dataclass(frozen=True)
class VOCDatasetConfig(VisionDatasetConfig):
    """Validated immutable configuration for Pascal VOC XML object-detection datasets."""

    split_file: str | None = None
    images_dir: str = "JPEGImages"
    annotations_dir: str = "Annotations"
    vocabulary: ClassVocabulary | None = None
    classes: tuple[str, ...] | None = None
    one_based_coordinates: bool = True
    allow_difficult: bool = True
    allow_missing_annotations: bool = False
    box_tolerance: float = 0.0
    image_extensions: tuple[str, ...] = DEFAULT_VOC_IMAGE_EXTENSIONS

    def __post_init__(self) -> None:
        super().__post_init__()
        split_rel = (
            f"ImageSets/Main/{self.split}.txt" if self.split_file is None else self.split_file
        )
        norm_split = normalize_relative_posix_path(split_rel, label="VOCDatasetConfig.split_file")
        norm_imgs = normalize_relative_posix_path(
            self.images_dir, label="VOCDatasetConfig.images_dir"
        )
        norm_anns = normalize_relative_posix_path(
            self.annotations_dir, label="VOCDatasetConfig.annotations_dir"
        )
        if self.vocabulary is not None and self.classes is not None:
            raise UVMConfigError(
                "Pass either 'vocabulary' or 'classes' in VOCDatasetConfig, not both."
            )
        if self.vocabulary is not None and not isinstance(self.vocabulary, ClassVocabulary):
            raise UVMConfigError(
                f"vocabulary must be ClassVocabulary or None, got {type(self.vocabulary).__name__}."
            )
        cleaned_classes: tuple[str, ...] | None = None
        if self.classes is not None:
            if isinstance(self.classes, (str, bytes)) or not isinstance(self.classes, Sequence):
                raise UVMConfigError("VOCDatasetConfig.classes must be a non-empty sequence.")
            # Validate via ClassVocabulary to forbid blanks/duplicates consistently.
            cleaned_classes = ClassVocabulary(self.classes).classes
        for flag_name, flag_val in (
            ("one_based_coordinates", self.one_based_coordinates),
            ("allow_difficult", self.allow_difficult),
            ("allow_missing_annotations", self.allow_missing_annotations),
        ):
            if not isinstance(flag_val, bool):
                raise UVMConfigError(f"{flag_name} must be a bool.")
        tol = validate_finite_float(
            self.box_tolerance,
            "VOCDatasetConfig.box_tolerance",
            min_value=0.0,
            strictly_greater=False,
        )
        if isinstance(self.image_extensions, (str, bytes)) or not isinstance(
            self.image_extensions, Sequence
        ):
            raise UVMConfigError("image_extensions must be a non-empty sequence of extensions.")
        cleaned_exts: list[str] = []
        for idx, ext in enumerate(self.image_extensions):
            e = validate_non_empty_str(ext, f"image_extensions[{idx}]").lower()
            if not e.startswith("."):
                raise UVMConfigError(
                    f"image_extensions[{idx}] must start with '.', got {ext!r}."
                )
            if e not in cleaned_exts:
                cleaned_exts.append(e)
        if not cleaned_exts:
            raise UVMConfigError("image_extensions must contain at least one extension.")

        object.__setattr__(self, "split_file", norm_split)
        object.__setattr__(self, "images_dir", norm_imgs)
        object.__setattr__(self, "annotations_dir", norm_anns)
        object.__setattr__(self, "classes", cleaned_classes)
        object.__setattr__(self, "box_tolerance", tol)
        object.__setattr__(self, "image_extensions", tuple(cleaned_exts))

    def portable_config_payload(self) -> dict[str, Any]:
        payload = super().portable_config_payload()
        payload.update(
            {
                "split_file": self.split_file,
                "images_dir": self.images_dir,
                "annotations_dir": self.annotations_dir,
                "one_based_coordinates": self.one_based_coordinates,
                "allow_difficult": self.allow_difficult,
                "allow_missing_annotations": self.allow_missing_annotations,
                "box_tolerance": self.box_tolerance,
                "image_extensions": list(self.image_extensions),
            }
        )
        return payload

    def format_config_payload(self) -> dict[str, Any]:
        return {
            "format": "voc",
            "split_file": self.split_file,
            "images_dir": self.images_dir,
            "annotations_dir": self.annotations_dir,
            "one_based_coordinates": self.one_based_coordinates,
            "allow_difficult": self.allow_difficult,
            "allow_missing_annotations": self.allow_missing_annotations,
            "box_tolerance": self.box_tolerance,
            "image_extensions": list(self.image_extensions),
        }

    def __getstate__(self) -> dict[str, Any]:
        state: dict[str, Any] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            state[f.name] = (
                ("__uvm_vocab__", val.to_dict()) if isinstance(val, ClassVocabulary) else val
            )
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        for name, val in state.items():
            if isinstance(val, tuple) and len(val) == 2 and val[0] == "__uvm_vocab__":
                val = ClassVocabulary.from_dict(val[1])
            object.__setattr__(self, name, val)
        self.__post_init__()


def _xml_child_text(parent: ET.Element, tag: str, *, context: str) -> str:
    node = parent.find(tag)
    if node is None or node.text is None or not node.text.strip():
        raise UVMDataValidationError(f"{context} missing required non-empty <{tag}>.")
    return node.text.strip()


def _xml_positive_int(parent: ET.Element, tag: str, *, context: str) -> int:
    raw = _xml_child_text(parent, tag, context=context)
    try:
        val = int(raw)
    except ValueError as exc:
        raise UVMDataValidationError(
            f"{context}.<{tag}> must be positive int, got {raw!r}."
        ) from exc
    if val <= 0:
        raise UVMDataValidationError(f"{context}.<{tag}> must be >= 1, got {val}.")
    return val


def _xml_finite_float(parent: ET.Element, tag: str, *, context: str) -> float:
    raw = _xml_child_text(parent, tag, context=context)
    try:
        val = float(raw)
    except ValueError as exc:
        raise UVMDataValidationError(f"{context}.<{tag}> must be numeric, got {raw!r}.") from exc
    if not math.isfinite(val):
        raise UVMDataValidationError(f"{context}.<{tag}> must be finite, got {raw!r}.")
    return val


def _parse_voc_difficult(obj_elem: ET.Element, *, context: str) -> bool:
    diff_node = obj_elem.find("difficult")
    if diff_node is None or diff_node.text is None or not diff_node.text.strip():
        return False
    raw = diff_node.text.strip()
    if raw == "0":
        return False
    if raw == "1":
        return True
    raise UVMDataValidationError(f"{context}.<difficult> must be '0' or '1', got {raw!r}.")


def _discover_voc_vocabulary(
    root_resolved: Path, anns_dir_abs: Path, anns_dir_rel: str
) -> ClassVocabulary:
    xml_files = sorted(anns_dir_abs.rglob("*.xml"), key=lambda p: p.as_posix())
    if not xml_files:
        raise UVMDataValidationError(
            f"Cannot discover VOC vocabulary: no XML files found in {anns_dir_abs.name!r}."
        )
    names: set[str] = set()
    for xml_path in xml_files:
        rel_inside_anns = xml_path.relative_to(anns_dir_abs).as_posix()
        safe_xml_path, xml_rel = resolve_safe_path(
            root_resolved,
            f"{anns_dir_rel}/{rel_inside_anns}",
            must_exist=True,
            label="VOC discovery XML",
        )
        root_elem = parse_safe_xml_file(safe_xml_path, label=f"VOC discovery XML {xml_rel}")
        if root_elem.tag != "annotation":
            raise UVMDataValidationError(
                f"VOC XML {xml_rel!r} root tag must be 'annotation', got {root_elem.tag!r}."
            )
        for obj_idx, obj in enumerate(root_elem.findall("object")):
            names.add(_xml_child_text(obj, "name", context=f"{xml_rel} object[{obj_idx}]"))
    if not names:
        raise UVMDataValidationError(
            "Cannot automatically discover VOC vocabulary because all XML annotations are empty; "
            "pass explicit 'vocabulary' or 'classes'."
        )
    return ClassVocabulary(tuple(sorted(names)))


def _resolve_voc_image(
    root_resolved: Path,
    images_dir_rel: str,
    stem_or_rel: str,
    *,
    extensions: tuple[str, ...],
) -> tuple[Path, str]:
    pure = Path(stem_or_rel)
    if pure.suffix.lower() in extensions:
        return resolve_safe_path(
            root_resolved, f"{images_dir_rel}/{stem_or_rel}", must_exist=True, label="VOC image"
        )
    matches: list[tuple[Path, str]] = []
    for ext in extensions:
        cand_abs, cand_rel = resolve_safe_path(
            root_resolved,
            f"{images_dir_rel}/{stem_or_rel}{ext}",
            must_exist=False,
            label="VOC image",
        )
        if cand_abs.is_file():
            matches.append((cand_abs, cand_rel))
    if not matches:
        raise UVMDataValidationError(
            f"Missing VOC image for entry {stem_or_rel!r} inside {images_dir_rel!r} "
            f"(checked extensions {extensions})."
        )
    if len(matches) > 1:
        raise UVMDataValidationError(
            f"Ambiguous VOC image for {stem_or_rel!r}: found multiple matching files "
            f"{[m[1] for m in matches]!r}."
        )
    return matches[0]


class VOCDetectionDataset(BaseDetectionVisionDataset):
    """Object-detection dataset loader for Pascal VOCdevkit XML annotations."""

    def __init__(self, config: VOCDatasetConfig) -> None:
        if not isinstance(config, VOCDatasetConfig):
            raise UVMConfigError(f"Expected VOCDatasetConfig, got {type(config).__name__}.")
        super().__init__(config)
        root_resolved = self._root_resolved
        assert config.split_file is not None

        split_path, split_rel = resolve_safe_path(
            root_resolved, config.split_file, must_exist=True, label="VOC split file"
        )
        images_dir_abs, images_dir_rel = resolve_safe_path(
            root_resolved,
            config.images_dir,
            must_exist=True,
            expect_dir=True,
            label="VOC images_dir",
        )
        _ = images_dir_abs
        anns_dir_abs, anns_dir_rel = resolve_safe_path(
            root_resolved,
            config.annotations_dir,
            must_exist=True,
            expect_dir=True,
            label="VOC annotations_dir",
        )

        split_entries: list[str] = []
        seen_stems: set[str] = set()
        split_lines = split_path.read_text(encoding="utf-8").splitlines()
        for line_no, raw_line in enumerate(split_lines, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            tokens = stripped.split()
            if len(tokens) != 1:
                raise UVMDataValidationError(
                    f"VOC split file {split_rel!r} line {line_no} must contain exactly one image "
                    f"ID/stem, got {tokens!r}."
                )
            stem = normalize_relative_posix_path(tokens[0], label=f"{split_rel} line {line_no}")
            if stem in seen_stems:
                raise UVMDataValidationError(
                    f"Duplicate entry {stem!r} in VOC split file {split_rel!r}."
                )
            seen_stems.add(stem)
            split_entries.append(stem)

        if not split_entries:
            raise UVMDataValidationError(f"VOC split file {split_rel!r} is empty.")

        if config.vocabulary is not None:
            vocab = config.vocabulary
        elif config.classes is not None:
            vocab = ClassVocabulary(config.classes)
        else:
            vocab = _discover_voc_vocabulary(root_resolved, anns_dir_abs, anns_dir_rel)

        manifest_digests: dict[str, str] = {split_rel: sha256_file(split_path)}
        entries: list[DatasetIndexEntry] = []

        for idx, stem in enumerate(split_entries):
            img_abs, img_rel = _resolve_voc_image(
                root_resolved, images_dir_rel, stem, extensions=config.image_extensions
            )
            xml_rel_candidate = f"{anns_dir_rel}/{Path(stem).with_suffix('.xml').as_posix()}"
            xml_abs, xml_rel = resolve_safe_path(
                root_resolved, xml_rel_candidate, must_exist=False, label="VOC annotation XML"
            )
            if not xml_abs.is_file():
                if config.allow_missing_annotations:
                    entries.append(
                        DatasetIndexEntry(
                            sample_index=idx,
                            rel_image_path=img_rel,
                            file_size_bytes=int(img_abs.stat().st_size),
                            image_id=stem,
                            recorded_size=None,
                            boxes=(),
                            box_format=BoxFormat.XYXY.value,
                            coordinate_system=CoordinateSystem.ABSOLUTE.value,
                            labels=(),
                            is_difficult=(),
                            is_crowd=(),
                        )
                    )
                    continue
                raise UVMDataValidationError(
                    f"Missing VOC annotation XML {xml_rel!r} for split entry {stem!r}."
                )

            manifest_digests[xml_rel] = sha256_file(xml_abs)
            root_elem = parse_safe_xml_file(xml_abs, label=f"VOC XML {xml_rel!r}")
            if root_elem.tag != "annotation":
                raise UVMDataValidationError(
                    f"VOC XML {xml_rel!r} root tag must be 'annotation', got {root_elem.tag!r}."
                )
            size_elem = root_elem.find("size")
            if size_elem is None:
                raise UVMDataValidationError(
                    f"VOC XML {xml_rel!r} missing required <size> element."
                )
            w_val = _xml_positive_int(size_elem, "width", context=f"{xml_rel}.size")
            h_val = _xml_positive_int(size_elem, "height", context=f"{xml_rel}.size")
            rec_hw = (h_val, w_val)

            boxes_list: list[tuple[float, float, float, float]] = []
            labels_list: list[int] = []
            diff_list: list[bool] = []

            for obj_idx, obj_elem in enumerate(root_elem.findall("object")):
                ctx = f"{xml_rel} object[{obj_idx}]"
                cls_name = _xml_child_text(obj_elem, "name", context=ctx)
                try:
                    cls_idx = vocab.index_for(cls_name)
                except UVMConfigError as exc:
                    raise UVMDataValidationError(
                        f"{ctx} class {cls_name!r} is not in VOC ClassVocabulary."
                    ) from exc

                is_diff = _parse_voc_difficult(obj_elem, context=ctx)
                if is_diff and not config.allow_difficult:
                    raise UVMDataValidationError(
                        f"{ctx} marks difficult=1 while allow_difficult=False."
                    )

                bndbox = obj_elem.find("bndbox")
                if bndbox is None:
                    raise UVMDataValidationError(f"{ctx} missing required <bndbox> element.")
                xmin = _xml_finite_float(bndbox, "xmin", context=f"{ctx}.bndbox")
                ymin = _xml_finite_float(bndbox, "ymin", context=f"{ctx}.bndbox")
                xmax = _xml_finite_float(bndbox, "xmax", context=f"{ctx}.bndbox")
                ymax = _xml_finite_float(bndbox, "ymax", context=f"{ctx}.bndbox")

                tol = config.box_tolerance
                if config.one_based_coordinates:
                    if (
                        xmin < 1.0 - tol
                        or ymin < 1.0 - tol
                        or xmax < xmin
                        or ymax < ymin
                        or xmax > float(w_val) + tol
                        or ymax > float(h_val) + tol
                    ):
                        raise UVMDataValidationError(
                            f"{ctx} invalid 1-based inclusive VOC box "
                            f"{(xmin, ymin, xmax, ymax)} for size (H={h_val}, W={w_val}, "
                            f"tolerance={tol})."
                        )
                    canonical_box = (xmin - 1.0, ymin - 1.0, xmax, ymax)
                else:
                    if (
                        xmin < -tol
                        or ymin < -tol
                        or xmax <= xmin
                        or ymax <= ymin
                        or xmax > float(w_val) + tol
                        or ymax > float(h_val) + tol
                    ):
                        raise UVMDataValidationError(
                            f"{ctx} invalid 0-based XYXY VOC box {(xmin, ymin, xmax, ymax)} "
                            f"for size (H={h_val}, W={w_val}, tolerance={tol})."
                        )
                    canonical_box = (xmin, ymin, xmax, ymax)

                boxes_list.append(canonical_box)
                labels_list.append(cls_idx)
                diff_list.append(is_diff)

            if boxes_list:
                validate_box_tensor(
                    torch.tensor(boxes_list, dtype=torch.float64),
                    box_format=BoxFormat.XYXY,
                    coordinate_system=CoordinateSystem.ABSOLUTE,
                    image_size=rec_hw,
                    tolerance=config.box_tolerance,
                    label=xml_rel,
                )

            entries.append(
                DatasetIndexEntry(
                    sample_index=idx,
                    rel_image_path=img_rel,
                    file_size_bytes=int(img_abs.stat().st_size),
                    image_id=stem,
                    recorded_size=rec_hw,
                    boxes=tuple(boxes_list),
                    box_format=BoxFormat.XYXY.value,
                    coordinate_system=CoordinateSystem.ABSOLUTE.value,
                    labels=tuple(labels_list),
                    is_difficult=tuple(diff_list),
                    is_crowd=(False,) * len(boxes_list),
                )
            )

        self._finalize_index(
            adapter_name="voc_detection",
            task_type="detection",
            vocabulary=vocab,
            entries=tuple(entries),
            manifest_digests=manifest_digests,
            format_config_payload=config.format_config_payload(),
            box_tolerance=config.box_tolerance,
        )


__all__ = [
    "DEFAULT_VOC_IMAGE_EXTENSIONS",
    "PASCAL_VOC_CLASSES",
    "VOCDatasetConfig",
    "VOCDetectionDataset",
]
