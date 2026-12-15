"""YOLO ImageFolder classification and normalized CXCYWH object-detection adapters.

Purpose:
    Load YOLO-structured classification (ImageFolder) and object-detection datasets
    (``data.yaml`` or ``images/`` + ``labels/`` + ``classes.txt``) into canonical
    ``AdaptedClassificationSample`` and ``AdaptedDetectionSample`` instances reusing
    C1 I/O, EXIF alignment, transforms, validation, and hashing contracts.

Dependencies:
    ``collections.abc``, ``dataclasses``, ``pathlib``, ``typing``, ``torch``,
    ``uvm.core.*``, ``uvm.vision.*``, ``uvm.data.vision.*``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.schema import ClassVocabulary, validate_finite_float, validate_non_empty_str
from uvm.data.vision.contracts import (
    BaseClassificationVisionDataset,
    BaseDetectionVisionDataset,
    DatasetIndexEntry,
    VisionDatasetConfig,
    VisionTaskKind,
)
from uvm.data.vision.io import (
    load_yaml_mapping,
    normalize_relative_posix_path,
    resolve_safe_path,
    sha256_file,
)
from uvm.vision.annotations import validate_box_tensor
from uvm.vision.core import BoxFormat, CoordinateSystem

DEFAULT_YOLO_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _yolo_cfg_getstate(cfg: YOLODatasetConfig) -> dict[str, Any]:
    state: dict[str, Any] = {}
    for f in fields(cfg):
        val = getattr(cfg, f.name)
        if isinstance(val, ClassVocabulary):
            state[f.name] = ("__uvm_vocab__", val.to_dict())
        else:
            state[f.name] = val
    return state


def _yolo_cfg_setstate(cfg: YOLODatasetConfig, state: dict[str, Any]) -> None:
    for name, val in state.items():
        if isinstance(val, tuple) and len(val) == 2 and val[0] == "__uvm_vocab__":
            val = ClassVocabulary.from_dict(val[1])
        object.__setattr__(cfg, name, val)
    cfg.__post_init__()


@dataclass(frozen=True)
class YOLODatasetConfig(VisionDatasetConfig):
    """Validated immutable configuration for YOLO classification and detection datasets."""

    task_type: VisionTaskKind = "detection"
    data_yaml: str | None = None
    images_dir: str | None = None
    labels_dir: str | None = None
    classes_file: str | None = None
    vocabulary: ClassVocabulary | None = None
    allow_missing_label_files: bool = False
    box_tolerance: float = 0.0
    image_extensions: tuple[str, ...] = DEFAULT_YOLO_IMAGE_EXTENSIONS

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.task_type not in {"classification", "detection"}:
            raise UVMConfigError(
                f"task_type must be 'classification' or 'detection', got {self.task_type!r}."
            )
        norm_yaml = (
            normalize_relative_posix_path(self.data_yaml, label="YOLODatasetConfig.data_yaml")
            if self.data_yaml is not None
            else None
        )
        norm_imgs = (
            normalize_relative_posix_path(self.images_dir, label="YOLODatasetConfig.images_dir")
            if self.images_dir is not None
            else None
        )
        norm_lbls = (
            normalize_relative_posix_path(self.labels_dir, label="YOLODatasetConfig.labels_dir")
            if self.labels_dir is not None
            else None
        )
        norm_cls = (
            normalize_relative_posix_path(self.classes_file, label="YOLODatasetConfig.classes_file")
            if self.classes_file is not None
            else None
        )
        if not isinstance(self.allow_missing_label_files, bool):
            raise UVMConfigError("allow_missing_label_files must be a bool.")
        if self.task_type == "classification" and (
            norm_lbls is not None or self.allow_missing_label_files
        ):
            raise UVMConfigError(
                "labels_dir and allow_missing_label_files are only valid for YOLO detection."
            )
        if self.vocabulary is not None and not isinstance(self.vocabulary, ClassVocabulary):
            raise UVMConfigError(
                f"vocabulary must be ClassVocabulary or None, got {type(self.vocabulary).__name__}."
            )
        tol = validate_finite_float(
            self.box_tolerance,
            "YOLODatasetConfig.box_tolerance",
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

        object.__setattr__(self, "data_yaml", norm_yaml)
        object.__setattr__(self, "images_dir", norm_imgs)
        object.__setattr__(self, "labels_dir", norm_lbls)
        object.__setattr__(self, "classes_file", norm_cls)
        object.__setattr__(self, "box_tolerance", tol)
        object.__setattr__(self, "image_extensions", tuple(cleaned_exts))

    def portable_config_payload(self) -> dict[str, Any]:
        payload = super().portable_config_payload()
        payload.update(
            {
                "task_type": self.task_type,
                "data_yaml": self.data_yaml,
                "images_dir": self.images_dir,
                "labels_dir": self.labels_dir,
                "classes_file": self.classes_file,
                "allow_missing_label_files": self.allow_missing_label_files,
                "box_tolerance": self.box_tolerance,
                "image_extensions": list(self.image_extensions),
            }
        )
        return payload

    def format_config_payload(self) -> dict[str, Any]:
        return {
            "format": "yolo",
            "task_type": self.task_type,
            "data_yaml": self.data_yaml,
            "images_dir": self.images_dir,
            "labels_dir": self.labels_dir,
            "classes_file": self.classes_file,
            "allow_missing_label_files": self.allow_missing_label_files,
            "box_tolerance": self.box_tolerance,
            "image_extensions": list(self.image_extensions),
        }

    def __getstate__(self) -> dict[str, Any]:
        return _yolo_cfg_getstate(self)

    def __setstate__(self, state: dict[str, Any]) -> None:
        _yolo_cfg_setstate(self, state)


def _parse_yaml_names(raw_names: Any, *, context: str) -> ClassVocabulary:
    if isinstance(raw_names, Mapping):
        if not raw_names:
            raise UVMDataValidationError(f"{context}.names mapping cannot be empty.")
        indexed: dict[int, str] = {}
        for k, v in raw_names.items():
            if isinstance(k, bool) or not isinstance(k, int) or k < 0:
                raise UVMDataValidationError(
                    f"{context}.names keys must be contiguous non-negative ints, got {k!r}."
                )
            if k in indexed:
                raise UVMDataValidationError(f"{context}.names duplicate class id {k}.")
            indexed[k] = validate_non_empty_str(v, f"{context}.names[{k}]")
        expected_ids = list(range(len(indexed)))
        if sorted(indexed.keys()) != expected_ids:
            raise UVMDataValidationError(
                f"{context}.names keys must be contiguous 0..{len(indexed) - 1}, "
                f"got {sorted(indexed.keys())}."
            )
        return ClassVocabulary(tuple(indexed[idx] for idx in expected_ids))

    if isinstance(raw_names, Sequence) and not isinstance(raw_names, (str, bytes)):
        if not raw_names:
            raise UVMDataValidationError(f"{context}.names list cannot be empty.")
        cleaned = tuple(
            validate_non_empty_str(item, f"{context}.names[{idx}]")
            for idx, item in enumerate(raw_names)
        )
        return ClassVocabulary(cleaned)

    raise UVMDataValidationError(
        f"{context}.names must be a list or contiguous int mapping, got {type(raw_names).__name__}."
    )


def _load_classes_txt(path: Path) -> ClassVocabulary:
    try:
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    except (OSError, UnicodeDecodeError) as exc:
        raise UVMDataValidationError(f"Failed reading classes file {path.name!r}: {exc}.") from exc
    non_empty = tuple(line for line in lines if line)
    if not non_empty:
        raise UVMDataValidationError(f"YOLO classes file {path.name!r} contains no class names.")
    return ClassVocabulary(non_empty)


def _collect_sorted_images(
    directory: Path,
    *,
    root_resolved: Path,
    extensions: tuple[str, ...],
) -> list[tuple[Path, str]]:
    found: list[tuple[Path, str]] = []
    seen_rel: set[str] = set()
    for item in directory.rglob("*"):
        if not item.is_file():
            continue
        if item.suffix.lower() not in extensions:
            continue
        resolved = item.resolve()
        if not resolved.is_relative_to(root_resolved):
            raise UVMDataValidationError(
                f"Image path {str(item)!r} escapes dataset root {str(root_resolved)!r}."
            )
        rel = resolved.relative_to(root_resolved).as_posix()
        if rel in seen_rel:
            raise UVMDataValidationError(f"Duplicate relative image path {rel!r}.")
        seen_rel.add(rel)
        found.append((resolved, rel))
    found.sort(key=lambda pair: pair[1])
    return found


def _derive_yolo_label_rel(
    img_rel: str,
    *,
    images_prefix_rel: str | None,
    labels_dir_rel: str | None,
) -> str:
    img_pure = Path(img_rel)
    if labels_dir_rel is not None:
        if images_prefix_rel is not None and img_pure.is_relative_to(images_prefix_rel):
            sub_rel = img_pure.relative_to(images_prefix_rel).with_suffix(".txt")
        else:
            sub_rel = Path(img_pure.name).with_suffix(".txt")
        return f"{labels_dir_rel}/{sub_rel.as_posix()}"

    parts = list(img_pure.parts)
    for idx in range(len(parts) - 2, -1, -1):
        if parts[idx] == "images":
            parts[idx] = "labels"
            return Path(*parts).with_suffix(".txt").as_posix()
    return img_pure.with_suffix(".txt").as_posix()


def _parse_yolo_label_file(
    label_path: Path,
    *,
    num_classes: int,
    box_tolerance: float,
    rel_label_path: str,
) -> tuple[tuple[tuple[float, float, float, float], ...], tuple[int, ...]]:
    try:
        raw_lines = label_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise UVMDataValidationError(
            f"Failed reading YOLO label file {rel_label_path!r}: {exc}."
        ) from exc

    boxes: list[tuple[float, float, float, float]] = []
    labels: list[int] = []
    for line_no, raw_line in enumerate(raw_lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        tokens = stripped.split()
        if len(tokens) != 5:
            raise UVMDataValidationError(
                f"Malformed YOLO annotation in {rel_label_path!r} line {line_no}: "
                f"expected 5 tokens (class_id cx cy w h), got {len(tokens)}."
            )
        cls_tok = tokens[0]
        try:
            cls_id = int(cls_tok)
        except ValueError as exc:
            raise UVMDataValidationError(
                f"Invalid YOLO class_id {cls_tok!r} in {rel_label_path!r} line {line_no}."
            ) from exc
        if str(cls_id) != cls_tok.lstrip("+") or cls_id < 0 or cls_id >= num_classes:
            raise UVMDataValidationError(
                f"YOLO class_id {cls_tok!r} out of range [0, {num_classes}) "
                f"in {rel_label_path!r} line {line_no}."
            )
        coords: list[float] = []
        for coord_idx, tok in enumerate(tokens[1:]):
            try:
                val = float(tok)
            except ValueError as exc:
                raise UVMDataValidationError(
                    f"Non-numeric YOLO coordinate {tok!r} at token {coord_idx + 1} "
                    f"in {rel_label_path!r} line {line_no}."
                ) from exc
            if not math.isfinite(val):
                raise UVMDataValidationError(
                    f"Non-finite YOLO coordinate {tok!r} in {rel_label_path!r} line {line_no}."
                )
            coords.append(val)
        boxes.append((coords[0], coords[1], coords[2], coords[3]))
        labels.append(cls_id)

    if boxes:
        validate_box_tensor(
            torch.tensor(boxes, dtype=torch.float64),
            box_format=BoxFormat.CXCYWH,
            coordinate_system=CoordinateSystem.NORMALIZED,
            image_size=None,
            tolerance=box_tolerance,
            label=rel_label_path,
        )
    return tuple(boxes), tuple(labels)


class YOLOClassificationDataset(BaseClassificationVisionDataset):
    """YOLO ImageFolder single-label classification dataset (``<split>/<class>/*``)."""

    def __init__(self, config: YOLODatasetConfig) -> None:
        if not isinstance(config, YOLODatasetConfig):
            raise UVMConfigError(f"Expected YOLODatasetConfig, got {type(config).__name__}.")
        if config.task_type != "classification":
            raise UVMConfigError(
                "YOLOClassificationDataset requires task_type='classification'."
            )
        super().__init__(config)
        root_resolved = self._root_resolved

        manifest_digests: dict[str, str] = {}
        yaml_vocab: ClassVocabulary | None = None
        split_dir_rel: str | None = config.images_dir
        base_root = root_resolved

        if config.data_yaml is not None:
            yaml_path, yaml_rel = resolve_safe_path(
                root_resolved, config.data_yaml, must_exist=True, label="YOLO data.yaml"
            )
            yaml_payload = load_yaml_mapping(yaml_path, label="YOLO data.yaml")
            manifest_digests[yaml_rel] = sha256_file(yaml_path)
            if "path" in yaml_payload and yaml_payload["path"] is not None:
                base_root, _ = resolve_safe_path(
                    root_resolved,
                    str(yaml_payload["path"]),
                    must_exist=True,
                    expect_dir=True,
                    label="data.yaml path",
                )
            if "names" in yaml_payload and yaml_payload["names"] is not None:
                yaml_vocab = _parse_yaml_names(yaml_payload["names"], context=yaml_rel)
            if split_dir_rel is None and config.split in yaml_payload:
                split_dir_rel = normalize_relative_posix_path(
                    str(yaml_payload[config.split]), label=f"data.yaml[{config.split!r}]"
                )

        if split_dir_rel is None:
            split_dir_rel = config.split

        split_dir, _ = resolve_safe_path(
            base_root, split_dir_rel, must_exist=True, expect_dir=True, label="YOLO cls split dir"
        )
        if not split_dir.is_relative_to(root_resolved):
            raise UVMDataValidationError("YOLO split directory escapes dataset root.")

        cls_txt_vocab: ClassVocabulary | None = None
        if config.classes_file is not None:
            cls_path, cls_rel = resolve_safe_path(
                root_resolved, config.classes_file, must_exist=True, label="YOLO classes_file"
            )
            cls_txt_vocab = _load_classes_txt(cls_path)
            manifest_digests[cls_rel] = sha256_file(cls_path)

        subdirs = sorted((p for p in split_dir.iterdir() if p.is_dir()), key=lambda p: p.name)
        if not subdirs:
            raise UVMDataValidationError(
                f"YOLO classification split {split_dir.name!r} contains no class directories."
            )
        discovered_names = tuple(p.name for p in subdirs)

        vocab = config.vocabulary or yaml_vocab or cls_txt_vocab
        if vocab is None:
            vocab = ClassVocabulary(discovered_names)
        else:
            for source_v in (yaml_vocab, cls_txt_vocab):
                if source_v is not None and source_v != vocab:
                    raise UVMConfigError(
                        "Explicit YOLO classification vocabulary conflicts with config file."
                    )

        entries: list[DatasetIndexEntry] = []
        sample_idx = 0
        for class_dir in subdirs:
            try:
                lbl_idx = vocab.index_for(class_dir.name)
            except UVMConfigError as exc:
                raise UVMDataValidationError(
                    f"Unknown YOLO classification directory {class_dir.name!r} not in vocabulary."
                ) from exc
            imgs = _collect_sorted_images(
                class_dir, root_resolved=root_resolved, extensions=config.image_extensions
            )
            for img_path, img_rel in imgs:
                entries.append(
                    DatasetIndexEntry(
                        sample_index=sample_idx,
                        rel_image_path=img_rel,
                        file_size_bytes=int(img_path.stat().st_size),
                        image_id=img_rel,
                        label=lbl_idx,
                        metadata_items=(("class_name", class_dir.name),),
                    )
                )
                sample_idx += 1

        self._finalize_index(
            adapter_name="yolo_classification",
            task_type="classification",
            vocabulary=vocab,
            entries=tuple(entries),
            manifest_digests=manifest_digests,
            format_config_payload=config.format_config_payload(),
            box_tolerance=config.box_tolerance,
        )


class YOLODetectionDataset(BaseDetectionVisionDataset):
    """YOLO object-detection dataset reading normalized ``class_id cx cy w h`` labels."""

    def __init__(self, config: YOLODatasetConfig) -> None:
        if not isinstance(config, YOLODatasetConfig):
            raise UVMConfigError(f"Expected YOLODatasetConfig, got {type(config).__name__}.")
        if config.task_type != "detection":
            raise UVMConfigError("YOLODetectionDataset requires task_type='detection'.")
        super().__init__(config)
        root_resolved = self._root_resolved

        manifest_digests: dict[str, str] = {}
        yaml_vocab: ClassVocabulary | None = None
        base_root = root_resolved
        yaml_split_entry: Any = None

        if config.data_yaml is not None:
            yaml_path, yaml_rel = resolve_safe_path(
                root_resolved, config.data_yaml, must_exist=True, label="YOLO data.yaml"
            )
            yaml_payload = load_yaml_mapping(yaml_path, label="YOLO data.yaml")
            manifest_digests[yaml_rel] = sha256_file(yaml_path)
            if "path" in yaml_payload and yaml_payload["path"] is not None:
                base_root, _ = resolve_safe_path(
                    root_resolved,
                    str(yaml_payload["path"]),
                    must_exist=True,
                    expect_dir=True,
                    label="data.yaml path",
                )
            if "names" in yaml_payload and yaml_payload["names"] is not None:
                yaml_vocab = _parse_yaml_names(yaml_payload["names"], context=yaml_rel)
            if config.split in yaml_payload:
                yaml_split_entry = yaml_payload[config.split]
            elif config.images_dir is None:
                raise UVMDataValidationError(
                    f"Split {config.split!r} not found in {yaml_rel!r}."
                )

        cls_txt_vocab: ClassVocabulary | None = None
        if config.classes_file is not None:
            cls_path, cls_rel = resolve_safe_path(
                root_resolved, config.classes_file, must_exist=True, label="YOLO classes_file"
            )
            cls_txt_vocab = _load_classes_txt(cls_path)
            manifest_digests[cls_rel] = sha256_file(cls_path)

        vocab = config.vocabulary or yaml_vocab or cls_txt_vocab
        if vocab is None:
            raise UVMConfigError(
                "YOLODetectionDataset requires ClassVocabulary via vocabulary, data_yaml, or "
                "classes_file."
            )
        for source_v in (yaml_vocab, cls_txt_vocab):
            if source_v is not None and source_v != vocab:
                raise UVMConfigError(
                    "Explicit YOLO detection vocabulary conflicts with data.yaml / classes_file."
                )

        images_prefix_rel: str | None = config.images_dir
        discovered_images: list[tuple[Path, str]] = []
        if config.images_dir is not None:
            img_dir_abs, images_prefix_rel = resolve_safe_path(
                root_resolved,
                config.images_dir,
                must_exist=True,
                expect_dir=True,
                label="YOLO images_dir",
            )
            discovered_images = _collect_sorted_images(
                img_dir_abs, root_resolved=root_resolved, extensions=config.image_extensions
            )
        elif yaml_split_entry is not None:
            split_targets = (
                list(yaml_split_entry)
                if isinstance(yaml_split_entry, Sequence)
                and not isinstance(yaml_split_entry, (str, bytes))
                else [yaml_split_entry]
            )
            seen_rel: set[str] = set()
            for target_item in split_targets:
                target_str = validate_non_empty_str(target_item, "data.yaml split target")
                resolved_target, _ = resolve_safe_path(
                    base_root, target_str, must_exist=False, label="YOLO split target"
                )
                if not resolved_target.exists():
                    raise UVMDataValidationError(
                        f"YOLO split target not found inside dataset root: {target_str!r}."
                    )
                if resolved_target.is_dir():
                    if len(split_targets) == 1:
                        images_prefix_rel = resolved_target.relative_to(root_resolved).as_posix()
                    for img_abs, img_rel in _collect_sorted_images(
                        resolved_target,
                        root_resolved=root_resolved,
                        extensions=config.image_extensions,
                    ):
                        if img_rel in seen_rel:
                            raise UVMDataValidationError(
                                f"Duplicate image {img_rel!r} across YOLO split targets."
                            )
                        seen_rel.add(img_rel)
                        discovered_images.append((img_abs, img_rel))
                elif resolved_target.is_file() and resolved_target.suffix.lower() == ".txt":
                    list_rel = resolved_target.relative_to(root_resolved).as_posix()
                    manifest_digests[list_rel] = sha256_file(resolved_target)
                    for line in resolved_target.read_text(encoding="utf-8").splitlines():
                        cleaned = line.strip()
                        if not cleaned:
                            continue
                        img_abs, _ = resolve_safe_path(
                            base_root, cleaned, must_exist=True, label="YOLO split image entry"
                        )
                        img_rel = img_abs.relative_to(root_resolved).as_posix()
                        if img_rel in seen_rel:
                            raise UVMDataValidationError(
                                f"Duplicate image {img_rel!r} in YOLO split file {list_rel!r}."
                            )
                        seen_rel.add(img_rel)
                        discovered_images.append((img_abs, img_rel))
                else:
                    raise UVMDataValidationError(
                        f"Unsupported YOLO split target {target_str!r}; expected directory or .txt."
                    )
            discovered_images.sort(key=lambda pair: pair[1])
        else:
            default_img_rel = f"images/{config.split}"
            img_dir_abs, images_prefix_rel = resolve_safe_path(
                root_resolved,
                default_img_rel,
                must_exist=True,
                expect_dir=True,
                label="YOLO default images dir",
            )
            discovered_images = _collect_sorted_images(
                img_dir_abs, root_resolved=root_resolved, extensions=config.image_extensions
            )

        if not discovered_images:
            raise UVMDataValidationError(
                f"YOLO detection split {config.split!r} contains no matching image files."
            )

        labels_dir_rel = config.labels_dir
        if labels_dir_rel is None and config.images_dir is not None and config.data_yaml is None:
            # Explicit images_dir without data_yaml defaults cleanly to labels/<split> if present.
            default_lbl_dir = root_resolved / "labels" / config.split
            if default_lbl_dir.is_dir():
                labels_dir_rel = f"labels/{config.split}"

        # Reject duplicate stems inside the same split to prevent silent label collisions.
        seen_label_rels: set[str] = set()
        entries: list[DatasetIndexEntry] = []
        for idx, (img_abs, img_rel) in enumerate(discovered_images):
            lbl_rel = _derive_yolo_label_rel(
                img_rel, images_prefix_rel=images_prefix_rel, labels_dir_rel=labels_dir_rel
            )
            if lbl_rel in seen_label_rels:
                raise UVMDataValidationError(
                    f"Multiple YOLO images map to duplicate label file {lbl_rel!r}."
                )
            seen_label_rels.add(lbl_rel)
            lbl_abs, lbl_rel_clean = resolve_safe_path(
                root_resolved, lbl_rel, must_exist=False, label="YOLO label file"
            )
            if lbl_abs.is_file():
                manifest_digests[lbl_rel_clean] = sha256_file(lbl_abs)
                boxes, lbls = _parse_yolo_label_file(
                    lbl_abs,
                    num_classes=vocab.num_classes,
                    box_tolerance=config.box_tolerance,
                    rel_label_path=lbl_rel_clean,
                )
            elif config.allow_missing_label_files:
                boxes = ()
                lbls = ()
            else:
                raise UVMDataValidationError(
                    f"Missing YOLO label file {lbl_rel_clean!r} for image {img_rel!r} "
                    "(set allow_missing_label_files=True to treat missing files as negative)."
                )

            entries.append(
                DatasetIndexEntry(
                    sample_index=idx,
                    rel_image_path=img_rel,
                    file_size_bytes=int(img_abs.stat().st_size),
                    image_id=img_rel,
                    recorded_size=None,
                    boxes=boxes,
                    box_format=BoxFormat.CXCYWH.value,
                    coordinate_system=CoordinateSystem.NORMALIZED.value,
                    labels=lbls,
                    is_difficult=(False,) * len(boxes),
                    is_crowd=(False,) * len(boxes),
                )
            )

        self._finalize_index(
            adapter_name="yolo_detection",
            task_type="detection",
            vocabulary=vocab,
            entries=tuple(entries),
            manifest_digests=manifest_digests,
            format_config_payload=config.format_config_payload(),
            box_tolerance=config.box_tolerance,
        )


__all__ = [
    "DEFAULT_YOLO_IMAGE_EXTENSIONS",
    "YOLOClassificationDataset",
    "YOLODatasetConfig",
    "YOLODetectionDataset",
]
