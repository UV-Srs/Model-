"""Vision dataset format conversion, capability validation, and loss reporting.

Purpose:
    Convert validated UVM Vision datasets across ``uvm_native``, ``yolo``,
    ``coco``, ``voc``, and ``imagefolder`` formats with explicit capability
    checks, exact coordinate conversions, strict fail-loud defaults, and
    explicitly opt-in lossy reporting.

Public Interfaces:
    - ``VisionDatasetFormat``
    - ``SUPPORTED_VISION_FORMATS``
    - ``ConversionMode``
    - ``FormatCapabilities``
    - ``FORMAT_CAPABILITIES``
    - ``DatasetConversionReport``
    - ``convert_vision_dataset``

Dependencies:
    ``collections.abc``, ``dataclasses``, ``json``, ``pathlib``, ``shutil``,
    ``types``, ``typing``, ``xml.etree.ElementTree``, ``torch``, ``yaml``,
    ``uvm.core.*``, ``uvm.vision.*``, ``uvm.data.vision.*``.
"""

from __future__ import annotations

import json
import math
import shutil
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import torch
import yaml  # type: ignore[import-untyped]

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.schema import ClassVocabulary, validate_non_empty_str
from uvm.data.vision.coco import COCODatasetConfig, COCODetectionDataset
from uvm.data.vision.contracts import BaseVisionDataset, VisionTaskKind
from uvm.data.vision.io import (
    inspect_image_header,
    load_json_mapping,
    normalize_relative_posix_path,
    resolve_safe_path,
    sha256_file,
)
from uvm.data.vision.native import (
    UVM_NATIVE_FORMAT_NAME,
    UVMNativeClassificationDataset,
    UVMNativeDetectionDataset,
)
from uvm.data.vision.voc import VOCDetectionDataset
from uvm.data.vision.yolo import YOLOClassificationDataset, YOLODetectionDataset
from uvm.vision.annotations import convert_box_format, denormalize_boxes, normalize_boxes
from uvm.vision.core import BoxFormat, CoordinateSystem, parse_box_format, parse_coordinate_system

VisionDatasetFormat = Literal["uvm_native", "yolo", "coco", "voc", "imagefolder"]
SUPPORTED_VISION_FORMATS: tuple[VisionDatasetFormat, ...] = (
    "uvm_native",
    "yolo",
    "coco",
    "voc",
    "imagefolder",
)
ConversionMode = Literal["strict", "explicitly_lossy"]


@dataclass(frozen=True)
class FormatCapabilities:
    """Explicit capability declaration for a supported Vision dataset format."""

    format_name: VisionDatasetFormat
    supported_tasks: frozenset[VisionTaskKind]
    supports_empty_images: bool
    supports_is_difficult: bool
    supports_is_crowd: bool
    supports_annotation_ids: bool
    supports_extra_metadata: bool
    supports_non_contiguous_category_ids: bool
    supports_segmentation: bool


FORMAT_CAPABILITIES: Mapping[VisionDatasetFormat, FormatCapabilities] = MappingProxyType(
    {
        "uvm_native": FormatCapabilities(
            format_name="uvm_native",
            supported_tasks=frozenset(
                {"classification", "detection", "semantic_segmentation", "regression", "counting"}
            ),
            supports_empty_images=True,
            supports_is_difficult=True,
            supports_is_crowd=True,
            supports_annotation_ids=True,
            supports_extra_metadata=True,
            supports_non_contiguous_category_ids=False,
            supports_segmentation=True,
        ),
        "coco": FormatCapabilities(
            format_name="coco",
            supported_tasks=frozenset({"detection"}),
            supports_empty_images=True,
            supports_is_difficult=False,
            supports_is_crowd=True,
            supports_annotation_ids=True,
            supports_extra_metadata=True,
            supports_non_contiguous_category_ids=True,
            supports_segmentation=True,
        ),
        "voc": FormatCapabilities(
            format_name="voc",
            supported_tasks=frozenset({"detection"}),
            supports_empty_images=True,
            supports_is_difficult=True,
            supports_is_crowd=False,
            supports_annotation_ids=False,
            supports_extra_metadata=False,
            supports_non_contiguous_category_ids=False,
            supports_segmentation=False,
        ),
        "yolo": FormatCapabilities(
            format_name="yolo",
            supported_tasks=frozenset({"classification", "detection"}),
            supports_empty_images=True,
            supports_is_difficult=False,
            supports_is_crowd=False,
            supports_annotation_ids=False,
            supports_extra_metadata=False,
            supports_non_contiguous_category_ids=False,
            supports_segmentation=False,
        ),
        "imagefolder": FormatCapabilities(
            format_name="imagefolder",
            supported_tasks=frozenset({"classification"}),
            supports_empty_images=False,
            supports_is_difficult=False,
            supports_is_crowd=False,
            supports_annotation_ids=False,
            supports_extra_metadata=False,
            supports_non_contiguous_category_ids=False,
            supports_segmentation=False,
        ),
    }
)


@dataclass(frozen=True)
class DatasetConversionReport:
    """Immutable audit report summarizing a completed Vision dataset conversion."""

    source_format: VisionDatasetFormat
    target_format: VisionDatasetFormat
    source_task_type: VisionTaskKind
    target_task_type: VisionTaskKind
    conversion_mode: ConversionMode
    split: str
    num_images: int
    num_annotations: int
    dropped_fields: tuple[str, ...]
    remapped_category_ids: Mapping[int, int]
    skipped_annotations: int
    warnings: tuple[str, ...]
    information_loss_occurred: bool
    target_root: Path
    vocabulary: ClassVocabulary


@dataclass(frozen=True)
class _CanonicalSample:
    sample_index: int
    image_abs: Path
    rel_image_path: str
    image_id: str | int | None
    image_size_hw: tuple[int, int] | None
    label: int | None
    boxes_xyxy_abs: tuple[tuple[float, float, float, float], ...]
    labels: tuple[int, ...]
    is_difficult: tuple[bool, ...]
    is_crowd: tuple[bool, ...]
    annotation_ids: tuple[int | str, ...]
    has_segmentation: bool
    metadata: dict[str, Any]


@dataclass(frozen=True)
class _CanonicalDataset:
    source_format: VisionDatasetFormat
    task_type: VisionTaskKind
    dataset_name: str
    split: str
    vocabulary: ClassVocabulary
    samples: tuple[_CanonicalSample, ...]
    source_root: Path
    category_id_by_contiguous: Mapping[int, int]
    has_non_contiguous_category_ids: bool


def _infer_source_format(dataset: BaseVisionDataset) -> VisionDatasetFormat:
    if isinstance(dataset, (UVMNativeClassificationDataset, UVMNativeDetectionDataset)):
        return "uvm_native"
    if isinstance(dataset, YOLOClassificationDataset):
        return "imagefolder" if dataset.adapter_name == "imagefolder" else "yolo"
    if isinstance(dataset, YOLODetectionDataset):
        return "yolo"
    if isinstance(dataset, COCODetectionDataset):
        return "coco"
    if isinstance(dataset, VOCDetectionDataset):
        return "voc"
    name = dataset.adapter_name
    if name in SUPPORTED_VISION_FORMATS:
        return name
    raise UVMConfigError(
        f"Cannot infer source format for dataset adapter {type(dataset).__name__} "
        f"(adapter_name={name!r}); pass source_format explicitly."
    )


def _extract_coco_extra_metadata(
    dataset: COCODetectionDataset,
) -> tuple[dict[int, int], bool, dict[Any, tuple[list[int | str], bool]]]:
    """Read raw COCO JSON via safe path resolution to preserve category/ann IDs & seg flags."""
    cfg = dataset.config
    if not isinstance(cfg, COCODatasetConfig) or cfg.annotation_file is None:
        raise UVMConfigError("COCODetectionDataset missing COCODatasetConfig.annotation_file.")
    ann_rel = cfg.annotation_file
    ann_path, _ = resolve_safe_path(
        dataset._root_resolved, ann_rel, must_exist=True, label="COCO annotation_file"
    )
    payload = load_json_mapping(ann_path, label="COCO annotation_file")
    vocab = dataset.vocabulary
    name_to_contig = {name: idx for idx, name in enumerate(vocab.classes)}
    cat_id_by_contig: dict[int, int] = {}
    for cat in payload.get("categories", []):
        cname = str(cat["name"]).strip()
        if cname in name_to_contig:
            cat_id_by_contig[name_to_contig[cname]] = int(cat["id"])
    non_contig = any(cat_id_by_contig.get(i, i) != i for i in range(len(vocab.classes)))

    ann_by_img: dict[Any, list[tuple[tuple[str, Any], int | str, bool]]] = {}
    for idx, ann in enumerate(payload.get("annotations", [])):
        ann_id = ann.get("id", idx)
        sort_key = (str(type(ann_id).__name__), str(ann_id) if isinstance(ann_id, str) else ann_id)
        seg = ann.get("segmentation")
        has_seg = bool(seg) and (not isinstance(seg, list) or len(seg) > 0)
        ann_by_img.setdefault(ann["image_id"], []).append((sort_key, ann_id, has_seg))

    per_image_extra: dict[Any, tuple[list[int | str], bool]] = {}
    for img_id, items in ann_by_img.items():
        items.sort(key=lambda x: x[0])
        per_image_extra[img_id] = ([x[1] for x in items], any(x[2] for x in items))
    return cat_id_by_contig, non_contig, per_image_extra


def _to_canonical_boxes_xyxy_abs(
    raw_boxes: tuple[tuple[float, float, float, float], ...],
    *,
    box_format_str: str | None,
    coord_sys_str: str | None,
    image_size_hw: tuple[int, int] | None,
    context: str,
) -> tuple[tuple[float, float, float, float], ...]:
    if not raw_boxes:
        return ()
    if box_format_str is None or coord_sys_str is None:
        raise UVMDataValidationError(f"{context} missing box_format or coordinate_system.")
    bfmt = parse_box_format(box_format_str)
    csys = parse_coordinate_system(coord_sys_str)
    t = torch.tensor(raw_boxes, dtype=torch.float64)
    if csys == CoordinateSystem.NORMALIZED:
        if image_size_hw is None:
            raise UVMDataValidationError(
                f"{context} has normalized boxes without resolvable image dimensions."
            )
        t = denormalize_boxes(t, image_size=image_size_hw, box_format=bfmt)
    if bfmt != BoxFormat.XYXY:
        t = convert_box_format(t, src_format=bfmt, dst_format=BoxFormat.XYXY)

    h_val, w_val = image_size_hw if image_size_hw is not None else (None, None)
    out: list[tuple[float, float, float, float]] = []
    for box_idx, row in enumerate(t.tolist()):
        x1, y1, x2, y2 = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            raise UVMDataValidationError(f"{context} box[{box_idx}] has non-finite coordinates.")
        if x2 <= x1 or y2 <= y1:
            raise UVMDataValidationError(
                f"{context} box[{box_idx}] is degenerate in XYXY: {(x1, y1, x2, y2)}."
            )
        if h_val is not None and w_val is not None and (
            x1 < 0.0 or y1 < 0.0 or x2 > float(w_val) or y2 > float(h_val)
        ):
            raise UVMDataValidationError(
                f"{context} box[{box_idx}] {(x1, y1, x2, y2)} exceeds image bounds "
                f"(H={h_val}, W={w_val})."
            )
        out.append((x1, y1, x2, y2))
    return tuple(out)


def _extract_canonical_dataset(
    dataset: BaseVisionDataset,
    *,
    source_format: VisionDatasetFormat | None,
    require_image_sizes: bool,
) -> _CanonicalDataset:
    if not isinstance(dataset, BaseVisionDataset):
        raise UVMConfigError(
            f"source must be BaseVisionDataset, got {type(dataset).__name__}."
        )
    resolved_src_fmt = source_format or _infer_source_format(dataset)
    if resolved_src_fmt not in SUPPORTED_VISION_FORMATS:
        raise UVMConfigError(
            f"Unsupported source_format {resolved_src_fmt!r}; "
            f"expected one of {SUPPORTED_VISION_FORMATS}."
        )

    coco_cat_map: dict[int, int] = {i: i for i in range(len(dataset.vocabulary.classes))}
    coco_non_contig = False
    coco_ann_extra: dict[Any, tuple[list[int | str], bool]] = {}
    if isinstance(dataset, COCODetectionDataset):
        coco_cat_map, coco_non_contig, coco_ann_extra = _extract_coco_extra_metadata(dataset)

    samples: list[_CanonicalSample] = []
    for entry in dataset._entries:
        img_abs, img_rel = resolve_safe_path(
            dataset._root_resolved,
            entry.rel_image_path,
            must_exist=True,
            label=f"source image[{entry.sample_index}]",
        )
        size_hw = entry.recorded_size
        if size_hw is None and (
            require_image_sizes or entry.coordinate_system == CoordinateSystem.NORMALIZED.value
        ):
            _, size_hw, _ = inspect_image_header(img_abs)

        meta = entry.metadata_dict
        if dataset._task_type == "classification":
            if entry.label is None:
                raise UVMDataValidationError(
                    f"Classification entry {entry.sample_index} missing label."
                )
            samples.append(
                _CanonicalSample(
                    sample_index=entry.sample_index,
                    image_abs=img_abs,
                    rel_image_path=img_rel,
                    image_id=entry.image_id,
                    image_size_hw=size_hw,
                    label=entry.label,
                    boxes_xyxy_abs=(),
                    labels=(),
                    is_difficult=(),
                    is_crowd=(),
                    annotation_ids=(),
                    has_segmentation=False,
                    metadata=meta,
                )
            )
        else:
            raw_boxes = entry.boxes or ()
            raw_labels = entry.labels or ()
            num_obj = len(raw_boxes)
            if len(raw_labels) != num_obj:
                raise UVMDataValidationError(
                    f"Detection entry {entry.sample_index} boxes/labels length mismatch."
                )
            diff_flags = (
                entry.is_difficult if entry.is_difficult is not None else (False,) * num_obj
            )
            crowd_flags = entry.is_crowd if entry.is_crowd is not None else (False,) * num_obj
            boxes_xyxy = _to_canonical_boxes_xyxy_abs(
                raw_boxes,
                box_format_str=entry.box_format,
                coord_sys_str=entry.coordinate_system,
                image_size_hw=size_hw,
                context=f"entry[{entry.sample_index}]",
            )
            ann_ids: tuple[int | str, ...] = ()
            has_seg = False
            if entry.image_id in coco_ann_extra:
                ids_list, has_seg = coco_ann_extra[entry.image_id]
                if len(ids_list) == num_obj:
                    ann_ids = tuple(ids_list)
            if (
                not ann_ids
                and "annotation_ids" in meta
                and isinstance(meta["annotation_ids"], list)
                and len(meta["annotation_ids"]) == num_obj
            ):
                ann_ids = tuple(meta["annotation_ids"])
            if "segmentation" in meta and meta["segmentation"]:
                has_seg = True

            samples.append(
                _CanonicalSample(
                    sample_index=entry.sample_index,
                    image_abs=img_abs,
                    rel_image_path=img_rel,
                    image_id=entry.image_id,
                    image_size_hw=size_hw,
                    label=None,
                    boxes_xyxy_abs=boxes_xyxy,
                    labels=raw_labels,
                    is_difficult=diff_flags,
                    is_crowd=crowd_flags,
                    annotation_ids=ann_ids,
                    has_segmentation=has_seg,
                    metadata=meta,
                )
            )

    return _CanonicalDataset(
        source_format=resolved_src_fmt,
        task_type=dataset._task_type,
        dataset_name=dataset.dataset_name,
        split=dataset.split,
        vocabulary=dataset.vocabulary,
        samples=tuple(samples),
        source_root=dataset._root_resolved,
        category_id_by_contiguous=MappingProxyType(coco_cat_map),
        has_non_contiguous_category_ids=coco_non_contig,
    )


def _assess_conversion(
    src: _CanonicalDataset,
    *,
    target_format: VisionDatasetFormat,
    conversion_mode: ConversionMode,
    allow_category_remapping: bool,
) -> tuple[tuple[str, ...], dict[int, int], tuple[str, ...]]:
    caps = FORMAT_CAPABILITIES[target_format]
    if src.task_type not in caps.supported_tasks:
        raise UVMDataValidationError(
            f"Format {target_format!r} does not support task_type={src.task_type!r} "
            f"(supported: {sorted(caps.supported_tasks)})."
        )

    dropped: list[str] = []
    warnings: list[str] = []
    remapped: dict[int, int] = {}

    if src.task_type == "detection":
        has_diff = any(any(s.is_difficult) for s in src.samples)
        has_crowd = any(any(s.is_crowd) for s in src.samples)
        has_ann_ids = any(bool(s.annotation_ids) for s in src.samples)
        has_seg = any(s.has_segmentation for s in src.samples)
        has_extra_meta = any(
            bool({k: v for k, v in s.metadata.items() if k != "annotation_ids"})
            for s in src.samples
        )

        if has_diff and not caps.supports_is_difficult:
            dropped.append("is_difficult")
        if has_crowd and not caps.supports_is_crowd:
            dropped.append("is_crowd")
        if has_ann_ids and not caps.supports_annotation_ids:
            dropped.append("annotation_ids")
        if has_seg and not caps.supports_segmentation:
            dropped.append("segmentation")
        if has_extra_meta and not caps.supports_extra_metadata:
            dropped.append("extra_metadata")

        if src.has_non_contiguous_category_ids and not caps.supports_non_contiguous_category_ids:
            remapped = {
                orig_id: contig for contig, orig_id in src.category_id_by_contiguous.items()
            }
            if conversion_mode == "strict" and not allow_category_remapping:
                raise UVMDataValidationError(
                    f"Source dataset has non-contiguous category IDs {dict(remapped)!r} which "
                    f"target format {target_format!r} cannot preserve; pass "
                    "allow_category_remapping=True or conversion_mode='explicitly_lossy'."
                )
            warnings.append(
                f"Remapped non-contiguous source category IDs {dict(remapped)!r} "
                "to contiguous 0..K-1."
            )

    if (
        src.task_type == "classification"
        and not caps.supports_extra_metadata
        and any(bool(s.metadata) for s in src.samples)
    ):
        dropped.append("extra_metadata")

    if dropped and conversion_mode == "strict":
        raise UVMDataValidationError(
            f"Strict conversion from {src.source_format!r} to {target_format!r} rejected "
            f"unsupported fields that cannot be preserved: {sorted(set(dropped))!r}. "
            "Use conversion_mode='explicitly_lossy' to proceed with loss reporting."
        )
    if dropped:
        warnings.append(
            f"Dropped fields unsupported by {target_format!r}: {sorted(set(dropped))!r}."
        )

    return tuple(sorted(set(dropped))), remapped, tuple(warnings)


def _copy_image_into_stage(
    sample: _CanonicalSample,
    *,
    stage_root: Path,
    dest_rel: str,
) -> tuple[Path, str]:
    dest_abs, norm_rel = resolve_safe_path(
        stage_root, dest_rel, must_exist=False, label="converted image destination"
    )
    dest_abs.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sample.image_abs, dest_abs)
    return dest_abs, norm_rel


def _write_uvm_native(src: _CanonicalDataset, stage_root: Path) -> int:
    split_rel = f"splits/{src.split}.jsonl"
    split_abs, _ = resolve_safe_path(
        stage_root, split_rel, must_exist=False, label="native split manifest"
    )
    split_abs.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    total_anns = 0
    for idx, sample in enumerate(src.samples):
        img_name = Path(sample.rel_image_path).name
        dest_rel = f"images/{idx:06d}_{img_name}"
        _, norm_img_rel = _copy_image_into_stage(sample, stage_root=stage_root, dest_rel=dest_rel)
        rec: dict[str, Any] = {"image": norm_img_rel}
        if sample.image_id is not None:
            rec["image_id"] = sample.image_id
        if sample.image_size_hw is not None:
            rec["height"] = sample.image_size_hw[0]
            rec["width"] = sample.image_size_hw[1]

        meta = dict(sample.metadata)
        if sample.annotation_ids:
            meta["annotation_ids"] = list(sample.annotation_ids)
        if meta:
            rec["metadata"] = meta

        if src.task_type == "classification":
            rec["label"] = sample.label
        else:
            rec["boxes"] = [list(b) for b in sample.boxes_xyxy_abs]
            rec["labels"] = list(sample.labels)
            rec["box_format"] = BoxFormat.XYXY.value
            rec["coordinate_system"] = CoordinateSystem.ABSOLUTE.value
            if any(sample.is_difficult):
                rec["is_difficult"] = list(sample.is_difficult)
            if any(sample.is_crowd):
                rec["is_crowd"] = list(sample.is_crowd)
            total_anns += len(sample.boxes_xyxy_abs)
        lines.append(json.dumps(rec))

    split_abs.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest: dict[str, Any] = {
        "format": UVM_NATIVE_FORMAT_NAME,
        "format_version": 1,
        "task_type": src.task_type,
        "dataset_name": src.dataset_name,
        "vocabulary": src.vocabulary.to_dict(),
        "splits": {
            src.split: {
                "manifest": split_rel,
                "num_samples": len(src.samples),
                "sha256": sha256_file(split_abs),
            }
        },
    }
    if src.task_type == "detection":
        manifest["default_box_format"] = BoxFormat.XYXY.value
        manifest["default_coordinate_system"] = CoordinateSystem.ABSOLUTE.value
    (stage_root / "dataset.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return total_anns


def _write_imagefolder_or_yolo_cls(src: _CanonicalDataset, stage_root: Path) -> int:
    for idx, sample in enumerate(src.samples):
        assert sample.label is not None
        cls_name = src.vocabulary.classes[sample.label]
        safe_cls = normalize_relative_posix_path(cls_name, label="class folder")
        img_name = Path(sample.rel_image_path).name
        dest_rel = f"{src.split}/{safe_cls}/{idx:06d}_{img_name}"
        _copy_image_into_stage(sample, stage_root=stage_root, dest_rel=dest_rel)
    return 0


def _write_yolo_det(src: _CanonicalDataset, stage_root: Path) -> int:
    total_anns = 0
    for idx, sample in enumerate(src.samples):
        assert sample.image_size_hw is not None
        h_val, w_val = sample.image_size_hw
        img_name = Path(sample.rel_image_path).name
        stem = f"{idx:06d}_{Path(img_name).stem}"
        dest_img_rel = f"images/{src.split}/{stem}{Path(img_name).suffix}"
        dest_lbl_rel = f"labels/{src.split}/{stem}.txt"
        _copy_image_into_stage(sample, stage_root=stage_root, dest_rel=dest_img_rel)
        lbl_abs, _ = resolve_safe_path(
            stage_root, dest_lbl_rel, must_exist=False, label="YOLO label destination"
        )
        lbl_abs.parent.mkdir(parents=True, exist_ok=True)
        lbl_lines: list[str] = []
        if sample.boxes_xyxy_abs:
            t_xyxy = torch.tensor(sample.boxes_xyxy_abs, dtype=torch.float64)
            t_cxcywh = convert_box_format(
                t_xyxy, src_format=BoxFormat.XYXY, dst_format=BoxFormat.CXCYWH
            )
            t_norm = normalize_boxes(
                t_cxcywh, image_size=(h_val, w_val), box_format=BoxFormat.CXCYWH
            )
            for cls_id, row in zip(sample.labels, t_norm.tolist(), strict=True):
                cx, cy, bw, bh = row
                lbl_lines.append(f"{cls_id} {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}")
                total_anns += 1
        lbl_abs.write_text("\n".join(lbl_lines) + ("\n" if lbl_lines else ""), encoding="utf-8")

    yaml_payload = {
        src.split: f"images/{src.split}",
        "names": {i: name for i, name in enumerate(src.vocabulary.classes)},
    }
    (stage_root / "data.yaml").write_text(
        yaml.safe_dump(yaml_payload, sort_keys=False), encoding="utf-8"
    )
    return total_anns


def _write_coco_det(src: _CanonicalDataset, stage_root: Path) -> int:
    images_list: list[dict[str, Any]] = []
    anns_list: list[dict[str, Any]] = []
    categories_list = [
        {"id": int(src.category_id_by_contiguous[i]), "name": name}
        for i, name in enumerate(src.vocabulary.classes)
    ]

    next_ann_id = 1
    seen_img_ids: set[int | str] = set()
    for idx, sample in enumerate(src.samples):
        assert sample.image_size_hw is not None
        h_val, w_val = sample.image_size_hw
        img_name = Path(sample.rel_image_path).name
        dest_img_rel = f"images/{src.split}/{idx:06d}_{img_name}"
        _, norm_img_rel = _copy_image_into_stage(
            sample, stage_root=stage_root, dest_rel=dest_img_rel
        )
        file_name_for_coco = norm_img_rel.removeprefix("images/")
        img_id: int | str = sample.image_id if sample.image_id is not None else (idx + 1)
        if img_id in seen_img_ids:
            img_id = f"{img_id}_{idx}"
        seen_img_ids.add(img_id)
        images_list.append(
            {
                "id": img_id,
                "file_name": file_name_for_coco,
                "height": h_val,
                "width": w_val,
            }
        )
        for obj_idx, (box, cls_idx, crowd) in enumerate(
            zip(sample.boxes_xyxy_abs, sample.labels, sample.is_crowd, strict=True)
        ):
            x1, y1, x2, y2 = box
            bw, bh = x2 - x1, y2 - y1
            ann_id = (
                sample.annotation_ids[obj_idx]
                if obj_idx < len(sample.annotation_ids)
                else next_ann_id
            )
            next_ann_id += 1
            anns_list.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": int(src.category_id_by_contiguous[cls_idx]),
                    "bbox": [x1, y1, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 1 if crowd else 0,
                }
            )

    ann_rel = f"annotations/instances_{src.split}.json"
    ann_abs, _ = resolve_safe_path(
        stage_root, ann_rel, must_exist=False, label="COCO annotation destination"
    )
    ann_abs.parent.mkdir(parents=True, exist_ok=True)
    coco_payload = {
        "images": images_list,
        "categories": categories_list,
        "annotations": anns_list,
    }
    ann_abs.write_text(json.dumps(coco_payload, indent=2), encoding="utf-8")
    return len(anns_list)


def _write_voc_det(src: _CanonicalDataset, stage_root: Path) -> int:
    split_abs, _ = resolve_safe_path(
        stage_root,
        f"ImageSets/Main/{src.split}.txt",
        must_exist=False,
        label="VOC split destination",
    )
    split_abs.parent.mkdir(parents=True, exist_ok=True)
    anns_dir_abs, _ = resolve_safe_path(
        stage_root, "Annotations", must_exist=False, label="VOC annotations dir"
    )
    anns_dir_abs.mkdir(parents=True, exist_ok=True)

    stems: list[str] = []
    total_anns = 0
    for idx, sample in enumerate(src.samples):
        assert sample.image_size_hw is not None
        h_val, w_val = sample.image_size_hw
        img_name = Path(sample.rel_image_path).name
        stem = f"{idx:06d}_{Path(img_name).stem}"
        stems.append(stem)
        dest_img_rel = f"JPEGImages/{stem}{Path(img_name).suffix}"
        _copy_image_into_stage(sample, stage_root=stage_root, dest_rel=dest_img_rel)

        root_el = ET.Element("annotation")
        ET.SubElement(root_el, "filename").text = f"{stem}{Path(img_name).suffix}"
        size_el = ET.SubElement(root_el, "size")
        ET.SubElement(size_el, "width").text = str(w_val)
        ET.SubElement(size_el, "height").text = str(h_val)
        ET.SubElement(size_el, "depth").text = "3"

        for box, cls_idx, diff in zip(
            sample.boxes_xyxy_abs, sample.labels, sample.is_difficult, strict=True
        ):
            x1, y1, x2, y2 = box
            xmin, ymin, xmax, ymax = x1 + 1.0, y1 + 1.0, x2, y2
            if (
                xmin < 1.0
                or ymin < 1.0
                or xmax < xmin
                or ymax < ymin
                or xmax > float(w_val)
                or ymax > float(h_val)
            ):
                raise UVMDataValidationError(
                    f"Box {(x1, y1, x2, y2)} cannot be represented as valid 1-based "
                    f"inclusive Pascal VOC coordinates for size (H={h_val}, W={w_val})."
                )
            obj_el = ET.SubElement(root_el, "object")
            ET.SubElement(obj_el, "name").text = src.vocabulary.classes[cls_idx]
            ET.SubElement(obj_el, "difficult").text = "1" if diff else "0"
            bnd = ET.SubElement(obj_el, "bndbox")
            ET.SubElement(bnd, "xmin").text = f"{xmin:g}"
            ET.SubElement(bnd, "ymin").text = f"{ymin:g}"
            ET.SubElement(bnd, "xmax").text = f"{xmax:g}"
            ET.SubElement(bnd, "ymax").text = f"{ymax:g}"
            total_anns += 1

        xml_abs, _ = resolve_safe_path(
            stage_root, f"Annotations/{stem}.xml", must_exist=False, label="VOC XML destination"
        )
        ET.ElementTree(root_el).write(xml_abs, encoding="utf-8", xml_declaration=True)

    split_abs.write_text("\n".join(stems) + "\n", encoding="utf-8")
    return total_anns


def convert_vision_dataset(
    source: BaseVisionDataset,
    *,
    target_format: VisionDatasetFormat,
    target_root: str | Path,
    conversion_mode: ConversionMode = "strict",
    allow_category_remapping: bool = False,
    overwrite: bool = False,
    source_format: VisionDatasetFormat | None = None,
) -> DatasetConversionReport:
    """Convert a validated ``BaseVisionDataset`` into ``target_format`` at ``target_root``."""
    if target_format not in SUPPORTED_VISION_FORMATS:
        raise UVMConfigError(
            f"Unsupported target_format {target_format!r}; "
            f"expected one of {SUPPORTED_VISION_FORMATS}."
        )
    if conversion_mode not in {"strict", "explicitly_lossy"}:
        raise UVMConfigError(
            f"conversion_mode must be 'strict' or 'explicitly_lossy', got {conversion_mode!r}."
        )
    if not isinstance(allow_category_remapping, bool):
        raise UVMConfigError("allow_category_remapping must be a bool.")
    if not isinstance(overwrite, bool):
        raise UVMConfigError("overwrite must be a bool.")
    if not isinstance(target_root, (str, Path)) or (
        isinstance(target_root, str) and not target_root.strip()
    ):
        raise UVMConfigError("target_root must be a non-empty str or Path.")

    target_path = Path(target_root).resolve()
    require_sizes = target_format in {"yolo", "coco", "voc"}
    canonical = _extract_canonical_dataset(
        source,
        source_format=source_format,
        require_image_sizes=require_sizes,
    )

    if (
        target_path == canonical.source_root
        or target_path.is_relative_to(canonical.source_root)
        or (overwrite and canonical.source_root.is_relative_to(target_path))
    ):
        raise UVMConfigError(
            f"target_root {str(target_path)!r} overlaps unsafely with "
            f"source_root {str(canonical.source_root)!r}."
        )
    if target_path.exists() and not overwrite and any(target_path.iterdir()):
        raise UVMConfigError(
            f"target_root {str(target_path)!r} already exists and is non-empty "
            "(pass overwrite=True to replace)."
        )

    dropped, remapped, warnings = _assess_conversion(
        canonical,
        target_format=target_format,
        conversion_mode=conversion_mode,
        allow_category_remapping=allow_category_remapping,
    )

    target_path.parent.mkdir(parents=True, exist_ok=True)
    stage_root = target_path.parent / f".uvm_conv_stage_{uuid.uuid4().hex}"
    stage_root.mkdir(parents=True, exist_ok=False)
    try:
        if target_format == "uvm_native":
            num_anns = _write_uvm_native(canonical, stage_root)
        elif target_format == "imagefolder" or (
            target_format == "yolo" and canonical.task_type == "classification"
        ):
            num_anns = _write_imagefolder_or_yolo_cls(canonical, stage_root)
        elif target_format == "yolo":
            num_anns = _write_yolo_det(canonical, stage_root)
        elif target_format == "coco":
            num_anns = _write_coco_det(canonical, stage_root)
        else:  # target_format == "voc"
            num_anns = _write_voc_det(canonical, stage_root)

        if target_path.exists():
            shutil.rmtree(target_path)
        stage_root.rename(target_path)
    except Exception:
        shutil.rmtree(stage_root, ignore_errors=True)
        raise

    return DatasetConversionReport(
        source_format=canonical.source_format,
        target_format=target_format,
        source_task_type=canonical.task_type,
        target_task_type=canonical.task_type,
        conversion_mode=conversion_mode,
        split=validate_non_empty_str(canonical.split, "split"),
        num_images=len(canonical.samples),
        num_annotations=num_anns,
        dropped_fields=dropped,
        remapped_category_ids=MappingProxyType(remapped),
        skipped_annotations=0,
        warnings=warnings,
        information_loss_occurred=bool(dropped or remapped),
        target_root=target_path,
        vocabulary=canonical.vocabulary,
    )


__all__ = [
    "FORMAT_CAPABILITIES",
    "SUPPORTED_VISION_FORMATS",
    "ConversionMode",
    "DatasetConversionReport",
    "FormatCapabilities",
    "VisionDatasetFormat",
    "convert_vision_dataset",
]
