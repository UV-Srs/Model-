"""COCO JSON object-detection dataset adapter without external pycocotools dependency.

Purpose:
    Load standard COCO object-detection JSON bundles (``images``, ``categories``,
    ``annotations``) into validated ``AdaptedDetectionSample`` records with deterministic
    contiguous class-ID mapping, strict ``iscrowd`` / optional ``ignore`` validation,
    negative image support, and C1 I/O / EXIF / hashing reuse.

Dependencies:
    ``collections.abc``, ``dataclasses``, ``typing``, ``torch``,
    ``uvm.core.*``, ``uvm.vision.*``, ``uvm.data.vision.*``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

import torch

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.schema import (
    ClassVocabulary,
    validate_finite_float,
    validate_non_empty_str,
    validate_positive_int,
)
from uvm.data.vision.contracts import (
    BaseDetectionVisionDataset,
    DatasetIndexEntry,
    VisionDatasetConfig,
)
from uvm.data.vision.io import (
    load_json_mapping,
    normalize_relative_posix_path,
    resolve_safe_path,
    sha256_file,
)
from uvm.vision.annotations import validate_box_tensor
from uvm.vision.core import BoxFormat, CoordinateSystem


def _parse_strict_binary_flag(raw: Any, *, field_name: str, context: str) -> bool:
    if type(raw) is bool:
        return raw
    if type(raw) is int and raw in (0, 1):
        return bool(raw)
    raise UVMDataValidationError(
        f"{context}.{field_name} must be a bool or exact integer 0/1, got {raw!r} "
        f"({type(raw).__name__})."
    )


def _parse_coco_id(raw: Any, *, context: str, allow_str: bool = True) -> int | str:
    if type(raw) is int and raw >= 0:
        return raw
    if allow_str and isinstance(raw, str) and raw.strip():
        return raw.strip()
    raise UVMDataValidationError(
        f"{context} must be a non-negative int"
        + (" or non-empty str" if allow_str else "")
        + f", got {raw!r}."
    )


@dataclass(frozen=True)
class COCODatasetConfig(VisionDatasetConfig):
    """Validated immutable configuration for COCO object-detection JSON datasets."""

    annotation_file: str | None = None
    images_dir: str | None = None
    vocabulary: ClassVocabulary | None = None
    allow_crowd: bool = True
    allow_ignored_as_difficult: bool = False
    box_tolerance: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        ann_rel = (
            f"annotations/instances_{self.split}.json"
            if self.annotation_file is None
            else self.annotation_file
        )
        norm_ann = normalize_relative_posix_path(ann_rel, label="COCODatasetConfig.annotation_file")
        norm_imgs = (
            normalize_relative_posix_path(self.images_dir, label="COCODatasetConfig.images_dir")
            if self.images_dir is not None
            else None
        )
        if self.vocabulary is not None and not isinstance(self.vocabulary, ClassVocabulary):
            raise UVMConfigError(
                f"vocabulary must be ClassVocabulary or None, got {type(self.vocabulary).__name__}."
            )
        if not isinstance(self.allow_crowd, bool):
            raise UVMConfigError("allow_crowd must be a bool.")
        if not isinstance(self.allow_ignored_as_difficult, bool):
            raise UVMConfigError("allow_ignored_as_difficult must be a bool.")
        tol = validate_finite_float(
            self.box_tolerance,
            "COCODatasetConfig.box_tolerance",
            min_value=0.0,
            strictly_greater=False,
        )
        object.__setattr__(self, "annotation_file", norm_ann)
        object.__setattr__(self, "images_dir", norm_imgs)
        object.__setattr__(self, "box_tolerance", tol)

    def portable_config_payload(self) -> dict[str, Any]:
        payload = super().portable_config_payload()
        payload.update(
            {
                "annotation_file": self.annotation_file,
                "images_dir": self.images_dir,
                "allow_crowd": self.allow_crowd,
                "allow_ignored_as_difficult": self.allow_ignored_as_difficult,
                "box_tolerance": self.box_tolerance,
            }
        )
        return payload

    def format_config_payload(self) -> dict[str, Any]:
        return {
            "format": "coco",
            "annotation_file": self.annotation_file,
            "images_dir": self.images_dir,
            "allow_crowd": self.allow_crowd,
            "allow_ignored_as_difficult": self.allow_ignored_as_difficult,
            "box_tolerance": self.box_tolerance,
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


class COCODetectionDataset(BaseDetectionVisionDataset):
    """Object-detection dataset loader for standard COCO JSON annotations."""

    def __init__(self, config: COCODatasetConfig) -> None:
        if not isinstance(config, COCODatasetConfig):
            raise UVMConfigError(f"Expected COCODatasetConfig, got {type(config).__name__}.")
        super().__init__(config)
        assert config.annotation_file is not None
        ann_path, ann_rel = resolve_safe_path(
            self._root_resolved,
            config.annotation_file,
            must_exist=True,
            label="COCO annotation JSON",
        )
        payload = load_json_mapping(ann_path, label="COCO annotation JSON")

        for req in ("images", "categories", "annotations"):
            if req not in payload:
                raise UVMDataValidationError(
                    f"COCO annotation JSON {ann_rel!r} missing required {req!r} key."
                )
            if not isinstance(payload[req], list):
                raise UVMDataValidationError(
                    f"COCO annotation JSON {ann_rel!r}.{req} must be a JSON list."
                )

        raw_cats = payload["categories"]
        if not raw_cats:
            raise UVMDataValidationError(f"COCO {ann_rel!r} contains no categories.")
        parsed_cats: list[tuple[int, str]] = []
        seen_cat_ids: set[int] = set()
        seen_cat_names: set[str] = set()
        for idx, cat in enumerate(raw_cats):
            ctx = f"{ann_rel} categories[{idx}]"
            if not isinstance(cat, Mapping):
                raise UVMDataValidationError(f"{ctx} must be a JSON object.")
            if "id" not in cat or "name" not in cat:
                raise UVMDataValidationError(f"{ctx} missing required 'id' or 'name'.")
            cid = _parse_coco_id(cat["id"], context=f"{ctx}.id", allow_str=False)
            assert isinstance(cid, int)
            cname = validate_non_empty_str(cat["name"], f"{ctx}.name")
            if cid in seen_cat_ids:
                raise UVMDataValidationError(f"Duplicate COCO category id {cid} in {ctx}.")
            if cname in seen_cat_names:
                raise UVMDataValidationError(f"Duplicate COCO category name {cname!r} in {ctx}.")
            seen_cat_ids.add(cid)
            seen_cat_names.add(cname)
            parsed_cats.append((cid, cname))

        parsed_cats.sort(key=lambda pair: pair[0])
        sorted_cat_ids = [cid for cid, _ in parsed_cats]
        sorted_cat_names = tuple(cname for _, cname in parsed_cats)

        if config.vocabulary is None:
            vocab = ClassVocabulary(
                sorted_cat_names,
                metadata={"coco_category_ids": sorted_cat_ids},
            )
            cat_id_to_idx = {cid: idx for idx, cid in enumerate(sorted_cat_ids)}
        else:
            vocab = config.vocabulary
            if set(sorted_cat_names) != set(vocab.classes):
                raise UVMConfigError(
                    "Explicit ClassVocabulary classes do not bijectively match COCO categories: "
                    f"vocab={vocab.classes!r}, coco={sorted_cat_names!r}."
                )
            cat_id_to_idx = {cid: vocab.index_for(cname) for cid, cname in parsed_cats}

        self._cat_id_to_idx: dict[int, int] = dict(cat_id_to_idx)
        self._idx_to_cat_id: dict[int, int] = {idx: cid for cid, idx in cat_id_to_idx.items()}

        raw_images = payload["images"]
        if not raw_images:
            raise UVMDataValidationError(f"COCO {ann_rel!r} contains no images.")
        image_records: list[tuple[int | str, str, int, tuple[int, int]]] = []
        image_id_to_pos: dict[int | str, int] = {}
        seen_img_paths: set[str] = set()
        for idx, img_rec in enumerate(raw_images):
            ctx = f"{ann_rel} images[{idx}]"
            if not isinstance(img_rec, Mapping):
                raise UVMDataValidationError(f"{ctx} must be a JSON object.")
            for req in ("id", "file_name", "width", "height"):
                if req not in img_rec:
                    raise UVMDataValidationError(f"{ctx} missing required {req!r}.")
            img_id = _parse_coco_id(img_rec["id"], context=f"{ctx}.id", allow_str=True)
            if img_id in image_id_to_pos:
                raise UVMDataValidationError(f"Duplicate COCO image id {img_id!r} in {ctx}.")
            w_val = validate_positive_int(img_rec["width"], f"{ctx}.width")
            h_val = validate_positive_int(img_rec["height"], f"{ctx}.height")

            raw_fn = validate_non_empty_str(img_rec["file_name"], f"{ctx}.file_name")
            rel_candidate = f"{config.images_dir}/{raw_fn}" if config.images_dir else raw_fn
            img_abs, img_rel = resolve_safe_path(
                self._root_resolved, rel_candidate, must_exist=True, label=f"{ctx}.file_name"
            )
            if img_rel in seen_img_paths:
                raise UVMDataValidationError(
                    f"Duplicate COCO image path {img_rel!r} in {ctx}."
                )
            seen_img_paths.add(img_rel)
            image_id_to_pos[img_id] = idx
            image_records.append((img_id, img_rel, int(img_abs.stat().st_size), (h_val, w_val)))

        grouped_anns: list[list[tuple[Any, tuple[float, float, float, float], int, bool, bool]]] = [
            [] for _ in image_records
        ]
        seen_ann_ids: set[int | str] = set()
        for idx, ann_rec in enumerate(payload["annotations"]):
            ctx = f"{ann_rel} annotations[{idx}]"
            if not isinstance(ann_rec, Mapping):
                raise UVMDataValidationError(f"{ctx} must be a JSON object.")
            for req in ("image_id", "category_id", "bbox"):
                if req not in ann_rec:
                    raise UVMDataValidationError(f"{ctx} missing required {req!r}.")
            ann_id: int | str = idx
            if "id" in ann_rec and ann_rec["id"] is not None:
                ann_id = _parse_coco_id(ann_rec["id"], context=f"{ctx}.id", allow_str=True)
                if ann_id in seen_ann_ids:
                    raise UVMDataValidationError(
                        f"Duplicate COCO annotation id {ann_id!r} in {ctx}."
                    )
                seen_ann_ids.add(ann_id)

            raw_img_id = _parse_coco_id(
                ann_rec["image_id"], context=f"{ctx}.image_id", allow_str=True
            )
            if raw_img_id not in image_id_to_pos:
                raise UVMDataValidationError(
                    f"COCO annotation {ann_id!r} references unknown image_id {raw_img_id!r}."
                )
            raw_cat_id = _parse_coco_id(
                ann_rec["category_id"], context=f"{ctx}.category_id", allow_str=False
            )
            assert isinstance(raw_cat_id, int)
            if raw_cat_id not in cat_id_to_idx:
                raise UVMDataValidationError(
                    f"COCO annotation {ann_id!r} references unknown category_id {raw_cat_id}."
                )

            raw_bbox = ann_rec["bbox"]
            if (
                isinstance(raw_bbox, (str, bytes))
                or not isinstance(raw_bbox, Sequence)
                or len(raw_bbox) != 4
            ):
                raise UVMDataValidationError(f"{ctx}.bbox must be a 4-number [x, y, w, h] list.")
            bbox = (
                validate_finite_float(raw_bbox[0], f"{ctx}.bbox[0]"),
                validate_finite_float(raw_bbox[1], f"{ctx}.bbox[1]"),
                validate_finite_float(raw_bbox[2], f"{ctx}.bbox[2]"),
                validate_finite_float(raw_bbox[3], f"{ctx}.bbox[3]"),
            )

            is_crowd_raw = (
                _parse_strict_binary_flag(ann_rec["iscrowd"], field_name="iscrowd", context=ctx)
                if "iscrowd" in ann_rec
                else False
            )
            is_ignore_raw = (
                _parse_strict_binary_flag(ann_rec["ignore"], field_name="ignore", context=ctx)
                if "ignore" in ann_rec
                else False
            )

            if is_crowd_raw:
                if not config.allow_crowd:
                    raise UVMDataValidationError(
                        f"{ctx} marks iscrowd={ann_rec['iscrowd']!r} while allow_crowd=False."
                    )
                is_crowd = True
                is_diff = False
            elif is_ignore_raw:
                if not config.allow_ignored_as_difficult:
                    raise UVMDataValidationError(
                        f"{ctx} marks ignore={ann_rec['ignore']!r} while "
                        "allow_ignored_as_difficult=False."
                    )
                is_crowd = False
                is_diff = True
            else:
                is_crowd = False
                is_diff = False

            img_pos = image_id_to_pos[raw_img_id]
            ann_sort_key = (
                str(type(ann_id).__name__),
                str(ann_id) if isinstance(ann_id, str) else ann_id,
            )
            grouped_anns[img_pos].append(
                (ann_sort_key, bbox, cat_id_to_idx[raw_cat_id], is_diff, is_crowd)
            )

        entries: list[DatasetIndexEntry] = []
        for idx, (img_id, img_rel, file_bytes, rec_hw) in enumerate(image_records):
            anns = grouped_anns[idx]
            anns.sort(key=lambda item: item[0])
            boxes_tuple = tuple(item[1] for item in anns)
            labels_tuple = tuple(item[2] for item in anns)
            diff_tuple = tuple(item[3] for item in anns)
            crowd_tuple = tuple(item[4] for item in anns)
            if boxes_tuple:
                validate_box_tensor(
                    torch.tensor(boxes_tuple, dtype=torch.float64),
                    box_format=BoxFormat.XYWH,
                    coordinate_system=CoordinateSystem.ABSOLUTE,
                    image_size=rec_hw,
                    tolerance=config.box_tolerance,
                    label=f"{ann_rel} image_id={img_id!r}",
                )
            entries.append(
                DatasetIndexEntry(
                    sample_index=idx,
                    rel_image_path=img_rel,
                    file_size_bytes=file_bytes,
                    image_id=img_id,
                    recorded_size=rec_hw,
                    boxes=boxes_tuple,
                    box_format=BoxFormat.XYWH.value,
                    coordinate_system=CoordinateSystem.ABSOLUTE.value,
                    labels=labels_tuple,
                    is_difficult=diff_tuple,
                    is_crowd=crowd_tuple,
                )
            )

        self._finalize_index(
            adapter_name="coco_detection",
            task_type="detection",
            vocabulary=vocab,
            entries=tuple(entries),
            manifest_digests={ann_rel: sha256_file(ann_path)},
            format_config_payload={
                **config.format_config_payload(),
                "category_id_to_index": [
                    [cid, idx] for cid, idx in sorted(self._cat_id_to_idx.items())
                ],
            },
            box_tolerance=config.box_tolerance,
        )

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state["cat_id_to_idx"] = self._cat_id_to_idx
        state["idx_to_cat_id"] = self._idx_to_cat_id
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        self._cat_id_to_idx = state["cat_id_to_idx"]
        self._idx_to_cat_id = state["idx_to_cat_id"]

    @property
    def category_id_to_index(self) -> dict[int, int]:
        """Return mapping from original COCO category IDs to contiguous ``0..C-1`` indices."""
        return dict(self._cat_id_to_idx)

    @property
    def index_to_category_id(self) -> dict[int, int]:
        """Return inverse mapping from contiguous UVM class indices to COCO category IDs."""
        return dict(self._idx_to_cat_id)


__all__ = [
    "COCODatasetConfig",
    "COCODetectionDataset",
]
