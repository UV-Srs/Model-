"""High-level dataset preparation API delegating to ``uvm.data`` and ``uvm.data.vision``.

Purpose:
    Load, validate, and split supported Vision datasets into a structured
    ``PreparedDatasetBundle`` without duplicating adapter, hashing, or split logic.

Public Interfaces:
    - ``PreparedDatasetBundle``
    - ``prepare_dataset``

Dependencies:
    ``collections.abc``, ``dataclasses``, ``types``, ``uvm.core.*``,
    ``uvm.data.splits``, ``uvm.data.vision.*``, ``uvm.api.config``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from uvm.api.config import DatasetPreparationConfig
from uvm.core.exceptions import UVMConfigError
from uvm.core.schema import ClassVocabulary
from uvm.core.specs import DatasetReference
from uvm.data.splits import DatasetSplitManifest
from uvm.data.vision import (
    BaseVisionDataset,
    COCODatasetConfig,
    COCODetectionDataset,
    DatasetValidationReport,
    UVMNativeClassificationDataset,
    UVMNativeCountingDataset,
    UVMNativeDatasetConfig,
    UVMNativeDetectionDataset,
    UVMNativeRegressionDataset,
    UVMNativeSegmentationDataset,
    VisionDatasetSplitSubset,
    VisionImagePreprocessingConfig,
    VOCDatasetConfig,
    VOCDetectionDataset,
    YOLOClassificationDataset,
    YOLODatasetConfig,
    YOLODetectionDataset,
    apply_split_manifest,
    split_vision_dataset,
)
from uvm.vision.core import VisionInputSpec


@dataclass(frozen=True)
class PreparedDatasetBundle:
    """Immutable result returned by ``prepare_dataset()``."""

    source_dataset: BaseVisionDataset
    dataset_reference: DatasetReference
    task_type: str
    vocabulary: ClassVocabulary | None
    input_spec: VisionInputSpec
    preprocessing: VisionImagePreprocessingConfig
    split_manifest: DatasetSplitManifest | None
    splits: Mapping[str, BaseVisionDataset | VisionDatasetSplitSubset]
    validation_report: DatasetValidationReport | None
    warnings: tuple[str, ...]
    ignore_index: int | None = None
    target_names: tuple[str, ...] | None = None
    units: Mapping[str, str] | None = None
    unit: str | None = None


def _load_vision_dataset(config: DatasetPreparationConfig) -> BaseVisionDataset:
    assert config.preprocessing is not None
    root_path = Path(config.source_root)
    fmt = config.dataset_format
    if fmt == "uvm_native":
        nat_cfg = UVMNativeDatasetConfig(
            root=root_path,
            dataset_name=config.dataset_name,
            preprocessing=config.preprocessing,
            split=config.split,
            version=config.version,
            hash_mode=config.hash_mode,
            task_type=config.task_type,
            vocabulary=config.vocabulary,
            ignore_index=config.ignore_index,
            target_names=config.target_names,
            units=config.units,
            unit=config.unit,
        )
        if config.task_type == "classification":
            return UVMNativeClassificationDataset(nat_cfg)
        if config.task_type == "detection":
            return UVMNativeDetectionDataset(nat_cfg)
        if config.task_type == "semantic_segmentation":
            return UVMNativeSegmentationDataset(nat_cfg)
        if config.task_type == "regression":
            return UVMNativeRegressionDataset(nat_cfg)
        if config.task_type == "counting":
            return UVMNativeCountingDataset(nat_cfg)
        raise UVMConfigError(f"Unsupported task_type {config.task_type!r} for uvm_native.")

    if fmt in ("yolo", "imagefolder"):
        images_dir = config.images_dir
        if fmt == "imagefolder" and images_dir is None:
            images_dir = config.split
        yolo_cfg = YOLODatasetConfig(
            root=root_path,
            dataset_name=config.dataset_name,
            preprocessing=config.preprocessing,
            split=config.split,
            version=config.version,
            hash_mode=config.hash_mode,
            task_type=config.task_type,
            data_yaml=config.data_yaml,
            images_dir=images_dir,
            labels_dir=config.labels_dir,
            classes_file=config.classes_file,
            vocabulary=config.vocabulary,
        )
        return (
            YOLOClassificationDataset(yolo_cfg)
            if config.task_type == "classification"
            else YOLODetectionDataset(yolo_cfg)
        )

    if fmt == "coco":
        coco_cfg = COCODatasetConfig(
            root=root_path,
            dataset_name=config.dataset_name,
            preprocessing=config.preprocessing,
            split=config.split,
            version=config.version,
            hash_mode=config.hash_mode,
            annotation_file=config.annotation_file,
            images_dir=config.images_dir,
            vocabulary=config.vocabulary,
        )
        return COCODetectionDataset(coco_cfg)

    if fmt == "voc":
        voc_cfg = VOCDatasetConfig(
            root=root_path,
            dataset_name=config.dataset_name,
            preprocessing=config.preprocessing,
            split=config.split,
            version=config.version,
            hash_mode=config.hash_mode,
            split_file=config.split_file,
            images_dir=config.images_dir or "JPEGImages",
            annotations_dir=config.annotations_dir or "Annotations",
            vocabulary=config.vocabulary,
            classes=config.classes,
        )
        return VOCDetectionDataset(voc_cfg)

    raise UVMConfigError(f"Unsupported dataset_format {fmt!r}.")


def prepare_dataset(config: DatasetPreparationConfig) -> PreparedDatasetBundle:
    """Load, validate, and split a Vision dataset according to ``config``."""
    if not isinstance(config, DatasetPreparationConfig):
        raise UVMConfigError(
            f"config must be DatasetPreparationConfig, got {type(config).__name__}."
        )
    assert config.preprocessing is not None

    dataset = _load_vision_dataset(config)
    val_report = (
        dataset.validate(level=config.validation_level)
        if config.validation_level is not None
        else None
    )

    warnings: list[str] = []
    manifest: DatasetSplitManifest | None = None
    splits_map: dict[str, BaseVisionDataset | VisionDatasetSplitSubset]

    if config.split_manifest is not None:
        manifest = config.split_manifest
        subsets = apply_split_manifest(
            dataset,
            manifest,
            allow_reordered=config.allow_reordered,
        )
        splits_map = dict(subsets)
    elif config.split_ratios is not None:
        manifest = split_vision_dataset(
            dataset,
            config.split_ratios,
            seed=config.split_seed,
            strategy=config.split_strategy,
            labels=config.stratify_labels,
            groups=config.groups,
        )
        subsets = apply_split_manifest(dataset, manifest)
        splits_map = dict(subsets)
    else:
        splits_map = {config.split: dataset}

    vocab = getattr(dataset, "optional_vocabulary", dataset.vocabulary)
    ignore_idx = (
        getattr(dataset, "ignore_index", None)
        if config.task_type == "semantic_segmentation"
        else None
    )
    target_names = (
        getattr(dataset, "target_names", None) if config.task_type == "regression" else None
    )
    units = getattr(dataset, "units", None) if config.task_type == "regression" else None
    unit = getattr(dataset, "unit", None) if config.task_type == "counting" else None

    return PreparedDatasetBundle(
        source_dataset=dataset,
        dataset_reference=dataset.to_dataset_reference(),
        task_type=config.task_type,
        vocabulary=vocab,
        input_spec=dataset.input_spec,
        preprocessing=config.preprocessing,
        split_manifest=manifest,
        splits=MappingProxyType(splits_map),
        validation_report=val_report,
        warnings=tuple(warnings),
        ignore_index=ignore_idx,
        target_names=target_names,
        units=units,
        unit=unit,
    )


__all__ = [
    "PreparedDatasetBundle",
    "prepare_dataset",
]
