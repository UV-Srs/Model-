"""Vision dataset splitting, identity validation, and split-leakage checks.

Purpose:
    Bind ``DatasetSplitManifest`` to ``BaseVisionDataset`` instances using stable
    entry IDs, enforce dataset identity/ordering checks, detect group/entry
    leakage, and expose picklable split subset views.

Public Interfaces:
    - ``VisionDatasetSplitSubset``
    - ``resolve_vision_entry_ids``
    - ``validate_split_non_leakage``
    - ``split_vision_dataset``
    - ``apply_split_manifest``

Dependencies:
    ``collections.abc``, ``types``, ``typing``, ``uvm.core.exceptions``,
    ``uvm.core.schema``, ``uvm.core.specs``, ``uvm.data.splits``,
    ``uvm.data.vision.contracts``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.schema import ClassVocabulary, canonical_json_sha256, validate_non_empty_str
from uvm.core.specs import DatasetReference
from uvm.data.splits import (
    DatasetSplitManifest,
    SplitStrategy,
    split_dataset_entries,
)
from uvm.data.vision.contracts import (
    BaseVisionDataset,
    DatasetIndexEntry,
    VisionDatasetConfig,
    VisionTaskKind,
)
from uvm.data.vision.io import sha256_file
from uvm.vision.core import VisionInputSpec


def resolve_vision_entry_ids(dataset: BaseVisionDataset) -> tuple[str, ...]:
    """Resolve unique, stable entry IDs for every sample in ``dataset``."""
    if not isinstance(dataset, BaseVisionDataset):
        raise UVMConfigError(
            f"dataset must be a BaseVisionDataset, got {type(dataset).__name__}."
        )
    entries = dataset._entries
    if len(entries) == 0:
        raise UVMDataValidationError("Cannot resolve entry IDs from an empty Vision dataset.")

    resolved: list[str] = []
    seen: set[str] = set()
    for idx, entry in enumerate(entries):
        if entry.image_id is not None:
            raw_id = str(entry.image_id).strip()
        else:
            raw_id = entry.rel_image_path.strip()
        if not raw_id:
            raise UVMDataValidationError(
                f"Entry {idx} in dataset {dataset.dataset_name!r} has an empty entry_id."
            )
        if raw_id in seen:
            raise UVMDataValidationError(
                f"Duplicate entry_id {raw_id!r} in dataset {dataset.dataset_name!r} at index {idx}."
            )
        seen.add(raw_id)
        resolved.append(raw_id)
    return tuple(resolved)


def compute_vision_order_independent_content_hash(dataset: BaseVisionDataset) -> str:
    """Compute a canonical SHA-256 over dataset content independent of entry row order.

    When ``dataset.config.hash_mode == "sha256"``, each image file's SHA-256 digest is
    included, detecting any byte-level image modification (including same-size changes).
    When ``hash_mode == "metadata"``, only ``file_size_bytes`` and annotation/entry
    metadata are hashed, so same-size image-byte modifications are not detected.
    """
    entry_ids = resolve_vision_entry_ids(dataset)
    hash_mode = dataset.config.hash_mode
    records: list[dict[str, Any]] = []
    img_sha_cache: dict[str, str] = {}
    mask_meta_cache: dict[str, tuple[int, str | None]] = {}
    for eid, entry in sorted(zip(entry_ids, dataset._entries, strict=True), key=lambda p: p[0]):
        rec: dict[str, Any] = {
            "entry_id": eid,
            "rel_image_path": entry.rel_image_path,
            "file_size_bytes": entry.file_size_bytes,
            "recorded_size": list(entry.recorded_size) if entry.recorded_size is not None else None,
            "label": entry.label,
            "boxes": [list(b) for b in entry.boxes] if entry.boxes is not None else None,
            "box_format": entry.box_format,
            "coordinate_system": entry.coordinate_system,
            "labels": list(entry.labels) if entry.labels is not None else None,
            "is_difficult": (
                list(entry.is_difficult) if entry.is_difficult is not None else None
            ),
            "is_crowd": list(entry.is_crowd) if entry.is_crowd is not None else None,
            "metadata_items": [[k, v] for k, v in sorted(entry.metadata_items)],
        }
        if hash_mode == "sha256":
            if entry.rel_image_path not in img_sha_cache:
                full_img_path = dataset._root_resolved.joinpath(*entry.rel_image_path.split("/"))
                img_sha_cache[entry.rel_image_path] = sha256_file(full_img_path)
            rec["sha256"] = img_sha_cache[entry.rel_image_path]
        if entry.rel_mask_path is not None:
            if entry.rel_mask_path not in mask_meta_cache:
                full_mask_path = dataset._root_resolved.joinpath(*entry.rel_mask_path.split("/"))
                if not full_mask_path.is_file():
                    raise UVMDataValidationError(
                        f"Segmentation mask file not found: {entry.rel_mask_path!r}."
                    )
                mask_size = int(full_mask_path.stat().st_size)
                mask_sha = sha256_file(full_mask_path) if hash_mode == "sha256" else None
                mask_meta_cache[entry.rel_mask_path] = (mask_size, mask_sha)
            m_size, m_sha = mask_meta_cache[entry.rel_mask_path]
            rec["mask_path"] = entry.rel_mask_path
            rec["mask_size_bytes"] = m_size
            if m_sha is not None:
                rec["mask_sha256"] = m_sha
        if entry.regression_targets is not None:
            rec["regression_targets"] = list(entry.regression_targets)
            rec["regression_valid_mask"] = (
                list(entry.regression_valid_mask)
                if entry.regression_valid_mask is not None
                else None
            )
        if entry.count is not None:
            rec["count"] = entry.count
        records.append(rec)

    payload = {
        "adapter_name": dataset.adapter_name,
        "task_type": dataset._task_type,
        "dataset_name": dataset.dataset_name,
        "split": dataset.split,
        "version": dataset.config.version,
        "hash_mode": hash_mode,
        "vocabulary_hash": (
            str(dataset._vocab_dict["vocabulary_hash"])
            if dataset._vocab_dict is not None
            else None
        ),
        "records": records,
    }
    return canonical_json_sha256(payload, label="VisionOrderIndependentContentHash")


def validate_split_non_leakage(
    manifest: DatasetSplitManifest,
    *,
    groups: Mapping[str, Any] | None = None,
) -> None:
    """Verify split entry IDs are disjoint and no group leaks across splits."""
    if not isinstance(manifest, DatasetSplitManifest):
        raise UVMConfigError(
            f"manifest must be DatasetSplitManifest, got {type(manifest).__name__}."
        )
    seen_entries: dict[str, str] = {}
    for split_name, entry_ids in manifest.split_entry_ids.items():
        for eid in entry_ids:
            if eid in seen_entries:
                raise UVMDataValidationError(
                    f"Entry {eid!r} leaks across splits {seen_entries[eid]!r} and {split_name!r}."
                )
            seen_entries[eid] = split_name

    if groups is None:
        return
    if not isinstance(groups, Mapping):
        raise UVMConfigError(f"groups must be a Mapping or None, got {type(groups).__name__}.")

    group_to_split: dict[str, str] = {}
    for split_name, entry_ids in manifest.split_entry_ids.items():
        for eid in entry_ids:
            if eid not in groups:
                raise UVMDataValidationError(
                    f"Missing group assignment for entry_id {eid!r} in leakage check."
                )
            raw_grp = groups[eid]
            if raw_grp is None or (isinstance(raw_grp, str) and not raw_grp.strip()):
                raise UVMDataValidationError(
                    f"Invalid empty/None group value for entry_id {eid!r}: {raw_grp!r}."
                )
            grp_key = repr(raw_grp)
            if grp_key in group_to_split and group_to_split[grp_key] != split_name:
                raise UVMDataValidationError(
                    f"Group {raw_grp!r} leaks across splits "
                    f"{group_to_split[grp_key]!r} and {split_name!r}."
                )
            group_to_split[grp_key] = split_name


def split_vision_dataset(
    dataset: BaseVisionDataset,
    ratios: Mapping[str, float],
    *,
    seed: int,
    strategy: SplitStrategy = "random",
    labels: Sequence[Any] | None = None,
    groups: Sequence[Any] | None = None,
) -> DatasetSplitManifest:
    """Create a reproducible ``DatasetSplitManifest`` for a ``BaseVisionDataset``."""
    entry_ids = resolve_vision_entry_ids(dataset)
    resolved_labels = labels
    if strategy == "stratified" and resolved_labels is None:
        if dataset._task_type != "classification":
            raise UVMConfigError(
                "Stratified splitting on non-classification Vision datasets requires "
                "explicit 'labels' sequence."
            )
        resolved_labels = [entry.label for entry in dataset._entries]

    return split_dataset_entries(
        entry_ids,
        dataset.to_dataset_reference(),
        ratios,
        seed=seed,
        strategy=strategy,
        labels=resolved_labels,
        groups=groups,
        order_independent_content_hash=compute_vision_order_independent_content_hash(dataset),
    )


class VisionDatasetSplitSubset:
    """Picklable split view over a ``BaseVisionDataset`` bound to a ``DatasetSplitManifest``."""

    def __init__(
        self,
        source_dataset: BaseVisionDataset,
        split_name: str,
        indices: tuple[int, ...],
        manifest: DatasetSplitManifest,
    ) -> None:
        if not isinstance(source_dataset, BaseVisionDataset):
            raise UVMConfigError(
                f"source_dataset must be BaseVisionDataset, got {type(source_dataset).__name__}."
            )
        cleaned_split = validate_non_empty_str(split_name, "split_name")
        if not isinstance(manifest, DatasetSplitManifest):
            raise UVMConfigError(
                f"manifest must be DatasetSplitManifest, got {type(manifest).__name__}."
            )
        if cleaned_split not in manifest.split_entry_ids:
            raise UVMConfigError(
                f"split_name {cleaned_split!r} not found in manifest {manifest.split_names!r}."
            )
        if len(indices) == 0:
            raise UVMDataValidationError(f"Split subset {cleaned_split!r} cannot be empty.")
        self._source_dataset = source_dataset
        self._split_name = cleaned_split
        self._indices = tuple(indices)
        self._manifest = manifest

    @property
    def source_dataset(self) -> BaseVisionDataset:
        return self._source_dataset

    @property
    def split_name(self) -> str:
        return self._split_name

    @property
    def indices(self) -> tuple[int, ...]:
        return self._indices

    @property
    def manifest(self) -> DatasetSplitManifest:
        return self._manifest

    @property
    def task_type(self) -> VisionTaskKind:
        return self._source_dataset._task_type

    @property
    def config(self) -> VisionDatasetConfig:
        return self._source_dataset.config

    @property
    def input_spec(self) -> VisionInputSpec:
        return self._source_dataset.input_spec

    @property
    def vocabulary(self) -> ClassVocabulary:
        return self._source_dataset.vocabulary

    @property
    def entries(self) -> tuple[DatasetIndexEntry, ...]:
        src_entries = self._source_dataset._entries
        return tuple(src_entries[i] for i in self._indices)

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, index: int) -> Any:
        if isinstance(index, bool) or not isinstance(index, int):
            raise UVMConfigError(f"Dataset index must be an int, got {index!r}.")
        n = len(self._indices)
        norm = index + n if index < 0 else index
        if norm < 0 or norm >= n:
            raise IndexError(f"Split subset index {index} out of range for size {n}.")
        src_ds: Any = self._source_dataset
        return src_ds[self._indices[norm]]

    def to_dataset_reference(self) -> DatasetReference:
        """Build a split-scoped ``DatasetReference`` bound to the manifest hash."""
        src_ref = self._source_dataset.to_dataset_reference()
        meta = dict(src_ref.metadata)
        meta["source_split"] = src_ref.split
        meta["split_manifest_hash"] = self._manifest.manifest_hash
        return DatasetReference(
            dataset_name=src_ref.dataset_name,
            split=self._split_name,
            version=src_ref.version,
            num_samples=len(self._indices),
            content_hash=src_ref.content_hash,
            uri=src_ref.uri,
            metadata=meta,
        )


def apply_split_manifest(
    dataset: BaseVisionDataset,
    manifest: DatasetSplitManifest,
    *,
    allow_reordered: bool = False,
    groups: Mapping[str, Any] | None = None,
) -> Mapping[str, VisionDatasetSplitSubset]:
    """Validate ``dataset`` against ``manifest`` and return split subset views.

    Note:
        Image-byte integrity under ``allow_reordered=True`` follows
        ``dataset.config.hash_mode``: ``"sha256"`` detects any image-byte change,
        whereas ``"metadata"`` verifies ``file_size_bytes`` and annotation metadata only.
    """
    if not isinstance(manifest, DatasetSplitManifest):
        raise UVMConfigError(
            f"manifest must be DatasetSplitManifest, got {type(manifest).__name__}."
        )
    entry_ids = resolve_vision_entry_ids(dataset)
    resolved_indices = manifest.validate_against_dataset(
        dataset.to_dataset_reference(),
        entry_ids,
        allow_reordered=allow_reordered,
        order_independent_content_hash=compute_vision_order_independent_content_hash(dataset),
    )
    validate_split_non_leakage(manifest, groups=groups)
    return MappingProxyType(
        {
            split_name: VisionDatasetSplitSubset(
                source_dataset=dataset,
                split_name=split_name,
                indices=indices,
                manifest=manifest,
            )
            for split_name, indices in resolved_indices.items()
        }
    )


__all__ = [
    "VisionDatasetSplitSubset",
    "apply_split_manifest",
    "compute_vision_order_independent_content_hash",
    "resolve_vision_entry_ids",
    "split_vision_dataset",
    "validate_split_non_leakage",
]
