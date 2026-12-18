"""Generic deterministic dataset splitting and manifest contracts.

Purpose:
    Provide Vision-agnostic, immutable split manifests and reproducible
    random, stratified, and group dataset splitting bound to stable entry IDs
    and source ``DatasetReference`` hashes.

Public Interfaces:
    - ``SPLIT_MANIFEST_FORMAT_VERSION``
    - ``SUPPORTED_SPLIT_STRATEGIES``
    - ``SPLIT_ALGORITHM_VERSIONS``
    - ``SplitStrategy``
    - ``DatasetSplitManifest``
    - ``compute_entry_ids_hash``
    - ``split_dataset_entries``

Dependencies:
    ``collections.abc``, ``dataclasses``, ``math``, ``types``, ``typing``,
    ``torch``, ``uvm.core.exceptions``, ``uvm.core.reproducibility``,
    ``uvm.core.schema``, ``uvm.core.specs``.
    Never imports ``uvm.vision`` or ``uvm.data.vision``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import torch

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.reproducibility import create_generator
from uvm.core.schema import (
    canonical_json_sha256,
    unfreeze_to_json,
    validate_finite_float,
    validate_non_empty_str,
    validate_non_negative_int,
)
from uvm.core.specs import DatasetReference

SPLIT_MANIFEST_FORMAT_VERSION = 1
SplitStrategy = Literal["random", "stratified", "group"]
SUPPORTED_SPLIT_STRATEGIES: tuple[SplitStrategy, ...] = ("random", "stratified", "group")
SPLIT_ALGORITHM_VERSIONS: Mapping[SplitStrategy, str] = MappingProxyType(
    {
        "random": "random_v1",
        "stratified": "stratified_v1",
        "group": "group_v1",
    }
)
_ALGORITHM_TO_STRATEGY: Mapping[str, SplitStrategy] = MappingProxyType(
    {v: k for k, v in SPLIT_ALGORITHM_VERSIONS.items()}
)


def _validate_entry_ids(entry_ids: Sequence[str], *, context: str) -> tuple[str, ...]:
    if isinstance(entry_ids, (str, bytes)) or not isinstance(entry_ids, Sequence):
        raise UVMConfigError(f"{context} must be a Sequence[str], got {type(entry_ids).__name__}.")
    if len(entry_ids) == 0:
        raise UVMDataValidationError(f"{context} cannot be empty.")
    cleaned: list[str] = []
    seen: set[str] = set()
    for idx, raw_id in enumerate(entry_ids):
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise UVMDataValidationError(
                f"{context}[{idx}] must be a non-empty string, got {raw_id!r}."
            )
        norm_id = raw_id.strip()
        if norm_id in seen:
            raise UVMDataValidationError(
                f"Duplicate dataset entry_id {norm_id!r} detected in {context}."
            )
        seen.add(norm_id)
        cleaned.append(norm_id)
    return tuple(cleaned)


def compute_entry_ids_hash(entry_ids: Sequence[str]) -> str:
    """Compute canonical SHA-256 over an ordered sequence of unique entry IDs."""
    cleaned = _validate_entry_ids(entry_ids, context="entry_ids")
    return canonical_json_sha256({"entry_ids": list(cleaned)}, label="entry_ids")


def _validate_ratios(ratios: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(ratios, Mapping) or len(ratios) == 0:
        raise UVMConfigError("ratios must be a non-empty Mapping[str, float].")
    cleaned: dict[str, float] = {}
    total = 0.0
    for raw_name, raw_val in ratios.items():
        name = validate_non_empty_str(raw_name, "ratios key")
        val = validate_finite_float(raw_val, f"ratios[{name!r}]")
        if val <= 0.0 or val > 1.0:
            raise UVMConfigError(
                f"ratios[{name!r}] must be in (0.0, 1.0], got {val}."
            )
        cleaned[name] = val
        total += val
    if abs(total - 1.0) > 1e-6:
        raise UVMConfigError(f"Split ratios must sum to 1.0 (within 1e-6), got {total}.")
    return cleaned


def _validate_source_dataset_ref(source_dataset: DatasetReference) -> DatasetReference:
    if not isinstance(source_dataset, DatasetReference):
        raise UVMConfigError(
            f"source_dataset must be DatasetReference, got {type(source_dataset).__name__}."
        )
    if source_dataset.content_hash is None:
        raise UVMDataValidationError(
            "source_dataset must include a non-empty content_hash for split binding."
        )
    if source_dataset.num_samples is None or source_dataset.num_samples <= 0:
        raise UVMDataValidationError(
            "source_dataset must include a positive num_samples for split binding."
        )
    return source_dataset


def _allocate_counts(total: int, ratios: Mapping[str, float]) -> dict[str, int]:
    if total < len(ratios):
        raise UVMDataValidationError(
            f"Cannot partition {total} samples into {len(ratios)} non-empty splits."
        )
    names = list(ratios.keys())
    exact = [total * ratios[name] for name in names]
    floors = [int(x) for x in exact]
    remainder = total - sum(floors)
    # Deterministic largest-remainder tie-broken by split declaration order.
    order = sorted(range(len(names)), key=lambda i: (-(exact[i] - floors[i]), i))
    for i in order[:remainder]:
        floors[i] += 1
    counts = {names[i]: floors[i] for i in range(len(names))}
    for name, count in counts.items():
        if count <= 0:
            raise UVMDataValidationError(
                f"Split {name!r} received 0 samples for total={total} and ratio={ratios[name]}."
            )
    return counts


def _shuffled_positions(n: int, generator: torch.Generator) -> list[int]:
    perm = torch.randperm(n, generator=generator, device="cpu")
    return [int(x) for x in perm.tolist()]


@dataclass(frozen=True)
class DatasetSplitManifest:
    """Immutable, hashed dataset split manifest bound to stable entry IDs."""

    algorithm: str
    source_dataset: DatasetReference
    entry_ids_hash: str
    seed: int
    ratios: Mapping[str, float]
    split_entry_ids: Mapping[str, tuple[str, ...]]
    format_version: int = SPLIT_MANIFEST_FORMAT_VERSION
    order_independent_content_hash: str | None = None
    manifest_hash: str = ""

    def __post_init__(self) -> None:
        if (
            isinstance(self.format_version, bool)
            or not isinstance(self.format_version, int)
            or self.format_version != SPLIT_MANIFEST_FORMAT_VERSION
        ):
            raise UVMConfigError(
                f"Unsupported split manifest format_version {self.format_version!r}; "
                f"expected {SPLIT_MANIFEST_FORMAT_VERSION}."
            )
        alg = validate_non_empty_str(self.algorithm, "DatasetSplitManifest.algorithm")
        if alg not in _ALGORITHM_TO_STRATEGY:
            raise UVMConfigError(
                f"Unsupported split algorithm {alg!r}; expected one of "
                f"{sorted(_ALGORITHM_TO_STRATEGY)}."
            )
        src = _validate_source_dataset_ref(self.source_dataset)
        ids_hash = validate_non_empty_str(
            self.entry_ids_hash, "DatasetSplitManifest.entry_ids_hash"
        )
        seed_val = validate_non_negative_int(self.seed, "DatasetSplitManifest.seed")
        cleaned_ratios = _validate_ratios(self.ratios)

        if not isinstance(self.split_entry_ids, Mapping) or len(self.split_entry_ids) == 0:
            raise UVMConfigError("split_entry_ids must be a non-empty Mapping.")
        if set(self.split_entry_ids.keys()) != set(cleaned_ratios.keys()):
            raise UVMConfigError(
                f"split_entry_ids keys {sorted(self.split_entry_ids.keys())} must match "
                f"ratios keys {sorted(cleaned_ratios.keys())}."
            )

        frozen_splits: dict[str, tuple[str, ...]] = {}
        seen_all: set[str] = set()
        total_assigned = 0
        for split_name in cleaned_ratios:
            raw_ids = self.split_entry_ids[split_name]
            if isinstance(raw_ids, (str, bytes)) or not isinstance(raw_ids, Sequence):
                raise UVMConfigError(
                    f"split_entry_ids[{split_name!r}] must be a Sequence[str]."
                )
            if len(raw_ids) == 0:
                raise UVMDataValidationError(
                    f"split_entry_ids[{split_name!r}] cannot be empty."
                )
            split_list: list[str] = []
            for item in raw_ids:
                if not isinstance(item, str) or not item.strip():
                    raise UVMDataValidationError(
                        f"split_entry_ids[{split_name!r}] contains invalid entry_id {item!r}."
                    )
                norm = item.strip()
                if norm in seen_all:
                    raise UVMDataValidationError(
                        f"Entry ID {norm!r} appears in multiple splits or duplicates within "
                        f"split {split_name!r}."
                    )
                seen_all.add(norm)
                split_list.append(norm)
            frozen_splits[split_name] = tuple(split_list)
            total_assigned += len(split_list)

        if total_assigned != src.num_samples:
            raise UVMDataValidationError(
                f"Split manifest assigns {total_assigned} entries, but "
                f"source_dataset.num_samples={src.num_samples}."
            )

        object.__setattr__(self, "algorithm", alg)
        object.__setattr__(self, "source_dataset", src)
        object.__setattr__(self, "entry_ids_hash", ids_hash)
        object.__setattr__(self, "seed", seed_val)
        object.__setattr__(self, "ratios", MappingProxyType(cleaned_ratios))
        object.__setattr__(self, "split_entry_ids", MappingProxyType(frozen_splits))

        norm_oich: str | None = None
        if self.order_independent_content_hash is not None:
            norm_oich = validate_non_empty_str(
                self.order_independent_content_hash,
                "DatasetSplitManifest.order_independent_content_hash",
            )
        object.__setattr__(self, "order_independent_content_hash", norm_oich)

        expected_hash = self.compute_hash()
        if not self.manifest_hash:
            object.__setattr__(self, "manifest_hash", expected_hash)
        else:
            provided = validate_non_empty_str(
                self.manifest_hash, "DatasetSplitManifest.manifest_hash"
            )
            if provided != expected_hash:
                raise UVMDataValidationError(
                    "DatasetSplitManifest.manifest_hash verification failed "
                    f"(expected {expected_hash}, got {provided})."
                )
            object.__setattr__(self, "manifest_hash", provided)

    @property
    def strategy(self) -> SplitStrategy:
        return _ALGORITHM_TO_STRATEGY[self.algorithm]

    @property
    def split_names(self) -> tuple[str, ...]:
        return tuple(self.ratios.keys())

    @property
    def total_samples(self) -> int:
        return sum(len(v) for v in self.split_entry_ids.values())

    def compute_hash(self) -> str:
        """Compute canonical SHA-256 digest over manifest identity and partitions."""
        payload = {
            "format_version": self.format_version,
            "algorithm": self.algorithm,
            "source_dataset": self.source_dataset.to_dict(),
            "entry_ids_hash": self.entry_ids_hash,
            "seed": self.seed,
            "ratios": dict(self.ratios),
            "split_entry_ids": {k: list(v) for k, v in self.split_entry_ids.items()},
            "order_independent_content_hash": self.order_independent_content_hash,
        }
        return canonical_json_sha256(payload, label="DatasetSplitManifest")

    def to_dict(self) -> dict[str, Any]:
        """Serialize manifest to deterministic JSON-compatible primitives."""
        return {
            "format_version": self.format_version,
            "algorithm": self.algorithm,
            "source_dataset": self.source_dataset.to_dict(),
            "entry_ids_hash": self.entry_ids_hash,
            "seed": self.seed,
            "ratios": dict(self.ratios),
            "split_entry_ids": {k: list(v) for k, v in self.split_entry_ids.items()},
            "order_independent_content_hash": self.order_independent_content_hash,
            "manifest_hash": self.manifest_hash,
        }

    def __getstate__(self) -> dict[str, Any]:
        return self.to_dict()

    def __setstate__(self, state: dict[str, Any]) -> None:
        restored = DatasetSplitManifest.from_dict(state)
        for attr in (
            "format_version",
            "algorithm",
            "source_dataset",
            "entry_ids_hash",
            "seed",
            "ratios",
            "split_entry_ids",
            "order_independent_content_hash",
            "manifest_hash",
        ):
            object.__setattr__(self, attr, getattr(restored, attr))

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> DatasetSplitManifest:
        """Deserialize and verify a ``DatasetSplitManifest`` dictionary."""
        if not isinstance(payload, Mapping):
            raise UVMConfigError(
                f"DatasetSplitManifest payload must be a Mapping, got {type(payload).__name__}."
            )
        allowed = {
            "format_version",
            "algorithm",
            "source_dataset",
            "entry_ids_hash",
            "seed",
            "ratios",
            "split_entry_ids",
            "order_independent_content_hash",
            "manifest_hash",
        }
        unknown = set(payload.keys()) - allowed
        if unknown:
            raise UVMConfigError(
                f"Unknown fields in DatasetSplitManifest payload: {sorted(unknown)!r}."
            )
        if "manifest_hash" not in payload or not payload["manifest_hash"]:
            raise UVMDataValidationError(
                "Serialized DatasetSplitManifest must include non-empty 'manifest_hash'."
            )
        raw_src = unfreeze_to_json(
            payload.get("source_dataset"), "DatasetSplitManifest.source_dataset"
        )
        src = DatasetReference.from_dict(raw_src)
        raw_splits = payload.get("split_entry_ids")
        if not isinstance(raw_splits, Mapping):
            raise UVMConfigError("DatasetSplitManifest.split_entry_ids must be a Mapping.")
        splits_tuple_map = {
            str(k): tuple(v) if isinstance(v, (list, tuple)) else v
            for k, v in raw_splits.items()
        }
        return cls(
            format_version=payload.get("format_version", -1),
            algorithm=payload.get("algorithm", ""),
            source_dataset=src,
            entry_ids_hash=payload.get("entry_ids_hash", ""),
            seed=payload.get("seed", -1),
            ratios=payload.get("ratios", {}),
            split_entry_ids=splits_tuple_map,
            order_independent_content_hash=payload.get("order_independent_content_hash"),
            manifest_hash=payload.get("manifest_hash", ""),
        )

    def validate_against_dataset(
        self,
        dataset_ref: DatasetReference,
        entry_ids: Sequence[str],
        *,
        allow_reordered: bool = False,
        order_independent_content_hash: str | None = None,
    ) -> Mapping[str, tuple[int, ...]]:
        """Validate ``dataset_ref`` and ``entry_ids`` and resolve split index tuples."""
        if not isinstance(dataset_ref, DatasetReference):
            raise UVMConfigError(
                f"dataset_ref must be DatasetReference, got {type(dataset_ref).__name__}."
            )
        if not isinstance(allow_reordered, bool):
            raise UVMConfigError("allow_reordered must be a bool.")

        if (
            dataset_ref.dataset_name != self.source_dataset.dataset_name
            or dataset_ref.version != self.source_dataset.version
        ):
            raise UVMDataValidationError(
                "Dataset identity mismatch against split manifest: expected "
                f"({self.source_dataset.dataset_name!r}, v{self.source_dataset.version!r}), "
                f"got ({dataset_ref.dataset_name!r}, v{dataset_ref.version!r})."
            )
        if dataset_ref.content_hash is None:
            raise UVMDataValidationError(
                "Target DatasetReference must include content_hash for split validation."
            )

        cleaned_ids = _validate_entry_ids(entry_ids, context="dataset entry_ids")
        if len(cleaned_ids) != self.source_dataset.num_samples:
            raise UVMDataValidationError(
                f"Dataset size {len(cleaned_ids)} mismatches manifest num_samples="
                f"{self.source_dataset.num_samples}."
            )

        id_to_index = {entry_id: idx for idx, entry_id in enumerate(cleaned_ids)}
        manifest_ids = {
            eid for split_tuple in self.split_entry_ids.values() for eid in split_tuple
        }
        if set(id_to_index.keys()) != manifest_ids:
            raise UVMDataValidationError(
                "Dataset entry IDs do not match the entry IDs recorded in the split manifest."
            )

        content_matches = dataset_ref.content_hash == self.source_dataset.content_hash
        observed_order_hash = compute_entry_ids_hash(cleaned_ids)
        order_matches = observed_order_hash == self.entry_ids_hash

        if not allow_reordered:
            if not content_matches:
                raise UVMDataValidationError(
                    "Dataset content_hash mismatch against split manifest: "
                    f"expected {self.source_dataset.content_hash!r}, "
                    f"got {dataset_ref.content_hash!r}."
                )
            if not order_matches:
                raise UVMDataValidationError(
                    "Dataset entry ordering changed relative to split manifest "
                    "(pass allow_reordered=True to resolve by stable entry_id)."
                )
        else:
            if not content_matches or not order_matches:
                if (
                    self.order_independent_content_hash is None
                    or order_independent_content_hash is None
                ):
                    raise UVMDataValidationError(
                        "Dataset content_hash or entry ordering changed relative to split "
                        "manifest and no order_independent_content_hash is available to verify "
                        "content integrity."
                    )
                if order_independent_content_hash != self.order_independent_content_hash:
                    raise UVMDataValidationError(
                        "Dataset order-independent content hash mismatch against split manifest: "
                        "underlying dataset content or annotations changed."
                    )
            elif (
                self.order_independent_content_hash is not None
                and order_independent_content_hash is not None
                and order_independent_content_hash != self.order_independent_content_hash
            ):
                raise UVMDataValidationError(
                    "Dataset order-independent content hash mismatch against split manifest: "
                    "underlying dataset content or annotations changed."
                )

        resolved: dict[str, tuple[int, ...]] = {}
        for split_name, split_ids in self.split_entry_ids.items():
            resolved[split_name] = tuple(id_to_index[eid] for eid in split_ids)
        return MappingProxyType(resolved)


def split_dataset_entries(
    entry_ids: Sequence[str],
    source_dataset: DatasetReference,
    ratios: Mapping[str, float],
    *,
    seed: int,
    strategy: SplitStrategy = "random",
    labels: Sequence[Any] | None = None,
    groups: Sequence[Any] | None = None,
    order_independent_content_hash: str | None = None,
) -> DatasetSplitManifest:
    """Deterministically partition unique ``entry_ids`` into a ``DatasetSplitManifest``."""
    cleaned_ids = _validate_entry_ids(entry_ids, context="entry_ids")
    src = _validate_source_dataset_ref(source_dataset)
    if src.num_samples != len(cleaned_ids):
        raise UVMDataValidationError(
            f"source_dataset.num_samples ({src.num_samples}) != "
            f"len(entry_ids) ({len(cleaned_ids)})."
        )
    cleaned_ratios = _validate_ratios(ratios)
    seed_val = validate_non_negative_int(seed, "seed")
    if strategy not in SUPPORTED_SPLIT_STRATEGIES:
        raise UVMConfigError(
            f"Unsupported split strategy {strategy!r}; "
            f"expected one of {SUPPORTED_SPLIT_STRATEGIES}."
        )

    gen = create_generator(seed_val, device="cpu")
    n = len(cleaned_ids)
    split_names = list(cleaned_ratios.keys())
    split_buckets: dict[str, list[str]] = {name: [] for name in split_names}

    if strategy == "random":
        if labels is not None or groups is not None:
            raise UVMConfigError("random split does not accept labels or groups.")
        counts = _allocate_counts(n, cleaned_ratios)
        perm = _shuffled_positions(n, gen)
        cursor = 0
        for name in split_names:
            c = counts[name]
            split_buckets[name] = [cleaned_ids[pos] for pos in perm[cursor : cursor + c]]
            cursor += c

    elif strategy == "stratified":
        if groups is not None:
            raise UVMConfigError("stratified split does not accept groups.")
        if labels is None or isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
            raise UVMConfigError("stratified split requires a Sequence of labels.")
        if len(labels) != n:
            raise UVMDataValidationError(
                f"labels length ({len(labels)}) must match entry_ids length ({n})."
            )
        by_class: dict[str, list[int]] = defaultdict(list)
        for idx, raw_lbl in enumerate(labels):
            if raw_lbl is None or isinstance(raw_lbl, (dict, list, set)):
                raise UVMDataValidationError(
                    f"Invalid stratification label at index {idx}: {raw_lbl!r}."
                )
            by_class[repr(raw_lbl)].append(idx)

        # Sort classes deterministically, shuffle indices within each class, and allocate.
        for cls_key in sorted(by_class.keys()):
            cls_indices = by_class[cls_key]
            perm = _shuffled_positions(len(cls_indices), gen)
            shuffled = [cls_indices[p] for p in perm]
            if len(shuffled) >= len(split_names):
                cls_counts = _allocate_counts(len(shuffled), cleaned_ratios)
            else:
                # Fewer samples in this class than splits: assign by largest ratio order.
                cls_counts = {name: 0 for name in split_names}
                priority = sorted(
                    split_names, key=lambda s: (-cleaned_ratios[s], split_names.index(s))
                )
                for k in range(len(shuffled)):
                    cls_counts[priority[k]] += 1
            cursor = 0
            for name in split_names:
                c = cls_counts[name]
                for pos in shuffled[cursor : cursor + c]:
                    split_buckets[name].append(cleaned_ids[pos])
                cursor += c

        for name in split_names:
            if not split_buckets[name]:
                raise UVMDataValidationError(
                    f"Stratified split {name!r} received 0 samples; adjust ratios or dataset."
                )

    else:  # strategy == "group"
        if labels is not None:
            raise UVMConfigError("group split does not accept labels.")
        if groups is None or isinstance(groups, (str, bytes)) or not isinstance(groups, Sequence):
            raise UVMConfigError("group split requires a Sequence of groups.")
        if len(groups) != n:
            raise UVMDataValidationError(
                f"groups length ({len(groups)}) must match entry_ids length ({n})."
            )
        by_group: dict[str, list[int]] = defaultdict(list)
        for idx, raw_grp in enumerate(groups):
            if raw_grp is None or (isinstance(raw_grp, str) and not raw_grp.strip()):
                raise UVMDataValidationError(
                    f"Invalid empty/None group identifier at index {idx}: {raw_grp!r}."
                )
            by_group[repr(raw_grp)].append(idx)

        group_keys = sorted(by_group.keys())
        if len(group_keys) < len(split_names):
            raise UVMDataValidationError(
                f"Group split requires at least {len(split_names)} distinct groups "
                f"for {len(split_names)} splits, got {len(group_keys)}."
            )
        perm = _shuffled_positions(len(group_keys), gen)
        shuffled_groups = [group_keys[p] for p in perm]

        # Seed one group per split first so every split is non-empty, then greedily balance
        # remaining groups toward target sample counts without ever splitting a group.
        target_counts = {name: n * cleaned_ratios[name] for name in split_names}
        current_counts = {name: 0 for name in split_names}
        for i, name in enumerate(split_names):
            gkey = shuffled_groups[i]
            for idx in by_group[gkey]:
                split_buckets[name].append(cleaned_ids[idx])
            current_counts[name] += len(by_group[gkey])

        for gkey in shuffled_groups[len(split_names) :]:
            # Pick split with greatest deficit (target - current) / target.
            best_split = max(
                split_names,
                key=lambda s: (
                    (target_counts[s] - current_counts[s]) / max(target_counts[s], 1.0),
                    -split_names.index(s),
                ),
            )
            for idx in by_group[gkey]:
                split_buckets[best_split].append(cleaned_ids[idx])
            current_counts[best_split] += len(by_group[gkey])

    return DatasetSplitManifest(
        format_version=SPLIT_MANIFEST_FORMAT_VERSION,
        algorithm=SPLIT_ALGORITHM_VERSIONS[strategy],
        source_dataset=src,
        entry_ids_hash=compute_entry_ids_hash(cleaned_ids),
        seed=seed_val,
        ratios=cleaned_ratios,
        split_entry_ids={k: tuple(v) for k, v in split_buckets.items()},
        order_independent_content_hash=order_independent_content_hash,
    )


__all__ = [
    "SPLIT_ALGORITHM_VERSIONS",
    "SPLIT_MANIFEST_FORMAT_VERSION",
    "SUPPORTED_SPLIT_STRATEGIES",
    "DatasetSplitManifest",
    "SplitStrategy",
    "compute_entry_ids_hash",
    "split_dataset_entries",
]
