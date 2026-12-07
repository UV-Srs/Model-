"""Deterministic epoch-aware sampling and generic batch iteration utilities.

Purpose:
    Provide reproducible sample index permutation and batching over indexable
    datasets/sequences without mutating global RNG state, supporting tensors,
    mappings, lists, tuples, and nested batch structures cleanly across CPU and CUDA.

Public Interfaces:
    - ``DeterministicEpochSampler``
    - ``collate_batch``
    - ``DeterministicBatchLoader``

Dependencies:
    ``collections.abc``, ``typing``, ``torch``, ``uvm.core.exceptions``,
    ``uvm.core.reproducibility``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import torch

from uvm.core.exceptions import UVMCheckpointError, UVMConfigError
from uvm.core.reproducibility import deterministic_shuffle_indices


@runtime_checkable
class _IndexableDataset(Protocol):
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> Any: ...


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise UVMConfigError(f"{name} must be a non-negative int, got {value!r}.")
    return value


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise UVMConfigError(f"{name} must be a positive int, got {value!r}.")
    return value


class DeterministicEpochSampler:
    """Reproducible epoch-aware index sampler using isolated per-epoch generators.

    Calling ``indices_for_epoch(epoch)`` derives index order purely from
    ``(seed, epoch)`` without reading or mutating global Python/NumPy/PyTorch RNGs.
    """

    def __init__(
        self,
        num_samples: int,
        *,
        shuffle: bool = True,
        seed: int | None = 0,
        epoch: int = 0,
        drop_last: bool = False,
    ) -> None:
        self.num_samples: int = _validate_non_negative_int(num_samples, "num_samples")
        if not isinstance(shuffle, bool):
            raise UVMConfigError(f"shuffle must be bool, got {type(shuffle).__name__}.")
        if not isinstance(drop_last, bool):
            raise UVMConfigError(f"drop_last must be bool, got {type(drop_last).__name__}.")
        if shuffle and seed is None:
            raise UVMConfigError(
                "DeterministicEpochSampler requires an explicit integer seed when shuffle=True "
                "to avoid hidden global RNG state."
            )
        if seed is not None:
            _validate_non_negative_int(seed, "seed")
        self.shuffle: bool = shuffle
        self.seed: int | None = seed
        self.epoch: int = _validate_non_negative_int(epoch, "epoch")
        self.drop_last: bool = drop_last

    def set_epoch(self, epoch: int) -> None:
        """Set active epoch index for deterministic iteration."""
        self.epoch = _validate_non_negative_int(epoch, "epoch")

    def indices_for_epoch(self, epoch: int | None = None) -> list[int]:
        """Return the complete index sequence for ``epoch`` (without mutating global RNG)."""
        target_epoch = self.epoch if epoch is None else _validate_non_negative_int(epoch, "epoch")
        if self.num_samples == 0:
            return []
        if not self.shuffle:
            return list(range(self.num_samples))
        perm = deterministic_shuffle_indices(
            self.num_samples,
            seed=self.seed,
            epoch=target_epoch,
            device="cpu",
        )
        return [int(idx) for idx in perm.tolist()]

    def iter_batches(
        self,
        batch_size: int,
        *,
        epoch: int | None = None,
    ) -> Iterator[list[int]]:
        """Yield lists of dataset indices grouped into micro-batches of size ``batch_size``."""
        bs = _validate_positive_int(batch_size, "batch_size")
        indices = self.indices_for_epoch(epoch)
        for start in range(0, len(indices), bs):
            chunk = indices[start : start + bs]
            if self.drop_last and len(chunk) < bs:
                continue
            yield chunk

    def __iter__(self) -> Iterator[int]:
        return iter(self.indices_for_epoch(self.epoch))

    def __len__(self) -> int:
        return self.num_samples

    def state_dict(self) -> dict[str, Any]:
        """Serialize sampler configuration and current epoch cursor."""
        return {
            "num_samples": self.num_samples,
            "shuffle": self.shuffle,
            "seed": self.seed,
            "epoch": self.epoch,
            "drop_last": self.drop_last,
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        """Restore sampler state and validate matching immutable configuration."""
        if not isinstance(state_dict, Mapping):
            raise UVMCheckpointError(
                f"Sampler state_dict must be a Mapping, got {type(state_dict).__name__}."
            )
        raw_num_samples = state_dict.get("num_samples")
        if (
            isinstance(raw_num_samples, bool)
            or not isinstance(raw_num_samples, int)
            or raw_num_samples != self.num_samples
        ):
            raise UVMCheckpointError(
                f"Sampler num_samples mismatch: expected {self.num_samples}, "
                f"got {raw_num_samples!r}."
            )
        raw_shuffle = state_dict.get("shuffle")
        if not isinstance(raw_shuffle, bool) or raw_shuffle != self.shuffle:
            raise UVMCheckpointError(
                f"Sampler shuffle mismatch: expected {self.shuffle!r}, got {raw_shuffle!r}."
            )
        raw_seed = state_dict.get("seed")
        if self.seed is None:
            if raw_seed is not None:
                raise UVMCheckpointError(
                    f"Sampler seed mismatch: expected None, got {raw_seed!r}."
                )
        elif isinstance(raw_seed, bool) or not isinstance(raw_seed, int) or raw_seed != self.seed:
            raise UVMCheckpointError(
                f"Sampler seed mismatch: expected {self.seed!r}, got {raw_seed!r}."
            )
        raw_drop_last = state_dict.get("drop_last")
        if not isinstance(raw_drop_last, bool) or raw_drop_last != self.drop_last:
            raise UVMCheckpointError(
                f"Sampler drop_last mismatch: expected {self.drop_last!r}, "
                f"got {raw_drop_last!r}."
            )
        if "epoch" not in state_dict:
            raise UVMCheckpointError("Sampler state_dict missing required 'epoch'.")
        try:
            self.set_epoch(state_dict["epoch"])
        except UVMConfigError as exc:
            raise UVMCheckpointError(f"Invalid sampler 'epoch' in state_dict: {exc}") from exc


def collate_batch(samples: Sequence[Any]) -> Any:
    """Recursively collate a non-empty list of dataset samples.

    - Same-shaped ``torch.Tensor`` elements stack along ``dim=0``.
    - Variable-shaped ``torch.Tensor`` elements remain a list cleanly.
    - ``Mapping``, ``tuple`` / ``namedtuple``, and ``list`` elements collate recursively.
    - Homogeneous scalar ``int``/``bool``/``float`` values convert to ``torch.Tensor``
      only when directly numeric (`int` -> `int64`, `float` -> `float32`); strings and
      heterogeneous metadata stay as a list.
    """
    if not samples:
        raise UVMConfigError("collate_batch() requires at least one sample.")

    first = samples[0]
    if isinstance(first, torch.Tensor):
        if all(isinstance(s, torch.Tensor) and s.shape == first.shape for s in samples):
            return torch.stack(list(samples), dim=0)
        return list(samples)

    if isinstance(first, Mapping):
        keys = set(first.keys())
        if all(isinstance(s, Mapping) and set(s.keys()) == keys for s in samples):
            return {key: collate_batch([s[key] for s in samples]) for key in first}
        return list(samples)

    if isinstance(first, tuple):
        if all(isinstance(s, tuple) and len(s) == len(first) for s in samples):
            collated = [collate_batch([s[idx] for s in samples]) for idx in range(len(first))]
            if hasattr(first, "_fields"):
                return type(first)(*collated)
            return tuple(collated)
        return list(samples)

    if isinstance(first, list):
        if all(isinstance(s, list) and len(s) == len(first) for s in samples):
            return [collate_batch([s[idx] for s in samples]) for idx in range(len(first))]
        return list(samples)

    if isinstance(first, bool):
        if all(isinstance(s, bool) for s in samples):
            return torch.tensor(list(samples), dtype=torch.bool)
        return list(samples)

    if isinstance(first, int):
        if all(isinstance(s, int) and not isinstance(s, bool) for s in samples):
            return torch.tensor(list(samples), dtype=torch.int64)
        return list(samples)

    if isinstance(first, float):
        if all(isinstance(s, (int, float)) and not isinstance(s, bool) for s in samples):
            return torch.tensor(list(samples), dtype=torch.float32)
        return list(samples)

    return list(samples)


class DeterministicBatchLoader:
    """Epoch-aware deterministic batch iterator over indexable datasets."""

    def __init__(
        self,
        dataset: Sequence[Any] | _IndexableDataset,
        *,
        batch_size: int = 1,
        shuffle: bool = False,
        seed: int | None = 0,
        drop_last: bool = False,
        collate_fn: Callable[[list[Any]], Any] | None = None,
    ) -> None:
        if not hasattr(dataset, "__len__") or not hasattr(dataset, "__getitem__"):
            raise UVMConfigError(
                "DeterministicBatchLoader requires an indexable dataset, "
                f"got {type(dataset).__name__}."
            )
        self.dataset = dataset
        self.batch_size = _validate_positive_int(batch_size, "batch_size")
        self.sampler = DeterministicEpochSampler(
            len(dataset),
            shuffle=shuffle,
            seed=seed,
            epoch=0,
            drop_last=drop_last,
        )
        self.collate_fn: Callable[[list[Any]], Any] = (
            collate_batch if collate_fn is None else collate_fn
        )

    def set_epoch(self, epoch: int) -> None:
        """Advance or select the active epoch seed for deterministic batch order."""
        self.sampler.set_epoch(epoch)

    def iter_epoch(self, epoch: int | None = None) -> Iterator[Any]:
        """Yield collated batches for ``epoch`` (or current ``sampler.epoch``)."""
        for batch_indices in self.sampler.iter_batches(self.batch_size, epoch=epoch):
            yield self.collate_fn([self.dataset[idx] for idx in batch_indices])

    def __iter__(self) -> Iterator[Any]:
        return self.iter_epoch(self.sampler.epoch)

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.sampler.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size
