"""Generic seeded sample transformation contracts (Vision-agnostic).

Purpose:
    Define minimal, deterministic transformation protocols and composition
    utilities usable across modalities without introducing Vision-specific
    imports into ``uvm.data``.

Public Interfaces:
    - ``SeededTransformProtocol``
    - ``ComposeTransform``
    - ``derive_sample_seed``
    - ``create_sample_generator``

Dependencies:
    ``collections.abc``, ``dataclasses``, ``hashlib``, ``json``, ``typing``,
    ``torch``, ``uvm.core.exceptions``, ``uvm.core.schema``.
    Never imports ``uvm.vision`` or ``uvm.data.vision``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import torch

from uvm.core.exceptions import UVMConfigError
from uvm.core.schema import validate_non_negative_int

_MAX_SEED_63BIT = (1 << 63) - 1


def _normalize_sample_id(sample_id: str | int) -> str:
    if isinstance(sample_id, bool):
        raise UVMConfigError(f"sample_id must be str or non-negative int, got {sample_id!r}.")
    if isinstance(sample_id, int):
        if sample_id < 0:
            raise UVMConfigError(f"sample_id int must be >= 0, got {sample_id!r}.")
        return str(sample_id)
    if isinstance(sample_id, str):
        cleaned = sample_id.strip()
        if not cleaned:
            raise UVMConfigError("sample_id string cannot be empty.")
        return cleaned
    raise UVMConfigError(
        f"sample_id must be str or non-negative int, got {type(sample_id).__name__}."
    )


def derive_sample_seed(
    base_seed: int,
    *,
    epoch: int = 0,
    sample_id: str | int,
) -> int:
    """Derive a deterministic 63-bit per-(seed, epoch, sample_id) integer seed."""
    base_val = validate_non_negative_int(base_seed, "base_seed")
    epoch_val = validate_non_negative_int(epoch, "epoch")
    id_str = _normalize_sample_id(sample_id)
    payload = json.dumps([base_val, epoch_val, id_str], separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & _MAX_SEED_63BIT


def create_sample_generator(
    base_seed: int,
    *,
    epoch: int = 0,
    sample_id: str | int,
) -> torch.Generator:
    """Create an isolated CPU ``torch.Generator`` seeded for ``(base_seed, epoch, sample_id)``."""
    seed_val = derive_sample_seed(base_seed, epoch=epoch, sample_id=sample_id)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed_val)
    return gen


@runtime_checkable
class SeededTransformProtocol(Protocol):
    """Structural protocol for deterministic, generator-seeded sample transforms."""

    def apply(self, sample: Any, generator: torch.Generator) -> Any:
        """Transform ``sample`` deterministically using ``generator``."""


@dataclass(frozen=True)
class ComposeTransform:
    """Immutable sequential composition of ``SeededTransformProtocol`` transforms."""

    transforms: tuple[SeededTransformProtocol, ...]

    def __init__(self, transforms: Sequence[SeededTransformProtocol]) -> None:
        if isinstance(transforms, (str, bytes)) or not isinstance(transforms, Sequence):
            raise UVMConfigError(
                "ComposeTransform.transforms must be a Sequence of SeededTransformProtocol."
            )
        validated: list[SeededTransformProtocol] = []
        for idx, t in enumerate(transforms):
            if not isinstance(t, SeededTransformProtocol):
                raise UVMConfigError(
                    f"ComposeTransform.transforms[{idx}] ({type(t).__name__}) does not "
                    "implement SeededTransformProtocol."
                )
            validated.append(t)
        object.__setattr__(self, "transforms", tuple(validated))

    def apply(self, sample: Any, generator: torch.Generator) -> Any:
        """Apply composed transforms sequentially using ``generator``."""
        if not isinstance(generator, torch.Generator):
            raise UVMConfigError(
                f"generator must be torch.Generator, got {type(generator).__name__}."
            )
        out = sample
        for t in self.transforms:
            out = t.apply(out, generator)
        return out

    def apply_for_sample(
        self,
        sample: Any,
        *,
        base_seed: int,
        epoch: int = 0,
        sample_id: str | int,
    ) -> Any:
        """Apply transforms using a deterministic per-(base_seed, epoch, sample_id) generator."""
        gen = create_sample_generator(base_seed, epoch=epoch, sample_id=sample_id)
        return self.apply(sample, gen)


__all__ = [
    "ComposeTransform",
    "SeededTransformProtocol",
    "create_sample_generator",
    "derive_sample_seed",
]
