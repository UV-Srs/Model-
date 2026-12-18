"""Unit tests for UVM Trainer v0.1 Stage T1 (generic splits, manifests, transforms)."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.specs import DatasetReference
from uvm.data import (
    ComposeTransform,
    DatasetSplitManifest,
    SeededTransformProtocol,
    compute_entry_ids_hash,
    create_sample_generator,
    derive_sample_seed,
    split_dataset_entries,
)


def _make_ref(n: int = 12, *, content_hash: str = "a" * 64) -> DatasetReference:
    return DatasetReference(
        dataset_name="unit_ds",
        split="all",
        version="1",
        num_samples=n,
        content_hash=content_hash,
    )


@pytest.mark.unit
def test_random_stratified_and_group_split_determinism() -> None:
    entry_ids = [f"img_{i:02d}" for i in range(12)]
    ref = _make_ref(12)
    ratios = {"train": 0.5, "val": 0.25, "test": 0.25}

    # Random split determinism + seed sensitivity
    m_rand_1 = split_dataset_entries(entry_ids, ref, ratios, seed=42, strategy="random")
    m_rand_2 = split_dataset_entries(entry_ids, ref, ratios, seed=42, strategy="random")
    m_rand_other = split_dataset_entries(entry_ids, ref, ratios, seed=99, strategy="random")
    assert m_rand_1 == m_rand_2
    assert m_rand_1.manifest_hash == m_rand_2.manifest_hash
    assert m_rand_1.split_entry_ids != m_rand_other.split_entry_ids
    assert {len(v) for v in m_rand_1.split_entry_ids.values()} == {6, 3}
    assert m_rand_1.total_samples == 12

    # Stratified split preserves class proportions
    labels = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]
    m_strat_1 = split_dataset_entries(
        entry_ids, ref, ratios, seed=7, strategy="stratified", labels=labels
    )
    m_strat_2 = split_dataset_entries(
        entry_ids, ref, ratios, seed=7, strategy="stratified", labels=labels
    )
    assert m_strat_1 == m_strat_2
    id_to_lbl = dict(zip(entry_ids, labels, strict=True))
    for split_name, expected_per_cls in (("train", 2), ("val", 1), ("test", 1)):
        split_lbls = [id_to_lbl[eid] for eid in m_strat_1.split_entry_ids[split_name]]
        for cls_id in (0, 1, 2):
            assert split_lbls.count(cls_id) == expected_per_cls

    # Group split keeps every group intact in a single split (zero group leakage)
    groups = ["g0", "g0", "g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4", "g5", "g5"]
    m_grp_1 = split_dataset_entries(
        entry_ids, ref, ratios, seed=11, strategy="group", groups=groups
    )
    m_grp_2 = split_dataset_entries(
        entry_ids, ref, ratios, seed=11, strategy="group", groups=groups
    )
    assert m_grp_1 == m_grp_2
    id_to_grp = dict(zip(entry_ids, groups, strict=True))
    seen_groups: dict[str, str] = {}
    for split_name, s_ids in m_grp_1.split_entry_ids.items():
        for eid in s_ids:
            g = id_to_grp[eid]
            if g in seen_groups:
                assert seen_groups[g] == split_name
            seen_groups[g] = split_name
    assert set(seen_groups.keys()) == set(groups)


@pytest.mark.unit
def test_split_validation_rejects_duplicates_bad_ratios_and_identity_drift() -> None:
    entry_ids = [f"e_{i}" for i in range(6)]
    ref = _make_ref(6)
    ratios = {"train": 2.0 / 3.0, "val": 1.0 / 3.0}

    with pytest.raises(UVMDataValidationError, match="Duplicate"):
        split_dataset_entries(["a", "a", "b"], _make_ref(3), ratios, seed=0)

    with pytest.raises(UVMDataValidationError, match="Duplicate"):
        compute_entry_ids_hash(["x", "x"])

    with pytest.raises(UVMConfigError, match="sum to 1.0"):
        split_dataset_entries(entry_ids, ref, {"train": 0.5, "val": 0.2}, seed=0)

    with pytest.raises(UVMConfigError):
        split_dataset_entries(entry_ids, ref, {"train": 0.0, "val": 1.0}, seed=0)

    with pytest.raises(UVMDataValidationError, match="content_hash"):
        split_dataset_entries(
            entry_ids,
            DatasetReference(dataset_name="unit_ds", split="all", version="1", num_samples=6),
            ratios,
            seed=0,
        )

    with pytest.raises(UVMDataValidationError, match="labels length"):
        split_dataset_entries(
            entry_ids, ref, ratios, seed=0, strategy="stratified", labels=[0, 1]
        )

    with pytest.raises(UVMDataValidationError, match="distinct groups"):
        split_dataset_entries(
            entry_ids,
            ref,
            {"train": 0.5, "val": 0.25, "test": 0.25},
            seed=0,
            strategy="group",
            groups=["g0", "g0", "g0", "g1", "g1", "g1"],
        )

    with pytest.raises(UVMDataValidationError, match="Cannot partition"):
        split_dataset_entries(["a", "b"], _make_ref(2), {"a": 0.3, "b": 0.3, "c": 0.4}, seed=0)

    manifest = split_dataset_entries(
        entry_ids, ref, ratios, seed=5, order_independent_content_hash="c" * 64
    )
    # Content hash change rejected
    with pytest.raises(UVMDataValidationError, match="content_hash mismatch"):
        manifest.validate_against_dataset(_make_ref(6, content_hash="b" * 64), entry_ids)

    # Reordered entry IDs with matching content_hash: rejected by default;
    # allow_reordered=True still requires matching order_independent_content_hash.
    reordered = list(reversed(entry_ids))
    with pytest.raises(UVMDataValidationError, match="ordering changed"):
        manifest.validate_against_dataset(ref, reordered, allow_reordered=False)

    with pytest.raises(UVMDataValidationError, match="order_independent_content_hash"):
        manifest.validate_against_dataset(ref, reordered, allow_reordered=True)

    with pytest.raises(UVMDataValidationError, match="order-independent content hash mismatch"):
        manifest.validate_against_dataset(
            ref,
            reordered,
            allow_reordered=True,
            order_independent_content_hash="d" * 64,
        )

    resolved = manifest.validate_against_dataset(
        ref,
        reordered,
        allow_reordered=True,
        order_independent_content_hash="c" * 64,
    )
    for split_name, expected_ids in manifest.split_entry_ids.items():
        actual_ids = tuple(reordered[idx] for idx in resolved[split_name])
        assert actual_ids == expected_ids


@pytest.mark.unit
def test_split_manifest_hash_serialization_and_immutability() -> None:
    entry_ids = [f"s_{i}" for i in range(6)]
    manifest = split_dataset_entries(
        entry_ids, _make_ref(6), {"train": 0.5, "val": 0.5}, seed=123
    )
    payload = manifest.to_dict()
    restored = DatasetSplitManifest.from_dict(payload)
    assert restored == manifest

    tampered = copy.deepcopy(payload)
    tampered["seed"] = 999
    with pytest.raises(UVMDataValidationError, match="manifest_hash verification failed"):
        DatasetSplitManifest.from_dict(tampered)

    with pytest.raises(TypeError):
        manifest.ratios["train"] = 0.9  # type: ignore[index]
    with pytest.raises(TypeError):
        manifest.split_entry_ids["train"] = ("x",)  # type: ignore[index]


@dataclass(frozen=True)
class _AddNoiseTransform:
    scale: float

    def apply(self, sample: dict[str, Any], generator: torch.Generator) -> dict[str, Any]:
        noise = torch.randn(sample["tensor"].shape, generator=generator, dtype=torch.float32)
        return {"tensor": sample["tensor"] + self.scale * noise, "id": sample["id"]}


@pytest.mark.unit
def test_seeded_transform_protocol_and_compose_determinism() -> None:
    s1 = derive_sample_seed(17, epoch=0, sample_id="item_a")
    s2 = derive_sample_seed(17, epoch=0, sample_id="item_a")
    s3 = derive_sample_seed(17, epoch=1, sample_id="item_a")
    s4 = derive_sample_seed(17, epoch=0, sample_id="item_b")
    assert s1 == s2
    assert len({s1, s3, s4}) == 3

    t = _AddNoiseTransform(scale=0.5)
    assert isinstance(t, SeededTransformProtocol)
    pipe = ComposeTransform([t])

    sample = {"tensor": torch.zeros((4,), dtype=torch.float32), "id": "item_a"}
    # Global RNG changes must not perturb ComposeTransform.apply_for_sample
    torch.manual_seed(1111)
    out_a = pipe.apply_for_sample(sample, base_seed=17, epoch=2, sample_id="item_a")
    torch.manual_seed(9999)
    _ = torch.randn(100)
    out_b = pipe.apply_for_sample(sample, base_seed=17, epoch=2, sample_id="item_a")
    assert torch.equal(out_a["tensor"], out_b["tensor"])

    out_diff_epoch = pipe.apply_for_sample(sample, base_seed=17, epoch=3, sample_id="item_a")
    assert not torch.equal(out_a["tensor"], out_diff_epoch["tensor"])

    gen = create_sample_generator(17, epoch=2, sample_id="item_a")
    out_c = pipe.apply(sample, gen)
    assert torch.equal(out_a["tensor"], out_c["tensor"])

    with pytest.raises(UVMConfigError):
        ComposeTransform(["not_a_transform"])  # type: ignore[list-item]
