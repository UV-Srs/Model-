"""Integration and AST boundary tests for UVM Trainer v0.1 Stage T1."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from uvm.core.exceptions import UVMDataValidationError
from uvm.core.schema import ClassVocabulary
from uvm.data.splits import DatasetSplitManifest
from uvm.data.vision import (
    UVMNativeClassificationDataset,
    UVMNativeDatasetConfig,
    VisionImagePreprocessingConfig,
    apply_split_manifest,
    sha256_file,
    split_vision_dataset,
    validate_split_non_leakage,
)
from uvm.vision import (
    ChannelSemantics,
    ImageLayout,
    PixelRangePolicy,
    VisionInputSpec,
)


def _collect_imports(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
    return imported


def _write_png(path: Path, size_hw: tuple[int, int], rgb: tuple[int, int, int]) -> None:
    arr = np.zeros((*size_hw, 3), dtype=np.uint8)
    arr[:, :, :] = np.array(rgb, dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG", compress_level=0)


def _make_native_cls_dataset(
    root: Path,
    *,
    reverse_records: bool = False,
    flip_first_label: bool = False,
    alter_first_image: bool = False,
    hash_mode: str = "sha256",
) -> UVMNativeClassificationDataset:
    vocab = ClassVocabulary(("cat", "dog"))
    records: list[dict[str, Any]] = []
    for idx in range(6):
        rel = f"images/{idx}.png"
        rgb = (255, 0, 0) if (alter_first_image and idx == 0) else (idx * 30, 40, 20)
        _write_png(root / rel, (32, 32), rgb)
        lbl = (1 - (idx % 2)) if (flip_first_label and idx == 0) else (idx % 2)
        records.append({"image": rel, "label": lbl, "image_id": f"sample_{idx:02d}"})
    if reverse_records:
        records = list(reversed(records))
    split_path = root / "splits/train.jsonl"
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    manifest = {
        "format": "uvm_native",
        "format_version": 1,
        "task_type": "classification",
        "vocabulary": vocab.to_dict(),
        "splits": {
            "train": {
                "manifest": "splits/train.jsonl",
                "num_samples": len(records),
                "sha256": sha256_file(split_path),
            }
        },
    }
    (root / "dataset.json").write_text(json.dumps(manifest), encoding="utf-8")

    spec = VisionInputSpec(
        num_channels=3,
        channel_semantics=ChannelSemantics.RGB,
        range_policy=PixelRangePolicy.FLOAT_0_1,
        layout=ImageLayout.NCHW,
    )
    cfg = UVMNativeDatasetConfig(
        root=root,
        dataset_name="native_split_test",
        preprocessing=VisionImagePreprocessingConfig(input_spec=spec),
        split="train",
        hash_mode=hash_mode,  # type: ignore[arg-type]
    )
    return UVMNativeClassificationDataset(cfg)


@pytest.mark.integration
def test_vision_dataset_split_apply_reorder_and_leakage(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds_orig"
    ds = _make_native_cls_dataset(ds_dir)

    manifest = split_vision_dataset(
        ds,
        {"train": 2.0 / 3.0, "val": 1.0 / 3.0},
        seed=2026,
        strategy="stratified",
    )
    subsets = apply_split_manifest(ds, manifest)
    assert len(subsets["train"]) == 4
    assert len(subsets["val"]) == 2
    assert subsets["train"].to_dataset_reference().split == "train"
    assert (
        subsets["train"].to_dataset_reference().metadata["split_manifest_hash"]
        == manifest.manifest_hash
    )

    # Verify sample access works on subset views
    sample0 = subsets["train"][0]
    assert sample0.label in (0, 1)

    # Reordered on disk with identical content: rejected by default, accepted with flag
    ds_reordered_disk = _make_native_cls_dataset(
        tmp_path / "ds_reordered_disk", reverse_records=True
    )
    with pytest.raises(UVMDataValidationError):
        apply_split_manifest(ds_reordered_disk, manifest, allow_reordered=False)

    reordered_disk_subsets = apply_split_manifest(
        ds_reordered_disk, manifest, allow_reordered=True
    )
    for split_name in ("train", "val"):
        orig_ids = tuple(e.image_id for e in subsets[split_name].entries)
        reord_ids = tuple(e.image_id for e in reordered_disk_subsets[split_name].entries)
        assert orig_ids == reord_ids

    # Reordered entries in-memory with matching content_hash: rejected by default
    ds_reordered = _make_native_cls_dataset(tmp_path / "ds_reordered_mem")
    ds_reordered._entries = tuple(reversed(ds_reordered._entries))
    with pytest.raises(UVMDataValidationError, match="ordering changed"):
        apply_split_manifest(ds_reordered, manifest, allow_reordered=False)

    # Changed label or image bytes must be rejected even with allow_reordered=True
    ds_changed_label = _make_native_cls_dataset(
        tmp_path / "ds_changed_label", reverse_records=True, flip_first_label=True
    )
    with pytest.raises(UVMDataValidationError, match="order-independent content hash mismatch"):
        apply_split_manifest(ds_changed_label, manifest, allow_reordered=True)

    ds_changed_image = _make_native_cls_dataset(
        tmp_path / "ds_changed_image", reverse_records=True, alter_first_image=True
    )
    with pytest.raises(UVMDataValidationError, match="order-independent content hash mismatch"):
        apply_split_manifest(ds_changed_image, manifest, allow_reordered=True)

    # Duplicate entry IDs rejected by resolve_vision_entry_ids / split_vision_dataset
    ds_dup = _make_native_cls_dataset(tmp_path / "ds_dup")
    ds_dup._entries = (ds_dup._entries[0], ds_dup._entries[0], *ds_dup._entries[2:])
    with pytest.raises(UVMDataValidationError, match="Duplicate entry_id"):
        split_vision_dataset(ds_dup, {"train": 0.5, "val": 0.5}, seed=1)

    # Group leakage detection
    leaky_groups = {eid: "same_group" for eid in manifest.split_entry_ids["train"]}
    first_val_id = manifest.split_entry_ids["val"][0]
    for eid in manifest.split_entry_ids["val"]:
        leaky_groups[eid] = "same_group" if eid == first_val_id else f"grp_{eid}"
    with pytest.raises(UVMDataValidationError, match="leaks across splits"):
        validate_split_non_leakage(manifest, groups=leaky_groups)

    # Manifest round-trip compatibility
    restored = DatasetSplitManifest.from_dict(manifest.to_dict())
    assert restored == manifest


@pytest.mark.integration
def test_t1_generic_data_and_package_dependency_boundaries() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    generic_data_files = [
        p for p in (repo_root / "uvm" / "data").glob("*.py")
    ]
    forbidden_for_generic_data = (
        "uvm.vision",
        "uvm.data.vision",
        "uvm.tasks",
        "uvm.training",
        "uvm.evaluation",
        "uvm.instances",
        "uvm.geometry",
        "uvm.api",
    )
    for py_file in generic_data_files:
        for mod in _collect_imports(py_file):
            for forbidden in forbidden_for_generic_data:
                assert not mod.startswith(forbidden), f"{py_file.name} illegally imports {mod}"

    # Lower/sibling tiers must never import uvm.data
    for pkg in ("core", "architectures", "layers", "ops", "training", "evaluation", "instances"):
        for py_file in (repo_root / "uvm" / pkg).glob("*.py"):
            for mod in _collect_imports(py_file):
                assert not mod.startswith("uvm.data"), f"{pkg}/{py_file.name} imports {mod}"


@pytest.mark.integration
def test_same_size_image_byte_modification_hash_mode_semantics(tmp_path: Path) -> None:
    # Uncompressed PNGs of identical dimensions have identical byte lengths.
    ds_sha_orig = _make_native_cls_dataset(tmp_path / "sha_orig", hash_mode="sha256")
    ds_sha_mod = _make_native_cls_dataset(
        tmp_path / "sha_mod", reverse_records=True, alter_first_image=True, hash_mode="sha256"
    )
    assert (tmp_path / "sha_orig/images/0.png").stat().st_size == (
        tmp_path / "sha_mod/images/0.png"
    ).stat().st_size
    manifest_sha = split_vision_dataset(ds_sha_orig, {"train": 0.5, "val": 0.5}, seed=1)
    with pytest.raises(UVMDataValidationError, match="order-independent content hash mismatch"):
        apply_split_manifest(ds_sha_mod, manifest_sha, allow_reordered=True)

    # metadata hash_mode records file_size_bytes only; same-size byte changes are not detected.
    ds_meta_orig = _make_native_cls_dataset(tmp_path / "meta_orig", hash_mode="metadata")
    ds_meta_mod = _make_native_cls_dataset(
        tmp_path / "meta_mod", reverse_records=True, alter_first_image=True, hash_mode="metadata"
    )
    manifest_meta = split_vision_dataset(ds_meta_orig, {"train": 0.5, "val": 0.5}, seed=1)
    subsets_meta = apply_split_manifest(ds_meta_mod, manifest_meta, allow_reordered=True)
    assert len(subsets_meta["train"]) == 3
    assert len(subsets_meta["val"]) == 3
