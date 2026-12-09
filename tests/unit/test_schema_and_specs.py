"""Unit tests for ClassVocabulary, OutputSchema, immutable specs, and BindingHashes."""

from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from uvm.core import (
    BindingHashes,
    ClassVocabulary,
    DatasetReference,
    ModelSpec,
    OutputSchema,
    PreprocessingSpec,
    TrainingSpec,
    UVMConfigError,
)
from uvm.core.schema import freeze_value
from uvm.training.checkpoint import compute_config_hash


@pytest.mark.unit
def test_class_vocabulary_immutability_and_canonical_hashing() -> None:
    raw_classes = ["cat", "dog", "bird"]
    raw_meta: dict[str, Any] = {"source": "custom", "nested": {"tags": ["a", "b"]}}
    vocab = ClassVocabulary(classes=raw_classes, vocabulary_version=1, metadata=raw_meta)

    # Caller container mutations must not leak into vocabulary
    raw_classes.append("fish")
    raw_meta["nested"]["tags"].append("c")
    raw_meta["extra"] = 123

    assert vocab.classes == ("cat", "dog", "bird")
    assert vocab.num_classes == 3
    assert vocab.index_for("dog") == 1
    assert vocab.label_for(2) == "bird"
    assert isinstance(vocab.metadata, MappingProxyType)
    assert isinstance(vocab.metadata["nested"]["tags"], tuple)
    assert vocab.metadata["nested"]["tags"] == ("a", "b")

    with pytest.raises(FrozenInstanceError):
        vocab.classes = ("x",)  # type: ignore[misc]
    with pytest.raises(TypeError):
        vocab.metadata["nested"]["new"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        vocab.class_to_index["cat"] = 99  # type: ignore[index]

    # Caller cannot inject custom vocabulary_hash at construction
    with pytest.raises(TypeError):
        ClassVocabulary(classes=("a", "b"), vocabulary_hash="0" * 64)  # type: ignore[call-arg]

    # Non-self-referential hash matches recomputation and round-trips through dict
    assert vocab.vocabulary_hash == vocab.compute_hash()
    assert len(vocab.vocabulary_hash) == 64
    roundtrip = ClassVocabulary.from_dict(copy.deepcopy(vocab.to_dict()))
    assert roundtrip == vocab
    assert hash(roundtrip) == hash(vocab)

    # Tampered hash or payload must fail validation
    tampered = vocab.to_dict()
    tampered["classes"] = ["cat", "dog", "fox"]
    with pytest.raises(UVMConfigError, match="hash mismatch"):
        ClassVocabulary.from_dict(tampered)

    missing_hash = vocab.to_dict()
    missing_hash.pop("vocabulary_hash")
    with pytest.raises(UVMConfigError):
        ClassVocabulary.from_dict(missing_hash)


@pytest.mark.unit
def test_class_vocabulary_validation_rejects_bad_inputs() -> None:
    with pytest.raises(UVMConfigError):
        ClassVocabulary(classes=())
    with pytest.raises(UVMConfigError):
        ClassVocabulary(classes="abc")  # type: ignore[arg-type]
    with pytest.raises(UVMConfigError):
        ClassVocabulary(classes=["a", "a"])
    with pytest.raises(UVMConfigError):
        ClassVocabulary(classes=["a", "  "])
    with pytest.raises(UVMConfigError):
        ClassVocabulary(classes=["a"], metadata={"bad": float("nan")})
    with pytest.raises(UVMConfigError):
        ClassVocabulary(classes=["a"], metadata={1: "non_str_key"})  # type: ignore[dict-item]
    with pytest.raises(UVMConfigError):
        ClassVocabulary(classes=["a"], metadata={"obj": object()})


@pytest.mark.unit
def test_output_schema_immutability_and_hash_verification() -> None:
    vocab = ClassVocabulary(classes=[str(i) for i in range(10)])
    units = {"confidence": "probability"}
    meta: dict[str, Any] = {"layout": ["N", "C"], "notes": {"normalized": False}}

    schema = OutputSchema(
        task_type="classification",
        output_kind="categorical",
        fields=["logits"],  # type: ignore[arg-type]
        vocabulary=vocab,
        units=units,
        schema_version=1,
        metadata=meta,
    )

    units["extra"] = "bad"
    meta["layout"].append("H")
    meta["notes"]["normalized"] = True

    assert schema.fields == ("logits",)
    assert dict(schema.units) == {"confidence": "probability"}
    assert schema.metadata["layout"] == ("N", "C")
    assert schema.metadata["notes"]["normalized"] is False
    assert schema.schema_hash == schema.compute_hash()
    # Non-self-referential property: schema_hash is excluded from its own hash payload
    assert "schema_hash" not in schema._canonical_payload()

    with pytest.raises(TypeError):
        OutputSchema(  # type: ignore[call-arg]
            task_type="classification",
            output_kind="categorical",
            fields=("logits",),
            schema_hash="f" * 64,
        )

    payload = schema.to_dict()
    reloaded = OutputSchema.from_dict(payload)
    assert reloaded == schema
    assert hash(reloaded) == hash(schema)

    tampered = copy.deepcopy(payload)
    tampered["fields"] = ["probabilities"]
    with pytest.raises(UVMConfigError, match="hash mismatch"):
        OutputSchema.from_dict(tampered)

    bad_inf = {"threshold": float("inf")}
    with pytest.raises(UVMConfigError):
        OutputSchema(
            task_type="classification",
            output_kind="categorical",
            fields=("logits",),
            metadata=bad_inf,
        )


@pytest.mark.unit
def test_specs_dataset_portability_and_binding_hashes() -> None:
    # Portable DatasetReference works; machine-specific paths fail loudly
    ds = DatasetReference(
        dataset_name="mnist_idx",
        split="train",
        version="2026.1",
        num_samples=60000,
        content_hash="abc123",
        uri="uvm://datasets/mnist/v1",
        metadata={"channels": 1, "shape": [28, 28]},
    )
    assert isinstance(ds.metadata["shape"], tuple)
    assert DatasetReference.from_dict(ds.to_dict()) == ds

    for bad_path in (
        r"C:\datasets\mnist",
        "/home/alice/mnist",
        r"\\fileserver\share\mnist",
        "file:///C:/datasets/mnist",
        r"relative\windows\path",
    ):
        with pytest.raises(UVMConfigError):
            DatasetReference(dataset_name=bad_path)
        with pytest.raises(UVMConfigError):
            DatasetReference(dataset_name="mnist", uri=bad_path)

    prep = PreprocessingSpec(
        name="mnist_standardize",
        version=1,
        params={"mean": [0.1307], "std": [0.3081]},
        steps=({"op": "normalize", "scale": 255.0},),
    )
    assert isinstance(prep.params["mean"], tuple)
    assert isinstance(prep.steps[0], MappingProxyType)
    assert PreprocessingSpec.from_dict(prep.to_dict()) == prep

    train_spec = TrainingSpec(
        optimizer_name="AdamW",
        learning_rate=1e-3,
        batch_size=32,
        epochs=10,
        seed=42,
        scheduler_name="CosineAnnealingLR",
        weight_decay=1e-4,
        extra_config={"grad_clip_max_norm": 1.0},
    )
    assert TrainingSpec.from_dict(train_spec.to_dict()) == train_spec

    for bad_kwargs in (
        {"learning_rate": 0.0},
        {"learning_rate": float("nan")},
        {"batch_size": 0},
        {"epochs": -1},
        {"weight_decay": -0.1},
        {"seed": True},
    ):
        base = {
            "optimizer_name": "SGD",
            "learning_rate": 0.01,
            "batch_size": 16,
            "epochs": 2,
        }
        base.update(bad_kwargs)
        with pytest.raises(UVMConfigError):
            TrainingSpec(**base)  # type: ignore[arg-type]

    schema = OutputSchema(
        task_type="classification",
        output_kind="categorical",
        fields=("logits",),
        vocabulary=ClassVocabulary(classes=("0", "1", "2")),
    )
    arch_cfg = {"in_channels": 1, "num_classes": 3, "blocks": [8, 16]}
    model_spec = ModelSpec(
        architecture_name="tiny_cnn",
        architecture_config=arch_cfg,
        output_schema=schema,
        preprocessing_spec=prep,
        training_spec=train_spec,
        dataset_reference=ds,
        metadata={"tags": ["baseline"]},
    )
    arch_cfg["blocks"].append(999)
    assert model_spec.architecture_config["blocks"] == (8, 16)
    assert ModelSpec.from_dict(model_spec.to_dict()) == model_spec

    # Mismatched task_type vs output_schema.task_type rejected
    with pytest.raises(UVMConfigError):
        ModelSpec(
            architecture_name="tiny_cnn",
            architecture_config={"num_classes": 3},
            output_schema=schema,
            task_type="detection",
        )

    bindings = model_spec.to_binding_hashes()
    expected_arch_hash = compute_config_hash(
        {"in_channels": 1, "num_classes": 3, "blocks": [8, 16]}
    )
    assert bindings.architecture_hash == expected_arch_hash
    assert bindings.schema_hash == schema.schema_hash
    assert bindings.spec_hash == model_spec.spec_hash
    assert bindings.preprocessing_hash == prep.spec_hash
    assert bindings.training_hash == train_spec.spec_hash
    assert bindings.dataset_hash == ds.spec_hash
    assert BindingHashes.from_dict(bindings.to_dict()).matches(bindings)

    tampered_spec = model_spec.to_dict()
    tampered_spec["architecture_name"] = "other_cnn"
    with pytest.raises(UVMConfigError, match="hash mismatch"):
        ModelSpec.from_dict(tampered_spec)


@pytest.mark.unit
def test_dataset_reference_portability_and_freeze_value_path_policy() -> None:
    # Nested metadata machine paths and pathlib.Path objects are rejected
    bad_meta_samples: list[dict[str, Any]] = [
        {"local_root": r"C:\Users\alice\datasets\mnist"},
        {"nested": {"posix": "/var/data/mnist"}},
        {"items": [{"unc": r"\\fileserver\share\mnist"}]},
        {"uris": ["file:///C:/datasets/mnist"]},
        {"backslash": r"subdir\mnist"},
        {"path_obj": Path("relative/path")},
        {"abs_path_obj": Path("/abs/path")},
    ]
    for bad_meta in bad_meta_samples:
        with pytest.raises(UVMConfigError):
            DatasetReference(dataset_name="mnist_idx", metadata=bad_meta)

    with pytest.raises(UVMConfigError):
        DatasetReference(dataset_name=Path("mnist_idx"))  # type: ignore[arg-type]
    with pytest.raises(UVMConfigError):
        DatasetReference(dataset_name="mnist_idx", uri=Path("uvm/mnist"))  # type: ignore[arg-type]

    # freeze_value rejects filesystem-specific Path values while keeping portable values
    for fs_path in (Path("/abs/linux/path"), Path("C:/win/path"), Path(r"\\server\share")):
        with pytest.raises(UVMConfigError, match="Filesystem-specific"):
            freeze_value({"p": fs_path}, "meta")

    valid = DatasetReference(
        dataset_name="mnist_idx",
        uri="uvm://datasets/mnist/v1",
        metadata={"mirrors": ["uvm://eu/mnist", "splits/train_v1"], "nested": {"ok": True}},
    )
    assert valid.metadata["mirrors"] == ("uvm://eu/mnist", "splits/train_v1")


@pytest.mark.unit
def test_defensive_child_hash_checks_and_binding_mismatch_details() -> None:
    vocab = ClassVocabulary(classes=("zero", "one"))
    tampered_vocab = ClassVocabulary(classes=("zero", "one"))
    object.__setattr__(tampered_vocab, "classes", ("zero", "tampered"))

    with pytest.raises(UVMConfigError, match="hash integrity"):
        OutputSchema(
            task_type="classification",
            output_kind="categorical",
            fields=("logits",),
            vocabulary=tampered_vocab,
        )

    valid_schema = OutputSchema(
        task_type="classification",
        output_kind="categorical",
        fields=("logits",),
        vocabulary=vocab,
    )
    payload_with_obj = valid_schema.to_dict()
    payload_with_obj["vocabulary"] = tampered_vocab
    with pytest.raises(UVMConfigError, match="hash mismatch"):
        OutputSchema.from_dict(payload_with_obj)

    tampered_schema = OutputSchema(
        task_type="classification",
        output_kind="categorical",
        fields=("logits",),
        vocabulary=vocab,
    )
    object.__setattr__(tampered_schema, "fields", ("boxes",))
    with pytest.raises(UVMConfigError, match="hash integrity"):
        ModelSpec(
            architecture_name="mlp",
            architecture_config={"in": 4},
            output_schema=tampered_schema,
        )

    tampered_prep = PreprocessingSpec(name="norm", params={"scale": 1.0})
    object.__setattr__(tampered_prep, "name", "other")
    with pytest.raises(UVMConfigError, match="hash integrity"):
        ModelSpec(
            architecture_name="mlp",
            architecture_config={"in": 4},
            output_schema=valid_schema,
            preprocessing_spec=tampered_prep,
        )

    b1 = BindingHashes(
        architecture_hash="1" * 64,
        schema_hash="2" * 64,
        spec_hash="3" * 64,
        preprocessing_hash="4" * 64,
        training_hash="5" * 64,
        dataset_hash=None,
    )
    b2 = BindingHashes(
        architecture_hash="1" * 64,
        schema_hash="a" * 64,
        spec_hash="3" * 64,
        preprocessing_hash="4" * 64,
        training_hash="b" * 64,
        dataset_hash="6" * 64,
    )
    assert not b1.matches(b2)
    assert b1.mismatched_fields(b2) == ("schema_hash", "training_hash", "dataset_hash")
