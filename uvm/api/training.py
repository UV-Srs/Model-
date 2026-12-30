"""High-level training lifecycle API delegating to ``ModelInstanceFactory`` and ``Trainer``.

Purpose:
    Orchestrate dataset loader construction, T3 deterministic augmentation,
    task/schema/spec binding, and ``ModelInstance.train()`` execution without
    reimplementing training loops, optimizers, or checkpointing.

Public Interfaces:
    - ``TrainingRunResult``
    - ``train_model``

Dependencies:
    ``collections.abc``, ``dataclasses``, ``pathlib``, ``typing``,
    ``torch.utils.data``, ``uvm.api.config``, ``uvm.api.data``, ``uvm.core.*``,
    ``uvm.data.vision.*``, ``uvm.instances.*``, ``uvm.tasks.*``, ``uvm.training.history``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from torch.utils.data import DataLoader

from uvm.api.config import TrainingRunConfig
from uvm.api.data import PreparedDatasetBundle
from uvm.core.contracts import TrainableTaskProtocol
from uvm.core.exceptions import UVMConfigError, UVMDataValidationError
from uvm.core.sampling import DeterministicEpochSampler
from uvm.core.specs import DatasetReference, ModelSpec
from uvm.data.vision import (
    AugmentedVisionDataset,
    BaseVisionDataset,
    EpochAwareSampler,
    VisionCollationConfig,
    VisionDatasetSplitSubset,
    as_worker_dataset,
    make_classification_collate_fn,
    make_counting_collate_fn,
    make_detection_collate_fn,
    make_regression_collate_fn,
    make_segmentation_collate_fn,
)
from uvm.instances.factory import ModelBuilderRegistry, ModelInstance, ModelInstanceFactory
from uvm.tasks import (
    VisionClassificationTask,
    VisionCountingTask,
    VisionFCOSDetectionTask,
    VisionRegressionTask,
    VisionSegmentationTask,
    build_vision_classification_schema,
    build_vision_counting_schema,
    build_vision_detection_schema,
    build_vision_regression_schema,
    build_vision_segmentation_schema,
)
from uvm.training.history import TrainingHistory
from uvm.vision.core import VisionInputSpec


@dataclass(frozen=True)
class TrainingRunResult:
    """Immutable summary returned by ``train_model()``."""

    model_id: str
    workspace_path: Path
    history: TrainingHistory
    model_spec: ModelSpec
    dataset_reference: DatasetReference
    last_generation_id: int | None
    final_epoch: int
    global_step: int


def _build_vision_task(
    *,
    dataset_bundle: PreparedDatasetBundle,
    config: TrainingRunConfig,
) -> TrainableTaskProtocol:
    task_type = dataset_bundle.task_type
    input_spec = dataset_bundle.input_spec
    if task_type == "classification":
        if dataset_bundle.vocabulary is None:
            raise UVMConfigError("Classification requires a non-None ClassVocabulary.")
        schema = build_vision_classification_schema(
            vocabulary=dataset_bundle.vocabulary, input_spec=input_spec
        )
        return VisionClassificationTask(
            vocabulary=dataset_bundle.vocabulary,
            input_spec=input_spec,
            output_schema=schema,
        )
    if task_type == "detection":
        if dataset_bundle.vocabulary is None:
            raise UVMConfigError("Detection requires a non-None ClassVocabulary.")
        schema = build_vision_detection_schema(
            vocabulary=dataset_bundle.vocabulary, input_spec=input_spec
        )
        return VisionFCOSDetectionTask(
            vocabulary=dataset_bundle.vocabulary,
            input_spec=input_spec,
            output_schema=schema,
        )
    if task_type == "semantic_segmentation":
        if dataset_bundle.vocabulary is None:
            raise UVMConfigError("Semantic segmentation requires a non-None ClassVocabulary.")
        ignore_idx = (
            config.ignore_index
            if config.ignore_index is not None
            else (dataset_bundle.ignore_index if dataset_bundle.ignore_index is not None else 255)
        )
        schema = build_vision_segmentation_schema(
            vocabulary=dataset_bundle.vocabulary,
            ignore_index=ignore_idx,
            input_spec=input_spec,
        )
        return VisionSegmentationTask(
            vocabulary=dataset_bundle.vocabulary,
            ignore_index=ignore_idx,
            input_spec=input_spec,
            loss_config=config.segmentation_loss_config,
            output_schema=schema,
        )
    if task_type == "regression":
        if dataset_bundle.target_names is None:
            raise UVMConfigError("Regression requires non-None target_names.")
        schema = build_vision_regression_schema(
            dataset_bundle.target_names,
            units=dataset_bundle.units,
            target_normalization=config.target_normalization,
            input_spec=input_spec,
        )
        return VisionRegressionTask(
            target_names=dataset_bundle.target_names,
            units=dataset_bundle.units,
            target_normalization=config.target_normalization,
            input_spec=input_spec,
            loss_config=config.regression_loss_config,
            output_schema=schema,
        )
    if task_type == "counting":
        unit = (
            config.unit
            if config.unit is not None
            else (dataset_bundle.unit if dataset_bundle.unit is not None else "objects")
        )
        schema = build_vision_counting_schema(unit=unit, input_spec=input_spec)
        return VisionCountingTask(
            unit=unit,
            input_spec=input_spec,
            loss_config=config.counting_loss_config,
            output_schema=schema,
        )
    raise UVMConfigError(f"Unsupported task_type {task_type!r} for uvm.api.train_model().")


def _build_collate_fn(
    *,
    task_type: str,
    input_spec: VisionInputSpec,
    collation: VisionCollationConfig | None,
) -> Callable[[list[Any]], Any]:
    col_cfg = (
        VisionCollationConfig(input_spec=input_spec) if collation is None else collation
    )
    if col_cfg.input_spec is not None and col_cfg.input_spec != input_spec:
        raise UVMConfigError("TrainingRunConfig.collation.input_spec conflicts with dataset.")
    if task_type == "classification":
        return make_classification_collate_fn(col_cfg)
    if task_type == "detection":
        return make_detection_collate_fn(col_cfg)
    if task_type == "semantic_segmentation":
        return make_segmentation_collate_fn(col_cfg)
    if task_type == "regression":
        return make_regression_collate_fn(col_cfg)
    if task_type == "counting":
        return make_counting_collate_fn(col_cfg)
    raise UVMConfigError(f"Unsupported task_type {task_type!r} for collation.")


def _resolve_split_dataset(
    bundle: PreparedDatasetBundle, split_name: str
) -> BaseVisionDataset | VisionDatasetSplitSubset:
    if split_name not in bundle.splits:
        raise UVMDataValidationError(
            f"Split {split_name!r} not found in PreparedDatasetBundle "
            f"(available: {sorted(bundle.splits.keys())!r})."
        )
    return bundle.splits[split_name]


def _build_train_loader(
    split_ds: BaseVisionDataset | VisionDatasetSplitSubset,
    *,
    config: TrainingRunConfig,
    collate_fn: Callable[[list[Any]], Any],
) -> tuple[DataLoader[Any], DeterministicEpochSampler | EpochAwareSampler]:
    base_seed = 0 if config.training_spec.seed is None else config.training_spec.seed
    base_sampler = DeterministicEpochSampler(
        len(split_ds), shuffle=True, seed=base_seed
    )
    if config.augmentation is not None:
        aug_seed = base_seed if config.augmentation_seed is None else config.augmentation_seed
        ds_for_loader: Any = AugmentedVisionDataset(
            split_ds, config.augmentation, base_seed=aug_seed
        )
        sampler_for_loader: DeterministicEpochSampler | EpochAwareSampler = EpochAwareSampler(
            base_sampler
        )
    else:
        ds_for_loader = as_worker_dataset(split_ds) if config.num_workers > 0 else split_ds
        sampler_for_loader = base_sampler

    loader: DataLoader[Any] = DataLoader(
        ds_for_loader,
        batch_size=config.training_spec.batch_size,
        sampler=sampler_for_loader,
        num_workers=config.num_workers,
        persistent_workers=config.persistent_workers,
        collate_fn=collate_fn,
    )
    return loader, sampler_for_loader


def _build_eval_loader(
    split_ds: BaseVisionDataset | VisionDatasetSplitSubset,
    *,
    batch_size: int,
    num_workers: int,
    collate_fn: Callable[[list[Any]], Any],
) -> DataLoader[Any]:
    ds_for_loader: Any = as_worker_dataset(split_ds) if num_workers > 0 else split_ds
    return DataLoader(
        ds_for_loader,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )


def train_model(
    config: TrainingRunConfig,
    dataset_bundle: PreparedDatasetBundle,
    *,
    builder_registry: ModelBuilderRegistry | None = None,
) -> TrainingRunResult:
    """Create or resume a ``ModelInstance`` and train it via ``ModelInstance.train()``."""
    if not isinstance(config, TrainingRunConfig):
        raise UVMConfigError(
            f"config must be TrainingRunConfig, got {type(config).__name__}."
        )
    if not isinstance(dataset_bundle, PreparedDatasetBundle):
        raise UVMConfigError(
            f"dataset_bundle must be PreparedDatasetBundle, got {type(dataset_bundle).__name__}."
        )

    train_ds = _resolve_split_dataset(dataset_bundle, config.train_split)
    val_ds = (
        _resolve_split_dataset(dataset_bundle, config.val_split)
        if config.val_split is not None
        else None
    )

    factory = ModelInstanceFactory(config.workspace_root, builder_registry=builder_registry)
    if not factory.builder_registry.has(config.architecture_name):
        raise UVMConfigError(
            f"Unknown architecture_name {config.architecture_name!r}; "
            f"available: {factory.builder_registry.registered_names()!r}."
        )

    task = _build_vision_task(
        dataset_bundle=dataset_bundle,
        config=config,
    )
    collate_fn = _build_collate_fn(
        task_type=dataset_bundle.task_type,
        input_spec=dataset_bundle.input_spec,
        collation=config.collation,
    )
    train_loader, train_sampler = _build_train_loader(
        train_ds, config=config, collate_fn=collate_fn
    )
    val_loader = (
        _build_eval_loader(
            val_ds,
            batch_size=config.training_spec.batch_size,
            num_workers=config.num_workers,
            collate_fn=collate_fn,
        )
        if val_ds is not None
        else None
    )

    train_ds_ref = train_ds.to_dataset_reference()
    preproc_spec = dataset_bundle.input_spec.to_preprocessing_spec()
    model_spec = ModelSpec(
        architecture_name=config.architecture_name,
        architecture_config=config.architecture_config,
        output_schema=task.output_schema,  # type: ignore[attr-defined]
        task_type=dataset_bundle.task_type,
        preprocessing_spec=preproc_spec,
        training_spec=config.training_spec,
        dataset_reference=train_ds_ref,
    )

    best_metric_name = "val_loss"
    best_metric_mode: Literal["min", "max"] = "min"
    instance: ModelInstance
    if config.resume:
        sampler_for_resume = (
            train_sampler.sampler
            if isinstance(train_sampler, EpochAwareSampler)
            else train_sampler
        )
        instance = factory.resume(
            config.model_id,
            selector=config.resume_selector,
            task=task,
            device=config.device,
            sampler=sampler_for_resume,
        )
        if isinstance(train_sampler, EpochAwareSampler):
            train_sampler.set_epoch(sampler_for_resume.epoch)
    else:
        instance = factory.create(
            model_spec,
            model_id=config.model_id,
            task=task,
            device=config.device,
            seed=config.training_spec.seed,
            best_metric_name=best_metric_name,
            best_metric_mode=best_metric_mode,
        )

    try:
        history = instance.train(
            train_loader,
            epochs=config.training_spec.epochs,
            val_loader=val_loader,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            grad_clip_max_norm=config.grad_clip_max_norm,
            auto_checkpoint=config.auto_checkpoint,
        )
        return TrainingRunResult(
            model_id=instance.model_id,
            workspace_path=instance.workspace.root,
            history=history,
            model_spec=instance.spec,
            dataset_reference=train_ds_ref,
            last_generation_id=instance.last_generation_id,
            final_epoch=instance.current_epoch,
            global_step=instance.global_step,
        )
    finally:
        instance.close()


__all__ = [
    "TrainingRunResult",
    "train_model",
]
