"""High-level evaluation and model comparison APIs delegating to IMI and T4 diagnostics.

Purpose:
    Evaluate trained ``ModelInstance`` checkpoints on prepared datasets without
    mutating model weights, persist ``EvaluationRecord``s cleanly, optionally run
    T4 diagnostics, and compare multiple models via ``compare_evaluations()``.

Public Interfaces:
    - ``EvaluationRunResult``
    - ``evaluate_model``
    - ``compare_models``

Dependencies:
    ``collections.abc``, ``dataclasses``, ``pathlib``, ``typing``,
    ``torch.utils.data``, ``uvm.api.config``, ``uvm.api.data``, ``uvm.core.*``,
    ``uvm.data.vision.*``, ``uvm.evaluation.diagnostics``, ``uvm.instances.*``, ``uvm.tasks.*``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from torch.utils.data import DataLoader

from uvm.api.config import EvaluationRunConfig
from uvm.api.data import PreparedDatasetBundle
from uvm.core.contracts import TaskEvalResult, TrainableTaskProtocol
from uvm.core.exceptions import UVMCheckpointError, UVMConfigError, UVMDataValidationError
from uvm.core.schema import unfreeze_to_json
from uvm.core.specs import DatasetReference, ModelSpec
from uvm.data.vision import (
    VisionCollationConfig,
    as_worker_dataset,
    make_classification_collate_fn,
    make_counting_collate_fn,
    make_detection_collate_fn,
    make_regression_collate_fn,
    make_segmentation_collate_fn,
)
from uvm.evaluation.diagnostics import (
    EvaluationDiagnosticReport,
    EvaluationSnapshot,
    MetricSpec,
    ModelComparisonReport,
    analyze_evaluation,
    compare_evaluations,
)
from uvm.instances.evaluations import record_evaluation as persist_evaluation_record
from uvm.instances.evaluations import resolve_latest_evaluation
from uvm.instances.factory import ModelBuilderRegistry, ModelInstanceFactory
from uvm.instances.manifests import EvaluationRecord
from uvm.instances.registry import WorkspaceRegistry
from uvm.tasks import (
    TargetNormalization,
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


@dataclass(frozen=True)
class EvaluationRunResult:
    """Immutable result returned by ``evaluate_model()``."""

    model_id: str
    eval_result: TaskEvalResult
    snapshot: EvaluationSnapshot
    diagnostic_report: EvaluationDiagnosticReport | None
    saved_record: EvaluationRecord | None


def _build_eval_collate_fn(
    task_type: str, col_cfg: VisionCollationConfig
) -> Callable[[list[Any]], Any]:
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
    raise UVMConfigError(f"Unsupported task_type {task_type!r} for evaluate_model().")


def _build_eval_task(
    config: EvaluationRunConfig,
    bundle: PreparedDatasetBundle,
    *,
    model_spec: ModelSpec | None = None,
) -> TrainableTaskProtocol:
    if bundle.task_type == "classification":
        if bundle.vocabulary is None:
            raise UVMConfigError("Classification evaluation requires a ClassVocabulary.")
        schema = build_vision_classification_schema(
            vocabulary=bundle.vocabulary, input_spec=bundle.input_spec
        )
        return VisionClassificationTask(
            vocabulary=bundle.vocabulary,
            input_spec=bundle.input_spec,
            output_schema=schema,
        )
    if bundle.task_type == "detection":
        if bundle.vocabulary is None:
            raise UVMConfigError("Detection evaluation requires a ClassVocabulary.")
        schema = build_vision_detection_schema(
            vocabulary=bundle.vocabulary, input_spec=bundle.input_spec
        )
        return VisionFCOSDetectionTask(
            vocabulary=bundle.vocabulary,
            input_spec=bundle.input_spec,
            output_schema=schema,
            evaluation_config=config.detection_eval_config,
        )
    if bundle.task_type == "semantic_segmentation":
        if bundle.vocabulary is None:
            raise UVMConfigError("Semantic segmentation evaluation requires a ClassVocabulary.")
        schema_meta = model_spec.output_schema.metadata if model_spec is not None else {}
        ignore_idx = int(
            schema_meta.get(
                "ignore_index",
                bundle.ignore_index if bundle.ignore_index is not None else 255,
            )
        )
        schema = build_vision_segmentation_schema(
            vocabulary=bundle.vocabulary,
            ignore_index=ignore_idx,
            input_spec=bundle.input_spec,
        )
        return VisionSegmentationTask(
            vocabulary=bundle.vocabulary,
            ignore_index=ignore_idx,
            input_spec=bundle.input_spec,
            output_schema=schema,
        )
    if bundle.task_type == "regression":
        if bundle.target_names is None:
            raise UVMConfigError("Regression evaluation requires target_names.")
        target_norm: TargetNormalization | None = None
        if model_spec is not None and "target_normalization" in model_spec.output_schema.metadata:
            raw_norm = unfreeze_to_json(
                model_spec.output_schema.metadata["target_normalization"],
                "OutputSchema.metadata.target_normalization",
            )
            target_norm = TargetNormalization.from_dict(raw_norm)
        schema = build_vision_regression_schema(
            bundle.target_names,
            units=bundle.units,
            target_normalization=target_norm,
            input_spec=bundle.input_spec,
        )
        return VisionRegressionTask(
            target_names=bundle.target_names,
            units=bundle.units,
            target_normalization=target_norm,
            input_spec=bundle.input_spec,
            output_schema=schema,
        )
    if bundle.task_type == "counting":
        schema_meta = model_spec.output_schema.metadata if model_spec is not None else {}
        unit = str(schema_meta.get("unit", bundle.unit if bundle.unit is not None else "objects"))
        schema = build_vision_counting_schema(unit=unit, input_spec=bundle.input_spec)
        return VisionCountingTask(
            unit=unit,
            input_spec=bundle.input_spec,
            output_schema=schema,
        )
    raise UVMConfigError(f"Unsupported task_type {bundle.task_type!r} for evaluate_model().")


def evaluate_model(
    config: EvaluationRunConfig,
    dataset_bundle: PreparedDatasetBundle,
    *,
    selector: Literal["last", "best"] | int = "best",
    builder_registry: ModelBuilderRegistry | None = None,
) -> EvaluationRunResult:
    """Evaluate a trained ``ModelInstance`` cleanly and optionally persist/diagnose."""
    if not isinstance(config, EvaluationRunConfig):
        raise UVMConfigError(
            f"config must be EvaluationRunConfig, got {type(config).__name__}."
        )
    if not isinstance(dataset_bundle, PreparedDatasetBundle):
        raise UVMConfigError(
            f"dataset_bundle must be PreparedDatasetBundle, got {type(dataset_bundle).__name__}."
        )
    if config.eval_split not in dataset_bundle.splits:
        raise UVMDataValidationError(
            f"Split {config.eval_split!r} not found in PreparedDatasetBundle "
            f"(available: {sorted(dataset_bundle.splits.keys())!r})."
        )

    eval_ds = dataset_bundle.splits[config.eval_split]
    col_cfg = (
        VisionCollationConfig(input_spec=dataset_bundle.input_spec)
        if config.collation is None
        else config.collation
    )
    collate_fn = _build_eval_collate_fn(dataset_bundle.task_type, col_cfg)
    ds_for_loader: Any = as_worker_dataset(eval_ds) if config.num_workers > 0 else eval_ds
    eval_loader: DataLoader[Any] = DataLoader(
        ds_for_loader,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=collate_fn,
    )

    ws = WorkspaceRegistry(Path(config.workspace_root)).get(config.model_id)
    task = _build_eval_task(config, dataset_bundle, model_spec=ws.model_spec)
    factory = ModelInstanceFactory(config.workspace_root, builder_registry=builder_registry)
    instance = factory.load_for_evaluation(
        config.model_id,
        selector=selector,
        task=task,
        device=config.device,
    )
    try:
        eval_ds_ref = eval_ds.to_dataset_reference()
        eval_res = instance.evaluate(eval_loader, save_record=False)

        saved_rec: EvaluationRecord | None = None
        eval_id = f"{instance.model_id}_gen{instance.last_generation_id}"
        if config.save_record:
            assert instance.last_generation_id is not None
            metrics_payload: dict[str, float] = {
                "loss": eval_res.loss,
                eval_res.primary_metric_name: eval_res.primary_metric_value,
            }
            for k, v in eval_res.metrics.items():
                metrics_payload.setdefault(k, v)
            saved_rec = persist_evaluation_record(
                instance.workspace,
                instance.last_generation_id,
                metrics_payload,
                dataset_ref=eval_ds_ref,
            )
            eval_id = saved_rec.eval_id

        preproc_hash = (
            instance.spec.preprocessing_spec.spec_hash
            if instance.spec.preprocessing_spec is not None
            else None
        )
        snapshot = EvaluationSnapshot.from_task_eval_result(
            eval_res,
            eval_id=eval_id,
            model_id=instance.model_id,
            task_type=dataset_bundle.task_type,
            dataset_ref=eval_ds_ref,
            output_schema=instance.spec.output_schema,
            vocabulary=dataset_bundle.vocabulary,
            preprocessing_hash=preproc_hash,
            num_samples=len(eval_ds),
            generation_id=instance.last_generation_id,
            metric_specs=config.metric_specs,
        )
        diag_report = (
            analyze_evaluation(snapshot, min_samples_warning=config.min_samples_warning)
            if config.run_diagnostics
            else None
        )
        return EvaluationRunResult(
            model_id=instance.model_id,
            eval_result=eval_res,
            snapshot=snapshot,
            diagnostic_report=diag_report,
            saved_record=saved_rec,
        )
    finally:
        instance.close()


def compare_models(
    *,
    metric_name: str,
    snapshots: Sequence[EvaluationSnapshot] | None = None,
    workspace_root: str | Path | None = None,
    model_ids: Sequence[str] | None = None,
    dataset_refs: Mapping[str, DatasetReference] | None = None,
    metric_spec: MetricSpec | None = None,
    tie_tolerance: float = 1e-9,
) -> ModelComparisonReport:
    """Compare evaluations via ``compare_evaluations()`` from snapshots or persisted records."""
    if snapshots is not None:
        if workspace_root is not None or model_ids is not None:
            raise UVMConfigError(
                "Pass either 'snapshots' or ('workspace_root' + 'model_ids'), not both."
            )
        return compare_evaluations(
            snapshots,
            metric_name=metric_name,
            metric_spec=metric_spec,
            tie_tolerance=tie_tolerance,
        )

    if workspace_root is None or model_ids is None:
        raise UVMConfigError(
            "compare_models requires either 'snapshots' or both 'workspace_root' and 'model_ids'."
        )
    if isinstance(model_ids, (str, bytes)) or not isinstance(model_ids, Sequence):
        raise UVMConfigError("model_ids must be a Sequence[str].")
    if len(model_ids) < 2:
        raise UVMConfigError("compare_models requires at least 2 model_ids.")

    if dataset_refs is not None and not isinstance(dataset_refs, Mapping):
        raise UVMConfigError(
            f"dataset_refs must be a Mapping[str, DatasetReference] or None, "
            f"got {type(dataset_refs).__name__}."
        )

    registry = WorkspaceRegistry(Path(workspace_root))
    loaded_records: list[tuple[str, Any, EvaluationRecord]] = []
    for mid in model_ids:
        ws = registry.get(mid)
        view = resolve_latest_evaluation(ws)
        if view is None:
            raise UVMCheckpointError(
                f"ModelInstance {mid!r} has no persisted EvaluationRecord."
            )
        loaded_records.append((mid, ws, view.record))

    resolved_snaps: list[EvaluationSnapshot] = []
    for mid, ws, rec in loaded_records:
        spec = ws.model_spec
        explicit_ref = (
            dataset_refs[mid] if (dataset_refs is not None and mid in dataset_refs) else None
        )
        if explicit_ref is not None:
            if not isinstance(explicit_ref, DatasetReference):
                raise UVMConfigError(
                    f"dataset_refs[{mid!r}] must be DatasetReference, "
                    f"got {type(explicit_ref).__name__}."
                )
            if rec.dataset_ref_hash is None:
                raise UVMDataValidationError(
                    f"Persisted EvaluationRecord {rec.eval_id!r} for model {mid!r} has no "
                    "dataset_ref_hash to verify the supplied DatasetReference."
                )
            if explicit_ref.spec_hash != rec.dataset_ref_hash:
                raise UVMDataValidationError(
                    f"Supplied dataset_refs[{mid!r}] (spec_hash={explicit_ref.spec_hash!r}) "
                    f"does not match persisted EvaluationRecord {rec.eval_id!r} "
                    f"(dataset_ref_hash={rec.dataset_ref_hash!r})."
                )
            ds_ref = explicit_ref
        elif (
            spec.dataset_reference is not None
            and rec.dataset_ref_hash is not None
            and spec.dataset_reference.spec_hash == rec.dataset_ref_hash
        ):
            ds_ref = spec.dataset_reference
        else:
            raise UVMDataValidationError(
                f"Cannot verify evaluation DatasetReference for model {mid!r} from persisted "
                f"EvaluationRecord {rec.eval_id!r} (dataset_ref_hash={rec.dataset_ref_hash!r}): "
                "ModelSpec.dataset_reference does not match (or is unavailable). "
                "Pass explicit 'dataset_refs' or compare EvaluationSnapshots directly."
            )

        preproc_hash = (
            spec.preprocessing_spec.spec_hash if spec.preprocessing_spec is not None else None
        )
        resolved_snaps.append(
            EvaluationSnapshot(
                eval_id=rec.eval_id,
                model_id=rec.model_id,
                task_type=spec.task_type or spec.output_schema.task_type,
                metrics=rec.metrics,
                dataset_ref=ds_ref,
                output_schema=spec.output_schema,
                vocabulary=spec.output_schema.vocabulary,
                preprocessing_hash=preproc_hash,
                num_samples=ds_ref.num_samples,
                generation_id=rec.generation_id,
            )
        )

    return compare_evaluations(
        resolved_snaps,
        metric_name=metric_name,
        metric_spec=metric_spec,
        tie_tolerance=tie_tolerance,
    )


__all__ = [
    "EvaluationRunResult",
    "compare_models",
    "evaluate_model",
]
