"""Unified high-level deployment export and inference APIs (``uvm.api.deployment``).

Purpose:
    Orchestrate exporting trained ``ModelInstance`` workspaces into self-contained
    deployment bundles and running standalone predictions via ``DeployedPredictor``
    without altering existing training/evaluation API behavior.

Public Interfaces:
    - ``export_for_deployment``
    - ``load_deployed_model``
    - ``predict_deployed``

Dependencies:
    ``collections.abc``, ``pathlib``, ``typing``, ``torch``, ``uvm.core.exceptions``,
    ``uvm.export.*``, ``uvm.inference.*``, ``uvm.instances.*``, ``uvm.vision.inputs``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import torch

from uvm.core.contracts import TrainableTaskProtocol
from uvm.core.exceptions import UVMConfigError
from uvm.core.schema import unfreeze_to_json
from uvm.export import ExportConfig, ExportReport, export_deployment_bundle
from uvm.inference import (
    ClassificationInferenceOutput,
    CountingPrediction,
    DeployedPredictor,
    DetectionInferenceOutput,
    InferenceBackendKind,
    InferenceConfig,
    RegressionPrediction,
    SegmentationPrediction,
)
from uvm.instances.evaluations import resolve_latest_evaluation
from uvm.instances.factory import ModelBuilderRegistry, ModelInstanceFactory
from uvm.instances.registry import WorkspaceRegistry
from uvm.tasks import (
    VISION_CLASSIFICATION_TASK_TYPE,
    VISION_COUNTING_TASK_TYPE,
    VISION_DETECTION_TASK_TYPE,
    VISION_REGRESSION_TASK_TYPE,
    VISION_SEGMENTATION_TASK_TYPE,
    TargetNormalization,
    VisionClassificationTask,
    VisionCountingTask,
    VisionFCOSDetectionTask,
    VisionRegressionTask,
    VisionSegmentationTask,
)
from uvm.tasks.vision import extract_vision_input_spec
from uvm.vision.inputs import VisionImage, VisionImageBatch


def export_for_deployment(
    *,
    model_id: str,
    output_dir: str | Path,
    workspace_root: str | Path = Path("trained_models"),
    selector: Literal["last", "best"] | int = "best",
    config: ExportConfig | None = None,
    training_metadata: Mapping[str, Any] | None = None,
    builder_registry: ModelBuilderRegistry | None = None,
    task: TrainableTaskProtocol | None = None,
) -> ExportReport:
    """Export a committed ``ModelInstance`` generation into a deployment bundle."""
    factory = ModelInstanceFactory(workspace_root, builder_registry=builder_registry)
    resolved_task = task
    if resolved_task is None:
        ws = WorkspaceRegistry(workspace_root).get(model_id)
        spec = ws.model_spec
        vocab = spec.output_schema.vocabulary
        input_spec = extract_vision_input_spec(spec)
        if (
            spec.output_schema.task_type == VISION_CLASSIFICATION_TASK_TYPE
            and vocab is not None
        ):
            resolved_task = VisionClassificationTask(
                vocabulary=vocab,
                input_spec=input_spec,
                requires_input_spec=input_spec is not None,
                output_schema=spec.output_schema,
            )
        elif (
            spec.output_schema.task_type == VISION_DETECTION_TASK_TYPE
            and vocab is not None
        ):
            resolved_task = VisionFCOSDetectionTask(
                vocabulary=vocab,
                input_spec=input_spec,
                requires_input_spec=input_spec is not None,
                output_schema=spec.output_schema,
            )
        elif (
            spec.output_schema.task_type == VISION_SEGMENTATION_TASK_TYPE
            and vocab is not None
        ):
            ignore_idx = int(spec.output_schema.metadata.get("ignore_index", 255))
            resolved_task = VisionSegmentationTask(
                vocabulary=vocab,
                ignore_index=ignore_idx,
                input_spec=input_spec,
                requires_input_spec=input_spec is not None,
                output_schema=spec.output_schema,
            )
        elif spec.output_schema.task_type == VISION_REGRESSION_TASK_TYPE:
            raw_norm = spec.output_schema.metadata.get("target_normalization")
            target_norm = (
                TargetNormalization.from_dict(
                    unfreeze_to_json(raw_norm, "OutputSchema.metadata.target_normalization")
                )
                if raw_norm is not None
                else None
            )
            resolved_task = VisionRegressionTask(
                target_names=spec.output_schema.fields,
                units=spec.output_schema.units,
                target_normalization=target_norm,
                input_spec=input_spec,
                requires_input_spec=input_spec is not None,
                output_schema=spec.output_schema,
            )
        elif spec.output_schema.task_type == VISION_COUNTING_TASK_TYPE:
            unit = str(
                spec.output_schema.units.get(
                    "count", spec.output_schema.metadata.get("unit", "objects")
                )
            )
            resolved_task = VisionCountingTask(
                unit=unit,
                input_spec=input_spec,
                requires_input_spec=input_spec is not None,
                output_schema=spec.output_schema,
            )
    # ONNX export and portable weights extract CPU tensors cleanly
    instance = factory.load_for_evaluation(
        model_id,
        selector=selector,
        task=resolved_task,
        device="cpu",
    )
    try:
        eval_metrics: dict[str, Any] = {}
        latest_eval = resolve_latest_evaluation(instance.workspace)
        if latest_eval is not None:
            eval_metrics = dict(latest_eval.record.metrics)
        return export_deployment_bundle(
            instance.model,
            instance.spec,
            output_dir,
            model_id=instance.model_id,
            config=config,
            training_metadata=training_metadata,
            evaluation_metrics=eval_metrics,
            generation_id=instance.last_generation_id,
        )
    finally:
        instance.close()


def load_deployed_model(
    bundle_dir: str | Path,
    *,
    config: InferenceConfig | None = None,
    backend: InferenceBackendKind = "pt",
    device: str | None = None,
    score_threshold: float = 0.05,
    iou_threshold: float = 0.5,
    pre_nms_topk: int = 1000,
    max_detections: int = 100,
    target_size_hw: tuple[int, int] | None = None,
) -> DeployedPredictor:
    """Load and validate an exported deployment bundle into a ``DeployedPredictor``."""
    if config is not None and not isinstance(config, InferenceConfig):
        raise UVMConfigError(f"config must be InferenceConfig, got {type(config).__name__}.")
    resolved_cfg = (
        config
        if config is not None
        else InferenceConfig(
            backend=backend,
            device=device,
            score_threshold=score_threshold,
            iou_threshold=iou_threshold,
            pre_nms_topk=pre_nms_topk,
            max_detections=max_detections,
            target_size_hw=target_size_hw,
        )
    )
    return DeployedPredictor.from_bundle(bundle_dir, config=resolved_cfg)


def predict_deployed(
    bundle_dir: str | Path,
    inputs: torch.Tensor | VisionImage | VisionImageBatch,
    *,
    config: InferenceConfig | None = None,
    backend: InferenceBackendKind = "pt",
    device: str | None = None,
    score_threshold: float = 0.05,
    iou_threshold: float = 0.5,
    pre_nms_topk: int = 1000,
    max_detections: int = 100,
    target_size_hw: tuple[int, int] | None = None,
) -> (
    ClassificationInferenceOutput
    | DetectionInferenceOutput
    | SegmentationPrediction
    | RegressionPrediction
    | CountingPrediction
):
    """Load a deployment bundle, run prediction, and release resources cleanly."""
    with load_deployed_model(
        bundle_dir,
        config=config,
        backend=backend,
        device=device,
        score_threshold=score_threshold,
        iou_threshold=iou_threshold,
        pre_nms_topk=pre_nms_topk,
        max_detections=max_detections,
        target_size_hw=target_size_hw,
    ) as predictor:
        return predictor.predict(inputs)


__all__ = [
    "export_for_deployment",
    "load_deployed_model",
    "predict_deployed",
]
