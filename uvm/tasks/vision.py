"""Vision task integration hub linking ``uvm.vision`` with ``ModelSpec`` and IMI lifecycles."""

from __future__ import annotations

from uvm.core.exceptions import UVMConfigError
from uvm.core.schema import unfreeze_to_json
from uvm.core.specs import ModelSpec
from uvm.tasks.base import VisionTaskProtocol
from uvm.tasks.classification import (
    VISION_CLASSIFICATION_TASK_TYPE,
    ClassificationPrediction,
    VisionClassificationBatch,
    VisionClassificationTask,
    VisionClassificationTaskProtocol,
    build_vision_classification_schema,
    validate_classification_logits,
    validate_vision_classification_schema,
)
from uvm.tasks.counting import (
    VISION_COUNTING_TASK_TYPE,
    CountingLossKind,
    CountingPrediction,
    VisionCountingLossConfig,
    VisionCountingTask,
    VisionCountingTaskProtocol,
    build_vision_counting_schema,
    validate_vision_counting_schema,
)
from uvm.tasks.detection import (
    DEFAULT_FCOS_STRIDE_RANGES,
    VISION_DETECTION_FIELDS,
    VISION_DETECTION_TASK_TYPE,
    DetectionPrediction,
    FCOSInferenceConfig,
    FCOSLossConfig,
    FCOSRawOutputProtocol,
    VisionDetectionBatch,
    VisionDetectionSamplePrediction,
    VisionDetectionTaskProtocol,
    VisionFCOSDetectionTask,
    build_vision_detection_schema,
    canonicalize_detection_boxes,
    format_detection_boxes,
    parse_detection_schema_box_contract,
    validate_detection_outputs,
    validate_vision_detection_schema,
)
from uvm.tasks.regression import (
    VISION_REGRESSION_TASK_TYPE,
    RegressionLossKind,
    RegressionPrediction,
    TargetNormalization,
    VisionRegressionLossConfig,
    VisionRegressionTask,
    VisionRegressionTaskProtocol,
    build_vision_regression_schema,
    validate_vision_regression_schema,
)
from uvm.tasks.segmentation import (
    VISION_SEGMENTATION_TASK_TYPE,
    SegmentationPrediction,
    VisionSegmentationLossConfig,
    VisionSegmentationTask,
    VisionSegmentationTaskProtocol,
    build_vision_segmentation_schema,
    validate_vision_segmentation_schema,
)
from uvm.vision.core import VisionInputSpec, parse_box_format, parse_coordinate_system


def extract_vision_input_spec(model_spec: ModelSpec) -> VisionInputSpec | None:
    """Extract and cross-validate ``VisionInputSpec`` from a ``ModelSpec``, if declared."""
    if not isinstance(model_spec, ModelSpec):
        raise UVMConfigError(f"Expected ModelSpec, got {type(model_spec).__name__}.")
    from_preproc: VisionInputSpec | None = None
    if model_spec.preprocessing_spec is not None:
        from_preproc = VisionInputSpec.from_preprocessing_spec(model_spec.preprocessing_spec)

    from_schema: VisionInputSpec | None = None
    if "vision_input_spec" in model_spec.output_schema.metadata:
        raw_spec = unfreeze_to_json(
            model_spec.output_schema.metadata["vision_input_spec"],
            "OutputSchema.metadata.vision_input_spec",
        )
        from_schema = VisionInputSpec.from_dict(raw_spec)

    if from_preproc is not None and from_schema is not None and from_preproc != from_schema:
        raise UVMConfigError(
            "ModelSpec.preprocessing_spec VisionInputSpec conflicts with "
            "output_schema.metadata['vision_input_spec']."
        )
    return from_preproc if from_preproc is not None else from_schema


def validate_vision_model_spec(model_spec: ModelSpec) -> None:
    """Validate that ``model_spec`` forms a consistent UVM Vision specification."""
    if not isinstance(model_spec, ModelSpec):
        raise UVMConfigError(f"Expected ModelSpec, got {type(model_spec).__name__}.")
    schema = model_spec.output_schema
    if schema.task_type == VISION_CLASSIFICATION_TASK_TYPE:
        validate_vision_classification_schema(schema)
    elif schema.task_type == VISION_DETECTION_TASK_TYPE:
        validate_vision_detection_schema(schema)
    elif schema.task_type == VISION_SEGMENTATION_TASK_TYPE:
        validate_vision_segmentation_schema(schema)
    elif schema.task_type == VISION_REGRESSION_TASK_TYPE:
        validate_vision_regression_schema(schema)
    elif schema.task_type == VISION_COUNTING_TASK_TYPE:
        validate_vision_counting_schema(schema)
    else:
        raise UVMConfigError(
            f"Unsupported vision task_type {schema.task_type!r}; expected one of "
            "'classification', 'detection', 'semantic_segmentation', 'regression', or 'counting'."
        )
    extract_vision_input_spec(model_spec)


def validate_vision_task_model_spec(
    task: VisionTaskProtocol,
    model_spec: ModelSpec,
) -> None:
    """Validate ``model_spec`` and enforce input-spec compatibility against ``task``."""
    if not isinstance(task, VisionTaskProtocol):
        raise UVMConfigError(
            f"Expected VisionTaskProtocol, got {type(task).__name__}."
        )
    validate_vision_model_spec(model_spec)
    task.validate_output_schema(model_spec.output_schema)
    requires_input = task.requires_input_spec
    if not isinstance(requires_input, bool):
        raise UVMConfigError(
            f"VisionTaskProtocol.requires_input_spec must be a bool, "
            f"got {type(requires_input).__name__}."
        )
    spec_input = extract_vision_input_spec(model_spec)
    task_input = task.input_spec
    if task_input is not None and not isinstance(task_input, VisionInputSpec):
        raise UVMConfigError(
            f"task.input_spec must be VisionInputSpec or None, got {type(task_input).__name__}."
        )

    if task_input is not None and spec_input is not None:
        if spec_input != task_input:
            raise UVMConfigError(
                "Task input_spec is incompatible with ModelSpec VisionInputSpec: "
                f"task expects {task_input.to_dict()!r}, "
                f"ModelSpec declares {spec_input.to_dict()!r}."
            )
    elif task_input is not None and spec_input is None:
        raise UVMConfigError(
            "ModelSpec is missing required VisionInputSpec (declare via preprocessing_spec or "
            "output_schema.metadata['vision_input_spec']) to match task.input_spec."
        )
    elif task_input is None and spec_input is not None:
        raise UVMConfigError(
            "Task declares input_spec=None, missing required VisionInputSpec to satisfy "
            "ModelSpec Vision input requirements."
        )
    elif requires_input:
        raise UVMConfigError(
            "Neither Vision task nor ModelSpec declares a VisionInputSpec, which is required "
            "when task.requires_input_spec=True."
        )

    if isinstance(task, VisionDetectionTaskProtocol):
        schema_fmt, schema_coord = parse_detection_schema_box_contract(model_spec.output_schema)
        task_fmt = parse_box_format(task.box_format)
        task_coord = parse_coordinate_system(task.coordinate_system)
        if task_fmt != schema_fmt:
            raise UVMConfigError(
                f"Detection task box_format={task_fmt.value!r} is incompatible with "
                f"ModelSpec OutputSchema box_format={schema_fmt.value!r}."
            )
        if task_coord != schema_coord:
            raise UVMConfigError(
                f"Detection task coordinate_system={task_coord.value!r} is incompatible with "
                f"ModelSpec OutputSchema coordinate_system={schema_coord.value!r}."
            )


__all__ = [
    "DEFAULT_FCOS_STRIDE_RANGES",
    "VISION_CLASSIFICATION_TASK_TYPE",
    "VISION_COUNTING_TASK_TYPE",
    "VISION_DETECTION_FIELDS",
    "VISION_DETECTION_TASK_TYPE",
    "VISION_REGRESSION_TASK_TYPE",
    "VISION_SEGMENTATION_TASK_TYPE",
    "ClassificationPrediction",
    "CountingLossKind",
    "CountingPrediction",
    "DetectionPrediction",
    "FCOSInferenceConfig",
    "FCOSLossConfig",
    "FCOSRawOutputProtocol",
    "RegressionLossKind",
    "RegressionPrediction",
    "SegmentationPrediction",
    "TargetNormalization",
    "VisionClassificationBatch",
    "VisionClassificationTask",
    "VisionClassificationTaskProtocol",
    "VisionCountingLossConfig",
    "VisionCountingTask",
    "VisionCountingTaskProtocol",
    "VisionDetectionBatch",
    "VisionDetectionSamplePrediction",
    "VisionDetectionTaskProtocol",
    "VisionFCOSDetectionTask",
    "VisionRegressionLossConfig",
    "VisionRegressionTask",
    "VisionRegressionTaskProtocol",
    "VisionSegmentationLossConfig",
    "VisionSegmentationTask",
    "VisionSegmentationTaskProtocol",
    "VisionTaskProtocol",
    "build_vision_classification_schema",
    "build_vision_counting_schema",
    "build_vision_detection_schema",
    "build_vision_regression_schema",
    "build_vision_segmentation_schema",
    "canonicalize_detection_boxes",
    "extract_vision_input_spec",
    "format_detection_boxes",
    "parse_detection_schema_box_contract",
    "validate_classification_logits",
    "validate_detection_outputs",
    "validate_vision_classification_schema",
    "validate_vision_counting_schema",
    "validate_vision_detection_schema",
    "validate_vision_model_spec",
    "validate_vision_regression_schema",
    "validate_vision_segmentation_schema",
    "validate_vision_task_model_spec",
]
