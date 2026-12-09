"""Task interfaces and modular vision/geometry task contracts."""

from __future__ import annotations

from uvm.tasks.vision import (
    VISION_CLASSIFICATION_TASK_TYPE,
    VISION_DETECTION_FIELDS,
    VISION_DETECTION_TASK_TYPE,
    VisionClassificationBatch,
    VisionClassificationTaskProtocol,
    VisionDetectionBatch,
    VisionDetectionTaskProtocol,
    VisionTaskProtocol,
    build_vision_classification_schema,
    build_vision_detection_schema,
    canonicalize_detection_boxes,
    extract_vision_input_spec,
    format_detection_boxes,
    parse_detection_schema_box_contract,
    validate_classification_logits,
    validate_detection_outputs,
    validate_vision_classification_schema,
    validate_vision_detection_schema,
    validate_vision_model_spec,
    validate_vision_task_model_spec,
)

__all__ = [
    "VISION_CLASSIFICATION_TASK_TYPE",
    "VISION_DETECTION_FIELDS",
    "VISION_DETECTION_TASK_TYPE",
    "VisionClassificationBatch",
    "VisionClassificationTaskProtocol",
    "VisionDetectionBatch",
    "VisionDetectionTaskProtocol",
    "VisionTaskProtocol",
    "build_vision_classification_schema",
    "build_vision_detection_schema",
    "canonicalize_detection_boxes",
    "extract_vision_input_spec",
    "format_detection_boxes",
    "parse_detection_schema_box_contract",
    "validate_classification_logits",
    "validate_detection_outputs",
    "validate_vision_classification_schema",
    "validate_vision_detection_schema",
    "validate_vision_model_spec",
    "validate_vision_task_model_spec",
]
