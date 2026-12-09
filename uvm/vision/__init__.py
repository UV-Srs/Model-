"""UVM Vision v0.1: core contracts, validated inputs, detection annotations, and adapter hooks."""

from __future__ import annotations

from uvm.vision.adapters import (
    AdaptedClassificationSample,
    AdaptedDetectionSample,
    ClassificationDatasetAdapterProtocol,
    DetectionDatasetAdapterProtocol,
    VisionDatasetAdapterProtocol,
    validate_classification_adapter_sample,
    validate_detection_adapter_sample,
)
from uvm.vision.annotations import (
    BoundingBoxes,
    DetectionAnnotation,
    DetectionBatch,
    convert_box_format,
    denormalize_boxes,
    normalize_boxes,
    validate_box_tensor,
)
from uvm.vision.core import (
    BATCHED_IMAGE_LAYOUTS,
    SUPPORTED_FLOAT_DTYPES,
    SUPPORTED_IMAGE_DTYPES,
    SUPPORTED_LABEL_DTYPES,
    UNBATCHED_IMAGE_LAYOUTS,
    BoxFormat,
    ChannelSemantics,
    CoordinateSystem,
    ImageLayout,
    ImageNormalization,
    PixelRangePolicy,
    VisionBatchProtocol,
    VisionInputSpec,
    validate_image_size,
)
from uvm.vision.inputs import VisionImage, VisionImageBatch

__all__ = [
    "BATCHED_IMAGE_LAYOUTS",
    "SUPPORTED_FLOAT_DTYPES",
    "SUPPORTED_IMAGE_DTYPES",
    "SUPPORTED_LABEL_DTYPES",
    "UNBATCHED_IMAGE_LAYOUTS",
    "AdaptedClassificationSample",
    "AdaptedDetectionSample",
    "BoundingBoxes",
    "BoxFormat",
    "ChannelSemantics",
    "ClassificationDatasetAdapterProtocol",
    "CoordinateSystem",
    "DetectionAnnotation",
    "DetectionBatch",
    "DetectionDatasetAdapterProtocol",
    "ImageLayout",
    "ImageNormalization",
    "PixelRangePolicy",
    "VisionBatchProtocol",
    "VisionDatasetAdapterProtocol",
    "VisionImage",
    "VisionImageBatch",
    "VisionInputSpec",
    "convert_box_format",
    "denormalize_boxes",
    "normalize_boxes",
    "validate_box_tensor",
    "validate_classification_adapter_sample",
    "validate_detection_adapter_sample",
    "validate_image_size",
]
