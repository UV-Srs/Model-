"""Optional bridge converting UVM Vision containers into UVM Geometry inputs.

Note:
    This module is intentionally excluded from ``uvm.geometry.__init__`` so that core
    Geometry modules remain independent of ``uvm.vision`` and ``uvm.tasks``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

from uvm.core.exceptions import UVMConfigError, UVMShapeError
from uvm.core.schema import ClassVocabulary, validate_finite_float, validate_positive_int
from uvm.geometry.core import Contour2D, CoordinateFrame
from uvm.geometry.edges import extract_contours
from uvm.vision.annotations import BoundingBoxes
from uvm.vision.core import BoxFormat, ChannelSemantics, ImageLayout, PixelRangePolicy
from uvm.vision.inputs import VisionImage, VisionImageBatch


@runtime_checkable
class DetectionPredictionSampleProtocol(Protocol):
    """Structural protocol for per-image detection predictions (no ``uvm.tasks`` import)."""

    @property
    def boxes(self) -> BoundingBoxes: ...

    @property
    def scores(self) -> torch.Tensor: ...

    @property
    def labels(self) -> torch.Tensor: ...

    @property
    def vocabulary(self) -> ClassVocabulary: ...


@dataclass(frozen=True, slots=True)
class GeometryROI:
    """Validated ``IMAGE_PIXEL`` ROI box derived from Vision annotations or predictions."""

    roi_xyxy: tuple[float, float, float, float]
    frame: CoordinateFrame
    label_id: int | None = None
    label_name: str | None = None
    score: float | None = None


def vision_image_to_luminance(image: VisionImage) -> tuple[torch.Tensor, CoordinateFrame]:
    """Convert an unnormalized ``VisionImage`` into a 2D ``(H, W)`` luminance tensor and frame.

    Supports ``GRAYSCALE``, ``RGB``, ``RGBA``, and ``BGR`` semantics in ``CHW``/``HWC``
    layouts for unnormalized pixel-range policies (``UINT8_0_255``, ``FLOAT_0_1``,
    ``FLOAT_0_255``, ``FLOAT_MINUS_1_1``). Explicitly rejects ``MULTISPECTRAL`` and
    ``NORMALIZED_FLOAT`` images (call ``image.denormalize()`` first).
    """
    if not isinstance(image, VisionImage):
        raise UVMConfigError(f"Expected VisionImage, got {type(image).__name__}.")
    image.validate()
    if image.range_policy == PixelRangePolicy.NORMALIZED_FLOAT:
        raise UVMConfigError(
            "vision_image_to_luminance expects unnormalized pixel inputs; "
            "call image.denormalize() before converting NORMALIZED_FLOAT images."
        )
    if image.channel_semantics == ChannelSemantics.MULTISPECTRAL:
        raise UVMConfigError(
            "vision_image_to_luminance does not support MULTISPECTRAL images; "
            "select or project a specific channel first."
        )

    chw = image if image.layout == ImageLayout.CHW else image.to_chw()
    ten = chw.tensor
    work = ten if ten.dtype in (torch.float32, torch.float64) else ten.to(dtype=torch.float32)

    if chw.channel_semantics == ChannelSemantics.GRAYSCALE:
        lum = work[0]
    elif chw.channel_semantics in (ChannelSemantics.RGB, ChannelSemantics.RGBA):
        lum = 0.2989 * work[0] + 0.5870 * work[1] + 0.1140 * work[2]
    elif chw.channel_semantics == ChannelSemantics.BGR:
        lum = 0.1140 * work[0] + 0.5870 * work[1] + 0.2989 * work[2]
    else:
        raise UVMConfigError(f"Unsupported channel_semantics: {chw.channel_semantics!r}.")

    frame = CoordinateFrame.image_pixel(image_size_hw=chw.spatial_size)
    return lum, frame


def vision_image_batch_to_luminance(
    batch: VisionImageBatch,
) -> tuple[tuple[torch.Tensor, CoordinateFrame], ...]:
    """Convert each item of a ``VisionImageBatch`` into ``(luminance_2d, IMAGE_PIXEL frame)``."""
    if not isinstance(batch, VisionImageBatch):
        raise UVMConfigError(f"Expected VisionImageBatch, got {type(batch).__name__}.")
    batch.validate()
    nchw = batch.to_nchw()
    results: list[tuple[torch.Tensor, CoordinateFrame]] = []
    for idx in range(nchw.batch_size):
        img = VisionImage(
            tensor=nchw.tensor[idx],
            channel_semantics=nchw.channel_semantics,
            range_policy=nchw.range_policy,
            layout=ImageLayout.CHW,
            normalization=nchw.normalization,
            metadata=nchw.metadata,
        )
        results.append(vision_image_to_luminance(img))
    return tuple(results)


def bounding_boxes_to_rois(
    boxes: BoundingBoxes,
    *,
    labels: torch.Tensor | None = None,
    scores: torch.Tensor | None = None,
    vocabulary: ClassVocabulary | None = None,
    min_score: float = 0.0,
) -> tuple[GeometryROI, ...]:
    """Convert Vision ``BoundingBoxes`` into full-image ``IMAGE_PIXEL`` ``GeometryROI`` items."""
    if not isinstance(boxes, BoundingBoxes):
        raise UVMConfigError(f"Expected BoundingBoxes, got {type(boxes).__name__}.")
    min_sc = validate_finite_float(min_score, "min_score")
    abs_boxes = boxes.to_absolute()
    n = abs_boxes.num_boxes
    frame = CoordinateFrame.image_pixel(image_size_hw=abs_boxes.image_size)

    if labels is not None and (not isinstance(labels, torch.Tensor) or labels.shape != (n,)):
        raise UVMShapeError(f"labels must have shape ({n},).")
    if scores is not None and (not isinstance(scores, torch.Tensor) or scores.shape != (n,)):
        raise UVMShapeError(f"scores must have shape ({n},).")
    if vocabulary is not None and not isinstance(vocabulary, ClassVocabulary):
        raise UVMConfigError(
            f"vocabulary must be ClassVocabulary or None, got {type(vocabulary).__name__}."
        )

    xyxy_tensor = abs_boxes.to_format(BoxFormat.XYXY)
    coords = xyxy_tensor.detach().to(dtype=torch.float64, device="cpu").tolist()
    rois: list[GeometryROI] = []
    for idx in range(n):
        sc_val = float(scores[idx].item()) if scores is not None else None
        if sc_val is not None and sc_val < min_sc:
            continue
        lbl_id = int(labels[idx].item()) if labels is not None else None
        lbl_name = (
            vocabulary.label_for(lbl_id)
            if (lbl_id is not None and vocabulary is not None)
            else None
        )
        box = coords[idx]
        rois.append(
            GeometryROI(
                roi_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                frame=frame,
                label_id=lbl_id,
                label_name=lbl_name,
                score=sc_val,
            )
        )
    return tuple(rois)


def detection_sample_to_rois(
    prediction: DetectionPredictionSampleProtocol,
    *,
    class_names: Sequence[str] | None = None,
    min_score: float = 0.0,
) -> tuple[GeometryROI, ...]:
    """Convert a per-image detection prediction into filtered ``GeometryROI`` objects."""
    if not isinstance(prediction, DetectionPredictionSampleProtocol):
        raise UVMConfigError(
            "prediction must satisfy DetectionPredictionSampleProtocol, "
            f"got {type(prediction).__name__}."
        )
    allowed: set[str] | None = None
    if class_names is not None:
        if isinstance(class_names, (str, bytes)) or not isinstance(class_names, Sequence):
            raise UVMConfigError("class_names must be a sequence of strings or None.")
        allowed = {str(name) for name in class_names}

    all_rois = bounding_boxes_to_rois(
        prediction.boxes,
        labels=prediction.labels,
        scores=prediction.scores,
        vocabulary=prediction.vocabulary,
        min_score=min_score,
    )
    if allowed is None:
        return all_rois
    return tuple(r for r in all_rois if r.label_name in allowed)


def mask_to_contours(
    mask: torch.Tensor,
    *,
    min_points: int = 8,
    closed_only: bool = False,
    extract_boundary_edges: bool = False,
) -> tuple[Contour2D, ...]:
    """Convert a 2D ``(H, W)`` or ``(1, H, W)`` binary mask into ``IMAGE_PIXEL`` ``Contour2D``s.

    Limitations (inherited from G2 ``extract_contours``):
        - Filled masks with interior holes only yield outer boundaries when
          ``extract_boundary_edges=False``; set ``extract_boundary_edges=True`` to trace
          1px boundary edges separating outer and inner contours.
        - Branched or V-shaped 1px skeletons may not preserve sequential vertex ordering for
          ``Contour2D.arc_length()``.
    """
    validate_positive_int(min_points, "min_points")
    if not isinstance(mask, torch.Tensor):
        raise UVMShapeError(f"mask must be torch.Tensor, got {type(mask).__name__}.")
    if extract_boundary_edges:
        if mask.ndim == 2:
            m_2d = mask
        elif mask.ndim == 3 and mask.shape[0] == 1:
            m_2d = mask[0]
        else:
            raise UVMShapeError(
                f"mask must have shape (H, W) or (1, H, W), got {tuple(mask.shape)}."
            )
        mask_float = (m_2d > 0).to(dtype=torch.float32) if m_2d.dtype != torch.bool else m_2d.to(
            dtype=torch.float32
        )
        # 4-neighbor interior erosion extracts exact 8-connected outer and hole boundaries.
        k4 = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]],
            dtype=torch.float32,
            device=mask_float.device,
        ).view(1, 1, 3, 3)
        nbr_sum = torch.conv2d(mask_float.unsqueeze(0).unsqueeze(0), k4, padding=1)[0, 0]
        boundary_mask = (mask_float > 0.0) & (nbr_sum < 5.0)
        return extract_contours(boundary_mask, min_points=min_points, closed_only=closed_only)
    return extract_contours(mask, min_points=min_points, closed_only=closed_only)
