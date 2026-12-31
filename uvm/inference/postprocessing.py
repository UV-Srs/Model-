"""Classification and FCOS detection postprocessing for standalone inference.

Purpose:
    Decode raw model logits/tensors (from either PyTorch or ONNX Runtime) into
    structured ``ClassificationInferenceOutput`` and ``DetectionInferenceOutput``
    objects using UVM's existing ``log_softmax``, ``generate_grid_points``,
    ``decode_fcos_boxes``, and ``non_max_suppression`` ops.

Public Interfaces:
    - ``postprocess_classification``
    - ``postprocess_fcos_detection``

Dependencies:
    ``collections.abc``, ``torch``, ``uvm.core.exceptions``, ``uvm.core.schema``,
    ``uvm.inference.contracts``, ``uvm.ops.*``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch

from uvm.core.exceptions import UVMConfigError, UVMDataValidationError, UVMShapeError
from uvm.core.schema import ClassVocabulary
from uvm.core.validation import assert_finite
from uvm.inference.contracts import (
    ClassificationInferenceOutput,
    CountingPrediction,
    DetectionInferenceOutput,
    DetectionSampleInferenceOutput,
    RegressionPrediction,
    SegmentationPrediction,
    TargetNormalization,
)
from uvm.inference.preprocessing import _resize_nchw_bilinear
from uvm.ops.fcos import decode_fcos_boxes, generate_grid_points
from uvm.ops.losses import log_softmax
from uvm.ops.nms import non_max_suppression


def _resolve_label_names(
    class_ids: Sequence[int], vocabulary: ClassVocabulary | None
) -> tuple[str, ...]:
    if vocabulary is None:
        return tuple(str(cid) for cid in class_ids)
    return tuple(vocabulary.classes[cid] for cid in class_ids)


def postprocess_classification(
    logits: torch.Tensor,
    *,
    vocabulary: ClassVocabulary | None,
) -> ClassificationInferenceOutput:
    """Convert raw ``(N, C)`` classification logits into probabilities and class labels."""
    if logits.ndim != 2:
        raise UVMShapeError(
            f"Expected 2D classification logits (N, C), got {tuple(logits.shape)}."
        )
    if vocabulary is not None and logits.shape[1] != vocabulary.num_classes:
        raise UVMShapeError(
            f"Classification logits class count {logits.shape[1]} mismatches "
            f"vocabulary num_classes={vocabulary.num_classes}."
        )
    assert_finite(logits, name="classification_logits")
    probs = torch.exp(log_softmax(logits.to(dtype=torch.float32), dim=1))
    pred_ids = logits.argmax(dim=1).to(dtype=torch.int64)
    label_names = _resolve_label_names([int(x) for x in pred_ids.tolist()], vocabulary)
    return ClassificationInferenceOutput(
        logits=logits,
        probabilities=probs,
        predicted_class_ids=pred_ids,
        predicted_labels=label_names,
        vocabulary=vocabulary,
    )


def postprocess_fcos_detection(
    cls_logits: torch.Tensor,
    reg_preds: torch.Tensor,
    ctr_logits: torch.Tensor,
    *,
    canvas_size_hw: tuple[int, int],
    original_sizes_hw: Sequence[tuple[int, int]],
    valid_regions: Sequence[tuple[int, int, int, int]],
    scale_factors_yx: Sequence[tuple[float, float]],
    vocabulary: ClassVocabulary | None,
    score_threshold: float,
    iou_threshold: float,
    pre_nms_topk: int,
    max_detections: int,
    strides: tuple[int, ...] = (8, 16, 32),
) -> DetectionInferenceOutput:
    """Decode raw FCOS tensors into NMS-filtered boxes in original image coordinates."""
    batch_n = int(cls_logits.shape[0])
    h_c, w_c = canvas_size_hw
    feature_shapes = tuple((h_c // s, w_c // s) for s in strides)
    grid_points, _ = generate_grid_points(
        feature_shapes,
        strides,
        device=cls_logits.device,
        dtype=torch.float32,
    )
    if int(grid_points.shape[0]) != int(cls_logits.shape[1]):
        raise UVMShapeError(
            f"FCOS point count mismatch: expected {grid_points.shape[0]} for canvas "
            f"{canvas_size_hw}, got {cls_logits.shape[1]}."
        )

    sample_outputs: list[DetectionSampleInferenceOutput] = []
    for idx in range(batch_n):
        orig_h, orig_w = original_sizes_hw[idx]
        vx0, vy0, vx1, vy1 = valid_regions[idx]
        sy, sx = scale_factors_yx[idx]

        cls_prob = torch.sigmoid(cls_logits[idx].to(dtype=torch.float32))
        ctr_prob = torch.sigmoid(ctr_logits[idx].to(dtype=torch.float32)).unsqueeze(-1)
        scores_ac = torch.sqrt(torch.clamp(cls_prob * ctr_prob, min=0.0))
        decoded_px = decode_fcos_boxes(grid_points, reg_preds[idx].to(dtype=torch.float32))

        keep_mask = scores_ac >= score_threshold
        pair_indices = torch.nonzero(keep_mask, as_tuple=False)
        if pair_indices.shape[0] > 0:
            pt_idx = pair_indices[:, 0]
            cls_idx = pair_indices[:, 1].to(dtype=torch.int64)
            cand_boxes = decoded_px[pt_idx].clone()
            cand_boxes[:, 0] = torch.clamp(cand_boxes[:, 0], min=float(vx0), max=float(vx1))
            cand_boxes[:, 1] = torch.clamp(cand_boxes[:, 1], min=float(vy0), max=float(vy1))
            cand_boxes[:, 2] = torch.clamp(cand_boxes[:, 2], min=float(vx0), max=float(vx1))
            cand_boxes[:, 3] = torch.clamp(cand_boxes[:, 3], min=float(vy0), max=float(vy1))
            cand_scores = scores_ac[pt_idx, cls_idx]
            valid_ext = (cand_boxes[:, 2] > cand_boxes[:, 0]) & (
                cand_boxes[:, 3] > cand_boxes[:, 1]
            )
            cand_boxes = cand_boxes[valid_ext]
            cand_scores = cand_scores[valid_ext]
            cand_labels = cls_idx[valid_ext]
        else:
            dev = cls_logits.device
            cand_boxes = torch.empty((0, 4), dtype=torch.float32, device=dev)
            cand_scores = torch.empty((0,), dtype=torch.float32, device=dev)
            cand_labels = torch.empty((0,), dtype=torch.int64, device=dev)

        if cand_boxes.shape[0] > 0:
            kept = non_max_suppression(
                cand_boxes,
                cand_scores,
                cand_labels,
                iou_threshold=iou_threshold,
                score_threshold=0.0,
                pre_nms_topk=pre_nms_topk,
                max_detections=max_detections,
                class_aware=True,
            )
            kept_boxes = cand_boxes[kept].clone()
            kept_scores = cand_scores[kept]
            kept_labels = cand_labels[kept]
            # Restore boxes back to original unresized image pixel coordinates
            kept_boxes[:, 0] = torch.clamp(kept_boxes[:, 0] / sx, min=0.0, max=float(orig_w))
            kept_boxes[:, 1] = torch.clamp(kept_boxes[:, 1] / sy, min=0.0, max=float(orig_h))
            kept_boxes[:, 2] = torch.clamp(kept_boxes[:, 2] / sx, min=0.0, max=float(orig_w))
            kept_boxes[:, 3] = torch.clamp(kept_boxes[:, 3] / sy, min=0.0, max=float(orig_h))
        else:
            kept_boxes = cand_boxes
            kept_scores = cand_scores
            kept_labels = cand_labels

        label_names = _resolve_label_names([int(x) for x in kept_labels.tolist()], vocabulary)
        sample_outputs.append(
            DetectionSampleInferenceOutput(
                boxes=kept_boxes,
                scores=kept_scores,
                labels=kept_labels,
                label_names=label_names,
                image_size=(orig_h, orig_w),
            )
        )

    return DetectionInferenceOutput(predictions=tuple(sample_outputs), vocabulary=vocabulary)


def postprocess_segmentation(
    logits: torch.Tensor,
    *,
    vocabulary: ClassVocabulary | None,
    valid_regions: tuple[tuple[int, int, int, int], ...] | None = None,
    original_sizes_hw: Sequence[tuple[int, int]] | None = None,
) -> SegmentationPrediction:
    """Decode ``(N, K, H, W)`` segmentation logits into probabilities and class masks."""
    if vocabulary is None:
        raise UVMConfigError("Semantic segmentation postprocessing requires a ClassVocabulary.")
    if logits.ndim != 4 or logits.shape[0] < 1:
        raise UVMShapeError(
            f"Expected 4D segmentation logits (N, K, H, W), got {tuple(logits.shape)}."
        )
    if int(logits.shape[1]) != vocabulary.num_classes:
        raise UVMShapeError(
            f"Segmentation logits channel count {logits.shape[1]} mismatches "
            f"vocabulary num_classes={vocabulary.num_classes}."
        )
    if not logits.is_floating_point():
        raise UVMDataValidationError(
            f"Segmentation logits must be floating-point, got {logits.dtype}."
        )
    assert_finite(logits, name="segmentation_logits")

    work = logits.to(dtype=torch.float32)
    if (
        valid_regions is not None
        and len(valid_regions) == int(work.shape[0])
        and len(set(valid_regions)) == 1
    ):
        vx0, vy0, vx1, vy1 = valid_regions[0]
        if vx0 == 0 and vy0 == 0 and (vy1, vx1) != (int(work.shape[2]), int(work.shape[3])):
            work = work[:, :, :vy1, :vx1]

    if (
        original_sizes_hw is not None
        and len(original_sizes_hw) == int(work.shape[0])
        and len(set(original_sizes_hw)) == 1
    ):
        orig_h, orig_w = original_sizes_hw[0]
        if (orig_h, orig_w) != (int(work.shape[2]), int(work.shape[3])):
            # Resize continuous logits (never discrete class IDs) to restore original HxW.
            work = _resize_nchw_bilinear(work, target_hw=(orig_h, orig_w))
            valid_regions = tuple((0, 0, orig_w, orig_h) for _ in range(int(work.shape[0])))

    probs = torch.exp(log_softmax(work, dim=1))
    pred_masks = work.argmax(dim=1).to(dtype=torch.int64)
    return SegmentationPrediction(
        logits=work,
        probabilities=probs,
        predicted_masks=pred_masks,
        vocabulary=vocabulary,
        valid_regions=valid_regions,
    )


def postprocess_regression(
    raw_outputs: torch.Tensor,
    *,
    target_names: Sequence[str],
    units: Mapping[str, str],
    target_normalization: TargetNormalization | None = None,
) -> RegressionPrediction:
    """Decode ``(N, D)`` regression outputs and apply inverse ``TargetNormalization``."""
    if raw_outputs.ndim != 2 or raw_outputs.shape[0] < 1:
        raise UVMShapeError(
            f"Expected 2D regression outputs (N, D), got {tuple(raw_outputs.shape)}."
        )
    if int(raw_outputs.shape[1]) != len(target_names):
        raise UVMShapeError(
            f"Regression output dim {raw_outputs.shape[1]} mismatches "
            f"len(target_names)={len(target_names)}."
        )
    if not raw_outputs.is_floating_point():
        raise UVMDataValidationError(
            f"Regression outputs must be floating-point, got {raw_outputs.dtype}."
        )
    assert_finite(raw_outputs, name="regression_outputs")
    raw_f32 = raw_outputs.to(dtype=torch.float32)
    values = (
        target_normalization.denormalize(raw_f32)
        if target_normalization is not None
        else raw_f32
    )
    assert_finite(values, name="regression_values")
    return RegressionPrediction(
        values=values,
        raw_values=raw_f32,
        target_names=tuple(target_names),
        units=units,
    )


def postprocess_counting(
    raw_outputs: torch.Tensor,
    *,
    unit: str = "objects",
) -> CountingPrediction:
    """Decode ``(N, 1)`` or ``(N,)`` counting outputs into validated ``CountingPrediction``."""
    if not raw_outputs.is_floating_point():
        raise UVMDataValidationError(
            f"Counting outputs must be floating-point, got {raw_outputs.dtype}."
        )
    flat = (
        raw_outputs.squeeze(-1)
        if raw_outputs.ndim == 2 and int(raw_outputs.shape[1]) == 1
        else raw_outputs
    )
    if flat.ndim != 1 or flat.shape[0] < 1:
        raise UVMShapeError(
            f"Expected counting outputs (N,) or (N, 1), got {tuple(raw_outputs.shape)}."
        )
    assert_finite(flat, name="counting_outputs")
    raw_f32 = flat.to(dtype=torch.float32)
    if bool((raw_f32 < 0.0).any().item()):
        raise UVMDataValidationError("Counting outputs must be >= 0.")
    rounded = torch.round(raw_f32).to(dtype=torch.int64)
    return CountingPrediction(
        raw_counts=raw_f32,
        rounded_counts=rounded,
        unit=unit,
    )


__all__ = [
    "postprocess_classification",
    "postprocess_counting",
    "postprocess_fcos_detection",
    "postprocess_regression",
    "postprocess_segmentation",
]
