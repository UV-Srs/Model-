"""Pure, framework-independent classification and detection metrics for UVM Vision.

Contracts Implemented:
    - Classification metrics: accuracy, per-class precision/recall/F1, macro/micro/weighted
      averages, confusion matrix ``[true, pred]``, and per-class support.
    - Detection metrics (shared matching path for AP and mean IoU):
      - ``voc_compat``: strict ``IoU > tau``, combined ordinary+difficult max-IoU pool,
        original ``gt_index`` tie-breaking, duplicate ordinary detection -> FP, forbids
        ``is_crowd`` flags, supports ``voc_2007_11_point`` and ``voc_all_point``.
      - ``coco_style``: ``IoU >= tau`` unmatched-ordinary matching with non-consuming
        ``is_difficult`` IoU / ``is_crowd`` IoA fallback, default cap ``100`` per
        ``(image, class)``, and ``coco_101_point`` interpolation (UVM COCO-style AP,
        not full ``pycocotools`` mask/size parity).
      - ``uvm_deterministic``: ``IoU >= tau`` with permutation-stable semantic tie-breaking
        ``(-iou, already_matched, is_difficult, gt_index)`` and ``is_crowd`` IoA fallback.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch

from uvm.core.device import ensure_same_device
from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMShapeError,
)
from uvm.core.validation import assert_finite
from uvm.ops.boxes import box_ioa, box_iou, validate_xyxy_boxes

MatchingPolicy = Literal["voc_compat", "coco_style", "uvm_deterministic"]
APMode = Literal["voc_2007_11_point", "voc_all_point", "coco_101_point"]
EvalPreset = Literal["voc", "coco_style", "custom"]
CrowdMetric = Literal["none", "ioa"]


@dataclass(frozen=True, slots=True)
class DetectionEvaluationConfig:
    """Immutable configuration recording every parameter affecting detection metrics."""

    preset: EvalPreset
    matching_policy: MatchingPolicy
    ap_mode: APMode
    iou_thresholds: tuple[float, ...]
    mean_iou_threshold: float
    max_detections_per_image_per_class: int | None
    allow_difficult: bool
    allow_crowd: bool
    crowd_overlap_metric: CrowdMetric

    def __post_init__(self) -> None:
        if self.preset not in {"voc", "coco_style", "custom"}:
            raise UVMConfigError(f"Unsupported preset {self.preset!r}.")
        if self.matching_policy not in {"voc_compat", "coco_style", "uvm_deterministic"}:
            raise UVMConfigError(f"Unsupported matching_policy {self.matching_policy!r}.")
        if self.ap_mode not in {"voc_2007_11_point", "voc_all_point", "coco_101_point"}:
            raise UVMConfigError(f"Unsupported ap_mode {self.ap_mode!r}.")
        if self.crowd_overlap_metric not in {"none", "ioa"}:
            raise UVMConfigError(
                f"Unsupported crowd_overlap_metric {self.crowd_overlap_metric!r}."
            )
        if not isinstance(self.iou_thresholds, tuple) or not self.iou_thresholds:
            raise UVMConfigError("iou_thresholds must be a non-empty tuple of floats.")
        prev_t = -1.0
        for idx, thresh in enumerate(self.iou_thresholds):
            if isinstance(thresh, bool) or not isinstance(thresh, (int, float)):
                raise UVMConfigError(
                    f"iou_thresholds[{idx}] must be numeric, got {thresh!r}."
                )
            tf = float(thresh)
            if not math.isfinite(tf) or tf <= 0.0 or tf > 1.0:
                raise UVMConfigError(
                    f"iou_thresholds[{idx}] must be finite in (0.0, 1.0], got {thresh!r}."
                )
            if tf <= prev_t:
                raise UVMConfigError(
                    "iou_thresholds must be strictly increasing without duplicates."
                )
            prev_t = tf

        if isinstance(self.mean_iou_threshold, bool) or not isinstance(
            self.mean_iou_threshold, (int, float)
        ):
            raise UVMConfigError(
                "mean_iou_threshold must be a finite float in (0, 1], "
                f"got {self.mean_iou_threshold!r}."
            )
        miou_t = float(self.mean_iou_threshold)
        if not math.isfinite(miou_t) or miou_t <= 0.0 or miou_t > 1.0:
            raise UVMConfigError(
                f"mean_iou_threshold must be finite in (0.0, 1.0], got {self.mean_iou_threshold!r}."
            )

        if self.max_detections_per_image_per_class is not None:
            cap = self.max_detections_per_image_per_class
            if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
                raise UVMConfigError(
                    "max_detections_per_image_per_class must be None or int >= 1, "
                    f"got {cap!r}."
                )

        if not isinstance(self.allow_difficult, bool) or not isinstance(self.allow_crowd, bool):
            raise UVMConfigError("allow_difficult and allow_crowd must be booleans.")

        if self.matching_policy == "voc_compat":
            if self.allow_crowd or self.crowd_overlap_metric != "none":
                raise UVMConfigError(
                    "matching_policy='voc_compat' does not support crowd annotations "
                    "(allow_crowd must be False and crowd_overlap_metric='none')."
                )
        else:
            if self.allow_crowd and self.crowd_overlap_metric != "ioa":
                raise UVMConfigError(
                    "allow_crowd=True requires crowd_overlap_metric='ioa'."
                )
            if not self.allow_crowd and self.crowd_overlap_metric != "none":
                raise UVMConfigError(
                    "crowd_overlap_metric must be 'none' when allow_crowd=False."
                )

    @classmethod
    def voc(
        cls,
        *,
        ap_mode: Literal["voc_2007_11_point", "voc_all_point"] = "voc_all_point",
        iou_thresholds: tuple[float, ...] = (0.5,),
        mean_iou_threshold: float = 0.5,
        max_detections_per_image_per_class: int | None = None,
        allow_difficult: bool = True,
    ) -> DetectionEvaluationConfig:
        """Create exact Pascal VOC evaluation configuration (strict ``IoU > tau``, no crowd)."""
        return cls(
            preset="voc",
            matching_policy="voc_compat",
            ap_mode=ap_mode,
            iou_thresholds=tuple(float(t) for t in iou_thresholds),
            mean_iou_threshold=float(mean_iou_threshold),
            max_detections_per_image_per_class=max_detections_per_image_per_class,
            allow_difficult=allow_difficult,
            allow_crowd=False,
            crowd_overlap_metric="none",
        )

    @classmethod
    def coco_style(
        cls,
        *,
        iou_thresholds: tuple[float, ...] | None = None,
        mean_iou_threshold: float = 0.5,
        max_detections_per_image_per_class: int | None = 100,
        allow_difficult: bool = True,
        allow_crowd: bool = True,
    ) -> DetectionEvaluationConfig:
        """Create UVM COCO-style bounding-box configuration (101-point AP, default cap 100)."""
        thresholds = (
            tuple(round(0.50 + 0.05 * idx, 2) for idx in range(10))
            if iou_thresholds is None
            else tuple(float(t) for t in iou_thresholds)
        )
        return cls(
            preset="coco_style",
            matching_policy="coco_style",
            ap_mode="coco_101_point",
            iou_thresholds=thresholds,
            mean_iou_threshold=float(mean_iou_threshold),
            max_detections_per_image_per_class=max_detections_per_image_per_class,
            allow_difficult=allow_difficult,
            allow_crowd=allow_crowd,
            crowd_overlap_metric="ioa" if allow_crowd else "none",
        )


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    """Immutable single-label multi-class classification metric summary."""

    num_classes: int
    num_samples: int
    accuracy: float
    per_class_precision: tuple[float, ...]
    per_class_recall: tuple[float, ...]
    per_class_f1: tuple[float, ...]
    per_class_support: tuple[int, ...]
    macro_precision: float
    macro_recall: float
    macro_f1: float
    micro_precision: float
    micro_recall: float
    micro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    confusion_matrix: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class MeanIoUResult:
    """Immutable true-positive Mean IoU result bound to its evaluation configuration."""

    value: float
    num_matched_tp: int
    iou_threshold: float
    config: DetectionEvaluationConfig


@dataclass(frozen=True, slots=True)
class DetectionMetrics:
    """Immutable detection metric summary carrying its governing configuration."""

    config: DetectionEvaluationConfig
    num_classes: int
    num_images: int
    map: float
    map_50: float | None
    map_by_threshold: dict[float, float]
    per_class_ap: dict[int, float | None]
    per_class_ap_by_threshold: dict[float, dict[int, float | None]]
    mean_iou: float
    mean_iou_num_tp: int
    mean_iou_threshold: float
    per_class_precision_at_mean_iou_thresh: dict[int, float]
    per_class_recall_at_mean_iou_thresh: dict[int, float]
    per_class_f1_at_mean_iou_thresh: dict[int, float]
    per_class_support: dict[int, int]


def compute_classification_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    *,
    num_classes: int,
) -> ClassificationMetrics:
    """Compute confusion matrix (``[true, pred]``), accuracy, and P/R/F1 summaries."""
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 1:
        raise UVMConfigError(f"num_classes must be an int >= 1, got {num_classes!r}.")
    if not isinstance(predictions, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise UVMConfigError("predictions and targets must be torch.Tensor inputs.")
    if targets.is_floating_point() or targets.dtype == torch.bool:
        raise UVMConfigError(f"targets must have an integer dtype, got {targets.dtype}.")
    if targets.ndim != 1:
        raise UVMShapeError(f"targets must have 1D shape (N,), got {tuple(targets.shape)}.")

    num_samples = targets.shape[0]
    ensure_same_device(predictions, targets)

    if predictions.is_floating_point():
        if predictions.ndim != 2 or predictions.shape[1] != num_classes:
            raise UVMShapeError(
                f"Floating predictions (logits/probs) must have shape (N, {num_classes}), "
                f"got {tuple(predictions.shape)}."
            )
        if predictions.shape[0] != num_samples:
            raise UVMShapeError(
                f"Sample count mismatch: predictions {predictions.shape[0]} vs "
                f"targets {num_samples}."
            )
        assert_finite(predictions, name="predictions")
        pred_ids = predictions.argmax(dim=1).to(dtype=torch.int64)
    else:
        if predictions.dtype == torch.bool:
            raise UVMConfigError("predictions cannot have dtype torch.bool.")
        if predictions.ndim != 1 or predictions.shape[0] != num_samples:
            raise UVMShapeError(
                f"Integer prediction IDs must have shape ({num_samples},), "
                f"got {tuple(predictions.shape)}."
            )
        pred_ids = predictions.to(dtype=torch.int64)
        if num_samples > 0:
            min_p = int(pred_ids.min().item())
            max_p = int(pred_ids.max().item())
            if min_p < 0 or max_p >= num_classes:
                raise UVMDataValidationError(
                    f"predictions must be in [0, {num_classes}), observed [{min_p}, {max_p}]."
                )

    tgt_ids = targets.to(dtype=torch.int64)
    if num_samples > 0:
        min_t = int(tgt_ids.min().item())
        max_t = int(tgt_ids.max().item())
        if min_t < 0 or max_t >= num_classes:
            raise UVMDataValidationError(
                f"targets must be in [0, {num_classes}), observed [{min_t}, {max_t}]."
            )

    if num_samples == 0:
        zeros_f = (0.0,) * num_classes
        zeros_i = (0,) * num_classes
        empty_cm = tuple((0,) * num_classes for _ in range(num_classes))
        return ClassificationMetrics(
            num_classes=num_classes,
            num_samples=0,
            accuracy=0.0,
            per_class_precision=zeros_f,
            per_class_recall=zeros_f,
            per_class_f1=zeros_f,
            per_class_support=zeros_i,
            macro_precision=0.0,
            macro_recall=0.0,
            macro_f1=0.0,
            micro_precision=0.0,
            micro_recall=0.0,
            micro_f1=0.0,
            weighted_precision=0.0,
            weighted_recall=0.0,
            weighted_f1=0.0,
            confusion_matrix=empty_cm,
        )

    flat_idx = tgt_ids.cpu() * num_classes + pred_ids.cpu()
    counts = torch.bincount(flat_idx, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )
    cm_tuple = tuple(tuple(int(val) for val in row.tolist()) for row in counts)

    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    supports: list[int] = []
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for cls_id in range(num_classes):
        tp = cm_tuple[cls_id][cls_id]
        fp = sum(cm_tuple[r][cls_id] for r in range(num_classes)) - tp
        fn = sum(cm_tuple[cls_id]) - tp
        support = tp + fn

        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / support if support > 0 else 0.0
        f1 = (2.0 * p * r) / (p + r) if (p + r) > 0.0 else 0.0

        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)
        supports.append(support)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    accuracy = total_tp / float(num_samples)
    macro_p = sum(precisions) / float(num_classes)
    macro_r = sum(recalls) / float(num_classes)
    macro_f1 = sum(f1s) / float(num_classes)

    micro_p = total_tp / float(total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / float(total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (
        (2.0 * micro_p * micro_r) / (micro_p + micro_r) if (micro_p + micro_r) > 0.0 else 0.0
    )

    weighted_p = sum(p * s for p, s in zip(precisions, supports, strict=True)) / float(num_samples)
    weighted_r = sum(r * s for r, s in zip(recalls, supports, strict=True)) / float(num_samples)
    weighted_f1 = sum(f * s for f, s in zip(f1s, supports, strict=True)) / float(num_samples)

    return ClassificationMetrics(
        num_classes=num_classes,
        num_samples=num_samples,
        accuracy=accuracy,
        per_class_precision=tuple(precisions),
        per_class_recall=tuple(recalls),
        per_class_f1=tuple(f1s),
        per_class_support=tuple(supports),
        macro_precision=macro_p,
        macro_recall=macro_r,
        macro_f1=macro_f1,
        micro_precision=micro_p,
        micro_recall=micro_r,
        micro_f1=micro_f1,
        weighted_precision=weighted_p,
        weighted_recall=weighted_r,
        weighted_f1=weighted_f1,
        confusion_matrix=cm_tuple,
    )


@dataclass(frozen=True, slots=True)
class _ValidatedDetectionImage:
    pred_boxes: torch.Tensor
    pred_scores: torch.Tensor
    pred_labels: torch.Tensor
    gt_boxes: torch.Tensor
    gt_labels: torch.Tensor
    gt_is_difficult: torch.Tensor
    gt_is_crowd: torch.Tensor


@dataclass(frozen=True, slots=True)
class _MatchedClassResult:
    scores: tuple[float, ...]
    tp_flags: tuple[bool, ...]
    fp_flags: tuple[bool, ...]
    matched_ious: tuple[float, ...]
    num_ordinary_gt: int


def _validate_int_label_tensor(
    tensor: torch.Tensor,
    name: str,
    expected_len: int,
    num_classes: int,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise UVMConfigError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}.")
    if tensor.is_floating_point() or tensor.dtype == torch.bool:
        raise UVMConfigError(f"{name} requires an integer dtype, got {tensor.dtype}.")
    if tensor.ndim != 1 or tensor.shape[0] != expected_len:
        raise UVMShapeError(f"{name} must have shape ({expected_len},), got {tuple(tensor.shape)}.")
    if expected_len > 0:
        min_v = int(tensor.min().item())
        max_v = int(tensor.max().item())
        if min_v < 0 or max_v >= num_classes:
            raise UVMDataValidationError(
                f"{name} class labels must be in [0, {num_classes}), observed [{min_v}, {max_v}]."
            )


def _validate_bool_flag_sequence(
    seq: Sequence[torch.Tensor | None] | None,
    name: str,
    num_images: int,
) -> list[torch.Tensor | None]:
    if seq is None:
        return [None] * num_images
    if len(seq) != num_images:
        raise UVMShapeError(f"{name} length ({len(seq)}) must match image count ({num_images}).")
    return list(seq)


def _validate_detection_inputs(
    pred_boxes: Sequence[torch.Tensor],
    pred_scores: Sequence[torch.Tensor],
    pred_labels: Sequence[torch.Tensor],
    gt_boxes: Sequence[torch.Tensor],
    gt_labels: Sequence[torch.Tensor],
    *,
    num_classes: int,
    config: DetectionEvaluationConfig,
    gt_is_difficult: Sequence[torch.Tensor | None] | None,
    gt_is_crowd: Sequence[torch.Tensor | None] | None,
) -> list[_ValidatedDetectionImage]:
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 1:
        raise UVMConfigError(f"num_classes must be an int >= 1, got {num_classes!r}.")
    if not isinstance(config, DetectionEvaluationConfig):
        raise UVMConfigError(
            f"config must be a DetectionEvaluationConfig, got {type(config).__name__}."
        )

    num_images = len(gt_boxes)
    if not (
        len(pred_boxes)
        == len(pred_scores)
        == len(pred_labels)
        == len(gt_labels)
        == num_images
    ):
        raise UVMShapeError(
            "pred_boxes, pred_scores, pred_labels, gt_boxes, and gt_labels must have equal "
            "image counts."
        )

    diff_seq = _validate_bool_flag_sequence(gt_is_difficult, "gt_is_difficult", num_images)
    crowd_seq = _validate_bool_flag_sequence(gt_is_crowd, "gt_is_crowd", num_images)

    validated: list[_ValidatedDetectionImage] = []
    for img_idx in range(num_images):
        pb = pred_boxes[img_idx]
        ps = pred_scores[img_idx]
        pl = pred_labels[img_idx]
        gb = gt_boxes[img_idx]
        gl = gt_labels[img_idx]

        validate_xyxy_boxes(pb, name=f"pred_boxes[{img_idx}]", require_2d=True)
        validate_xyxy_boxes(gb, name=f"gt_boxes[{img_idx}]", require_2d=True)
        ensure_same_device(pb, ps)
        ensure_same_device(pb, pl)
        ensure_same_device(pb, gb)
        ensure_same_device(gb, gl)

        if not isinstance(ps, torch.Tensor) or not ps.is_floating_point():
            raise UVMConfigError(f"pred_scores[{img_idx}] must be a floating-point torch.Tensor.")
        if ps.ndim != 1 or ps.shape[0] != pb.shape[0]:
            raise UVMShapeError(
                f"pred_scores[{img_idx}] must have shape ({pb.shape[0]},), got {tuple(ps.shape)}."
            )
        assert_finite(ps, name=f"pred_scores[{img_idx}]")

        _validate_int_label_tensor(pl, f"pred_labels[{img_idx}]", pb.shape[0], num_classes)
        _validate_int_label_tensor(gl, f"gt_labels[{img_idx}]", gb.shape[0], num_classes)

        num_gt = gb.shape[0]
        raw_diff = diff_seq[img_idx]
        if raw_diff is None:
            diff_t = torch.zeros((num_gt,), dtype=torch.bool, device=gb.device)
        else:
            if not isinstance(raw_diff, torch.Tensor) or raw_diff.dtype != torch.bool:
                raise UVMConfigError(f"gt_is_difficult[{img_idx}] must be a torch.bool tensor.")
            if raw_diff.ndim != 1 or raw_diff.shape[0] != num_gt:
                raise UVMShapeError(
                    f"gt_is_difficult[{img_idx}] must have shape ({num_gt},), "
                    f"got {tuple(raw_diff.shape)}."
                )
            ensure_same_device(gb, raw_diff)
            if not config.allow_difficult and bool(torch.any(raw_diff).item()):
                raise UVMConfigError(
                    "Difficult annotations are present but config.allow_difficult is False."
                )
            diff_t = raw_diff

        raw_crowd = crowd_seq[img_idx]
        if raw_crowd is None:
            crowd_t = torch.zeros((num_gt,), dtype=torch.bool, device=gb.device)
        else:
            if not isinstance(raw_crowd, torch.Tensor) or raw_crowd.dtype != torch.bool:
                raise UVMConfigError(f"gt_is_crowd[{img_idx}] must be a torch.bool tensor.")
            if raw_crowd.ndim != 1 or raw_crowd.shape[0] != num_gt:
                raise UVMShapeError(
                    f"gt_is_crowd[{img_idx}] must have shape ({num_gt},), "
                    f"got {tuple(raw_crowd.shape)}."
                )
            ensure_same_device(gb, raw_crowd)
            if not config.allow_crowd and bool(torch.any(raw_crowd).item()):
                raise UVMConfigError(
                    f"Crowd annotations are forbidden by policy {config.matching_policy!r} "
                    "or config.allow_crowd=False."
                )
            crowd_t = raw_crowd

        if bool(torch.any(diff_t & crowd_t).item()):
            raise UVMDataValidationError(
                f"gt_boxes[{img_idx}] cannot mark the same ground truth as both difficult and "
                "crowd."
            )

        validated.append(
            _ValidatedDetectionImage(
                pred_boxes=pb,
                pred_scores=ps,
                pred_labels=pl.to(dtype=torch.int64),
                gt_boxes=gb,
                gt_labels=gl.to(dtype=torch.int64),
                gt_is_difficult=diff_t,
                gt_is_crowd=crowd_t,
            )
        )
    return validated


def _match_class_predictions(
    images: Sequence[_ValidatedDetectionImage],
    *,
    class_id: int,
    iou_threshold: float,
    config: DetectionEvaluationConfig,
) -> _MatchedClassResult:
    """Shared deterministic matching routine for AP and mean IoU."""
    cap = config.max_detections_per_image_per_class
    policy = config.matching_policy

    # Collect per-image predictions and apply optional per-image/per-class top-k cap BEFORE
    # global dataset-wide sorting and GT matching.
    global_preds: list[tuple[float, int, int, torch.Tensor]] = []
    per_image_gts: dict[
        int, tuple[torch.Tensor, list[bool], torch.Tensor]
    ] = {}
    num_ordinary_gt = 0

    for img_idx, img in enumerate(images):
        p_mask = img.pred_labels == class_id
        if bool(torch.any(p_mask).item()):
            orig_indices = torch.nonzero(p_mask, as_tuple=False).squeeze(1)
            img_preds: list[tuple[float, int, int, torch.Tensor]] = []
            for p_idx_t in orig_indices:
                p_idx = int(p_idx_t.item())
                score = float(img.pred_scores[p_idx].item())
                img_preds.append((score, img_idx, p_idx, img.pred_boxes[p_idx : p_idx + 1]))
            img_preds.sort(key=lambda item: (-item[0], item[2]))
            if cap is not None and len(img_preds) > cap:
                img_preds = img_preds[:cap]
            global_preds.extend(img_preds)

        g_mask = img.gt_labels == class_id
        if bool(torch.any(g_mask).item()):
            c_boxes = img.gt_boxes[g_mask]
            c_diff = img.gt_is_difficult[g_mask]
            c_crowd = img.gt_is_crowd[g_mask]

            non_crowd_mask = ~c_crowd
            non_crowd_boxes = c_boxes[non_crowd_mask]
            non_crowd_diff = [bool(v) for v in c_diff[non_crowd_mask].tolist()]
            crowd_boxes = c_boxes[c_crowd]

            num_ordinary_gt += sum(1 for is_d in non_crowd_diff if not is_d)
            per_image_gts[img_idx] = (non_crowd_boxes, non_crowd_diff, crowd_boxes)

    # Global descending score sort with stable (image_index, pred_index) tie-breaking.
    global_preds.sort(key=lambda item: (-item[0], item[1], item[2]))

    matched_by_img: dict[int, list[bool]] = {
        img_idx: [False] * len(gt_info[1]) for img_idx, gt_info in per_image_gts.items()
    }

    scores_out: list[float] = []
    tp_out: list[bool] = []
    fp_out: list[bool] = []
    ious_out: list[float] = []

    for score, img_idx, _, p_box in global_preds:
        scores_out.append(score)
        gt_entry = per_image_gts.get(img_idx)
        if gt_entry is None:
            tp_out.append(False)
            fp_out.append(True)
            ious_out.append(0.0)
            continue

        non_crowd_boxes, non_crowd_diff, crowd_boxes = gt_entry
        matched_flags = matched_by_img[img_idx]

        ious_nc = (
            [float(v) for v in box_iou(p_box, non_crowd_boxes).squeeze(0).tolist()]
            if non_crowd_boxes.shape[0] > 0
            else []
        )

        if policy == "voc_compat":
            best_idx = -1
            best_iou = -1.0
            for idx, ov in enumerate(ious_nc):
                if ov > best_iou:  # strictly > preserves lowest gt_index on ties
                    best_iou = ov
                    best_idx = idx
            if best_idx >= 0 and best_iou > iou_threshold:  # VOC strict '>'
                if non_crowd_diff[best_idx]:
                    tp_out.append(False)
                    fp_out.append(False)
                    ious_out.append(0.0)
                elif not matched_flags[best_idx]:
                    matched_flags[best_idx] = True
                    tp_out.append(True)
                    fp_out.append(False)
                    ious_out.append(best_iou)
                else:
                    tp_out.append(False)
                    fp_out.append(True)
                    ious_out.append(0.0)
            else:
                tp_out.append(False)
                fp_out.append(True)
                ious_out.append(0.0)
            continue

        crowd_ioa_max = (
            float(box_ioa(p_box, crowd_boxes).max().item())
            if crowd_boxes.shape[0] > 0
            else 0.0
        )

        if policy == "coco_style":
            best_ord_idx = -1
            best_ord_iou = -1.0
            for idx, ov in enumerate(ious_nc):
                if not non_crowd_diff[idx] and not matched_flags[idx] and ov > best_ord_iou:
                    best_ord_iou = ov
                    best_ord_idx = idx
            if best_ord_idx >= 0 and best_ord_iou >= iou_threshold:
                matched_flags[best_ord_idx] = True
                tp_out.append(True)
                fp_out.append(False)
                ious_out.append(best_ord_iou)
                continue

            best_diff_iou = max(
                (ov for idx, ov in enumerate(ious_nc) if non_crowd_diff[idx]),
                default=0.0,
            )
            if best_diff_iou >= iou_threshold or crowd_ioa_max >= iou_threshold:
                tp_out.append(False)
                fp_out.append(False)
                ious_out.append(0.0)
            else:
                tp_out.append(False)
                fp_out.append(True)
                ious_out.append(0.0)
            continue

        # policy == "uvm_deterministic": inclusive >= across unified non-crowd pool with
        # deterministic semantic tie-breaking (-iou, already_matched, is_difficult, gt_index).
        if ious_nc:
            best_idx = min(
                range(len(ious_nc)),
                key=lambda idx: (
                    -ious_nc[idx],
                    1 if matched_flags[idx] else 0,
                    1 if non_crowd_diff[idx] else 0,
                    idx,
                ),
            )
            best_iou = ious_nc[best_idx]
        else:
            best_idx = -1
            best_iou = 0.0

        if best_idx >= 0 and best_iou >= iou_threshold:
            if non_crowd_diff[best_idx]:
                tp_out.append(False)
                fp_out.append(False)
                ious_out.append(0.0)
            elif not matched_flags[best_idx]:
                matched_flags[best_idx] = True
                tp_out.append(True)
                fp_out.append(False)
                ious_out.append(best_iou)
            elif crowd_ioa_max >= iou_threshold:
                tp_out.append(False)
                fp_out.append(False)
                ious_out.append(0.0)
            else:
                tp_out.append(False)
                fp_out.append(True)
                ious_out.append(0.0)
        elif crowd_ioa_max >= iou_threshold:
            tp_out.append(False)
            fp_out.append(False)
            ious_out.append(0.0)
        else:
            tp_out.append(False)
            fp_out.append(True)
            ious_out.append(0.0)

    return _MatchedClassResult(
        scores=tuple(scores_out),
        tp_flags=tuple(tp_out),
        fp_flags=tuple(fp_out),
        matched_ious=tuple(ious_out),
        num_ordinary_gt=num_ordinary_gt,
    )


def _compute_ap_from_match(matched: _MatchedClassResult, ap_mode: APMode) -> float | None:
    npos = matched.num_ordinary_gt
    if npos == 0:
        return None
    if not matched.tp_flags:
        return 0.0

    recalls: list[float] = []
    precisions: list[float] = []
    cum_tp = 0
    cum_fp = 0
    for tp, fp in zip(matched.tp_flags, matched.fp_flags, strict=True):
        if tp:
            cum_tp += 1
        if fp:
            cum_fp += 1
        denom = cum_tp + cum_fp
        precisions.append(cum_tp / float(denom) if denom > 0 else 0.0)
        recalls.append(cum_tp / float(npos))

    if ap_mode == "voc_2007_11_point":
        ap_sum = 0.0
        for step in range(11):
            r_thresh = step / 10.0
            p_max = max(
                (p for r, p in zip(recalls, precisions, strict=True) if r >= r_thresh),
                default=0.0,
            )
            ap_sum += p_max
        return ap_sum / 11.0

    if ap_mode == "coco_101_point":
        ap_sum = 0.0
        for step in range(101):
            r_thresh = step / 100.0
            p_max = max(
                (p for r, p in zip(recalls, precisions, strict=True) if r >= r_thresh),
                default=0.0,
            )
            ap_sum += p_max
        return ap_sum / 101.0

    # ap_mode == "voc_all_point" (VOC 2010-2012 VOCap precision envelope)
    mrec = [0.0, *recalls, 1.0]
    mpre = [0.0, *precisions, 0.0]
    for idx in range(len(mpre) - 2, -1, -1):
        if mpre[idx + 1] > mpre[idx]:
            mpre[idx] = mpre[idx + 1]
    ap = 0.0
    for idx in range(1, len(mrec)):
        if mrec[idx] != mrec[idx - 1]:
            ap += (mrec[idx] - mrec[idx - 1]) * mpre[idx]
    return ap


def mean_iou(
    pred_boxes: Sequence[torch.Tensor],
    pred_scores: Sequence[torch.Tensor],
    pred_labels: Sequence[torch.Tensor],
    gt_boxes: Sequence[torch.Tensor],
    gt_labels: Sequence[torch.Tensor],
    *,
    num_classes: int,
    config: DetectionEvaluationConfig | None = None,
    iou_threshold: float | None = None,
    gt_is_difficult: Sequence[torch.Tensor | None] | None = None,
    gt_is_crowd: Sequence[torch.Tensor | None] | None = None,
) -> MeanIoUResult:
    """Compute unweighted dataset-wide mean IoU across matched true-positive pairs only."""
    eval_cfg = DetectionEvaluationConfig.voc() if config is None else config
    if iou_threshold is not None:
        if isinstance(iou_threshold, bool) or not isinstance(iou_threshold, (int, float)):
            raise UVMConfigError(f"iou_threshold must be finite in (0, 1], got {iou_threshold!r}.")
        t_val = float(iou_threshold)
        if not math.isfinite(t_val) or t_val <= 0.0 or t_val > 1.0:
            raise UVMConfigError(f"iou_threshold must be finite in (0, 1], got {iou_threshold!r}.")
        eval_cfg = DetectionEvaluationConfig(
            preset="custom",
            matching_policy=eval_cfg.matching_policy,
            ap_mode=eval_cfg.ap_mode,
            iou_thresholds=eval_cfg.iou_thresholds,
            mean_iou_threshold=t_val,
            max_detections_per_image_per_class=eval_cfg.max_detections_per_image_per_class,
            allow_difficult=eval_cfg.allow_difficult,
            allow_crowd=eval_cfg.allow_crowd,
            crowd_overlap_metric=eval_cfg.crowd_overlap_metric,
        )

    validated = _validate_detection_inputs(
        pred_boxes,
        pred_scores,
        pred_labels,
        gt_boxes,
        gt_labels,
        num_classes=num_classes,
        config=eval_cfg,
        gt_is_difficult=gt_is_difficult,
        gt_is_crowd=gt_is_crowd,
    )

    total_tp = 0
    sum_tp_iou = 0.0
    target_thresh = eval_cfg.mean_iou_threshold
    for cls_id in range(num_classes):
        matched = _match_class_predictions(
            validated,
            class_id=cls_id,
            iou_threshold=target_thresh,
            config=eval_cfg,
        )
        for is_tp, iou_val in zip(matched.tp_flags, matched.matched_ious, strict=True):
            if is_tp:
                total_tp += 1
                sum_tp_iou += iou_val

    return MeanIoUResult(
        value=(sum_tp_iou / float(total_tp) if total_tp > 0 else 0.0),
        num_matched_tp=total_tp,
        iou_threshold=target_thresh,
        config=eval_cfg,
    )


def compute_detection_metrics(
    pred_boxes: Sequence[torch.Tensor],
    pred_scores: Sequence[torch.Tensor],
    pred_labels: Sequence[torch.Tensor],
    gt_boxes: Sequence[torch.Tensor],
    gt_labels: Sequence[torch.Tensor],
    *,
    num_classes: int,
    config: DetectionEvaluationConfig | None = None,
    gt_is_difficult: Sequence[torch.Tensor | None] | None = None,
    gt_is_crowd: Sequence[torch.Tensor | None] | None = None,
) -> DetectionMetrics:
    """Compute detection AP/mAP and true-positive Mean IoU using shared matching logic."""
    eval_cfg = DetectionEvaluationConfig.voc() if config is None else config
    validated = _validate_detection_inputs(
        pred_boxes,
        pred_scores,
        pred_labels,
        gt_boxes,
        gt_labels,
        num_classes=num_classes,
        config=eval_cfg,
        gt_is_difficult=gt_is_difficult,
        gt_is_crowd=gt_is_crowd,
    )

    thresholds_needed = set(eval_cfg.iou_thresholds)
    thresholds_needed.add(eval_cfg.mean_iou_threshold)

    matches_by_thresh_and_cls: dict[float, dict[int, _MatchedClassResult]] = {}
    for thresh in sorted(thresholds_needed):
        per_cls: dict[int, _MatchedClassResult] = {}
        for cls_id in range(num_classes):
            per_cls[cls_id] = _match_class_predictions(
                validated,
                class_id=cls_id,
                iou_threshold=thresh,
                config=eval_cfg,
            )
        matches_by_thresh_and_cls[thresh] = per_cls

    map_by_threshold: dict[float, float] = {}
    per_class_ap_by_threshold: dict[float, dict[int, float | None]] = {}
    for thresh in eval_cfg.iou_thresholds:
        ap_per_cls: dict[int, float | None] = {}
        valid_aps: list[float] = []
        for cls_id in range(num_classes):
            ap_val = _compute_ap_from_match(
                matches_by_thresh_and_cls[thresh][cls_id],
                eval_cfg.ap_mode,
            )
            ap_per_cls[cls_id] = ap_val
            if ap_val is not None:
                valid_aps.append(ap_val)
        per_class_ap_by_threshold[thresh] = ap_per_cls
        map_by_threshold[thresh] = (
            sum(valid_aps) / float(len(valid_aps)) if valid_aps else 0.0
        )

    per_class_ap: dict[int, float | None] = {}
    for cls_id in range(num_classes):
        cls_vals = [
            per_class_ap_by_threshold[thresh][cls_id]
            for thresh in eval_cfg.iou_thresholds
            if per_class_ap_by_threshold[thresh][cls_id] is not None
        ]
        if cls_vals:
            typed_vals = [v for v in cls_vals if v is not None]
            per_class_ap[cls_id] = sum(typed_vals) / float(len(typed_vals))
        else:
            per_class_ap[cls_id] = None

    overall_map = (
        sum(map_by_threshold.values()) / float(len(eval_cfg.iou_thresholds))
        if eval_cfg.iou_thresholds
        else 0.0
    )
    map_50 = map_by_threshold.get(0.5)

    # Reuse the exact single match pass at mean_iou_threshold for Mean IoU & PR metrics.
    miou_matches = matches_by_thresh_and_cls[eval_cfg.mean_iou_threshold]
    total_tp = 0
    sum_tp_iou = 0.0
    per_cls_p: dict[int, float] = {}
    per_cls_r: dict[int, float] = {}
    per_cls_f1: dict[int, float] = {}
    per_cls_sup: dict[int, int] = {}

    for cls_id in range(num_classes):
        res = miou_matches[cls_id]
        cls_tp = 0
        cls_fp = 0
        for is_tp, is_fp, iou_val in zip(
            res.tp_flags, res.fp_flags, res.matched_ious, strict=True
        ):
            if is_tp:
                cls_tp += 1
                total_tp += 1
                sum_tp_iou += iou_val
            if is_fp:
                cls_fp += 1
        npos = res.num_ordinary_gt
        p = cls_tp / float(cls_tp + cls_fp) if (cls_tp + cls_fp) > 0 else 0.0
        r = cls_tp / float(npos) if npos > 0 else 0.0
        f1 = (2.0 * p * r) / (p + r) if (p + r) > 0.0 else 0.0
        per_cls_p[cls_id] = p
        per_cls_r[cls_id] = r
        per_cls_f1[cls_id] = f1
        per_cls_sup[cls_id] = npos

    mean_iou_val = sum_tp_iou / float(total_tp) if total_tp > 0 else 0.0

    return DetectionMetrics(
        config=eval_cfg,
        num_classes=num_classes,
        num_images=len(validated),
        map=overall_map,
        map_50=map_50,
        map_by_threshold=map_by_threshold,
        per_class_ap=per_class_ap,
        per_class_ap_by_threshold=per_class_ap_by_threshold,
        mean_iou=mean_iou_val,
        mean_iou_num_tp=total_tp,
        mean_iou_threshold=eval_cfg.mean_iou_threshold,
        per_class_precision_at_mean_iou_thresh=per_cls_p,
        per_class_recall_at_mean_iou_thresh=per_cls_r,
        per_class_f1_at_mean_iou_thresh=per_cls_f1,
        per_class_support=per_cls_sup,
    )


__all__ = [
    "APMode",
    "ClassificationMetrics",
    "CrowdMetric",
    "DetectionEvaluationConfig",
    "DetectionMetrics",
    "EvalPreset",
    "MatchingPolicy",
    "MeanIoUResult",
    "compute_classification_metrics",
    "compute_detection_metrics",
    "mean_iou",
]
