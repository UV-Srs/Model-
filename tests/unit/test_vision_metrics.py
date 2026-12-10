"""Unit and policy-contract tests for UVM Vision classification and detection metrics."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import pytest
import torch

from uvm.core import UVMConfigError, UVMDataValidationError, UVMNumericalError, UVMShapeError
from uvm.vision import (
    DetectionEvaluationConfig,
    compute_classification_metrics,
    compute_detection_metrics,
    mean_iou,
)


@pytest.mark.unit
def test_classification_metrics_confusion_averages_and_zero_support(device: torch.device) -> None:
    # 3 classes; class 2 has 0 ground-truth samples and 0 predictions (zero-support test)
    targets = torch.tensor([0, 0, 1, 1, 1], dtype=torch.int64, device=device)
    preds = torch.tensor([0, 1, 1, 1, 0], dtype=torch.int64, device=device)

    res = compute_classification_metrics(preds, targets, num_classes=3)
    # Confusion matrix [true, pred]: row0=[1,1,0], row1=[1,2,0], row2=[0,0,0]
    assert res.confusion_matrix == ((1, 1, 0), (1, 2, 0), (0, 0, 0))
    assert res.per_class_support == (2, 3, 0)
    assert math.isclose(res.accuracy, 3.0 / 5.0)
    # Class 0: TP=1, FP=1, FN=1 -> P=0.5, R=0.5, F1=0.5
    # Class 1: TP=2, FP=1, FN=1 -> P=2/3, R=2/3, F1=2/3
    # Class 2: TP=0, FP=0, FN=0 -> P=0, R=0, F1=0
    assert math.isclose(res.per_class_precision[0], 0.5)
    assert math.isclose(res.per_class_precision[1], 2.0 / 3.0)
    assert res.per_class_precision[2] == 0.0
    assert math.isclose(res.macro_f1, (0.5 + 2.0 / 3.0 + 0.0) / 3.0)
    assert math.isclose(res.micro_f1, 3.0 / 5.0)
    assert math.isclose(res.weighted_f1, (2 * 0.5 + 3 * (2.0 / 3.0)) / 5.0)

    # Equivalent 2D float logits input
    logits = torch.full((5, 3), -10.0, device=device)
    for row_idx, cls_id in enumerate(preds.tolist()):
        logits[row_idx, cls_id] = 5.0
    assert compute_classification_metrics(logits, targets, num_classes=3) == res

    # Empty sample set
    empty_res = compute_classification_metrics(
        torch.empty((0,), dtype=torch.int64, device=device),
        torch.empty((0,), dtype=torch.int64, device=device),
        num_classes=3,
    )
    assert empty_res.num_samples == 0 and empty_res.accuracy == 0.0

    # Validation checks
    with pytest.raises(UVMShapeError):
        compute_classification_metrics(
            torch.tensor([0.0], device=device),
            torch.tensor([0], device=device),
            num_classes=2,
        )
    with pytest.raises(UVMConfigError):
        compute_classification_metrics(
            torch.tensor([True], device=device),
            torch.tensor([0], device=device),
            num_classes=2,
        )
    with pytest.raises(UVMDataValidationError):
        compute_classification_metrics(
            preds, torch.tensor([0, 0, 1, 1, 3], device=device), num_classes=3
        )
    with pytest.raises(UVMNumericalError):
        bad_logits = logits.clone()
        bad_logits[0, 0] = float("nan")
        compute_classification_metrics(bad_logits, targets, num_classes=3)


@pytest.mark.unit
def test_voc_compat_exact_threshold_and_duplicate_no_fallback(device: torch.device) -> None:
    cfg = DetectionEvaluationConfig.voc(ap_mode="voc_all_point")

    # Exact IoU == 0.50: GT=[0,0,3,2] (area 6), Pred=[1,0,4,2] -> inter=4, union=8 -> IoU=0.5
    # Strict IoU > 0.50: GT=[0,0,3,2], Pred=[0.9,0,3.9,2] -> inter=4.2, union=7.8 -> IoU=0.5385
    gt_b = [torch.tensor([[0.0, 0.0, 3.0, 2.0]], device=device)]
    gt_l = [torch.tensor([0], dtype=torch.int64, device=device)]

    # Exact equality IoU == 0.5 MUST fail (FP) under VOC strict '>'
    eq_res = compute_detection_metrics(
        [torch.tensor([[1.0, 0.0, 4.0, 2.0]], device=device)],
        [torch.tensor([0.9], device=device)],
        [torch.tensor([0], dtype=torch.int64, device=device)],
        gt_b,
        gt_l,
        num_classes=1,
        config=cfg,
    )
    assert math.isclose(eq_res.map, 0.0) and eq_res.mean_iou_num_tp == 0

    # Strictly above IoU > 0.5 -> TP
    gt_strict_res = compute_detection_metrics(
        [torch.tensor([[0.9, 0.0, 3.9, 2.0]], device=device)],
        [torch.tensor([0.9], device=device)],
        [torch.tensor([0], dtype=torch.int64, device=device)],
        gt_b,
        gt_l,
        num_classes=1,
        config=cfg,
    )
    assert math.isclose(gt_strict_res.map, 1.0) and gt_strict_res.mean_iou_num_tp == 1

    # Below threshold IoU < 0.5 -> FP
    lt_res = compute_detection_metrics(
        [torch.tensor([[1.1, 0.0, 4.1, 2.0]], device=device)],
        [torch.tensor([0.9], device=device)],
        [torch.tensor([0], dtype=torch.int64, device=device)],
        gt_b,
        gt_l,
        num_classes=1,
        config=cfg,
    )
    assert math.isclose(lt_res.map, 0.0) and lt_res.mean_iou_num_tp == 0

    # Duplicate detection against matched GT0 MUST become FP even if GT1 is unmatched!
    # GT0=[0,0,10,10] (area 100), GT1=[3,0,13,10] (area 100).
    # Pred0=[0,0,10,10] (score 0.95) matches GT0 (IoU=1.0).
    # Pred1=[0.5,0,10.5,10] (score 0.85): IoU(GT0)=95/105=0.9048, IoU(GT1)=75/125=0.60 > 0.5!
    # Highest IoU for Pred1 is matched GT0 -> FP (GT1 stays unmatched, so recall=0.5, AP=0.5).
    dup_res = compute_detection_metrics(
        [torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.5, 0.0, 10.5, 10.0]], device=device)],
        [torch.tensor([0.95, 0.85], device=device)],
        [torch.tensor([0, 0], dtype=torch.int64, device=device)],
        [torch.tensor([[0.0, 0.0, 10.0, 10.0], [3.0, 0.0, 13.0, 10.0]], device=device)],
        [torch.tensor([0, 0], dtype=torch.int64, device=device)],
        num_classes=1,
        config=cfg,
    )
    assert math.isclose(dup_res.map, 0.5)
    assert dup_res.per_class_recall_at_mean_iou_thresh[0] == 0.5
    assert dup_res.per_class_precision_at_mean_iou_thresh[0] == 0.5


@pytest.mark.unit
def test_voc_compat_difficult_handling_and_tie_break_vs_uvm_deterministic(
    device: torch.device,
) -> None:
    # GT0 (difficult) = [0,0,10,10], GT1 (ordinary) = [0,0,10,10] -> equal IoU=1.0.
    # Under voc_compat, lowest gt_index wins:
    # - [difficult, ordinary] -> Pred hits difficult (ignored), ordinary GT1 unmatched -> AP=0
    # - [ordinary, difficult] -> Pred hits ordinary (TP) -> AP=1.0
    pred_b = [torch.tensor([[0.0, 0.0, 10.0, 10.0]], device=device)]
    pred_s = [torch.tensor([0.9], device=device)]
    pred_l = [torch.tensor([0], dtype=torch.int64, device=device)]
    boxes_pair = [torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]], device=device)]
    labels_pair = [torch.tensor([0, 0], dtype=torch.int64, device=device)]

    diff_first = [torch.tensor([True, False], dtype=torch.bool, device=device)]
    ord_first = [torch.tensor([False, True], dtype=torch.bool, device=device)]

    voc_cfg = DetectionEvaluationConfig.voc()
    voc_diff_first = compute_detection_metrics(
        pred_b,
        pred_s,
        pred_l,
        boxes_pair,
        labels_pair,
        num_classes=1,
        config=voc_cfg,
        gt_is_difficult=diff_first,
    )
    voc_ord_first = compute_detection_metrics(
        pred_b,
        pred_s,
        pred_l,
        boxes_pair,
        labels_pair,
        num_classes=1,
        config=voc_cfg,
        gt_is_difficult=ord_first,
    )
    assert math.isclose(voc_diff_first.map, 0.0)
    assert math.isclose(voc_ord_first.map, 1.0)

    # Under uvm_deterministic, ordinary always wins equal-IoU ties regardless of annotation order
    uvm_cfg = DetectionEvaluationConfig(
        preset="custom",
        matching_policy="uvm_deterministic",
        ap_mode="voc_all_point",
        iou_thresholds=(0.5,),
        mean_iou_threshold=0.5,
        max_detections_per_image_per_class=None,
        allow_difficult=True,
        allow_crowd=True,
        crowd_overlap_metric="ioa",
    )
    uvm_diff_first = compute_detection_metrics(
        pred_b,
        pred_s,
        pred_l,
        boxes_pair,
        labels_pair,
        num_classes=1,
        config=uvm_cfg,
        gt_is_difficult=diff_first,
    )
    uvm_ord_first = compute_detection_metrics(
        pred_b,
        pred_s,
        pred_l,
        boxes_pair,
        labels_pair,
        num_classes=1,
        config=uvm_cfg,
        gt_is_difficult=ord_first,
    )
    assert math.isclose(uvm_diff_first.map, 1.0) and math.isclose(uvm_ord_first.map, 1.0)

    # Multiple detections overlapping one difficult GT are all non-consumingly ignored (AP=None)
    multi_diff = compute_detection_metrics(
        [torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.2, 0.2, 9.8, 9.8]], device=device)],
        [torch.tensor([0.9, 0.8], device=device)],
        [torch.tensor([0, 0], dtype=torch.int64, device=device)],
        [torch.tensor([[0.0, 0.0, 10.0, 10.0]], device=device)],
        [torch.tensor([0], dtype=torch.int64, device=device)],
        num_classes=1,
        config=voc_cfg,
        gt_is_difficult=[torch.tensor([True], dtype=torch.bool, device=device)],
    )
    assert multi_diff.per_class_ap[0] is None and multi_diff.mean_iou_num_tp == 0

    # Higher-IoU difficult GT beats lower-IoU ordinary GT under VOC max-IoU selection:
    # GT0(diff)=[0,0,10,10], GT1(ord)=[3,0,13,10], Pred=[0.5,0,10.5,10] -> ignored!
    diff_beats_ord = compute_detection_metrics(
        [torch.tensor([[0.5, 0.0, 10.5, 10.0]], device=device)],
        [torch.tensor([0.9], device=device)],
        [torch.tensor([0], dtype=torch.int64, device=device)],
        [torch.tensor([[0.0, 0.0, 10.0, 10.0], [3.0, 0.0, 13.0, 10.0]], device=device)],
        [torch.tensor([0, 0], dtype=torch.int64, device=device)],
        num_classes=1,
        config=voc_cfg,
        gt_is_difficult=[torch.tensor([True, False], dtype=torch.bool, device=device)],
    )
    assert math.isclose(diff_beats_ord.map, 0.0)
    assert diff_beats_ord.per_class_precision_at_mean_iou_thresh[0] == 0.0

    # voc_2007_11_point vs voc_all_point hand check: 1 TP + 1 FP (npos=2) -> 11pt=6/11, all=0.5
    tp_fp_boxes = [torch.tensor([[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]], device=device)]
    tp_fp_scores = [torch.tensor([0.9, 0.8], device=device)]
    tp_fp_labels = [torch.tensor([0, 0], dtype=torch.int64, device=device)]
    two_gts = [torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]], device=device)]
    two_gt_labels = [torch.tensor([0, 0], dtype=torch.int64, device=device)]
    ap_11 = compute_detection_metrics(
        tp_fp_boxes,
        tp_fp_scores,
        tp_fp_labels,
        two_gts,
        two_gt_labels,
        num_classes=1,
        config=DetectionEvaluationConfig.voc(ap_mode="voc_2007_11_point"),
    )
    ap_all = compute_detection_metrics(
        tp_fp_boxes,
        tp_fp_scores,
        tp_fp_labels,
        two_gts,
        two_gt_labels,
        num_classes=1,
        config=DetectionEvaluationConfig.voc(ap_mode="voc_all_point"),
    )
    assert math.isclose(ap_11.map, 6.0 / 11.0, rel_tol=1e-7)
    assert math.isclose(ap_all.map, 0.5, rel_tol=1e-7)

    # voc_compat forbids is_crowd annotations
    with pytest.raises(UVMConfigError):
        compute_detection_metrics(
            pred_b, pred_s, pred_l, pred_b, pred_l, num_classes=1, config=voc_cfg,
            gt_is_crowd=[torch.tensor([True], dtype=torch.bool, device=device)],
        )


@pytest.mark.unit
def test_coco_style_cap_crowd_ioa_shared_mean_iou_and_immutable_config(
    device: torch.device,
) -> None:
    coco_cfg = DetectionEvaluationConfig.coco_style(iou_thresholds=(0.5,))
    assert coco_cfg.max_detections_per_image_per_class == 100
    assert coco_cfg.ap_mode == "coco_101_point"

    # Regression: 105 predictions in (img=0, cls=0) vs 101 GTs.
    # Ranks 0..99 miss (disjoint), ranks 100..104 cleanly match GTs! Because cap=100 runs BEFORE
    # dataset sorting/matching, predictions ranked 100..104 cannot become TPs -> TP == 0!
    miss_boxes = torch.tensor([[1000.0, 1000.0, 1010.0, 1010.0]], device=device).repeat(100, 1)
    hit_boxes = torch.stack(
        [
            torch.tensor([float(i * 20), 0.0, float(i * 20 + 10), 10.0], device=device)
            for i in range(5)
        ]
    )
    all_preds = torch.cat([miss_boxes, hit_boxes], dim=0)
    all_scores = torch.linspace(0.99, 0.01, steps=105, device=device)
    all_labels = torch.zeros((105,), dtype=torch.int64, device=device)
    gt_boxes = torch.stack(
        [
            torch.tensor([float(i * 20), 0.0, float(i * 20 + 10), 10.0], device=device)
            for i in range(101)
        ]
    )
    gt_labels = torch.zeros((101,), dtype=torch.int64, device=device)

    capped_res = compute_detection_metrics(
        [all_preds], [all_scores], [all_labels], [gt_boxes], [gt_labels],
        num_classes=1, config=coco_cfg,
    )
    assert capped_res.config == coco_cfg
    assert capped_res.mean_iou_num_tp == 0 and capped_res.map == 0.0

    # Crowd IoA check: two small boxes inside one crowd box -> ignored (IoA=1.0)
    crowd_gt = [torch.tensor([[0.0, 0.0, 100.0, 100.0]], device=device)]
    crowd_flags = [torch.tensor([True], dtype=torch.bool, device=device)]
    crowd_preds = [torch.tensor([[5.0, 5.0, 15.0, 15.0], [50.0, 50.0, 60.0, 60.0]], device=device)]
    crowd_res = compute_detection_metrics(
        crowd_preds,
        [torch.tensor([0.9, 0.8], device=device)],
        [torch.tensor([0, 0], dtype=torch.int64, device=device)],
        crowd_gt,
        [torch.tensor([0], dtype=torch.int64, device=device)],
        num_classes=1,
        config=coco_cfg,
        gt_is_crowd=crowd_flags,
    )
    assert crowd_res.per_class_ap[0] is None and crowd_res.mean_iou_num_tp == 0

    # Shared mean_iou consistency & global TP aggregation vs per-class macro difference
    # Class 0: 1 TP (IoU=1.0) + 1 FP; Class 1: 2 TPs (IoU=0.6) -> global mean_iou = 2.2/3
    p_boxes = [
        torch.tensor(
            [
                [0.0, 0.0, 10.0, 10.0],     # cls 0 TP IoU=1.0
                [90.0, 90.0, 95.0, 95.0],   # cls 0 FP (excluded)
                [20.0, 0.0, 30.0, 10.0],    # cls 1 TP IoU=0.6 vs [22.5,0,32.5,10]
                [40.0, 0.0, 50.0, 10.0],    # cls 1 TP IoU=0.6 vs [42.5,0,52.5,10]
            ],
            device=device,
        )
    ]
    g_boxes = [
        torch.tensor(
            [[0.0, 0.0, 10.0, 10.0], [22.5, 0.0, 32.5, 10.0], [42.5, 0.0, 52.5, 10.0]],
            device=device,
        )
    ]
    det_res = compute_detection_metrics(
        p_boxes,
        [torch.tensor([0.9, 0.8, 0.9, 0.85], device=device)],
        [torch.tensor([0, 0, 1, 1], dtype=torch.int64, device=device)],
        g_boxes,
        [torch.tensor([0, 1, 1], dtype=torch.int64, device=device)],
        num_classes=2,
        config=coco_cfg,
    )
    miou_res = mean_iou(
        p_boxes,
        [torch.tensor([0.9, 0.8, 0.9, 0.85], device=device)],
        [torch.tensor([0, 0, 1, 1], dtype=torch.int64, device=device)],
        g_boxes,
        [torch.tensor([0, 1, 1], dtype=torch.int64, device=device)],
        num_classes=2,
        config=coco_cfg,
    )
    expected_miou = (1.0 + 0.6 + 0.6) / 3.0
    assert det_res.mean_iou_num_tp == miou_res.num_matched_tp == 3
    assert math.isclose(det_res.mean_iou, expected_miou, rel_tol=1e-6)
    assert math.isclose(miou_res.value, expected_miou, rel_tol=1e-6)
    assert miou_res.config == coco_cfg

    # Immutable config enforcement
    with pytest.raises(FrozenInstanceError):
        coco_cfg.mean_iou_threshold = 0.75  # type: ignore[misc]
    with pytest.raises(UVMConfigError):
        DetectionEvaluationConfig(
            preset="custom",
            matching_policy="voc_compat",
            ap_mode="voc_all_point",
            iou_thresholds=(0.5,),
            mean_iou_threshold=0.5,
            max_detections_per_image_per_class=None,
            allow_difficult=True,
            allow_crowd=True,
            crowd_overlap_metric="ioa",
        )
    with pytest.raises(UVMShapeError):
        mean_iou([], [torch.empty((0,))], [], [], [], num_classes=1)
