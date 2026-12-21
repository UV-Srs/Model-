"""Pure, framework-independent segmentation, regression, and counting metrics for UVM Vision."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from uvm.core.device import ensure_same_device
from uvm.core.exceptions import UVMConfigError, UVMDataValidationError, UVMShapeError
from uvm.core.schema import validate_positive_int
from uvm.core.validation import assert_finite


@dataclass(frozen=True)
class SegmentationMetrics:
    """Confusion-matrix-derived semantic segmentation metrics."""

    pixel_accuracy: float
    seg_mean_iou: float
    mean_dice: float
    per_class_iou: dict[int, float | None]
    per_class_dice: dict[int, float | None]
    confusion_matrix: torch.Tensor
    valid_pixel_count: int


def compute_segmentation_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    *,
    num_classes: int,
    ignore_index: int = 255,
) -> SegmentationMetrics:
    """Compute confusion matrix, pixel accuracy, ``seg_mean_iou``, and ``mean_dice``."""
    k = validate_positive_int(num_classes, "num_classes")
    if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
        raise UVMConfigError(f"ignore_index must be an int, got {ignore_index!r}.")
    if 0 <= ignore_index < k:
        raise UVMConfigError(
            f"ignore_index={ignore_index} cannot overlap valid class range [0, {k})."
        )
    if not isinstance(preds, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise UVMConfigError("compute_segmentation_metrics() expects torch.Tensor inputs.")
    if targets.is_floating_point() or targets.dtype == torch.bool:
        raise UVMConfigError(f"targets must be integer dtype, got {targets.dtype}.")
    if targets.ndim != 3:
        raise UVMShapeError(f"targets must be 3D (N, H, W), got {tuple(targets.shape)}.")
    ensure_same_device(preds, targets)

    if preds.ndim == 4:
        if not preds.is_floating_point():
            raise UVMConfigError(f"4D preds logits must be floating-point, got {preds.dtype}.")
        if preds.shape[1] != k or (preds.shape[0], preds.shape[2], preds.shape[3]) != tuple(
            targets.shape
        ):
            raise UVMShapeError(
                f"4D preds shape {tuple(preds.shape)} incompatible with targets "
                f"{tuple(targets.shape)} and num_classes={k}."
            )
        assert_finite(preds, name="segmentation_preds")
        pred_ids = preds.argmax(dim=1).to(dtype=torch.int64)
    elif preds.ndim == 3:
        if preds.is_floating_point() or preds.dtype == torch.bool:
            raise UVMConfigError(f"3D preds class IDs must be integer dtype, got {preds.dtype}.")
        if tuple(preds.shape) != tuple(targets.shape):
            raise UVMShapeError(
                f"3D preds shape {tuple(preds.shape)} mismatches targets {tuple(targets.shape)}."
            )
        pred_ids = preds.to(dtype=torch.int64)
    else:
        raise UVMShapeError(
            f"preds must be 3D (N, H, W) or 4D (N, K, H, W), got {tuple(preds.shape)}."
        )

    valid_mask = targets != ignore_index
    valid_count = int(valid_mask.sum().item())
    if valid_count == 0:
        raise UVMDataValidationError(
            "compute_segmentation_metrics() cannot evaluate all-ignored ground truth."
        )

    t_valid = targets[valid_mask].to(dtype=torch.int64)
    p_valid = pred_ids[valid_mask].to(dtype=torch.int64)
    min_t = int(t_valid.min().item())
    max_t = int(t_valid.max().item())
    if min_t < 0 or max_t >= k:
        raise UVMDataValidationError(
            f"targets contain class index outside [0, {k}) (observed [{min_t}, {max_t}])."
        )
    min_p = int(p_valid.min().item())
    max_p = int(p_valid.max().item())
    if min_p < 0 or max_p >= k:
        raise UVMDataValidationError(
            f"preds contain class index outside [0, {k}) (observed [{min_p}, {max_p}])."
        )

    flat_idx = t_valid * k + p_valid
    cm = torch.bincount(flat_idx, minlength=k * k).reshape(k, k).to(dtype=torch.int64)

    diag = torch.diagonal(cm)
    row_sum = cm.sum(dim=1)
    col_sum = cm.sum(dim=0)
    union = row_sum + col_sum - diag
    dice_denom = row_sum + col_sum

    per_class_iou: dict[int, float | None] = {}
    per_class_dice: dict[int, float | None] = {}
    iou_vals: list[float] = []
    dice_vals: list[float] = []

    for c in range(k):
        u_c = int(union[c].item())
        d_c = int(dice_denom[c].item())
        tp_c = int(diag[c].item())
        if u_c == 0:
            per_class_iou[c] = None
        else:
            iou_c = float(tp_c) / float(u_c)
            per_class_iou[c] = iou_c
            iou_vals.append(iou_c)

        if d_c == 0:
            per_class_dice[c] = None
        else:
            dice_c = (2.0 * float(tp_c)) / float(d_c)
            per_class_dice[c] = dice_c
            dice_vals.append(dice_c)

    pixel_acc = float(diag.sum().item()) / float(valid_count)
    mean_iou_val = sum(iou_vals) / float(len(iou_vals)) if iou_vals else 0.0
    mean_dice_val = sum(dice_vals) / float(len(dice_vals)) if dice_vals else 0.0

    return SegmentationMetrics(
        pixel_accuracy=pixel_acc,
        seg_mean_iou=mean_iou_val,
        mean_dice=mean_dice_val,
        per_class_iou=per_class_iou,
        per_class_dice=per_class_dice,
        confusion_matrix=cm,
        valid_pixel_count=valid_count,
    )


@dataclass(frozen=True)
class RegressionMetrics:
    """Per-target and aggregate continuous regression metrics."""

    mae: float
    mse: float
    rmse: float
    r2: float
    r2_defined: bool
    per_target_mae: tuple[float | None, ...]
    per_target_mse: tuple[float | None, ...]
    per_target_rmse: tuple[float | None, ...]
    per_target_r2: tuple[float | None, ...]
    valid_counts: tuple[int, ...]


def compute_regression_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
) -> RegressionMetrics:
    """Compute per-target and aggregate MAE, MSE, RMSE, and guarded R^2."""
    if not isinstance(preds, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise UVMConfigError("compute_regression_metrics() expects torch.Tensor inputs.")
    if not preds.is_floating_point() or not targets.is_floating_point():
        raise UVMConfigError("compute_regression_metrics() requires floating-point tensors.")
    if preds.ndim != 2 or targets.ndim != 2 or preds.shape != targets.shape:
        raise UVMShapeError(
            f"preds and targets must have matching 2D shape (N, D), got "
            f"{tuple(preds.shape)} and {tuple(targets.shape)}."
        )
    if preds.shape[0] == 0 or preds.shape[1] == 0:
        raise UVMShapeError(
            f"compute_regression_metrics() requires non-empty (N, D), got {tuple(preds.shape)}."
        )
    ensure_same_device(preds, targets)

    n_samples, target_dim = preds.shape
    if mask is not None:
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
            raise UVMConfigError("mask must be a bool torch.Tensor or None.")
        ensure_same_device(preds, mask)
        if mask.shape != preds.shape:
            raise UVMShapeError(
                f"mask shape {tuple(mask.shape)} must match preds {tuple(preds.shape)}."
            )
        mask_b = mask
    else:
        mask_b = torch.ones_like(preds, dtype=torch.bool)

    total_valid = int(mask_b.sum().item())
    if total_valid == 0:
        raise UVMDataValidationError(
            "compute_regression_metrics() requires at least one valid (unmasked) target."
        )

    assert_finite(preds[mask_b], name="regression_preds")
    assert_finite(targets[mask_b], name="regression_targets")

    p64 = preds.to(dtype=torch.float64)
    t64 = targets.to(dtype=torch.float64)

    pt_mae: list[float | None] = []
    pt_mse: list[float | None] = []
    pt_rmse: list[float | None] = []
    pt_r2: list[float | None] = []
    counts: list[int] = []

    defined_mae: list[float] = []
    defined_mse: list[float] = []
    defined_rmse: list[float] = []
    defined_r2: list[float] = []

    for d in range(target_dim):
        col_mask = mask_b[:, d]
        cnt = int(col_mask.sum().item())
        counts.append(cnt)
        if cnt == 0:
            pt_mae.append(None)
            pt_mse.append(None)
            pt_rmse.append(None)
            pt_r2.append(None)
            continue

        p_d = p64[col_mask, d]
        t_d = t64[col_mask, d]
        err = p_d - t_d
        mae_d = float(torch.abs(err).mean().item())
        mse_d = float((err * err).mean().item())
        rmse_d = math.sqrt(mse_d)
        pt_mae.append(mae_d)
        pt_mse.append(mse_d)
        pt_rmse.append(rmse_d)
        defined_mae.append(mae_d)
        defined_mse.append(mse_d)
        defined_rmse.append(rmse_d)

        if cnt < 2:
            pt_r2.append(None)
        else:
            t_mean = t_d.mean()
            ss_tot = float(((t_d - t_mean) ** 2).sum().item())
            if ss_tot <= 1e-12:
                pt_r2.append(None)
            else:
                ss_res = float((err * err).sum().item())
                r2_d = 1.0 - (ss_res / ss_tot)
                pt_r2.append(r2_d)
                defined_r2.append(r2_d)

    agg_mae = sum(defined_mae) / float(len(defined_mae))
    agg_mse = sum(defined_mse) / float(len(defined_mse))
    agg_rmse = sum(defined_rmse) / float(len(defined_rmse))
    r2_ok = len(defined_r2) > 0
    agg_r2 = sum(defined_r2) / float(len(defined_r2)) if r2_ok else 0.0

    return RegressionMetrics(
        mae=agg_mae,
        mse=agg_mse,
        rmse=agg_rmse,
        r2=agg_r2,
        r2_defined=r2_ok,
        per_target_mae=tuple(pt_mae),
        per_target_mse=tuple(pt_mse),
        per_target_rmse=tuple(pt_rmse),
        per_target_r2=tuple(pt_r2),
        valid_counts=tuple(counts),
    )


@dataclass(frozen=True)
class CountingMetrics:
    """Scalar object-counting evaluation metrics."""

    count_mae: float
    count_rmse: float
    mean_count_error: float
    zero_scene_mae: float | None
    non_zero_mape: float | None
    num_samples: int
    num_zero_scenes: int


def compute_counting_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
) -> CountingMetrics:
    """Compute counting MAE, RMSE, signed mean error, zero-scene MAE, and non-zero MAPE."""
    if not isinstance(preds, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise UVMConfigError("compute_counting_metrics() expects torch.Tensor inputs.")
    if not preds.is_floating_point():
        raise UVMConfigError(f"preds must be floating-point, got {preds.dtype}.")
    if targets.dtype == torch.bool:
        raise UVMConfigError("targets cannot be bool dtype.")
    ensure_same_device(preds, targets)

    p_flat = preds.squeeze(-1) if preds.ndim == 2 and preds.shape[1] == 1 else preds
    t_flat = targets.squeeze(-1) if targets.ndim == 2 and targets.shape[1] == 1 else targets
    if p_flat.ndim != 1 or t_flat.ndim != 1 or p_flat.shape != t_flat.shape or p_flat.numel() == 0:
        raise UVMShapeError(
            f"preds and targets must be non-empty (N,) or (N, 1), got "
            f"{tuple(preds.shape)} and {tuple(targets.shape)}."
        )

    p64 = assert_finite(p_flat.to(dtype=torch.float64), name="counting_preds")
    t64 = assert_finite(t_flat.to(dtype=torch.float64), name="counting_targets")
    if bool((t64 < 0.0).any().item()):
        raise UVMDataValidationError("Counting targets must be >= 0.")

    err = p64 - t64
    abs_err = torch.abs(err)
    mae = float(abs_err.mean().item())
    rmse = math.sqrt(float((err * err).mean().item()))
    mce = float(err.mean().item())

    zero_mask = t64 == 0.0
    num_zero = int(zero_mask.sum().item())
    zero_mae = float(abs_err[zero_mask].mean().item()) if num_zero > 0 else None

    pos_mask = t64 > 0.0
    nz_mape = (
        float((abs_err[pos_mask] / t64[pos_mask]).mean().item())
        if bool(pos_mask.any().item())
        else None
    )

    return CountingMetrics(
        count_mae=mae,
        count_rmse=rmse,
        mean_count_error=mce,
        zero_scene_mae=zero_mae,
        non_zero_mape=nz_mape,
        num_samples=int(p64.numel()),
        num_zero_scenes=num_zero,
    )


__all__ = [
    "CountingMetrics",
    "RegressionMetrics",
    "SegmentationMetrics",
    "compute_counting_metrics",
    "compute_regression_metrics",
    "compute_segmentation_metrics",
]
