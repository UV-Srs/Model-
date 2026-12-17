"""Deterministic float64 geometric fitting (line, circle, ellipse, RANSAC) for UVM Geometry."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

import numpy as np
import torch

from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMShapeError,
)
from uvm.core.schema import validate_finite_float, validate_positive_int
from uvm.core.validation import assert_finite
from uvm.geometry.core import Circle2D, Contour2D, CoordinateFrame, Ellipse2D, Line2D

_EPS: float = 1e-12
_MAX_COND: float = 1e10
_NEAR_CIRCLE_REL_TOL: float = 1e-9


class FitStatus(StrEnum):
    """Explicit validity status for geometric fitting results."""

    VALID = "valid"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class FitResidualDiagnostics:
    """Descriptive residual and coverage diagnostics for a geometric fit."""

    residual_rms: float
    max_residual: float
    inlier_count: int
    total_count: int
    inlier_ratio: float
    angular_coverage_rad: float | None = None


@dataclass(frozen=True, slots=True)
class FitParameterCovariance:
    """Estimated parameter covariance matrix in ``float64`` (when statistically valid)."""

    covariance: tuple[tuple[float, ...], ...]
    parameter_names: tuple[str, ...]
    residual_variance: float
    degrees_of_freedom: int
    condition_number: float
    is_approximate: bool = False
    approximation_reason: str | None = None


@dataclass(frozen=True, slots=True)
class RANSACConfig:
    """Configuration for deterministic RANSAC fitting bound to an explicit ``CoordinateFrame``."""

    inlier_threshold: float
    frame: CoordinateFrame
    max_iterations: int = 200
    min_inliers: int | None = None
    confidence: float = 0.99
    seed: int = 0

    def __post_init__(self) -> None:
        thresh = validate_finite_float(
            self.inlier_threshold,
            "RANSACConfig.inlier_threshold",
            min_value=0.0,
            strictly_greater=True,
        )
        if not isinstance(self.frame, CoordinateFrame):
            raise UVMConfigError(
                f"RANSACConfig.frame must be CoordinateFrame, got {type(self.frame).__name__}."
            )
        max_it = validate_positive_int(self.max_iterations, "RANSACConfig.max_iterations")
        if self.min_inliers is not None:
            validate_positive_int(self.min_inliers, "RANSACConfig.min_inliers")
        conf = validate_finite_float(
            self.confidence, "RANSACConfig.confidence", min_value=0.0, strictly_greater=True
        )
        if conf >= 1.0:
            raise UVMConfigError(f"RANSACConfig.confidence must be in (0, 1), got {conf!r}.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise UVMConfigError(
                f"RANSACConfig.seed must be a non-negative int, got {self.seed!r}."
            )
        object.__setattr__(self, "inlier_threshold", thresh)
        object.__setattr__(self, "max_iterations", max_it)
        object.__setattr__(self, "confidence", conf)


@dataclass(frozen=True, slots=True)
class LineFitResult:
    """Result of 2D line fitting (covariance parameterized over ``(theta_rad, rho)``)."""

    status: FitStatus
    line: Line2D | None
    diagnostics: FitResidualDiagnostics | None
    covariance: FitParameterCovariance | None
    covariance_unavailable_reason: str | None = None
    failure_reason: str | None = None


@dataclass(frozen=True, slots=True)
class CircleFitResult:
    """Result of 2D circle fitting with optional covariance and angular coverage."""

    status: FitStatus
    circle: Circle2D | None
    diagnostics: FitResidualDiagnostics | None
    covariance: FitParameterCovariance | None
    covariance_unavailable_reason: str | None = None
    failure_reason: str | None = None


@dataclass(frozen=True, slots=True)
class EllipseFitResult:
    """Result of 2D ellipse fitting with canonical ``semi_major >= semi_minor > 0``."""

    status: FitStatus
    ellipse: Ellipse2D | None
    diagnostics: FitResidualDiagnostics | None
    covariance: FitParameterCovariance | None
    covariance_unavailable_reason: str | None = None
    failure_reason: str | None = None


def _extract_points_and_frame(
    points: torch.Tensor | Contour2D,
    frame: CoordinateFrame | None,
    *,
    context: str,
) -> tuple[torch.Tensor, CoordinateFrame]:
    if isinstance(points, Contour2D):
        if frame is not None:
            points.frame.require_compatible(frame, context=context)
        pts = points.points
        resolved_frame = points.frame
    elif isinstance(points, torch.Tensor):
        if frame is None:
            raise UVMConfigError(f"{context}: frame is required when passing a raw torch.Tensor.")
        if not isinstance(frame, CoordinateFrame):
            raise UVMConfigError(
                f"{context}: frame must be CoordinateFrame, got {type(frame).__name__}."
            )
        if points.ndim != 2 or points.shape[1] != 2:
            raise UVMShapeError(
                f"{context}: points must have shape (N, 2), got {tuple(points.shape)}."
            )
        if not points.is_floating_point():
            raise UVMDataValidationError(
                f"{context}: points must have floating dtype, got {points.dtype}."
            )
        assert_finite(points, name=context)
        pts = points
        resolved_frame = frame
    else:
        raise UVMConfigError(
            f"{context}: points must be torch.Tensor or Contour2D, got {type(points).__name__}."
        )
    return pts.detach().to(dtype=torch.float64, device="cpu"), resolved_frame


def _center_and_normalize(pts: torch.Tensor) -> tuple[torch.Tensor, float, float, float]:
    mean = pts.mean(dim=0)
    centered = pts - mean
    rms = float(torch.sqrt((centered * centered).sum(dim=1).mean()).item())
    return centered, float(mean[0].item()), float(mean[1].item()), rms


def _count_distinct_points(pts: torch.Tensor, scale: float) -> int:
    if pts.shape[0] <= 1:
        return int(pts.shape[0])
    tol = _EPS * max(scale, 1.0)
    arr = pts.numpy()
    kept: list[np.ndarray[Any, Any]] = [arr[0]]
    for row in arr[1:]:
        dists = np.hypot(
            np.array([k[0] - row[0] for k in kept]),
            np.array([k[1] - row[1] for k in kept]),
        )
        if float(dists.min()) > tol:
            kept.append(row)
    return len(kept)


def _compute_angular_coverage(pts: torch.Tensor, cx: float, cy: float) -> float:
    angles = torch.atan2(pts[:, 1] - cy, pts[:, 0] - cx)
    angles_mod = torch.remainder(angles, 2.0 * math.pi)
    sorted_ang, _ = torch.sort(angles_mod)
    if sorted_ang.shape[0] <= 1:
        return 0.0
    diffs = sorted_ang[1:] - sorted_ang[:-1]
    wrap_gap = (2.0 * math.pi) - sorted_ang[-1] + sorted_ang[0]
    max_gap = float(torch.max(diffs.max(), wrap_gap).item())
    return max(0.0, min(2.0 * math.pi, 2.0 * math.pi - max_gap))


def _estimate_covariance(
    jac: torch.Tensor,
    residuals: torch.Tensor,
    weights: torch.Tensor | None,
    param_names: tuple[str, ...],
    *,
    is_approximate: bool = False,
    approximation_reason: str | None = None,
) -> tuple[FitParameterCovariance | None, str | None]:
    n, p = int(jac.shape[0]), int(jac.shape[1])
    dof = n - p
    if dof < 1:
        return None, f"Insufficient degrees of freedom (n={n}, params={p})."
    if weights is None:
        jtj = jac.T @ jac
        rss = float((residuals * residuals).sum().item())
    else:
        w_jac = jac * weights.unsqueeze(1)
        jtj = jac.T @ w_jac
        rss = float((weights * residuals * residuals).sum().item())
    cond = float(torch.linalg.cond(jtj).item())
    if not math.isfinite(cond) or cond > _MAX_COND:
        return None, f"Ill-conditioned normal matrix (cond={cond:.2e})."
    sigma2 = rss / float(dof)
    cov = sigma2 * torch.linalg.inv(jtj)
    cov = 0.5 * (cov + cov.T)
    if not bool(torch.isfinite(cov).all().item()):
        return None, "Non-finite covariance matrix."
    cov_tuple = tuple(tuple(float(v) for v in row) for row in cov.tolist())
    return (
        FitParameterCovariance(
            covariance=cov_tuple,
            parameter_names=param_names,
            residual_variance=sigma2,
            degrees_of_freedom=dof,
            condition_number=cond,
            is_approximate=is_approximate,
            approximation_reason=approximation_reason,
        ),
        None,
    )


def fit_line_ols(
    points: torch.Tensor | Contour2D,
    frame: CoordinateFrame | None = None,
) -> LineFitResult:
    """Fit a 2D line via orthogonal total least squares in ``float64``.

    Covariance is parameterized in polar normal coordinates ``(theta_rad, rho)`` where
    ``x * cos(theta) + y * sin(theta) - rho = 0``, so ``theta_rad`` variance is in
    ``rad^2`` and ``rho`` variance is in squared ``frame`` units.
    """
    pts, resolved_frame = _extract_points_and_frame(points, frame, context="fit_line_ols")
    n = int(pts.shape[0])
    if n < 2:
        return LineFitResult(
            status=FitStatus.INVALID,
            line=None,
            diagnostics=None,
            covariance=None,
            covariance_unavailable_reason="Fit invalid.",
            failure_reason=f"Line fit requires at least 2 points, got {n}.",
        )
    centered, mx, my, rms = _center_and_normalize(pts)
    if rms <= _EPS or _count_distinct_points(pts, rms) < 2:
        return LineFitResult(
            status=FitStatus.INVALID,
            line=None,
            diagnostics=None,
            covariance=None,
            covariance_unavailable_reason="Fit invalid.",
            failure_reason="All points are coincident (zero spatial spread).",
        )
    _, s_vals, vh = torch.linalg.svd(centered / rms, full_matrices=False)
    if float(s_vals[0].item()) <= _EPS:
        return LineFitResult(
            status=FitStatus.INVALID,
            line=None,
            diagnostics=None,
            covariance=None,
            covariance_unavailable_reason="Fit invalid.",
            failure_reason="Singular point distribution for line fit.",
        )
    normal = vh[-1]
    a, b = float(normal[0].item()), float(normal[1].item())
    c = -(a * mx + b * my)
    line = Line2D(a=a, b=b, c=c, frame=resolved_frame)

    signed_res = line.a * pts[:, 0] + line.b * pts[:, 1] + line.c
    abs_res = signed_res.abs()
    res_rms = float(torch.sqrt((signed_res * signed_res).mean()).item())
    res_max = float(abs_res.max().item())
    diag = FitResidualDiagnostics(
        residual_rms=res_rms,
        max_residual=res_max,
        inlier_count=n,
        total_count=n,
        inlier_ratio=1.0,
    )

    # Polar normal Jacobian: dr/dtheta = -x*sin(theta) + y*cos(theta), dr/drho = -1.
    dr_dtheta = -pts[:, 0] * line.b + pts[:, 1] * line.a
    dr_drho = -torch.ones((n,), dtype=torch.float64)
    jac = torch.stack([dr_dtheta, dr_drho], dim=1)
    cov, cov_reason = _estimate_covariance(jac, signed_res, None, ("theta_rad", "rho"))
    return LineFitResult(
        status=FitStatus.VALID,
        line=line,
        diagnostics=diag,
        covariance=cov,
        covariance_unavailable_reason=cov_reason,
    )


def _adaptive_ransac_iters(
    inlier_count: int,
    total: int,
    subset_size: int,
    confidence: float,
    max_iters: int,
) -> int:
    if inlier_count <= 0:
        return max_iters
    w = float(inlier_count) / float(total)
    if w >= 1.0:
        return 1
    p_all_inliers = w ** subset_size
    if p_all_inliers <= 1e-15:
        return max_iters
    est = math.ceil(math.log(1.0 - confidence) / math.log(1.0 - p_all_inliers))
    return max(1, min(max_iters, est))


def fit_line_ransac(
    points: torch.Tensor | Contour2D,
    config: RANSACConfig,
    frame: CoordinateFrame | None = None,
) -> LineFitResult:
    """Deterministically fit a 2D line via RANSAC + OLS refit on consensus inliers."""
    if not isinstance(config, RANSACConfig):
        raise UVMConfigError(f"config must be RANSACConfig, got {type(config).__name__}.")
    resolved_arg_frame = (
        config.frame if (frame is None and isinstance(points, torch.Tensor)) else frame
    )
    pts, resolved_frame = _extract_points_and_frame(
        points, resolved_arg_frame, context="fit_line_ransac"
    )
    config.frame.require_compatible(resolved_frame, context="fit_line_ransac")

    n = int(pts.shape[0])
    min_req = 2 if config.min_inliers is None else max(2, config.min_inliers)
    if n < min_req:
        return LineFitResult(
            status=FitStatus.INVALID,
            line=None,
            diagnostics=None,
            covariance=None,
            covariance_unavailable_reason="Fit invalid.",
            failure_reason=f"Line RANSAC requires at least {min_req} points, got {n}.",
        )

    rng = np.random.Generator(np.random.PCG64(config.seed))
    best_inliers: torch.Tensor | None = None
    best_key: tuple[int, float, int] | None = None
    target_iters = config.max_iterations
    it = 0
    while it < target_iters:
        idx = rng.choice(n, size=2, replace=False)
        p0, p1 = pts[int(idx[0])], pts[int(idx[1])]
        dx = float((p1[0] - p0[0]).item())
        dy = float((p1[1] - p0[1]).item())
        seg_len = math.hypot(dx, dy)
        if seg_len <= _EPS:
            it += 1
            continue
        a, b = -dy / seg_len, dx / seg_len
        c = -(a * float(p0[0].item()) + b * float(p0[1].item()))
        dists = (a * pts[:, 0] + b * pts[:, 1] + c).abs()
        inlier_mask = dists <= config.inlier_threshold
        cnt = int(inlier_mask.sum().item())
        if cnt >= 2:
            inlier_rms = float(torch.sqrt((dists[inlier_mask] ** 2).mean()).item())
            key = (-cnt, inlier_rms, it)
            if best_key is None or key < best_key:
                best_key = key
                best_inliers = inlier_mask
                target_iters = min(
                    target_iters,
                    _adaptive_ransac_iters(cnt, n, 2, config.confidence, config.max_iterations),
                )
        it += 1

    if best_inliers is None or int(best_inliers.sum().item()) < min_req:
        return LineFitResult(
            status=FitStatus.INVALID,
            line=None,
            diagnostics=None,
            covariance=None,
            covariance_unavailable_reason="Fit invalid.",
            failure_reason="RANSAC failed to find a valid consensus line.",
        )

    refit = fit_line_ols(pts[best_inliers], frame=resolved_frame)
    if refit.status != FitStatus.VALID or refit.line is None:
        return refit

    all_dists = (refit.line.a * pts[:, 0] + refit.line.b * pts[:, 1] + refit.line.c).abs()
    final_inliers = all_dists <= config.inlier_threshold
    cnt = int(final_inliers.sum().item())
    if cnt < min_req:
        return LineFitResult(
            status=FitStatus.INVALID,
            line=None,
            diagnostics=None,
            covariance=None,
            covariance_unavailable_reason="Fit invalid.",
            failure_reason=f"Refitted consensus inliers ({cnt}) below min_inliers ({min_req}).",
        )
    inlier_dists = all_dists[final_inliers]
    diag = FitResidualDiagnostics(
        residual_rms=float(torch.sqrt((inlier_dists * inlier_dists).mean()).item()),
        max_residual=float(inlier_dists.max().item()),
        inlier_count=cnt,
        total_count=n,
        inlier_ratio=float(cnt) / float(n),
    )
    return LineFitResult(
        status=FitStatus.VALID,
        line=refit.line,
        diagnostics=diag,
        covariance=refit.covariance,
        covariance_unavailable_reason=refit.covariance_unavailable_reason,
    )


def _taubin_circle_core(pts: torch.Tensor) -> tuple[float, float, float] | str:
    n = int(pts.shape[0])
    if n < 3:
        return f"Circle fit requires at least 3 points, got {n}."
    centered, mx, my, rms = _center_and_normalize(pts)
    if rms <= _EPS or _count_distinct_points(pts, rms) < 3:
        return "Circle fit requires at least 3 distinct non-coincident points."
    u = centered[:, 0] / rms
    v = centered[:, 1] / rms
    z = u * u + v * v
    z_mean = float(z.mean().item())
    if z_mean <= _EPS:
        return "Degenerate zero-variance point distribution."

    x_mat = torch.stack([z - z_mean, u, v], dim=1)
    m_mat = (x_mat.T @ x_mat) / float(n)
    n_inv_sqrt = torch.diag(
        torch.tensor([1.0 / math.sqrt(4.0 * z_mean), 1.0, 1.0], dtype=torch.float64)
    )
    sym_mat = n_inv_sqrt @ m_mat @ n_inv_sqrt
    sym_mat = 0.5 * (sym_mat + sym_mat.T)
    _, eigvecs = torch.linalg.eigh(sym_mat)
    vec = n_inv_sqrt @ eigvecs[:, 0]
    a_coef, b_coef, c_coef = float(vec[0].item()), float(vec[1].item()), float(vec[2].item())
    if abs(a_coef) <= _EPS * max(abs(b_coef), abs(c_coef), 1.0):
        return "Points are collinear (infinite circle radius)."
    d_coef = -a_coef * z_mean
    uc = -b_coef / (2.0 * a_coef)
    vc = -c_coef / (2.0 * a_coef)
    r2_norm = uc * uc + vc * vc - d_coef / a_coef
    if not math.isfinite(r2_norm) or r2_norm <= _EPS * _EPS:
        return "Degenerate circle fit (non-positive squared radius)."
    r_norm = math.sqrt(r2_norm)
    cx = mx + rms * uc
    cy = my + rms * vc
    radius = rms * r_norm
    if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(radius) and radius > 0.0):
        return "Non-finite circle parameters."
    return (cx, cy, radius)


def _circle_diagnostics(
    pts: torch.Tensor,
    cx: float,
    cy: float,
    radius: float,
    *,
    inlier_mask: torch.Tensor | None = None,
) -> tuple[FitResidualDiagnostics, torch.Tensor]:
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    dists = torch.sqrt(dx * dx + dy * dy)
    res = dists - radius
    eval_pts = pts if inlier_mask is None else pts[inlier_mask]
    eval_res = res if inlier_mask is None else res[inlier_mask]
    cnt = int(eval_pts.shape[0])
    total = int(pts.shape[0])
    rms_val = float(torch.sqrt((eval_res * eval_res).mean()).item())
    max_val = float(eval_res.abs().max().item())
    cov_ang = _compute_angular_coverage(eval_pts, cx, cy)
    return (
        FitResidualDiagnostics(
            residual_rms=rms_val,
            max_residual=max_val,
            inlier_count=cnt,
            total_count=total,
            inlier_ratio=float(cnt) / float(total),
            angular_coverage_rad=cov_ang,
        ),
        res,
    )


def _circle_covariance(
    pts: torch.Tensor,
    cx: float,
    cy: float,
    res: torch.Tensor,
    weights: torch.Tensor | None,
    *,
    is_approximate: bool = False,
    approximation_reason: str | None = None,
) -> tuple[FitParameterCovariance | None, str | None]:
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    dists = torch.sqrt(dx * dx + dy * dy)
    if bool((dists <= _EPS).any().item()):
        return None, "Point coincides with circle center (singular Jacobian)."
    jac = torch.stack([-dx / dists, -dy / dists, -torch.ones_like(dists)], dim=1)
    return _estimate_covariance(
        jac,
        res,
        weights,
        ("center_x", "center_y", "radius"),
        is_approximate=is_approximate,
        approximation_reason=approximation_reason,
    )


def fit_circle_taubin(
    points: torch.Tensor | Contour2D,
    frame: CoordinateFrame | None = None,
) -> CircleFitResult:
    """Fit a 2D circle using centered, normalized Taubin algebraic least squares."""
    pts, resolved_frame = _extract_points_and_frame(points, frame, context="fit_circle_taubin")
    core = _taubin_circle_core(pts)
    if isinstance(core, str):
        return CircleFitResult(
            status=FitStatus.INVALID,
            circle=None,
            diagnostics=None,
            covariance=None,
            covariance_unavailable_reason="Fit invalid.",
            failure_reason=core,
        )
    cx, cy, radius = core
    circle = Circle2D(cx, cy, radius, resolved_frame)
    diag, res = _circle_diagnostics(pts, cx, cy, radius)
    cov, cov_reason = _circle_covariance(pts, cx, cy, res, None)
    return CircleFitResult(
        status=FitStatus.VALID,
        circle=circle,
        diagnostics=diag,
        covariance=cov,
        covariance_unavailable_reason=cov_reason,
    )


def fit_circle_geometric(
    points: torch.Tensor | Contour2D,
    frame: CoordinateFrame | None = None,
    *,
    robust_loss: Literal["none", "huber", "cauchy"] = "huber",
    huber_delta: float | None = None,
    max_iters: int = 50,
    tol: float = 1e-10,
) -> CircleFitResult:
    """Refine a 2D circle via Levenberg-Marquardt minimizing orthogonal radial distance.

    Note:
        When ``robust_loss != "none"``, the returned IRLS-weighted parameter covariance is
        a local approximation around the final weights.
    """
    if robust_loss not in ("none", "huber", "cauchy"):
        raise UVMConfigError(
            f"robust_loss must be 'none', 'huber', or 'cauchy', got {robust_loss!r}."
        )
    if huber_delta is not None:
        validate_finite_float(huber_delta, "huber_delta", min_value=0.0, strictly_greater=True)
    max_it = validate_positive_int(max_iters, "max_iters")
    tol_val = validate_finite_float(tol, "tol", min_value=0.0, strictly_greater=True)

    pts, resolved_frame = _extract_points_and_frame(points, frame, context="fit_circle_geometric")
    init = _taubin_circle_core(pts)
    if isinstance(init, str):
        return CircleFitResult(
            status=FitStatus.INVALID,
            circle=None,
            diagnostics=None,
            covariance=None,
            covariance_unavailable_reason="Fit invalid.",
            failure_reason=init,
        )

    cx, cy, radius = init
    _, _, _, rms_scale = _center_and_normalize(pts)
    lam = 1e-3
    weights: torch.Tensor | None = None

    for _ in range(max_it):
        dx = pts[:, 0] - cx
        dy = pts[:, 1] - cy
        dists = torch.sqrt(dx * dx + dy * dy)
        if bool((dists <= _EPS).any().item()):
            break
        res = dists - radius
        if robust_loss == "none":
            weights = None
        else:
            if huber_delta is None:
                med_abs = float(res.abs().median().item())
                delta = max(1.345 * 1.4826 * med_abs, 1e-6 * max(rms_scale, 1.0))
            else:
                delta = float(huber_delta)
            abs_r = res.abs()
            if robust_loss == "huber":
                weights = torch.where(abs_r <= delta, 1.0, delta / torch.clamp(abs_r, min=_EPS))
            else:
                ratio = abs_r / delta
                weights = 1.0 / (1.0 + ratio * ratio)

        jac = torch.stack([-dx / dists, -dy / dists, -torch.ones_like(dists)], dim=1)
        if weights is None:
            jtj = jac.T @ jac
            jtr = jac.T @ res
            cost = 0.5 * float((res * res).sum().item())
        else:
            w_jac = jac * weights.unsqueeze(1)
            jtj = jac.T @ w_jac
            jtr = w_jac.T @ res
            cost = 0.5 * float((weights * res * res).sum().item())

        diag_jtj = torch.clamp(torch.diag(torch.diag(jtj)), min=1e-12)
        try:
            delta_p = -torch.linalg.solve(jtj + lam * diag_jtj, jtr)
        except RuntimeError:
            lam *= 10.0
            continue
        if not bool(torch.isfinite(delta_p).all().item()):
            break
        cand_cx = cx + float(delta_p[0].item())
        cand_cy = cy + float(delta_p[1].item())
        cand_r = radius + float(delta_p[2].item())
        if cand_r <= 0.0 or not (
            math.isfinite(cand_cx) and math.isfinite(cand_cy) and math.isfinite(cand_r)
        ):
            lam *= 10.0
            continue
        cand_res = torch.sqrt((pts[:, 0] - cand_cx) ** 2 + (pts[:, 1] - cand_cy) ** 2) - cand_r
        cand_cost = (
            0.5 * float((cand_res * cand_res).sum().item())
            if weights is None
            else 0.5 * float((weights * cand_res * cand_res).sum().item())
        )
        if cand_cost <= cost:
            step_norm = float(torch.linalg.vector_norm(delta_p).item())
            cx, cy, radius = cand_cx, cand_cy, cand_r
            lam = max(lam * 0.3, 1e-12)
            if step_norm <= tol_val * max(radius, 1.0):
                break
        else:
            lam *= 10.0

    circle = Circle2D(cx, cy, radius, resolved_frame)
    diag, final_res = _circle_diagnostics(pts, cx, cy, radius)
    is_irls_approx = robust_loss != "none" and weights is not None
    approx_reason = "irls_approximate_covariance" if is_irls_approx else None
    cov, cov_reason = _circle_covariance(
        pts,
        cx,
        cy,
        final_res,
        weights,
        is_approximate=is_irls_approx,
        approximation_reason=approx_reason,
    )
    return CircleFitResult(
        status=FitStatus.VALID,
        circle=circle,
        diagnostics=diag,
        covariance=cov,
        covariance_unavailable_reason=cov_reason,
    )


def fit_circle_ransac(
    points: torch.Tensor | Contour2D,
    config: RANSACConfig,
    frame: CoordinateFrame | None = None,
    *,
    refine_geometric: bool = True,
) -> CircleFitResult:
    """Deterministically fit a 2D circle via 3-point RANSAC with optional LM refinement."""
    if not isinstance(config, RANSACConfig):
        raise UVMConfigError(f"config must be RANSACConfig, got {type(config).__name__}.")
    if not isinstance(refine_geometric, bool):
        raise UVMConfigError("refine_geometric must be bool.")
    resolved_arg_frame = (
        config.frame if (frame is None and isinstance(points, torch.Tensor)) else frame
    )
    pts, resolved_frame = _extract_points_and_frame(
        points, resolved_arg_frame, context="fit_circle_ransac"
    )
    config.frame.require_compatible(resolved_frame, context="fit_circle_ransac")

    n = int(pts.shape[0])
    min_req = 3 if config.min_inliers is None else max(3, config.min_inliers)
    if n < min_req:
        return CircleFitResult(
            status=FitStatus.INVALID,
            circle=None,
            diagnostics=None,
            covariance=None,
            covariance_unavailable_reason="Fit invalid.",
            failure_reason=f"Circle RANSAC requires at least {min_req} points, got {n}.",
        )

    rng = np.random.Generator(np.random.PCG64(config.seed))
    best_inliers: torch.Tensor | None = None
    best_key: tuple[int, float, int] | None = None
    target_iters = config.max_iterations
    it = 0
    while it < target_iters:
        idx = rng.choice(n, size=3, replace=False)
        sample = pts[torch.tensor(idx, dtype=torch.int64)]
        cand = _taubin_circle_core(sample)
        if isinstance(cand, str):
            it += 1
            continue
        cx, cy, radius = cand
        res = (torch.sqrt((pts[:, 0] - cx) ** 2 + (pts[:, 1] - cy) ** 2) - radius).abs()
        inlier_mask = res <= config.inlier_threshold
        cnt = int(inlier_mask.sum().item())
        if cnt >= 3:
            inlier_rms = float(torch.sqrt((res[inlier_mask] ** 2).mean()).item())
            key = (-cnt, inlier_rms, it)
            if best_key is None or key < best_key:
                best_key = key
                best_inliers = inlier_mask
                target_iters = min(
                    target_iters,
                    _adaptive_ransac_iters(cnt, n, 3, config.confidence, config.max_iterations),
                )
        it += 1

    if best_inliers is None or int(best_inliers.sum().item()) < min_req:
        return CircleFitResult(
            status=FitStatus.INVALID,
            circle=None,
            diagnostics=None,
            covariance=None,
            covariance_unavailable_reason="Fit invalid.",
            failure_reason="RANSAC failed to find a valid consensus circle.",
        )

    inlier_pts = pts[best_inliers]
    refit = (
        fit_circle_geometric(inlier_pts, frame=resolved_frame, robust_loss="none")
        if refine_geometric
        else fit_circle_taubin(inlier_pts, frame=resolved_frame)
    )
    if refit.status != FitStatus.VALID or refit.circle is None:
        return refit

    all_res = (
        torch.sqrt(
            (pts[:, 0] - refit.circle.center_x) ** 2 + (pts[:, 1] - refit.circle.center_y) ** 2
        )
        - refit.circle.radius
    ).abs()
    final_inliers = all_res <= config.inlier_threshold
    cnt = int(final_inliers.sum().item())
    if cnt < min_req:
        return CircleFitResult(
            status=FitStatus.INVALID,
            circle=None,
            diagnostics=None,
            covariance=None,
            covariance_unavailable_reason="Fit invalid.",
            failure_reason=f"Refitted consensus inliers ({cnt}) below min_inliers ({min_req}).",
        )
    diag, _ = _circle_diagnostics(
        pts,
        refit.circle.center_x,
        refit.circle.center_y,
        refit.circle.radius,
        inlier_mask=final_inliers,
    )
    return CircleFitResult(
        status=FitStatus.VALID,
        circle=refit.circle,
        diagnostics=diag,
        covariance=refit.covariance,
        covariance_unavailable_reason=refit.covariance_unavailable_reason,
    )


def fit_ellipse_fitzgibbon(
    points: torch.Tensor | Contour2D,
    frame: CoordinateFrame | None = None,
) -> EllipseFitResult:
    """Fit a 2D ellipse via numerically stable Halir-Flusser / Fitzgibbon direct eigensolve.

    Axes are canonicalized to ``semi_major >= semi_minor > 0`` with ``angle_rad`` in
    ``[-pi/2, pi/2)`` (defaulting to ``0.0`` for near-circular fits).
    """
    pts, resolved_frame = _extract_points_and_frame(points, frame, context="fit_ellipse_fitzgibbon")
    n = int(pts.shape[0])
    if n < 5:
        return EllipseFitResult(
            status=FitStatus.INVALID,
            ellipse=None,
            diagnostics=None,
            covariance=None,
            covariance_unavailable_reason="Fit invalid.",
            failure_reason=f"Ellipse fit requires at least 5 points, got {n}.",
        )
    centered, mx, my, rms = _center_and_normalize(pts)
    if rms <= _EPS or _count_distinct_points(pts, rms) < 5:
        return EllipseFitResult(
            status=FitStatus.INVALID,
            ellipse=None,
            diagnostics=None,
            covariance=None,
            covariance_unavailable_reason="Fit invalid.",
            failure_reason="Ellipse fit requires at least 5 distinct points.",
        )

    u = centered[:, 0] / rms
    v = centered[:, 1] / rms
    d1 = torch.stack([u * u, u * v, v * v], dim=1)
    d2 = torch.stack([u, v, torch.ones_like(u)], dim=1)
    s1 = d1.T @ d1
    s2 = d1.T @ d2
    s3 = d2.T @ d2

    if abs(float(torch.linalg.det(s3).item())) <= _EPS:
        return EllipseFitResult(
            status=FitStatus.INVALID,
            ellipse=None,
            diagnostics=None,
            covariance=None,
            covariance_unavailable_reason="Fit invalid.",
            failure_reason="Degenerate (collinear) point configuration for ellipse fit.",
        )

    t_mat = -torch.linalg.solve(s3, s2.T)
    m_mat = s1 + s2 @ t_mat
    c1_inv = torch.tensor(
        [[0.0, 0.0, 0.5], [0.0, -1.0, 0.0], [0.5, 0.0, 0.0]], dtype=torch.float64
    )
    m_eig = c1_inv @ m_mat
    eigvals, eigvecs = torch.linalg.eig(m_eig)
    # Keep real eigenvectors satisfying 4*a*c - b^2 > 0.
    best_a1: torch.Tensor | None = None
    best_val = float("inf")
    for k in range(3):
        if abs(float(eigvals[k].imag.item())) > 1e-8:
            continue
        vec = eigvecs[:, k].real
        cond_val = 4.0 * float(vec[0].item()) * float(vec[2].item()) - float(vec[1].item()) ** 2
        if cond_val > _EPS:
            ev_real = float(eigvals[k].real.item())
            if ev_real < best_val:
                best_val = ev_real
                best_a1 = vec

    if best_a1 is None:
        return EllipseFitResult(
            status=FitStatus.INVALID,
            ellipse=None,
            diagnostics=None,
            covariance=None,
            covariance_unavailable_reason="Fit invalid.",
            failure_reason="No valid elliptic conic found (points may be collinear/hyperbolic).",
        )

    a2 = t_mat @ best_a1
    a_c, b_c, c_c = float(best_a1[0].item()), float(best_a1[1].item()), float(best_a1[2].item())
    d_c, e_c, f_c = float(a2[0].item()), float(a2[1].item()), float(a2[2].item())

    if a_c + c_c < 0.0:
        a_c, b_c, c_c, d_c, e_c, f_c = -a_c, -b_c, -c_c, -d_c, -e_c, -f_c

    denom = b_c * b_c - 4.0 * a_c * c_c
    if denom >= -_EPS:
        return EllipseFitResult(
            status=FitStatus.INVALID,
            ellipse=None,
            diagnostics=None,
            covariance=None,
            covariance_unavailable_reason="Fit invalid.",
            failure_reason="Non-elliptic conic discriminant.",
        )

    uc = (2.0 * c_c * d_c - b_c * e_c) / denom
    vc = (2.0 * a_c * e_c - b_c * d_c) / denom
    f0 = a_c * uc * uc + b_c * uc * vc + c_c * vc * vc + d_c * uc + e_c * vc + f_c
    disc_rot = math.hypot(a_c - c_c, b_c)
    lam1 = (a_c + c_c) - disc_rot
    lam2 = (a_c + c_c) + disc_rot
    if f0 >= 0.0 or lam1 <= _EPS or lam2 <= _EPS:
        return EllipseFitResult(
            status=FitStatus.INVALID,
            ellipse=None,
            diagnostics=None,
            covariance=None,
            covariance_unavailable_reason="Fit invalid.",
            failure_reason="Degenerate ellipse semi-axes.",
        )

    ax1 = math.sqrt(-2.0 * f0 / lam1)
    ax2 = math.sqrt(-2.0 * f0 / lam2)
    ang = 0.5 * math.atan2(-b_c, c_c - a_c)

    if ax2 > ax1:
        ax1, ax2 = ax2, ax1
        ang += 0.5 * math.pi

    # Normalize angle to [-pi/2, pi/2) and resolve near-circular orientation ambiguity.
    if abs(ax1 - ax2) <= _NEAR_CIRCLE_REL_TOL * max(ax1, 1.0):
        ang = 0.0
    else:
        ang = ((ang + 0.5 * math.pi) % math.pi) - 0.5 * math.pi

    cx = mx + rms * uc
    cy = my + rms * vc
    semi_major = rms * ax1
    semi_minor = rms * ax2
    ellipse = Ellipse2D(cx, cy, semi_major, semi_minor, ang, resolved_frame)

    # Approximate Sampson / radial distance residuals in frame units.
    cos_t = math.cos(ang)
    sin_t = math.sin(ang)
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    xr = cos_t * dx + sin_t * dy
    yr = -sin_t * dx + cos_t * dy
    # Radial distance along ray from center to ellipse boundary.
    ray_r = torch.sqrt(xr * xr + yr * yr)
    boundary_r = (semi_major * semi_minor) / torch.clamp(
        torch.sqrt((semi_minor * xr) ** 2 + (semi_major * yr) ** 2) / torch.clamp(ray_r, min=_EPS),
        min=_EPS,
    )
    radial_res = (ray_r - boundary_r).abs()
    diag = FitResidualDiagnostics(
        residual_rms=float(torch.sqrt((radial_res * radial_res).mean()).item()),
        max_residual=float(radial_res.max().item()),
        inlier_count=n,
        total_count=n,
        inlier_ratio=1.0,
        angular_coverage_rad=_compute_angular_coverage(pts, cx, cy),
    )
    return EllipseFitResult(
        status=FitStatus.VALID,
        ellipse=ellipse,
        diagnostics=diag,
        covariance=None,
        covariance_unavailable_reason=(
            "Algebraic Fitzgibbon ellipse fit does not compute parameter covariance in v0.1."
        ),
    )
