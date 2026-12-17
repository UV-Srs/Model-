"""Classical edge and deterministic contour extraction for UVM Geometry."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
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
from uvm.geometry.core import Contour2D, CoordinateFrame, pixel_indices_to_centers

_PARABOLA_DENOM_EPS: float = 1e-12
_SUBPIXEL_CLAMP: float = 0.5


@dataclass(frozen=True, slots=True)
class EdgeExtractionConfig:
    """Configuration for Gaussian-Sobel-NMS-hysteresis-subpixel edge extraction.

    Attributes:
        gaussian_sigma: Standard deviation in pixels (``>= 0.0``; ``0.0`` disables smoothing).
        low_threshold: Absolute gradient-magnitude lower hysteresis threshold (``>= 0.0``).
            Zero-gradient pixels (``mag <= 0``) never become edges even when ``low_threshold=0``.
        high_threshold: Absolute gradient-magnitude upper hysteresis threshold (``> 0.0`` and
            ``>= low_threshold``). Thresholds are in the input image's intensity units scaled by
            the normalized ``1/8`` Sobel derivative kernel (a unit ramp ``I(x,y)=x`` has ``mag=1``).
        subpixel: Enable 1D parabolic subpixel peak refinement along the quantized gradient normal.
        border_mode: Padding mode (``"reflect"`` or ``"replicate"``) for smoothing and gradients.
    """

    gaussian_sigma: float = 1.0
    low_threshold: float = 0.05
    high_threshold: float = 0.15
    subpixel: bool = True
    border_mode: Literal["reflect", "replicate"] = "reflect"

    def __post_init__(self) -> None:
        sigma = validate_finite_float(
            self.gaussian_sigma,
            "EdgeExtractionConfig.gaussian_sigma",
            min_value=0.0,
            strictly_greater=False,
        )
        low = validate_finite_float(
            self.low_threshold,
            "EdgeExtractionConfig.low_threshold",
            min_value=0.0,
            strictly_greater=False,
        )
        high = validate_finite_float(
            self.high_threshold,
            "EdgeExtractionConfig.high_threshold",
            min_value=0.0,
            strictly_greater=True,
        )
        if low > high:
            raise UVMConfigError(
                f"EdgeExtractionConfig.low_threshold ({low}) cannot exceed "
                f"high_threshold ({high})."
            )
        if not isinstance(self.subpixel, bool):
            raise UVMConfigError(
                f"EdgeExtractionConfig.subpixel must be bool, got {type(self.subpixel).__name__}."
            )
        if self.border_mode not in ("reflect", "replicate"):
            raise UVMConfigError(
                f"EdgeExtractionConfig.border_mode must be 'reflect' or 'replicate', "
                f"got {self.border_mode!r}."
            )
        object.__setattr__(self, "gaussian_sigma", sigma)
        object.__setattr__(self, "low_threshold", low)
        object.__setattr__(self, "high_threshold", high)


@dataclass(frozen=True, slots=True)
class EdgeExtractionResult:
    """Validated subpixel edge extraction output in the original ``IMAGE_PIXEL`` frame."""

    points: torch.Tensor
    strengths: torch.Tensor
    orientations_rad: torch.Tensor
    frame: CoordinateFrame
    edge_mask: torch.Tensor


def _validate_image_tensor_2d(image: torch.Tensor, *, label: str = "image") -> torch.Tensor:
    if not isinstance(image, torch.Tensor):
        raise UVMShapeError(f"{label} must be a torch.Tensor, got {type(image).__name__}.")
    if image.ndim == 2:
        img_2d = image
    elif image.ndim == 3 and image.shape[0] == 1:
        img_2d = image[0]
    else:
        raise UVMShapeError(
            f"{label} must have shape (H, W) or (1, H, W), got {tuple(image.shape)}."
        )
    if img_2d.shape[0] < 3 or img_2d.shape[1] < 3:
        raise UVMShapeError(
            f"{label} spatial dimensions must be at least (3, 3), got {tuple(img_2d.shape)}."
        )
    if not img_2d.is_floating_point() or img_2d.dtype not in (torch.float32, torch.float64):
        raise UVMDataValidationError(
            f"{label} must have float32 or float64 dtype, got {img_2d.dtype}."
        )
    assert_finite(img_2d, name=label)
    return img_2d


def _pad_1d(tensor: torch.Tensor, pad: int, dim: int, mode: str) -> torch.Tensor:
    if pad == 0:
        return tensor
    size = tensor.shape[dim]
    if mode == "replicate":
        left_idx = torch.zeros(pad, dtype=torch.int64, device=tensor.device)
        right_idx = torch.full((pad,), size - 1, dtype=torch.int64, device=tensor.device)
    else:
        # Reflect padding (handles small dimensions safely via modulo wrap if pad >= size).
        if size == 1:
            left_idx = torch.zeros(pad, dtype=torch.int64, device=tensor.device)
            right_idx = left_idx
        else:
            period = 2 * (size - 1)
            l_pos = torch.arange(pad, 0, -1, device=tensor.device) % period
            left_idx = torch.where(l_pos >= size, period - l_pos, l_pos)
            r_pos = (size - 1 + torch.arange(1, pad + 1, device=tensor.device)) % period
            right_idx = torch.where(r_pos >= size, period - r_pos, r_pos)
    left = torch.index_select(tensor, dim, left_idx)
    right = torch.index_select(tensor, dim, right_idx)
    return torch.cat([left, tensor, right], dim=dim)


def _pad_2d(tensor_4d: torch.Tensor, pad_h: int, pad_w: int, mode: str) -> torch.Tensor:
    out = _pad_1d(tensor_4d, pad_h, dim=2, mode=mode)
    return _pad_1d(out, pad_w, dim=3, mode=mode)


def _gaussian_smooth_2d(
    img_4d: torch.Tensor,
    sigma: float,
    border_mode: str,
) -> torch.Tensor:
    if sigma == 0.0:
        return img_4d
    radius = max(1, int(math.ceil(3.0 * sigma)))
    offsets = torch.arange(-radius, radius + 1, dtype=torch.float64, device=img_4d.device)
    kernel_1d = torch.exp(-0.5 * (offsets / sigma) ** 2)
    kernel_1d = (kernel_1d / kernel_1d.sum()).to(dtype=img_4d.dtype)
    padded = _pad_2d(img_4d, radius, radius, border_mode)
    k_h = kernel_1d.view(1, 1, 1, -1)
    k_v = kernel_1d.view(1, 1, -1, 1)
    horiz = torch.conv2d(padded, k_h)
    return torch.conv2d(horiz, k_v)


def _sobel_gradients_2d(
    smoothed_4d: torch.Tensor,
    border_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Normalized 1/8 Sobel kernels so unit ramp I(x, y) = x has gx = 1.0.
    kx = (
        torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=smoothed_4d.dtype,
            device=smoothed_4d.device,
        )
        / 8.0
    ).view(1, 1, 3, 3)
    ky = (
        torch.tensor(
            [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
            dtype=smoothed_4d.dtype,
            device=smoothed_4d.device,
        )
        / 8.0
    ).view(1, 1, 3, 3)
    padded = _pad_2d(smoothed_4d, 1, 1, border_mode)
    gx = torch.conv2d(padded, kx)[0, 0]
    gy = torch.conv2d(padded, ky)[0, 0]
    return gx, gy


def _nms_and_hysteresis(
    gx: torch.Tensor,
    gy: torch.Tensor,
    low_threshold: float,
    high_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mag = torch.sqrt(gx * gx + gy * gy)
    ang = torch.atan2(gy, gx)
    h, w = int(mag.shape[0]), int(mag.shape[1])

    # Pad magnitude with zeros for border-consistent NMS.
    padded = torch.zeros((h + 2, w + 2), dtype=mag.dtype, device=mag.device)
    padded[1 : h + 1, 1 : w + 1] = mag

    # Quantize angle mod pi into 4 sectors: 0 (E-W), 1 (NE-SW), 2 (N-S), 3 (NW-SE).
    deg = torch.rad2deg(ang) % 180.0
    sec0 = (deg < 22.5) | (deg >= 157.5)
    sec1 = (deg >= 22.5) & (deg < 67.5)
    sec2 = (deg >= 67.5) & (deg < 112.5)
    sec3 = (deg >= 112.5) & (deg < 157.5)

    p_e = padded[1 : h + 1, 2 : w + 2]
    p_w = padded[1 : h + 1, 0:w]
    p_n = padded[0:h, 1 : w + 1]
    p_s = padded[2 : h + 2, 1 : w + 1]
    p_ne = padded[0:h, 2 : w + 2]
    p_sw = padded[2 : h + 2, 0:w]
    p_nw = padded[0:h, 0:w]
    p_se = padded[2 : h + 2, 2 : w + 2]

    keep0 = sec0 & (mag >= p_e) & (mag >= p_w)
    keep1 = sec1 & (mag >= p_ne) & (mag >= p_sw)
    keep2 = sec2 & (mag >= p_n) & (mag >= p_s)
    keep3 = sec3 & (mag >= p_nw) & (mag >= p_se)
    nms_mask = (keep0 | keep1 | keep2 | keep3) & (mag > 0.0)

    strong = nms_mask & (mag >= high_threshold)
    weak = nms_mask & (mag >= low_threshold) & (~strong)
    if not bool(strong.any().item()):
        return mag, ang, torch.zeros_like(strong), torch.zeros_like(mag, dtype=torch.int64)

    # Iterative 8-connected hysteresis via 3x3 conv2d dilation on strong mask.
    current = strong
    kernel = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=mag.device)
    while True:
        dilated = (
            torch.conv2d(
                current.to(dtype=torch.float32).unsqueeze(0).unsqueeze(0),
                kernel,
                padding=1,
            )[0, 0]
            > 0.0
        )
        expanded = current | (weak & dilated)
        if bool(torch.equal(expanded, current)):
            break
        current = expanded

    sector = torch.zeros((h, w), dtype=torch.int64, device=mag.device)
    sector = torch.where(sec1, 1, sector)
    sector = torch.where(sec2, 2, sector)
    sector = torch.where(sec3, 3, sector)
    return mag, ang, current, sector


def extract_edges(
    image: torch.Tensor,
    config: EdgeExtractionConfig | None = None,
    *,
    roi_xyxy: tuple[float, float, float, float] | None = None,
) -> EdgeExtractionResult:
    """Extract subpixel edge points in ``IMAGE_PIXEL`` coordinates using Sobel + NMS + hysteresis.

    Expected input:
        Finite 2D ``(H, W)`` or ``(1, H, W)`` ``float32``/``float64`` intensity tensor.
        Thresholds in ``config`` are absolute gradient magnitudes in the image's scale.
    """
    cfg = EdgeExtractionConfig() if config is None else config
    if not isinstance(cfg, EdgeExtractionConfig):
        raise UVMConfigError(
            f"config must be EdgeExtractionConfig or None, got {type(cfg).__name__}."
        )
    img_2d = _validate_image_tensor_2d(image, label="image")
    h, w = int(img_2d.shape[0]), int(img_2d.shape[1])
    frame = CoordinateFrame.image_pixel(image_size_hw=(h, w))

    # Optional ROI bounds validation (always preserves full-image coordinate frame).
    if roi_xyxy is not None:
        if (
            isinstance(roi_xyxy, (str, bytes))
            or not isinstance(roi_xyxy, (tuple, list))
            or len(roi_xyxy) != 4
        ):
            raise UVMConfigError("roi_xyxy must be a 4-tuple (x1, y1, x2, y2).")
        x1 = validate_finite_float(roi_xyxy[0], "roi_xyxy[0]")
        y1 = validate_finite_float(roi_xyxy[1], "roi_xyxy[1]")
        x2 = validate_finite_float(roi_xyxy[2], "roi_xyxy[2]")
        y2 = validate_finite_float(roi_xyxy[3], "roi_xyxy[3]")
        if x1 < 0.0 or y1 < 0.0 or x2 > float(w) or y2 > float(h) or x2 <= x1 or y2 <= y1:
            raise UVMDataValidationError(
                f"roi_xyxy={(x1, y1, x2, y2)} out of image bounds [0, {w}] x [0, {h}] or empty."
            )

    smoothed = _gaussian_smooth_2d(
        img_2d.unsqueeze(0).unsqueeze(0), cfg.gaussian_sigma, cfg.border_mode
    )
    gx, gy = _sobel_gradients_2d(smoothed, cfg.border_mode)
    mag, ang, edge_mask, sector = _nms_and_hysteresis(
        gx, gy, cfg.low_threshold, cfg.high_threshold
    )

    if roi_xyxy is not None:
        x1_f, y1_f, x2_f, y2_f = (
            float(roi_xyxy[0]),
            float(roi_xyxy[1]),
            float(roi_xyxy[2]),
            float(roi_xyxy[3]),
        )
        ys = torch.arange(h, dtype=torch.float64, device=img_2d.device).unsqueeze(1) + 0.5
        xs = torch.arange(w, dtype=torch.float64, device=img_2d.device).unsqueeze(0) + 0.5
        roi_mask = (xs >= x1_f) & (xs <= x2_f) & (ys >= y1_f) & (ys <= y2_f)
        edge_mask = edge_mask & roi_mask

    rc = torch.nonzero(edge_mask, as_tuple=False)
    if rc.shape[0] == 0:
        return EdgeExtractionResult(
            points=torch.zeros((0, 2), dtype=torch.float64, device=img_2d.device),
            strengths=torch.zeros((0,), dtype=torch.float64, device=img_2d.device),
            orientations_rad=torch.zeros((0,), dtype=torch.float64, device=img_2d.device),
            frame=frame,
            edge_mask=edge_mask,
        )

    pts = pixel_indices_to_centers(rc).to(device=img_2d.device)
    rows = rc[:, 0]
    cols = rc[:, 1]
    strengths = mag[rows, cols].to(dtype=torch.float64)
    orientations = ang[rows, cols].to(dtype=torch.float64)

    if cfg.subpixel:
        interior = (rows >= 1) & (rows <= h - 2) & (cols >= 1) & (cols <= w - 2)
        if bool(interior.any().item()):
            ir = rows[interior]
            ic = cols[interior]
            isec = sector[ir, ic]
            # Normal direction (ux, uy) in pixel grid coordinates:
            # sec 0: (1, 0), sec 1: (1, 1), sec 2: (0, 1), sec 3: (-1, 1)
            ux = torch.where(isec == 2, 0, torch.where(isec == 3, -1, 1))
            uy = torch.where(isec == 0, 0, 1)
            m0 = mag[ir, ic].to(dtype=torch.float64)
            m_prev = mag[ir - uy, ic - ux].to(dtype=torch.float64)
            m_next = mag[ir + uy, ic + ux].to(dtype=torch.float64)
            denom = 2.0 * (m_prev - 2.0 * m0 + m_next)
            valid_parabola = denom.abs() > _PARABOLA_DENOM_EPS
            raw_delta = torch.where(
                valid_parabola,
                (m_prev - m_next) / torch.where(valid_parabola, denom, 1.0),
                0.0,
            )
            delta = torch.clamp(raw_delta, -_SUBPIXEL_CLAMP, _SUBPIXEL_CLAMP)
            pts[interior, 0] = pts[interior, 0] + delta * ux.to(dtype=torch.float64)
            pts[interior, 1] = pts[interior, 1] + delta * uy.to(dtype=torch.float64)

    if roi_xyxy is not None:
        in_roi = (
            (pts[:, 0] >= float(roi_xyxy[0]))
            & (pts[:, 0] <= float(roi_xyxy[2]))
            & (pts[:, 1] >= float(roi_xyxy[1]))
            & (pts[:, 1] <= float(roi_xyxy[3]))
        )
        pts = pts[in_roi]
        strengths = strengths[in_roi]
        orientations = orientations[in_roi]

    assert_finite(pts, name="extract_edges.points")
    return EdgeExtractionResult(
        points=pts,
        strengths=strengths,
        orientations_rad=orientations,
        frame=frame,
        edge_mask=edge_mask,
    )


# Clockwise 8-neighbor offsets starting from N, NE, E, SE, S, SW, W, NW.
_NEIGHBORS_CW: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)


def _trace_component_boundary(
    grid: np.ndarray[Any, Any],
    comp_mask: np.ndarray[Any, Any],
    start_r: int,
    start_c: int,
) -> tuple[list[tuple[int, int]], bool]:
    """Deterministic Moore-neighbor boundary trace for a single 8-connected component."""
    h, w = comp_mask.shape
    coords_rc = np.argwhere(comp_mask)
    if coords_rc.shape[0] <= 2:
        return [(int(r), int(c)) for r, c in coords_rc], False

    # Backtrack start pixel's West neighbor (index 6 in _NEIGHBORS_CW).
    cur_r, cur_c = start_r, start_c
    back_idx = 6
    trace: list[tuple[int, int]] = [(cur_r, cur_c)]
    visited_states: set[tuple[int, int, int]] = set()
    max_steps = 4 * int(coords_rc.shape[0]) + 16

    for _ in range(max_steps):
        found_next = False
        for step in range(8):
            idx = (back_idx + step) % 8
            dr, dc = _NEIGHBORS_CW[idx]
            nr, nc = cur_r + dr, cur_c + dc
            if 0 <= nr < h and 0 <= nc < w and bool(comp_mask[nr, nc]):
                # New backtrack direction is opposite of incoming step (idx + 4) + 1 clockwise.
                next_back = (idx + 5) % 8
                state = (nr, nc, next_back)
                if nr == start_r and nc == start_c and len(trace) >= 3:
                    if len(set(trace)) == len(trace):
                        return trace, True
                    return list(dict.fromkeys(trace)), False
                if state in visited_states:
                    deduped = list(dict.fromkeys(trace))
                    return deduped, False
                visited_states.add(state)
                trace.append((nr, nc))
                cur_r, cur_c, back_idx = nr, nc, next_back
                found_next = True
                break
        if not found_next:
            break

    if len(set(trace)) < len(trace):
        return list(dict.fromkeys(trace)), False
    is_closed = len(trace) >= 3 and (
        abs(trace[-1][0] - trace[0][0]) <= 1 and abs(trace[-1][1] - trace[0][1]) <= 1
    )
    return trace, is_closed


def extract_contours(
    edge_or_binary_mask: torch.Tensor,
    *,
    min_points: int = 8,
    closed_only: bool = False,
) -> tuple[Contour2D, ...]:
    """Deterministically extract ordered ``Contour2D`` boundaries from a 2D binary/edge mask."""
    if not isinstance(edge_or_binary_mask, torch.Tensor):
        raise UVMShapeError(
            f"edge_or_binary_mask must be torch.Tensor, got {type(edge_or_binary_mask).__name__}."
        )
    if edge_or_binary_mask.ndim == 2:
        mask_2d = edge_or_binary_mask
    elif edge_or_binary_mask.ndim == 3 and edge_or_binary_mask.shape[0] == 1:
        mask_2d = edge_or_binary_mask[0]
    else:
        raise UVMShapeError(
            f"edge_or_binary_mask must have shape (H, W) or (1, H, W), "
            f"got {tuple(edge_or_binary_mask.shape)}."
        )
    if mask_2d.dtype == torch.bool:
        binary_np = mask_2d.detach().cpu().numpy()
    elif mask_2d.is_floating_point():
        assert_finite(mask_2d, name="edge_or_binary_mask")
        binary_np = (mask_2d > 0.0).detach().cpu().numpy()
    else:
        binary_np = (mask_2d != 0).detach().cpu().numpy()

    min_pts = validate_positive_int(min_points, "min_points")
    if not isinstance(closed_only, bool):
        raise UVMConfigError(f"closed_only must be bool, got {type(closed_only).__name__}.")

    h, w = binary_np.shape
    if h == 0 or w == 0:
        raise UVMShapeError(f"edge_or_binary_mask cannot be empty, got {(h, w)}.")
    frame = CoordinateFrame.image_pixel(image_size_hw=(h, w))

    visited = np.zeros_like(binary_np, dtype=bool)
    contours: list[Contour2D] = []

    for r0 in range(h):
        for c0 in range(w):
            if not binary_np[r0, c0] or visited[r0, c0]:
                continue
            # Deterministic BFS over 8-connected component.
            comp_mask = np.zeros_like(binary_np, dtype=bool)
            queue: deque[tuple[int, int]] = deque([(r0, c0)])
            visited[r0, c0] = True
            comp_mask[r0, c0] = True
            while queue:
                cr, cc = queue.popleft()
                for dr, dc in _NEIGHBORS_CW:
                    nr, nc = cr + dr, cc + dc
                    if (
                        0 <= nr < h
                        and 0 <= nc < w
                        and binary_np[nr, nc]
                        and not visited[nr, nc]
                    ):
                        visited[nr, nc] = True
                        comp_mask[nr, nc] = True
                        queue.append((nr, nc))

            trace_rc, is_closed = _trace_component_boundary(binary_np, comp_mask, r0, c0)
            if len(trace_rc) < min_pts:
                continue
            if closed_only and not is_closed:
                continue
            if is_closed and len(trace_rc) < 3:
                continue
            if not is_closed and len(trace_rc) < 2:
                continue
            rc_tensor = torch.tensor(trace_rc, dtype=torch.int64)
            xy_centers = pixel_indices_to_centers(rc_tensor)
            contours.append(Contour2D(points=xy_centers, closed=is_closed, frame=frame))

    return tuple(contours)
