"""Camera, plane-pose, scale, and planar homography calibration contracts for UVM Geometry."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, overload

import torch

from uvm.core.exceptions import (
    UVMConfigError,
    UVMDataValidationError,
    UVMNumericalError,
    UVMShapeError,
)
from uvm.core.schema import (
    canonical_json_sha256,
    validate_finite_float,
    validate_non_empty_str,
    validate_positive_int,
)
from uvm.core.validation import assert_finite
from uvm.geometry.core import (
    PIXEL_CONVENTION,
    Contour2D,
    CoordinateFrame,
    PhysicalUnit,
    Point2D,
    Polygon2D,
    parse_physical_unit,
    validate_image_size_hw,
)

_MIN_DETERMINANT: float = 1e-12
_MAX_HOMOGRAPHY_COND: float = 1e10
_ORTHONORMAL_TOL: float = 1e-7
_MIN_HOMOGENEOUS_W: float = 1e-9


def _validate_matrix_3x3(raw: Any, *, label: str) -> tuple[tuple[float, ...], ...]:
    if isinstance(raw, torch.Tensor):
        if raw.ndim != 2 or raw.shape != (3, 3):
            raise UVMShapeError(f"{label} must have shape (3, 3), got {tuple(raw.shape)}.")
        if not raw.is_floating_point():
            raise UVMDataValidationError(f"{label} must have floating dtype, got {raw.dtype}.")
        assert_finite(raw, name=label)
        arr = raw.to(dtype=torch.float64).tolist()
        return tuple(tuple(float(v) for v in row) for row in arr)

    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) != 3:
        raise UVMConfigError(f"{label} must be a 3x3 sequence or tensor.")
    rows: list[tuple[float, ...]] = []
    for r_idx, row in enumerate(raw):
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence) or len(row) != 3:
            raise UVMConfigError(f"{label}[{r_idx}] must have length 3.")
        rows.append(
            tuple(
                validate_finite_float(row[c_idx], f"{label}[{r_idx}][{c_idx}]")
                for c_idx in range(3)
            )
        )
    return tuple(rows)


def _validate_vector_3(raw: Any, *, label: str) -> tuple[float, float, float]:
    if isinstance(raw, torch.Tensor):
        if raw.ndim != 1 or raw.shape != (3,):
            raise UVMShapeError(f"{label} must have shape (3,), got {tuple(raw.shape)}.")
        if not raw.is_floating_point():
            raise UVMDataValidationError(f"{label} must have floating dtype, got {raw.dtype}.")
        assert_finite(raw, name=label)
        vals = [float(v) for v in raw.to(dtype=torch.float64).tolist()]
        return (vals[0], vals[1], vals[2])

    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or len(raw) != 3:
        raise UVMConfigError(f"{label} must be a 3-element sequence or tensor.")
    return (
        validate_finite_float(raw[0], f"{label}[0]"),
        validate_finite_float(raw[1], f"{label}[1]"),
        validate_finite_float(raw[2], f"{label}[2]"),
    )


def _validate_xy_tensor(points: torch.Tensor, *, label: str) -> torch.Tensor:
    if not isinstance(points, torch.Tensor):
        raise UVMShapeError(f"{label} must be a torch.Tensor, got {type(points).__name__}.")
    if points.ndim != 2 or points.shape[1] != 2:
        raise UVMShapeError(f"{label} must have shape (N, 2), got {tuple(points.shape)}.")
    if not points.is_floating_point():
        raise UVMDataValidationError(f"{label} must have floating dtype, got {points.dtype}.")
    assert_finite(points, name=label)
    return points.to(dtype=torch.float64)


def _validate_hex_hash(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise UVMConfigError(f"{label} must be a 64-char SHA-256 hex digest.")
    try:
        int(value, 16)
    except ValueError as exc:
        raise UVMConfigError(f"{label} must be valid hex, got {value!r}.") from exc
    return value


def _apply_homography(
    mat: torch.Tensor,
    pts_xy: torch.Tensor,
    *,
    label: str,
    require_positive_w: bool = False,
) -> torch.Tensor:
    ones = torch.ones((pts_xy.shape[0], 1), dtype=torch.float64, device=pts_xy.device)
    hom = torch.cat([pts_xy, ones], dim=1)
    proj = hom @ mat.T
    w = proj[:, 2]
    if require_positive_w and bool((w <= 0.0).any().item()):
        raise UVMNumericalError(
            f"{label}: ray-plane intersection lies behind camera (depth/scale <= 0)."
        )
    if bool((w.abs() <= _MIN_HOMOGENEOUS_W).any().item()):
        raise UVMNumericalError(
            f"{label}: homogeneous coordinate |w| <= {_MIN_HOMOGENEOUS_W} (point near horizon)."
        )
    out = proj[:, :2] / w.unsqueeze(1)
    assert_finite(out, name=label)
    return out


@dataclass(frozen=True)
class CameraCalibration:
    """Camera intrinsics and Brown-Conrady lens distortion (no physical plane scale).

    Note:
        Camera intrinsics alone map between distorted pixel coordinates and undistorted
        normalized camera rays ``(x_n, y_n)`` (or undistorted pixel coordinates). Physical
        metric measurement requires pairing with ``PlanePose`` or using ``ScaleCalibration``
        / ``PlanarCalibration``.
    """

    fx: float
    fy: float
    cx: float
    cy: float
    image_size_hw: tuple[int, int]
    k1: float = 0.0
    k2: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    k3: float = 0.0
    max_distortion_radius: float = 2.0
    undistort_max_iters: int = 30
    undistort_tol_px: float = 1e-11
    calibration_version: int = 1
    pixel_convention: str = PIXEL_CONVENTION
    calibration_hash: str = field(init=False)

    def __post_init__(self) -> None:
        fx = validate_finite_float(
            self.fx, "CameraCalibration.fx", min_value=0.0, strictly_greater=True
        )
        fy = validate_finite_float(
            self.fy, "CameraCalibration.fy", min_value=0.0, strictly_greater=True
        )
        cx = validate_finite_float(self.cx, "CameraCalibration.cx")
        cy = validate_finite_float(self.cy, "CameraCalibration.cy")
        hw = validate_image_size_hw(self.image_size_hw, label="CameraCalibration.image_size_hw")
        k1 = validate_finite_float(self.k1, "CameraCalibration.k1")
        k2 = validate_finite_float(self.k2, "CameraCalibration.k2")
        p1 = validate_finite_float(self.p1, "CameraCalibration.p1")
        p2 = validate_finite_float(self.p2, "CameraCalibration.p2")
        k3 = validate_finite_float(self.k3, "CameraCalibration.k3")
        max_r = validate_finite_float(
            self.max_distortion_radius,
            "CameraCalibration.max_distortion_radius",
            min_value=0.0,
            strictly_greater=True,
        )
        max_it = validate_positive_int(
            self.undistort_max_iters, "CameraCalibration.undistort_max_iters"
        )
        tol_px = validate_finite_float(
            self.undistort_tol_px,
            "CameraCalibration.undistort_tol_px",
            min_value=0.0,
            strictly_greater=True,
        )
        ver = validate_positive_int(
            self.calibration_version, "CameraCalibration.calibration_version"
        )
        if self.pixel_convention != PIXEL_CONVENTION:
            raise UVMConfigError(
                f"Unsupported pixel_convention {self.pixel_convention!r}; "
                f"expected {PIXEL_CONVENTION!r}."
            )
        object.__setattr__(self, "fx", fx)
        object.__setattr__(self, "fy", fy)
        object.__setattr__(self, "cx", cx)
        object.__setattr__(self, "cy", cy)
        object.__setattr__(self, "image_size_hw", hw)
        object.__setattr__(self, "k1", k1)
        object.__setattr__(self, "k2", k2)
        object.__setattr__(self, "p1", p1)
        object.__setattr__(self, "p2", p2)
        object.__setattr__(self, "k3", k3)
        object.__setattr__(self, "max_distortion_radius", max_r)
        object.__setattr__(self, "undistort_max_iters", max_it)
        object.__setattr__(self, "undistort_tol_px", tol_px)
        object.__setattr__(self, "calibration_version", ver)
        object.__setattr__(
            self,
            "calibration_hash",
            canonical_json_sha256(self._canonical_payload(), label="CameraCalibration"),
        )

    def _canonical_payload(self) -> dict[str, Any]:
        return {
            "model_type": "camera_pinhole_brown_conrady",
            "calibration_version": self.calibration_version,
            "pixel_convention": self.pixel_convention,
            "image_size_hw": list(self.image_size_hw),
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "k1": self.k1,
            "k2": self.k2,
            "p1": self.p1,
            "p2": self.p2,
            "k3": self.k3,
            "max_distortion_radius": self.max_distortion_radius,
            "undistort_max_iters": self.undistort_max_iters,
            "undistort_tol_px": self.undistort_tol_px,
        }

    def validate_image_size(self, image_size_hw: tuple[int, int]) -> None:
        """Reject any image dimensions that do not exactly match ``self.image_size_hw``."""
        hw = validate_image_size_hw(image_size_hw, label="image_size_hw")
        if hw != self.image_size_hw:
            raise UVMDataValidationError(
                f"CameraCalibration image_size_hw mismatch: expected {self.image_size_hw}, "
                f"got {hw}. Resized, cropped, or padded images must not reuse the calibration."
            )

    def pixel_frame(self) -> CoordinateFrame:
        """Return the ``IMAGE_PIXEL`` frame bound to ``self.image_size_hw``."""
        return CoordinateFrame.image_pixel(image_size_hw=self.image_size_hw)

    def _distort_normalized_and_jacobian(
        self, x_n: torch.Tensor, y_n: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r2 = x_n * x_n + y_n * y_n
        r4 = r2 * r2
        r6 = r4 * r2
        radial = 1.0 + self.k1 * r2 + self.k2 * r4 + self.k3 * r6
        dradial_dr2 = self.k1 + 2.0 * self.k2 * r2 + 3.0 * self.k3 * r4

        x_d = x_n * radial + 2.0 * self.p1 * x_n * y_n + self.p2 * (r2 + 2.0 * x_n * x_n)
        y_d = y_n * radial + self.p1 * (r2 + 2.0 * y_n * y_n) + 2.0 * self.p2 * x_n * y_n

        dx_dx = radial + 2.0 * x_n * x_n * dradial_dr2 + 2.0 * self.p1 * y_n + 6.0 * self.p2 * x_n
        dx_dy = 2.0 * x_n * y_n * dradial_dr2 + 2.0 * self.p1 * x_n + 2.0 * self.p2 * y_n
        dy_dx = dx_dy
        dy_dy = radial + 2.0 * y_n * y_n * dradial_dr2 + 6.0 * self.p1 * y_n + 2.0 * self.p2 * x_n
        return x_d, y_d, dx_dx, dx_dy, dy_dx, dy_dy

    def distort_from_normalized(self, normalized_xy: torch.Tensor) -> torch.Tensor:
        """Map ``(N, 2)`` undistorted normalized rays ``(x_n, y_n)`` to raw pixel coords."""
        pts = _validate_xy_tensor(normalized_xy, label="normalized_xy")
        if pts.shape[0] == 0:
            return pts.clone()
        x_n = pts[:, 0]
        y_n = pts[:, 1]
        r = torch.sqrt(x_n * x_n + y_n * y_n)
        if bool((r > self.max_distortion_radius).any().item()):
            raise UVMNumericalError(
                f"Normalized radius exceeds max_distortion_radius={self.max_distortion_radius}."
            )
        x_d, y_d, _, _, _, _ = self._distort_normalized_and_jacobian(x_n, y_n)
        out = torch.stack([self.fx * x_d + self.cx, self.fy * y_d + self.cy], dim=1)
        assert_finite(out, name="distort_from_normalized")
        return out

    def undistort_to_normalized(
        self,
        distorted_pixels_xy: torch.Tensor,
        *,
        image_size_hw: tuple[int, int],
    ) -> torch.Tensor:
        """Invert Brown-Conrady distortion via damped Newton-Raphson in ``float64``."""
        self.validate_image_size(image_size_hw)
        pts = _validate_xy_tensor(distorted_pixels_xy, label="distorted_pixels_xy")
        if pts.shape[0] == 0:
            return pts.clone()
        target_xd = (pts[:, 0] - self.cx) / self.fx
        target_yd = (pts[:, 1] - self.cy) / self.fy

        if (
            self.k1 == 0.0
            and self.k2 == 0.0
            and self.p1 == 0.0
            and self.p2 == 0.0
            and self.k3 == 0.0
        ):
            r = torch.sqrt(target_xd * target_xd + target_yd * target_yd)
            if bool((r > self.max_distortion_radius).any().item()):
                raise UVMNumericalError(
                    f"Normalized radius exceeds max_distortion_radius={self.max_distortion_radius}."
                )
            return torch.stack([target_xd, target_yd], dim=1)

        x_n = target_xd.clone()
        y_n = target_yd.clone()
        search_limit = 2.0 * self.max_distortion_radius

        for _ in range(self.undistort_max_iters):
            x_d, y_d, j00, j01, j10, j11 = self._distort_normalized_and_jacobian(x_n, y_n)
            res_x = x_d - target_xd
            res_y = y_d - target_yd
            err_px = torch.sqrt((res_x * self.fx) ** 2 + (res_y * self.fy) ** 2)
            active = err_px > self.undistort_tol_px
            if not bool(active.any().item()):
                r_sol = torch.sqrt(x_n * x_n + y_n * y_n)
                if bool((r_sol > self.max_distortion_radius).any().item()):
                    raise UVMNumericalError(
                        "Brown-Conrady solution exceeds supported domain "
                        f"(r > max_distortion_radius={self.max_distortion_radius})."
                    )
                out = torch.stack([x_n, y_n], dim=1)
                assert_finite(out, name="undistort_to_normalized")
                return out

            det = j00 * j11 - j01 * j10
            if bool((det[active].abs() <= _MIN_DETERMINANT).any().item()):
                raise UVMNumericalError(
                    "Singular Jacobian encountered during Brown-Conrady distortion inversion."
                )
            step_x = torch.where(active, (j11 * res_x - j01 * res_y) / det, 0.0)
            step_y = torch.where(active, (-j10 * res_x + j00 * res_y) / det, 0.0)
            if not bool(
                torch.isfinite(step_x).all().item() and torch.isfinite(step_y).all().item()
            ):
                raise UVMNumericalError("Non-finite Newton step in Brown-Conrady inversion.")

            # Backtracking line search: accept damped step only when Euclidean error decreases.
            remaining = active.clone()
            next_x = x_n.clone()
            next_y = y_n.clone()
            for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
                if not bool(remaining.any().item()):
                    break
                cand_x = x_n - alpha * step_x
                cand_y = y_n - alpha * step_y
                cand_xd, cand_yd, _, _, _, _ = self._distort_normalized_and_jacobian(
                    cand_x, cand_y
                )
                cand_err = torch.sqrt(
                    ((cand_xd - target_xd) * self.fx) ** 2
                    + ((cand_yd - target_yd) * self.fy) ** 2
                )
                cand_r = torch.sqrt(cand_x * cand_x + cand_y * cand_y)
                accept = remaining & (cand_err < err_px) & (cand_r <= search_limit)
                if bool(accept.any().item()):
                    next_x = torch.where(accept, cand_x, next_x)
                    next_y = torch.where(accept, cand_y, next_y)
                    remaining = remaining & ~accept

            if bool(remaining.any().item()):
                raise UVMNumericalError(
                    "Brown-Conrady damped Newton step failed to decrease pixel residual."
                )
            x_n = next_x
            y_n = next_y

        # Final convergence check using the exact same Euclidean pixel residual criterion.
        x_d, y_d, _, _, _, _ = self._distort_normalized_and_jacobian(x_n, y_n)
        err_px = torch.sqrt(((x_d - target_xd) * self.fx) ** 2 + ((y_d - target_yd) * self.fy) ** 2)
        if bool((err_px <= self.undistort_tol_px).all().item()):
            r_sol = torch.sqrt(x_n * x_n + y_n * y_n)
            if bool((r_sol > self.max_distortion_radius).any().item()):
                raise UVMNumericalError(
                    "Brown-Conrady solution exceeds supported domain "
                    f"(r > max_distortion_radius={self.max_distortion_radius})."
                )
            out = torch.stack([x_n, y_n], dim=1)
            assert_finite(out, name="undistort_to_normalized")
            return out
        raise UVMNumericalError(
            f"Brown-Conrady distortion inversion failed to converge within "
            f"{self.undistort_max_iters} iterations (tol={self.undistort_tol_px} px)."
        )

    def undistort_pixels(
        self,
        distorted_pixels_xy: torch.Tensor,
        *,
        image_size_hw: tuple[int, int],
    ) -> torch.Tensor:
        """Map ``(N, 2)`` raw distorted pixel coordinates to undistorted pixel coordinates."""
        norm_xy = self.undistort_to_normalized(distorted_pixels_xy, image_size_hw=image_size_hw)
        return torch.stack(
            [self.fx * norm_xy[:, 0] + self.cx, self.fy * norm_xy[:, 1] + self.cy], dim=1
        )

    def distort_pixels(
        self,
        undistorted_pixels_xy: torch.Tensor,
        *,
        image_size_hw: tuple[int, int],
    ) -> torch.Tensor:
        """Map ``(N, 2)`` undistorted pixel coordinates to raw distorted pixel coordinates."""
        self.validate_image_size(image_size_hw)
        pts = _validate_xy_tensor(undistorted_pixels_xy, label="undistorted_pixels_xy")
        norm_xy = torch.stack(
            [(pts[:, 0] - self.cx) / self.fx, (pts[:, 1] - self.cy) / self.fy], dim=1
        )
        return self.distort_from_normalized(norm_xy)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary including ``calibration_hash``."""
        payload = self._canonical_payload()
        payload["calibration_hash"] = self.calibration_hash
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CameraCalibration:
        """Deserialize and verify ``calibration_hash`` of a ``CameraCalibration`` payload."""
        if not isinstance(payload, Mapping):
            raise UVMConfigError(
                f"CameraCalibration payload must be Mapping, got {type(payload).__name__}."
            )
        if payload.get("model_type") != "camera_pinhole_brown_conrady":
            raise UVMConfigError(
                f"Unexpected CameraCalibration model_type: {payload.get('model_type')!r}."
            )
        expected_hash = _validate_hex_hash(
            payload.get("calibration_hash"), "CameraCalibration.calibration_hash"
        )
        obj = cls(
            fx=payload["fx"],
            fy=payload["fy"],
            cx=payload["cx"],
            cy=payload["cy"],
            image_size_hw=payload["image_size_hw"],
            k1=payload.get("k1", 0.0),
            k2=payload.get("k2", 0.0),
            p1=payload.get("p1", 0.0),
            p2=payload.get("p2", 0.0),
            k3=payload.get("k3", 0.0),
            max_distortion_radius=payload.get("max_distortion_radius", 2.0),
            undistort_max_iters=payload.get("undistort_max_iters", 30),
            undistort_tol_px=payload.get("undistort_tol_px", 1e-11),
            calibration_version=payload.get("calibration_version", 1),
            pixel_convention=payload.get("pixel_convention", PIXEL_CONVENTION),
        )
        if obj.calibration_hash != expected_hash:
            raise UVMConfigError(
                f"CameraCalibration hash mismatch: expected {expected_hash!r}, "
                f"got {obj.calibration_hash!r}."
            )
        return obj


@dataclass(frozen=True)
class PlanePose:
    """Rigid pose ``(R, t)`` mapping physical plane ``Z_p = 0`` points into camera space."""

    plane_id: str
    unit: PhysicalUnit
    rotation_matrix: tuple[tuple[float, ...], ...]
    translation_vector: tuple[float, float, float]
    pose_version: int = 1
    pose_hash: str = field(init=False)

    def __post_init__(self) -> None:
        cleaned_plane = validate_non_empty_str(self.plane_id, "PlanePose.plane_id")
        parsed_unit = parse_physical_unit(self.unit)
        r_tuple = _validate_matrix_3x3(self.rotation_matrix, label="PlanePose.rotation_matrix")
        t_tuple = _validate_vector_3(self.translation_vector, label="PlanePose.translation_vector")
        ver = validate_positive_int(self.pose_version, "PlanePose.pose_version")

        r_mat = torch.tensor(r_tuple, dtype=torch.float64)
        ortho_err = float((r_mat.T @ r_mat - torch.eye(3, dtype=torch.float64)).abs().max().item())
        det_r = float(torch.linalg.det(r_mat).item())
        if ortho_err > _ORTHONORMAL_TOL or abs(det_r - 1.0) > _ORTHONORMAL_TOL:
            raise UVMConfigError(
                f"PlanePose.rotation_matrix must be proper orthonormal (ortho_err={ortho_err:.2e}, "
                f"det={det_r:.6f})."
            )

        # Induced planar homography [r1, r2, t] must be invertible (plane not edge-on to camera).
        h_norm = torch.stack(
            [r_mat[:, 0], r_mat[:, 1], torch.tensor(t_tuple, dtype=torch.float64)], dim=1
        )
        det_h = float(torch.linalg.det(h_norm).item())
        if abs(det_h) <= _MIN_DETERMINANT:
            raise UVMConfigError(
                "PlanePose is degenerate: measurement plane passes through camera optical center."
            )

        object.__setattr__(self, "plane_id", cleaned_plane)
        object.__setattr__(self, "unit", parsed_unit)
        object.__setattr__(self, "rotation_matrix", r_tuple)
        object.__setattr__(self, "translation_vector", t_tuple)
        object.__setattr__(self, "pose_version", ver)
        object.__setattr__(
            self,
            "pose_hash",
            canonical_json_sha256(self._canonical_payload(), label="PlanePose"),
        )

    def _canonical_payload(self) -> dict[str, Any]:
        return {
            "model_type": "plane_pose",
            "pose_version": self.pose_version,
            "plane_id": self.plane_id,
            "unit": self.unit.value,
            "rotation_matrix": [list(row) for row in self.rotation_matrix],
            "translation_vector": list(self.translation_vector),
        }

    def induced_homography_plane_to_normalized(self) -> torch.Tensor:
        """Return ``(3, 3)`` ``float64`` homography ``[r1, r2, t]`` (plane -> normalized ray)."""
        r_mat = torch.tensor(self.rotation_matrix, dtype=torch.float64)
        t_vec = torch.tensor(self.translation_vector, dtype=torch.float64)
        return torch.stack([r_mat[:, 0], r_mat[:, 1], t_vec], dim=1)

    def physical_frame(self, camera: CameraCalibration) -> CoordinateFrame:
        """Return the ``PHYSICAL_PLANE`` frame bound to this pose and ``camera``."""
        if not isinstance(camera, CameraCalibration):
            raise UVMConfigError(f"Expected CameraCalibration, got {type(camera).__name__}.")
        combined_hash = canonical_json_sha256(
            {"camera_hash": camera.calibration_hash, "pose_hash": self.pose_hash},
            label="CameraPlaneFrame",
        )
        return CoordinateFrame.physical_plane(
            self.unit, self.plane_id, calibration_hash=combined_hash
        )

    def pixel_to_physical(
        self,
        camera: CameraCalibration,
        pixels_xy: torch.Tensor,
        *,
        image_size_hw: tuple[int, int],
    ) -> torch.Tensor:
        """Map ``(N, 2)`` raw pixels -> undistort -> ray-plane intersection in ``self.unit``."""
        if not isinstance(camera, CameraCalibration):
            raise UVMConfigError(f"Expected CameraCalibration, got {type(camera).__name__}.")
        norm_xy = camera.undistort_to_normalized(pixels_xy, image_size_hw=image_size_hw)
        if norm_xy.shape[0] == 0:
            return norm_xy
        h_inv = torch.linalg.inv(self.induced_homography_plane_to_normalized())
        return _apply_homography(
            h_inv,
            norm_xy,
            label="PlanePose.pixel_to_physical",
            require_positive_w=True,
        )

    def physical_to_pixel(
        self,
        camera: CameraCalibration,
        physical_xy: torch.Tensor,
    ) -> torch.Tensor:
        """Map ``(N, 2)`` physical plane coordinates -> camera ray -> distorted pixels."""
        if not isinstance(camera, CameraCalibration):
            raise UVMConfigError(f"Expected CameraCalibration, got {type(camera).__name__}.")
        pts = _validate_xy_tensor(physical_xy, label="physical_xy")
        if pts.shape[0] == 0:
            return pts
        h_norm = self.induced_homography_plane_to_normalized()
        norm_xy = _apply_homography(
            h_norm,
            pts,
            label="PlanePose.physical_to_pixel",
            require_positive_w=True,
        )
        return camera.distort_from_normalized(norm_xy)

    def to_dict(self) -> dict[str, Any]:
        payload = self._canonical_payload()
        payload["pose_hash"] = self.pose_hash
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PlanePose:
        if not isinstance(payload, Mapping):
            raise UVMConfigError(
                f"PlanePose payload must be Mapping, got {type(payload).__name__}."
            )
        if payload.get("model_type") != "plane_pose":
            raise UVMConfigError(f"Unexpected PlanePose model_type: {payload.get('model_type')!r}.")
        expected_hash = _validate_hex_hash(payload.get("pose_hash"), "PlanePose.pose_hash")
        obj = cls(
            plane_id=payload["plane_id"],
            unit=payload["unit"],
            rotation_matrix=payload["rotation_matrix"],
            translation_vector=payload["translation_vector"],
            pose_version=payload.get("pose_version", 1),
        )
        if obj.pose_hash != expected_hash:
            raise UVMConfigError(
                f"PlanePose hash mismatch: expected {expected_hash!r}, got {obj.pose_hash!r}."
            )
        return obj


class _BasePlaneCalibration:
    """Shared frame-aware conversion helpers for ``ScaleCalibration`` and ``PlanarCalibration``."""

    image_size_hw: tuple[int, int]
    unit: PhysicalUnit
    plane_id: str
    calibration_hash: str

    def validate_image_size(self, image_size_hw: tuple[int, int]) -> None:
        hw = validate_image_size_hw(image_size_hw, label="image_size_hw")
        if hw != self.image_size_hw:
            raise UVMDataValidationError(
                f"{type(self).__name__} image_size_hw mismatch: expected {self.image_size_hw}, "
                f"got {hw}. Transformed images must not reuse the original calibration."
            )

    def pixel_frame(self) -> CoordinateFrame:
        return CoordinateFrame.image_pixel(image_size_hw=self.image_size_hw)

    def physical_frame(self) -> CoordinateFrame:
        return CoordinateFrame.physical_plane(
            self.unit, self.plane_id, calibration_hash=self.calibration_hash
        )

    def _pixel_to_physical_tensor(self, pixels_xy: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _physical_to_pixel_tensor(self, physical_xy: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @overload
    def pixel_to_physical(
        self, value: torch.Tensor, *, image_size_hw: tuple[int, int]
    ) -> torch.Tensor: ...
    @overload
    def pixel_to_physical(
        self, value: Point2D, *, image_size_hw: tuple[int, int] | None = None
    ) -> Point2D: ...
    @overload
    def pixel_to_physical(
        self, value: Contour2D, *, image_size_hw: tuple[int, int] | None = None
    ) -> Contour2D: ...
    @overload
    def pixel_to_physical(
        self, value: Polygon2D, *, image_size_hw: tuple[int, int] | None = None
    ) -> Polygon2D: ...

    def pixel_to_physical(
        self,
        value: torch.Tensor | Point2D | Contour2D | Polygon2D,
        *,
        image_size_hw: tuple[int, int] | None = None,
    ) -> torch.Tensor | Point2D | Contour2D | Polygon2D:
        """Transform ``IMAGE_PIXEL`` tensor or primitive into calibrated ``PHYSICAL_PLANE``.

        Note:
            Equal-dimension transforms (e.g. crop+resize back to ``(H, W)``, flips)
            cannot be detected from ``image_size_hw`` alone without external transform-lineage
            tracking; callers must not reuse a calibration across transformed images.
        """
        if isinstance(value, torch.Tensor):
            if image_size_hw is None:
                raise UVMConfigError(
                    f"{type(self).__name__}.pixel_to_physical requires image_size_hw "
                    "for raw pixel tensors."
                )
            self.validate_image_size(image_size_hw)
            return self._pixel_to_physical_tensor(value)
        if isinstance(value, (Point2D, Contour2D, Polygon2D)):
            if value.frame.image_size_hw is None:
                raise UVMDataValidationError(
                    f"{type(self).__name__}.pixel_to_physical requires CoordinateFrame."
                    "image_size_hw on IMAGE_PIXEL primitives."
                )
            self.pixel_frame().require_compatible(value.frame, context="pixel_to_physical")
            if image_size_hw is not None:
                self.validate_image_size(image_size_hw)
            if isinstance(value, Point2D):
                out = self._pixel_to_physical_tensor(value.as_tensor().unsqueeze(0))
                return Point2D(
                    float(out[0, 0].item()), float(out[0, 1].item()), self.physical_frame()
                )
            if isinstance(value, Contour2D):
                out = self._pixel_to_physical_tensor(value.points)
                return Contour2D(out, closed=value.closed, frame=self.physical_frame())
            out = self._pixel_to_physical_tensor(value.vertices)
            return Polygon2D(out, frame=self.physical_frame())
        raise UVMConfigError(
            f"Unsupported input type for pixel_to_physical: {type(value).__name__}."
        )

    @overload
    def physical_to_pixel(self, value: torch.Tensor) -> torch.Tensor: ...
    @overload
    def physical_to_pixel(self, value: Point2D) -> Point2D: ...
    @overload
    def physical_to_pixel(self, value: Contour2D) -> Contour2D: ...
    @overload
    def physical_to_pixel(self, value: Polygon2D) -> Polygon2D: ...

    def physical_to_pixel(
        self, value: torch.Tensor | Point2D | Contour2D | Polygon2D
    ) -> torch.Tensor | Point2D | Contour2D | Polygon2D:
        """Transform ``PHYSICAL_PLANE`` tensor or primitive back into ``IMAGE_PIXEL``."""
        if isinstance(value, torch.Tensor):
            return self._physical_to_pixel_tensor(value)
        if isinstance(value, Point2D):
            self.physical_frame().require_compatible(value.frame, context="physical_to_pixel")
            out = self._physical_to_pixel_tensor(value.as_tensor().unsqueeze(0))
            return Point2D(float(out[0, 0].item()), float(out[0, 1].item()), self.pixel_frame())
        if isinstance(value, Contour2D):
            self.physical_frame().require_compatible(value.frame, context="physical_to_pixel")
            out = self._physical_to_pixel_tensor(value.points)
            return Contour2D(out, closed=value.closed, frame=self.pixel_frame())
        if isinstance(value, Polygon2D):
            self.physical_frame().require_compatible(value.frame, context="physical_to_pixel")
            out = self._physical_to_pixel_tensor(value.vertices)
            return Polygon2D(out, frame=self.pixel_frame())
        raise UVMConfigError(
            f"Unsupported input type for physical_to_pixel: {type(value).__name__}."
        )


@dataclass(frozen=True)
class ScaleCalibration(_BasePlaneCalibration):
    """Fixed-plane pixel-to-physical scale (``unit / pixel``) with explicit assumptions.

    Assumptions:
        The measurement plane is fronto-parallel to the image sensor at a fixed working
        distance. If ``camera_calibration`` is ``None``, lens distortion is assumed
        negligible or already removed; otherwise distortion is removed before scaling.
    """

    plane_id: str
    unit: PhysicalUnit
    scale_x: float
    scale_y: float
    image_size_hw: tuple[int, int]
    origin_px: tuple[float, float] = (0.0, 0.0)
    camera_calibration: CameraCalibration | None = None
    calibration_version: int = 1
    pixel_convention: str = PIXEL_CONVENTION
    calibration_hash: str = field(init=False)

    def __post_init__(self) -> None:
        cleaned_plane = validate_non_empty_str(self.plane_id, "ScaleCalibration.plane_id")
        parsed_unit = parse_physical_unit(self.unit)
        sx = validate_finite_float(
            self.scale_x, "ScaleCalibration.scale_x", min_value=0.0, strictly_greater=True
        )
        sy = validate_finite_float(
            self.scale_y, "ScaleCalibration.scale_y", min_value=0.0, strictly_greater=True
        )
        hw = validate_image_size_hw(self.image_size_hw, label="ScaleCalibration.image_size_hw")
        if (
            isinstance(self.origin_px, (str, bytes))
            or not isinstance(self.origin_px, Sequence)
            or len(self.origin_px) != 2
        ):
            raise UVMConfigError("ScaleCalibration.origin_px must be a 2-element (x, y) sequence.")
        ox = validate_finite_float(self.origin_px[0], "ScaleCalibration.origin_px[0]")
        oy = validate_finite_float(self.origin_px[1], "ScaleCalibration.origin_px[1]")
        if self.camera_calibration is not None:
            if not isinstance(self.camera_calibration, CameraCalibration):
                raise UVMConfigError(
                    "ScaleCalibration.camera_calibration must be CameraCalibration or None."
                )
            self.camera_calibration.validate_image_size(hw)
        ver = validate_positive_int(
            self.calibration_version, "ScaleCalibration.calibration_version"
        )
        if self.pixel_convention != PIXEL_CONVENTION:
            raise UVMConfigError(f"Unsupported pixel_convention {self.pixel_convention!r}.")

        object.__setattr__(self, "plane_id", cleaned_plane)
        object.__setattr__(self, "unit", parsed_unit)
        object.__setattr__(self, "scale_x", sx)
        object.__setattr__(self, "scale_y", sy)
        object.__setattr__(self, "image_size_hw", hw)
        object.__setattr__(self, "origin_px", (ox, oy))
        object.__setattr__(self, "calibration_version", ver)
        object.__setattr__(
            self,
            "calibration_hash",
            canonical_json_sha256(self._canonical_payload(), label="ScaleCalibration"),
        )

    def _canonical_payload(self) -> dict[str, Any]:
        return {
            "model_type": "fixed_plane_scale",
            "calibration_version": self.calibration_version,
            "pixel_convention": self.pixel_convention,
            "plane_id": self.plane_id,
            "unit": self.unit.value,
            "image_size_hw": list(self.image_size_hw),
            "scale_x": self.scale_x,
            "scale_y": self.scale_y,
            "origin_px": list(self.origin_px),
            "camera_calibration": (
                self.camera_calibration.to_dict() if self.camera_calibration is not None else None
            ),
        }

    def _pixel_to_physical_tensor(self, pixels_xy: torch.Tensor) -> torch.Tensor:
        pts = _validate_xy_tensor(pixels_xy, label="pixels_xy")
        if pts.shape[0] == 0:
            return pts
        undist = (
            self.camera_calibration.undistort_pixels(pts, image_size_hw=self.image_size_hw)
            if self.camera_calibration is not None
            else pts
        )
        return torch.stack(
            [
                (undist[:, 0] - self.origin_px[0]) * self.scale_x,
                (undist[:, 1] - self.origin_px[1]) * self.scale_y,
            ],
            dim=1,
        )

    def _physical_to_pixel_tensor(self, physical_xy: torch.Tensor) -> torch.Tensor:
        pts = _validate_xy_tensor(physical_xy, label="physical_xy")
        if pts.shape[0] == 0:
            return pts
        undist = torch.stack(
            [
                pts[:, 0] / self.scale_x + self.origin_px[0],
                pts[:, 1] / self.scale_y + self.origin_px[1],
            ],
            dim=1,
        )
        return (
            self.camera_calibration.distort_pixels(undist, image_size_hw=self.image_size_hw)
            if self.camera_calibration is not None
            else undist
        )

    def to_dict(self) -> dict[str, Any]:
        payload = self._canonical_payload()
        payload["calibration_hash"] = self.calibration_hash
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ScaleCalibration:
        if not isinstance(payload, Mapping):
            raise UVMConfigError(
                f"ScaleCalibration payload must be Mapping, got {type(payload).__name__}."
            )
        if payload.get("model_type") != "fixed_plane_scale":
            raise UVMConfigError(
                f"Unexpected ScaleCalibration model_type: {payload.get('model_type')!r}."
            )
        expected_hash = _validate_hex_hash(
            payload.get("calibration_hash"), "ScaleCalibration.calibration_hash"
        )
        raw_cam = payload.get("camera_calibration")
        cam = CameraCalibration.from_dict(raw_cam) if raw_cam is not None else None
        obj = cls(
            plane_id=payload["plane_id"],
            unit=payload["unit"],
            scale_x=payload["scale_x"],
            scale_y=payload["scale_y"],
            image_size_hw=payload["image_size_hw"],
            origin_px=payload.get("origin_px", (0.0, 0.0)),
            camera_calibration=cam,
            calibration_version=payload.get("calibration_version", 1),
            pixel_convention=payload.get("pixel_convention", PIXEL_CONVENTION),
        )
        if obj.calibration_hash != expected_hash:
            raise UVMConfigError(
                f"ScaleCalibration hash mismatch: expected {expected_hash!r}, "
                f"got {obj.calibration_hash!r}."
            )
        return obj


@dataclass(frozen=True)
class PlanarCalibration(_BasePlaneCalibration):
    """Pixel-to-physical-plane ``3x3`` projective homography (with optional undistortion)."""

    plane_id: str
    unit: PhysicalUnit
    homography_px_to_plane: tuple[tuple[float, ...], ...]
    image_size_hw: tuple[int, int]
    camera_calibration: CameraCalibration | None = None
    calibration_version: int = 1
    pixel_convention: str = PIXEL_CONVENTION
    calibration_hash: str = field(init=False)

    def __post_init__(self) -> None:
        cleaned_plane = validate_non_empty_str(self.plane_id, "PlanarCalibration.plane_id")
        parsed_unit = parse_physical_unit(self.unit)
        h_tuple = _validate_matrix_3x3(
            self.homography_px_to_plane, label="PlanarCalibration.homography_px_to_plane"
        )
        hw = validate_image_size_hw(self.image_size_hw, label="PlanarCalibration.image_size_hw")
        h_mat = torch.tensor(h_tuple, dtype=torch.float64)
        det_h = float(torch.linalg.det(h_mat).item())
        cond_h = float(torch.linalg.cond(h_mat).item())
        if abs(det_h) <= _MIN_DETERMINANT or cond_h > _MAX_HOMOGRAPHY_COND:
            raise UVMConfigError(
                f"PlanarCalibration homography is singular or ill-conditioned "
                f"(det={det_h:.3e}, cond={cond_h:.3e})."
            )
        if self.camera_calibration is not None:
            if not isinstance(self.camera_calibration, CameraCalibration):
                raise UVMConfigError(
                    "PlanarCalibration.camera_calibration must be CameraCalibration or None."
                )
            self.camera_calibration.validate_image_size(hw)
        ver = validate_positive_int(
            self.calibration_version, "PlanarCalibration.calibration_version"
        )
        if self.pixel_convention != PIXEL_CONVENTION:
            raise UVMConfigError(f"Unsupported pixel_convention {self.pixel_convention!r}.")

        object.__setattr__(self, "plane_id", cleaned_plane)
        object.__setattr__(self, "unit", parsed_unit)
        object.__setattr__(self, "homography_px_to_plane", h_tuple)
        object.__setattr__(self, "image_size_hw", hw)
        object.__setattr__(self, "calibration_version", ver)
        object.__setattr__(
            self,
            "calibration_hash",
            canonical_json_sha256(self._canonical_payload(), label="PlanarCalibration"),
        )

    def _canonical_payload(self) -> dict[str, Any]:
        return {
            "model_type": "planar_homography",
            "calibration_version": self.calibration_version,
            "pixel_convention": self.pixel_convention,
            "plane_id": self.plane_id,
            "unit": self.unit.value,
            "image_size_hw": list(self.image_size_hw),
            "homography_px_to_plane": [list(row) for row in self.homography_px_to_plane],
            "camera_calibration": (
                self.camera_calibration.to_dict() if self.camera_calibration is not None else None
            ),
        }

    def _pixel_to_physical_tensor(self, pixels_xy: torch.Tensor) -> torch.Tensor:
        pts = _validate_xy_tensor(pixels_xy, label="pixels_xy")
        if pts.shape[0] == 0:
            return pts
        undist = (
            self.camera_calibration.undistort_pixels(pts, image_size_hw=self.image_size_hw)
            if self.camera_calibration is not None
            else pts
        )
        h_mat = torch.tensor(self.homography_px_to_plane, dtype=torch.float64)
        return _apply_homography(h_mat, undist, label="PlanarCalibration.pixel_to_physical")

    def _physical_to_pixel_tensor(self, physical_xy: torch.Tensor) -> torch.Tensor:
        pts = _validate_xy_tensor(physical_xy, label="physical_xy")
        if pts.shape[0] == 0:
            return pts
        h_inv = torch.linalg.inv(torch.tensor(self.homography_px_to_plane, dtype=torch.float64))
        undist = _apply_homography(h_inv, pts, label="PlanarCalibration.physical_to_pixel")
        return (
            self.camera_calibration.distort_pixels(undist, image_size_hw=self.image_size_hw)
            if self.camera_calibration is not None
            else undist
        )

    def to_dict(self) -> dict[str, Any]:
        payload = self._canonical_payload()
        payload["calibration_hash"] = self.calibration_hash
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PlanarCalibration:
        if not isinstance(payload, Mapping):
            raise UVMConfigError(
                f"PlanarCalibration payload must be Mapping, got {type(payload).__name__}."
            )
        if payload.get("model_type") != "planar_homography":
            raise UVMConfigError(
                f"Unexpected PlanarCalibration model_type: {payload.get('model_type')!r}."
            )
        expected_hash = _validate_hex_hash(
            payload.get("calibration_hash"), "PlanarCalibration.calibration_hash"
        )
        raw_cam = payload.get("camera_calibration")
        cam = CameraCalibration.from_dict(raw_cam) if raw_cam is not None else None
        obj = cls(
            plane_id=payload["plane_id"],
            unit=payload["unit"],
            homography_px_to_plane=payload["homography_px_to_plane"],
            image_size_hw=payload["image_size_hw"],
            camera_calibration=cam,
            calibration_version=payload.get("calibration_version", 1),
            pixel_convention=payload.get("pixel_convention", PIXEL_CONVENTION),
        )
        if obj.calibration_hash != expected_hash:
            raise UVMConfigError(
                f"PlanarCalibration hash mismatch: expected {expected_hash!r}, "
                f"got {obj.calibration_hash!r}."
            )
        return obj
