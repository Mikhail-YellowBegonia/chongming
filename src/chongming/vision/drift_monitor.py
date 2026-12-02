"""Main-camera visual rotation drift monitoring and Center epipolar watchdog.

Replaces dedicated auxiliary calibration cameras with two complementary checks:
1. Per-station main-camera static-feature rotation drift estimation using an
   exact depth-invariant 3-DoF pure-rotation solver (2-ray RANSAC + Kabsch SVD)
   backed by a time-of-day anchor bank for illumination robustness.
2. Center-side cross-station epipolar angular residual watchdog that isolates
   a single drifting station from confirmed multi-station 3D tracks.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from chongming.contracts.model import CameraModel, Rotation3x3, StationId, Vec3M
from chongming.vision.extrinsic_calibration import (
    _as_rotation,
    _camera_matrix,
    _rodrigues_exp,
    _undistort_pixels,
)

FloatArray = NDArray[np.float64]
UInt8Array = NDArray[np.uint8]
StationDriftStatus = Literal["insufficient_data", "healthy", "warning", "drifted"]


@dataclass(frozen=True, kw_only=True)
class DriftMonitorConfig:
    """Configuration for main-camera ORB + 3-DoF rotation drift monitoring."""

    max_features: int = 1200
    lowe_ratio: float = 0.78
    min_inliers: int = 18
    ransac_inlier_angle_deg: float = 0.15
    ransac_iterations: int = 250
    max_anchor_bank_size: int = 12
    max_anchor_rmse_deg: float = 0.10
    drift_warn_deg: float = 0.10
    drift_alarm_deg: float = 0.25
    ransac_seed: int = 0

    def validate(self) -> None:
        if self.max_features < 50:
            raise ValueError("max_features must be at least 50")
        if not (0.1 < self.lowe_ratio < 1.0):
            raise ValueError("lowe_ratio must be in (0.1, 1.0)")
        if self.min_inliers < 4:
            raise ValueError("min_inliers must be at least 4")
        if self.ransac_inlier_angle_deg <= 0.0:
            raise ValueError("ransac_inlier_angle_deg must be positive")
        if self.ransac_iterations < 10:
            raise ValueError("ransac_iterations must be at least 10")
        if self.max_anchor_bank_size < 1:
            raise ValueError("max_anchor_bank_size must be at least 1")
        if self.drift_warn_deg <= 0.0 or self.drift_alarm_deg < self.drift_warn_deg:
            raise ValueError("require 0 < drift_warn_deg <= drift_alarm_deg")


@dataclass(frozen=True, kw_only=True)
class DriftAnchor:
    """One illumination/time-of-day static background anchor in the bank."""

    anchor_id: str
    hour_of_day: float | None
    rotation_enu_from_main: Rotation3x3
    unit_rays: FloatArray  # (N, 3) unit vectors in anchor camera frame
    descriptors: UInt8Array  # (N, 32) ORB binary descriptors


@dataclass(frozen=True, kw_only=True)
class DriftEstimate:
    """Estimated 3-DoF rotation drift relative to the calibrated baseline."""

    matched_anchor_id: str
    rotation_enu_from_main: Rotation3x3
    delta_rotation_ref_from_cur: Rotation3x3
    drift_angle_deg: float
    angular_rmse_deg: float
    inlier_count: int
    total_matches: int
    status: StationDriftStatus


def _rotation_angle_deg(rot: FloatArray) -> float:
    cos_val = max(-1.0, min(1.0, (float(np.trace(rot)) - 1.0) * 0.5))
    return math.degrees(math.acos(cos_val))


def _kabsch_so3(src_rays: FloatArray, dst_rays: FloatArray) -> FloatArray:
    """Solve R in SO(3) minimizing sum ||R @ src_i - dst_i||^2."""
    cov = dst_rays.T @ src_rays
    u_mat, _, vt_mat = np.linalg.svd(cov)
    d = np.ones(3, dtype=np.float64)
    if np.linalg.det(u_mat @ vt_mat) < 0.0:
        d[2] = -1.0
    return np.asarray(u_mat @ np.diag(d) @ vt_mat, dtype=np.float64)


def _ray_angular_errors_rad(
    rot: FloatArray, src_rays: FloatArray, dst_rays: FloatArray
) -> FloatArray:
    rotated = src_rays @ rot.T
    dots = np.clip(np.sum(rotated * dst_rays, axis=1), -1.0, 1.0)
    return np.asarray(np.arccos(dots), dtype=np.float64)


def estimate_rotation_drift_from_rays(
    cur_unit_rays: FloatArray,
    ref_unit_rays: FloatArray,
    *,
    inlier_threshold_deg: float = 0.15,
    ransac_iterations: int = 250,
    min_inliers: int = 4,
    seed: int = 0,
) -> tuple[FloatArray, NDArray[np.bool_], float]:
    """Estimate exact 3-DoF rotation R_ref_from_cur mapping cur_rays -> ref_rays.

    Depth-invariant: valid for static landmarks at arbitrary 3D depths as long
    as camera translation is negligible compared to landmark distance.
    """
    if cur_unit_rays.shape != ref_unit_rays.shape or cur_unit_rays.ndim != 2 or cur_unit_rays.shape[1] != 3:
        raise ValueError("cur_unit_rays and ref_unit_rays must both have shape (N, 3)")
    n = cur_unit_rays.shape[0]
    if n < min_inliers:
        raise ValueError(f"need at least {min_inliers} ray pairs, got {n}")

    thresh_rad = math.radians(inlier_threshold_deg)
    rng = np.random.default_rng(seed)
    best_inliers: NDArray[np.bool_] | None = None
    best_count = -1
    best_err_sum = float("inf")

    for _ in range(ransac_iterations):
        idx = rng.choice(n, size=2, replace=False)
        # Skip nearly collinear ray pairs
        if abs(float(np.dot(cur_unit_rays[idx[0]], cur_unit_rays[idx[1]]))) > 0.999:
            continue
        rot_cand = _kabsch_so3(cur_unit_rays[idx], ref_unit_rays[idx])
        errs = _ray_angular_errors_rad(rot_cand, cur_unit_rays, ref_unit_rays)
        inliers = errs <= thresh_rad
        count = int(np.sum(inliers))
        if count > best_count or (count == best_count and float(np.sum(errs[inliers])) < best_err_sum):
            best_count = count
            best_inliers = inliers
            best_err_sum = float(np.sum(errs[inliers])) if count > 0 else float("inf")

    if best_inliers is None or best_count < min_inliers:
        raise ValueError(
            f"3-DoF rotation RANSAC found only {max(best_count, 0)} inliers (need {min_inliers})"
        )

    # Polish on all inliers (two iterations of Kabsch + inlier re-evaluation)
    rot_est = _kabsch_so3(cur_unit_rays[best_inliers], ref_unit_rays[best_inliers])
    errs = _ray_angular_errors_rad(rot_est, cur_unit_rays, ref_unit_rays)
    refined_inliers = errs <= thresh_rad
    if int(np.sum(refined_inliers)) >= min_inliers:
        best_inliers = refined_inliers
        rot_est = _kabsch_so3(cur_unit_rays[best_inliers], ref_unit_rays[best_inliers])
        errs = _ray_angular_errors_rad(rot_est, cur_unit_rays, ref_unit_rays)

    rmse_deg = math.degrees(float(np.sqrt(np.mean(errs[best_inliers] ** 2))))
    return rot_est, best_inliers, rmse_deg


def rotation_delta_from_eis_offset(
    dx_px: float,
    dy_px: float,
    dtheta_rad: float,
    camera_model: CameraModel,
) -> Rotation3x3:
    """Convert small StabilizationStage (dx, dy, dtheta) pixel shift into approx SO(3) delta.

    Uses small-angle pinhole approximation:
    - Image shift +dx (target moved right) corresponds to camera yawing left (-dx/fx around +y).
    - Image shift +dy (target moved down) corresponds to camera pitching up (+dy/fy around +x).
    - Image roll +dtheta (CW in image) corresponds to camera rolling -dtheta around +z.
    """
    k_mat = _camera_matrix(camera_model)
    fx = float(k_mat[0, 0])
    fy = float(k_mat[1, 1])
    omega = np.array([dy_px / fy, -dx_px / fx, -dtheta_rad], dtype=np.float64)
    return _as_rotation(_rodrigues_exp(omega))


class VisualDriftMonitor:
    """Main-camera static-feature drift monitor with a time-of-day anchor bank."""

    def __init__(
        self,
        camera_model: CameraModel,
        baseline_rotation_enu_from_main: Rotation3x3,
        config: DriftMonitorConfig | None = None,
    ) -> None:
        self._cfg = DriftMonitorConfig() if config is None else config
        self._cfg.validate()
        self._camera_model = camera_model
        self._baseline_rot = np.asarray(baseline_rotation_enu_from_main, dtype=np.float64)
        self._orb = cv2.ORB_create(nfeatures=self._cfg.max_features)  # type: ignore[attr-defined]
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._anchors: list[DriftAnchor] = []

    @property
    def anchors(self) -> tuple[DriftAnchor, ...]:
        return tuple(self._anchors)

    def _extract_rays_and_descriptors(
        self, gray_image: UInt8Array, static_mask: UInt8Array | None = None
    ) -> tuple[FloatArray, UInt8Array]:
        if gray_image.ndim != 2:
            raise ValueError("gray_image must be a 2D grayscale array")
        keypoints, descriptors = self._orb.detectAndCompute(gray_image, static_mask)
        if descriptors is None or len(keypoints) == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 32), dtype=np.uint8)
        pts = np.asarray([kp.pt for kp in keypoints], dtype=np.float64)
        norm_uv = _undistort_pixels(pts, self._camera_model)
        rays = np.concatenate([norm_uv, np.ones((norm_uv.shape[0], 1), dtype=np.float64)], axis=1)
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        return rays, np.asarray(descriptors, dtype=np.uint8)

    def add_anchor(
        self,
        anchor_id: str,
        gray_image: UInt8Array,
        *,
        rotation_enu_from_main: Rotation3x3 | None = None,
        hour_of_day: float | None = None,
        static_mask: UInt8Array | None = None,
    ) -> DriftAnchor:
        """Register a verified static background anchor in the bank."""
        rays, desc = self._extract_rays_and_descriptors(gray_image, static_mask)
        if rays.shape[0] < self._cfg.min_inliers:
            raise ValueError(
                f"anchor {anchor_id!r} extracted only {rays.shape[0]} features "
                f"(need at least {self._cfg.min_inliers})"
            )
        rot = (
            _as_rotation(self._baseline_rot)
            if rotation_enu_from_main is None
            else rotation_enu_from_main
        )
        anchor = DriftAnchor(
            anchor_id=anchor_id,
            hour_of_day=hour_of_day,
            rotation_enu_from_main=rot,
            unit_rays=rays,
            descriptors=desc,
        )
        self._anchors.append(anchor)
        if len(self._anchors) > self._cfg.max_anchor_bank_size:
            # Always keep the initial calibrated anchor at index 0; evict oldest chained anchor
            self._anchors.pop(1)
        return anchor

    def estimate_drift(
        self,
        gray_image: UInt8Array,
        *,
        static_mask: UInt8Array | None = None,
        promote_anchor_id: str | None = None,
        hour_of_day: float | None = None,
    ) -> DriftEstimate:
        """Match current main-camera frame against the anchor bank and recover 3-DoF drift."""
        if not self._anchors:
            raise ValueError("no anchors registered; call add_anchor() first")
        cur_rays, cur_desc = self._extract_rays_and_descriptors(gray_image, static_mask)
        if cur_rays.shape[0] < self._cfg.min_inliers:
            raise ValueError(
                f"current frame has only {cur_rays.shape[0]} features "
                f"(need at least {self._cfg.min_inliers})"
            )

        best_candidate: tuple[int, float, DriftAnchor, FloatArray, int] | None = None
        for anchor in self._anchors:
            knn = self._matcher.knnMatch(cur_desc, anchor.descriptors, k=2)
            good_cur: list[int] = []
            good_ref: list[int] = []
            for pair in knn:
                if len(pair) < 2:
                    continue
                m1, m2 = pair[0], pair[1]
                if m1.distance < self._cfg.lowe_ratio * m2.distance:
                    good_cur.append(m1.queryIdx)
                    good_ref.append(m1.trainIdx)
            if len(good_cur) < self._cfg.min_inliers:
                continue
            try:
                delta_r, inlier_mask, rmse_deg = estimate_rotation_drift_from_rays(
                    cur_rays[good_cur],
                    anchor.unit_rays[good_ref],
                    inlier_threshold_deg=self._cfg.ransac_inlier_angle_deg,
                    ransac_iterations=self._cfg.ransac_iterations,
                    min_inliers=self._cfg.min_inliers,
                    seed=self._cfg.ransac_seed,
                )
            except ValueError:
                continue
            inlier_count = int(np.sum(inlier_mask))
            if best_candidate is None or (
                inlier_count > best_candidate[0]
                or (inlier_count == best_candidate[0] and rmse_deg < best_candidate[1])
            ):
                best_candidate = (inlier_count, rmse_deg, anchor, delta_r, len(good_cur))

        if best_candidate is None:
            raise ValueError("failed to match current frame against any registered anchor")

        inlier_count, rmse_deg, matched_anchor, delta_r_anchor_from_cur, total_matches = best_candidate
        r_anchor = np.asarray(matched_anchor.rotation_enu_from_main, dtype=np.float64)
        r_cur_enu = r_anchor @ delta_r_anchor_from_cur
        delta_from_baseline = self._baseline_rot.T @ r_cur_enu
        drift_deg = _rotation_angle_deg(delta_from_baseline)

        status: StationDriftStatus
        if drift_deg >= self._cfg.drift_alarm_deg:
            status = "drifted"
        elif drift_deg >= self._cfg.drift_warn_deg:
            status = "warning"
        else:
            status = "healthy"

        if (
            promote_anchor_id is not None
            and rmse_deg <= self._cfg.max_anchor_rmse_deg
            and inlier_count >= self._cfg.min_inliers
        ):
            self.add_anchor(
                promote_anchor_id,
                gray_image,
                rotation_enu_from_main=_as_rotation(r_cur_enu),
                hour_of_day=hour_of_day,
                static_mask=static_mask,
            )

        return DriftEstimate(
            matched_anchor_id=matched_anchor.anchor_id,
            rotation_enu_from_main=_as_rotation(r_cur_enu),
            delta_rotation_ref_from_cur=_as_rotation(delta_from_baseline),
            drift_angle_deg=drift_deg,
            angular_rmse_deg=rmse_deg,
            inlier_count=inlier_count,
            total_matches=total_matches,
            status=status,
        )


@dataclass(frozen=True, kw_only=True)
class WatchdogConfig:
    """Configuration for Center cross-station epipolar residual watchdog."""

    window_size: int = 80
    min_samples: int = 20
    warn_median_deg: float = 0.15
    alarm_median_deg: float = 0.30

    def validate(self) -> None:
        if self.window_size < 5 or self.min_samples < 3 or self.min_samples > self.window_size:
            raise ValueError("require 3 <= min_samples <= window_size and window_size >= 5")
        if self.warn_median_deg <= 0.0 or self.alarm_median_deg < self.warn_median_deg:
            raise ValueError("require 0 < warn_median_deg <= alarm_median_deg")


@dataclass(frozen=True, kw_only=True)
class StationWatchdogMetrics:
    """Sliding-window angular residual summary for one station."""

    station_id: StationId
    sample_count: int
    median_residual_deg: float | None
    p90_residual_deg: float | None
    status: StationDriftStatus


@dataclass(frozen=True, kw_only=True)
class WatchdogReport:
    """Cross-station drift health report from Center tracking residuals."""

    stations: Mapping[StationId, StationWatchdogMetrics]
    suspected_drifted_stations: tuple[StationId, ...]


class EpipolarDriftWatchdog:
    """Tracks per-station angular residuals against confirmed 3D track positions."""

    def __init__(self, config: WatchdogConfig | None = None) -> None:
        self._cfg = WatchdogConfig() if config is None else config
        self._cfg.validate()
        self._residuals_deg: dict[StationId, deque[float]] = {}

    def record_observation(
        self,
        point_3d_enu_m: Vec3M,
        station_rays: Sequence[tuple[StationId, Vec3M, Vec3M]],
    ) -> None:
        """Record one confirmed 3D point and its contributing (station_id, origin_enu, dir_enu)."""
        if len(station_rays) < 2:
            return
        pt = np.asarray(point_3d_enu_m, dtype=np.float64)
        for sid, origin, direction in station_rays:
            orig = np.asarray(origin, dtype=np.float64)
            obs_dir = np.asarray(direction, dtype=np.float64)
            pred = pt - orig
            pred_norm = float(np.linalg.norm(pred))
            obs_norm = float(np.linalg.norm(obs_dir))
            if pred_norm < 1e-6 or obs_norm < 1e-6:
                continue
            cos_val = max(-1.0, min(1.0, float(np.dot(pred / pred_norm, obs_dir / obs_norm))))
            err_deg = math.degrees(math.acos(cos_val))
            buf = self._residuals_deg.get(sid)
            if buf is None:
                buf = deque(maxlen=self._cfg.window_size)
                self._residuals_deg[sid] = buf
            buf.append(err_deg)

    def evaluate(self) -> WatchdogReport:
        """Compute per-station health and isolate any drifted stations."""
        metrics: dict[StationId, StationWatchdogMetrics] = {}
        drifted: list[StationId] = []
        for sid, buf in sorted(self._residuals_deg.items()):
            n = len(buf)
            if n < self._cfg.min_samples:
                metrics[sid] = StationWatchdogMetrics(
                    station_id=sid,
                    sample_count=n,
                    median_residual_deg=None,
                    p90_residual_deg=None,
                    status="insufficient_data",
                )
                continue
            arr = np.asarray(buf, dtype=np.float64)
            med = float(np.median(arr))
            p90 = float(np.percentile(arr, 90))
            status: StationDriftStatus
            if med >= self._cfg.alarm_median_deg:
                status = "drifted"
                drifted.append(sid)
            elif med >= self._cfg.warn_median_deg:
                status = "warning"
            else:
                status = "healthy"
            metrics[sid] = StationWatchdogMetrics(
                station_id=sid,
                sample_count=n,
                median_residual_deg=med,
                p90_residual_deg=p90,
                status=status,
            )
        return WatchdogReport(
            stations=metrics,
            suspected_drifted_stations=tuple(drifted),
        )
