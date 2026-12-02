"""Multi-station motion-based extrinsic self-calibration (wand / moving-target BA).

Recovers per-station camera orientations and positions from synchronized 2D
observations of a moving 3D point (e.g. a handheld LED wand or airborne target)
without requiring initial orientation priors or an IMU.

Coordinate conventions match ``chongming.contracts.model``:
- World frame: ENU metres (``position_enu_m``).
- Camera frame: right (+x), down (+y), forward (+z).
- Rotation: ``rotation_enu_from_main`` maps camera vectors to ENU:
  ``p_enu = rotation_enu_from_main @ p_cam + position_enu_m``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from chongming.contracts.model import (
    CameraModel,
    Rotation3x3,
    StationId,
    Vec2Px,
    Vec3M,
)

FloatArray = NDArray[np.float64]
GaugeMode = Literal["surveyed_positions", "baseline_scale", "local_metric_free"]


@dataclass(frozen=True, kw_only=True)
class StationIntrinsics:
    """Per-station calibration input: known intrinsics and optional surveyed position."""

    station_id: StationId
    camera_model: CameraModel
    surveyed_position_enu_m: Vec3M | None = None


@dataclass(frozen=True, kw_only=True)
class SyncObservation:
    """One time-synchronized multi-station 2D observation of a single 3D point."""

    timestamp_ns: int
    pixels_by_station: Mapping[StationId, Vec2Px]


@dataclass(frozen=True, kw_only=True)
class SelfCalibrationConfig:
    """Configuration for multi-station motion self-calibration."""

    min_pair_correspondences: int = 12
    min_pnp_correspondences: int = 6
    ransac_reproj_threshold_px: float = 3.0
    min_triangulation_parallax_deg: float = 0.5
    max_initial_reproj_error_px: float = 12.0
    outlier_rejection_px: float = 3.0
    huber_delta_px: float = 1.5
    ba_max_iterations: int = 60
    ba_cost_tol: float = 1e-9
    ba_step_tol: float = 1e-8
    fix_surveyed_positions: bool = False
    position_prior_sigma_m: float | None = 0.05
    known_baseline: tuple[StationId, StationId, float] | None = None

    def validate(self) -> None:
        if self.min_pair_correspondences < 8:
            raise ValueError("min_pair_correspondences must be at least 8")
        if self.min_pnp_correspondences < 4:
            raise ValueError("min_pnp_correspondences must be at least 4")
        if self.ransac_reproj_threshold_px <= 0.0:
            raise ValueError("ransac_reproj_threshold_px must be positive")
        if self.min_triangulation_parallax_deg < 0.0:
            raise ValueError("min_triangulation_parallax_deg must be non-negative")
        if self.max_initial_reproj_error_px <= 0.0:
            raise ValueError("max_initial_reproj_error_px must be positive")
        if self.outlier_rejection_px <= 0.0:
            raise ValueError("outlier_rejection_px must be positive")
        if self.huber_delta_px <= 0.0:
            raise ValueError("huber_delta_px must be positive")
        if self.ba_max_iterations <= 0:
            raise ValueError("ba_max_iterations must be positive")
        if self.position_prior_sigma_m is not None and self.position_prior_sigma_m <= 0.0:
            raise ValueError("position_prior_sigma_m must be positive when provided")
        if self.known_baseline is not None:
            station_a, station_b, distance_m = self.known_baseline
            if station_a == station_b or not math.isfinite(distance_m) or distance_m <= 0.0:
                raise ValueError("known_baseline requires two distinct stations and positive metres")


@dataclass(frozen=True, kw_only=True)
class StationExtrinsicResult:
    """Recovered extrinsic parameters and diagnostics for one station."""

    station_id: StationId
    position_enu_m: Vec3M
    rotation_enu_from_main: Rotation3x3
    reprojection_rmse_px: float
    median_reprojection_error_px: float
    angular_residual_rad: float
    inlier_observation_count: int


@dataclass(frozen=True, kw_only=True)
class SelfCalibrationResult:
    """Full output of multi-station motion self-calibration."""

    stations: Mapping[StationId, StationExtrinsicResult]
    reconstructed_points_enu_m: tuple[tuple[int, Vec3M], ...]
    reprojection_rmse_px: float
    median_reprojection_error_px: float
    inlier_observation_count: int
    total_observation_count: int
    gauge_mode: GaugeMode
    ba_iterations: int
    converged: bool


def _as_rotation(matrix: FloatArray) -> Rotation3x3:
    return (
        (float(matrix[0, 0]), float(matrix[0, 1]), float(matrix[0, 2])),
        (float(matrix[1, 0]), float(matrix[1, 1]), float(matrix[1, 2])),
        (float(matrix[2, 0]), float(matrix[2, 1]), float(matrix[2, 2])),
    )


def _as_vec3(vec: FloatArray) -> Vec3M:
    return (float(vec[0]), float(vec[1]), float(vec[2]))


def _skew(v: FloatArray) -> FloatArray:
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


def _rodrigues_exp(omega: FloatArray) -> FloatArray:
    theta = float(np.linalg.norm(omega))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64) + _skew(omega)
    axis = omega / theta
    k = _skew(axis)
    return np.asarray(
        np.eye(3, dtype=np.float64) + math.sin(theta) * k + (1.0 - math.cos(theta)) * (k @ k),
        dtype=np.float64,
    )


def _camera_matrix(model: CameraModel) -> FloatArray:
    matrix = np.asarray(model.intrinsics.matrix_px, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(matrix[2, 2]) < 1e-12:
        raise ValueError("camera intrinsic matrix must be finite 3x3 with non-zero [2, 2]")
    matrix = np.asarray(matrix / matrix[2, 2], dtype=np.float64)
    if matrix[0, 0] <= 0.0 or matrix[1, 1] <= 0.0:
        raise ValueError("camera focal lengths must be positive")
    return matrix


def _distortion_array(model: CameraModel) -> FloatArray:
    dist_model = model.distortion.model.strip().lower()
    coeffs = np.asarray(model.distortion.coefficients, dtype=np.float64)
    if not np.isfinite(coeffs).all():
        raise ValueError("distortion coefficients must be finite")
    if dist_model in {"none", "pinhole", "zero", ""}:
        return np.zeros(4, dtype=np.float64)
    if dist_model in {
        "brown_conrady",
        "brown-conrady",
        "plumb_bob",
        "opencv",
        "opencv_radtan",
        "radtan",
        "radial_tangential",
    }:
        if coeffs.size not in {0, 4, 5, 8, 12, 14}:
            raise ValueError(f"unsupported OpenCV distortion coefficient count: {coeffs.size}")
        return np.zeros(4, dtype=np.float64) if coeffs.size == 0 else coeffs
    raise ValueError(f"unsupported distortion model: {model.distortion.model!r}")


def _undistort_pixels(pixels: FloatArray, model: CameraModel) -> FloatArray:
    """Map raw pixel coordinates (N, 2) to undistorted normalized camera coordinates (N, 2)."""
    if pixels.ndim != 2 or pixels.shape[1] != 2 or not np.isfinite(pixels).all():
        raise ValueError("pixels must be a finite (N, 2) array")
    k_mat = _camera_matrix(model)
    dist = _distortion_array(model)
    homog = np.concatenate([pixels, np.ones((pixels.shape[0], 1), dtype=np.float64)], axis=1)
    distorted = np.linalg.solve(k_mat, homog.T).T[:, :2]
    if np.all(dist == 0.0):
        return distorted
    undistorted = cv2.undistortPointsIter(
        distorted.reshape(-1, 1, 2).astype(np.float64),
        np.eye(3, dtype=np.float64),
        dist,
        np.eye(3, dtype=np.float64),
        np.eye(3, dtype=np.float64),
        (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12),
    )
    result = np.asarray(undistorted, dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(result).all():
        raise ValueError("undistortion produced non-finite coordinates")
    return result


def extract_clean_single_target_frames(
    detections_by_station: Mapping[StationId, Sequence[tuple[int, Vec2Px]]],
    *,
    time_tolerance_ns: int = 20_000_000,
    min_stations: int = 2,
    max_detections_per_station: int = 1,
) -> list[SyncObservation]:
    """Group multi-station 2D detections into clean single-target synchronized observations.

    Frames where any participating station reports more than
    ``max_detections_per_station`` detections inside one time bucket are dropped
    for that station to avoid cross-station association ambiguity during blind
    initialization (e.g. cluttered skies with multiple birds).
    """
    if time_tolerance_ns <= 0:
        raise ValueError("time_tolerance_ns must be positive")
    if min_stations < 2:
        raise ValueError("min_stations must be at least 2")
    if max_detections_per_station < 1:
        raise ValueError("max_detections_per_station must be at least 1")

    events: list[tuple[int, StationId, Vec2Px]] = []
    for station_id, dets in detections_by_station.items():
        for ts_ns, pixel in dets:
            events.append((int(ts_ns), station_id, pixel))
    if not events:
        return []
    events.sort(key=lambda item: item[0])

    synced: list[SyncObservation] = []
    bucket_start = events[0][0]
    bucket: dict[StationId, list[tuple[int, Vec2Px]]] = {}

    def _flush() -> None:
        clean_pixels: dict[StationId, Vec2Px] = {}
        timestamps: list[int] = []
        for sid, items in bucket.items():
            if len(items) <= max_detections_per_station:
                timestamps.append(items[0][0])
                clean_pixels[sid] = items[0][1]
        if len(clean_pixels) >= min_stations:
            mid_ts = round(sum(timestamps) / len(timestamps))
            synced.append(SyncObservation(timestamp_ns=mid_ts, pixels_by_station=clean_pixels))

    for ts_ns, sid, pixel in events:
        if ts_ns - bucket_start > time_tolerance_ns:
            _flush()
            bucket = {}
            bucket_start = ts_ns
        bucket.setdefault(sid, []).append((ts_ns, pixel))
    _flush()
    return synced


def _triangulate_dlt(
    rotations_enu_from_cam: Sequence[FloatArray],
    positions_enu: Sequence[FloatArray],
    norm_obs: Sequence[FloatArray],
) -> FloatArray | None:
    """Linear DLT triangulation of a single 3D point from >= 2 normalized rays."""
    n = len(norm_obs)
    if n < 2:
        return None
    a_mat = np.empty((2 * n, 4), dtype=np.float64)
    for idx in range(n):
        r_cam = rotations_enu_from_cam[idx].T
        t_cam = -(r_cam @ positions_enu[idx])
        p_mat = np.hstack([r_cam, t_cam.reshape(3, 1)])
        u, v = float(norm_obs[idx][0]), float(norm_obs[idx][1])
        a_mat[2 * idx] = u * p_mat[2] - p_mat[0]
        a_mat[2 * idx + 1] = v * p_mat[2] - p_mat[1]
    _, _, vt = np.linalg.svd(a_mat)
    x_hom = vt[-1]
    if abs(float(x_hom[3])) < 1e-12:
        return None
    point = np.asarray(x_hom[:3] / x_hom[3], dtype=np.float64)
    if not np.isfinite(point).all():
        return None
    return point


def _max_parallax_deg(
    point: FloatArray,
    positions_enu: Sequence[FloatArray],
) -> float:
    rays = []
    for pos in positions_enu:
        vec = point - pos
        norm = float(np.linalg.norm(vec))
        if norm < 1e-9:
            return 0.0
        rays.append(vec / norm)
    max_angle = 0.0
    for i in range(len(rays)):
        for j in range(i + 1, len(rays)):
            cos_val = max(-1.0, min(1.0, float(np.dot(rays[i], rays[j]))))
            angle = math.degrees(math.acos(cos_val))
            max_angle = max(max_angle, angle)
    return max_angle


def _umeyama_sim3(
    src_points: FloatArray, dst_points: FloatArray
) -> tuple[float, FloatArray, FloatArray]:
    """Compute Sim(3) (scale, R, t) minimizing ||s * R @ src_i + t - dst_i||^2 with det(R) = +1."""
    if src_points.shape != dst_points.shape or src_points.ndim != 2 or src_points.shape[1] != 3:
        raise ValueError("src_points and dst_points must both have shape (N, 3)")
    if src_points.shape[0] < 3:
        raise ValueError("Umeyama Sim(3) alignment requires at least 3 points")

    src_mean = src_points.mean(axis=0)
    dst_mean = dst_points.mean(axis=0)
    src_centered = src_points - src_mean
    dst_centered = dst_points - dst_mean

    src_var = float(np.mean(np.sum(src_centered**2, axis=1)))
    if src_var < 1e-12:
        raise ValueError("source camera positions are degenerate (zero variance)")

    cov = (dst_centered.T @ src_centered) / float(src_points.shape[0])
    u_mat, singular_values, vt_mat = np.linalg.svd(cov)

    s_diag = np.ones(3, dtype=np.float64)
    if np.linalg.det(u_mat) * np.linalg.det(vt_mat) < 0.0:
        s_diag[2] = -1.0

    rot = u_mat @ np.diag(s_diag) @ vt_mat
    scale = float(np.sum(singular_values * s_diag) / src_var)
    if scale <= 0.0 or not math.isfinite(scale):
        raise ValueError("Umeyama Sim(3) produced a non-positive scale")
    trans = dst_mean - scale * (rot @ src_mean)
    return scale, rot, trans


def _positions_are_non_collinear(points: FloatArray) -> bool:
    if points.shape[0] < 3:
        return False
    centered = points - points.mean(axis=0)
    singular_values = np.linalg.svd(centered, compute_uv=False)
    if singular_values[0] < 1e-6:
        return False
    return bool(singular_values[1] / singular_values[0] > 1e-3)


def _huber_cost_and_weights(
    residuals: FloatArray, delta: float
) -> tuple[float, FloatArray]:
    norms = np.linalg.norm(residuals, axis=1)
    inside = norms <= delta
    cost = float(
        np.sum(0.5 * (norms[inside] ** 2))
        + np.sum(delta * (norms[~inside] - 0.5 * delta))
    )
    weights = np.ones_like(norms)
    weights[~inside] = delta / np.maximum(norms[~inside], 1e-12)
    return cost, weights


def _project_residuals(
    rotations: list[FloatArray],
    positions: list[FloatArray],
    points_3d: FloatArray,
    obs_cam_idx: NDArray[np.intp],
    obs_pt_idx: NDArray[np.intp],
    obs_norm_uv: FloatArray,
    focal_xy: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute pixel-scaled residuals (M, 2), camera-frame points (M, 3), and valid depth mask."""
    num_obs = obs_cam_idx.shape[0]
    p_cam = np.empty((num_obs, 3), dtype=np.float64)
    r_stack = np.asarray(rotations, dtype=np.float64)
    c_stack = np.asarray(positions, dtype=np.float64)
    diff = points_3d[obs_pt_idx] - c_stack[obs_cam_idx]
    # p_cam[m] = R_i^T @ diff[m]
    p_cam = np.einsum("mji,mj->mi", r_stack[obs_cam_idx], diff)
    z = p_cam[:, 2]
    valid = z > 1e-6
    safe_z = np.where(valid, z, 1.0)
    pred_uv = p_cam[:, :2] / safe_z[:, None]
    residuals = (pred_uv - obs_norm_uv) * focal_xy[obs_cam_idx]
    residuals[~valid] = 1e4
    return residuals, p_cam, valid


def _run_schur_ba(
    rotations: list[FloatArray],
    positions: list[FloatArray],
    points_3d: FloatArray,
    obs_cam_idx: NDArray[np.intp],
    obs_pt_idx: NDArray[np.intp],
    obs_norm_uv: FloatArray,
    focal_xy: FloatArray,
    *,
    fix_positions: bool,
    prior_positions: Mapping[int, FloatArray],
    prior_sigma_m: float | None,
    anchor_cam_idx: int | None,
    baseline_constraint: tuple[int, int, float] | None,
    huber_delta_px: float,
    max_iterations: int,
    cost_tol: float,
    step_tol: float,
) -> tuple[list[FloatArray], list[FloatArray], FloatArray, int, bool]:
    """Schur-complement Levenberg-Marquardt Bundle Adjustment in pure NumPy."""
    n_cams = len(rotations)
    n_pts = points_3d.shape[0]
    cam_dim = 3 if fix_positions else 6
    total_cam_dim = n_cams * cam_dim

    cur_rot = [r.copy() for r in rotations]
    cur_pos = [c.copy() for c in positions]
    cur_pts = points_3d.copy()

    def _total_cost(
        r_list: list[FloatArray], c_list: list[FloatArray], pts: FloatArray
    ) -> tuple[float, FloatArray, FloatArray]:
        res, p_cam, _ = _project_residuals(
            r_list, c_list, pts, obs_cam_idx, obs_pt_idx, obs_norm_uv, focal_xy
        )
        cost, _weights = _huber_cost_and_weights(res, huber_delta_px)
        if not fix_positions and prior_sigma_m is not None and prior_positions:
            inv_var = 1.0 / (prior_sigma_m * prior_sigma_m)
            for cam_i, target_c in prior_positions.items():
                delta_c = c_list[cam_i] - target_c
                cost += 0.5 * inv_var * float(np.dot(delta_c, delta_c))
        if not fix_positions and baseline_constraint is not None:
            cam_a, cam_b, target_dist = baseline_constraint
            dist_err = float(np.linalg.norm(c_list[cam_b] - c_list[cam_a])) - target_dist
            cost += 0.5 * 1e6 * dist_err * dist_err
        return cost, res, p_cam

    cost, res, p_cam = _total_cost(cur_rot, cur_pos, cur_pts)
    damping = 1e-3
    converged = False
    iterations = 0

    for it in range(1, max_iterations + 1):
        iterations = it
        _, weights = _huber_cost_and_weights(res, huber_delta_px)

        # Build normal equations:
        #   [ U   W ] [ d_cam ] = [ g_cam ]
        #   [ W^T V ] [ d_pts ]   [ g_pts ]
        u_mat = np.zeros((total_cam_dim, total_cam_dim), dtype=np.float64)
        v_mat = np.zeros((n_pts, 3, 3), dtype=np.float64)
        w_mat = np.zeros((total_cam_dim, n_pts, 3), dtype=np.float64)
        g_cam = np.zeros(total_cam_dim, dtype=np.float64)
        g_pts = np.zeros((n_pts, 3), dtype=np.float64)

        r_stack = np.asarray(cur_rot, dtype=np.float64)
        x = p_cam[:, 0]
        y = p_cam[:, 1]
        z = np.maximum(p_cam[:, 2], 1e-6)
        inv_z = 1.0 / z
        inv_z2 = inv_z * inv_z
        fx = focal_xy[obs_cam_idx, 0]
        fy = focal_xy[obs_cam_idx, 1]

        # J_proj: (M, 2, 3)
        j_proj = np.zeros((obs_cam_idx.shape[0], 2, 3), dtype=np.float64)
        j_proj[:, 0, 0] = fx * inv_z
        j_proj[:, 0, 2] = -fx * x * inv_z2
        j_proj[:, 1, 1] = fy * inv_z
        j_proj[:, 1, 2] = -fy * y * inv_z2

        # [p_cam]_x: (M, 3, 3)
        skew_p = np.zeros((obs_cam_idx.shape[0], 3, 3), dtype=np.float64)
        skew_p[:, 0, 1] = -z
        skew_p[:, 0, 2] = y
        skew_p[:, 1, 0] = z
        skew_p[:, 1, 2] = -x
        skew_p[:, 2, 0] = -y
        skew_p[:, 2, 1] = x

        # J_omega = J_proj @ [p_cam]_x : (M, 2, 3)
        j_omega = np.einsum("mij,mjk->mik", j_proj, skew_p)
        # J_X = J_proj @ R_i^T : (M, 2, 3)
        j_pt = np.einsum("mij,mkj->mik", j_proj, r_stack[obs_cam_idx])

        if fix_positions:
            j_cam = j_omega  # (M, 2, 3)
        else:
            j_cam = np.concatenate([j_omega, -j_pt], axis=2)  # (M, 2, 6)

        w_res = weights[:, None] * res  # (M, 2)
        wj_cam = weights[:, None, None] * j_cam
        wj_pt = weights[:, None, None] * j_pt

        # Accumulate per-observation blocks
        cam_h = np.einsum("mri,mrj->mij", wj_cam, j_cam)  # (M, cam_dim, cam_dim)
        pt_h = np.einsum("mri,mrj->mij", wj_pt, j_pt)  # (M, 3, 3)
        cross_h = np.einsum("mri,mrj->mij", wj_cam, j_pt)  # (M, cam_dim, 3)
        cam_rhs = -np.einsum("mri,mr->mi", j_cam, w_res)  # (M, cam_dim)
        pt_rhs = -np.einsum("mri,mr->mi", j_pt, w_res)  # (M, 3)

        for ci in range(n_cams):
            mask = obs_cam_idx == ci
            if not np.any(mask):
                continue
            sl = slice(ci * cam_dim, (ci + 1) * cam_dim)
            u_mat[sl, sl] += np.sum(cam_h[mask], axis=0)
            g_cam[sl] += np.sum(cam_rhs[mask], axis=0)
            np.add.at(w_mat[sl].transpose(1, 0, 2), obs_pt_idx[mask], cross_h[mask])

        np.add.at(v_mat, obs_pt_idx, pt_h)
        np.add.at(g_pts, obs_pt_idx, pt_rhs)

        # Position priors
        if not fix_positions and prior_sigma_m is not None and prior_positions:
            inv_var = 1.0 / (prior_sigma_m * prior_sigma_m)
            for cam_i, target_c in prior_positions.items():
                sl_c = slice(cam_i * cam_dim + 3, cam_i * cam_dim + 6)
                u_mat[sl_c, sl_c] += inv_var * np.eye(3, dtype=np.float64)
                g_cam[sl_c] -= inv_var * (cur_pos[cam_i] - target_c)

        # Optional baseline distance constraint
        if not fix_positions and baseline_constraint is not None:
            cam_a, cam_b, target_dist = baseline_constraint
            diff_ab = cur_pos[cam_b] - cur_pos[cam_a]
            dist = float(np.linalg.norm(diff_ab))
            if dist > 1e-9:
                unit = diff_ab / dist
                err = dist - target_dist
                weight_b = 1e6
                j_b = np.zeros(total_cam_dim, dtype=np.float64)
                j_b[cam_a * cam_dim + 3 : cam_a * cam_dim + 6] = -unit
                j_b[cam_b * cam_dim + 3 : cam_b * cam_dim + 6] = unit
                u_mat += weight_b * np.outer(j_b, j_b)
                g_cam -= weight_b * err * j_b

        # Optional gauge anchor (fix camera 0 pose in local_metric_free mode)
        if anchor_cam_idx is not None:
            sl_a = slice(anchor_cam_idx * cam_dim, (anchor_cam_idx + 1) * cam_dim)
            u_mat[sl_a, sl_a] += 1e12 * np.eye(cam_dim, dtype=np.float64)

        # Try LM steps with increasing damping until cost decreases
        accepted = False
        for _ in range(12):
            u_damped = u_mat.copy()
            u_diag = np.maximum(np.diag(u_damped), 1e-6)
            u_damped[np.arange(total_cam_dim), np.arange(total_cam_dim)] += damping * u_diag

            v_damped = v_mat.copy()
            v_diag = np.maximum(
                np.diagonal(v_damped, axis1=1, axis2=2),
                1e-6,
            )
            v_damped[:, 0, 0] += damping * v_diag[:, 0]
            v_damped[:, 1, 1] += damping * v_diag[:, 1]
            v_damped[:, 2, 2] += damping * v_diag[:, 2]

            # Invert 3x3 point blocks in batch
            try:
                v_inv = np.linalg.inv(v_damped)  # (P, 3, 3)
            except np.linalg.LinAlgError:
                damping *= 10.0
                continue

            # Schur complement: S = U - W V^-1 W^T
            w_v_inv = np.einsum("cpj,pjk->cpk", w_mat, v_inv)  # (C, P, 3)
            schur = u_damped - np.einsum("cpk,dpk->cd", w_v_inv, w_mat)
            rhs_schur = g_cam - np.einsum("cpk,pk->c", w_v_inv, g_pts)

            try:
                d_cam = np.linalg.solve(schur, rhs_schur)
            except np.linalg.LinAlgError:
                damping *= 10.0
                continue

            # Back-substitute for 3D point updates
            wt_dcam = np.einsum("cpk,c->pk", w_mat, d_cam)
            d_pts = np.einsum("pij,pj->pi", v_inv, g_pts - wt_dcam)

            cand_rot = []
            cand_pos = []
            for ci in range(n_cams):
                omega = d_cam[ci * cam_dim : ci * cam_dim + 3]
                cand_rot.append(cur_rot[ci] @ _rodrigues_exp(omega))
                if fix_positions:
                    cand_pos.append(cur_pos[ci])
                else:
                    dc = d_cam[ci * cam_dim + 3 : ci * cam_dim + 6]
                    cand_pos.append(cur_pos[ci] + dc)
            cand_pts = cur_pts + d_pts

            cand_cost, cand_res, cand_p_cam = _total_cost(cand_rot, cand_pos, cand_pts)
            if cand_cost < cost:
                rel_improvement = (cost - cand_cost) / max(cost, 1e-12)
                step_norm = float(np.linalg.norm(d_cam))
                cur_rot, cur_pos, cur_pts = cand_rot, cand_pos, cand_pts
                cost, res, p_cam = cand_cost, cand_res, cand_p_cam
                damping = max(damping * 0.3, 1e-9)
                accepted = True
                if rel_improvement < cost_tol or step_norm < step_tol:
                    converged = True
                break
            damping = min(damping * 5.0, 1e9)

        if converged or not accepted:
            break

    return cur_rot, cur_pos, cur_pts, iterations, converged


def calibrate_extrinsics_from_motion(
    stations: Sequence[StationIntrinsics],
    observations: Sequence[SyncObservation],
    config: SelfCalibrationConfig | None = None,
) -> SelfCalibrationResult:
    """Estimate multi-station extrinsics from synchronized 2D moving-target observations.

    No initial orientation prior is required. World-frame alignment uses surveyed
    station positions when >= 3 non-collinear positions are provided, falls back to
    baseline scale when a known baseline or 2 surveyed positions exist, or returns
    a unit-baseline local frame otherwise.
    """
    cfg = SelfCalibrationConfig() if config is None else config
    cfg.validate()

    if len(stations) < 2:
        raise ValueError("at least 2 stations are required for multi-view calibration")
    station_ids = [s.station_id for s in stations]
    if len(set(station_ids)) != len(station_ids):
        raise ValueError("duplicate station_id in stations")
    id_to_idx = {sid: idx for idx, sid in enumerate(station_ids)}
    n_cams = len(stations)

    # Validate intrinsics and precompute focal lengths
    focal_xy = np.empty((n_cams, 2), dtype=np.float64)
    for idx, st in enumerate(stations):
        k_mat = _camera_matrix(st.camera_model)
        focal_xy[idx, 0] = k_mat[0, 0]
        focal_xy[idx, 1] = k_mat[1, 1]

    # Collect and undistort all observations per station
    raw_by_cam: list[list[tuple[int, Vec2Px]]] = [[] for _ in range(n_cams)]
    valid_obs_timestamps: list[int] = []
    for obs_idx, obs in enumerate(observations):
        valid_obs_timestamps.append(obs.timestamp_ns)
        for sid, px in obs.pixels_by_station.items():
            cam_i = id_to_idx.get(sid)
            if cam_i is not None:
                raw_by_cam[cam_i].append((obs_idx, px))

    norm_by_obs: dict[int, dict[int, FloatArray]] = {}
    total_obs_count = 0
    for cam_i, items in enumerate(raw_by_cam):
        if not items:
            continue
        pix_arr = np.asarray([px for _, px in items], dtype=np.float64)
        undist = _undistort_pixels(pix_arr, stations[cam_i].camera_model)
        for row_i, (obs_idx, _) in enumerate(items):
            norm_by_obs.setdefault(obs_idx, {})[cam_i] = undist[row_i]
            total_obs_count += 1

    # Filter to observations seen by >= 2 stations
    multi_obs_indices = sorted(
        obs_idx for obs_idx, cam_map in norm_by_obs.items() if len(cam_map) >= 2
    )
    if len(multi_obs_indices) < cfg.min_pair_correspondences:
        raise ValueError(
            f"insufficient multi-station observations: got {len(multi_obs_indices)}, "
            f"need at least {cfg.min_pair_correspondences}"
        )

    # --- Step 1: Select best seed station pair via Essential Matrix + recoverPose ---
    best_seed: tuple[
        float, int, int, FloatArray, FloatArray, dict[int, FloatArray]
    ] | None = None
    for cam_a in range(n_cams):
        for cam_b in range(cam_a + 1, n_cams):
            shared = [
                obs_idx
                for obs_idx in multi_obs_indices
                if cam_a in norm_by_obs[obs_idx] and cam_b in norm_by_obs[obs_idx]
            ]
            if len(shared) < cfg.min_pair_correspondences:
                continue
            pts_a = np.asarray([norm_by_obs[i][cam_a] for i in shared], dtype=np.float64)
            pts_b = np.asarray([norm_by_obs[i][cam_b] for i in shared], dtype=np.float64)
            mean_f = 0.5 * (
                float(np.mean(focal_xy[cam_a])) + float(np.mean(focal_xy[cam_b]))
            )
            thresh_norm = cfg.ransac_reproj_threshold_px / mean_f

            e_mat, inlier_mask = cv2.findEssentialMat(
                pts_a,
                pts_b,
                cameraMatrix=np.eye(3, dtype=np.float64),
                method=cv2.RANSAC,
                prob=0.9999,
                threshold=thresh_norm,
            )
            if e_mat is None or inlier_mask is None or e_mat.shape != (3, 3):
                continue
            _, r_b_from_a, t_b_from_a, pose_mask = cv2.recoverPose(
                e_mat,
                pts_a,
                pts_b,
                cameraMatrix=np.eye(3, dtype=np.float64),
                mask=inlier_mask.copy(),
            )
            r_b_from_a_arr: FloatArray = np.asarray(r_b_from_a, dtype=np.float64)
            t_vec: FloatArray = np.asarray(t_b_from_a, dtype=np.float64).reshape(3)
            r_a: FloatArray = np.eye(3, dtype=np.float64)
            c_a: FloatArray = np.zeros(3, dtype=np.float64)
            r_b: FloatArray = r_b_from_a_arr.T.copy()
            c_b: FloatArray = -(r_b_from_a_arr.T @ t_vec)

            tri_pts: dict[int, FloatArray] = {}
            parallaxes: list[float] = []
            mask_flat = pose_mask.reshape(-1) > 0
            for local_i, obs_idx in enumerate(shared):
                if not mask_flat[local_i]:
                    continue
                pt = _triangulate_dlt(
                    [r_a, r_b], [c_a, c_b], [pts_a[local_i], pts_b[local_i]]
                )
                if pt is None:
                    continue
                p_a = r_a.T @ (pt - c_a)
                p_b = r_b.T @ (pt - c_b)
                if p_a[2] <= 1e-4 or p_b[2] <= 1e-4:
                    continue
                err_a = np.linalg.norm(
                    (p_a[:2] / p_a[2] - pts_a[local_i]) * focal_xy[cam_a]
                )
                err_b = np.linalg.norm(
                    (p_b[:2] / p_b[2] - pts_b[local_i]) * focal_xy[cam_b]
                )
                if max(float(err_a), float(err_b)) > cfg.max_initial_reproj_error_px:
                    continue
                parallax = _max_parallax_deg(pt, [c_a, c_b])
                if parallax < cfg.min_triangulation_parallax_deg:
                    continue
                tri_pts[obs_idx] = pt
                parallaxes.append(parallax)

            if len(tri_pts) < cfg.min_pair_correspondences:
                continue
            median_parallax = float(np.median(parallaxes))
            score = float(len(tri_pts)) * min(median_parallax, 30.0)
            if best_seed is None or score > best_seed[0]:
                best_seed = (score, cam_a, cam_b, r_b, c_b, tri_pts)

    if best_seed is None:
        raise ValueError(
            "failed to initialize any seed station pair from motion observations "
            "(check synchronization, overlap, or non-planar motion)"
        )

    _, seed_a, seed_b, seed_rb, seed_cb, triangulated = best_seed
    init_rot: dict[int, FloatArray] = {
        seed_a: np.eye(3, dtype=np.float64),
        seed_b: seed_rb,
    }
    init_pos: dict[int, FloatArray] = {
        seed_a: np.zeros(3, dtype=np.float64),
        seed_b: seed_cb,
    }

    # --- Step 2: Incrementally resect remaining stations via PnP + triangulate ---
    remaining = set(range(n_cams)) - {seed_a, seed_b}
    while remaining:
        best_next: tuple[int, int, list[int]] | None = None
        for cam_i in remaining:
            visible = [
                obs_idx for obs_idx in triangulated if cam_i in norm_by_obs[obs_idx]
            ]
            if best_next is None or len(visible) > best_next[0]:
                best_next = (len(visible), cam_i, visible)

        assert best_next is not None
        vis_count, next_cam, vis_obs = best_next
        if vis_count < cfg.min_pnp_correspondences:
            missing = [str(station_ids[i]) for i in sorted(remaining)]
            raise ValueError(
                f"unable to connect stations {missing}: only {vis_count} shared 3D points "
                f"(need at least {cfg.min_pnp_correspondences})"
            )

        obj_pts = np.asarray([triangulated[i] for i in vis_obs], dtype=np.float64)
        img_pts = np.asarray(
            [norm_by_obs[i][next_cam] for i in vis_obs], dtype=np.float64
        )
        thresh_norm = cfg.ransac_reproj_threshold_px / float(np.mean(focal_xy[next_cam]))

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj_pts,
            img_pts,
            np.eye(3, dtype=np.float64),
            None,
            reprojectionError=thresh_norm,
            confidence=0.9999,
            iterationsCount=1000,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None or len(inliers) < cfg.min_pnp_correspondences:
            raise ValueError(
                f"PnP resection failed for station {station_ids[next_cam]!r}"
            )
        inlier_idx = inliers.reshape(-1)
        rvec_ref, tvec_ref = cv2.solvePnPRefineLM(
            obj_pts[inlier_idx],
            img_pts[inlier_idx],
            np.eye(3, dtype=np.float64),
            None,
            rvec,
            tvec,
        )
        r_cv, _ = cv2.Rodrigues(rvec_ref)
        r_cv_arr = np.asarray(r_cv, dtype=np.float64)
        t_cv_arr = np.asarray(tvec_ref, dtype=np.float64).reshape(3)
        init_rot[next_cam] = r_cv_arr.T
        init_pos[next_cam] = -(r_cv_arr.T @ t_cv_arr)
        remaining.remove(next_cam)

        # Triangulate newly observable 3D points across all initialized stations
        for obs_idx in multi_obs_indices:
            if obs_idx in triangulated:
                continue
            obs_cams = [c for c in norm_by_obs[obs_idx] if c in init_rot]
            if len(obs_cams) < 2:
                continue
            pt = _triangulate_dlt(
                [init_rot[c] for c in obs_cams],
                [init_pos[c] for c in obs_cams],
                [norm_by_obs[obs_idx][c] for c in obs_cams],
            )
            if pt is None:
                continue
            if _max_parallax_deg(pt, [init_pos[c] for c in obs_cams]) < cfg.min_triangulation_parallax_deg:
                continue
            valid_views = 0
            for c in obs_cams:
                p_c = init_rot[c].T @ (pt - init_pos[c])
                if p_c[2] <= 1e-4:
                    continue
                err = float(
                    np.linalg.norm(
                        (p_c[:2] / p_c[2] - norm_by_obs[obs_idx][c]) * focal_xy[c]
                    )
                )
                if err <= cfg.max_initial_reproj_error_px:
                    valid_views += 1
            if valid_views >= 2:
                triangulated[obs_idx] = pt

    rotations_list = [init_rot[i] for i in range(n_cams)]
    positions_list = [init_pos[i] for i in range(n_cams)]

    # --- Step 3: World-frame gauge alignment (Sim(3) / baseline / local) ---
    surveyed_map: dict[int, FloatArray] = {
        idx: np.asarray(st.surveyed_position_enu_m, dtype=np.float64)
        for idx, st in enumerate(stations)
        if st.surveyed_position_enu_m is not None
    }
    gauge_mode: GaugeMode = "local_metric_free"
    baseline_constraint: tuple[int, int, float] | None = None
    anchor_cam_idx: int | None = seed_a

    if len(surveyed_map) >= 3:
        surveyed_indices = sorted(surveyed_map.keys())
        dst_pts = np.asarray([surveyed_map[i] for i in surveyed_indices], dtype=np.float64)
        src_pts = np.asarray([positions_list[i] for i in surveyed_indices], dtype=np.float64)
        if _positions_are_non_collinear(dst_pts) and _positions_are_non_collinear(src_pts):
            scale, r_global, t_global = _umeyama_sim3(src_pts, dst_pts)
            rotations_list = [r_global @ r for r in rotations_list]
            positions_list = [scale * (r_global @ c) + t_global for c in positions_list]
            triangulated = {
                k: scale * (r_global @ pt) + t_global for k, pt in triangulated.items()
            }
            gauge_mode = "surveyed_positions"
            anchor_cam_idx = None
    if gauge_mode == "local_metric_free":
        if cfg.known_baseline is not None:
            sid_a, sid_b, target_dist = cfg.known_baseline
            if sid_a not in id_to_idx or sid_b not in id_to_idx:
                raise ValueError("known_baseline references an unknown station_id")
            ia, ib = id_to_idx[sid_a], id_to_idx[sid_b]
            cur_dist = float(np.linalg.norm(positions_list[ib] - positions_list[ia]))
            if cur_dist < 1e-9:
                raise ValueError("reconstructed baseline between known_baseline stations is zero")
            scale = target_dist / cur_dist
            positions_list = [scale * c for c in positions_list]
            triangulated = {k: scale * pt for k, pt in triangulated.items()}
            gauge_mode = "baseline_scale"
            baseline_constraint = (ia, ib, target_dist)
        elif len(surveyed_map) == 2:
            ia, ib = sorted(surveyed_map.keys())
            target_dist = float(np.linalg.norm(surveyed_map[ib] - surveyed_map[ia]))
            cur_dist = float(np.linalg.norm(positions_list[ib] - positions_list[ia]))
            if target_dist > 1e-6 and cur_dist > 1e-9:
                scale = target_dist / cur_dist
                positions_list = [scale * c for c in positions_list]
                triangulated = {k: scale * pt for k, pt in triangulated.items()}
                gauge_mode = "baseline_scale"
                baseline_constraint = (ia, ib, target_dist)
        else:
            baseline_constraint = (seed_a, seed_b, 1.0)

    # If fix_surveyed_positions is requested and all stations have surveyed positions,
    # snap camera positions to the surveyed positions before BA.
    fix_positions = cfg.fix_surveyed_positions and len(surveyed_map) == n_cams
    if fix_positions:
        positions_list = [surveyed_map[i].copy() for i in range(n_cams)]

    # --- Step 4: Global Robust BA + Outlier Rejection + Polish ---
    def _pack_observations(
        tri_map: dict[int, FloatArray],
        allowed_pairs: set[tuple[int, int]] | None = None,
    ) -> tuple[
        list[int],
        FloatArray,
        NDArray[np.intp],
        NDArray[np.intp],
        FloatArray,
    ]:
        pt_obs_ids = sorted(tri_map.keys())
        obs_to_pt_idx = {oid: i for i, oid in enumerate(pt_obs_ids)}
        pts_arr = np.asarray([tri_map[oid] for oid in pt_obs_ids], dtype=np.float64)
        c_list: list[int] = []
        p_list: list[int] = []
        uv_list: list[FloatArray] = []
        for oid in pt_obs_ids:
            pi = obs_to_pt_idx[oid]
            for ci, uv in norm_by_obs[oid].items():
                if allowed_pairs is not None and (oid, ci) not in allowed_pairs:
                    continue
                c_list.append(ci)
                p_list.append(pi)
                uv_list.append(uv)
        return (
            pt_obs_ids,
            pts_arr,
            np.asarray(c_list, dtype=np.intp),
            np.asarray(p_list, dtype=np.intp),
            np.asarray(uv_list, dtype=np.float64),
        )

    prior_positions = surveyed_map if gauge_mode == "surveyed_positions" else {}
    pt_obs_ids, pts_arr, obs_c, obs_p, obs_uv = _pack_observations(triangulated)
    rotations_list, positions_list, pts_arr, iters_1, conv_1 = _run_schur_ba(
        rotations_list,
        positions_list,
        pts_arr,
        obs_c,
        obs_p,
        obs_uv,
        focal_xy,
        fix_positions=fix_positions,
        prior_positions=prior_positions,
        prior_sigma_m=cfg.position_prior_sigma_m,
        anchor_cam_idx=anchor_cam_idx,
        baseline_constraint=baseline_constraint,
        huber_delta_px=cfg.huber_delta_px,
        max_iterations=cfg.ba_max_iterations,
        cost_tol=cfg.ba_cost_tol,
        step_tol=cfg.ba_step_tol,
    )

    # Reject outliers based on post-BA reprojection error and re-polish
    res_1, _, valid_1 = _project_residuals(
        rotations_list, positions_list, pts_arr, obs_c, obs_p, obs_uv, focal_xy
    )
    err_1 = np.linalg.norm(res_1, axis=1)
    inlier_pairs: set[tuple[int, int]] = set()
    pt_inlier_counts: dict[int, int] = {}
    for row_i in range(obs_c.shape[0]):
        if valid_1[row_i] and float(err_1[row_i]) <= cfg.outlier_rejection_px:
            oid = pt_obs_ids[int(obs_p[row_i])]
            ci = int(obs_c[row_i])
            inlier_pairs.add((oid, ci))
            pt_inlier_counts[oid] = pt_inlier_counts.get(oid, 0) + 1

    filtered_tri = {
        pt_obs_ids[i]: pts_arr[i]
        for i in range(len(pt_obs_ids))
        if pt_inlier_counts.get(pt_obs_ids[i], 0) >= 2
    }
    if len(filtered_tri) >= cfg.min_pair_correspondences:
        pt_obs_ids, pts_arr, obs_c, obs_p, obs_uv = _pack_observations(
            filtered_tri, allowed_pairs=inlier_pairs
        )
        rotations_list, positions_list, pts_arr, iters_2, conv_2 = _run_schur_ba(
            rotations_list,
            positions_list,
            pts_arr,
            obs_c,
            obs_p,
            obs_uv,
            focal_xy,
            fix_positions=fix_positions,
            prior_positions=prior_positions,
            prior_sigma_m=cfg.position_prior_sigma_m,
            anchor_cam_idx=anchor_cam_idx,
            baseline_constraint=baseline_constraint,
            huber_delta_px=cfg.huber_delta_px,
            max_iterations=cfg.ba_max_iterations,
            cost_tol=cfg.ba_cost_tol,
            step_tol=cfg.ba_step_tol,
        )
        total_iters = iters_1 + iters_2
        converged = conv_1 or conv_2
    else:
        total_iters = iters_1
        converged = conv_1

    # Final diagnostics
    final_res, _, _ = _project_residuals(
        rotations_list, positions_list, pts_arr, obs_c, obs_p, obs_uv, focal_xy
    )
    final_err = np.linalg.norm(final_res, axis=1)
    overall_rmse = float(np.sqrt(np.mean(final_err**2)))
    overall_median = float(np.median(final_err))

    station_results: dict[StationId, StationExtrinsicResult] = {}
    for ci, st in enumerate(stations):
        mask = obs_c == ci
        cam_err = final_err[mask]
        if cam_err.size == 0:
            raise ValueError(
                f"station {st.station_id!r} lost all inlier observations after filtering"
            )
        cam_rmse = float(np.sqrt(np.mean(cam_err**2)))
        cam_med = float(np.median(cam_err))
        mean_f = 0.5 * (float(focal_xy[ci, 0]) + float(focal_xy[ci, 1]))
        station_results[st.station_id] = StationExtrinsicResult(
            station_id=st.station_id,
            position_enu_m=_as_vec3(positions_list[ci]),
            rotation_enu_from_main=_as_rotation(rotations_list[ci]),
            reprojection_rmse_px=cam_rmse,
            median_reprojection_error_px=cam_med,
            angular_residual_rad=cam_rmse / mean_f,
            inlier_observation_count=int(cam_err.size),
        )

    reconstructed_points = tuple(
        (valid_obs_timestamps[pt_obs_ids[i]], _as_vec3(pts_arr[i]))
        for i in range(len(pt_obs_ids))
    )

    return SelfCalibrationResult(
        stations=station_results,
        reconstructed_points_enu_m=reconstructed_points,
        reprojection_rmse_px=overall_rmse,
        median_reprojection_error_px=overall_median,
        inlier_observation_count=int(final_err.size),
        total_observation_count=total_obs_count,
        gauge_mode=gauge_mode,
        ba_iterations=total_iters,
        converged=converged,
    )
