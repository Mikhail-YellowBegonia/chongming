from __future__ import annotations

import math
import unittest

import cv2
import numpy as np

from chongming.contracts.model import (
    CameraDistortion,
    CameraIntrinsics,
    CameraModel,
    StationId,
)
from chongming.vision.drift_monitor import (
    DriftMonitorConfig,
    EpipolarDriftWatchdog,
    VisualDriftMonitor,
    WatchdogConfig,
    estimate_rotation_drift_from_rays,
    rotation_delta_from_eis_offset,
)
from chongming.vision.extrinsic_calibration import _rodrigues_exp


def _rot_err_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    cos_val = max(-1.0, min(1.0, (float(np.trace(r1.T @ r2)) - 1.0) * 0.5))
    return math.degrees(math.acos(cos_val))


def _make_pinhole_model(fx: float = 1000.0, w: int = 640, h: int = 480) -> CameraModel:
    return CameraModel(
        intrinsics=CameraIntrinsics(
            image_width_px=w,
            image_height_px=h,
            matrix_px=(
                (fx, 0.0, w * 0.5),
                (0.0, fx, h * 0.5),
                (0.0, 0.0, 1.0),
            ),
        ),
        distortion=CameraDistortion(model="none", coefficients=()),
    )


def _make_textured_scene(width: int = 640, height: int = 480, seed: int = 12) -> np.ndarray:
    """Create a rich textured synthetic scene with high-contrast static landmarks."""
    rng = np.random.default_rng(seed)
    img = np.full((height, width), 110, dtype=np.uint8)
    # Draw buildings / geometric ground features in the lower 70% of the frame
    for _ in range(180):
        x = int(rng.integers(30, width - 30))
        y = int(rng.integers(int(height * 0.2), height - 30))
        rw = int(rng.integers(8, 35))
        rh = int(rng.integers(8, 35))
        color = int(rng.integers(20, 240))
        cv2.rectangle(img, (x, y), (x + rw, y + rh), color, thickness=-1)
        cv2.rectangle(img, (x, y), (x + rw, y + rh), 255 - color, thickness=1)
    for _ in range(90):
        cx = int(rng.integers(40, width - 40))
        cy = int(rng.integers(int(height * 0.25), height - 40))
        rad = int(rng.integers(4, 14))
        cv2.circle(img, (cx, cy), rad, int(rng.integers(10, 250)), thickness=-1)
    return cv2.GaussianBlur(img, (3, 3), 0.7)


class DriftMonitorTests(unittest.TestCase):
    def test_exact_3dof_rotation_recovery_with_outliers(self) -> None:
        rng = np.random.default_rng(42)
        n = 100
        # Arbitrary non-planar unit rays
        cur_rays = np.column_stack(
            [
                rng.uniform(-0.5, 0.5, size=n),
                rng.uniform(-0.4, 0.4, size=n),
                np.ones(n, dtype=np.float64),
            ]
        )
        cur_rays /= np.linalg.norm(cur_rays, axis=1, keepdims=True)

        true_omega = np.radians(np.array([0.35, -0.60, 0.25], dtype=np.float64))
        true_delta = _rodrigues_exp(true_omega)
        ref_rays = cur_rays @ true_delta.T
        ref_rays += rng.normal(0.0, 1e-4, size=ref_rays.shape)
        # Corrupt 20% with gross outliers
        ref_rays[:20] += rng.uniform(-0.3, 0.3, size=(20, 3))
        ref_rays /= np.linalg.norm(ref_rays, axis=1, keepdims=True)

        est_delta, inliers, rmse_deg = estimate_rotation_drift_from_rays(
            cur_rays, ref_rays, inlier_threshold_deg=0.1, ransac_iterations=200, seed=1
        )
        self.assertGreaterEqual(int(np.sum(inliers)), 75)
        self.assertLess(_rot_err_deg(true_delta, est_delta), 0.01)
        self.assertLess(rmse_deg, 0.02)

    def test_visual_drift_monitor_recovers_warped_camera_rotation(self) -> None:
        model = _make_pinhole_model(fx=1000.0, w=640, h=480)
        k_mat = np.asarray(model.intrinsics.matrix_px, dtype=np.float64)
        baseline_rot = np.eye(3, dtype=np.float64)
        ref_img = _make_textured_scene(640, 480, seed=99)

        # Simulate 0.45 deg combined pitch/yaw/roll drift of the camera body:
        # R_cur = R_ref @ delta_R  =>  p_cur = delta_R^T @ p_ref
        # Image homography mapping ref pixels -> cur pixels is K @ delta_R^T @ K^-1
        true_omega = np.radians(np.array([0.25, -0.35, 0.15], dtype=np.float64))
        true_delta = _rodrigues_exp(true_omega)
        true_drift_deg = _rot_err_deg(np.eye(3), true_delta)
        homography = k_mat @ true_delta.T @ np.linalg.inv(k_mat)
        drifted_img = np.asarray(
            cv2.warpPerspective(
                ref_img, homography, (640, 480), flags=cv2.INTER_LINEAR
            ),
            dtype=np.uint8,
        )

        monitor = VisualDriftMonitor(
            model,
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            DriftMonitorConfig(
                drift_warn_deg=0.10,
                drift_alarm_deg=0.25,
                ransac_inlier_angle_deg=0.15,
            ),
        )
        monitor.add_anchor("morning-08h", ref_img, hour_of_day=8.0)

        est = monitor.estimate_drift(
            drifted_img, promote_anchor_id="noon-12h", hour_of_day=12.0
        )
        self.assertEqual(est.matched_anchor_id, "morning-08h")
        self.assertEqual(est.status, "drifted")
        self.assertAlmostEqual(est.drift_angle_deg, true_drift_deg, delta=0.05)
        self.assertLess(
            _rot_err_deg(
                baseline_rot @ true_delta,
                np.asarray(est.rotation_enu_from_main, dtype=np.float64),
            ),
            0.05,
        )
        # Anchor bank should have promoted the verified noon anchor
        self.assertEqual(len(monitor.anchors), 2)

    def test_rotation_delta_from_eis_offset_sign_and_magnitude(self) -> None:
        model = _make_pinhole_model(fx=1000.0, w=640, h=480)
        # Image shifts +10 px right => camera yawed left (-0.01 rad around +y)
        delta = np.asarray(
            rotation_delta_from_eis_offset(10.0, 0.0, 0.0, model), dtype=np.float64
        )
        angle_deg = _rot_err_deg(np.eye(3), delta)
        self.assertAlmostEqual(angle_deg, math.degrees(0.01), delta=0.005)

    def test_epipolar_watchdog_isolates_single_drifted_station(self) -> None:
        watchdog = EpipolarDriftWatchdog(
            WatchdogConfig(window_size=60, min_samples=15, warn_median_deg=0.15, alarm_median_deg=0.30)
        )
        rng = np.random.default_rng(7)
        station_ids = [StationId(f"st-{i}") for i in range(4)]
        origins = {
            station_ids[0]: np.array([-20.0, -20.0, 2.0]),
            station_ids[1]: np.array([20.0, -20.0, 2.0]),
            station_ids[2]: np.array([20.0, 20.0, 2.0]),
            station_ids[3]: np.array([-20.0, 20.0, 2.0]),
        }
        # Station 2 suffers a 0.6 deg rotational drift
        drift_rot = _rodrigues_exp(np.radians(np.array([0.0, 0.0, 0.6])))

        for k in range(30):
            pt = np.array([5.0 * math.sin(k * 0.2), 5.0 * math.cos(k * 0.2), 12.0])
            rays = []
            for sid in station_ids:
                vec = pt - origins[sid]
                unit = vec / np.linalg.norm(vec)
                noise = _rodrigues_exp(rng.normal(0.0, math.radians(0.03), size=3))
                obs_dir = noise @ unit
                if sid == station_ids[2]:
                    obs_dir = drift_rot @ obs_dir
                rays.append(
                    (
                        sid,
                        (float(origins[sid][0]), float(origins[sid][1]), float(origins[sid][2])),
                        (float(obs_dir[0]), float(obs_dir[1]), float(obs_dir[2])),
                    )
                )
            watchdog.record_observation((float(pt[0]), float(pt[1]), float(pt[2])), rays)

        report = watchdog.evaluate()
        self.assertEqual(report.suspected_drifted_stations, (station_ids[2],))
        self.assertEqual(report.stations[station_ids[0]].status, "healthy")
        self.assertEqual(report.stations[station_ids[1]].status, "healthy")
        self.assertEqual(report.stations[station_ids[2]].status, "drifted")
        self.assertEqual(report.stations[station_ids[3]].status, "healthy")


if __name__ == "__main__":
    unittest.main()
