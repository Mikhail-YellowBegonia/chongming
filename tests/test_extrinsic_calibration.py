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
from chongming.vision.extrinsic_calibration import (
    SelfCalibrationConfig,
    StationIntrinsics,
    SyncObservation,
    calibrate_extrinsics_from_motion,
    extract_clean_single_target_frames,
)


def _look_at_enu_from_main(
    cam_pos: np.ndarray, target: np.ndarray, roll_deg: float = 0.0
) -> np.ndarray:
    """Build R_enu_from_main (camera right/down/forward) looking from cam_pos to target."""
    forward = target - cam_pos
    forward = forward / np.linalg.norm(forward)
    up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, up_world)
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    down = down / np.linalg.norm(down)
    rot = np.column_stack([right, down, forward])
    if abs(roll_deg) > 1e-9:
        rad = math.radians(roll_deg)
        c, s = math.cos(rad), math.sin(rad)
        r_roll = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        rot = rot @ r_roll
    return rot


def _rotation_error_deg(r_ref: np.ndarray, r_est: np.ndarray) -> float:
    rel = r_ref.T @ r_est
    cos_val = max(-1.0, min(1.0, (float(np.trace(rel)) - 1.0) * 0.5))
    return math.degrees(math.acos(cos_val))


def _make_camera_model(
    fx: float = 1200.0,
    fy: float = 1200.0,
    cx: float = 640.0,
    cy: float = 360.0,
    dist: tuple[float, ...] = (-0.08, 0.02, 0.0005, -0.0003, 0.0),
) -> CameraModel:
    return CameraModel(
        intrinsics=CameraIntrinsics(
            image_width_px=1280,
            image_height_px=720,
            matrix_px=(
                (fx, 0.0, cx),
                (0.0, fy, cy),
                (0.0, 0.0, 1.0),
            ),
        ),
        distortion=CameraDistortion(model="brown_conrady", coefficients=dist),
    )


def _simulate_wand_dataset(
    *,
    pixel_noise_sigma: float = 0.25,
    outlier_fraction: float = 0.0,
    seed: int = 42,
) -> tuple[
    list[StationId],
    dict[StationId, CameraModel],
    dict[StationId, np.ndarray],
    dict[StationId, np.ndarray],
    list[SyncObservation],
]:
    rng = np.random.default_rng(seed)
    station_ids = [StationId(f"st-{i}") for i in range(4)]
    positions = {
        station_ids[0]: np.array([-20.0, -18.0, 1.8], dtype=np.float64),
        station_ids[1]: np.array([22.0, -15.0, 2.2], dtype=np.float64),
        station_ids[2]: np.array([19.0, 21.0, 1.5], dtype=np.float64),
        station_ids[3]: np.array([-17.0, 20.0, 2.5], dtype=np.float64),
    }
    look_target = np.array([0.0, 0.0, 4.0], dtype=np.float64)
    rolls = [0.0, 3.5, -2.0, 5.0]
    rotations = {
        sid: _look_at_enu_from_main(positions[sid], look_target, roll_deg=rolls[idx])
        for idx, sid in enumerate(station_ids)
    }
    models = {
        sid: _make_camera_model(
            fx=1150.0 + 30.0 * idx,
            fy=1150.0 + 30.0 * idx,
            dist=(-0.06 - 0.01 * idx, 0.015, 0.0002, -0.0002, 0.0),
        )
        for idx, sid in enumerate(station_ids)
    }

    # Non-planar 3D wand trajectory sweeping across x, y, and height z
    n_frames = 140
    t = np.linspace(0.0, 4.0 * math.pi, n_frames)
    points_3d = np.column_stack(
        [
            8.0 * np.sin(t) + 2.5 * np.cos(1.7 * t),
            7.5 * np.cos(0.9 * t) - 2.0 * np.sin(2.1 * t),
            4.5 + 3.0 * np.sin(1.3 * t) + 1.2 * np.cos(2.7 * t),
        ]
    )

    observations: list[SyncObservation] = []
    for frame_i in range(n_frames):
        pt = points_3d[frame_i]
        pixels_by_station: dict[StationId, tuple[float, float]] = {}
        for sid in station_ids:
            model = models[sid]
            k_mat = np.asarray(model.intrinsics.matrix_px, dtype=np.float64)
            dist = np.asarray(model.distortion.coefficients, dtype=np.float64)
            r_cam_from_enu = rotations[sid].T
            t_cam = -(r_cam_from_enu @ positions[sid])
            p_cam = r_cam_from_enu @ pt + t_cam
            if p_cam[2] <= 0.5:
                continue
            rvec, _ = cv2.Rodrigues(r_cam_from_enu)
            proj, _ = cv2.projectPoints(
                pt.reshape(1, 3), rvec, t_cam.reshape(3, 1), k_mat, dist
            )
            uv = proj.reshape(2) + rng.normal(0.0, pixel_noise_sigma, size=2)
            if outlier_fraction > 0.0 and rng.random() < outlier_fraction:
                uv = uv + rng.uniform(-60.0, 60.0, size=2)
            if (
                0.0 <= uv[0] < model.intrinsics.image_width_px
                and 0.0 <= uv[1] < model.intrinsics.image_height_px
            ):
                pixels_by_station[sid] = (float(uv[0]), float(uv[1]))
        if len(pixels_by_station) >= 2:
            observations.append(
                SyncObservation(
                    timestamp_ns=frame_i * 40_000_000,
                    pixels_by_station=pixels_by_station,
                )
            )
    return station_ids, models, positions, rotations, observations


class ExtrinsicSelfCalibrationTests(unittest.TestCase):
    def test_blind_recovery_with_surveyed_positions_and_outliers(self) -> None:
        station_ids, models, gt_pos, gt_rot, obs = _simulate_wand_dataset(
            pixel_noise_sigma=0.25, outlier_fraction=0.06, seed=101
        )
        rng = np.random.default_rng(7)
        stations = []
        for sid in station_ids:
            noisy = gt_pos[sid] + rng.normal(0.0, 0.03, size=3)
            stations.append(
                StationIntrinsics(
                    station_id=sid,
                    camera_model=models[sid],
                    surveyed_position_enu_m=(float(noisy[0]), float(noisy[1]), float(noisy[2])),
                )
            )
        result = calibrate_extrinsics_from_motion(
            stations,
            obs,
            SelfCalibrationConfig(position_prior_sigma_m=0.05),
        )
        self.assertEqual(result.gauge_mode, "surveyed_positions")
        self.assertLess(result.reprojection_rmse_px, 0.5)
        self.assertLess(result.median_reprojection_error_px, 0.4)
        for sid in station_ids:
            est = result.stations[sid]
            rot_err_deg = _rotation_error_deg(
                gt_rot[sid], np.asarray(est.rotation_enu_from_main, dtype=np.float64)
            )
            pos_err_m = float(
                np.linalg.norm(
                    gt_pos[sid] - np.asarray(est.position_enu_m, dtype=np.float64)
                )
            )
            self.assertLess(rot_err_deg, 0.15, f"{sid} rotation error {rot_err_deg:.4f} deg")
            self.assertLess(pos_err_m, 0.08, f"{sid} position error {pos_err_m:.4f} m")

    def test_blind_recovery_fixed_surveyed_positions_sub_hundredth_degree(self) -> None:
        station_ids, models, gt_pos, gt_rot, obs = _simulate_wand_dataset(
            pixel_noise_sigma=0.15, outlier_fraction=0.0, seed=202
        )
        stations = [
            StationIntrinsics(
                station_id=sid,
                camera_model=models[sid],
                surveyed_position_enu_m=(
                    float(gt_pos[sid][0]),
                    float(gt_pos[sid][1]),
                    float(gt_pos[sid][2]),
                ),
            )
            for sid in station_ids
        ]
        result = calibrate_extrinsics_from_motion(
            stations,
            obs,
            SelfCalibrationConfig(fix_surveyed_positions=True),
        )
        self.assertEqual(result.gauge_mode, "surveyed_positions")
        self.assertLess(result.reprojection_rmse_px, 0.25)
        for sid in station_ids:
            est = result.stations[sid]
            rot_err_deg = _rotation_error_deg(
                gt_rot[sid], np.asarray(est.rotation_enu_from_main, dtype=np.float64)
            )
            self.assertLess(rot_err_deg, 0.02, f"{sid} rotation error {rot_err_deg:.4f} deg")

    def test_blind_recovery_baseline_scale_only(self) -> None:
        station_ids, models, gt_pos, gt_rot, obs = _simulate_wand_dataset(
            pixel_noise_sigma=0.15, outlier_fraction=0.0, seed=303
        )
        known_dist = float(np.linalg.norm(gt_pos[station_ids[1]] - gt_pos[station_ids[0]]))
        stations = [
            StationIntrinsics(station_id=sid, camera_model=models[sid])
            for sid in station_ids
        ]
        result = calibrate_extrinsics_from_motion(
            stations,
            obs,
            SelfCalibrationConfig(
                known_baseline=(station_ids[0], station_ids[1], known_dist)
            ),
        )
        self.assertEqual(result.gauge_mode, "baseline_scale")
        self.assertLess(result.reprojection_rmse_px, 0.3)

        # Verify pairwise relative rotations and pairwise distances are metric-accurate
        for i in range(len(station_ids)):
            for j in range(i + 1, len(station_ids)):
                sa, sb = station_ids[i], station_ids[j]
                gt_rel_r = gt_rot[sa].T @ gt_rot[sb]
                est_ra = np.asarray(result.stations[sa].rotation_enu_from_main)
                est_rb = np.asarray(result.stations[sb].rotation_enu_from_main)
                est_rel_r = est_ra.T @ est_rb
                self.assertLess(_rotation_error_deg(gt_rel_r, est_rel_r), 0.05)

                gt_d = float(np.linalg.norm(gt_pos[sb] - gt_pos[sa]))
                est_d = float(
                    np.linalg.norm(
                        np.asarray(result.stations[sb].position_enu_m)
                        - np.asarray(result.stations[sa].position_enu_m)
                    )
                )
                self.assertAlmostEqual(est_d, gt_d, delta=0.05)

    def test_extract_clean_single_target_frames_drops_clutter(self) -> None:
        s0, s1, s2 = StationId("s0"), StationId("s1"), StationId("s2")
        detections = {
            s0: [(100_000_000, (10.0, 20.0)), (200_000_000, (30.0, 40.0))],
            s1: [
                (105_000_000, (15.0, 25.0)),
                (202_000_000, (35.0, 45.0)),
                (204_000_000, (99.0, 99.0)),  # clutter duplicate in same bucket
            ],
            s2: [(108_000_000, (18.0, 28.0)), (205_000_000, (38.0, 48.0))],
        }
        synced = extract_clean_single_target_frames(
            detections, time_tolerance_ns=20_000_000, min_stations=2
        )
        self.assertEqual(len(synced), 2)
        self.assertEqual(set(synced[0].pixels_by_station.keys()), {s0, s1, s2})
        # s1 dropped in bucket 2 due to 2 detections, leaving s0 and s2
        self.assertEqual(set(synced[1].pixels_by_station.keys()), {s0, s2})

    def test_rejects_insufficient_observations(self) -> None:
        s0, s1 = StationId("s0"), StationId("s1")
        model = _make_camera_model()
        stations = [
            StationIntrinsics(station_id=s0, camera_model=model),
            StationIntrinsics(station_id=s1, camera_model=model),
        ]
        obs = [
            SyncObservation(timestamp_ns=i * 1000, pixels_by_station={s0: (100.0, 100.0), s1: (200.0, 200.0)})
            for i in range(5)
        ]
        with self.assertRaises(ValueError):
            calibrate_extrinsics_from_motion(stations, obs)


if __name__ == "__main__":
    unittest.main()
