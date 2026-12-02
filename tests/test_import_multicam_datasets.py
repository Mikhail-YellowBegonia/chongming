"""Unit tests for DPJAIT and MultiCamUAVLocalization dataset parsers."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from benchmarks.importers.import_dpjait import load_dpjait_calibration, read_c3d_centroid_m
from benchmarks.importers.import_multicam_uav import (
    load_extrinsics_npz,
    load_intrinsics_csv,
    load_timestamps_csv,
)


class ImportMulticamDatasetTests(unittest.TestCase):
    def test_dpjait_calibration_and_c3d_centroid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rvec = np.array([0.2, -0.3, 0.4], dtype=np.float64)
            r_cw, _ = cv2.Rodrigues(rvec)
            pos_m = np.array([2.5, -4.0, 1.2], dtype=np.float64)
            tvec_mm = (-r_cw @ pos_m) * 1000.0
            cal_path = root / "cameras_calibration.csv"
            cal_path.write_text(
                "cam_name;cam_x[mm];cam_y[mm];cam_z[mm];"
                "cam_or_x[rad];cam_or_y[rad];cam_or_z[rad];"
                "focal_length;cx;cy;coeff_1;coeff_2;coeff_3;coeff_4\n"
                f"55260362;{tvec_mm[0]};{tvec_mm[1]};{tvec_mm[2]};"
                f"{rvec[0]};{rvec[1]};{rvec[2]};1158.7;962;541;-0.15;0.08;0.0;0.0\n",
                encoding="utf-8",
            )
            cams = load_dpjait_calibration(cal_path)
            self.assertEqual(len(cams), 1)
            np.testing.assert_allclose(cams[0]["pos_m"], pos_m, atol=1e-9)
            r_wc = np.asarray(cams[0]["rot_wc"], dtype=np.float64).reshape(3, 3)
            np.testing.assert_allclose(r_wc, r_cw.T, atol=1e-9)

            # Build minimal 1-frame, 2-marker float C3D file (data starts at block 2)
            header = bytearray(512)
            struct.pack_into("<H", header, 2, 2)  # n_points
            struct.pack_into("<H", header, 4, 0)  # n_analog_per_frame
            struct.pack_into("<H", header, 6, 1)  # first_frame
            struct.pack_into("<H", header, 8, 1)  # last_frame
            struct.pack_into("<f", header, 12, -0.01)  # negative -> float32
            struct.pack_into("<H", header, 16, 2)  # data_start_block (1-based)
            struct.pack_into("<f", header, 20, 100.0)  # 100 Hz
            data = struct.pack("<4f4f", 1000.0, 2000.0, 3000.0, 0.0, 3000.0, 4000.0, 5000.0, 0.0)
            c3d_path = root / "sample.c3d"
            c3d_path.write_bytes(bytes(header) + data)
            rate, centroids = read_c3d_centroid_m(c3d_path)
            self.assertAlmostEqual(rate, 100.0)
            np.testing.assert_allclose(centroids[0], [2.0, 3.0, 4.0], atol=1e-6)

    def test_multicam_uav_parsers_validate_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            intr_path = root / "cameraParams.csv"
            intr_path.write_text(
                "timestamp,ret_error,fx,fy,cx,cy,dist_k1,dist_k2,dist_p1,dist_p2,dist_k3,snapshots_used\n"
                "2026-03-17 13:36:07,0.2,944.0,946.0,622.0,341.0,0.04,-0.23,0.001,-0.0005,0.22,68\n",
                encoding="utf-8",
            )
            intr = load_intrinsics_csv(intr_path)
            self.assertEqual(intr["matrix_values"][0], 944.0)
            self.assertEqual(len(intr["dist_coeff"]), 5)

            r_cw = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            ext_path = root / "extrinsics_cam0.npz"
            np.savez(ext_path, rotation=r_cw.reshape(9), position=np.array([1.0, 2.0, 3.0]))
            pos, rot_wc = load_extrinsics_npz(ext_path)
            self.assertEqual(pos, [1.0, 2.0, 3.0])
            np.testing.assert_allclose(np.asarray(rot_wc).reshape(3, 3), r_cw.T, atol=1e-12)

            bad_ext = root / "bad_ext.npz"
            np.savez(bad_ext, rotation=np.eye(3).reshape(9) * 2.0, position=np.zeros(3))
            with self.assertRaises(ValueError):
                load_extrinsics_npz(bad_ext)

            ts_path = root / "timeData.csv"
            ts_path.write_text(
                "frame,timeStamp,fps\n"
                "0,2026-04-28 13:38:22.200000,30.0\n"
                "1,2026-04-28 13:38:22.233333,30.0\n",
                encoding="utf-8",
            )
            ts = load_timestamps_csv(ts_path)
            self.assertEqual(len(ts), 2)
            self.assertGreater(ts[1], ts[0])


if __name__ == "__main__":
    unittest.main()
