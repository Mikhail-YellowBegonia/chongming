from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path

from benchmarks.importers.import_eth_dataset3 import (
    import_eth_dataset3,
    load_eth_calibration,
    load_eth_detections,
    load_eth_rtk,
)
from chongming_scorer.storage import TestScenePackage


def _find_ffmpeg() -> str | None:
    return shutil.which(os.environ.get("CHONGMING_FFMPEG") or "ffmpeg")


def _find_ffprobe() -> str | None:
    return shutil.which("ffprobe")


def _write_synthetic_mp4(
    ffmpeg: str, path: Path, *, width: int, height: int, fps: int, frames: int
) -> None:
    duration_s = frames / fps
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={width}x{height}:rate={fps}",
            "-t",
            f"{duration_s:.6f}",
            "-c:v",
            "libx264",
            "-bf",
            "0",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


def _write_calib_json(
    path: Path, *, width: int, height: int, fps: float, dist_len: int = 5
) -> None:
    dist = [-0.01, 0.05, 0.0, 0.0, -0.02][:dist_len]
    payload = {
        "K-matrix": [[500.0, 0.0, width / 2.0], [0.0, 500.0, height / 2.0], [0.0, 0.0, 1.0]],
        "distCoeff": dist,
        "fps": fps,
        "resolution": [width, height],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


class EthDataset3ImportTests(unittest.TestCase):
    def test_load_eth_detections_parses_zeros_and_rejects_gaps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            det_path = Path(tmp) / "cam5.txt"
            det_path.write_text(
                " frame no.            x            y\n"
                "1.000000   0.00000000   0.00000000\n"
                "2.000000 123.50000000 45.25000000\n",
                encoding="utf-8",
            )
            parsed = load_eth_detections(det_path)
            self.assertEqual(parsed, [None, (2, 123.5, 45.25)])

            bad_gap = Path(tmp) / "bad_gap.txt"
            bad_gap.write_text(
                " frame no. x y\n1.0 10.0 20.0\n3.0 11.0 21.0\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_eth_detections(bad_gap)

            bad_nan = Path(tmp) / "bad_nan.txt"
            bad_nan.write_text(" frame no. x y\n1.0 nan 20.0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_eth_detections(bad_nan)

    def test_load_eth_calibration_pads_four_coeff_distortion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cal4 = Path(tmp) / "c4.json"
            _write_calib_json(cal4, width=64, height=48, fps=25.0, dist_len=4)
            loaded = load_eth_calibration(cal4)
            self.assertEqual(len(loaded["dist_coeff"]), 5)
            self.assertEqual(loaded["dist_coeff"][4], 0.0)

            bad_k = Path(tmp) / "bad.json"
            bad_k.write_text(
                json.dumps(
                    {
                        "K-matrix": [[0.0, 0.0, 32.0]],
                        "distCoeff": [0, 0, 0, 0],
                        "fps": 25,
                        "resolution": [64, 48],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_eth_calibration(bad_k)

    def test_load_eth_rtk_skips_comment_and_validates_xyz(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rtk_path = Path(tmp) / "rtk.txt"
            rtk_path.write_text(
                "# FixPosition F2 GT_ENU\n1.0 2.0 3.0\n4.0 5.0 6.0\n", encoding="utf-8"
            )
            self.assertEqual(load_eth_rtk(rtk_path), [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)])

            bad_rtk = Path(tmp) / "bad_rtk.txt"
            bad_rtk.write_text("1.0 2.0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_eth_rtk(bad_rtk)

    @unittest.skipUnless(
        _find_ffmpeg() is not None, "FFmpeg is required for Test Scene video tests"
    )
    def test_import_eth_dataset3_single_and_multiview(self) -> None:
        ffmpeg = _find_ffmpeg()
        assert ffmpeg is not None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "eth"
            (root / "dataset3/detections").mkdir(parents=True)
            (root / "dataset3/trajectory").mkdir(parents=True)

            _write_calib_json(
                root / "calibration/sonyG/sonyG_2.json", width=64, height=48, fps=25.0
            )
            _write_calib_json(root / "calibration/mate7/mate7.json", width=64, height=48, fps=25.0)

            _write_synthetic_mp4(
                ffmpeg, root / "dataset3/cam5.mp4", width=64, height=48, fps=25, frames=12
            )
            _write_synthetic_mp4(
                ffmpeg, root / "dataset3/cam1.mp4", width=64, height=48, fps=25, frames=12
            )

            det5_lines = [" frame no. x y"]
            det1_lines = [" frame no. x y"]
            for fno in range(1, 13):
                if fno <= 4:
                    det5_lines.append(f"{fno}.000000 0.00000000 0.00000000")
                    det1_lines.append(f"{fno}.000000 0.00000000 0.00000000")
                else:
                    det5_lines.append(f"{fno}.000000 {10.0 + fno:.3f} {12.0 + fno:.3f}")
                    det1_lines.append(f"{fno}.000000 {20.0 + fno:.3f} {15.0 + fno:.3f}")
            (root / "dataset3/detections/cam5.txt").write_text(
                "\n".join(det5_lines) + "\n", encoding="utf-8"
            )
            (root / "dataset3/detections/cam1.txt").write_text(
                "\n".join(det1_lines) + "\n", encoding="utf-8"
            )
            (root / "dataset3/trajectory/rtk.txt").write_text(
                "# FixPosition F2 GT_ENU\n0.0 0.0 10.0\n1.0 0.5 11.0\n2.0 1.0 12.0\n3.0 1.5 13.0\n",
                encoding="utf-8",
            )

            single_out = Path(tmp) / "scene_single"
            import_eth_dataset3(
                dataset_root=root,
                output=single_out,
                cameras=["cam5"],
                start_s=0.04,
                duration_s=0.37,
                time_offset_overrides={"cam5": 0.0},
                rtk_hz=5.0,
                rtk_t0_s=0.0,
                gop=4,
            )
            scene1 = TestScenePackage.open(single_out, verify_hashes=True, verify_videos=True)
            entries1 = list(scene1.iter_frame_index())
            truths1 = list(scene1.iter_truth_frames())
            self.assertEqual(len(entries1), 10)
            self.assertEqual(entries1[0].frame_id, "eth-d3-cam5:src2:f0")
            self.assertEqual(scene1.manifest["video"]["video/eth-d3-cam5-main.mp4"]["gop_size"], 4)
            ffprobe = _find_ffprobe()
            self.assertIsNotNone(ffprobe)
            assert ffprobe is not None
            pkt_flags = subprocess.check_output(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "packet=flags",
                    "-of",
                    "csv=p=0",
                    str(single_out / "video/eth-d3-cam5-main.mp4"),
                ],
                text=True,
            ).splitlines()
            kf_indices = [idx for idx, flag in enumerate(pkt_flags) if "K" in flag]
            self.assertGreaterEqual(len(kf_indices), 3)
            self.assertEqual(kf_indices[0], 0)
            self.assertTrue(all(b - a <= 4 for a, b in pairwise(kf_indices)))
            self.assertEqual(len(truths1), 7)
            self.assertEqual(len(truths1[0].projections), 1)
            self.assertEqual(truths1[0].projections[0].frame_id, "eth-d3-cam5:src5:f3")
            self.assertEqual(len(truths1[0].targets), 1)

            with self.assertRaises(ValueError):
                import_eth_dataset3(
                    dataset_root=root,
                    output=Path(tmp) / "bad_gop",
                    cameras=["cam5"],
                    start_s=0.04,
                    duration_s=0.37,
                    time_offset_overrides={"cam5": 0.0},
                    gop=0,
                )

            with self.assertRaises(FileExistsError):
                import_eth_dataset3(
                    dataset_root=root,
                    output=single_out,
                    cameras=["cam5"],
                    start_s=0.04,
                    duration_s=0.37,
                    time_offset_overrides={"cam5": 0.0},
                )

            dual_out = Path(tmp) / "scene_dual"
            import_eth_dataset3(
                dataset_root=root,
                output=dual_out,
                cameras=["cam5", "cam1"],
                start_s=0.04,
                duration_s=0.37,
                time_offset_overrides={"cam5": 0.0, "cam1": 0.0},
                rtk_hz=5.0,
                rtk_t0_s=0.0,
            )
            scene2 = TestScenePackage.open(dual_out, verify_hashes=True, verify_videos=True)
            entries2 = list(scene2.iter_frame_index())
            truths2 = list(scene2.iter_truth_frames())
            self.assertEqual(len(entries2), 20)
            self.assertEqual(len(truths2), 7)
            self.assertEqual(len(truths2[0].projections), 2)
            self.assertEqual(
                {p.station_id for p in truths2[0].projections},
                {"eth-d3-cam5", "eth-d3-cam1"},
            )


if __name__ == "__main__":
    unittest.main()
