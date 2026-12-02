"""Unit tests for Planar-Only and Spatial-Only 5-axis benchmark suite."""

from __future__ import annotations

import unittest

import numpy as np

from benchmarks.benchmark_suite import (
    SPATIAL_TRACKER_REGISTRY,
    _triangulate_rays_linear,
    d_eff_bin,
    match_one_to_one,
    score_planar_only,
)


class BenchmarkSuiteTests(unittest.TestCase):
    def test_d_eff_bins(self) -> None:
        self.assertEqual(d_eff_bin(2.5), "<4px")
        self.assertEqual(d_eff_bin(6.0), "4-8px")
        self.assertEqual(d_eff_bin(12.0), "8-16px")
        self.assertEqual(d_eff_bin(24.0), ">16px")

    def test_planar_only_scoring_and_fp_buckets(self) -> None:
        gt = {
            50: {"d1": (np.array([100.0, 100.0]), 12.0)},
            51: {"d1": (np.array([104.0, 100.0]), 12.0)},
        }
        preds = {
            # Frame 50: 1 TP (2 px err), 1 duplicate (<20 px), 1 near-miss (30 px), 1 far (200 px)
            50: [
                np.array([102.0, 100.0]),
                np.array([105.0, 100.0]),
                np.array([130.0, 100.0]),
                np.array([300.0, 100.0]),
            ],
            # Frame 51: missed
            51: [],
        }
        res = score_planar_only(
            gt_by_frame=gt,
            pred_by_frame=preds,
            s_scale=2.0,
            primary_gate_px=20.0,
            warmup_frames=50,
        )
        self.assertEqual(res["n_truth"], 2)
        self.assertAlmostEqual(res["recall"], 0.5)
        self.assertAlmostEqual(res["precision"], 0.25)
        self.assertEqual(res["fp_buckets"], {"dup": 1, "near_miss": 1, "far": 1})
        self.assertEqual(res["d_eff_p50_px"], 6.0)
        self.assertIn("4-8px", res["recall_by_d_eff_bin"])

    def test_match_one_to_one_and_linear_triangulation(self) -> None:
        gt = {"a": np.array([0.0, 0.0, 1.0]), "b": np.array([2.0, 0.0, 1.0])}
        preds = [np.array([0.1, 0.0, 1.0]), np.array([2.2, 0.0, 1.0])]
        matched, unmatched = match_one_to_one(gt, preds, 0.5)
        self.assertEqual(set(matched.keys()), {"a", "b"})
        self.assertEqual(unmatched, [])

        # 3 orthogonal-ish rays meeting at (1, 2, 3)
        target = np.array([1.0, 2.0, 3.0])
        origins = [
            np.array([0.0, 0.0, 0.0]),
            np.array([4.0, 0.0, 0.0]),
            np.array([0.0, 4.0, 0.0]),
        ]
        rays = [(o, (target - o) / np.linalg.norm(target - o)) for o in origins]
        pt, max_res = _triangulate_rays_linear(rays)
        self.assertLess(float(np.linalg.norm(pt - target)), 1e-9)
        self.assertLess(max_res, 1e-9)

    def test_spatial_tracker_registry(self) -> None:
        self.assertEqual(
            set(SPATIAL_TRACKER_REGISTRY),
            {
                "epipolar-hungarian-ba-kalman",
                "triangulate-jpda-3d",
                "ransac-ray-voting",
            },
        )


if __name__ == "__main__":
    unittest.main()
