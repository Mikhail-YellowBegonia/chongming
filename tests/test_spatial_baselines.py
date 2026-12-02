"""Unit tests for drop-in Spatial (3D) competitor baselines."""

from __future__ import annotations

import math
import unittest

import numpy as np

from benchmarks.spatial_baselines import (
    EpipolarHungarianBAKalmanTracker,
    RansacRayVotingTracker,
    TriangulateJPDA3DTracker,
)
from benchmarks.spatial_baselines.geometry import (
    extract_window_rays,
    gated_bipartite_match,
    linear_sum_assignment,
    refine_triangulation_huber_gn,
    triangulate_multiview_hungarian,
)
from chongming.contracts import model as m


def _orthonormal_basis(d: np.ndarray) -> tuple[m.Vec3, m.Vec3, m.Vec3]:
    dn = d / np.linalg.norm(d)
    ref = np.array([0.0, 0.0, 1.0]) if abs(dn[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ref, dn)
    u /= np.linalg.norm(u)
    v = np.cross(dn, u)
    v /= np.linalg.norm(v)
    return (
        (float(u[0]), float(u[1]), float(u[2])),
        (float(v[0]), float(v[1]), float(v[2])),
        (float(dn[0]), float(dn[1]), float(dn[2])),
    )


def _make_ray(
    station_id: str,
    origin: tuple[float, float, float],
    target: tuple[float, float, float],
    t_ns: int = 1_000_000_000,
    seq: int = 1,
    ang_std_rad: float = 1e-3,
    direction_override: np.ndarray | None = None,
) -> m.RayEvent:
    orig_arr = np.asarray(origin, dtype=np.float64)
    raw_dir = (
        np.asarray(direction_override, dtype=np.float64)
        if direction_override is not None
        else np.asarray(target, dtype=np.float64) - orig_arr
    )
    u_vec, v_vec, d_vec = _orthonormal_basis(raw_dir)
    sid = m.StationId(station_id)
    sess = m.SessionId(f"sess-{station_id}")
    digest = m.ConfigDigest(f"cfg-{station_id}")
    world = m.WorldFrameId("world-enu")
    cap = m.CaptureTime(
        clock_domain_id="clk",
        exposure_start_ns=t_ns,
        exposure_end_ns=t_ns,
        clock_uncertainty_ns=0,
        rolling_shutter_model="none",
    )
    proc = m.ProcessingTime(clock_domain_id="clk", time_ns=t_ns)
    interval = m.TimeInterval(clock_domain_id="clk", start_ns=0, end_ns=None)
    sol_ref = m.CalibrationSolutionRef(
        station_id=sid,
        station_session_id=sess,
        solution_id=m.CalibrationSolutionId(f"sol-{station_id}"),
    )
    ang_var = ang_std_rad**2
    zero3: m.Matrix3x3 = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    return m.RayEvent(
        envelope=m.EventEnvelope(
            schema_version="event-v1",
            event_type=m.EventType.RAY,
            station_id=sid,
            station_session_id=sess,
            sequence_no=seq,
            station_config_digest=digest,
        ),
        frame_id=m.FrameId(f"{station_id}-f{seq}"),
        local_track_id=None,
        capture_time=cap,
        world_frame_id=world,
        calibration_solution_ref=sol_ref,
        calibration_usage=m.CalibrationUsage.VALID,
        calibration_evidence=m.CalibrationUseEvidence(
            state_version=1,
            last_trusted_time=proc,
            solution_accepted_time=proc,
            solution_reference_capture_time=cap,
            solution_valid_interval=interval,
            usable_interval=interval,
            reason_codes=(),
        ),
        ray_origin_enu_m=origin,
        ray_direction_enu_unit=d_vec,
        uncertainty=m.RayUncertainty(
            model="tangent_gaussian_v1",
            tangent_u_enu_unit=u_vec,
            tangent_v_enu_unit=v_vec,
            independent_angular_covariance_rad2=((ang_var, 0.0), (0.0, ang_var)),
            independent_origin_covariance_m2=zero3,
            shared_installation_state_ref=m.InstallationStateRef(
                station_id=sid,
                config_digest=digest,
                state_version="1",
            ),
            shared_calibration_solution_ref=sol_ref,
        ),
        detection_score=1.0,
        detection_score_definition=m.ScoreDefinition(
            definition_id="score-v1",
            kind=m.ScoreKind.RANKING,
            minimum=0.0,
            maximum=None,
            cross_station_comparison_group=None,
        ),
        track_quality=None,
        track_quality_definition=None,
        quality_flags=(),
    )


_ORIGINS: list[tuple[str, tuple[float, float, float]]] = [
    ("cam0", (-3.5, -5.0, 0.4)),
    ("cam1", (3.5, -5.0, 0.4)),
    ("cam2", (3.5, 4.5, 0.4)),
    ("cam3", (-3.5, 4.5, 0.4)),
]


def _rays_for_targets(
    targets: list[tuple[float, float, float]],
    t_ns: int,
    *,
    stations: list[tuple[str, tuple[float, float, float]]] | None = None,
) -> list[m.RayEvent]:
    cams = stations if stations is not None else _ORIGINS
    out: list[m.RayEvent] = []
    seq = 1
    for sid, orig in cams:
        for tgt in targets:
            out.append(_make_ray(sid, orig, tgt, t_ns=t_ns, seq=seq))
            seq += 1
    return out


class SpatialBaselinesTests(unittest.TestCase):
    def test_hungarian_and_gated_matching(self) -> None:
        cost = np.array([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0]], dtype=np.float64)
        rows, cols = linear_sum_assignment(cost)
        self.assertEqual(rows.tolist(), [0, 1])
        self.assertAlmostEqual(float(cost[rows, cols].sum()), 3.0)

        cost_tall = cost.T
        r2, c2 = linear_sum_assignment(cost_tall)
        self.assertEqual(len(r2), 2)
        self.assertAlmostEqual(float(cost_tall[r2, c2].sum()), 3.0)

        gated_cost = np.array([[0.1, 0.8], [0.9, 0.2]], dtype=np.float64)
        matches = gated_bipartite_match(gated_cost, gate=0.5)
        self.assertEqual([(r, c) for r, c, _ in matches], [(0, 0), (1, 1)])

    def test_huber_triangulation_accuracy_and_outlier_resistance(self) -> None:
        truth = np.array([0.4, -0.8, 1.8], dtype=np.float64)
        rays = _rays_for_targets([(0.4, -0.8, 1.8)], t_ns=1_000_000_000)
        # Perturb cam3 ray slightly within perpendicular gate (~0.15m) to test Huber robustness.
        bad_dir = np.asarray(rays[3].ray_direction_enu_unit) + np.array([0.02, 0.0, 0.0])
        rays[3] = _make_ray(
            "cam3",
            _ORIGINS[3][1],
            (0.4, -0.8, 1.8),
            t_ns=1_000_000_000,
            seq=99,
            direction_override=bad_dir,
        )
        w_rays = extract_window_rays(rays)
        res = refine_triangulation_huber_gn(w_rays, (0, 1, 2, 3), max_perp_m=0.5)
        self.assertIsNotNone(res)
        assert res is not None
        pos, cov, _ = res
        self.assertLess(float(np.linalg.norm(pos - truth)), 0.04)
        self.assertTrue(np.all(np.linalg.eigvalsh(cov) > 0.0))

    def test_multiview_cycle_consistency_and_multi_target_separation(self) -> None:
        t1 = (1.2, 0.5, 1.5)
        t2 = (-0.8, -1.0, 2.1)
        rays = _rays_for_targets([t1, t2], t_ns=1_000_000_000)
        # Add a split-blob near-duplicate ray on cam0 for t1 (should not emit duplicate 3D point).
        dup_dir = np.asarray(rays[0].ray_direction_enu_unit) + np.array([0.008, 0.0, 0.0])
        rays.append(_make_ray("cam0", _ORIGINS[0][1], t1, seq=999, direction_override=dup_dir))
        w_rays = extract_window_rays(rays)
        cands = triangulate_multiview_hungarian(w_rays, min_stations=3)
        self.assertEqual(len(cands), 2)
        pts = [c.position_enu_m for c in cands]
        d_t1 = min(float(np.linalg.norm(p - np.array(t1))) for p in pts)
        d_t2 = min(float(np.linalg.norm(p - np.array(t2))) for p in pts)
        self.assertLess(d_t1, 0.05)
        self.assertLess(d_t2, 0.05)

    def test_epipolar_hungarian_ba_kalman_seeding_and_two_station_continuation(self) -> None:
        tracker = EpipolarHungarianBAKalmanTracker(())
        dt = 40_000_000

        # 2-station-only ghost for 4 frames must NEVER confirm or emit.
        for k in range(4):
            ghost_rays = _rays_for_targets([(0.0, 0.0, 1.5)], k * dt, stations=_ORIGINS[:2])
            self.assertEqual(tracker.step(k * dt, ghost_rays), [])

        # Real 3-station seeding for 3 frames -> confirms on 3rd hit, then continues on 2 stations.
        outputs: list[list[np.ndarray]] = []
        for k in range(4, 10):
            t_ns = k * dt
            tgt = (0.1 * (k - 4), 0.2, 1.6)
            cams = _ORIGINS[:3] if k < 7 else _ORIGINS[:2]
            out = tracker.step(t_ns, _rays_for_targets([tgt], t_ns, stations=cams))
            outputs.append(out)
        self.assertEqual([len(o) for o in outputs], [0, 0, 1, 1, 1, 1])

        # Missed frame -> coasting must NOT emit false positive.
        self.assertEqual(tracker.step(10 * dt, []), [])

    def test_triangulate_jpda_3d_crossing_targets(self) -> None:
        tracker = TriangulateJPDA3DTracker(())
        dt = 40_000_000
        for k in range(15):
            t_ns = k * dt
            s = (k - 7) * 0.12
            tgt_a = (s, 0.5 + 0.1 * s, 1.5)
            tgt_b = (s, -0.5 - 0.1 * s, 1.5 + 0.05 * math.sin(k))
            out = tracker.step(t_ns, _rays_for_targets([tgt_a, tgt_b], t_ns))
            if k >= 2:
                self.assertEqual(
                    len(out), 2, f"Expected 2 separated tracks at step {k}, got {len(out)}"
                )

    def test_ransac_ray_voting_high_clutter(self) -> None:
        tracker = RansacRayVotingTracker(())
        t1 = (0.5, 0.5, 1.4)
        t2 = (-1.0, 1.2, 2.0)
        rays = _rays_for_targets([t1, t2], t_ns=1_000_000_000)
        # Inject 16 single-camera clutter rays (>65% clutter ratio) aimed away from each other.
        for idx in range(16):
            sid, orig = _ORIGINS[idx % 4]
            az = 0.4 * idx + 0.15 * (idx % 4)
            fake_dir = np.array(
                [math.cos(az), math.sin(az), 0.3 + 0.15 * (idx % 4)],
                dtype=np.float64,
            )
            rays.append(_make_ray(sid, orig, t1, seq=1000 + idx, direction_override=fake_dir))

        out = tracker.step(1_000_000_000, rays)
        self.assertEqual(len(out), 2)
        self.assertLess(min(float(np.linalg.norm(p - np.array(t1))) for p in out), 0.02)
        self.assertLess(min(float(np.linalg.norm(p - np.array(t2))) for p in out), 0.02)

    def test_online_causality_prefix_invariance(self) -> None:
        dt = 40_000_000
        stream = [
            (k * dt, _rays_for_targets([(0.05 * k, 0.1, 1.5), (-0.5, 0.04 * k, 1.8)], k * dt))
            for k in range(8)
        ]
        for cls in (
            EpipolarHungarianBAKalmanTracker,
            TriangulateJPDA3DTracker,
            RansacRayVotingTracker,
        ):
            full_tracker = cls(())
            prefix_tracker = cls(())
            full_out = [full_tracker.step(t, r) for t, r in stream]
            prefix_out = [prefix_tracker.step(t, r) for t, r in stream[:5]]
            for step_idx in range(5):
                self.assertEqual(len(full_out[step_idx]), len(prefix_out[step_idx]))
                for p_full, p_pref in zip(full_out[step_idx], prefix_out[step_idx], strict=True):
                    np.testing.assert_allclose(p_full, p_pref, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
