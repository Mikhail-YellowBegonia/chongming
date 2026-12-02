"""Unit tests for Edge-style 3D TemporalContinuityTrackingModule."""

from __future__ import annotations

import unittest

from chongming.contracts import model as m
from chongming.modules.fusion_continuity import (
    ContinuityPolicy,
    TemporalContinuityTrackingModule,
)


def _meas(
    mid: str,
    t_ns: int,
    pos: tuple[float, float, float],
    stations: tuple[str, ...],
) -> m.FusionMeasurement:
    return m.FusionMeasurement(
        center_session_id=m.SessionId("center-1"),
        measurement_id=m.MeasurementId(mid),
        clock_domain_id="clock-1",
        world_frame_id=m.WorldFrameId("world-1"),
        reference_time_ns=t_ns,
        support_exposure_span_ns=0,
        status=m.FusionStatus.LOCATED,
        position_enu_m=pos,
        conditional_position_covariance_enu_m2=(
            (0.01, 0.0, 0.0),
            (0.0, 0.01, 0.0),
            (0.0, 0.0, 0.01),
        ),
        motion_alignment=None,
        supporting_ray_event_ids=(),
        supporting_station_ids=tuple(m.StationId(s) for s in stations),
        residuals_m=(0.01,) * len(stations),
        geometry_condition=1.0,
        minimum_intersection_angle_rad=0.5,
        association_hypothesis_id=None,
        reason_codes=(),
    )


class TemporalContinuityTrackingTests(unittest.TestCase):
    def _make_tracker(
        self, policy: ContinuityPolicy | None = None
    ) -> TemporalContinuityTrackingModule:
        return TemporalContinuityTrackingModule(
            center_session_id=m.SessionId("center-1"),
            clock_domain_id="clock-1",
            world_frame_id=m.WorldFrameId("world-1"),
            policy=policy,
        )

    def test_confirmation_delay_and_id_continuity(self) -> None:
        tracker = self._make_tracker(ContinuityPolicy(confirmation_count=5))
        dt = 40_000_000
        track_ids: list[m.TrackId] = []
        lifecycles: list[m.TrackLifecycle] = []
        for i in range(6):
            t_ns = (i + 1) * dt
            evs = tracker.update(
                (_meas(f"m{i}", t_ns, (0.2 * i, 0.0, 1.0), ("s1", "s2", "s3")),),
                "clock-1",
                t_ns,
            )
            self.assertEqual(len(evs), 1)
            track_ids.append(evs[0].track_id)
            lifecycles.append(evs[0].lifecycle)
        self.assertEqual(len(set(track_ids)), 1)
        self.assertEqual(
            lifecycles,
            [
                m.TrackLifecycle.TENTATIVE,
                m.TrackLifecycle.TENTATIVE,
                m.TrackLifecycle.TENTATIVE,
                m.TrackLifecycle.TENTATIVE,
                m.TrackLifecycle.CONFIRMED,
                m.TrackLifecycle.CONFIRMED,
            ],
        )

    def test_sporadic_ghost_expires_before_confirmation(self) -> None:
        tracker = self._make_tracker(
            ContinuityPolicy(confirmation_count=5, tentative_max_miss_count=1)
        )
        dt = 40_000_000
        # 2 hits then 2 misses -> must be DELETED, never CONFIRMED
        e1 = tracker.update(
            (_meas("m1", 1 * dt, (1.0, 0.0, 1.0), ("s1", "s2", "s3")),), "clock-1", 1 * dt
        )
        e2 = tracker.update(
            (_meas("m2", 2 * dt, (1.0, 0.0, 1.0), ("s1", "s2", "s3")),), "clock-1", 2 * dt
        )
        e3 = tracker.update((), "clock-1", 3 * dt)
        e4 = tracker.update((), "clock-1", 4 * dt)
        self.assertEqual(e1[0].lifecycle, m.TrackLifecycle.TENTATIVE)
        self.assertEqual(e2[0].lifecycle, m.TrackLifecycle.TENTATIVE)
        self.assertEqual(e3, ())
        self.assertEqual(len(e4), 1)
        self.assertEqual(e4[0].lifecycle, m.TrackLifecycle.DELETED)
        self.assertIsNone(e4[0].position_enu_m)

    def test_two_station_cannot_seed_but_continues_confirmed_within_tight_gate(self) -> None:
        tracker = self._make_tracker(
            ContinuityPolicy(
                confirmation_count=3,
                association_gate_m=1.0,
                two_station_gate_m=0.5,
                min_seed_stations=3,
            )
        )
        dt = 40_000_000
        # Pure 2-station ghost must never seed a track
        ev0 = tracker.update(
            (_meas("g0", 1 * dt, (5.0, 5.0, 1.0), ("s1", "s2")),), "clock-1", 1 * dt
        )
        self.assertEqual(ev0, ())

        # Confirm a real track with 3 consecutive 3-station hits
        for i in range(3):
            t_ns = (i + 2) * dt
            evs = tracker.update(
                (_meas(f"r{i}", t_ns, (0.0, 0.0, 1.0), ("s1", "s2", "s3")),),
                "clock-1",
                t_ns,
            )
        self.assertEqual(evs[0].lifecycle, m.TrackLifecycle.CONFIRMED)
        real_tid = evs[0].track_id

        # 2-station measurement at 0.3 m (<= 0.5 m) continues the confirmed track
        ev_cont = tracker.update(
            (_meas("c2", 5 * dt, (0.3, 0.0, 1.0), ("s1", "s2")),),
            "clock-1",
            5 * dt,
        )
        self.assertEqual(len(ev_cont), 1)
        self.assertEqual(ev_cont[0].track_id, real_tid)
        self.assertEqual(ev_cont[0].lifecycle, m.TrackLifecycle.CONFIRMED)
        self.assertIn("two_station_continuation", ev_cont[0].reason_codes)

        # 2-station measurement at 0.8 m (> 0.5 m tight gate, even though < 1.0 m) is rejected
        ev_far = tracker.update(
            (_meas("c_far", 6 * dt, (1.1, 0.0, 1.0), ("s1", "s2")),),
            "clock-1",
            6 * dt,
        )
        # Confirmed track transitions to COASTING (with position_enu_m=None), not updated by far 2-station
        self.assertEqual(len(ev_far), 1)
        self.assertEqual(ev_far[0].lifecycle, m.TrackLifecycle.COASTING)
        self.assertIsNone(ev_far[0].position_enu_m)

    def test_coasting_does_not_emit_positions_and_deletes_after_miss_budget(self) -> None:
        tracker = self._make_tracker(ContinuityPolicy(confirmation_count=2, delete_miss_count=3))
        dt = 40_000_000
        tracker.update(
            (_meas("m1", 1 * dt, (0.0, 0.0, 1.0), ("s1", "s2", "s3")),), "clock-1", 1 * dt
        )
        e_conf = tracker.update(
            (_meas("m2", 2 * dt, (0.0, 0.0, 1.0), ("s1", "s2", "s3")),), "clock-1", 2 * dt
        )
        self.assertEqual(e_conf[0].lifecycle, m.TrackLifecycle.CONFIRMED)

        # Miss 1: emits COASTING once with position_enu_m=None
        e_m1 = tracker.update((), "clock-1", 3 * dt)
        self.assertEqual(len(e_m1), 1)
        self.assertEqual(e_m1[0].lifecycle, m.TrackLifecycle.COASTING)
        self.assertIsNone(e_m1[0].position_enu_m)

        # Miss 2 & 3: silent (no predicted coast FP positions)
        self.assertEqual(tracker.update((), "clock-1", 4 * dt), ())
        self.assertEqual(tracker.update((), "clock-1", 5 * dt), ())

        # Miss 4 (> delete_miss_count=3): DELETED
        e_del = tracker.update((), "clock-1", 6 * dt)
        self.assertEqual(len(e_del), 1)
        self.assertEqual(e_del[0].lifecycle, m.TrackLifecycle.DELETED)

    def test_cv_kalman_estimates_velocity_and_separates_two_targets(self) -> None:
        tracker = self._make_tracker(ContinuityPolicy(confirmation_count=3, association_gate_m=2.0))
        dt = 50_000_000  # 0.05 s
        for i in range(5):
            t_ns = (i + 1) * dt
            m_a = _meas(f"a{i}", t_ns, (0.5 * i, 0.0, 2.0), ("s1", "s2", "s3"))
            m_b = _meas(f"b{i}", t_ns, (0.0, 0.5 * i + 3.0, 2.0), ("s1", "s2", "s3"))
            evs = tracker.update((m_a, m_b), "clock-1", t_ns)
            self.assertEqual(len(evs), 2)
        confirmed = [e for e in evs if e.lifecycle is m.TrackLifecycle.CONFIRMED]
        self.assertEqual(len(confirmed), 2)
        for ev in confirmed:
            self.assertIsNotNone(ev.velocity_enu_mps)
            self.assertIsNotNone(ev.conditional_state_covariance)
            assert ev.velocity_enu_mps is not None
            speed = sum(v * v for v in ev.velocity_enu_mps) ** 0.5
            self.assertGreater(speed, 5.0)  # true speed is 10.0 m/s


if __name__ == "__main__":
    unittest.main()
