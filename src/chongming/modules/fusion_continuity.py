"""Edge-style nearest-neighbor 3D temporal-continuity post-processing tracker."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

from chongming.contracts import fusion as f
from chongming.contracts import model as m
from chongming.modules.base import ModuleShell

Array = NDArray[np.float64]


def _vec3(vector: Array) -> m.Vec3:
    return float(vector[0]), float(vector[1]), float(vector[2])


def _diag6(pos_var: float, vel_var: float) -> m.Matrix6x6:
    diag = (pos_var, pos_var, pos_var, vel_var, vel_var, vel_var)
    return cast(
        m.Matrix6x6,
        tuple(tuple(diag[r] if r == c else 0.0 for c in range(6)) for r in range(6)),
    )


@dataclass(frozen=True, kw_only=True)
class ContinuityPolicy:
    """Parameters for Edge-style 3D temporal continuity filtering.

    - ``confirmation_count``: hits required before ``TENTATIVE -> CONFIRMED``.
    - ``tentative_max_miss_count``: consecutive misses allowed while ``TENTATIVE``.
    - ``delete_miss_count``: consecutive misses before a ``CONFIRMED`` track is deleted.
    - ``association_gate_m``: Euclidean gate for ``>= min_seed_stations`` measurements.
    - ``two_station_gate_m``: stricter gate for 2-station continuation on ``CONFIRMED`` tracks.
    - ``min_seed_stations``: minimum independent stations required to seed or confirm a track.
    - ``confirmation_max_gap_ns`` / ``delete_after_ns``: time-based expiry caps.
    """

    confirmation_count: int = 5
    tentative_max_miss_count: int = 1
    delete_miss_count: int = 5
    association_gate_m: float = 1.0
    two_station_gate_m: float = 0.5
    min_seed_stations: int = 3
    confirmation_max_gap_ns: int = 250_000_000
    delete_after_ns: int = 400_000_000
    velocity_ema_alpha: float = 0.5
    max_predict_dt_s: float = 0.25


@dataclass
class _ContinuityTrack:
    track_id: m.TrackId
    position: Array
    velocity: Array | None
    last_time_ns: int
    last_measurement: m.FusionMeasurement
    hit_count: int = 1
    miss_count: int = 0
    lifecycle: m.TrackLifecycle = m.TrackLifecycle.TENTATIVE


class TemporalContinuityTrackingModule(ModuleShell):
    """Simple nearest-neighbor 3D temporal-continuity tracker with strict 2-station admission.

    Design goals:
    1. Long confirmation delay (default 5 hits) and short tentative expiry reject sporadic ghosts.
    2. 2-station measurements can never seed or confirm a track; they may only continue an
       already-confirmed track within a tighter spatial gate (``two_station_gate_m``).
    3. Brief misses hold track identity in ``COASTING`` without emitting predicted positions,
       preventing coasting from amplifying false positives.
    """

    business_implemented = True

    def __init__(
        self,
        *,
        center_session_id: m.SessionId,
        clock_domain_id: str,
        world_frame_id: m.WorldFrameId,
        policy: ContinuityPolicy | None = None,
    ) -> None:
        cfg = policy or ContinuityPolicy()
        if (
            cfg.confirmation_count < 1
            or cfg.tentative_max_miss_count < 0
            or cfg.delete_miss_count < 0
            or not math.isfinite(cfg.association_gate_m)
            or cfg.association_gate_m <= 0.0
            or not math.isfinite(cfg.two_station_gate_m)
            or cfg.two_station_gate_m <= 0.0
            or cfg.min_seed_stations < 2
            or cfg.confirmation_max_gap_ns <= 0
            or cfg.delete_after_ns <= 0
            or not (0.0 < cfg.velocity_ema_alpha <= 1.0)
            or not math.isfinite(cfg.max_predict_dt_s)
            or cfg.max_predict_dt_s < 0.0
        ):
            raise ValueError("invalid continuity tracking policy")
        self.center_session_id = center_session_id
        self.clock_domain_id = clock_domain_id
        self.world_frame_id = world_frame_id
        self.policy = cfg
        self._tracks: dict[m.TrackId, _ContinuityTrack] = {}
        self._next_id = 1
        self._horizon_ns: int | None = None
        self._seen: set[m.MeasurementRef] = set()

    def _check_time(self, clock: str, time_ns: int) -> None:
        if clock != self.clock_domain_id:
            raise ValueError("tracking clock domain mismatch")
        if self._horizon_ns is not None and time_ns < self._horizon_ns:
            raise ValueError("tracking event time must not move backwards")

    def _predict_position(self, track: _ContinuityTrack, time_ns: int) -> Array:
        if track.velocity is None or time_ns <= track.last_time_ns:
            return track.position.copy()
        dt = min((time_ns - track.last_time_ns) / 1e9, self.policy.max_predict_dt_s)
        return track.position + track.velocity * dt

    def _station_count(self, measurement: m.FusionMeasurement) -> int:
        return len(set(measurement.supporting_station_ids))

    def _event(
        self,
        track: _ContinuityTrack,
        time_ns: int,
        reasons: tuple[str, ...],
        sources: tuple[m.MeasurementRef, ...] = (),
        *,
        emit_position: bool = True,
    ) -> m.TrackEvent:
        pos = _vec3(track.position) if emit_position else None
        vel = _vec3(track.velocity) if (emit_position and track.velocity is not None) else None
        cov = _diag6(0.25, 1.0) if (emit_position and track.velocity is not None) else None
        return m.TrackEvent(
            center_session_id=self.center_session_id,
            track_id=track.track_id,
            clock_domain_id=self.clock_domain_id,
            world_frame_id=self.world_frame_id,
            event_time_ns=time_ns,
            lifecycle=track.lifecycle,
            position_enu_m=pos,
            velocity_enu_mps=vel,
            conditional_state_covariance=cov,
            source_measurement_refs=sources,
            reason_codes=reasons,
        )

    def predict(
        self, clock_domain_id: str, reference_time_ns: int
    ) -> tuple[f.TrackPrediction, ...]:
        self._check_time(clock_domain_id, reference_time_ns)
        predictions: list[f.TrackPrediction] = []
        for track in self._tracks.values():
            if track.lifecycle not in (m.TrackLifecycle.CONFIRMED, m.TrackLifecycle.COASTING):
                continue
            if track.velocity is None:
                continue
            pred_pos = self._predict_position(track, reference_time_ns)
            predictions.append(
                f.TrackPrediction(
                    center_session_id=self.center_session_id,
                    track_id=track.track_id,
                    clock_domain_id=self.clock_domain_id,
                    world_frame_id=self.world_frame_id,
                    reference_time_ns=reference_time_ns,
                    valid_until_ns=track.last_time_ns + self.policy.delete_after_ns,
                    position_enu_m=_vec3(pred_pos),
                    velocity_enu_mps=_vec3(track.velocity),
                    conditional_state_covariance_enu=_diag6(0.25, 1.0),
                )
            )
        return tuple(predictions)

    def _retire_by_time(self, time_ns: int) -> list[m.TrackEvent]:
        events: list[m.TrackEvent] = []
        for track in tuple(self._tracks.values()):
            gap = time_ns - track.last_time_ns
            if track.lifecycle is m.TrackLifecycle.TENTATIVE:
                expired = gap > self.policy.confirmation_max_gap_ns
                reason = "confirmation_expired"
            else:
                expired = gap >= self.policy.delete_after_ns
                reason = "measurement_timeout"
            if expired:
                track.lifecycle = m.TrackLifecycle.DELETED
                events.append(self._event(track, time_ns, (reason,), emit_position=False))
                del self._tracks[track.track_id]
        return events

    def _assimilate(
        self,
        track: _ContinuityTrack,
        measurement: m.FusionMeasurement,
        pos: Array,
        ref: m.MeasurementRef,
        station_count: int,
    ) -> m.TrackEvent:
        dt = (measurement.reference_time_ns - track.last_time_ns) / 1e9
        if dt > 0.0:
            inst_vel = (pos - track.position) / dt
            if track.velocity is None:
                track.velocity = inst_vel
            else:
                alpha = self.policy.velocity_ema_alpha
                track.velocity = (1.0 - alpha) * track.velocity + alpha * inst_vel
        recovered = track.lifecycle is m.TrackLifecycle.COASTING
        track.position = pos
        track.last_time_ns = measurement.reference_time_ns
        track.last_measurement = measurement
        track.hit_count += 1
        track.miss_count = 0
        if (
            track.lifecycle is m.TrackLifecycle.TENTATIVE
            and track.hit_count >= self.policy.confirmation_count
        ) or recovered:
            track.lifecycle = m.TrackLifecycle.CONFIRMED
        reasons: list[str] = ["measurement_update"]
        if recovered:
            reasons.append("track_recovered")
        if station_count < self.policy.min_seed_stations:
            reasons.append("two_station_continuation")
        return self._event(
            track, measurement.reference_time_ns, tuple(reasons), (ref,), emit_position=True
        )

    def update(
        self,
        measurements: tuple[m.FusionMeasurement, ...],
        clock_domain_id: str,
        event_time_ns: int,
    ) -> tuple[m.TrackEvent, ...]:
        self._check_time(clock_domain_id, event_time_ns)
        events: list[m.TrackEvent] = []
        valid_obs: list[tuple[m.FusionMeasurement, Array, m.MeasurementRef, int]] = []
        refs: set[m.MeasurementRef] = set()

        for measurement in sorted(
            measurements, key=lambda item: (item.reference_time_ns, item.measurement_id)
        ):
            if measurement.status is not m.FusionStatus.LOCATED:
                continue
            if (
                measurement.center_session_id,
                measurement.clock_domain_id,
                measurement.world_frame_id,
            ) != (self.center_session_id, self.clock_domain_id, self.world_frame_id):
                raise ValueError("measurement session, frame or clock mismatch")
            ref = m.MeasurementRef(
                center_session_id=measurement.center_session_id,
                measurement_id=measurement.measurement_id,
            )
            if ref in self._seen or ref in refs:
                raise ValueError("measurement already consumed")
            if measurement.reference_time_ns > event_time_ns or (
                self._horizon_ns is not None and measurement.reference_time_ns <= self._horizon_ns
            ):
                raise ValueError(
                    "measurement requires a later exposure within the consumed batch horizon"
                )
            if measurement.position_enu_m is None:
                raise ValueError("located measurement requires a finite position")
            refs.add(ref)
            valid_obs.append(
                (
                    measurement,
                    np.asarray(measurement.position_enu_m, dtype=np.float64),
                    ref,
                    self._station_count(measurement),
                )
            )

        self._seen.update(refs)

        # Group by reference timestamp so each window updates tracks cleanly
        by_time: dict[int, list[tuple[m.FusionMeasurement, Array, m.MeasurementRef, int]]] = {}
        for item in valid_obs:
            by_time.setdefault(item[0].reference_time_ns, []).append(item)

        if not by_time:
            # Window had zero measurements: tick miss counters and retire expired tracks
            events.extend(self._handle_missed_tracks(set(), event_time_ns))
            self._horizon_ns = event_time_ns
            return tuple(events)

        for t_ns in sorted(by_time):
            events.extend(self._retire_by_time(t_ns))
            obs_list = by_time[t_ns]
            matched_tids: set[m.TrackId] = set()
            matched_obs: set[int] = set()

            # Phase 1: match >= min_seed_stations observations to any active track
            phase1_pairs: list[tuple[float, m.TrackId, int]] = []
            for oi, (meas, pos, _ref, n_st) in enumerate(obs_list):
                if n_st < self.policy.min_seed_stations:
                    continue
                for tid, track in self._tracks.items():
                    if t_ns <= track.last_time_ns:
                        continue
                    pred = self._predict_position(track, t_ns)
                    dist = float(np.linalg.norm(pos - pred))
                    if dist <= self.policy.association_gate_m:
                        phase1_pairs.append((dist, tid, oi))
            phase1_pairs.sort(key=lambda x: x[0])
            for _dist, tid, oi in phase1_pairs:
                if tid in matched_tids or oi in matched_obs:
                    continue
                matched_tids.add(tid)
                matched_obs.add(oi)
                meas, pos, ref, n_st = obs_list[oi]
                events.append(self._assimilate(self._tracks[tid], meas, pos, ref, n_st))

            # Phase 2: match 2-station observations ONLY to already-CONFIRMED/COASTING tracks
            # within the tighter two_station_gate_m.
            phase2_pairs: list[tuple[float, m.TrackId, int]] = []
            for oi, (meas, pos, _ref, n_st) in enumerate(obs_list):
                if oi in matched_obs or n_st >= self.policy.min_seed_stations:
                    continue
                for tid, track in self._tracks.items():
                    if tid in matched_tids or t_ns <= track.last_time_ns:
                        continue
                    if track.lifecycle not in (
                        m.TrackLifecycle.CONFIRMED,
                        m.TrackLifecycle.COASTING,
                    ):
                        continue
                    pred = self._predict_position(track, t_ns)
                    dist = float(np.linalg.norm(pos - pred))
                    if dist <= self.policy.two_station_gate_m:
                        phase2_pairs.append((dist, tid, oi))
            phase2_pairs.sort(key=lambda x: x[0])
            for _dist, tid, oi in phase2_pairs:
                if tid in matched_tids or oi in matched_obs:
                    continue
                matched_tids.add(tid)
                matched_obs.add(oi)
                meas, pos, ref, n_st = obs_list[oi]
                events.append(self._assimilate(self._tracks[tid], meas, pos, ref, n_st))

            # Handle unmatched existing tracks for this window
            events.extend(self._handle_missed_tracks(matched_tids, t_ns))

            # Phase 3: seed new TENTATIVE tracks ONLY from >= min_seed_stations observations
            for oi, (meas, pos, ref, n_st) in enumerate(obs_list):
                if oi in matched_obs or n_st < self.policy.min_seed_stations:
                    continue
                tid = m.TrackId(f"{self.center_session_id}:track-{self._next_id}")
                self._next_id += 1
                lifecycle = (
                    m.TrackLifecycle.CONFIRMED
                    if self.policy.confirmation_count <= 1
                    else m.TrackLifecycle.TENTATIVE
                )
                track = _ContinuityTrack(
                    track_id=tid,
                    position=pos,
                    velocity=None,
                    last_time_ns=t_ns,
                    last_measurement=meas,
                    hit_count=1,
                    miss_count=0,
                    lifecycle=lifecycle,
                )
                self._tracks[tid] = track
                events.append(
                    self._event(track, t_ns, ("track_seeded",), (ref,), emit_position=True)
                )

        events.extend(self._retire_by_time(event_time_ns))
        self._horizon_ns = event_time_ns
        return tuple(events)

    def _handle_missed_tracks(
        self, matched_tids: set[m.TrackId], time_ns: int
    ) -> list[m.TrackEvent]:
        events: list[m.TrackEvent] = []
        for tid, track in tuple(self._tracks.items()):
            if tid in matched_tids:
                continue
            track.miss_count += 1
            gap = time_ns - track.last_time_ns
            if track.lifecycle is m.TrackLifecycle.TENTATIVE:
                if (
                    track.miss_count > self.policy.tentative_max_miss_count
                    or gap > self.policy.confirmation_max_gap_ns
                ):
                    track.lifecycle = m.TrackLifecycle.DELETED
                    events.append(
                        self._event(track, time_ns, ("confirmation_expired",), emit_position=False)
                    )
                    del self._tracks[tid]
            else:
                if (
                    track.miss_count > self.policy.delete_miss_count
                    or gap >= self.policy.delete_after_ns
                ):
                    track.lifecycle = m.TrackLifecycle.DELETED
                    events.append(
                        self._event(track, time_ns, ("measurement_timeout",), emit_position=False)
                    )
                    del self._tracks[tid]
                elif track.lifecycle is m.TrackLifecycle.CONFIRMED:
                    track.lifecycle = m.TrackLifecycle.COASTING
                    events.append(
                        self._event(track, time_ns, ("track_coasting",), emit_position=False)
                    )
        return events

    def advance(self, event_clock: f.EventClockReading) -> tuple[m.TrackEvent, ...]:
        self._check_time(event_clock.clock_domain_id, event_clock.event_time_ns)
        if event_clock.mapping_uncertainty_ns != 0:
            raise ValueError("tracking advancement requires exact consumed-window time")
        events = self._handle_missed_tracks(set(), event_clock.event_time_ns)
        self._horizon_ns = event_clock.event_time_ns
        return tuple(events)
