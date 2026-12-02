"""3D Constant-Velocity Kalman temporal-continuity tracker with strict 2-station admission."""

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
_H = np.hstack((np.eye(3, dtype=np.float64), np.zeros((3, 3), dtype=np.float64)))
_FORBIDDEN_COST = 1e9


def _vec3(vector: Array) -> m.Vec3:
    return float(vector[0]), float(vector[1]), float(vector[2])


def _mat6(matrix: Array) -> m.Matrix6x6:
    return cast(
        m.Matrix6x6,
        tuple(tuple(float(matrix[r, c]) for c in range(6)) for r in range(6)),
    )


def _linear_sum_assignment(cost_matrix: Array) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Minimum-weight bipartite assignment in pure NumPy (Jonker-Volgenant/Munkres)."""
    cost = np.asarray(cost_matrix, dtype=np.float64)
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    transposed = n_rows > n_cols
    if transposed:
        cost = cost.T
        n_rows, n_cols = n_cols, n_rows

    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.intp)
    way = np.zeros(n_cols + 1, dtype=np.intp)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, math.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=np.bool_)
        row_cost = cost[i - 1]
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = math.inf
            j1 = 0
            cur_row = cost[i0 - 1] if i0 != i else row_cost
            u_i0 = u[i0]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = float(cur_row[j - 1]) - u_i0 - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = float(minv[j])
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_ind = np.empty(n_rows, dtype=np.intp)
    col_ind = np.empty(n_rows, dtype=np.intp)
    out_idx = 0
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            row_ind[out_idx] = p[j] - 1
            col_ind[out_idx] = j - 1
            out_idx += 1
    order = np.argsort(row_ind)
    row_ind = row_ind[order]
    col_ind = col_ind[order]
    if transposed:
        return col_ind, row_ind
    return row_ind, col_ind


def _gated_bipartite_match(cost_matrix: Array, gate: float) -> list[tuple[int, int, float]]:
    """Optimal 1-to-1 matching allowing unmatched rows via slack columns at cost ``gate``."""
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return []
    padded = np.full((n_rows, n_cols + n_rows), _FORBIDDEN_COST, dtype=np.float64)
    valid = np.isfinite(cost_matrix) & (cost_matrix <= gate)
    padded[:, :n_cols] = np.where(valid, cost_matrix, _FORBIDDEN_COST)
    for r in range(n_rows):
        padded[r, n_cols + r] = gate + 1e-6
    rows, cols = _linear_sum_assignment(padded)
    matches: list[tuple[int, int, float]] = []
    for r_np, c_np in zip(rows, cols, strict=True):
        r = int(r_np)
        c = int(c_np)
        if c < n_cols and valid[r, c]:
            matches.append((r, c, float(cost_matrix[r, c])))
    return matches


@dataclass(frozen=True, kw_only=True)
class ContinuityPolicy:
    """Parameters for 6-state 3D CV Kalman temporal continuity tracking.

    - ``confirmation_count``: hits required before ``TENTATIVE -> CONFIRMED``.
    - ``tentative_max_miss_count``: consecutive misses allowed while ``TENTATIVE``.
    - ``delete_miss_count``: consecutive misses before a ``CONFIRMED`` track is deleted.
    - ``association_gate_m``: Euclidean gate for ``>= min_seed_stations`` measurements.
    - ``two_station_gate_m``: stricter gate for 2-station continuation on ``CONFIRMED`` tracks.
    - ``min_seed_stations``: minimum independent stations required to seed or confirm a track.
    - ``confirmation_max_gap_ns`` / ``delete_after_ns``: time-based expiry caps.
    - ``mahalanobis_gate_sq``: squared Mahalanobis innovation gate for Kalman association.
    - ``process_accel_std_mps2``: constant-velocity white-acceleration noise standard deviation.
    - ``measurement_floor_std_m``: isotropic position measurement std floor added to ``R``.
    - ``init_vel_std_mps``: initial 3D velocity uncertainty std when seeding a track.
    """

    confirmation_count: int = 3
    tentative_max_miss_count: int = 1
    delete_miss_count: int = 10
    association_gate_m: float = 1.0
    two_station_gate_m: float = 0.6
    min_seed_stations: int = 3
    confirmation_max_gap_ns: int = 250_000_000
    delete_after_ns: int = 400_000_000
    velocity_ema_alpha: float = 0.5
    max_predict_dt_s: float = 0.5
    mahalanobis_gate_sq: float = 16.0
    process_accel_std_mps2: float = 3.0
    measurement_floor_std_m: float = 0.08
    init_vel_std_mps: float = 2.0


@dataclass
class _ContinuityTrack:
    track_id: m.TrackId
    state: Array
    covariance: Array
    last_time_ns: int
    last_measurement: m.FusionMeasurement
    hit_count: int = 1
    miss_count: int = 0
    lifecycle: m.TrackLifecycle = m.TrackLifecycle.TENTATIVE


class TemporalContinuityTrackingModule(ModuleShell):
    """6-state 3D CV Kalman temporal-continuity tracker with strict 2-station admission.

    Design goals:
    1. Confirmation delay and short tentative expiry reject sporadic geometric ghosts.
    2. 2-station measurements never seed or confirm a track (when ``min_seed_stations >= 3``);
       they may only continue an already-confirmed/coasting track within ``two_station_gate_m``.
    3. Brief misses hold track identity in ``COASTING`` without emitting predicted positions,
       preventing coasting from amplifying false positives.
    4. Gated Hungarian matching on Mahalanobis + Euclidean cost with Joseph-form CV Kalman updates.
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
            or not math.isfinite(cfg.mahalanobis_gate_sq)
            or cfg.mahalanobis_gate_sq <= 0.0
            or not math.isfinite(cfg.process_accel_std_mps2)
            or cfg.process_accel_std_mps2 < 0.0
            or not math.isfinite(cfg.measurement_floor_std_m)
            or cfg.measurement_floor_std_m <= 0.0
            or not math.isfinite(cfg.init_vel_std_mps)
            or cfg.init_vel_std_mps <= 0.0
        ):
            raise ValueError("invalid continuity tracking policy")
        self.center_session_id = center_session_id
        self.clock_domain_id = clock_domain_id
        self.world_frame_id = world_frame_id
        self.policy = cfg
        self._q_accel = cfg.process_accel_std_mps2**2
        self._r_floor = (cfg.measurement_floor_std_m**2) * np.eye(3, dtype=np.float64)
        self._init_vel_var = cfg.init_vel_std_mps**2
        self._tracks: dict[m.TrackId, _ContinuityTrack] = {}
        self._next_id = 1
        self._horizon_ns: int | None = None
        self._seen: set[m.MeasurementRef] = set()

    def _check_time(self, clock: str, time_ns: int) -> None:
        if clock != self.clock_domain_id:
            raise ValueError("tracking clock domain mismatch")
        if self._horizon_ns is not None and time_ns < self._horizon_ns:
            raise ValueError("tracking event time must not move backwards")

    def _measurement_cov(self, measurement: m.FusionMeasurement) -> Array:
        raw = measurement.conditional_position_covariance_enu_m2
        if raw is None:
            return self._r_floor.copy()
        cov = np.asarray(raw, dtype=np.float64).reshape(3, 3)
        cov = 0.5 * (cov + cov.T)
        if not np.isfinite(cov).all():
            return self._r_floor.copy()
        return cov + self._r_floor

    def _predict_state(self, track: _ContinuityTrack, time_ns: int) -> tuple[Array, Array]:
        if time_ns <= track.last_time_ns:
            return track.state.copy(), track.covariance.copy()
        dt = min((time_ns - track.last_time_ns) / 1e9, self.policy.max_predict_dt_s)
        f_mat = np.eye(6, dtype=np.float64)
        f_mat[:3, 3:] = dt * np.eye(3, dtype=np.float64)
        g_mat = np.vstack((0.5 * dt * dt * np.eye(3), dt * np.eye(3)))
        q_mat = (g_mat @ g_mat.T) * self._q_accel
        pred_x = f_mat @ track.state
        pred_p = f_mat @ track.covariance @ f_mat.T + q_mat
        return pred_x, 0.5 * (pred_p + pred_p.T)

    def _association_cost(
        self,
        pred_x: Array,
        pred_p: Array,
        pos: Array,
        r_mat: Array,
        euclid_gate: float,
    ) -> float:
        innov = pos - pred_x[:3]
        if float(np.linalg.norm(innov)) > euclid_gate:
            return math.inf
        s_mat = pred_p[:3, :3] + r_mat
        try:
            maha2 = float(innov @ np.linalg.solve(s_mat, innov))
        except np.linalg.LinAlgError:
            return math.inf
        if not math.isfinite(maha2) or maha2 > self.policy.mahalanobis_gate_sq:
            return math.inf
        return maha2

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
        pos = _vec3(track.state[:3]) if emit_position else None
        vel = _vec3(track.state[3:]) if (emit_position and track.hit_count >= 2) else None
        cov = _mat6(track.covariance) if (emit_position and track.hit_count >= 2) else None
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
            if track.hit_count < 2:
                continue
            pred_x, pred_p = self._predict_state(track, reference_time_ns)
            predictions.append(
                f.TrackPrediction(
                    center_session_id=self.center_session_id,
                    track_id=track.track_id,
                    clock_domain_id=self.clock_domain_id,
                    world_frame_id=self.world_frame_id,
                    reference_time_ns=reference_time_ns,
                    valid_until_ns=track.last_time_ns + self.policy.delete_after_ns,
                    position_enu_m=_vec3(pred_x[:3]),
                    velocity_enu_mps=_vec3(pred_x[3:]),
                    conditional_state_covariance_enu=_mat6(pred_p),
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
        pred_x: Array,
        pred_p: Array,
        measurement: m.FusionMeasurement,
        pos: Array,
        r_mat: Array,
        ref: m.MeasurementRef,
        station_count: int,
    ) -> m.TrackEvent:
        s_mat = pred_p[:3, :3] + r_mat
        k_gain = np.linalg.solve(s_mat, _H @ pred_p).T
        innov = pos - pred_x[:3]
        track.state = pred_x + k_gain @ innov
        ikh = np.eye(6, dtype=np.float64) - k_gain @ _H
        cov = ikh @ pred_p @ ikh.T + k_gain @ r_mat @ k_gain.T
        track.covariance = 0.5 * (cov + cov.T)

        recovered = track.lifecycle is m.TrackLifecycle.COASTING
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
        valid_obs: list[tuple[m.FusionMeasurement, Array, Array, m.MeasurementRef, int]] = []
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
                    self._measurement_cov(measurement),
                    ref,
                    self._station_count(measurement),
                )
            )

        self._seen.update(refs)

        by_time: dict[
            int, list[tuple[m.FusionMeasurement, Array, Array, m.MeasurementRef, int]]
        ] = {}
        for item in valid_obs:
            by_time.setdefault(item[0].reference_time_ns, []).append(item)

        if not by_time:
            events.extend(self._handle_missed_tracks(set(), event_time_ns))
            self._horizon_ns = event_time_ns
            return tuple(events)

        all_matched_tids: set[m.TrackId] = set()
        all_seeded_tids: set[m.TrackId] = set()
        dup_seed_gate = min(self.policy.two_station_gate_m, 0.50)

        for t_ns in sorted(by_time):
            events.extend(self._retire_by_time(t_ns))
            obs_list = by_time[t_ns]
            matched_obs: set[int] = set()

            predictions = {
                tid: self._predict_state(tr, t_ns)
                for tid, tr in self._tracks.items()
                if t_ns > tr.last_time_ns and tid not in all_matched_tids
            }

            # Stage 1: Confirmed / Coasting tracks (may continue on >= 2 stations).
            confirmed_ids = sorted(
                tid
                for tid in predictions
                if self._tracks[tid].lifecycle
                in (m.TrackLifecycle.CONFIRMED, m.TrackLifecycle.COASTING)
            )
            if confirmed_ids and obs_list:
                cost = np.full((len(confirmed_ids), len(obs_list)), math.inf, dtype=np.float64)
                for row, tid in enumerate(confirmed_ids):
                    px, pp = predictions[tid]
                    for col, (_meas, pos, r_mat, _ref, n_st) in enumerate(obs_list):
                        gate = (
                            self.policy.two_station_gate_m
                            if n_st < self.policy.min_seed_stations
                            else self.policy.association_gate_m
                        )
                        cost[row, col] = self._association_cost(px, pp, pos, r_mat, gate)
                for row, col, _ in _gated_bipartite_match(cost, self.policy.mahalanobis_gate_sq):
                    tid = confirmed_ids[row]
                    px, pp = predictions[tid]
                    meas, pos, r_mat, ref, n_st = obs_list[col]
                    all_matched_tids.add(tid)
                    matched_obs.add(col)
                    events.append(
                        self._assimilate(self._tracks[tid], px, pp, meas, pos, r_mat, ref, n_st)
                    )

            # Stage 2: Tentative tracks (require >= min_seed_stations).
            tentative_ids = sorted(
                tid
                for tid in predictions
                if self._tracks[tid].lifecycle is m.TrackLifecycle.TENTATIVE
            )
            rem_obs = [
                col
                for col in range(len(obs_list))
                if col not in matched_obs and obs_list[col][4] >= self.policy.min_seed_stations
            ]
            if tentative_ids and rem_obs:
                cost = np.full((len(tentative_ids), len(rem_obs)), math.inf, dtype=np.float64)
                for row, tid in enumerate(tentative_ids):
                    px, pp = predictions[tid]
                    for c_idx, col in enumerate(rem_obs):
                        _meas, pos, r_mat, _ref, _n_st = obs_list[col]
                        cost[row, c_idx] = self._association_cost(
                            px, pp, pos, r_mat, self.policy.association_gate_m
                        )
                for row, c_idx, _ in _gated_bipartite_match(cost, self.policy.mahalanobis_gate_sq):
                    tid = tentative_ids[row]
                    col = rem_obs[c_idx]
                    px, pp = predictions[tid]
                    meas, pos, r_mat, ref, n_st = obs_list[col]
                    all_matched_tids.add(tid)
                    matched_obs.add(col)
                    events.append(
                        self._assimilate(self._tracks[tid], px, pp, meas, pos, r_mat, ref, n_st)
                    )

            # Stage 3: seed new TENTATIVE tracks ONLY from >= min_seed_stations observations
            # that are not duplicates of an already active track.
            active_positions = [tr.state[:3] for tr in self._tracks.values()]
            for oi, (meas, pos, r_mat, ref, n_st) in enumerate(obs_list):
                if oi in matched_obs or n_st < self.policy.min_seed_stations:
                    continue
                if any(
                    float(np.linalg.norm(pos - a_pos)) <= dup_seed_gate
                    for a_pos in active_positions
                ):
                    continue
                tid = m.TrackId(f"{self.center_session_id}:track-{self._next_id}")
                self._next_id += 1
                lifecycle = (
                    m.TrackLifecycle.CONFIRMED
                    if self.policy.confirmation_count <= 1
                    else m.TrackLifecycle.TENTATIVE
                )
                state0 = np.zeros(6, dtype=np.float64)
                state0[:3] = pos
                cov0 = np.eye(6, dtype=np.float64)
                cov0[:3, :3] = r_mat
                cov0[3:, 3:] = self._init_vel_var * np.eye(3, dtype=np.float64)
                track = _ContinuityTrack(
                    track_id=tid,
                    state=state0,
                    covariance=cov0,
                    last_time_ns=t_ns,
                    last_measurement=meas,
                    hit_count=1,
                    miss_count=0,
                    lifecycle=lifecycle,
                )
                self._tracks[tid] = track
                all_seeded_tids.add(tid)
                active_positions.append(pos)
                events.append(
                    self._event(track, t_ns, ("track_seeded",), (ref,), emit_position=True)
                )

        # Mark misses ONCE per window across all sub-timestamps.
        events.extend(self._handle_missed_tracks(all_matched_tids | all_seeded_tids, event_time_ns))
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
        events = self._retire_by_time(event_clock.event_time_ns)
        self._horizon_ns = event_clock.event_time_ns
        return tuple(events)
