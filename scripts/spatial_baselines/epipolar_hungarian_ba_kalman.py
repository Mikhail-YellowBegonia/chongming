"""Stateful geometric peer: Epipolar Hungarian + Cycle-Consistent BA + 3D CV Kalman."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from chongming.contracts.model import RayEvent, StationConfig, TrackLifecycle

from .base import SpatialCandidate
from .geometry import (
    cv_kalman_predict,
    extract_window_rays,
    gated_bipartite_match,
    triangulate_multiview_hungarian,
)

Array = NDArray[np.float64]
_H = np.hstack((np.eye(3, dtype=np.float64), np.zeros((3, 3), dtype=np.float64)))


@dataclass
class _KalmanTrack:
    track_id: int
    state: Array
    covariance: Array
    last_time_ns: int
    hit_count: int = 1
    miss_count: int = 0
    lifecycle: TrackLifecycle = TrackLifecycle.TENTATIVE


class EpipolarHungarianBAKalmanTracker:
    """Pairwise epipolar Hungarian matching + Huber BA + 3D CV Kalman GNN tracker.

    - Multi-view association uses per-pair Hungarian matching followed by cycle-consistent
      clique extraction (no duplicate station rays within one 3D hypothesis).
    - ``>= 3`` station measurements may seed or confirm tracks; ``2``-station measurements
      may only continue already-``CONFIRMED`` / ``COASTING`` tracks within a tight gate.
    - ``COASTING`` and ``TENTATIVE`` tracks never emit positions (zero coasting FPs).
    """

    def __init__(
        self,
        stations: tuple[StationConfig, ...],
        *,
        min_seed_stations: int = 3,
        confirmation_hits: int = 3,
        tentative_max_miss: int = 1,
        delete_miss_count: int = 10,
        confirmation_max_gap_ns: int = 250_000_000,
        delete_after_ns: int = 400_000_000,
        pair_gate_m: float = 0.50,
        confirmed_gate_m: float = 1.00,
        two_station_gate_m: float = 0.60,
        mahalanobis_gate_sq: float = 16.0,
        process_accel_std_mps2: float = 3.0,
        measurement_floor_std_m: float = 0.08,
        init_vel_std_mps: float = 2.0,
    ) -> None:
        self.stations = stations
        self.min_seed_stations = min_seed_stations
        self.confirmation_hits = confirmation_hits
        self.tentative_max_miss = tentative_max_miss
        self.delete_miss_count = delete_miss_count
        self.confirmation_max_gap_ns = confirmation_max_gap_ns
        self.delete_after_ns = delete_after_ns
        self.pair_gate_m = pair_gate_m
        self.confirmed_gate_m = confirmed_gate_m
        self.two_station_gate_m = two_station_gate_m
        self.mahalanobis_gate_sq = mahalanobis_gate_sq
        self.q_accel = process_accel_std_mps2**2
        self.r_floor = (measurement_floor_std_m**2) * np.eye(3, dtype=np.float64)
        self.init_vel_var = init_vel_std_mps**2
        self._tracks: dict[int, _KalmanTrack] = {}
        self._next_id = 1
        self._last_t_ns: int | None = None

    def _predict(self, track: _KalmanTrack, t_ns: int) -> tuple[Array, Array]:
        dt = (t_ns - track.last_time_ns) / 1e9
        return cv_kalman_predict(track.state, track.covariance, dt, self.q_accel)

    def _association_cost(
        self,
        pred_x: Array,
        pred_p: Array,
        cand: SpatialCandidate,
        *,
        allow_two_station: bool,
    ) -> float:
        if cand.station_count < self.min_seed_stations and not allow_two_station:
            return math.inf
        euclid = float(np.linalg.norm(cand.position_enu_m - pred_x[:3]))
        euclid_gate = (
            self.two_station_gate_m
            if cand.station_count < self.min_seed_stations
            else self.confirmed_gate_m
        )
        if euclid > euclid_gate:
            return math.inf
        r_mat = cand.covariance_enu_m2 + self.r_floor
        innov = cand.position_enu_m - pred_x[:3]
        s_mat = pred_p[:3, :3] + r_mat
        maha2 = float(innov @ np.linalg.solve(s_mat, innov))
        if not math.isfinite(maha2) or maha2 > self.mahalanobis_gate_sq:
            return math.inf
        return maha2

    def _update_track(
        self,
        track: _KalmanTrack,
        pred_x: Array,
        pred_p: Array,
        cand: SpatialCandidate,
        t_ns: int,
    ) -> None:
        r_mat = cand.covariance_enu_m2 + self.r_floor
        s_mat = pred_p[:3, :3] + r_mat
        k_gain = np.linalg.solve(s_mat, _H @ pred_p).T
        innov = cand.position_enu_m - pred_x[:3]
        track.state = pred_x + k_gain @ innov
        ikh = np.eye(6, dtype=np.float64) - k_gain @ _H
        track.covariance = ikh @ pred_p @ ikh.T + k_gain @ r_mat @ k_gain.T
        track.covariance = 0.5 * (track.covariance + track.covariance.T)
        track.last_time_ns = t_ns
        track.hit_count += 1
        track.miss_count = 0
        if track.lifecycle is TrackLifecycle.TENTATIVE:
            if track.hit_count >= self.confirmation_hits:
                track.lifecycle = TrackLifecycle.CONFIRMED
        elif track.lifecycle is TrackLifecycle.COASTING:
            track.lifecycle = TrackLifecycle.CONFIRMED

    def _retire_expired(self, t_ns: int) -> None:
        for tid in tuple(self._tracks):
            tr = self._tracks[tid]
            gap = t_ns - tr.last_time_ns
            if tr.lifecycle is TrackLifecycle.TENTATIVE:
                if tr.miss_count > self.tentative_max_miss or gap > self.confirmation_max_gap_ns:
                    del self._tracks[tid]
            else:
                if tr.miss_count > self.delete_miss_count or gap >= self.delete_after_ns:
                    del self._tracks[tid]

    def step(self, t_ns: int, rays: list[RayEvent]) -> list[Array]:
        if self._last_t_ns is not None and t_ns < self._last_t_ns:
            raise ValueError("tracker timestamps must be non-decreasing")
        self._last_t_ns = t_ns

        self._retire_expired(t_ns)

        w_rays = extract_window_rays(rays)
        candidates = triangulate_multiview_hungarian(
            w_rays,
            min_stations=2,
            pair_gate_m=self.pair_gate_m,
            inlier_gate_m=self.pair_gate_m,
        )

        predictions = {tid: self._predict(tr, t_ns) for tid, tr in self._tracks.items()}
        used_cands: set[int] = set()
        updated_tracks: set[int] = set()

        # Stage 1: Confirmed / Coasting tracks (may continue on >= 2 stations).
        confirmed_ids = sorted(
            tid
            for tid, tr in self._tracks.items()
            if tr.lifecycle in (TrackLifecycle.CONFIRMED, TrackLifecycle.COASTING)
        )
        if confirmed_ids and candidates:
            cost = np.full((len(confirmed_ids), len(candidates)), math.inf, dtype=np.float64)
            for row, tid in enumerate(confirmed_ids):
                px, pp = predictions[tid]
                for col, cand in enumerate(candidates):
                    cost[row, col] = self._association_cost(px, pp, cand, allow_two_station=True)
            for row, col, _ in gated_bipartite_match(cost, self.mahalanobis_gate_sq):
                tid = confirmed_ids[row]
                px, pp = predictions[tid]
                self._update_track(self._tracks[tid], px, pp, candidates[col], t_ns)
                used_cands.add(col)
                updated_tracks.add(tid)

        # Stage 2: Tentative tracks (require >= min_seed_stations).
        tentative_ids = sorted(
            tid for tid, tr in self._tracks.items() if tr.lifecycle is TrackLifecycle.TENTATIVE
        )
        rem_cands = [idx for idx in range(len(candidates)) if idx not in used_cands]
        if tentative_ids and rem_cands:
            cost = np.full((len(tentative_ids), len(rem_cands)), math.inf, dtype=np.float64)
            for row, tid in enumerate(tentative_ids):
                px, pp = predictions[tid]
                for c_idx, col in enumerate(rem_cands):
                    cost[row, c_idx] = self._association_cost(
                        px, pp, candidates[col], allow_two_station=False
                    )
            for row, c_idx, _ in gated_bipartite_match(cost, self.mahalanobis_gate_sq):
                tid = tentative_ids[row]
                col = rem_cands[c_idx]
                px, pp = predictions[tid]
                self._update_track(self._tracks[tid], px, pp, candidates[col], t_ns)
                used_cands.add(col)
                updated_tracks.add(tid)

        # Mark misses on un-updated tracks; never emit coasting positions.
        for tid in tuple(self._tracks):
            if tid not in updated_tracks:
                tr = self._tracks[tid]
                tr.miss_count += 1
                if tr.lifecycle is TrackLifecycle.CONFIRMED:
                    tr.lifecycle = TrackLifecycle.COASTING
        self._retire_expired(t_ns)

        # Seed new tentative tracks from unmatched >= min_seed_stations candidates.
        active_positions = [tr.state[:3] for tr in self._tracks.values()]
        for col, cand in enumerate(candidates):
            if col in used_cands or cand.station_count < self.min_seed_stations:
                continue
            if any(
                float(np.linalg.norm(cand.position_enu_m - p)) <= 0.50 for p in active_positions
            ):
                continue
            cov0 = np.eye(6, dtype=np.float64)
            cov0[:3, :3] = cand.covariance_enu_m2 + self.r_floor
            cov0[3:, 3:] = self.init_vel_var * np.eye(3, dtype=np.float64)
            state0 = np.zeros(6, dtype=np.float64)
            state0[:3] = cand.position_enu_m
            self._tracks[self._next_id] = _KalmanTrack(
                track_id=self._next_id,
                state=state0,
                covariance=cov0,
                last_time_ns=t_ns,
            )
            self._next_id += 1
            active_positions.append(cand.position_enu_m)

        return [
            self._tracks[tid].state[:3].copy()
            for tid in sorted(updated_tracks)
            if tid in self._tracks and self._tracks[tid].lifecycle is TrackLifecycle.CONFIRMED
        ]
