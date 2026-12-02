"""Probabilistic multi-target tracker: 3D triangulation + pure-NumPy 3D JPDA."""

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
    triangulate_multiview_hungarian,
)

Array = NDArray[np.float64]
_H = np.hstack((np.eye(3, dtype=np.float64), np.zeros((3, 3), dtype=np.float64)))
_LOG_TWO_PI_3 = 3.0 * math.log(2.0 * math.pi)


@dataclass
class _JPDATrack:
    track_id: int
    state: Array
    covariance: Array
    last_time_ns: int
    hit_count: int = 1
    miss_count: int = 0
    lifecycle: TrackLifecycle = TrackLifecycle.TENTATIVE


def _jpda_cluster_marginals(
    cluster_tracks: list[int],
    gated_by_track: dict[int, list[tuple[int, float]]],
    p_detect: float,
    *,
    max_events: int = 4096,
) -> tuple[dict[tuple[int, int], float], dict[int, float]]:
    """Compute exact JPDA marginal probabilities beta[t, m] and beta_0[t] for one cluster."""
    miss_prob = max(1e-6, 1.0 - p_detect)
    # Order tracks with fewer gated measurements first to prune search cleanly.
    ordered_tracks = sorted(cluster_tracks, key=lambda t: len(gated_by_track[t]))
    n_tracks = len(ordered_tracks)
    used_meas: set[int] = set()
    marginal_sum: dict[tuple[int, int], float] = {}
    miss_sum: dict[int, float] = {t: 0.0 for t in ordered_tracks}
    total_weight = 0.0
    events_seen = 0
    chosen: list[tuple[int, int | None]] = []

    def backtrack(idx: int, weight: float) -> None:
        nonlocal total_weight, events_seen
        if events_seen >= max_events:
            return
        if idx == n_tracks:
            events_seen += 1
            total_weight += weight
            for tid, meas in chosen:
                if meas is None:
                    miss_sum[tid] += weight
                else:
                    marginal_sum[(tid, meas)] = marginal_sum.get((tid, meas), 0.0) + weight
            return
        tid = ordered_tracks[idx]
        for mid, ratio in gated_by_track[tid]:
            if mid in used_meas:
                continue
            used_meas.add(mid)
            chosen.append((tid, mid))
            backtrack(idx + 1, weight * ratio)
            chosen.pop()
            used_meas.remove(mid)
            if events_seen >= max_events:
                return
        chosen.append((tid, None))
        backtrack(idx + 1, weight * miss_prob)
        chosen.pop()

    backtrack(0, 1.0)
    if total_weight <= 0.0:
        return {}, {t: 1.0 for t in ordered_tracks}
    beta = {k: v / total_weight for k, v in marginal_sum.items()}
    beta_0 = {t: miss_sum[t] / total_weight for t in ordered_tracks}
    return beta, beta_0


class TriangulateJPDA3DTracker:
    """Multi-view 3D triangulation fed into a pure-NumPy 3D JPDA Kalman tracker.

    - Uses connected cluster decomposition + joint feasible hypothesis enumeration
      with detection probability ``p_detect`` and spatial clutter density ``clutter_density``.
    - Moment-matched Gaussian-mixture update includes the spread-of-innovations term
      when tracks share gated measurements in crossing/swarm scenes.
    - Enforces ``>= 3`` station seeding and suppresses unconfirmed/coasting emissions.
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
        confirmed_gate_m: float = 1.20,
        two_station_gate_m: float = 0.65,
        mahalanobis_gate_sq: float = 16.0,
        p_detect: float = 0.85,
        clutter_density: float = 0.01,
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
        self.p_detect = p_detect
        self.clutter_density = max(clutter_density, 1e-9)
        self.q_accel = process_accel_std_mps2**2
        self.r_floor = (measurement_floor_std_m**2) * np.eye(3, dtype=np.float64)
        self.init_vel_var = init_vel_std_mps**2
        self._tracks: dict[int, _JPDATrack] = {}
        self._next_id = 1
        self._last_t_ns: int | None = None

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

    def _gate_pair(
        self,
        tr: _JPDATrack,
        pred_x: Array,
        pred_p: Array,
        cand: SpatialCandidate,
    ) -> tuple[float, Array, Array, Array] | None:
        is_confirmed = tr.lifecycle in (TrackLifecycle.CONFIRMED, TrackLifecycle.COASTING)
        if cand.station_count < self.min_seed_stations and not is_confirmed:
            return None
        euclid = float(np.linalg.norm(cand.position_enu_m - pred_x[:3]))
        euclid_gate = (
            self.two_station_gate_m
            if cand.station_count < self.min_seed_stations
            else self.confirmed_gate_m
        )
        if euclid > euclid_gate:
            return None
        r_mat = cand.covariance_enu_m2 + self.r_floor
        s_mat = pred_p[:3, :3] + r_mat
        s_mat = 0.5 * (s_mat + s_mat.T)
        sign, logdet = np.linalg.slogdet(s_mat)
        if sign <= 0 or not math.isfinite(float(logdet)):
            return None
        innov = cand.position_enu_m - pred_x[:3]
        s_inv_innov = np.linalg.solve(s_mat, innov)
        maha2 = float(innov @ s_inv_innov)
        if not math.isfinite(maha2) or maha2 > self.mahalanobis_gate_sq:
            return None
        log_gauss = -0.5 * (_LOG_TWO_PI_3 + float(logdet) + maha2)
        ratio = (self.p_detect / self.clutter_density) * math.exp(max(-60.0, min(60.0, log_gauss)))
        k_gain = np.linalg.solve(s_mat, _H @ pred_p).T
        post_x = pred_x + k_gain @ innov
        ikh = np.eye(6, dtype=np.float64) - k_gain @ _H
        post_p = ikh @ pred_p @ ikh.T + k_gain @ r_mat @ k_gain.T
        post_p = 0.5 * (post_p + post_p.T)
        return ratio, post_x, post_p, innov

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

        predictions = {
            tid: cv_kalman_predict(
                tr.state, tr.covariance, (t_ns - tr.last_time_ns) / 1e9, self.q_accel
            )
            for tid, tr in self._tracks.items()
        }

        gated_by_track: dict[int, list[tuple[int, float]]] = {tid: [] for tid in self._tracks}
        gated_by_meas: dict[int, list[int]] = {mid: [] for mid in range(len(candidates))}
        hyp_posteriors: dict[tuple[int, int], tuple[Array, Array]] = {}

        for tid, tr in self._tracks.items():
            px, pp = predictions[tid]
            for mid, cand in enumerate(candidates):
                gated = self._gate_pair(tr, px, pp, cand)
                if gated is not None:
                    ratio, post_x, post_p, _ = gated
                    gated_by_track[tid].append((mid, ratio))
                    gated_by_meas[mid].append(tid)
                    hyp_posteriors[(tid, mid)] = (post_x, post_p)

        # Decompose (tracks, measurements) into connected association clusters.
        visited_tracks: set[int] = set()
        meas_assigned_prob = [0.0] * len(candidates)
        emitted_tracks: list[int] = []

        for start_tid in sorted(self._tracks):
            if start_tid in visited_tracks:
                continue
            if not gated_by_track[start_tid]:
                visited_tracks.add(start_tid)
                tr = self._tracks[start_tid]
                tr.miss_count += 1
                if tr.lifecycle is TrackLifecycle.CONFIRMED:
                    tr.lifecycle = TrackLifecycle.COASTING
                continue

            cluster_tracks: list[int] = []
            stack_t = [start_tid]
            visited_tracks.add(start_tid)
            visited_meas: set[int] = set()
            while stack_t:
                tid = stack_t.pop()
                cluster_tracks.append(tid)
                for mid, _ in gated_by_track[tid]:
                    if mid in visited_meas:
                        continue
                    visited_meas.add(mid)
                    for nb_tid in gated_by_meas[mid]:
                        if nb_tid not in visited_tracks:
                            visited_tracks.add(nb_tid)
                            stack_t.append(nb_tid)

            beta, beta_0 = _jpda_cluster_marginals(
                cluster_tracks,
                gated_by_track,
                self.p_detect,
            )

            for tid in cluster_tracks:
                tr = self._tracks[tid]
                px, pp = predictions[tid]
                b0 = beta_0.get(tid, 1.0)
                det_prob = 1.0 - b0
                if det_prob < 0.5:
                    tr.miss_count += 1
                    if tr.lifecycle is TrackLifecycle.CONFIRMED:
                        tr.lifecycle = TrackLifecycle.COASTING
                    continue

                # Moment-matched Gaussian mixture update across gated hypotheses + miss.
                mean_x = b0 * px
                pairs = [
                    (mid, beta[(tid, mid)]) for mid, _ in gated_by_track[tid] if (tid, mid) in beta
                ]
                for mid, b_tm in pairs:
                    meas_assigned_prob[mid] += b_tm
                    post_x, _ = hyp_posteriors[(tid, mid)]
                    mean_x = mean_x + b_tm * post_x

                diff0 = px - mean_x
                cov_mix = b0 * (pp + np.outer(diff0, diff0))
                for mid, b_tm in pairs:
                    post_x, post_p = hyp_posteriors[(tid, mid)]
                    diff_m = post_x - mean_x
                    cov_mix = cov_mix + b_tm * (post_p + np.outer(diff_m, diff_m))

                tr.state = mean_x
                tr.covariance = 0.5 * (cov_mix + cov_mix.T)
                tr.last_time_ns = t_ns
                tr.hit_count += 1
                tr.miss_count = 0
                if tr.lifecycle is TrackLifecycle.TENTATIVE:
                    if tr.hit_count >= self.confirmation_hits:
                        tr.lifecycle = TrackLifecycle.CONFIRMED
                elif tr.lifecycle is TrackLifecycle.COASTING:
                    tr.lifecycle = TrackLifecycle.CONFIRMED
                if tr.lifecycle is TrackLifecycle.CONFIRMED:
                    emitted_tracks.append(tid)

        self._retire_expired(t_ns)

        active_positions = [tr.state[:3] for tr in self._tracks.values()]
        for mid, cand in enumerate(candidates):
            if meas_assigned_prob[mid] >= 0.30 or cand.station_count < self.min_seed_stations:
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
            self._tracks[self._next_id] = _JPDATrack(
                track_id=self._next_id,
                state=state0,
                covariance=cov0,
                last_time_ns=t_ns,
            )
            self._next_id += 1
            active_positions.append(cand.position_enu_m)

        return [
            self._tracks[tid].state[:3].copy()
            for tid in sorted(emitted_tracks)
            if tid in self._tracks
        ]
