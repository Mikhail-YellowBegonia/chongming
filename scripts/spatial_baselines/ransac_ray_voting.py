"""Pure geometric consensus baseline: Sequential multi-view ray-pair RANSAC + Huber BA."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from chongming.contracts.model import RayEvent, StationConfig

from .geometry import (
    WindowRays,
    extract_window_rays,
    pairwise_ray_distance,
    refine_triangulation_huber_gn,
)

Array = NDArray[np.float64]


class RansacRayVotingTracker:
    """Iterative multi-view RANSAC ray-pair sampling + consensus inlier Huber refinement.

    Operates purely on geometric ray consensus without voxel-grid discretization or
    temporal tracking state, stress-testing robustness to single-camera outlier rays.
    """

    def __init__(
        self,
        stations: tuple[StationConfig, ...],
        *,
        min_stations: int = 3,
        pair_gate_m: float = 0.50,
        inlier_gate_m: float = 0.50,
        duplicate_suppress_m: float = 0.45,
        min_sin_angle: float = 0.05,
        max_hypotheses: int = 256,
        seed: int = 0,
    ) -> None:
        self.stations = stations
        self.min_stations = min_stations
        self.pair_gate_m = pair_gate_m
        self.inlier_gate_m = inlier_gate_m
        self.duplicate_suppress_m = duplicate_suppress_m
        self.min_sin_angle = min_sin_angle
        self.max_hypotheses = max_hypotheses
        self.seed = seed

    def _best_inliers_for_point(
        self,
        w_rays: WindowRays,
        remaining_by_sid: dict[str, list[int]],
        point: Array,
        gate_m: float,
    ) -> tuple[tuple[int, ...], float]:
        inliers: list[int] = []
        sq_err_sum = 0.0
        for indices in remaining_by_sid.values():
            if not indices:
                continue
            best_r: int | None = None
            best_perp = gate_m + 1.0
            for r_idx in indices:
                delta = point - w_rays.origins[r_idx]
                depth = float(np.dot(delta, w_rays.directions[r_idx]))
                if depth <= 0.2:
                    continue
                perp = float(np.linalg.norm(delta - depth * w_rays.directions[r_idx]))
                if perp <= gate_m and perp < best_perp:
                    best_perp = perp
                    best_r = r_idx
            if best_r is not None:
                inliers.append(best_r)
                sq_err_sum += best_perp * best_perp
        return tuple(sorted(inliers)), sq_err_sum

    def step(self, t_ns: int, rays: list[RayEvent]) -> list[Array]:
        del t_ns
        w_rays = extract_window_rays(rays)
        remaining_by_sid: dict[str, list[int]] = {
            sid: list(indices) for sid, indices in w_rays.by_station.items()
        }
        rng = np.random.default_rng(self.seed)
        emitted: list[Array] = []

        while sum(1 for idxs in remaining_by_sid.values() if idxs) >= self.min_stations:
            active_sids = sorted(sid for sid, idxs in remaining_by_sid.items() if idxs)
            hypotheses: list[Array] = []
            for a in range(len(active_sids)):
                idx_a = remaining_by_sid[active_sids[a]]
                for b in range(a + 1, len(active_sids)):
                    idx_b = remaining_by_sid[active_sids[b]]
                    for ra in idx_a:
                        oa, da = w_rays.origins[ra], w_rays.directions[ra]
                        for rb in idx_b:
                            res = pairwise_ray_distance(
                                oa,
                                da,
                                w_rays.origins[rb],
                                w_rays.directions[rb],
                                min_sin_angle=self.min_sin_angle,
                            )
                            if res is not None and res[0] <= self.pair_gate_m:
                                hypotheses.append(res[1])

            if not hypotheses:
                break

            if len(hypotheses) > self.max_hypotheses:
                sel = rng.choice(len(hypotheses), size=self.max_hypotheses, replace=False)
                sampled = [hypotheses[int(i)] for i in sel]
            else:
                sampled = hypotheses

            best_score: tuple[int, float] = (0, -float("inf"))
            best_inliers: tuple[int, ...] = ()
            best_point: Array | None = None
            for hyp in sampled:
                inliers, sq_err = self._best_inliers_for_point(
                    w_rays, remaining_by_sid, hyp, self.inlier_gate_m
                )
                score = (len(inliers), -sq_err)
                if score > best_score:
                    best_score = score
                    best_inliers = inliers
                    best_point = hyp

            if len(best_inliers) < self.min_stations or best_point is None:
                break

            refined = refine_triangulation_huber_gn(
                w_rays,
                best_inliers,
                initial=best_point,
                max_perp_m=self.inlier_gate_m,
            )
            if refined is not None:
                pos = refined[0]
                re_inliers, _ = self._best_inliers_for_point(
                    w_rays, remaining_by_sid, pos, self.inlier_gate_m
                )
                if len(re_inliers) >= self.min_stations and re_inliers != best_inliers:
                    re_refined = refine_triangulation_huber_gn(
                        w_rays,
                        re_inliers,
                        initial=pos,
                        max_perp_m=self.inlier_gate_m,
                    )
                    if re_refined is not None:
                        pos = re_refined[0]
                        best_inliers = re_inliers
                if not any(
                    float(np.linalg.norm(pos - prev)) <= self.duplicate_suppress_m
                    for prev in emitted
                ):
                    emitted.append(pos)
                # Peel inliers and split-blob duplicates near pos on participating stations.
                peel_set = set(best_inliers)
                participating = {w_rays.station_ids[r] for r in best_inliers}
                for sid in participating:
                    for r_idx in remaining_by_sid[sid]:
                        delta = pos - w_rays.origins[r_idx]
                        depth = float(np.dot(delta, w_rays.directions[r_idx]))
                        if depth > 0.2:
                            perp = float(np.linalg.norm(delta - depth * w_rays.directions[r_idx]))
                            if perp <= 0.30:
                                peel_set.add(r_idx)
            else:
                peel_set = set(best_inliers)

            for sid in list(remaining_by_sid):
                remaining_by_sid[sid] = [r for r in remaining_by_sid[sid] if r not in peel_set]

        return emitted
