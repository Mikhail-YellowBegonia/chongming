"""Continuous epipolar-Hungarian multi-view association (n -> 1) for CenterFusionModule."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from chongming.contracts import fusion as f
from chongming.contracts import model as m
from chongming.modules.base import ModuleShell
from chongming.modules.fusion_continuity import _gated_bipartite_match
from chongming.modules.fusion_geometry import (
    _STATION_SCORE,
    _event_id,
    _exposure_span,
    _reference_time,
)
from chongming.modules.fusion_motion import validate_predictions

Array = NDArray[np.float64]


def _pairwise_ray_distance(
    o1: Array,
    d1: Array,
    o2: Array,
    d2: Array,
    *,
    min_sin_angle: float = 0.05,
    min_depth_m: float = 0.2,
) -> tuple[float, Array] | None:
    """Closest skew distance and midpoint between two forward unit rays."""
    cross = np.cross(d1, d2)
    sin2 = float(np.dot(cross, cross))
    if sin2 < min_sin_angle * min_sin_angle:
        return None
    w0 = o1 - o2
    b = float(np.dot(d1, d2))
    denom = 1.0 - b * b
    if denom <= 1e-9:
        return None
    d = float(np.dot(d1, w0))
    e = float(np.dot(d2, w0))
    s1 = (b * e - d) / denom
    s2 = (e - b * d) / denom
    if s1 <= min_depth_m or s2 <= min_depth_m:
        return None
    p1 = o1 + s1 * d1
    p2 = o2 + s2 * d2
    return float(np.linalg.norm(p1 - p2)), 0.5 * (p1 + p2)


def _sparse_gated_bipartite_match(
    edges: list[tuple[int, int, float]], gate: float
) -> list[tuple[int, int, float]]:
    """Decompose sparse gated bipartite edges into connected components before Hungarian matching."""
    if not edges:
        return []
    adj_l: dict[int, list[tuple[int, float]]] = defaultdict(list)
    adj_r: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for l_idx, r_idx, dist in edges:
        adj_l[l_idx].append((r_idx, dist))
        adj_r[r_idx].append((l_idx, dist))

    visited_l: set[int] = set()
    visited_r: set[int] = set()
    results: list[tuple[int, int, float]] = []

    for start_l in sorted(adj_l):
        if start_l in visited_l:
            continue
        comp_l: list[int] = []
        comp_r: list[int] = []
        stack: list[tuple[bool, int]] = [(True, start_l)]
        visited_l.add(start_l)
        while stack:
            is_left, node = stack.pop()
            if is_left:
                comp_l.append(node)
                for nb_r, _ in adj_l[node]:
                    if nb_r not in visited_r:
                        visited_r.add(nb_r)
                        stack.append((False, nb_r))
            else:
                comp_r.append(node)
                for nb_l, _ in adj_r[node]:
                    if nb_l not in visited_l:
                        visited_l.add(nb_l)
                        stack.append((True, nb_l))

        if len(comp_l) == 1 and len(comp_r) == 1:
            r0, d0 = adj_l[comp_l[0]][0]
            results.append((comp_l[0], r0, d0))
            continue

        comp_l.sort()
        comp_r.sort()
        l_map = {v: i for i, v in enumerate(comp_l)}
        r_map = {v: j for j, v in enumerate(comp_r)}
        cost = np.full((len(comp_l), len(comp_r)), math.inf, dtype=np.float64)
        for l_node in comp_l:
            li = l_map[l_node]
            for r_node, dist in adj_l[l_node]:
                cost[li, r_map[r_node]] = dist
        for li, rj, dist in _gated_bipartite_match(cost, gate):
            results.append((comp_l[li], comp_r[rj], dist))

    return results


def _triangulate_dlt_linear(origins: Array, directions: Array) -> Array | None:
    """Closed-form linear least-squares ray intersection."""
    n = origins.shape[0]
    if n < 2:
        return None
    eye3 = np.eye(3, dtype=np.float64)
    a_mat = np.zeros((3, 3), dtype=np.float64)
    b_vec = np.zeros(3, dtype=np.float64)
    for idx in range(n):
        d = directions[idx]
        proj = eye3 - np.outer(d, d)
        a_mat += proj
        b_vec += proj @ origins[idx]
    eigs = np.linalg.eigvalsh(a_mat)
    if float(eigs[0]) <= 1e-6 * max(1.0, float(eigs[-1])):
        return None
    pt = np.linalg.solve(a_mat, b_vec)
    if not np.isfinite(pt).all():
        return None
    return pt


def _extract_consistent_cliques(
    comp: list[int],
    station_ids: tuple[str, ...],
    origins: Array,
    directions: Array,
    pair_dist: dict[tuple[int, int], float],
    pair_gate_m: float,
    min_sin_angle: float,
) -> list[tuple[int, ...]]:
    """Extract disjoint cycle-consistent cliques (<=1 ray per station) from a component."""
    remaining = set(comp)
    cliques: list[tuple[int, ...]] = []
    while len(remaining) >= 2:
        best_edge: tuple[float, int, int] | None = None
        for u in remaining:
            for v in remaining:
                if u >= v:
                    continue
                d = pair_dist.get((u, v))
                if d is not None and (best_edge is None or d < best_edge[0]):
                    best_edge = (d, u, v)
        if best_edge is None:
            break
        _, u0, v0 = best_edge
        clique = [u0, v0]
        used_sids = {station_ids[u0], station_ids[v0]}
        while True:
            best_add: tuple[float, int] | None = None
            for w in sorted(remaining):
                if w in clique or station_ids[w] in used_sids:
                    continue
                dists: list[float] = []
                ok = True
                for member in clique:
                    key = (min(w, member), max(w, member))
                    d_wm = pair_dist.get(key)
                    if d_wm is None:
                        res = _pairwise_ray_distance(
                            origins[w],
                            directions[w],
                            origins[member],
                            directions[member],
                            min_sin_angle=min_sin_angle,
                        )
                        if res is None or res[0] > pair_gate_m:
                            ok = False
                            break
                        d_wm = res[0]
                    dists.append(d_wm)
                if ok:
                    mean_d = sum(dists) / len(dists)
                    if best_add is None or mean_d < best_add[0]:
                        best_add = (mean_d, w)
            if best_add is None:
                break
            w_add = best_add[1]
            clique.append(w_add)
            used_sids.add(station_ids[w_add])
        cliques.append(tuple(sorted(clique)))
        remaining.difference_update(clique)
    return cliques


@dataclass(frozen=True, kw_only=True)
class DirectEpipolarCandidateModule(ModuleShell):
    """O(1) pass-through candidate generator for n -> 1 epipolar association (no voxel grid)."""

    business_implemented = True
    search: m.VoxelSearchSpec
    minimum_independent_stations: int = 2

    def generate(
        self,
        window: f.SealedObservationWindow,
        predictions: tuple[f.TrackPrediction, ...],
    ) -> f.CandidateBatch:
        del predictions
        unique_stations = {ray.event.envelope.station_id for ray in window.rays}
        status = (
            f.CandidateBatchStatus.INSUFFICIENT_STATIONS
            if len(unique_stations) < self.minimum_independent_stations
            else f.CandidateBatchStatus.CANDIDATES_PROPOSED
        )
        return f.CandidateBatch(
            window=window.key,
            method=f.CandidateMethod.DIRECT_GEOMETRY,
            search=self.search,
            status=status,
            candidates=(),
            examined_ray_event_ids=tuple(sorted(_event_id(r) for r in window.rays)),
            unguided_search_performed=False,
            reason_codes=(),
        )


@dataclass(frozen=True, kw_only=True)
class EpipolarHungarianAssociationModule(ModuleShell):
    """Associate cross-station rays directly in continuous geometry via sparse Hungarian cliques.

    This is the ``n -> 1`` specialization of spatial partitioning: it bypasses voxel-grid
    discretization, runs pairwise epipolar distance gating + sparse connected-component
    Hungarian matching + cycle-consistent clique extraction, and attaches track priors so
    ``GeometryRefinementModule`` applies intra-window motion-aligned Huber IRLS.
    """

    business_implemented = True
    policy: f.AssociationPolicy
    min_sin_angle: float = 0.01
    min_depth_m: float = 0.2

    def __post_init__(self) -> None:
        if (
            self.policy.minimum_independent_stations < 2
            or not math.isfinite(self.policy.spatial_gate_m)
            or self.policy.spatial_gate_m <= 0.0
            or not math.isfinite(self.policy.prediction_spatial_gate_m)
            or self.policy.prediction_spatial_gate_m <= 0.0
            or not math.isfinite(self.min_sin_angle)
            or not (0.0 < self.min_sin_angle < 1.0)
        ):
            raise ValueError("invalid epipolar-hungarian association policy")

    def associate(
        self,
        window: f.SealedObservationWindow,
        candidates: f.CandidateBatch,
        predictions: tuple[f.TrackPrediction, ...],
    ) -> f.AssociationBatch:
        if candidates.window != window.key:
            raise ValueError("candidate and observation windows differ")
        validate_predictions(window, candidates.search.world_frame_id, predictions)

        ray_list = window.rays
        n_rays = len(ray_list)
        all_ids = tuple(_event_id(r) for r in ray_list)
        by_station: dict[str, list[int]] = defaultdict(list)
        sids_tuple = tuple(str(r.event.envelope.station_id) for r in ray_list)
        for idx, sid in enumerate(sids_tuple):
            by_station[sid].append(idx)

        sids = sorted(by_station)
        min_st = self.policy.minimum_independent_stations
        if len(sids) < min_st:
            return f.AssociationBatch(
                window=window.key,
                selected_groups=(),
                conflicts=(),
                unassigned_ray_event_ids=tuple(sorted(all_ids)),
                status=f.AssociationBatchStatus.INSUFFICIENT_STATIONS,
            )

        origins = np.asarray([r.event.ray_origin_enu_m for r in ray_list], dtype=np.float64)
        directions = np.asarray(
            [r.event.ray_direction_enu_unit for r in ray_list], dtype=np.float64
        )
        directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)

        pair_gate = self.policy.spatial_gate_m
        adj: list[set[int]] = [set() for _ in range(n_rays)]
        pair_dist: dict[tuple[int, int], float] = {}

        for a in range(len(sids)):
            idx_a = by_station[sids[a]]
            for b in range(a + 1, len(sids)):
                idx_b = by_station[sids[b]]
                edges: list[tuple[int, int, float]] = []
                for ia, ra in enumerate(idx_a):
                    oa, da = origins[ra], directions[ra]
                    for ib, rb in enumerate(idx_b):
                        res = _pairwise_ray_distance(
                            oa,
                            da,
                            origins[rb],
                            directions[rb],
                            min_sin_angle=self.min_sin_angle,
                            min_depth_m=self.min_depth_m,
                        )
                        if res is not None and res[0] <= pair_gate:
                            edges.append((ia, ib, res[0]))
                for ia, ib, dist in _sparse_gated_bipartite_match(edges, pair_gate):
                    ra, rb = idx_a[ia], idx_b[ib]
                    adj[ra].add(rb)
                    adj[rb].add(ra)
                    pair_dist[(min(ra, rb), max(ra, rb))] = dist

        visited = [False] * n_rays
        cliques: list[tuple[int, ...]] = []
        for start in range(n_rays):
            if visited[start] or not adj[start]:
                continue
            comp: list[int] = []
            stack = [start]
            visited[start] = True
            while stack:
                node = stack.pop()
                comp.append(node)
                for nb in adj[node]:
                    if not visited[nb]:
                        visited[nb] = True
                        stack.append(nb)
            comp.sort()
            comp_sids = [sids_tuple[r] for r in comp]
            if len(set(comp_sids)) == len(comp_sids):
                cliques.append(tuple(comp))
            else:
                cliques.extend(
                    _extract_consistent_cliques(
                        comp,
                        sids_tuple,
                        origins,
                        directions,
                        pair_dist,
                        pair_gate,
                        self.min_sin_angle,
                    )
                )

        # Evaluate linear DLT position for each clique and attach nearest track prior (1-to-1).
        scored_cliques: list[tuple[int, float, tuple[int, ...], Array]] = []
        for clique in cliques:
            if len(clique) < min_st:
                continue
            idx_arr = np.asarray(clique, dtype=np.intp)
            pt = _triangulate_dlt_linear(origins[idx_arr], directions[idx_arr])
            if pt is None:
                continue
            deltas = pt[None, :] - origins[idx_arr]
            depths = np.einsum("ni,ni->n", directions[idx_arr], deltas)
            if np.any(depths <= self.min_depth_m):
                continue
            perp = np.linalg.norm(deltas - depths[:, None] * directions[idx_arr], axis=1)
            max_perp = float(np.max(perp))
            if max_perp > pair_gate:
                continue
            scored_cliques.append((len(clique), max_perp, clique, pt))

        scored_cliques.sort(key=lambda item: (-item[0], item[1], item[2]))

        pred_positions = [
            (pred.track_id, np.asarray(pred.position_enu_m, dtype=np.float64))
            for pred in predictions
        ]
        used_tracks: set[m.TrackId] = set()
        used_rays: set[m.EventId] = set()
        selected_positions: list[Array] = []
        selected: list[f.AssociatedRayGroup] = []
        pred_gate = self.policy.prediction_spatial_gate_m
        merge_m = min(pair_gate, 0.45) if pair_gate <= 1.0 else 0.45 * pair_gate

        for n_st, _max_perp, clique, pt in scored_cliques:
            ids = tuple(sorted(all_ids[r] for r in clique))
            if any(eid in used_rays for eid in ids):
                continue
            if any(float(np.linalg.norm(pt - pos)) <= merge_m for pos in selected_positions):
                continue
            chosen = tuple(ray_list[r] for r in clique)
            matched_prior: m.TrackId | None = None
            best_d = pred_gate
            for tid, p_pos in pred_positions:
                if tid in used_tracks:
                    continue
                d_m = float(np.linalg.norm(pt - p_pos))
                if d_m <= best_d:
                    best_d = d_m
                    matched_prior = tid
            if matched_prior is not None:
                used_tracks.add(matched_prior)
            used_rays.update(ids)
            selected_positions.append(pt)
            selected.append(
                f.AssociatedRayGroup(
                    hypothesis_id="epipolar/" + hashlib.sha256(repr(ids).encode()).hexdigest(),
                    candidate_id="epipolar-direct",
                    window=window.key,
                    reference_time_ns=_reference_time(chosen),
                    support_exposure_span_ns=_exposure_span(chosen),
                    supporting_ray_event_ids=ids,
                    supporting_station_ids=tuple(ray.event.envelope.station_id for ray in chosen),
                    prior_track_id=matched_prior,
                    motion_alignment_model=(
                        f.MotionAlignmentModel.TRACK_PREDICTION
                        if matched_prior is not None
                        else f.MotionAlignmentModel.NARROW_WINDOW_WITHOUT_PRIOR
                    ),
                    score=float(n_st),
                    score_definition=_STATION_SCORE,
                )
            )

        if selected:
            status = (
                f.AssociationBatchStatus.ASSOCIATIONS_SELECTED
                if len(used_rays) == len(all_ids)
                else f.AssociationBatchStatus.PARTIALLY_ASSOCIATED
            )
        else:
            status = f.AssociationBatchStatus.NO_VALID_ASSOCIATION

        return f.AssociationBatch(
            window=window.key,
            selected_groups=tuple(selected),
            conflicts=(),
            unassigned_ray_event_ids=tuple(sorted(set(all_ids) - used_rays)),
            status=status,
        )
