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


def _pairwise_ray_distances_vectorized(
    o_a: Array,
    d_a: Array,
    o_b: Array,
    d_b: Array,
    *,
    gate_m: float,
    min_sin_angle: float,
    min_depth_m: float,
    top_k_per_ray: int = 8,
) -> list[tuple[int, int, float]]:
    """Vectorized closest skew distances between two stations' forward unit rays."""
    na = o_a.shape[0]
    nb = o_b.shape[0]
    if na == 0 or nb == 0:
        return []

    b = d_a @ d_b.T  # (na, nb)
    denom = 1.0 - b * b
    valid = denom >= (min_sin_angle * min_sin_angle)
    if not np.any(valid):
        return []

    safe_denom = np.where(valid, denom, 1.0)
    w0 = o_a[:, None, :] - o_b[None, :, :]  # (na, nb, 3)
    d = np.einsum("ai,abi->ab", d_a, w0)
    e = np.einsum("bi,abi->ab", d_b, w0)
    s1 = (b * e - d) / safe_denom
    s2 = (e - b * d) / safe_denom
    valid &= (s1 > min_depth_m) & (s2 > min_depth_m)
    if not np.any(valid):
        return []

    diff = w0 + s1[:, :, None] * d_a[:, None, :] - s2[:, :, None] * d_b[None, :, :]
    dist2 = np.einsum("abi,abi->ab", diff, diff)
    mask = valid & (dist2 <= gate_m * gate_m)
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return []

    dists = np.sqrt(dist2[rows, cols])
    edges = [(int(r), int(c), float(dist)) for r, c, dist in zip(rows, cols, dists, strict=True)]
    if top_k_per_ray > 0 and len(edges) > top_k_per_ray * max(na, nb):
        # Prune dense clutter edges to each ray's top-K nearest cross-station neighbors.
        by_a: dict[int, list[tuple[float, int]]] = defaultdict(list)
        by_b: dict[int, list[tuple[float, int]]] = defaultdict(list)
        for ia, ib, dist in edges:
            by_a[ia].append((dist, ib))
            by_b[ib].append((dist, ia))
        keep_a: set[tuple[int, int]] = set()
        for ia, lst in by_a.items():
            lst.sort()
            for _dist, ib in lst[:top_k_per_ray]:
                keep_a.add((ia, ib))
        keep_b: set[tuple[int, int]] = set()
        for ib, lst in by_b.items():
            lst.sort()
            for _dist, ia in lst[:top_k_per_ray]:
                keep_b.add((ia, ib))
        mutual = keep_a & keep_b
        edges = [(ia, ib, dist) for ia, ib, dist in edges if (ia, ib) in mutual]
    return edges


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
    # Vectorized A = sum(I - d_i d_i^T), b = sum((I - d_i d_i^T) o_i)
    a_mat = float(n) * eye3 - directions.T @ directions
    d_dot_o = np.einsum("ni,ni->n", directions, origins)
    b_vec = np.sum(origins - d_dot_o[:, None] * directions, axis=0)
    eigs = np.linalg.eigvalsh(a_mat)
    if float(eigs[0]) <= 1e-6 * max(1.0, float(eigs[-1])):
        return None
    pt = np.linalg.solve(a_mat, b_vec)
    if not np.isfinite(pt).all():
        return None
    return pt


def _extract_consistent_cliques_fast(
    adj: list[set[int]],
    pair_dist: dict[tuple[int, int], float],
    station_ids: tuple[str, ...],
    min_clique_size: int,
) -> list[tuple[int, ...]]:
    """Extract disjoint cycle-consistent cliques in O(E log E) using Hungarian-matched adjacency.

    Because each station pair contributes at most one 1-to-1 matched edge per ray, every node
    has degree <= S - 1 (S = number of stations), so intersecting ``adj[u] & adj[v]`` bounds
    clique expansion to at most S - 2 common neighbors with zero triple loops.
    """
    sorted_edges = sorted((dist, u, v) for (u, v), dist in pair_dist.items())
    used: set[int] = set()
    cliques: list[tuple[int, ...]] = []

    for _dist, u0, v0 in sorted_edges:
        if u0 in used or v0 in used:
            continue
        clique = [u0, v0]
        used_sids = {station_ids[u0], station_ids[v0]}
        common = (adj[u0] & adj[v0]) - used
        if common:
            candidates: list[tuple[float, int]] = []
            for w in common:
                if station_ids[w] in used_sids:
                    continue
                d_u = pair_dist[(min(u0, w), max(u0, w))]
                d_v = pair_dist[(min(v0, w), max(v0, w))]
                candidates.append((0.5 * (d_u + d_v), w))
            candidates.sort()
            for _score, w in candidates:
                if w in used or station_ids[w] in used_sids:
                    continue
                if all((min(w, m_idx), max(w, m_idx)) in pair_dist for m_idx in clique):
                    clique.append(w)
                    used_sids.add(station_ids[w])
        if len(clique) >= min_clique_size:
            clique.sort()
            cliques.append(tuple(clique))
            used.update(clique)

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

    This is the ``n -> 1`` specialization of spatial partitioning:
    1. **Track-prediction-first gating** claims supporting rays for existing tracks in O(T * m),
       allowing 2-station continuation (``policy.minimum_independent_stations``) without clutter
       stealing true rays during unguided matching.
    2. **Unguided vectorized epipolar matching** runs only on remaining rays, enforces a strict
       3-station minimum (``new_track_minimum_stations = 3``) for new target creation, applies
       density-adaptive gate tightening + burst-frame station guards, and extracts cliques in
       O(E log E).
    """

    business_implemented = True
    policy: f.AssociationPolicy
    min_sin_angle: float = 0.01
    min_depth_m: float = 0.2
    new_track_minimum_stations: int = 3
    density_tighten_rays_per_station: float = 15.0
    max_unguided_rays_per_station: int = 250

    def __post_init__(self) -> None:
        if (
            self.policy.minimum_independent_stations < 2
            or self.new_track_minimum_stations < self.policy.minimum_independent_stations
            or not math.isfinite(self.policy.spatial_gate_m)
            or self.policy.spatial_gate_m <= 0.0
            or not math.isfinite(self.policy.prediction_spatial_gate_m)
            or self.policy.prediction_spatial_gate_m <= 0.0
            or not math.isfinite(self.min_sin_angle)
            or not (0.0 < self.min_sin_angle < 1.0)
            or self.density_tighten_rays_per_station <= 0.0
            or self.max_unguided_rays_per_station < 1
        ):
            raise ValueError("invalid epipolar-hungarian association policy")

    def _triangulate_and_validate(
        self,
        clique: list[int] | tuple[int, ...],
        origins: Array,
        directions: Array,
        gate_m: float,
    ) -> tuple[Array, float] | None:
        idx_arr = np.asarray(clique, dtype=np.intp)
        pt = _triangulate_dlt_linear(origins[idx_arr], directions[idx_arr])
        if pt is None:
            return None
        deltas = pt[None, :] - origins[idx_arr]
        depths = np.einsum("ni,ni->n", directions[idx_arr], deltas)
        if np.any(depths <= self.min_depth_m):
            return None
        perp = np.linalg.norm(deltas - depths[:, None] * directions[idx_arr], axis=1)
        max_perp = float(np.max(perp))
        if max_perp > gate_m:
            return None
        return pt, max_perp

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
        sids_tuple = tuple(str(r.event.envelope.station_id) for r in ray_list)
        all_sids = sorted(set(sids_tuple))
        min_track_st = self.policy.minimum_independent_stations
        if len(all_sids) < min_track_st:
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
        pred_gate = self.policy.prediction_spatial_gate_m
        merge_m = min(pair_gate, 0.45) if pair_gate <= 1.0 else 0.45 * pair_gate

        used_ray_indices: set[int] = set()
        used_rays: set[m.EventId] = set()
        used_tracks: set[m.TrackId] = set()
        selected_positions: list[Array] = []
        selected: list[f.AssociatedRayGroup] = []

        # Stage 1: Track-prediction-first ray claiming (O(T * m), 2-station continuation allowed).
        if predictions:
            sorted_preds = sorted(predictions, key=lambda p: str(p.track_id))
            for pred in sorted_preds:
                if len(used_ray_indices) == n_rays:
                    break
                p_pos = np.asarray(pred.position_enu_m, dtype=np.float64)
                rem = [idx for idx in range(n_rays) if idx not in used_ray_indices]
                if len(rem) < min_track_st:
                    break
                rem_arr = np.asarray(rem, dtype=np.intp)
                deltas = p_pos[None, :] - origins[rem_arr]
                depths = np.einsum("ni,ni->n", directions[rem_arr], deltas)
                perp = np.linalg.norm(deltas - depths[:, None] * directions[rem_arr], axis=1)
                valid_idx = np.nonzero((depths > self.min_depth_m) & (perp <= pred_gate))[0]
                if valid_idx.size < min_track_st:
                    continue

                # Pick the single closest ray per station to the predicted 3D position.
                best_per_sid: dict[str, tuple[float, int]] = {}
                for vi in valid_idx:
                    r_idx = rem[int(vi)]
                    sid = sids_tuple[r_idx]
                    d_val = float(perp[int(vi)])
                    prev = best_per_sid.get(sid)
                    if prev is None or d_val < prev[0]:
                        best_per_sid[sid] = (d_val, r_idx)
                if len(best_per_sid) < min_track_st:
                    continue

                clique = [r_idx for _d, r_idx in sorted(best_per_sid.values())]
                # Iteratively drop worst outlier station ray if a clutter ray slipped into pred_gate.
                pt_res = self._triangulate_and_validate(clique, origins, directions, pair_gate)
                while pt_res is None and len(clique) > min_track_st:
                    idx_arr = np.asarray(clique, dtype=np.intp)
                    pt_try = _triangulate_dlt_linear(origins[idx_arr], directions[idx_arr])
                    if pt_try is None:
                        clique.pop()
                    else:
                        d_try = pt_try[None, :] - origins[idx_arr]
                        dep_try = np.einsum("ni,ni->n", directions[idx_arr], d_try)
                        p_try = np.linalg.norm(
                            d_try - dep_try[:, None] * directions[idx_arr], axis=1
                        )
                        worst = int(np.argmax(p_try))
                        clique.pop(worst)
                    pt_res = self._triangulate_and_validate(clique, origins, directions, pair_gate)

                if pt_res is None:
                    continue
                pt, _max_perp = pt_res
                if float(np.linalg.norm(pt - p_pos)) > pred_gate:
                    continue
                if any(float(np.linalg.norm(pt - pos)) <= merge_m for pos in selected_positions):
                    continue

                clique.sort()
                ids = tuple(sorted(all_ids[r] for r in clique))
                chosen = tuple(ray_list[r] for r in clique)
                used_ray_indices.update(clique)
                used_rays.update(ids)
                used_tracks.add(pred.track_id)
                selected_positions.append(pt)
                selected.append(
                    f.AssociatedRayGroup(
                        hypothesis_id="epipolar/" + hashlib.sha256(repr(ids).encode()).hexdigest(),
                        candidate_id="epipolar-track-guided",
                        window=window.key,
                        reference_time_ns=_reference_time(chosen),
                        support_exposure_span_ns=_exposure_span(chosen),
                        supporting_ray_event_ids=ids,
                        supporting_station_ids=tuple(
                            ray.event.envelope.station_id for ray in chosen
                        ),
                        prior_track_id=pred.track_id,
                        motion_alignment_model=f.MotionAlignmentModel.TRACK_PREDICTION,
                        score=float(len(clique)),
                        score_definition=_STATION_SCORE,
                    )
                )

        # Stage 2: Unguided vectorized epipolar matching on remaining rays (strict >= 3 stations).
        by_station: dict[str, list[int]] = defaultdict(list)
        for idx in range(n_rays):
            if idx not in used_ray_indices:
                by_station[sids_tuple[idx]].append(idx)

        # Drop single-station burst-corrupted frames (e.g. AE exposure jumps) from unguided search.
        unguided_sids = sorted(
            sid
            for sid, idxs in by_station.items()
            if len(idxs) <= self.max_unguided_rays_per_station
        )
        min_new_st = self.new_track_minimum_stations

        if len(unguided_sids) >= min_new_st:
            avg_rays = sum(len(by_station[sid]) for sid in unguided_sids) / len(unguided_sids)
            if avg_rays > self.density_tighten_rays_per_station:
                scale = math.sqrt(avg_rays / self.density_tighten_rays_per_station)
                effective_gate = max(0.35 * pair_gate, pair_gate / scale)
                top_k = 4
            else:
                effective_gate = pair_gate
                top_k = 8

            adj: list[set[int]] = [set() for _ in range(n_rays)]
            pair_dist: dict[tuple[int, int], float] = {}

            for a in range(len(unguided_sids)):
                idx_a = by_station[unguided_sids[a]]
                arr_a = np.asarray(idx_a, dtype=np.intp)
                o_a, d_a = origins[arr_a], directions[arr_a]
                for b in range(a + 1, len(unguided_sids)):
                    idx_b = by_station[unguided_sids[b]]
                    arr_b = np.asarray(idx_b, dtype=np.intp)
                    edges = _pairwise_ray_distances_vectorized(
                        o_a,
                        d_a,
                        origins[arr_b],
                        directions[arr_b],
                        gate_m=effective_gate,
                        min_sin_angle=self.min_sin_angle,
                        min_depth_m=self.min_depth_m,
                        top_k_per_ray=top_k,
                    )
                    for ia, ib, dist in _sparse_gated_bipartite_match(edges, effective_gate):
                        ra, rb = idx_a[ia], idx_b[ib]
                        adj[ra].add(rb)
                        adj[rb].add(ra)
                        pair_dist[(min(ra, rb), max(ra, rb))] = dist

            cliques = _extract_consistent_cliques_fast(adj, pair_dist, sids_tuple, min_new_st)

            scored_cliques: list[tuple[int, float, tuple[int, ...], Array]] = []
            for u_clique in cliques:
                pt_res = self._triangulate_and_validate(u_clique, origins, directions, pair_gate)
                if pt_res is None:
                    continue
                pt, max_perp = pt_res
                scored_cliques.append((len(u_clique), max_perp, u_clique, pt))

            scored_cliques.sort(key=lambda item: (-item[0], item[1], item[2]))

            for n_st, _max_perp, u_clique, pt in scored_cliques:
                ids = tuple(sorted(all_ids[r] for r in u_clique))
                if any(eid in used_rays for eid in ids):
                    continue
                if any(float(np.linalg.norm(pt - pos)) <= merge_m for pos in selected_positions):
                    continue
                chosen = tuple(ray_list[r] for r in u_clique)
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
                        supporting_station_ids=tuple(
                            ray.event.envelope.station_id for ray in chosen
                        ),
                        prior_track_id=None,
                        motion_alignment_model=f.MotionAlignmentModel.NARROW_WINDOW_WITHOUT_PRIOR,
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
