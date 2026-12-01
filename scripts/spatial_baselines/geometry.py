"""Pure-NumPy multi-view ray geometry, Hungarian assignment, and Huber BA."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from chongming.contracts.model import RayEvent

from .base import SpatialCandidate

Array = NDArray[np.float64]
_FORBIDDEN_COST = 1e9


@dataclass(frozen=True)
class WindowRays:
    """Precomputed ray geometry and uncertainty tables for one time window."""

    origins: Array
    directions: Array
    tangent_u: Array
    tangent_v: Array
    ang_cov_inv: Array
    station_ids: tuple[str, ...]
    by_station: dict[str, tuple[int, ...]]


def extract_window_rays(rays: list[RayEvent]) -> WindowRays:
    """Extract vectorized ENU ray geometry and inverse angular covariances."""
    n = len(rays)
    if n == 0:
        return WindowRays(
            origins=np.zeros((0, 3), dtype=np.float64),
            directions=np.zeros((0, 3), dtype=np.float64),
            tangent_u=np.zeros((0, 3), dtype=np.float64),
            tangent_v=np.zeros((0, 3), dtype=np.float64),
            ang_cov_inv=np.zeros((0, 2, 2), dtype=np.float64),
            station_ids=(),
            by_station={},
        )
    origins = np.asarray([ev.ray_origin_enu_m for ev in rays], dtype=np.float64)
    directions = np.asarray([ev.ray_direction_enu_unit for ev in rays], dtype=np.float64)
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = directions / np.maximum(norms, 1e-12)
    tangent_u = np.asarray([ev.uncertainty.tangent_u_enu_unit for ev in rays], dtype=np.float64)
    tangent_v = np.asarray([ev.uncertainty.tangent_v_enu_unit for ev in rays], dtype=np.float64)

    ang_cov = np.asarray(
        [ev.uncertainty.independent_angular_covariance_rad2 for ev in rays],
        dtype=np.float64,
    )
    ang_cov = 0.5 * (ang_cov + np.swapaxes(ang_cov, 1, 2))
    ang_cov_inv = np.empty_like(ang_cov)
    eye2 = np.eye(2, dtype=np.float64)
    for idx in range(n):
        cov = ang_cov[idx]
        det = float(cov[0, 0] * cov[1, 1] - cov[0, 1] * cov[1, 0])
        if det <= 1e-18 or not np.isfinite(det):
            ang_cov_inv[idx] = eye2 * 1e6
        else:
            ang_cov_inv[idx] = np.linalg.inv(cov + 1e-12 * eye2)

    sids = tuple(str(ev.envelope.station_id) for ev in rays)
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, sid in enumerate(sids):
        grouped[sid].append(idx)
    by_station = {sid: tuple(indices) for sid, indices in sorted(grouped.items())}
    return WindowRays(
        origins=origins,
        directions=directions,
        tangent_u=tangent_u,
        tangent_v=tangent_v,
        ang_cov_inv=ang_cov_inv,
        station_ids=sids,
        by_station=by_station,
    )


def linear_sum_assignment(cost_matrix: Array) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Solve minimum-weight bipartite assignment in pure NumPy (Jonker-Volgenant/Munkres).

    Supports arbitrary rectangular matrices by transposing when rows > cols.
    """
    cost = np.asarray(cost_matrix, dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError("cost_matrix must be 2D")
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


def gated_bipartite_match(cost_matrix: Array, gate: float) -> list[tuple[int, int, float]]:
    """Optimal 1-to-1 matching allowing unmatched rows via slack columns at cost ``gate``.

    Entries ``>= gate`` (or non-finite) are treated as invalid and never matched.
    """
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return []
    padded = np.full((n_rows, n_cols + n_rows), _FORBIDDEN_COST, dtype=np.float64)
    valid = np.isfinite(cost_matrix) & (cost_matrix < gate)
    padded[:, :n_cols] = np.where(valid, cost_matrix, _FORBIDDEN_COST)
    for r in range(n_rows):
        padded[r, n_cols + r] = gate
    rows, cols = linear_sum_assignment(padded)
    matches: list[tuple[int, int, float]] = []
    for r_np, c_np in zip(rows, cols, strict=True):
        r = int(r_np)
        c = int(c_np)
        if c < n_cols and valid[r, c]:
            matches.append((r, c, float(cost_matrix[r, c])))
    return matches


def pairwise_ray_distance(
    o1: Array,
    d1: Array,
    o2: Array,
    d2: Array,
    *,
    min_sin_angle: float = 0.05,
    min_depth_m: float = 0.2,
) -> tuple[float, Array] | None:
    """Closest skew distance and midpoint between two forward rays, or None if invalid."""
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
    dist = float(np.linalg.norm(p1 - p2))
    return dist, 0.5 * (p1 + p2)


def triangulate_dlt_linear(origins: Array, directions: Array) -> Array | None:
    """Closed-form linear least-squares ray intersection (DLT equivalent)."""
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


def refine_triangulation_huber_gn(
    w_rays: WindowRays,
    ray_indices: tuple[int, ...],
    *,
    initial: Array | None = None,
    huber_sigma: float = 2.5,
    max_iters: int = 15,
    max_perp_m: float = 0.50,
    min_depth_m: float = 0.2,
) -> tuple[Array, Array, float] | None:
    """Huber-weighted Gauss-Newton angular reprojection minimization from DLT init.

    Returns ``(position_enu_m, covariance_3x3_m2, mean_angular_error_rad)`` or ``None``
    if geometry is degenerate, behind a camera, or exceeds ``max_perp_m``.
    """
    idx = np.asarray(ray_indices, dtype=np.intp)
    origins = w_rays.origins[idx]
    directions = w_rays.directions[idx]
    u_axes = w_rays.tangent_u[idx]
    v_axes = w_rays.tangent_v[idx]
    cov_inv = w_rays.ang_cov_inv[idx]

    pt = initial.copy() if initial is not None else triangulate_dlt_linear(origins, directions)
    if pt is None:
        return None

    n_rays = len(ray_indices)
    eye3 = np.eye(3, dtype=np.float64)
    damping = 1e-6

    for _ in range(max_iters):
        deltas = pt[None, :] - origins
        depths = np.einsum("ni,ni->n", directions, deltas)
        if np.any(depths <= min_depth_m):
            return None
        ru = np.einsum("ni,ni->n", u_axes, deltas) / depths
        rv = np.einsum("ni,ni->n", v_axes, deltas) / depths
        res = np.stack((ru, rv), axis=1)

        hessian = damping * eye3
        grad = np.zeros(3, dtype=np.float64)
        for k in range(n_rays):
            r_k = res[k]
            w_inv = cov_inv[k]
            maha2 = float(r_k @ w_inv @ r_k)
            maha = math.sqrt(max(maha2, 0.0))
            weight = 1.0 if maha <= huber_sigma or maha <= 1e-12 else huber_sigma / maha
            inv_z = 1.0 / float(depths[k])
            basis = np.vstack((u_axes[k], v_axes[k]))
            jac = inv_z * (basis - np.outer(r_k, directions[k]))
            wt_j = jac.T @ (weight * w_inv)
            hessian += wt_j @ jac
            grad += wt_j @ r_k

        if float(np.linalg.eigvalsh(hessian)[0]) <= 1e-9:
            break
        step = -np.linalg.solve(hessian, grad)
        if not np.isfinite(step).all():
            return None
        cand = pt + step
        cand_depths = np.einsum("ni,ni->n", directions, cand[None, :] - origins)
        if np.any(cand_depths <= min_depth_m):
            damping *= 10.0
            continue
        pt = cand
        if float(np.linalg.norm(step)) < 1e-6:
            break

    deltas = pt[None, :] - origins
    depths = np.einsum("ni,ni->n", directions, deltas)
    if np.any(depths <= min_depth_m):
        return None
    perp_vecs = deltas - depths[:, None] * directions
    perp_norms = np.linalg.norm(perp_vecs, axis=1)
    if float(np.max(perp_norms)) > max_perp_m:
        return None

    ru = np.einsum("ni,ni->n", u_axes, deltas) / depths
    rv = np.einsum("ni,ni->n", v_axes, deltas) / depths
    res = np.stack((ru, rv), axis=1)
    ang_errors = np.linalg.norm(res, axis=1)
    mean_ang_err = float(np.mean(ang_errors))

    fisher = 1e-4 * eye3
    for k in range(n_rays):
        inv_z = 1.0 / float(depths[k])
        basis = np.vstack((u_axes[k], v_axes[k]))
        jac = inv_z * (basis - np.outer(res[k], directions[k]))
        fisher += jac.T @ cov_inv[k] @ jac
    cov_3d = np.linalg.inv(fisher)
    cov_3d = 0.5 * (cov_3d + cov_3d.T)
    return pt, cov_3d, mean_ang_err


def suppress_duplicate_candidates(
    candidates: list[SpatialCandidate],
    *,
    merge_dist_m: float = 0.50,
) -> list[SpatialCandidate]:
    """Keep highest-support, lowest-error candidate within ``merge_dist_m``."""
    ordered = sorted(
        candidates,
        key=lambda c: (-c.station_count, c.mean_angular_error_rad),
    )
    kept: list[SpatialCandidate] = []
    for cand in ordered:
        if any(
            float(np.linalg.norm(cand.position_enu_m - prev.position_enu_m)) <= merge_dist_m
            for prev in kept
        ):
            continue
        kept.append(cand)
    return kept


def _extract_consistent_cliques(
    comp: list[int],
    w_rays: WindowRays,
    pair_dist: dict[tuple[int, int], float],
    pair_gate_m: float,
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
        used_sids = {w_rays.station_ids[u0], w_rays.station_ids[v0]}
        while True:
            best_add: tuple[float, int] | None = None
            for w in sorted(remaining):
                if w in clique or w_rays.station_ids[w] in used_sids:
                    continue
                dists: list[float] = []
                ok = True
                for m in clique:
                    key = (min(w, m), max(w, m))
                    d_wm = pair_dist.get(key)
                    if d_wm is None:
                        res = pairwise_ray_distance(
                            w_rays.origins[w],
                            w_rays.directions[w],
                            w_rays.origins[m],
                            w_rays.directions[m],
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
            used_sids.add(w_rays.station_ids[w_add])
        cliques.append(tuple(sorted(clique)))
        remaining.difference_update(clique)
    return cliques


def triangulate_multiview_hungarian(
    w_rays: WindowRays,
    *,
    min_stations: int = 2,
    pair_gate_m: float = 0.50,
    inlier_gate_m: float = 0.50,
    merge_dist_m: float = 0.45,
    min_sin_angle: float = 0.05,
) -> list[SpatialCandidate]:
    """Pairwise epipolar Hungarian matching + cycle-consistent cliques + Huber BA."""
    sids = sorted(w_rays.by_station)
    if len(sids) < min_stations:
        return []

    n_rays = len(w_rays.station_ids)
    adj: list[set[int]] = [set() for _ in range(n_rays)]
    pair_dist: dict[tuple[int, int], float] = {}

    for a in range(len(sids)):
        idx_a = w_rays.by_station[sids[a]]
        for b in range(a + 1, len(sids)):
            idx_b = w_rays.by_station[sids[b]]
            cost = np.full((len(idx_a), len(idx_b)), _FORBIDDEN_COST, dtype=np.float64)
            for ia, ra in enumerate(idx_a):
                oa, da = w_rays.origins[ra], w_rays.directions[ra]
                for ib, rb in enumerate(idx_b):
                    res = pairwise_ray_distance(
                        oa,
                        da,
                        w_rays.origins[rb],
                        w_rays.directions[rb],
                        min_sin_angle=min_sin_angle,
                    )
                    if res is not None and res[0] <= pair_gate_m:
                        cost[ia, ib] = res[0]
            for ia, ib, dist in gated_bipartite_match(cost, pair_gate_m):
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
        comp_sids = [w_rays.station_ids[r] for r in comp]
        if len(set(comp_sids)) == len(comp_sids):
            cliques.append(tuple(comp))
        else:
            cliques.extend(_extract_consistent_cliques(comp, w_rays, pair_dist, pair_gate_m))

    candidates: list[SpatialCandidate] = []
    for clique in cliques:
        if len(clique) < min_stations:
            continue
        refined = refine_triangulation_huber_gn(
            w_rays,
            clique,
            max_perp_m=inlier_gate_m,
        )
        if refined is None:
            continue
        pos, cov, ang_err = refined
        candidates.append(
            SpatialCandidate(
                position_enu_m=pos,
                covariance_enu_m2=cov,
                station_count=len(clique),
                mean_angular_error_rad=ang_err,
                ray_indices=clique,
            )
        )
    return suppress_duplicate_candidates(candidates, merge_dist_m=merge_dist_m)


def cv_kalman_predict(
    state: Array,
    covariance: Array,
    dt_s: float,
    q_accel: float,
) -> tuple[Array, Array]:
    """Predict 6-state [x,y,z,vx,vy,vz] constant-velocity Kalman state and covariance."""
    dt = max(0.0, dt_s)
    f_mat = np.eye(6, dtype=np.float64)
    f_mat[:3, 3:] = dt * np.eye(3, dtype=np.float64)
    g_mat = np.vstack((0.5 * dt * dt * np.eye(3), dt * np.eye(3)))
    q_mat = (g_mat @ g_mat.T) * q_accel
    pred_x = f_mat @ state
    pred_p = f_mat @ covariance @ f_mat.T + q_mat
    return pred_x, 0.5 * (pred_p + pred_p.T)
