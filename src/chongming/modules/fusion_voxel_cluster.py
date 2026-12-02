"""Archived/benchmark-only voxel-voting association (coarse-linear -> target-voxel clustering).

Excluded from the default online production Center assembly (see ``docs/design.md``):
- Because Edge ``knn_fd + Occupancy + L1`` compresses raw foreground pixels into sparse
  object-level rays (m ~ 1-200/station rather than m ~ 10^4 raw pixel rays), continuous
  epipolar association (``EpipolarHungarianAssociationModule``) is faster, avoids ROI clipping
  and grid discretization, and avoids the O(k^S) per-voxel Cartesian explosion under clutter.
- Retained for offline benchmark comparison and future GPU/dense-ray research where parallel
  voxel voting with non-combinatorial peak extraction remains applicable.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from numpy.typing import NDArray

from chongming.contracts import fusion as f
from chongming.contracts import model as m
from chongming.modules.base import ModuleShell
from chongming.modules.fusion_geometry import (
    _STATION_SCORE,
    _event_id,
    _exposure_span,
    _reference_time,
)
from chongming.modules.fusion_motion import (
    alignment_reference,
    midpoint,
    validate_policy,
    validate_predictions,
)
from chongming.ports import fusion as ports


@dataclass(frozen=True, kw_only=True)
class VoxelClusterAssociationModule(ModuleShell):
    """Associate cross-station rays via coarse linear intersection and second-round voxel voting.

    Step 1 (`candidates`) supplies first-round voxel support signatures.
    Step 2 evaluates unique ray combinations with fast linear `_line_fit`, votes each valid
    coarse intersection into its owning target voxel (collapsing small-angle multi-voxel
    activations onto one voxel), and greedily selects disjoint winning groups with optional
    3D post-merge for grid-boundary splits.
    Step 3 (`GeometryRefinementModule`) runs full-precision nonlinear GLS only on winners.
    """

    business_implemented = True
    policy: f.AssociationPolicy
    motion_policy: f.GeometryPolicy
    weights: ports.GeometryWeighting
    merge_distance_m: float | None = None

    def __post_init__(self) -> None:
        validate_policy(self.motion_policy)
        if (
            self.policy.minimum_independent_stations < 2
            or self.policy.temporal_gate_ns < 0
            or not math.isfinite(self.policy.spatial_gate_m)
            or self.policy.spatial_gate_m < 0
            or not math.isfinite(self.policy.prediction_spatial_gate_m)
            or self.policy.prediction_spatial_gate_m <= 0
            or (
                self.merge_distance_m is not None
                and (not math.isfinite(self.merge_distance_m) or self.merge_distance_m < 0)
            )
        ):
            raise ValueError("invalid voxel-cluster association policy")

    def associate(
        self,
        window: f.SealedObservationWindow,
        candidates: f.CandidateBatch,
        predictions: tuple[f.TrackPrediction, ...],
    ) -> f.AssociationBatch:
        if candidates.window != window.key:
            raise ValueError("candidate and observation windows differ")
        validate_predictions(window, candidates.search.world_frame_id, predictions)
        rays = {_event_id(ray): ray for ray in window.rays}
        conflicts: list[f.AssociationConflict] = []

        if any(
            reason in candidates.reason_codes
            for reason in ("candidate_limit_reached", "uncertainty_expansion_limit_reached")
        ):
            conflicts.append(
                f.AssociationConflict(
                    window=window.key,
                    competing_hypothesis_ids=(),
                    ray_event_ids=tuple(sorted(rays)),
                    reasons=(f.AssociationConflictReason.CANDIDATE_SEARCH_TRUNCATED,),
                    resolved=False,
                    selected_hypothesis_id=None,
                )
            )
            return f.AssociationBatch(
                window=window.key,
                selected_groups=(),
                conflicts=tuple(conflicts),
                unassigned_ray_event_ids=tuple(sorted(rays)),
                status=f.AssociationBatchStatus.ASSOCIATION_AMBIGUOUS,
            )

        search = candidates.search
        min_enu = np.asarray(search.min_enu_m, dtype=np.float64)
        max_enu = np.asarray(search.max_enu_m, dtype=np.float64)
        step_enu = np.asarray(search.step_enu_m, dtype=np.float64)
        merge_m = (
            0.5 * float(np.min(step_enu))
            if self.merge_distance_m is None
            else self.merge_distance_m
        )
        # Precompute per-ray (origin, unit_dir, P = I - d d^T, q = P @ o, t_mid_ns) once per window
        # for fast 3x3 closed-form coarse intersection (both static and velocity-aligned).
        ray_geom: dict[
            m.EventId,
            tuple[
                float,
                float,
                float,  # ox, oy, oz
                float,
                float,
                float,  # dx, dy, dz
                float,
                float,
                float,
                float,
                float,
                float,  # p00, p01, p02, p11, p12, p22
                float,
                float,
                float,  # q0, q1, q2
                int,  # t_mid_ns
            ],
        ] = {}
        usable_eids: set[m.EventId] = set()
        for eid, ray in rays.items():
            if self.weights.weight(ray).weight_scale > 0:
                usable_eids.add(eid)
            ox, oy, oz = (float(v) for v in ray.event.ray_origin_enu_m)
            dx, dy, dz = (float(v) for v in ray.event.ray_direction_enu_unit)
            inv_n = 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz)
            dx *= inv_n
            dy *= inv_n
            dz *= inv_n
            p00 = 1.0 - dx * dx
            p01 = -dx * dy
            p02 = -dx * dz
            p11 = 1.0 - dy * dy
            p12 = -dy * dz
            p22 = 1.0 - dz * dz
            q0 = p00 * ox + p01 * oy + p02 * oz
            q1 = p01 * ox + p11 * oy + p12 * oz
            q2 = p02 * ox + p12 * oy + p22 * oz
            ray_geom[eid] = (
                ox,
                oy,
                oz,
                dx,
                dy,
                dz,
                p00,
                p01,
                p02,
                p11,
                p12,
                p22,
                q0,
                q1,
                q2,
                midpoint(ray),
            )

        valid_preds = (
            tuple(
                item
                for item in sorted(predictions, key=lambda item: item.track_id)
                if item.conditional_state_covariance_enu is not None
                and window.key.start_ns <= item.reference_time_ns < window.key.end_ns
            )
            if self.motion_policy.motion_alignment_model is f.MotionAlignmentModel.TRACK_PREDICTION
            else ()
        )
        max_unaligned = self.motion_policy.maximum_unaligned_span_ns
        temporal_gate = self.policy.temporal_gate_ns
        min_x, min_y, min_z = float(min_enu[0]), float(min_enu[1]), float(min_enu[2])
        max_x, max_y, max_z = float(max_enu[0]), float(max_enu[1]), float(max_enu[2])
        step_x, step_y, step_z = float(step_enu[0]), float(step_enu[1]), float(step_enu[2])

        examined: set[tuple[tuple[m.EventId, ...], m.TrackId | None]] = set()
        # target_voxel -> (rank_tuple, max_residual_m, group, coarse_position_enu)
        voxel_winners: dict[
            tuple[int, int, int],
            tuple[tuple[int, int], float, f.AssociatedRayGroup, NDArray[np.float64]],
        ] = {}

        for candidate in candidates.candidates:
            if candidate.window != window.key:
                raise ValueError("spatial candidate belongs to another window")
            support = sorted(
                candidate.independent_station_support, key=lambda item: item.station_id
            )
            if len({item.station_id for item in support}) != len(support) or any(
                not item.alternative_ray_event_ids
                or any(
                    event_id not in rays or event_id[0] != item.station_id
                    for event_id in item.alternative_ray_event_ids
                )
                for item in support
            ):
                raise ValueError("invalid candidate station/ray support")
            if len(support) < self.policy.minimum_independent_stations:
                continue

            for count in range(len(support), self.policy.minimum_independent_stations - 1, -1):
                for stations in combinations(support, count):
                    for ids in product(
                        *(sorted(set(item.alternative_ray_event_ids)) for item in stations)
                    ):
                        if any(eid not in usable_eids for eid in ids):
                            continue
                        t_mids = [ray_geom[eid][15] for eid in ids]
                        t_min = min(t_mids)
                        t_max = max(t_mids)
                        spread = t_max - t_min
                        if spread > temporal_gate:
                            continue
                        modes: list[f.TrackPrediction | None] = []
                        if (
                            candidate.origin is f.CandidateOrigin.UNGUIDED_SEARCH
                            and spread <= max_unaligned
                        ):
                            modes.append(None)
                        elif spread > max_unaligned and valid_preds:
                            for item in valid_preds:
                                if item.valid_until_ns > t_min and (
                                    candidate.prior_track_id is None
                                    or candidate.prior_track_id == item.track_id
                                ):
                                    modes.append(item)
                        for prior in modes:
                            key = (ids, None if prior is None else prior.track_id)
                            if key in examined:
                                continue
                            examined.add(key)
                            reference = (t_min + t_max) // 2 if prior is None else t_min
                            fitted, max_res = self._fast_linear_gate(
                                ids,
                                ray_geom,
                                search,
                                min_x,
                                min_y,
                                min_z,
                                max_x,
                                max_y,
                                max_z,
                                reference,
                                None if prior is None else prior.velocity_enu_mps,
                            )
                            if fitted is None:
                                continue

                            matched_prior_id: m.TrackId | None = None
                            prior_bonus = 0
                            if prior is not None:
                                dt = (reference - prior.reference_time_ns) / 1e9
                                px, py, pz = prior.position_enu_m
                                vx, vy, vz = prior.velocity_enu_mps
                                ddx = float(fitted[0]) - (px + dt * vx)
                                ddy = float(fitted[1]) - (py + dt * vy)
                                ddz = float(fitted[2]) - (pz + dt * vz)
                                if (
                                    ddx * ddx + ddy * ddy + ddz * ddz
                                    > self.policy.prediction_spatial_gate_m**2
                                ):
                                    continue
                                matched_prior_id = prior.track_id
                                prior_bonus = 1

                            chosen = tuple(rays[event_id] for event_id in ids)
                            ref_exact = (
                                _reference_time(chosen)
                                if prior is None
                                else alignment_reference(chosen)
                            )
                            group = f.AssociatedRayGroup(
                                hypothesis_id="voxel-cluster/"
                                + hashlib.sha256(repr(key).encode()).hexdigest(),
                                candidate_id=candidate.candidate_id,
                                window=window.key,
                                reference_time_ns=ref_exact,
                                support_exposure_span_ns=_exposure_span(chosen),
                                supporting_ray_event_ids=ids,
                                supporting_station_ids=tuple(event_id[0] for event_id in ids),
                                prior_track_id=matched_prior_id,
                                motion_alignment_model=f.MotionAlignmentModel.NARROW_WINDOW_WITHOUT_PRIOR
                                if prior is None
                                else f.MotionAlignmentModel.TRACK_PREDICTION,
                                score=float(count),
                                score_definition=_STATION_SCORE,
                            )
                            vox = (
                                math.floor((float(fitted[0]) - min_x) / step_x),
                                math.floor((float(fitted[1]) - min_y) / step_y),
                                math.floor((float(fitted[2]) - min_z) / step_z),
                            )
                            rank = (count, prior_bonus)
                            prev = voxel_winners.get(vox)
                            if (
                                prev is None
                                or rank > prev[0]
                                or (rank == prev[0] and max_res < prev[1])
                            ):
                                voxel_winners[vox] = (rank, max_res, group, fitted)

        selected: list[f.AssociatedRayGroup] = []
        selected_positions: list[NDArray[np.float64]] = []
        used_rays: set[m.EventId] = set()
        used_tracks: set[m.TrackId] = set()

        ranked = sorted(
            voxel_winners.values(),
            key=lambda item: (-item[0][0], -item[0][1], item[1], item[2].supporting_ray_event_ids),
        )
        for _, _, group, fitted in ranked:
            if any(eid in used_rays for eid in group.supporting_ray_event_ids):
                continue
            if group.prior_track_id is not None and group.prior_track_id in used_tracks:
                continue
            if merge_m > 0.0 and any(
                float(np.linalg.norm(fitted - pos)) < merge_m for pos in selected_positions
            ):
                continue
            used_rays.update(group.supporting_ray_event_ids)
            if group.prior_track_id is not None:
                used_tracks.add(group.prior_track_id)
            selected.append(group)
            selected_positions.append(fitted)

        if candidates.status is f.CandidateBatchStatus.INSUFFICIENT_STATIONS:
            status = f.AssociationBatchStatus.INSUFFICIENT_STATIONS
        elif candidates.status is f.CandidateBatchStatus.NO_CANDIDATE_IN_VOLUME:
            status = f.AssociationBatchStatus.NO_CANDIDATE_IN_VOLUME
        elif selected:
            status = (
                f.AssociationBatchStatus.ASSOCIATIONS_SELECTED
                if len(used_rays) == len(rays)
                else f.AssociationBatchStatus.PARTIALLY_ASSOCIATED
            )
        else:
            status = f.AssociationBatchStatus.NO_VALID_ASSOCIATION

        return f.AssociationBatch(
            window=window.key,
            selected_groups=tuple(selected),
            conflicts=tuple(conflicts),
            unassigned_ray_event_ids=tuple(sorted(set(rays) - used_rays)),
            status=status,
        )

    def _fast_linear_gate(
        self,
        ids: tuple[m.EventId, ...],
        ray_geom: dict[
            m.EventId,
            tuple[
                float,
                float,
                float,
                float,
                float,
                float,
                float,
                float,
                float,
                float,
                float,
                float,
                float,
                float,
                float,
                int,
            ],
        ],
        search: m.VoxelSearchSpec,
        min_x: float,
        min_y: float,
        min_z: float,
        max_x: float,
        max_y: float,
        max_z: float,
        reference_ns: int,
        velocity: m.Vec3 | None,
    ) -> tuple[NDArray[np.float64] | None, float]:
        a00 = a01 = a02 = a11 = a12 = a22 = 0.0
        b0 = b1 = b2 = 0.0
        if velocity is None:
            for eid in ids:
                _, _, _, _, _, _, p00, p01, p02, p11, p12, p22, q0, q1, q2, _ = ray_geom[eid]
                a00 += p00
                a01 += p01
                a02 += p02
                a11 += p11
                a12 += p12
                a22 += p22
                b0 += q0
                b1 += q1
                b2 += q2
        else:
            vx_m, vy_m, vz_m = float(velocity[0]), float(velocity[1]), float(velocity[2])
            for eid in ids:
                ox, oy, oz, _, _, _, p00, p01, p02, p11, p12, p22, _, _, _, t_mid = ray_geom[eid]
                dt = (reference_ns - t_mid) * 1e-9
                oxs = ox + dt * vx_m
                oys = oy + dt * vy_m
                ozs = oz + dt * vz_m
                a00 += p00
                a01 += p01
                a02 += p02
                a11 += p11
                a12 += p12
                a22 += p22
                b0 += p00 * oxs + p01 * oys + p02 * ozs
                b1 += p01 * oxs + p11 * oys + p12 * ozs
                b2 += p02 * oxs + p12 * oys + p22 * ozs
        # Cofactors of symmetric 3x3 matrix A.
        c00 = a11 * a22 - a12 * a12
        c01 = a02 * a12 - a01 * a22
        c02 = a01 * a12 - a02 * a11
        c11 = a00 * a22 - a02 * a02
        c12 = a01 * a02 - a00 * a12
        c22 = a00 * a11 - a01 * a01
        det = a00 * c00 + a01 * c01 + a02 * c02
        trace = a00 + a11 + a22
        if det <= 1e-12 * (trace * trace * trace + 1.0):
            return None, 0.0
        inv_det = 1.0 / det
        fx = (c00 * b0 + c01 * b1 + c02 * b2) * inv_det
        fy = (c01 * b0 + c11 * b1 + c12 * b2) * inv_det
        fz = (c02 * b0 + c12 * b1 + c22 * b2) * inv_det
        if (
            fx < min_x - 1e-6
            or fx > max_x + 1e-6
            or fy < min_y - 1e-6
            or fy > max_y + 1e-6
            or fz < min_z - 1e-6
            or fz > max_z + 1e-6
        ):
            return None, 0.0
        gate_sq = self.policy.spatial_gate_m * self.policy.spatial_gate_m
        fwd = search.forward_range_m
        max_res_sq = 0.0
        if velocity is None:
            for eid in ids:
                ox, oy, oz, dx, dy, dz, _, _, _, _, _, _, _, _, _, _ = ray_geom[eid]
                vx = fx - ox
                vy = fy - oy
                vz = fz - oz
                depth = vx * dx + vy * dy + vz * dz
                if depth < -1e-6:
                    return None, 0.0
                if fwd is not None and (depth < fwd[0] - 1e-6 or depth > fwd[1] + 1e-6):
                    return None, 0.0
                rx = vx - depth * dx
                ry = vy - depth * dy
                rz = vz - depth * dz
                res_sq = rx * rx + ry * ry + rz * rz
                if res_sq > gate_sq:
                    return None, 0.0
                max_res_sq = max(max_res_sq, res_sq)
        else:
            vx_m, vy_m, vz_m = float(velocity[0]), float(velocity[1]), float(velocity[2])
            for eid in ids:
                ox, oy, oz, dx, dy, dz, _, _, _, _, _, _, _, _, _, t_mid = ray_geom[eid]
                dt = (reference_ns - t_mid) * 1e-9
                vx = fx - (ox + dt * vx_m)
                vy = fy - (oy + dt * vy_m)
                vz = fz - (oz + dt * vz_m)
                depth = vx * dx + vy * dy + vz * dz
                if depth < -1e-6:
                    return None, 0.0
                if fwd is not None and (depth < fwd[0] - 1e-6 or depth > fwd[1] + 1e-6):
                    return None, 0.0
                rx = vx - depth * dx
                ry = vy - depth * dy
                rz = vz - depth * dz
                res_sq = rx * rx + ry * ry + rz * rz
                if res_sq > gate_sq:
                    return None, 0.0
                max_res_sq = max(max_res_sq, res_sq)
        return np.array((fx, fy, fz), dtype=np.float64), math.sqrt(max_res_sq)
