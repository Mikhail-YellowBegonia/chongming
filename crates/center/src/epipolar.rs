//! Continuous epipolar-Hungarian multi-view association (`fusion_epipolar.py` parity).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::error::CenterError;
use crate::math::{
    add3, covariance_factor_6x6, dot3, eigh_sym_3x3, mat3_add, mat3_scale, norm3,
    normalize3_clamped, outer3, py_repr_event_ids, scale3, sha256_hex, solve_3x3, sub3, EYE3,
    ZERO3,
};
use crate::types::{
    AdmittedRay, AssociatedRayGroup, AssociationBatch, AssociationBatchStatus, AssociationPolicy,
    CandidateBatch, CandidateBatchStatus, CandidateMethod, EventId, MotionAlignmentModel,
    ScoreDefinition, SealedObservationWindow, TrackPrediction, Vec3, VoxelSearchSpec,
};

const FORBIDDEN_COST: f64 = 1e9;

/// Optimal 1-to-1 matching allowing unmatched rows via slack columns at cost `gate`.
pub fn gated_bipartite_match(cost_matrix: &[Vec<f64>], gate: f64) -> Vec<(usize, usize, f64)> {
    let n_rows = cost_matrix.len();
    if n_rows == 0 {
        return Vec::new();
    }
    let n_cols = cost_matrix[0].len();
    if n_cols == 0 {
        return Vec::new();
    }

    let total_cols = n_cols + n_rows;
    let mut padded = vec![vec![FORBIDDEN_COST; total_cols]; n_rows];
    let mut valid = vec![vec![false; n_cols]; n_rows];

    for r in 0..n_rows {
        for c in 0..n_cols {
            let val = cost_matrix[r][c];
            if val.is_finite() && val <= gate {
                valid[r][c] = true;
                padded[r][c] = val;
            }
        }
        padded[r][n_cols + r] = gate + 1e-6;
    }

    let (rows, cols) = crate::math::linear_sum_assignment(&padded);
    let mut matches = Vec::new();
    for (&r, &c) in rows.iter().zip(cols.iter()) {
        if c < n_cols && valid[r][c] {
            matches.push((r, c, cost_matrix[r][c]));
        }
    }
    matches
}

/// Closest skew distances between two stations' forward unit rays with optional top-K mutual pruning.
#[allow(clippy::too_many_arguments)]
pub fn pairwise_ray_distances(
    o_a: &[Vec3],
    d_a: &[Vec3],
    o_b: &[Vec3],
    d_b: &[Vec3],
    gate_m: f64,
    min_sin_angle: f64,
    min_depth_m: f64,
    top_k_per_ray: usize,
) -> Vec<(usize, usize, f64)> {
    let na = o_a.len();
    let nb = o_b.len();
    if na == 0 || nb == 0 {
        return Vec::new();
    }

    let min_sin2 = min_sin_angle * min_sin_angle;
    let gate2 = gate_m * gate_m;
    let mut edges = Vec::new();

    for ia in 0..na {
        let oa = o_a[ia];
        let da = d_a[ia];
        for ib in 0..nb {
            let db = d_b[ib];
            let b = dot3(da, db);
            let denom = 1.0 - b * b;
            if denom < min_sin2 {
                continue;
            }
            let w0 = sub3(oa, o_b[ib]);
            let d = dot3(da, w0);
            let e = dot3(db, w0);
            let s1 = (b * e - d) / denom;
            let s2 = (e - b * d) / denom;
            if !(s1 > min_depth_m && s2 > min_depth_m) {
                continue;
            }
            let diff = sub3(add3(oa, scale3(da, s1)), add3(o_b[ib], scale3(db, s2)));
            let dist2 = dot3(diff, diff);
            if dist2 <= gate2 {
                edges.push((ia, ib, dist2.sqrt()));
            }
        }
    }

    if top_k_per_ray > 0 && edges.len() > top_k_per_ray * na.max(nb) {
        let mut by_a: HashMap<usize, Vec<(f64, usize)>> = HashMap::new();
        let mut by_b: HashMap<usize, Vec<(f64, usize)>> = HashMap::new();
        for &(ia, ib, dist) in &edges {
            by_a.entry(ia).or_default().push((dist, ib));
            by_b.entry(ib).or_default().push((dist, ia));
        }

        let mut keep_a: HashSet<(usize, usize)> = HashSet::new();
        for (ia, mut lst) in by_a {
            lst.sort_by(|x, y| x.0.total_cmp(&y.0).then_with(|| x.1.cmp(&y.1)));
            for &(_dist, ib) in lst.iter().take(top_k_per_ray) {
                keep_a.insert((ia, ib));
            }
        }

        let mut keep_b: HashSet<(usize, usize)> = HashSet::new();
        for (ib, mut lst) in by_b {
            lst.sort_by(|x, y| x.0.total_cmp(&y.0).then_with(|| x.1.cmp(&y.1)));
            for &(_dist, ia) in lst.iter().take(top_k_per_ray) {
                keep_b.insert((ia, ib));
            }
        }

        edges.retain(|&(ia, ib, _)| keep_a.contains(&(ia, ib)) && keep_b.contains(&(ia, ib)));
    }

    edges
}

/// Decompose sparse gated bipartite edges into connected components before Hungarian matching.
pub fn sparse_gated_bipartite_match(
    edges: &[(usize, usize, f64)],
    gate: f64,
) -> Vec<(usize, usize, f64)> {
    if edges.is_empty() {
        return Vec::new();
    }

    let mut adj_l: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
    let mut adj_r: HashMap<usize, Vec<(usize, f64)>> = HashMap::new();
    for &(l_idx, r_idx, dist) in edges {
        adj_l.entry(l_idx).or_default().push((r_idx, dist));
        adj_r.entry(r_idx).or_default().push((l_idx, dist));
    }

    let mut visited_l: HashSet<usize> = HashSet::new();
    let mut visited_r: HashSet<usize> = HashSet::new();
    let mut results = Vec::new();

    for &start_l in adj_l.keys() {
        if visited_l.contains(&start_l) {
            continue;
        }
        let mut comp_l = Vec::new();
        let mut comp_r = Vec::new();
        let mut stack = vec![(true, start_l)];
        visited_l.insert(start_l);

        while let Some((is_left, node)) = stack.pop() {
            if is_left {
                comp_l.push(node);
                if let Some(nbs) = adj_l.get(&node) {
                    for &(nb_r, _) in nbs {
                        if visited_r.insert(nb_r) {
                            stack.push((false, nb_r));
                        }
                    }
                }
            } else {
                comp_r.push(node);
                if let Some(nbs) = adj_r.get(&node) {
                    for &(nb_l, _) in nbs {
                        if visited_l.insert(nb_l) {
                            stack.push((true, nb_l));
                        }
                    }
                }
            }
        }

        if comp_l.len() == 1 && comp_r.len() == 1 {
            let (r0, d0) = adj_l[&comp_l[0]][0];
            results.push((comp_l[0], r0, d0));
            continue;
        }

        comp_l.sort_unstable();
        comp_r.sort_unstable();
        let l_map: HashMap<usize, usize> =
            comp_l.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let r_map: HashMap<usize, usize> =
            comp_r.iter().enumerate().map(|(j, &v)| (v, j)).collect();

        let mut cost = vec![vec![f64::INFINITY; comp_r.len()]; comp_l.len()];
        for &l_node in &comp_l {
            let li = l_map[&l_node];
            for &(r_node, dist) in &adj_l[&l_node] {
                cost[li][r_map[&r_node]] = dist;
            }
        }

        for (li, rj, dist) in gated_bipartite_match(&cost, gate) {
            results.push((comp_l[li], comp_r[rj], dist));
        }
    }

    results
}

/// Closed-form linear least-squares ray intersection (`_triangulate_dlt_linear`).
pub fn triangulate_dlt_linear(origins: &[Vec3], directions: &[Vec3]) -> Option<Vec3> {
    let n = origins.len();
    if n < 2 || directions.len() != n {
        return None;
    }

    let mut sum_ddt = ZERO3;
    let mut b_vec = [0.0_f64; 3];
    for (&o, &d) in origins.iter().zip(directions.iter()) {
        sum_ddt = mat3_add(&sum_ddt, &outer3(d, d));
        let d_dot_o = dot3(d, o);
        b_vec = add3(b_vec, sub3(o, scale3(d, d_dot_o)));
    }
    let n_eye = mat3_scale(&EYE3, n as f64);
    let mut a_mat = ZERO3;
    for i in 0..3 {
        for j in 0..3 {
            a_mat[i][j] = n_eye[i][j] - sum_ddt[i][j];
        }
    }

    let (eigs, _) = eigh_sym_3x3(&a_mat);
    if eigs[0] <= 1e-6 * 1.0_f64.max(eigs[2]) {
        return None;
    }
    solve_3x3(a_mat, b_vec).ok()
}

/// Extract disjoint cycle-consistent cliques using Hungarian-matched adjacency.
pub fn extract_consistent_cliques_fast(
    adj: &[BTreeSet<usize>],
    pair_dist: &HashMap<(usize, usize), f64>,
    station_ids: &[String],
    min_clique_size: usize,
) -> Vec<Vec<usize>> {
    let mut sorted_edges: Vec<(f64, usize, usize)> = pair_dist
        .iter()
        .map(|(&(u, v), &dist)| (dist, u, v))
        .collect();
    sorted_edges.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut used: HashSet<usize> = HashSet::new();
    let mut cliques: Vec<Vec<usize>> = Vec::new();

    for (_dist, u0, v0) in sorted_edges {
        if used.contains(&u0) || used.contains(&v0) {
            continue;
        }
        let mut clique = vec![u0, v0];
        let mut used_sids: HashSet<&str> = HashSet::new();
        used_sids.insert(station_ids[u0].as_str());
        used_sids.insert(station_ids[v0].as_str());

        let common: Vec<usize> = adj[u0]
            .intersection(&adj[v0])
            .copied()
            .filter(|w| !used.contains(w))
            .collect();

        if !common.is_empty() {
            let mut candidates: Vec<(f64, usize)> = Vec::new();
            for w in common {
                if used_sids.contains(station_ids[w].as_str()) {
                    continue;
                }
                let d_u = pair_dist[&(u0.min(w), u0.max(w))];
                let d_v = pair_dist[&(v0.min(w), v0.max(w))];
                candidates.push((0.5 * (d_u + d_v), w));
            }
            candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            for (_score, w) in candidates {
                if used.contains(&w) || used_sids.contains(station_ids[w].as_str()) {
                    continue;
                }
                if clique
                    .iter()
                    .all(|&m_idx| pair_dist.contains_key(&(w.min(m_idx), w.max(m_idx))))
                {
                    clique.push(w);
                    used_sids.insert(station_ids[w].as_str());
                }
            }
        }

        if clique.len() >= min_clique_size {
            clique.sort_unstable();
            for &idx in &clique {
                used.insert(idx);
            }
            cliques.push(clique);
        }
    }

    cliques
}

pub(crate) fn reference_time_ns(rays: &[&AdmittedRay]) -> i64 {
    let mut min_t = i64::MAX;
    let mut max_t = i64::MIN;
    for r in rays {
        let t = r.event.midpoint_ns();
        min_t = min_t.min(t);
        max_t = max_t.max(t);
    }
    (min_t + max_t).div_euclid(2)
}

pub(crate) fn exposure_span_ns(rays: &[&AdmittedRay]) -> i64 {
    let mut min_start = i64::MAX;
    let mut max_end = i64::MIN;
    for r in rays {
        min_start = min_start.min(r.event.capture_time.exposure_start_ns);
        max_end = max_end.max(r.event.capture_time.exposure_end_ns);
    }
    max_end - min_start
}

pub(crate) fn validate_predictions(
    window: &SealedObservationWindow,
    world_frame_id: &str,
    predictions: &[TrackPrediction],
) -> Result<(), CenterError> {
    let mut seen_tracks = HashSet::new();
    for pred in predictions {
        if pred.center_session_id != window.key.center_session_id
            || pred.clock_domain_id != window.key.capture_clock_domain_id
            || pred.world_frame_id != world_frame_id
            || pred.position_enu_m.iter().any(|x| !x.is_finite())
            || pred.velocity_enu_mps.iter().any(|x| !x.is_finite())
        {
            return Err(CenterError::InvalidInput(
                "prediction session, frame, clock or position mismatch".to_string(),
            ));
        }
        if let Some(cov) = &pred.conditional_state_covariance_enu {
            covariance_factor_6x6(cov, "prediction covariance")?;
        }
        if !seen_tracks.insert(pred.track_id.as_str()) {
            return Err(CenterError::InvalidInput(
                "duplicate track prediction".to_string(),
            ));
        }
    }
    Ok(())
}

/// O(1) pass-through candidate generator for `n -> 1` epipolar association.
#[derive(Debug, Clone)]
pub struct DirectEpipolarCandidateModule {
    pub search: VoxelSearchSpec,
    pub minimum_independent_stations: usize,
}

impl DirectEpipolarCandidateModule {
    pub fn new(search: VoxelSearchSpec, minimum_independent_stations: usize) -> Self {
        Self {
            search,
            minimum_independent_stations,
        }
    }

    pub fn generate(
        &self,
        window: &SealedObservationWindow,
        _predictions: &[TrackPrediction],
    ) -> CandidateBatch {
        let unique_stations: HashSet<&str> = window
            .rays
            .iter()
            .map(|r| r.event.envelope.station_id.as_str())
            .collect();
        let status = if unique_stations.len() < self.minimum_independent_stations {
            CandidateBatchStatus::InsufficientStations
        } else {
            CandidateBatchStatus::CandidatesProposed
        };
        let mut examined: Vec<EventId> = window.rays.iter().map(|r| r.event.event_id()).collect();
        examined.sort();
        CandidateBatch {
            window: window.key.clone(),
            method: CandidateMethod::DirectGeometry,
            search: self.search.clone(),
            status,
            examined_ray_event_ids: examined,
            unguided_search_performed: false,
            reason_codes: Vec::new(),
        }
    }
}

/// Associate cross-station rays directly in continuous geometry via sparse Hungarian cliques.
#[derive(Debug, Clone)]
pub struct EpipolarHungarianAssociationModule {
    pub policy: AssociationPolicy,
    pub min_sin_angle: f64,
    pub min_depth_m: f64,
    pub new_track_minimum_stations: usize,
    pub density_tighten_rays_per_station: f64,
    pub max_unguided_rays_per_station: usize,
}

impl EpipolarHungarianAssociationModule {
    pub fn with_defaults(policy: AssociationPolicy) -> Result<Self, CenterError> {
        Self::new(policy, 0.01, 0.2, 3, 15.0, 250)
    }

    pub fn new(
        policy: AssociationPolicy,
        min_sin_angle: f64,
        min_depth_m: f64,
        new_track_minimum_stations: usize,
        density_tighten_rays_per_station: f64,
        max_unguided_rays_per_station: usize,
    ) -> Result<Self, CenterError> {
        if policy.minimum_independent_stations < 2
            || new_track_minimum_stations < policy.minimum_independent_stations
            || !policy.spatial_gate_m.is_finite()
            || policy.spatial_gate_m <= 0.0
            || !policy.prediction_spatial_gate_m.is_finite()
            || policy.prediction_spatial_gate_m <= 0.0
            || !min_sin_angle.is_finite()
            || !(0.0 < min_sin_angle && min_sin_angle < 1.0)
            || density_tighten_rays_per_station <= 0.0
            || max_unguided_rays_per_station < 1
        {
            return Err(CenterError::InvalidInput(
                "invalid epipolar-hungarian association policy".to_string(),
            ));
        }
        Ok(Self {
            policy,
            min_sin_angle,
            min_depth_m,
            new_track_minimum_stations,
            density_tighten_rays_per_station,
            max_unguided_rays_per_station,
        })
    }

    fn triangulate_and_validate(
        &self,
        clique: &[usize],
        origins: &[Vec3],
        directions: &[Vec3],
        gate_m: f64,
    ) -> Option<(Vec3, f64)> {
        let sub_o: Vec<Vec3> = clique.iter().map(|&idx| origins[idx]).collect();
        let sub_d: Vec<Vec3> = clique.iter().map(|&idx| directions[idx]).collect();
        let pt = triangulate_dlt_linear(&sub_o, &sub_d)?;
        let mut max_perp = 0.0_f64;
        for (&o, &d) in sub_o.iter().zip(sub_d.iter()) {
            let delta = sub3(pt, o);
            let depth = dot3(d, delta);
            if depth <= self.min_depth_m {
                return None;
            }
            let perp = norm3(sub3(delta, scale3(d, depth)));
            if perp > max_perp {
                max_perp = perp;
            }
        }
        if max_perp > gate_m {
            return None;
        }
        Some((pt, max_perp))
    }

    pub fn associate(
        &self,
        window: &SealedObservationWindow,
        candidates: &CandidateBatch,
        predictions: &[TrackPrediction],
    ) -> Result<AssociationBatch, CenterError> {
        if candidates.window != window.key {
            return Err(CenterError::InvalidInput(
                "candidate and observation windows differ".to_string(),
            ));
        }
        validate_predictions(window, &candidates.search.world_frame_id, predictions)?;

        let ray_list = &window.rays;
        let n_rays = ray_list.len();
        let all_ids: Vec<EventId> = ray_list.iter().map(|r| r.event.event_id()).collect();
        let sids: Vec<String> = ray_list
            .iter()
            .map(|r| r.event.envelope.station_id.clone())
            .collect();
        let unique_sids: BTreeSet<&str> = sids.iter().map(String::as_str).collect();
        let min_track_st = self.policy.minimum_independent_stations;

        if unique_sids.len() < min_track_st {
            let mut unassigned = all_ids;
            unassigned.sort();
            return Ok(AssociationBatch {
                window: window.key.clone(),
                selected_groups: Vec::new(),
                unassigned_ray_event_ids: unassigned,
                status: AssociationBatchStatus::InsufficientStations,
            });
        }

        let origins: Vec<Vec3> = ray_list.iter().map(|r| r.event.ray_origin_enu_m).collect();
        let directions: Vec<Vec3> = ray_list
            .iter()
            .map(|r| normalize3_clamped(r.event.ray_direction_enu_unit))
            .collect();

        let pair_gate = self.policy.spatial_gate_m;
        let pred_gate = self.policy.prediction_spatial_gate_m;
        let merge_m = if pair_gate <= 1.0 {
            pair_gate.min(0.45)
        } else {
            0.45 * pair_gate
        };

        let mut used_ray_indices: HashSet<usize> = HashSet::new();
        let mut used_rays: HashSet<EventId> = HashSet::new();
        let mut selected_positions: Vec<Vec3> = Vec::new();
        let mut selected: Vec<AssociatedRayGroup> = Vec::new();
        let score_def = ScoreDefinition::independent_station_count_v1();

        // Stage 1: Track-prediction-first ray claiming (2-station continuation allowed).
        if !predictions.is_empty() {
            let mut sorted_preds: Vec<&TrackPrediction> = predictions.iter().collect();
            sorted_preds.sort_by(|a, b| a.track_id.cmp(&b.track_id));

            for pred in sorted_preds {
                if used_ray_indices.len() == n_rays {
                    break;
                }
                let p_pos = pred.position_enu_m;
                let rem: Vec<usize> = (0..n_rays)
                    .filter(|idx| !used_ray_indices.contains(idx))
                    .collect();
                if rem.len() < min_track_st {
                    break;
                }

                let mut best_per_sid: HashMap<&str, (f64, usize)> = HashMap::new();
                let mut valid_count = 0usize;
                for &r_idx in &rem {
                    let delta = sub3(p_pos, origins[r_idx]);
                    let depth = dot3(directions[r_idx], delta);
                    if depth <= self.min_depth_m {
                        continue;
                    }
                    let perp = norm3(sub3(delta, scale3(directions[r_idx], depth)));
                    if perp > pred_gate {
                        continue;
                    }
                    valid_count += 1;
                    let sid = sids[r_idx].as_str();
                    match best_per_sid.get_mut(sid) {
                        Some(prev) => {
                            if perp < prev.0 {
                                *prev = (perp, r_idx);
                            }
                        }
                        None => {
                            best_per_sid.insert(sid, (perp, r_idx));
                        }
                    }
                }
                if valid_count < min_track_st || best_per_sid.len() < min_track_st {
                    continue;
                }

                let mut sorted_best: Vec<(f64, usize)> = best_per_sid.into_values().collect();
                sorted_best.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                let mut clique: Vec<usize> = sorted_best.into_iter().map(|(_d, idx)| idx).collect();

                let mut pt_res =
                    self.triangulate_and_validate(&clique, &origins, &directions, pair_gate);
                while pt_res.is_none() && clique.len() > min_track_st {
                    let sub_o: Vec<Vec3> = clique.iter().map(|&idx| origins[idx]).collect();
                    let sub_d: Vec<Vec3> = clique.iter().map(|&idx| directions[idx]).collect();
                    if let Some(pt_try) = triangulate_dlt_linear(&sub_o, &sub_d) {
                        let mut worst_idx = 0;
                        let mut worst_val = -1.0_f64;
                        for (i, (&o, &d)) in sub_o.iter().zip(sub_d.iter()).enumerate() {
                            let d_try = sub3(pt_try, o);
                            let dep_try = dot3(d, d_try);
                            let p_try = norm3(sub3(d_try, scale3(d, dep_try)));
                            if p_try > worst_val {
                                worst_val = p_try;
                                worst_idx = i;
                            }
                        }
                        clique.remove(worst_idx);
                    } else {
                        clique.pop();
                    }
                    pt_res =
                        self.triangulate_and_validate(&clique, &origins, &directions, pair_gate);
                }

                let Some((pt, _max_perp)) = pt_res else {
                    continue;
                };
                if norm3(sub3(pt, p_pos)) > pred_gate {
                    continue;
                }
                if selected_positions
                    .iter()
                    .any(|&pos| norm3(sub3(pt, pos)) <= merge_m)
                {
                    continue;
                }

                clique.sort_unstable();
                let mut ids: Vec<EventId> = clique.iter().map(|&r| all_ids[r].clone()).collect();
                ids.sort();
                let chosen: Vec<&AdmittedRay> = clique.iter().map(|&r| &ray_list[r]).collect();

                for &r in &clique {
                    used_ray_indices.insert(r);
                }
                for id in &ids {
                    used_rays.insert(id.clone());
                }
                selected_positions.push(pt);
                let repr_str = py_repr_event_ids(&ids);
                selected.push(AssociatedRayGroup {
                    hypothesis_id: format!("epipolar/{}", sha256_hex(repr_str.as_bytes())),
                    candidate_id: "epipolar-track-guided".to_string(),
                    window: window.key.clone(),
                    reference_time_ns: reference_time_ns(&chosen),
                    support_exposure_span_ns: exposure_span_ns(&chosen),
                    supporting_ray_event_ids: ids,
                    supporting_station_ids: chosen
                        .iter()
                        .map(|r| r.event.envelope.station_id.clone())
                        .collect(),
                    prior_track_id: Some(pred.track_id.clone()),
                    motion_alignment_model: MotionAlignmentModel::TrackPrediction,
                    score: clique.len() as f64,
                    score_definition: score_def.clone(),
                });
            }
        }

        // Stage 2: Unguided vectorized epipolar matching on remaining rays (strict >= 3 stations).
        let mut by_station: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (idx, sid) in sids.iter().enumerate() {
            if !used_ray_indices.contains(&idx) {
                by_station.entry(sid.clone()).or_default().push(idx);
            }
        }

        let unguided_sids: Vec<String> = by_station
            .iter()
            .filter(|(_, idxs)| idxs.len() <= self.max_unguided_rays_per_station)
            .map(|(sid, _)| sid.clone())
            .collect();
        let min_new_st = self.new_track_minimum_stations;

        if unguided_sids.len() >= min_new_st {
            let total_rays: usize = unguided_sids.iter().map(|sid| by_station[sid].len()).sum();
            let avg_rays = total_rays as f64 / unguided_sids.len() as f64;
            let (effective_gate, top_k) = if avg_rays > self.density_tighten_rays_per_station {
                let scale = (avg_rays / self.density_tighten_rays_per_station).sqrt();
                ((0.35 * pair_gate).max(pair_gate / scale), 4usize)
            } else {
                (pair_gate, 8usize)
            };

            let mut adj = vec![BTreeSet::new(); n_rays];
            let mut pair_dist: HashMap<(usize, usize), f64> = HashMap::new();

            for a in 0..unguided_sids.len() {
                let idx_a = &by_station[&unguided_sids[a]];
                let o_a: Vec<Vec3> = idx_a.iter().map(|&i| origins[i]).collect();
                let d_a: Vec<Vec3> = idx_a.iter().map(|&i| directions[i]).collect();
                for b in (a + 1)..unguided_sids.len() {
                    let idx_b = &by_station[&unguided_sids[b]];
                    let o_b: Vec<Vec3> = idx_b.iter().map(|&i| origins[i]).collect();
                    let d_b: Vec<Vec3> = idx_b.iter().map(|&i| directions[i]).collect();
                    let edges = pairwise_ray_distances(
                        &o_a,
                        &d_a,
                        &o_b,
                        &d_b,
                        effective_gate,
                        self.min_sin_angle,
                        self.min_depth_m,
                        top_k,
                    );
                    for (ia, ib, dist) in sparse_gated_bipartite_match(&edges, effective_gate) {
                        let ra = idx_a[ia];
                        let rb = idx_b[ib];
                        adj[ra].insert(rb);
                        adj[rb].insert(ra);
                        pair_dist.insert((ra.min(rb), ra.max(rb)), dist);
                    }
                }
            }

            let cliques = extract_consistent_cliques_fast(&adj, &pair_dist, &sids, min_new_st);

            let mut scored_cliques: Vec<(usize, f64, Vec<usize>, Vec3)> = Vec::new();
            for u_clique in cliques {
                if let Some((pt, max_perp)) =
                    self.triangulate_and_validate(&u_clique, &origins, &directions, pair_gate)
                {
                    scored_cliques.push((u_clique.len(), max_perp, u_clique, pt));
                }
            }

            scored_cliques.sort_by(|a, b| {
                b.0.cmp(&a.0)
                    .then_with(|| a.1.total_cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });

            for (n_st, _max_perp, u_clique, pt) in scored_cliques {
                let mut ids: Vec<EventId> = u_clique.iter().map(|&r| all_ids[r].clone()).collect();
                ids.sort();
                if ids.iter().any(|eid| used_rays.contains(eid)) {
                    continue;
                }
                if selected_positions
                    .iter()
                    .any(|&pos| norm3(sub3(pt, pos)) <= merge_m)
                {
                    continue;
                }
                let chosen: Vec<&AdmittedRay> = u_clique.iter().map(|&r| &ray_list[r]).collect();
                for id in &ids {
                    used_rays.insert(id.clone());
                }
                selected_positions.push(pt);
                let repr_str = py_repr_event_ids(&ids);
                selected.push(AssociatedRayGroup {
                    hypothesis_id: format!("epipolar/{}", sha256_hex(repr_str.as_bytes())),
                    candidate_id: "epipolar-direct".to_string(),
                    window: window.key.clone(),
                    reference_time_ns: reference_time_ns(&chosen),
                    support_exposure_span_ns: exposure_span_ns(&chosen),
                    supporting_ray_event_ids: ids,
                    supporting_station_ids: chosen
                        .iter()
                        .map(|r| r.event.envelope.station_id.clone())
                        .collect(),
                    prior_track_id: None,
                    motion_alignment_model: MotionAlignmentModel::NarrowWindowWithoutPrior,
                    score: n_st as f64,
                    score_definition: score_def.clone(),
                });
            }
        }

        let status = if !selected.is_empty() {
            if used_rays.len() == all_ids.len() {
                AssociationBatchStatus::AssociationsSelected
            } else {
                AssociationBatchStatus::PartiallyAssociated
            }
        } else {
            AssociationBatchStatus::NoValidAssociation
        };

        let mut unassigned: Vec<EventId> = all_ids
            .into_iter()
            .filter(|id| !used_rays.contains(id))
            .collect();
        unassigned.sort();
        unassigned.dedup();

        Ok(AssociationBatch {
            window: window.key.clone(),
            selected_groups: selected,
            unassigned_ray_event_ids: unassigned,
            status,
        })
    }
}
