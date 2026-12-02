//! Multi-target 6-state constant-velocity Kalman tracker (`fusion_tracking.py` & `fusion_matching.py` parity).

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::error::CenterError;
use crate::math::{
    covariance_factor_3x3, covariance_factor_6x6, eigh_sym_3x3, mat3_add, mat6_add, mat6_mul,
    mat6_transpose, mat6_vec, norm_sq3, scale3, sub3, symmetrize_6x6, EYE6, ZERO3, ZERO6,
};
use crate::types::{
    EventClockReading, EventId, FusionMeasurement, FusionStatus, Mat3, Mat6, MeasurementRef,
    TrackEvent, TrackLifecycle, TrackPrediction, TrackingPolicy, Vec3,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ResourceId {
    Track(usize),
    Measurement(usize),
}

#[derive(Debug, Clone)]
pub struct ExclusiveChoice {
    pub resources: Vec<ResourceId>,
    pub rank: (i64, i64),
    pub cost: f64,
}

#[derive(Debug, Clone)]
pub struct ExclusiveComponent {
    pub indices: BTreeSet<usize>,
    pub alternatives: Vec<BTreeSet<usize>>,
    pub truncated: bool,
}

/// Maximize integer rank, then minimize cost; retain near-optimal alternatives (`exclusive_components`).
pub fn exclusive_components(
    choices: &[ExclusiveChoice],
    margin: f64,
    maximum_nodes: usize,
) -> Vec<ExclusiveComponent> {
    let mut owners: HashMap<ResourceId, BTreeSet<usize>> = HashMap::new();
    for (index, choice) in choices.iter().enumerate() {
        for &res in &choice.resources {
            owners.entry(res).or_default().insert(index);
        }
    }

    let mut conflicts: Vec<BTreeSet<usize>> = Vec::with_capacity(choices.len());
    for choice in choices {
        let mut set = BTreeSet::new();
        for res in &choice.resources {
            if let Some(owned) = owners.get(res) {
                for &idx in owned {
                    set.insert(idx);
                }
            }
        }
        conflicts.push(set);
    }

    let mut remaining: BTreeSet<usize> = (0..choices.len()).collect();
    let mut results = Vec::new();

    while let Some(&start) = remaining.iter().next() {
        let mut component = BTreeSet::new();
        let mut pending = BTreeSet::new();
        pending.insert(start);
        while let Some(&idx) = pending.iter().next() {
            pending.remove(&idx);
            if component.insert(idx) {
                for &nb in &conflicts[idx] {
                    if !component.contains(&nb) {
                        pending.insert(nb);
                    }
                }
            }
        }
        for &idx in &component {
            remaining.remove(&idx);
        }

        type BranchState = (BTreeSet<usize>, BTreeSet<usize>, (i64, i64), f64);

        let mut best_rank: (i64, i64) = (-1, -1);
        let mut best_cost = f64::INFINITY;
        let mut solutions: Vec<(BTreeSet<usize>, f64)> = Vec::new();
        let mut stack: Vec<BranchState> = vec![(component.clone(), BTreeSet::new(), (0, 0), 0.0)];
        let mut nodes = 0usize;

        while !stack.is_empty() && nodes < maximum_nodes {
            let (available, selected, rank, cost) = stack.pop().unwrap();
            nodes += 1;

            let mut upper = rank;
            for &i in &available {
                upper.0 += choices[i].rank.0;
                upper.1 += choices[i].rank.1;
            }
            let tolerance = if best_cost.is_finite() {
                let x = 1.0_f64.max(best_cost.abs());
                32.0 * (x.next_up() - x)
            } else {
                0.0
            };
            if upper < best_rank || (upper == best_rank && cost > best_cost + margin + tolerance) {
                continue;
            }
            if available.is_empty() {
                if rank > best_rank {
                    best_rank = rank;
                    best_cost = cost;
                    solutions = vec![(selected, cost)];
                } else if rank == best_rank {
                    best_cost = best_cost.min(cost);
                    solutions.push((selected, cost));
                }
                continue;
            }

            let index = *available
                .iter()
                .min_by(|&&a, &&b| {
                    (-choices[a].rank.0)
                        .cmp(&(-choices[b].rank.0))
                        .then_with(|| (-choices[a].rank.1).cmp(&(-choices[b].rank.1)))
                        .then_with(|| choices[a].cost.total_cmp(&choices[b].cost))
                        .then_with(|| a.cmp(&b))
                })
                .unwrap();

            let mut avail_excl = available.clone();
            avail_excl.remove(&index);
            stack.push((avail_excl, selected.clone(), rank, cost));

            let mut avail_incl = available;
            for c_idx in &conflicts[index] {
                avail_incl.remove(c_idx);
            }
            let mut sel_incl = selected;
            sel_incl.insert(index);
            let choice = &choices[index];
            stack.push((
                avail_incl,
                sel_incl,
                (rank.0 + choice.rank.0, rank.1 + choice.rank.1),
                cost + choice.cost,
            ));
        }

        let tolerance = if best_cost.is_finite() {
            let x = 1.0_f64.max(best_cost.abs());
            32.0 * (x.next_up() - x)
        } else {
            0.0
        };
        let truncated = !stack.is_empty();
        let alternatives = if truncated {
            Vec::new()
        } else {
            solutions
                .into_iter()
                .filter(|&(_, cost)| cost <= best_cost + margin + tolerance)
                .map(|(sel, _)| sel)
                .collect()
        };
        results.push(ExclusiveComponent {
            indices: component,
            alternatives,
            truncated,
        });
    }

    results
}

#[derive(Debug, Clone)]
struct Track {
    track_id: String,
    last_measurement: FusionMeasurement,
    seed_position: Vec3,
    seed_covariance: Mat3,
    count: usize,
    lifecycle: TrackLifecycle,
    state: Option<[f64; 6]>,
    covariance: Option<Mat6>,
}

#[derive(Debug, Clone)]
struct Observation {
    measurement: FusionMeasurement,
    position: Vec3,
    covariance: Mat3,
    /// `3 x 6` observation model `[I_3, B]`
    model: [[f64; 6]; 3],
    meas_ref: MeasurementRef,
}

const MIN_POS_VAR_M2: f64 = 25.0; // 5.0^2 physical resolution floor

/// Multi-target constant-velocity Kalman tracker (`CenterTrackingModule`).
#[derive(Debug, Clone)]
pub struct CenterTrackingModule {
    pub center_session_id: String,
    pub clock_domain_id: String,
    pub world_frame_id: String,
    pub policy: TrackingPolicy,
    acceleration: Mat3,
    tracks: Vec<Track>,
    next_id: usize,
    horizon_ns: Option<i64>,
    seen: HashSet<MeasurementRef>,
}

impl CenterTrackingModule {
    pub fn new(
        center_session_id: String,
        clock_domain_id: String,
        world_frame_id: String,
        policy: TrackingPolicy,
    ) -> Result<Self, CenterError> {
        if policy.confirmation_measurement_count < 2
            || policy.confirmation_max_gap_ns <= 0
            || policy.coast_after_ns < 0
            || policy.delete_after_ns <= policy.coast_after_ns
            || !policy.association_gate_mahalanobis_squared.is_finite()
            || policy.association_gate_mahalanobis_squared < 0.0
            || !policy.initialization_spatial_gate_m.is_finite()
            || policy.initialization_spatial_gate_m <= 0.0
            || !policy.association_ambiguity_margin.is_finite()
            || policy.association_ambiguity_margin < 0.0
            || policy.maximum_assignment_search_nodes == 0
        {
            return Err(CenterError::InvalidInput(
                "invalid tracking policy".to_string(),
            ));
        }
        let factor = covariance_factor_3x3(
            &policy.process_acceleration_covariance_enu_m2ps4,
            "process acceleration covariance (m2/s4)",
        )?;
        let mut factor_t = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                factor_t[i][j] = factor[j][i];
            }
        }
        let acceleration = crate::math::mat3_mul(&factor, &factor_t);
        Ok(Self {
            center_session_id,
            clock_domain_id,
            world_frame_id,
            policy,
            acceleration,
            tracks: Vec::new(),
            next_id: 1,
            horizon_ns: None,
            seen: HashSet::new(),
        })
    }

    fn check_time(&self, clock: &str, time_ns: i64) -> Result<(), CenterError> {
        if clock != self.clock_domain_id {
            return Err(CenterError::InvalidInput(
                "tracking clock domain mismatch".to_string(),
            ));
        }
        if let Some(horizon) = self.horizon_ns {
            if time_ns < horizon {
                return Err(CenterError::InvalidInput(
                    "tracking event time must not move backwards".to_string(),
                ));
            }
        }
        Ok(())
    }

    fn predict_track(&self, track: &Track, time_ns: i64) -> ([f64; 6], Mat6) {
        let state = track
            .state
            .expect("predict_track requires initialized state");
        let cov_in = track
            .covariance
            .expect("predict_track requires initialized covariance");
        let dt = (time_ns - track.last_measurement.reference_time_ns) as f64 / 1e9;

        let mut transition = EYE6;
        for i in 0..3 {
            transition[i][i + 3] = dt;
        }
        // acceleration_G (6x3) = [0.5*dt^2 * I_3; dt * I_3]
        let dt2_half = 0.5 * dt * dt;
        let mut g = [[0.0_f64; 3]; 6];
        for i in 0..3 {
            g[i][i] = dt2_half;
            g[i + 3][i] = dt;
        }
        // g @ self.acceleration @ g.T
        let mut ga = [[0.0_f64; 3]; 6];
        for (r, ga_row) in ga.iter_mut().enumerate() {
            for (c, ga_val) in ga_row.iter_mut().enumerate() {
                *ga_val = g[r][0] * self.acceleration[0][c]
                    + g[r][1] * self.acceleration[1][c]
                    + g[r][2] * self.acceleration[2][c];
            }
        }
        let mut q = ZERO6;
        for i in 0..6 {
            for j in 0..6 {
                q[i][j] = ga[i][0] * g[j][0] + ga[i][1] * g[j][1] + ga[i][2] * g[j][2];
            }
        }

        let f_p_ft = mat6_mul(
            &mat6_mul(&transition, &cov_in),
            &mat6_transpose(&transition),
        );
        let mut covariance = symmetrize_6x6(&mat6_add(&f_p_ft, &q));
        for (i, row) in covariance.iter_mut().enumerate().take(3) {
            row[i] = row[i].max(MIN_POS_VAR_M2);
        }
        (mat6_vec(&transition, &state), covariance)
    }

    pub fn predict(
        &self,
        clock_domain_id: &str,
        reference_time_ns: i64,
    ) -> Result<Vec<TrackPrediction>, CenterError> {
        self.check_time(clock_domain_id, reference_time_ns)?;
        let mut predictions = Vec::new();
        for track in &self.tracks {
            if track.state.is_some() {
                let (state, covariance) = self.predict_track(track, reference_time_ns);
                let cap = if track.lifecycle == TrackLifecycle::Tentative {
                    self.policy.confirmation_max_gap_ns + 1
                } else {
                    self.policy.delete_after_ns
                };
                predictions.push(TrackPrediction {
                    center_session_id: self.center_session_id.clone(),
                    track_id: track.track_id.clone(),
                    clock_domain_id: self.clock_domain_id.clone(),
                    world_frame_id: self.world_frame_id.clone(),
                    reference_time_ns,
                    valid_until_ns: track.last_measurement.reference_time_ns
                        + self.policy.delete_after_ns.min(cap),
                    position_enu_m: [state[0], state[1], state[2]],
                    velocity_enu_mps: [state[3], state[4], state[5]],
                    conditional_state_covariance_enu: Some(covariance),
                });
            }
        }
        Ok(predictions)
    }

    fn make_event(
        &self,
        track: &Track,
        time_ns: i64,
        reasons: Vec<String>,
        sources: Vec<MeasurementRef>,
    ) -> TrackEvent {
        let (position, velocity, covariance) = if track.state.is_none() {
            let pos = if time_ns == track.last_measurement.reference_time_ns {
                track.last_measurement.position_enu_m
            } else {
                None
            };
            (pos, None, None)
        } else {
            let (state, predicted_cov) = self.predict_track(track, time_ns);
            (
                Some([state[0], state[1], state[2]]),
                Some([state[3], state[4], state[5]]),
                Some(predicted_cov),
            )
        };
        TrackEvent {
            center_session_id: self.center_session_id.clone(),
            track_id: track.track_id.clone(),
            clock_domain_id: self.clock_domain_id.clone(),
            world_frame_id: self.world_frame_id.clone(),
            event_time_ns: time_ns,
            lifecycle: track.lifecycle,
            position_enu_m: position,
            velocity_enu_mps: velocity,
            conditional_state_covariance: covariance,
            source_measurement_refs: sources,
            reason_codes: reasons,
        }
    }

    fn expired(&self, track: &Track, time_ns: i64) -> bool {
        let gap = time_ns - track.last_measurement.reference_time_ns;
        gap >= self.policy.delete_after_ns
            || (track.lifecycle == TrackLifecycle::Tentative
                && gap > self.policy.confirmation_max_gap_ns)
    }

    fn retire(&mut self, time_ns: i64) -> Vec<TrackEvent> {
        let mut events = Vec::new();
        let mut keep = Vec::with_capacity(self.tracks.len());
        for mut track in std::mem::take(&mut self.tracks) {
            if self.expired(&track, time_ns) {
                let reason = if track.lifecycle == TrackLifecycle::Tentative
                    && time_ns - track.last_measurement.reference_time_ns
                        > self.policy.confirmation_max_gap_ns
                {
                    "confirmation_expired"
                } else {
                    "measurement_timeout"
                };
                track.lifecycle = TrackLifecycle::Deleted;
                events.push(self.make_event(&track, time_ns, vec![reason.to_string()], Vec::new()));
            } else {
                keep.push(track);
            }
        }
        self.tracks = keep;
        events
    }

    fn missing(
        &self,
        track: &mut Track,
        time_ns: i64,
        emit: bool,
        reason: &str,
    ) -> Vec<TrackEvent> {
        let changed = track.lifecycle == TrackLifecycle::Confirmed
            && time_ns - track.last_measurement.reference_time_ns >= self.policy.coast_after_ns;
        if changed {
            track.lifecycle = TrackLifecycle::Coasting;
        }
        if changed || emit {
            vec![self.make_event(track, time_ns, vec![reason.to_string()], Vec::new())]
        } else {
            Vec::new()
        }
    }

    fn innovation(
        &self,
        track: &Track,
        obs: &Observation,
    ) -> Result<([f64; 6], Mat6, Vec3, Mat3, f64), CenterError> {
        let (state, prior) = self.predict_track(track, obs.measurement.reference_time_ns);
        let mut hx = [0.0_f64; 3];
        for (i, row) in obs.model.iter().enumerate() {
            let mut s = 0.0;
            for (j, &w) in row.iter().enumerate() {
                s += w * state[j];
            }
            hx[i] = s;
        }
        let innov = sub3(obs.position, hx);

        // residual_cov = H @ prior @ H.T + R
        let mut h_p = [[0.0_f64; 6]; 3];
        for (i, hp_row) in h_p.iter_mut().enumerate() {
            for (j, hp_val) in hp_row.iter_mut().enumerate() {
                let mut s = 0.0;
                for (k, prior_row) in prior.iter().enumerate() {
                    s += obs.model[i][k] * prior_row[j];
                }
                *hp_val = s;
            }
        }
        let mut hpht = ZERO3;
        for (i, hpht_row) in hpht.iter_mut().enumerate() {
            for (j, hpht_val) in hpht_row.iter_mut().enumerate() {
                let mut s = 0.0;
                for (k, &hp_ik) in h_p[i].iter().enumerate() {
                    s += hp_ik * obs.model[j][k];
                }
                *hpht_val = s;
            }
        }
        let res_cov = mat3_add(&hpht, &obs.covariance);
        let (values, vectors) = eigh_sym_3x3(&res_cov);
        let max_abs = values.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let tolerance = 96.0 * f64::EPSILON * max_abs;
        if values[0] < -tolerance {
            return Err(CenterError::LinAlg(
                "innovation covariance is not positive semidefinite".to_string(),
            ));
        }

        let positive = [
            values[0] > tolerance,
            values[1] > tolerance,
            values[2] > tolerance,
        ];
        let mut components = [0.0_f64; 3];
        for k in 0..3 {
            components[k] =
                vectors[0][k] * innov[0] + vectors[1][k] * innov[1] + vectors[2][k] * innov[2];
        }

        let max_obs = obs.position.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let max_st = state[0..3].iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let roundoff = 32.0 * f64::EPSILON * 1.0_f64.max(max_obs).max(max_st);

        let impossible = (0..3).any(|k| !positive[k] && components[k].abs() > roundoff);
        let distance = if impossible {
            f64::INFINITY
        } else {
            let mut sum = 0.0_f64;
            for k in 0..3 {
                if positive[k] {
                    sum += (components[k] * components[k]) / values[k];
                }
            }
            sum
        };

        let mut inverse = ZERO3;
        for k in 0..3 {
            if positive[k] {
                let inv_v = 1.0 / values[k];
                for i in 0..3 {
                    for j in 0..3 {
                        inverse[i][j] += vectors[i][k] * inv_v * vectors[j][k];
                    }
                }
            }
        }

        Ok((state, prior, innov, inverse, distance))
    }

    fn cost(&self, track: &Track, obs: &Observation) -> Result<Option<f64>, CenterError> {
        let time_ns = obs.measurement.reference_time_ns;
        if let Some(motion) = &obs.measurement.motion_alignment {
            if motion.prior_track_id != track.track_id || track.state.is_none() {
                return Ok(None);
            }
        }
        if self.expired(track, time_ns) || time_ns <= track.last_measurement.reference_time_ns {
            return Ok(None);
        }
        if track.state.is_none() {
            let gate = self.policy.initialization_spatial_gate_m;
            let cost = norm_sq3(sub3(obs.position, track.seed_position)) / (gate * gate);
            return Ok(if cost <= 1.0 { Some(cost) } else { None });
        }
        let (_, _, _, _, distance) = self.innovation(track, obs)?;
        let gate = self.policy.association_gate_mahalanobis_squared;
        if distance <= gate {
            Ok(Some(if gate != 0.0 { distance / gate } else { 0.0 }))
        } else {
            Ok(None)
        }
    }

    fn assimilate(&self, track: &mut Track, obs: &Observation) -> Result<TrackEvent, CenterError> {
        let dt = (obs.measurement.reference_time_ns - track.last_measurement.reference_time_ns)
            as f64
            / 1e9;
        if track.state.is_none() {
            let vel = scale3(sub3(obs.position, track.seed_position), 1.0 / dt);
            track.state = Some([
                obs.position[0],
                obs.position[1],
                obs.position[2],
                vel[0],
                vel[1],
                vel[2],
            ]);
            let mut cov = ZERO6;
            let inv_dt = 1.0 / dt;
            let inv_dt2 = inv_dt * inv_dt;
            for i in 0..3 {
                for j in 0..3 {
                    let r_ij = obs.covariance[i][j];
                    cov[i][j] = r_ij;
                    cov[i][j + 3] = r_ij * inv_dt;
                    cov[i + 3][j] = r_ij * inv_dt;
                    cov[i + 3][j + 3] = (track.seed_covariance[i][j] + r_ij) * inv_dt2;
                }
            }
            track.covariance = Some(cov);
        } else {
            let (state, prior, innov, inverse, _) = self.innovation(track, obs)?;
            // gain (6x3) = prior (6x6) @ H^T (6x3) @ inverse (3x3)
            let mut p_ht = [[0.0_f64; 3]; 6];
            for (i, pht_row) in p_ht.iter_mut().enumerate() {
                for (j, pht_val) in pht_row.iter_mut().enumerate() {
                    let mut s = 0.0;
                    for (k, &m_jk) in obs.model[j].iter().enumerate() {
                        s += prior[i][k] * m_jk;
                    }
                    *pht_val = s;
                }
            }
            let mut gain = [[0.0_f64; 3]; 6];
            for i in 0..6 {
                for j in 0..3 {
                    gain[i][j] = p_ht[i][0] * inverse[0][j]
                        + p_ht[i][1] * inverse[1][j]
                        + p_ht[i][2] * inverse[2][j];
                }
            }

            let mut new_state = state;
            for i in 0..6 {
                new_state[i] +=
                    gain[i][0] * innov[0] + gain[i][1] * innov[1] + gain[i][2] * innov[2];
            }
            track.state = Some(new_state);

            // correction (6x6) = I_6 - gain @ H
            let mut correction = EYE6;
            for (i, corr_row) in correction.iter_mut().enumerate() {
                for (j, corr_val) in corr_row.iter_mut().enumerate() {
                    *corr_val -= gain[i][0] * obs.model[0][j]
                        + gain[i][1] * obs.model[1][j]
                        + gain[i][2] * obs.model[2][j];
                }
            }

            let prior_root = covariance_factor_6x6(&prior, "tracking prior covariance")?;
            let noise_root =
                covariance_factor_3x3(&obs.covariance, "independent measurement covariance")?;

            // roots (6x9) = [correction @ prior_root, gain @ noise_root]
            let left_root = mat6_mul(&correction, &prior_root);
            let mut right_root = [[0.0_f64; 3]; 6];
            for i in 0..6 {
                for j in 0..3 {
                    right_root[i][j] = gain[i][0] * noise_root[0][j]
                        + gain[i][1] * noise_root[1][j]
                        + gain[i][2] * noise_root[2][j];
                }
            }

            let mut new_cov = ZERO6;
            for i in 0..6 {
                for j in 0..6 {
                    let s_left: f64 = left_root[i]
                        .iter()
                        .zip(left_root[j].iter())
                        .map(|(&a, &b)| a * b)
                        .sum();
                    let s_right: f64 = right_root[i]
                        .iter()
                        .zip(right_root[j].iter())
                        .map(|(&a, &b)| a * b)
                        .sum();
                    new_cov[i][j] = s_left + s_right;
                }
            }
            for (i, row) in new_cov.iter_mut().enumerate().take(3) {
                row[i] = row[i].max(MIN_POS_VAR_M2);
            }
            track.covariance = Some(new_cov);
        }

        let recovered = track.lifecycle == TrackLifecycle::Coasting;
        track.count += 1;
        track.last_measurement = obs.measurement.clone();
        if track.count >= self.policy.confirmation_measurement_count {
            track.lifecycle = TrackLifecycle::Confirmed;
        }
        let reasons = if recovered {
            vec![
                "measurement_update".to_string(),
                "track_recovered".to_string(),
            ]
        } else {
            vec!["measurement_update".to_string()]
        };
        Ok(self.make_event(
            track,
            obs.measurement.reference_time_ns,
            reasons,
            vec![obs.meas_ref.clone()],
        ))
    }

    pub fn update(
        &mut self,
        measurements: &[FusionMeasurement],
        clock_domain_id: &str,
        event_time_ns: i64,
    ) -> Result<Vec<TrackEvent>, CenterError> {
        self.check_time(clock_domain_id, event_time_ns)?;

        let mut sorted_meas: Vec<&FusionMeasurement> = measurements.iter().collect();
        sorted_meas.sort_by(|a, b| {
            a.reference_time_ns
                .cmp(&b.reference_time_ns)
                .then_with(|| a.measurement_id.cmp(&b.measurement_id))
        });

        let mut observations: Vec<Observation> = Vec::new();
        let mut refs: HashSet<MeasurementRef> = HashSet::new();
        let mut ray_ids: HashSet<EventId> = HashSet::new();

        for measurement in sorted_meas {
            if measurement.status != FusionStatus::Located {
                continue;
            }
            if measurement.center_session_id != self.center_session_id
                || measurement.clock_domain_id != self.clock_domain_id
                || measurement.world_frame_id != self.world_frame_id
            {
                return Err(CenterError::InvalidInput(
                    "measurement session, frame or clock mismatch".to_string(),
                ));
            }
            let meas_ref = MeasurementRef {
                center_session_id: measurement.center_session_id.clone(),
                measurement_id: measurement.measurement_id.clone(),
            };
            if self.seen.contains(&meas_ref) || refs.contains(&meas_ref) {
                return Err(CenterError::InvalidInput(
                    "measurement already consumed".to_string(),
                ));
            }
            if measurement.reference_time_ns > event_time_ns
                || self
                    .horizon_ns
                    .is_some_and(|h| measurement.reference_time_ns <= h)
            {
                return Err(CenterError::InvalidInput(
                    "measurement requires a later exposure within the consumed batch horizon"
                        .to_string(),
                ));
            }
            let mut position = measurement.position_enu_m.ok_or_else(|| {
                CenterError::InvalidInput(
                    "located measurement requires a finite position".to_string(),
                )
            })?;
            if position.iter().any(|x| !x.is_finite()) {
                return Err(CenterError::InvalidInput(
                    "located measurement requires a finite ENU 3-vector".to_string(),
                ));
            }
            let cov_raw = measurement
                .conditional_position_covariance_enu_m2
                .ok_or_else(|| {
                    CenterError::InvalidInput(
                        "tracking requires an explicit conditional measurement covariance"
                            .to_string(),
                    )
                })?;
            for eid in &measurement.supporting_ray_event_ids {
                if ray_ids.contains(eid) {
                    return Err(CenterError::InvalidInput(
                        "ray evidence assigned to multiple measurements".to_string(),
                    ));
                }
            }
            let mut factor = covariance_factor_3x3(&cov_raw, "measurement covariance (m2)")?;
            let mut model = [[0.0_f64; 6]; 3];
            for (i, row) in model.iter_mut().enumerate() {
                row[i] = 1.0;
            }

            if let Some(motion) = &measurement.motion_alignment {
                let proj = motion.velocity_projection_s;
                let vel = motion.velocity_enu_mps;
                if proj.iter().flatten().any(|x| !x.is_finite())
                    || vel.iter().any(|x| !x.is_finite())
                {
                    return Err(CenterError::InvalidInput(
                        "invalid motion alignment observation".to_string(),
                    ));
                }
                for (i, pos_i) in position.iter_mut().enumerate() {
                    *pos_i += proj[i][0] * vel[0] + proj[i][1] * vel[1] + proj[i][2] * vel[2];
                    model[i][3] = proj[i][0];
                    model[i][4] = proj[i][1];
                    model[i][5] = proj[i][2];
                }
                factor = covariance_factor_3x3(
                    &motion.independent_position_covariance_enu_m2,
                    "independent aligned measurement covariance (m2)",
                )?;
            }

            let mut factor_t = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    factor_t[i][j] = factor[j][i];
                }
            }
            let cov = crate::math::mat3_mul(&factor, &factor_t);

            observations.push(Observation {
                measurement: measurement.clone(),
                position,
                covariance: cov,
                model,
                meas_ref: meas_ref.clone(),
            });
            refs.insert(meas_ref);
            for eid in &measurement.supporting_ray_event_ids {
                ray_ids.insert(eid.clone());
            }
        }

        let mut choices: Vec<ExclusiveChoice> = Vec::new();
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for (track_index, track) in self.tracks.iter().enumerate() {
            for (obs_index, obs) in observations.iter().enumerate() {
                if let Some(cost) = self.cost(track, obs)? {
                    choices.push(ExclusiveChoice {
                        resources: vec![
                            ResourceId::Track(track_index),
                            ResourceId::Measurement(obs_index),
                        ],
                        rank: (1, 0),
                        cost,
                    });
                    pairs.push((track_index, obs_index));
                }
            }
        }

        let mut selected: BTreeSet<usize> = BTreeSet::new();
        let mut blocked: HashSet<usize> = HashSet::new();
        let mut ambiguous_tracks: HashMap<usize, &'static str> = HashMap::new();

        for component in exclusive_components(
            &choices,
            self.policy.association_ambiguity_margin,
            self.policy.maximum_assignment_search_nodes,
        ) {
            let certain: BTreeSet<usize> =
                if component.truncated || component.alternatives.is_empty() {
                    BTreeSet::new()
                } else {
                    let mut iter = component.alternatives.iter();
                    let mut inter = iter.next().unwrap().clone();
                    for alt in iter {
                        inter.retain(|x| alt.contains(x));
                    }
                    inter
                };
            for &idx in &certain {
                selected.insert(idx);
            }
            let uncertain: BTreeSet<usize> = if component.truncated {
                component.indices.clone()
            } else {
                let mut union = BTreeSet::new();
                for alt in &component.alternatives {
                    for &idx in alt {
                        if !certain.contains(&idx) {
                            union.insert(idx);
                        }
                    }
                }
                union
            };
            let reason = if component.truncated {
                "measurement_assignment_search_truncated"
            } else {
                "measurement_assignment_ambiguous"
            };
            for idx in uncertain {
                let (track_index, obs_index) = pairs[idx];
                blocked.insert(obs_index);
                ambiguous_tracks.insert(track_index, reason);
            }
        }

        // Validation & matching succeeded: now commit mutations atomically.
        self.seen.extend(refs);
        self.horizon_ns = Some(event_time_ns);

        let initial_track_count = self.tracks.len();
        let initial_track_ids: Vec<String> =
            self.tracks.iter().map(|t| t.track_id.clone()).collect();

        let mut events: Vec<TrackEvent> = Vec::new();
        let mut assigned_tracks: HashSet<usize> = HashSet::new();
        let mut assigned_observations: HashSet<usize> = HashSet::new();

        for &idx in &selected {
            let (track_index, obs_index) = pairs[idx];
            let mut track = self.tracks[track_index].clone();
            let ev = self.assimilate(&mut track, &observations[obs_index])?;
            self.tracks[track_index] = track;
            events.push(ev);
            assigned_tracks.insert(track_index);
            assigned_observations.insert(obs_index);
        }

        for (obs_index, obs) in observations.iter().enumerate() {
            if !assigned_observations.contains(&obs_index)
                && !blocked.contains(&obs_index)
                && obs.measurement.motion_alignment.is_none()
            {
                let track = Track {
                    track_id: format!("track-{}", self.next_id),
                    last_measurement: obs.measurement.clone(),
                    seed_position: obs.position,
                    seed_covariance: obs.covariance,
                    count: 1,
                    lifecycle: TrackLifecycle::Tentative,
                    state: None,
                    covariance: None,
                };
                self.next_id += 1;
                events.push(self.make_event(
                    &track,
                    obs.measurement.reference_time_ns,
                    vec!["position_seed".to_string()],
                    vec![obs.meas_ref.clone()],
                ));
                self.tracks.push(track);
            }
        }

        events.extend(self.retire(event_time_ns));

        let mut assigned_obs_to_track: HashMap<usize, &str> = HashMap::new();
        for &idx in &selected {
            let (track_index, obs_index) = pairs[idx];
            assigned_obs_to_track.insert(obs_index, initial_track_ids[track_index].as_str());
        }

        let active_ids: HashSet<String> = self.tracks.iter().map(|t| t.track_id.clone()).collect();

        for (index, tid) in initial_track_ids
            .iter()
            .enumerate()
            .take(initial_track_count)
        {
            if !assigned_tracks.contains(&index) && active_ids.contains(tid) {
                let contending = pairs.iter().any(|&(t_idx, obs_idx)| {
                    t_idx == index && assigned_obs_to_track.contains_key(&obs_idx)
                });
                let reason = if contending {
                    "measurement_assigned_to_other_track"
                } else if let Some(&r) = ambiguous_tracks.get(&index) {
                    r
                } else if !observations.is_empty() {
                    "measurement_gate_failed"
                } else {
                    "no_measurement"
                };
                let pos_in_vec = self
                    .tracks
                    .iter()
                    .position(|t| &t.track_id == tid)
                    .expect("active track must exist");
                let mut tr = self.tracks[pos_in_vec].clone();
                events.extend(self.missing(&mut tr, event_time_ns, true, reason));
                self.tracks[pos_in_vec] = tr;
            }
        }

        events.sort_by(|a, b| {
            a.event_time_ns
                .cmp(&b.event_time_ns)
                .then_with(|| a.track_id.cmp(&b.track_id))
        });
        Ok(events)
    }

    pub fn advance(
        &mut self,
        event_clock: &EventClockReading,
    ) -> Result<Vec<TrackEvent>, CenterError> {
        self.check_time(&event_clock.clock_domain_id, event_clock.event_time_ns)?;
        if event_clock.mapping_uncertainty_ns != 0 {
            return Err(CenterError::InvalidInput(
                "tracking advancement requires exact consumed-window time".to_string(),
            ));
        }
        self.horizon_ns = Some(event_clock.event_time_ns);
        let mut events = self.retire(event_clock.event_time_ns);
        let tracks_len = self.tracks.len();
        for idx in 0..tracks_len {
            let mut tr = self.tracks[idx].clone();
            events.extend(self.missing(
                &mut tr,
                event_clock.event_time_ns,
                false,
                "no_measurement",
            ));
            self.tracks[idx] = tr;
        }
        Ok(events)
    }
}
