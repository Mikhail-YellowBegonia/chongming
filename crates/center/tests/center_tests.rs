use std::collections::{BTreeSet, HashMap};

use center::epipolar::{
    extract_consistent_cliques_fast, DirectEpipolarCandidateModule,
    EpipolarHungarianAssociationModule,
};
use center::geometry::{CalibrationWeightingModule, GeometryRefinementModule};
use center::math::{cross3, dot3, eigh_sym_6x6, norm3, scale3, sub3, EYE3, ZERO3};
use center::tracking::CenterTrackingModule;
use center::{
    run_parity_json, AdmittedRay, AssociatedRayGroup, AssociationBatch, AssociationBatchStatus,
    AssociationPolicy, CalibrationSolutionRef, CalibrationUsage, CaptureTime, CenterHotPath,
    EpipolarParams, EventClockReading, EventEnvelope, FusionMeasurement, FusionStatus,
    GeometryPolicy, GeometryReason, InstallationStateRef, Mat3, MotionAlignmentEvidence,
    MotionAlignmentModel, ParityInput, ParityOutput, RayEvent, RayUncertainty, ScoreDefinition,
    SealedObservationWindow, TrackLifecycle, TrackPrediction, TrackingPolicy, Vec3,
    VoxelSearchSpec, WindowKey,
};

const SECOND: i64 = 1_000_000_000;

fn make_ray(
    station: &str,
    origin: Vec3,
    target: Vec3,
    sequence: i64,
    time_ns: i64,
    ang_var: f64,
    org_var: f64,
) -> AdmittedRay {
    let raw = sub3(target, origin);
    let d = scale3(raw, 1.0 / norm3(raw));
    let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut min_axis = 0;
    let mut min_val = d[0].abs();
    for (i, &di) in d.iter().enumerate().skip(1) {
        if di.abs() < min_val {
            min_val = di.abs();
            min_axis = i;
        }
    }
    let u_raw = cross3(d, axes[min_axis]);
    let u = scale3(u_raw, 1.0 / norm3(u_raw));
    let v = cross3(d, u);
    AdmittedRay {
        event: RayEvent {
            envelope: EventEnvelope {
                schema_version: "event-v1".to_string(),
                event_type: "ray".to_string(),
                station_id: station.to_string(),
                station_session_id: format!("sess-{station}"),
                sequence_no: sequence,
                station_config_digest: "cfg".to_string(),
            },
            frame_id: format!("f-{sequence}"),
            local_track_id: None,
            capture_time: CaptureTime {
                clock_domain_id: "clock".to_string(),
                exposure_start_ns: time_ns,
                exposure_end_ns: time_ns,
                clock_uncertainty_ns: 0,
                rolling_shutter_model: "none".to_string(),
            },
            world_frame_id: "world".to_string(),
            calibration_solution_ref: CalibrationSolutionRef {
                station_id: station.to_string(),
                station_session_id: format!("sess-{station}"),
                solution_id: "cal-1".to_string(),
            },
            calibration_usage: CalibrationUsage::Valid,
            ray_origin_enu_m: origin,
            ray_direction_enu_unit: d,
            uncertainty: RayUncertainty {
                model: "tangent_gaussian_v1".to_string(),
                tangent_u_enu_unit: u,
                tangent_v_enu_unit: v,
                independent_angular_covariance_rad2: [[ang_var, 0.0], [0.0, ang_var]],
                independent_origin_covariance_m2: [
                    [org_var, 0.0, 0.0],
                    [0.0, org_var, 0.0],
                    [0.0, 0.0, org_var],
                ],
                shared_installation_state_ref: InstallationStateRef {
                    station_id: station.to_string(),
                    config_digest: "cfg".to_string(),
                    state_version: "1".to_string(),
                },
                shared_calibration_solution_ref: CalibrationSolutionRef {
                    station_id: station.to_string(),
                    station_session_id: format!("sess-{station}"),
                    solution_id: "cal-1".to_string(),
                },
            },
            detection_score: 0.9,
            track_quality: None,
            quality_flags: Vec::new(),
        },
    }
}

fn default_search() -> VoxelSearchSpec {
    VoxelSearchSpec {
        world_frame_id: "world".to_string(),
        min_enu_m: [-5.0, -5.0, 0.0],
        max_enu_m: [5.0, 5.0, 10.0],
        step_enu_m: [1.0, 1.0, 1.0],
        forward_range_m: None,
    }
}

fn default_assoc_policy() -> AssociationPolicy {
    AssociationPolicy {
        minimum_independent_stations: 2,
        temporal_gate_ns: 40_000_000,
        spatial_gate_m: 0.5,
        ambiguity_score_margin: 0.0,
        prediction_spatial_gate_m: 1.5,
        maximum_hypotheses: 1024,
        maximum_search_nodes: 1024,
    }
}

fn default_geom_policy(loss: &str) -> GeometryPolicy {
    GeometryPolicy {
        minimum_independent_stations: 2,
        minimum_intersection_angle_rad: 0.01,
        maximum_condition_number: 1e6,
        maximum_residual_m: 2.0,
        robust_loss_definition: loss.to_string(),
        robust_loss_scale_sigma: 1.5,
        maximum_solver_iterations: 50,
        convergence_tolerance_m: 1e-8,
        motion_alignment_model: MotionAlignmentModel::TrackPrediction,
        conservative_speed_bound_mps: None,
        maximum_unaligned_span_ns: 1_000_000,
    }
}

fn default_track_policy() -> TrackingPolicy {
    TrackingPolicy {
        confirmation_measurement_count: 2,
        confirmation_max_gap_ns: 2 * SECOND,
        coast_after_ns: SECOND,
        delete_after_ns: 3 * SECOND,
        association_gate_mahalanobis_squared: 9.0,
        initialization_spatial_gate_m: 10.0,
        association_ambiguity_margin: 1e-6,
        maximum_assignment_search_nodes: 20_000,
        process_acceleration_covariance_enu_m2ps4: EYE3,
    }
}

fn make_window(rays: Vec<AdmittedRay>, start_ns: i64) -> SealedObservationWindow {
    SealedObservationWindow {
        key: WindowKey {
            center_session_id: "center".to_string(),
            capture_clock_domain_id: "clock".to_string(),
            start_ns,
            end_ns: start_ns + 1_000_000,
        },
        reference_time_ns: start_ns + 500_000,
        support_exposure_span_ns: 0,
        rays,
    }
}

#[test]
fn epipolar_separates_two_targets_and_enforces_station_counts() {
    let s1 = [-10.0, -10.0, 2.0];
    let s2 = [10.0, -10.0, 2.0];
    let s3 = [0.0, 10.0, 2.0];
    let t1 = [2.0, 1.0, 5.0];
    let t2 = [-3.0, 2.0, 6.0];
    let t = 1_000_000;

    let rays = vec![
        make_ray("s1", s1, t1, 1, t, 1e-6, 1e-4),
        make_ray("s2", s2, t1, 1, t, 1e-6, 1e-4),
        make_ray("s3", s3, t1, 1, t, 1e-6, 1e-4),
        make_ray("s1", s1, t2, 2, t, 1e-6, 1e-4),
        make_ray("s2", s2, t2, 2, t, 1e-6, 1e-4),
        make_ray("s3", s3, t2, 2, t, 1e-6, 1e-4),
        make_ray("s1", s1, [25.0, 25.0, 15.0], 3, t, 1e-6, 1e-4),
    ];
    let win = make_window(rays, t);
    let cand_mod = DirectEpipolarCandidateModule::new(default_search(), 2);
    let cands = cand_mod.generate(&win, &[]);
    let assoc = EpipolarHungarianAssociationModule::with_defaults(default_assoc_policy()).unwrap();

    let pred = TrackPrediction {
        center_session_id: "center".to_string(),
        track_id: "center:track-1".to_string(),
        clock_domain_id: "clock".to_string(),
        world_frame_id: "world".to_string(),
        reference_time_ns: win.reference_time_ns,
        valid_until_ns: win.reference_time_ns + 100_000_000,
        position_enu_m: [2.1, 1.0, 5.0],
        velocity_enu_mps: [1.0, 0.0, 0.0],
        conditional_state_covariance_enu: Some([
            [0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.1, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.1, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.1, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.1, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.1],
        ]),
    };

    let batch = assoc
        .associate(&win, &cands, std::slice::from_ref(&pred))
        .unwrap();
    assert_eq!(batch.selected_groups.len(), 2);
    assert_eq!(batch.unassigned_ray_event_ids.len(), 1);
    assert_eq!(batch.status, AssociationBatchStatus::PartiallyAssociated);

    let guided: Vec<_> = batch
        .selected_groups
        .iter()
        .filter(|g| g.prior_track_id.as_deref() == Some(pred.track_id.as_str()))
        .collect();
    assert_eq!(guided.len(), 1);
    assert_eq!(
        guided[0].motion_alignment_model,
        MotionAlignmentModel::TrackPrediction
    );

    // 2-station only: rejected for new tracks, allowed for continuation
    let two_rays = vec![
        make_ray("s1", s1, t1, 1, t, 1e-6, 1e-4),
        make_ray("s2", s2, t1, 1, t, 1e-6, 1e-4),
    ];
    let two_win = make_window(two_rays, t);
    let two_cands = cand_mod.generate(&two_win, &[]);
    let batch_new = assoc.associate(&two_win, &two_cands, &[]).unwrap();
    assert!(batch_new.selected_groups.is_empty());
    assert_eq!(batch_new.status, AssociationBatchStatus::NoValidAssociation);

    let batch_cont = assoc.associate(&two_win, &two_cands, &[pred]).unwrap();
    assert_eq!(batch_cont.selected_groups.len(), 1);
    assert_eq!(
        batch_cont.selected_groups[0].supporting_station_ids.len(),
        2
    );
}

#[test]
fn epipolar_burst_guard_and_clique_extraction() {
    let s1 = [-10.0, -10.0, 2.0];
    let s2 = [10.0, -10.0, 2.0];
    let s3 = [0.0, 10.0, 2.0];
    let s4 = [0.0, -12.0, 4.0];
    let t_true = [1.5, -0.5, 4.0];
    let t = 1_000_000;

    let mut rays = vec![
        make_ray("s1", s1, t_true, 1, t, 1e-6, 1e-4),
        make_ray("s2", s2, t_true, 1, t, 1e-6, 1e-4),
        make_ray("s3", s3, t_true, 1, t, 1e-6, 1e-4),
    ];
    for (sid_idx, &(sid, origin)) in [("s1", s1), ("s2", s2), ("s3", s3)].iter().enumerate() {
        for k in 0..30 {
            let tgt = [
                -20.0 + (k as f64) * 1.4 + (sid_idx as f64) * 0.3,
                -15.0 + ((k % 7) as f64) * 4.5,
                1.0 + ((k % 5) as f64) * 2.5,
            ];
            rays.push(make_ray(sid, origin, tgt, 10 + k as i64, t, 1e-6, 1e-4));
        }
    }
    for k in 0..260 {
        let tgt = [
            -15.0 + ((k % 20) as f64) * 1.5,
            -15.0 + ((k / 20) as f64) * 2.0,
            2.0 + ((k % 4) as f64),
        ];
        rays.push(make_ray("s4", s4, tgt, 10 + k as i64, t, 1e-6, 1e-4));
    }

    let win = make_window(rays, t);
    let cand_mod = DirectEpipolarCandidateModule::new(default_search(), 2);
    let cands = cand_mod.generate(&win, &[]);
    let assoc = EpipolarHungarianAssociationModule::with_defaults(default_assoc_policy()).unwrap();
    let batch = assoc.associate(&win, &cands, &[]).unwrap();
    assert!(!batch.selected_groups.is_empty());
    for grp in &batch.selected_groups {
        assert!(!grp.supporting_station_ids.contains(&"s4".to_string()));
        assert!(grp.supporting_station_ids.len() >= 3);
    }

    // Direct clique extraction test
    let mut adj = vec![BTreeSet::new(); 4];
    let mut pair_dist = HashMap::new();
    for (u, v, d) in [(0, 1, 0.1), (0, 2, 0.12), (1, 2, 0.15), (1, 3, 0.2)] {
        adj[u].insert(v);
        adj[v].insert(u);
        pair_dist.insert((u, v), d);
    }
    let sids = vec![
        "s1".to_string(),
        "s2".to_string(),
        "s3".to_string(),
        "s4".to_string(),
    ];
    let cliques = extract_consistent_cliques_fast(&adj, &pair_dist, &sids, 3);
    assert_eq!(cliques, vec![vec![0, 1, 2]]);
}

#[test]
fn geometry_gls_and_huber_irls_downweight_outlier() {
    let target = [2.0, 1.0, 5.0];
    let s1 = [-10.0, -10.0, 0.0];
    let s2 = [10.0, -10.0, 0.0];
    let s3 = [0.0, 10.0, 0.0];
    let s4 = [-10.0, 10.0, 0.0];
    let t = 1_000_000;

    // 4th ray perturbed by 0.6 m laterally (outlier)
    let rays = vec![
        make_ray("s1", s1, target, 1, t, 1e-6, 1e-4),
        make_ray("s2", s2, target, 1, t, 1e-6, 1e-4),
        make_ray("s3", s3, target, 1, t, 1e-6, 1e-4),
        make_ray("s4", s4, [2.6, 1.0, 5.0], 1, t, 1e-6, 1e-4),
    ];
    let win = make_window(rays.clone(), t);
    let ids: Vec<_> = rays.iter().map(|r| r.event.event_id()).collect();
    let sids: Vec<_> = rays
        .iter()
        .map(|r| r.event.envelope.station_id.clone())
        .collect();
    let group = AssociatedRayGroup {
        hypothesis_id: "h1".to_string(),
        candidate_id: "c1".to_string(),
        window: win.key.clone(),
        reference_time_ns: t,
        support_exposure_span_ns: 0,
        supporting_ray_event_ids: ids,
        supporting_station_ids: sids,
        prior_track_id: None,
        motion_alignment_model: MotionAlignmentModel::NarrowWindowWithoutPrior,
        score: 4.0,
        score_definition: ScoreDefinition::independent_station_count_v1(),
    };
    let assoc = AssociationBatch {
        window: win.key.clone(),
        selected_groups: vec![group],
        unassigned_ray_event_ids: Vec::new(),
        status: AssociationBatchStatus::AssociationsSelected,
    };

    let gls = GeometryRefinementModule::new(
        "center".to_string(),
        "world".to_string(),
        default_geom_policy("least_squares"),
        CalibrationWeightingModule::reference_defaults(),
    )
    .unwrap();
    let gls_res = gls.refine(&win, &assoc, &[]).unwrap();
    let gls_pos = gls_res.results[0].measurement.position_enu_m.unwrap();

    let huber = GeometryRefinementModule::new(
        "center".to_string(),
        "world".to_string(),
        default_geom_policy("huber"),
        CalibrationWeightingModule::reference_defaults(),
    )
    .unwrap();
    let huber_res = huber.refine(&win, &assoc, &[]).unwrap();
    let res = &huber_res.results[0];
    assert_eq!(res.measurement.status, FusionStatus::Located);
    assert!(res.solver_converged);
    // Outlier ray (index 3) must be robustly downweighted
    assert!(res.robust_weights[3] < 0.25);
    assert!((res.robust_weights[0] - 1.0).abs() < 1e-12);
    // Huber position should be much closer to true target than unrobust GLS
    let huber_err = norm3(sub3(res.measurement.position_enu_m.unwrap(), target));
    let gls_err = norm3(sub3(gls_pos, target));
    assert!(huber_err < gls_err);
    assert!(huber_err < 0.05);

    // Parallel rays rejected
    let parallel_rays = vec![
        make_ray("s1", [0.0, 0.0, 0.0], [0.0, 0.0, 10.0], 1, t, 1e-6, 1e-4),
        make_ray("s2", [1.0, 0.0, 0.0], [1.0, 0.0, 10.0], 1, t, 1e-6, 1e-4),
    ];
    let p_win = make_window(parallel_rays.clone(), t);
    let p_group = AssociatedRayGroup {
        hypothesis_id: "h-par".to_string(),
        candidate_id: "c1".to_string(),
        window: p_win.key.clone(),
        reference_time_ns: t,
        support_exposure_span_ns: 0,
        supporting_ray_event_ids: parallel_rays.iter().map(|r| r.event.event_id()).collect(),
        supporting_station_ids: parallel_rays
            .iter()
            .map(|r| r.event.envelope.station_id.clone())
            .collect(),
        prior_track_id: None,
        motion_alignment_model: MotionAlignmentModel::NarrowWindowWithoutPrior,
        score: 2.0,
        score_definition: ScoreDefinition::independent_station_count_v1(),
    };
    let p_assoc = AssociationBatch {
        window: p_win.key.clone(),
        selected_groups: vec![p_group],
        unassigned_ray_event_ids: Vec::new(),
        status: AssociationBatchStatus::AssociationsSelected,
    };
    let p_res = gls.refine(&p_win, &p_assoc, &[]).unwrap();
    assert_eq!(
        p_res.results[0].measurement.status,
        FusionStatus::GeometryDegenerate
    );
    assert!(p_res.results[0]
        .reasons
        .contains(&GeometryReason::NearParallelRays));
}

fn make_meas(
    time_ns: i64,
    pos: Vec3,
    cov: Mat3,
    suffix: &str,
    seq: i64,
    motion: Option<MotionAlignmentEvidence>,
) -> FusionMeasurement {
    FusionMeasurement {
        center_session_id: "center".to_string(),
        measurement_id: format!("m-{time_ns}-{suffix}"),
        clock_domain_id: "clock".to_string(),
        world_frame_id: "world".to_string(),
        reference_time_ns: time_ns,
        support_exposure_span_ns: 0,
        status: FusionStatus::Located,
        position_enu_m: Some(pos),
        conditional_position_covariance_enu_m2: Some(cov),
        motion_alignment: motion,
        supporting_ray_event_ids: vec![
            ("a".to_string(), "a".to_string(), seq),
            ("b".to_string(), "b".to_string(), seq),
        ],
        supporting_station_ids: vec!["a".to_string(), "b".to_string()],
        residuals_m: vec![0.0, 0.0],
        geometry_condition: Some(2.0),
        minimum_intersection_angle_rad: Some(1.0),
        association_hypothesis_id: Some("single".to_string()),
        reason_codes: Vec::new(),
    }
}

#[test]
fn tracking_kalman_joseph_symmetry_psd_and_lifecycle() {
    let mut tracker = CenterTrackingModule::new(
        "center".to_string(),
        "clock".to_string(),
        "world".to_string(),
        default_track_policy(),
    )
    .unwrap();

    // Seed at t=0
    let e0 = tracker
        .update(
            &[make_meas(0, [1.0, 2.0, 3.0], EYE3, "0", 1, None)],
            "clock",
            0,
        )
        .unwrap();
    assert_eq!(e0.len(), 1);
    assert_eq!(e0[0].lifecycle, TrackLifecycle::Tentative);
    assert!(e0[0].velocity_enu_mps.is_none());
    assert!(tracker.predict("clock", SECOND).unwrap().is_empty());

    // Confirm at t=1s
    let e1 = tracker
        .update(
            &[make_meas(SECOND, [2.0, 2.0, 3.0], EYE3, "1", 2, None)],
            "clock",
            SECOND,
        )
        .unwrap();
    assert_eq!(e1.len(), 1);
    assert_eq!(e1[0].lifecycle, TrackLifecycle::Confirmed);
    assert_eq!(e1[0].velocity_enu_mps, Some([1.0, 0.0, 0.0]));

    // Kalman update at t=2s matches exact fusion_tracking.py output with 25.0 m^2 variance floor:
    // prior_pos_var = 25.0, prior_cov_pv = 3.5, R = 1.0 => S = 26.0, innov = 0.5
    // pos_x = 3.0 + (25/26)*0.5 = 90.5/26, vel_x = 1.0 + (3.5/26)*0.5 = 27.75/26
    let e2 = tracker
        .update(
            &[make_meas(2 * SECOND, [3.5, 2.0, 3.0], EYE3, "2", 3, None)],
            "clock",
            2 * SECOND,
        )
        .unwrap();
    let pos2 = e2[0].position_enu_m.unwrap();
    let vel2 = e2[0].velocity_enu_mps.unwrap();
    assert!((pos2[0] - (90.5 / 26.0)).abs() < 1e-12);
    assert!((vel2[0] - (27.75 / 26.0)).abs() < 1e-12);
    let cov2 = e2[0].conditional_state_covariance.unwrap();
    for (i, row_i) in cov2.iter().enumerate() {
        for (j, &c_ij) in row_i.iter().enumerate() {
            assert!((c_ij - cov2[j][i]).abs() < 1e-12);
        }
    }
    for (i, row) in cov2.iter().enumerate().take(3) {
        assert!(row[i] >= 25.0);
    }
    let (eigs, _) = eigh_sym_6x6(&cov2);
    assert!(eigs[0] >= -1e-12);

    // Coasting at t=3s (gap = 1s >= coast_after_ns)
    let coast = tracker
        .advance(&EventClockReading {
            clock_domain_id: "clock".to_string(),
            event_time_ns: 3 * SECOND,
            mapping_uncertainty_ns: 0,
        })
        .unwrap();
    assert_eq!(coast.len(), 1);
    assert_eq!(coast[0].lifecycle, TrackLifecycle::Coasting);

    // Recovery at t=4s
    let rec = tracker
        .update(
            &[make_meas(4 * SECOND, [5.98, 2.0, 3.0], ZERO3, "4", 4, None)],
            "clock",
            4 * SECOND,
        )
        .unwrap();
    assert_eq!(rec[0].lifecycle, TrackLifecycle::Confirmed);
    assert!(rec[0].reason_codes.contains(&"track_recovered".to_string()));

    // Deletion at t=7s (gap = 3s >= delete_after_ns)
    let del = tracker
        .advance(&EventClockReading {
            clock_domain_id: "clock".to_string(),
            event_time_ns: 7 * SECOND,
            mapping_uncertainty_ns: 0,
        })
        .unwrap();
    assert_eq!(del.len(), 1);
    assert_eq!(del[0].lifecycle, TrackLifecycle::Deleted);
    assert!(tracker.predict("clock", 8 * SECOND).unwrap().is_empty());
}

#[test]
fn tracking_motion_aligned_observation_and_crossing_tie() {
    let mut tracker = CenterTrackingModule::new(
        "center".to_string(),
        "clock".to_string(),
        "world".to_string(),
        default_track_policy(),
    )
    .unwrap();
    tracker
        .update(
            &[make_meas(0, [1.0, 2.0, 3.0], EYE3, "0", 1, None)],
            "clock",
            0,
        )
        .unwrap();
    tracker
        .update(
            &[make_meas(SECOND, [2.0, 2.0, 3.0], EYE3, "1", 2, None)],
            "clock",
            SECOND,
        )
        .unwrap();
    let pred = tracker.predict("clock", 2 * SECOND).unwrap()[0].clone();
    let projection = [[0.25, 0.0, 0.0], [0.0, -0.1, 0.0], [0.0, 0.0, 0.05]];
    let prior = pred.conditional_state_covariance_enu.unwrap();
    // Construct total = I_3 + B P_vv B^T
    let mut total = EYE3;
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for a in 0..3 {
                for b in 0..3 {
                    s += projection[i][a] * prior[a + 3][b + 3] * projection[j][b];
                }
            }
            total[i][j] += s;
        }
    }
    let evidence = MotionAlignmentEvidence {
        prior_track_id: pred.track_id.clone(),
        velocity_enu_mps: [3.0, 0.0, 0.0],
        velocity_projection_s: projection,
        independent_position_covariance_enu_m2: EYE3,
    };
    let pos = [
        pred.position_enu_m[0] + 0.25 * pred.velocity_enu_mps[0] + 0.25 - 0.25 * 3.0,
        pred.position_enu_m[1] - 0.1 * pred.velocity_enu_mps[1] - 0.1,
        pred.position_enu_m[2] + 0.05 * pred.velocity_enu_mps[2] + 0.2,
    ];
    let ev = tracker
        .update(
            &[make_meas(2 * SECOND, pos, total, "2", 3, Some(evidence))],
            "clock",
            2 * SECOND,
        )
        .unwrap();
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].track_id, pred.track_id);

    // Crossing tie test
    let mut t2 = CenterTrackingModule::new(
        "center".to_string(),
        "clock".to_string(),
        "world".to_string(),
        default_track_policy(),
    )
    .unwrap();
    t2.update(
        &[
            make_meas(0, [-2.0, 0.0, 0.0], ZERO3, "a", 1, None),
            make_meas(0, [2.0, 0.0, 0.0], ZERO3, "b", 2, None),
        ],
        "clock",
        0,
    )
    .unwrap();
    t2.update(
        &[
            make_meas(SECOND, [-1.0, 0.0, 0.0], ZERO3, "a", 3, None),
            make_meas(SECOND, [1.0, 0.0, 0.0], ZERO3, "b", 4, None),
        ],
        "clock",
        SECOND,
    )
    .unwrap();
    let tied = t2
        .update(
            &[
                make_meas(2 * SECOND, [0.0, 0.0, 0.0], ZERO3, "a", 5, None),
                make_meas(2 * SECOND, [0.0, 0.0, 0.0], ZERO3, "b", 6, None),
            ],
            "clock",
            2 * SECOND,
        )
        .unwrap();
    assert_eq!(tied.len(), 2);
    assert!(tied.iter().all(|e| e
        .reason_codes
        .contains(&"measurement_assignment_ambiguous".to_string())));
    assert!(tied.iter().all(|e| e.source_measurement_refs.is_empty()));
}

#[test]
fn hot_path_and_parity_json_end_to_end() {
    let s1 = [-10.0, -10.0, 0.0];
    let s2 = [10.0, -10.0, 0.0];
    let s3 = [0.0, 10.0, 0.0];
    let w1 = make_window(
        vec![
            make_ray("s1", s1, [0.0, 0.0, 5.0], 1, 0, 1e-6, 1e-4),
            make_ray("s2", s2, [0.0, 0.0, 5.0], 1, 0, 1e-6, 1e-4),
            make_ray("s3", s3, [0.0, 0.0, 5.0], 1, 0, 1e-6, 1e-4),
        ],
        0,
    );
    let w2 = make_window(
        vec![
            make_ray("s1", s1, [1.0, 0.0, 5.0], 2, 500_000_000, 1e-6, 1e-4),
            make_ray("s2", s2, [1.0, 0.0, 5.0], 2, 500_000_000, 1e-6, 1e-4),
            make_ray("s3", s3, [1.0, 0.0, 5.0], 2, 500_000_000, 1e-6, 1e-4),
        ],
        500_000_000,
    );
    // 2-station continuation at t=1.0s
    let w3 = make_window(
        vec![
            make_ray("s1", s1, [2.0, 0.0, 5.0], 3, SECOND, 1e-6, 1e-4),
            make_ray("s2", s2, [2.0, 0.0, 5.0], 3, SECOND, 1e-6, 1e-4),
        ],
        SECOND,
    );

    let input = ParityInput {
        center_session_id: "center".to_string(),
        clock_domain_id: "clock".to_string(),
        world_frame_id: "world".to_string(),
        search: default_search(),
        association_policy: default_assoc_policy(),
        epipolar_params: EpipolarParams::default(),
        geometry_policy: default_geom_policy("huber"),
        tracking_policy: default_track_policy(),
        calibration_usage_rules: Vec::new(),
        windows: vec![w1.clone(), w2.clone(), w3.clone()],
    };
    let json_in = serde_json::to_string(&input).unwrap();
    let json_out = run_parity_json(&json_in).unwrap();
    let parsed: ParityOutput = serde_json::from_str(&json_out).unwrap();
    assert_eq!(parsed.frames.len(), 3);
    assert_eq!(
        parsed.frames[0].track_events[0].lifecycle,
        TrackLifecycle::Tentative
    );
    assert_eq!(
        parsed.frames[1].track_events[0].lifecycle,
        TrackLifecycle::Confirmed
    );
    assert_eq!(
        parsed.frames[2].track_events[0].lifecycle,
        TrackLifecycle::Confirmed
    );
    let vel3 = parsed.frames[2].track_events[0].velocity_enu_mps.unwrap();
    assert!((vel3[0] - 2.0).abs() < 1e-9);

    // Direct CenterHotPath API check matches run_parity_json
    let mut hot = CenterHotPath::new(
        "center".to_string(),
        "clock".to_string(),
        "world".to_string(),
        default_search(),
        default_assoc_policy(),
        EpipolarParams::default(),
        default_geom_policy("huber"),
        default_track_policy(),
        Vec::new(),
    )
    .unwrap();
    let direct = hot.run_sequence(&[w1, w2, w3]).unwrap();
    assert_eq!(direct, parsed.frames);
}

#[test]
fn tracking_prediction_and_dot3_sanity() {
    assert!((dot3([1.0, 2.0, 3.0], [4.0, -5.0, 6.0]) - 12.0).abs() < 1e-12);
}
