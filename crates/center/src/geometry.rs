//! Residual-space feasible GLS and block Huber IRLS geometry refinement
//! (`fusion_geometry.py` & `fusion_estimation.py` parity).

use std::collections::{HashMap, HashSet};

use crate::epipolar::{reference_time_ns, validate_predictions};
use crate::error::CenterError;
use crate::math::{
    add3, covariance_factor_2x2, covariance_factor_3x3, covariance_factor_6x6, cross3, dot3, norm3,
    outer3, scale3, spectrum_2x2, sub3, svd_one_sided_jacobi, EYE3, ZERO3,
};
use crate::types::{
    AdmittedRay, AssociatedRayGroup, AssociationBatch, CalibrationAction, CalibrationSolutionRef,
    CalibrationUsage, CalibrationUsageRule, EventId, FusionMeasurement, FusionStatus,
    GeometryBatch, GeometryPolicy, GeometryReason, GeometryResult, InstallationStateRef, Mat2,
    Mat3, MotionAlignmentEvidence, MotionAlignmentModel, RayGeometryWeight,
    SealedObservationWindow, TrackPrediction, Vec3,
};

/// Scale independent precision according to calibration usage (`CalibrationWeightingModule`).
#[derive(Debug, Clone)]
pub struct CalibrationWeightingModule {
    pub rules: Vec<CalibrationUsageRule>,
}

impl CalibrationWeightingModule {
    pub fn new(rules: Vec<CalibrationUsageRule>) -> Result<Self, CenterError> {
        let mut seen = HashSet::new();
        for rule in &rules {
            if !rule.geometry_weight_scale.is_finite() || rule.geometry_weight_scale < 0.0 {
                return Err(CenterError::InvalidInput(
                    "invalid calibration weighting rules".to_string(),
                ));
            }
            let key = match rule.usage {
                CalibrationUsage::Valid => 0u8,
                CalibrationUsage::Frozen => 1u8,
                CalibrationUsage::Stale => 2u8,
            };
            seen.insert(key);
        }
        if rules.len() != 3 || seen.len() != 3 {
            return Err(CenterError::InvalidInput(
                "invalid calibration weighting rules".to_string(),
            ));
        }
        Ok(Self { rules })
    }

    /// Standard reference calibration weighting rules (`valid: 1.0, frozen: 0.25, stale: 0.1`).
    pub fn reference_defaults() -> Self {
        Self {
            rules: vec![
                CalibrationUsageRule {
                    usage: CalibrationUsage::Valid,
                    action: CalibrationAction::Accept,
                    geometry_weight_scale: 1.0,
                },
                CalibrationUsageRule {
                    usage: CalibrationUsage::Frozen,
                    action: CalibrationAction::Accept,
                    geometry_weight_scale: 0.25,
                },
                CalibrationUsageRule {
                    usage: CalibrationUsage::Stale,
                    action: CalibrationAction::Accept,
                    geometry_weight_scale: 0.1,
                },
            ],
        }
    }

    pub fn weight(&self, ray: &AdmittedRay) -> RayGeometryWeight {
        let rule = self
            .rules
            .iter()
            .find(|r| r.usage == ray.event.calibration_usage)
            .expect("all CalibrationUsage variants validated in constructor");
        let usage_str = match rule.usage {
            CalibrationUsage::Valid => "valid",
            CalibrationUsage::Frozen => "frozen",
            CalibrationUsage::Stale => "stale",
        };
        let action_str = match rule.action {
            CalibrationAction::Accept => "accept",
            CalibrationAction::Quarantine => "quarantine",
            CalibrationAction::Reject => "reject",
        };
        RayGeometryWeight {
            event_id: ray.event.event_id(),
            weight_scale: if rule.action == CalibrationAction::Accept {
                rule.geometry_weight_scale
            } else {
                0.0
            },
            reason_codes: vec![format!("calibration_{usage_str}_{action_str}")],
        }
    }
}

#[derive(Debug, Clone)]
pub struct RayFit {
    pub position: Vec3,
    pub covariance: Mat3,
    pub velocity_projection: Mat3,
    pub normalized_residuals: Vec<Option<f64>>,
    pub robust_weights: Vec<f64>,
    pub iterations: usize,
    pub converged: bool,
    pub exact_consistent: bool,
    pub condition: f64,
}

pub(crate) fn alignment_reference(rays: &[&AdmittedRay]) -> i64 {
    rays.iter()
        .map(|r| r.event.midpoint_ns())
        .min()
        .unwrap_or(0)
}

pub(crate) fn midpoint_span(rays: &[&AdmittedRay]) -> i64 {
    let mut min_t = i64::MAX;
    let mut max_t = i64::MIN;
    for r in rays {
        let t = r.event.midpoint_ns();
        min_t = min_t.min(t);
        max_t = max_t.max(t);
    }
    max_t - min_t
}

pub(crate) fn origins_at(rays: &[&AdmittedRay], reference_ns: i64, velocity: Vec3) -> Vec<Vec3> {
    rays.iter()
        .map(|r| {
            let dt = (reference_ns - r.event.midpoint_ns()) as f64 / 1e9;
            add3(r.event.ray_origin_enu_m, scale3(velocity, dt))
        })
        .collect()
}

pub(crate) fn validate_geometry_policy(policy: &GeometryPolicy) -> Result<(), CenterError> {
    if policy.maximum_unaligned_span_ns < 0 {
        return Err(CenterError::InvalidInput(
            "unaligned exposure span must be nonnegative".to_string(),
        ));
    }
    if policy.motion_alignment_model == MotionAlignmentModel::ConservativeSpeedBound {
        return Err(CenterError::Unsupported(
            "speed-bound localization is not implemented; use a narrow time gate".to_string(),
        ));
    }
    Ok(())
}

fn mat2_mul(a: &Mat2, b: &Mat2) -> Mat2 {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

fn mat2_transpose(m: &Mat2) -> Mat2 {
    [[m[0][0], m[1][0]], [m[0][1], m[1][1]]]
}

type PrecomputedCovariances = (Vec<Mat2>, Vec<Mat2>, Vec<f64>);

fn precompute_ray_covariances(
    rays: &[&AdmittedRay],
    scales: &[f64],
) -> Result<PrecomputedCovariances, CenterError> {
    let mut ang_cov = Vec::with_capacity(rays.len());
    let mut org_cov = Vec::with_capacity(rays.len());
    for ray in rays {
        let u = &ray.event.uncertainty;
        if u.model != "tangent_gaussian_v1" {
            return Err(CenterError::InvalidInput(
                "unsupported ray uncertainty model".to_string(),
            ));
        }
        let angular = covariance_factor_2x2(
            &u.independent_angular_covariance_rad2,
            "ray angular covariance",
        )?;
        let origin =
            covariance_factor_3x3(&u.independent_origin_covariance_m2, "ray origin covariance")?;
        let basis = [u.tangent_u_enu_unit, u.tangent_v_enu_unit];
        // t_origin = basis (2x3) @ origin (3x3) -> 2x3
        let mut t_origin = [[0.0_f64; 3]; 2];
        for r in 0..2 {
            for c in 0..3 {
                t_origin[r][c] = basis[r][0] * origin[0][c]
                    + basis[r][1] * origin[1][c]
                    + basis[r][2] * origin[2][c];
            }
        }
        let mut t_org_t = [[0.0_f64; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                t_org_t[i][j] = dot3(t_origin[i], t_origin[j]);
            }
        }
        ang_cov.push(mat2_mul(&angular, &mat2_transpose(&angular)));
        org_cov.push(t_org_t);
    }
    Ok((ang_cov, org_cov, scales.to_vec()))
}

/// `C_perp = depth^2 * C_angle + T C_origin T^T`, scaled by `1 / scale`.
pub fn residual_covariances(
    rays: &[&AdmittedRay],
    depths: &[f64],
    scales: &[f64],
) -> Result<Vec<Mat2>, CenterError> {
    let (ang_cov, org_cov, scale_arr) = precompute_ray_covariances(rays, scales)?;
    let mut out = Vec::with_capacity(rays.len());
    for i in 0..rays.len() {
        let d2 = depths[i] * depths[i];
        let inv_s = 1.0 / scale_arr[i];
        let mut c = [[0.0_f64; 2]; 2];
        for r in 0..2 {
            for col in 0..2 {
                c[r][col] = (d2 * ang_cov[i][r][col] + org_cov[i][r][col]) * inv_s;
            }
        }
        out.push(c);
    }
    Ok(out)
}

fn mat_mul_gen(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let m = a.len();
    if m == 0 {
        return Vec::new();
    }
    let k = a[0].len();
    let n = if b.is_empty() { 0 } else { b[0].len() };
    let mut out = vec![vec![0.0_f64; n]; m];
    for i in 0..m {
        for p in 0..k {
            let aip = a[i][p];
            if aip == 0.0 {
                continue;
            }
            for j in 0..n {
                out[i][j] += aip * b[p][j];
            }
        }
    }
    out
}

/// Map all `2N` residual coordinates to 3D position, subject to exact zero-variance constraints.
fn linear_estimator(
    design: &[[f64; 3]],
    covariances: &[Mat2],
) -> Result<(Vec<[f64; 3]>, Mat3, f64), CenterError> {
    let dimension = design.len();
    let mut soft_rows: Vec<Vec<f64>> = Vec::new();
    let mut hard_rows: Vec<Vec<f64>> = Vec::new();
    let mut roots = vec![vec![0.0_f64; dimension]; dimension];

    for (index, cov) in covariances.iter().enumerate() {
        let (values, vectors, positive) = spectrum_2x2(cov)?;
        let col0 = 2 * index;
        let col1 = col0 + 1;
        if positive[0] && positive[1] {
            let inv_s0 = 1.0 / values[0].sqrt();
            let inv_s1 = 1.0 / values[1].sqrt();
            let mut r0 = vec![0.0_f64; dimension];
            r0[col0] = vectors[0][0] * inv_s0;
            r0[col1] = vectors[1][0] * inv_s0;
            let mut r1 = vec![0.0_f64; dimension];
            r1[col0] = vectors[0][1] * inv_s1;
            r1[col1] = vectors[1][1] * inv_s1;
            soft_rows.push(r0);
            soft_rows.push(r1);
            let s0 = values[0].sqrt();
            let s1 = values[1].sqrt();
            roots[col0][col0] = vectors[0][0] * s0;
            roots[col0][col1] = vectors[0][1] * s1;
            roots[col1][col0] = vectors[1][0] * s0;
            roots[col1][col1] = vectors[1][1] * s1;
        } else {
            for k in 0..2 {
                let mut row = vec![0.0_f64; dimension];
                if positive[k] {
                    let inv_s = 1.0 / values[k].sqrt();
                    row[col0] = vectors[0][k] * inv_s;
                    row[col1] = vectors[1][k] * inv_s;
                    soft_rows.push(row);
                } else {
                    row[col0] = vectors[0][k];
                    row[col1] = vectors[1][k];
                    hard_rows.push(row);
                }
            }
            let s0 = if positive[0] { values[0].sqrt() } else { 0.0 };
            let s1 = if positive[1] { values[1].sqrt() } else { 0.0 };
            roots[col0][col0] = vectors[0][0] * s0;
            roots[col0][col1] = vectors[0][1] * s1;
            roots[col1][col0] = vectors[1][0] * s0;
            roots[col1][col1] = vectors[1][1] * s1;
        }
    }

    let design_vec: Vec<Vec<f64>> = design.iter().map(|r| r.to_vec()).collect();
    let mut rank = 0usize;
    let mut particular: Option<Vec<Vec<f64>>> = None; // 3 x dimension
    let mut null_mat: Vec<Vec<f64>> = vec![
        vec![1.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0],
        vec![0.0, 0.0, 1.0],
    ];
    let reduced: Vec<Vec<f64>>;

    if !hard_rows.is_empty() {
        let exact_design = mat_mul_gen(&hard_rows, &design_vec); // H x 3
        let svd = svd_one_sided_jacobi(&exact_design, 3);
        let max_dim = hard_rows.len().max(3) as f64;
        let tolerance = max_dim * f64::EPSILON * svd.singular[0];
        rank = svd.singular.iter().filter(|&&s| s > tolerance).count();

        // inverse = (V[:, :rank] / S[:rank]) @ U[:, :rank]^T  -> 3 x H
        let mut inverse = vec![vec![0.0_f64; hard_rows.len()]; 3];
        for (r, inv_row) in inverse.iter_mut().enumerate() {
            for (h, inv_val) in inv_row.iter_mut().enumerate() {
                let mut sum = 0.0_f64;
                for k in 0..rank {
                    sum += (svd.v[r][k] / svd.singular[k]) * svd.u_cols[k][h];
                }
                *inv_val = sum;
            }
        }
        particular = Some(mat_mul_gen(&inverse, &hard_rows)); // 3 x dimension

        let null_cols = 3 - rank;
        null_mat = vec![vec![0.0_f64; null_cols]; 3];
        for (r, null_row) in null_mat.iter_mut().enumerate() {
            for (c, null_val) in null_row.iter_mut().enumerate() {
                *null_val = svd.v[r][rank + c];
            }
        }

        if soft_rows.is_empty() || null_cols == 0 {
            reduced = vec![vec![0.0_f64; null_cols]; soft_rows.len()];
        } else {
            let wd = mat_mul_gen(&soft_rows, &design_vec);
            reduced = mat_mul_gen(&wd, &null_mat);
        }
    } else if soft_rows.is_empty() {
        reduced = Vec::new();
    } else {
        reduced = mat_mul_gen(&soft_rows, &design_vec);
    }

    let null_cols = 3 - rank;
    let mut condition = 1.0_f64;
    let estimator: Vec<Vec<f64>>; // 3 x dimension

    if null_cols > 0 {
        let rsvd = svd_one_sided_jacobi(&reduced, null_cols);
        let max_dim = soft_rows.len().max(null_cols) as f64;
        let s0 = rsvd.singular.first().copied().unwrap_or(0.0);
        let tol = max_dim * f64::EPSILON * s0;
        let reduced_rank = rsvd.singular.iter().filter(|&&s| s > tol).count();
        if reduced_rank != null_cols {
            return Err(CenterError::LinAlg(
                "insufficient independent residual information".to_string(),
            ));
        }
        let s_last = rsvd.singular[null_cols - 1];
        condition = (s0 / s_last).powi(2);

        // pinv = (V / S) @ U^T -> null_cols x soft_rows.len()
        let s_len = soft_rows.len();
        let mut pinv = vec![vec![0.0_f64; s_len]; null_cols];
        for (r, pinv_row) in pinv.iter_mut().enumerate() {
            for (c, pinv_val) in pinv_row.iter_mut().enumerate() {
                let mut sum = 0.0_f64;
                for k in 0..null_cols {
                    sum += (rsvd.v[r][k] / rsvd.singular[k]) * rsvd.u_cols[k][c];
                }
                *pinv_val = sum;
            }
        }

        if let Some(part) = particular {
            // estimator = part + null @ pinv @ whitening @ (I - design @ part)
            let dp = mat_mul_gen(&design_vec, &part);
            let mut proj = vec![vec![0.0_f64; dimension]; dimension];
            for i in 0..dimension {
                for j in 0..dimension {
                    proj[i][j] = (if i == j { 1.0 } else { 0.0 }) - dp[i][j];
                }
            }
            let null_pinv = mat_mul_gen(&null_mat, &pinv);
            let npw = mat_mul_gen(&null_pinv, &soft_rows);
            let correction = mat_mul_gen(&npw, &proj);
            let mut est = vec![vec![0.0_f64; dimension]; 3];
            for i in 0..3 {
                for j in 0..dimension {
                    est[i][j] = part[i][j] + correction[i][j];
                }
            }
            estimator = est;
        } else {
            estimator = mat_mul_gen(&pinv, &soft_rows);
        }
    } else {
        estimator = particular.expect("null_cols == 0 implies particular was computed");
    }

    // propagated = estimator @ roots (3 x dimension)
    let propagated = mat_mul_gen(&estimator, &roots);
    let mut cov = ZERO3;
    for i in 0..3 {
        for j in 0..3 {
            cov[i][j] = propagated[i]
                .iter()
                .zip(propagated[j].iter())
                .map(|(&a, &b)| a * b)
                .sum();
        }
    }

    let est_rows: Vec<[f64; 3]> = (0..dimension)
        .map(|col| [estimator[0][col], estimator[1][col], estimator[2][col]])
        .collect();
    Ok((est_rows, cov, condition))
}

fn residual_norms(
    residuals: &[[f64; 2]],
    covariances: &[Mat2],
    roundoff: f64,
) -> Result<(Vec<Option<f64>>, bool), CenterError> {
    let mut norms = Vec::with_capacity(residuals.len());
    let mut consistent = true;
    for (res, cov) in residuals.iter().zip(covariances.iter()) {
        let (values, vectors, positive) = spectrum_2x2(cov)?;
        let c0 = vectors[0][0] * res[0] + vectors[1][0] * res[1];
        let c1 = vectors[0][1] * res[0] + vectors[1][1] * res[1];
        let comps = [c0, c1];
        let mut violated = false;
        let mut norm_sq = 0.0_f64;
        for k in 0..2 {
            if !positive[k] {
                if comps[k].abs() > roundoff {
                    violated = true;
                }
            } else {
                let w = comps[k] / values[k].sqrt();
                norm_sq += w * w;
            }
        }
        if violated {
            norms.push(None);
            consistent = false;
        } else {
            norms.push(Some(norm_sq.sqrt()));
        }
    }
    Ok((norms, consistent))
}

/// Iterate depth-dependent noise and optional Huber IRLS weights (`fit_rays` parity).
pub fn fit_rays(
    rays: &[&AdmittedRay],
    policy: &GeometryPolicy,
    scales: &[f64],
    initial: Vec3,
    reference_ns: i64,
    velocity: Option<Vec3>,
) -> Result<RayFit, CenterError> {
    if policy.robust_loss_definition != "least_squares" && policy.robust_loss_definition != "huber"
    {
        return Err(CenterError::Unsupported(
            "unsupported geometry loss".to_string(),
        ));
    }

    let origins: Vec<Vec3> = match velocity {
        None => rays.iter().map(|r| r.event.ray_origin_enu_m).collect(),
        Some(vel) => origins_at(rays, reference_ns, vel),
    };
    let directions: Vec<Vec3> = rays
        .iter()
        .map(|r| {
            let d = r.event.ray_direction_enu_unit;
            let n = norm3(d);
            scale3(d, 1.0 / n)
        })
        .collect();
    let bases: Vec<[Vec3; 2]> = rays
        .iter()
        .map(|r| {
            [
                r.event.uncertainty.tangent_u_enu_unit,
                r.event.uncertainty.tangent_v_enu_unit,
            ]
        })
        .collect();

    let (ang_cov, org_cov, scale_arr) = precompute_ray_covariances(rays, scales)?;
    let n = rays.len();
    let inv_scale: Vec<f64> = scale_arr.iter().map(|&s| 1.0 / s).collect();

    // design: (2N) x 3
    let mut design: Vec<[f64; 3]> = Vec::with_capacity(2 * n);
    for b in &bases {
        design.push(b[0]);
        design.push(b[1]);
    }

    let mut anchor = [0.0_f64; 3];
    for o in &origins {
        anchor = add3(anchor, *o);
    }
    anchor = scale3(anchor, 1.0 / n as f64);

    let mut offsets: Vec<f64> = Vec::with_capacity(2 * n);
    for (b, o) in bases.iter().zip(origins.iter()) {
        let diff = sub3(*o, anchor);
        offsets.push(dot3(b[0], diff));
        offsets.push(dot3(b[1], diff));
    }

    let mut max_origin = 0.0_f64;
    for o in &origins {
        for &v in o {
            max_origin = max_origin.max(v.abs());
        }
    }
    let mut max_init = 0.0_f64;
    for &v in &initial {
        max_init = max_init.max(v.abs());
    }
    let roundoff = 256.0 * f64::EPSILON * 1.0_f64.max(max_origin).max(max_init);

    let is_huber = policy.robust_loss_definition == "huber";
    let mut position = initial;
    let mut weights = vec![1.0_f64; n];
    let mut converged = false;
    let mut iterations = 0usize;
    let mut last_estimator: Vec<[f64; 3]> = Vec::new();
    let mut last_conditional = ZERO3;
    let mut last_condition = 1.0_f64;

    for iter in 1..=policy.maximum_solver_iterations {
        iterations = iter;
        let mut covariance = Vec::with_capacity(n);
        for i in 0..n {
            let depth = dot3(directions[i], sub3(position, origins[i]));
            let d2 = depth * depth;
            let inv_s = inv_scale[i];
            covariance.push([
                [
                    (d2 * ang_cov[i][0][0] + org_cov[i][0][0]) * inv_s,
                    (d2 * ang_cov[i][0][1] + org_cov[i][0][1]) * inv_s,
                ],
                [
                    (d2 * ang_cov[i][1][0] + org_cov[i][1][0]) * inv_s,
                    (d2 * ang_cov[i][1][1] + org_cov[i][1][1]) * inv_s,
                ],
            ]);
        }

        let weighted_cov: Vec<Mat2> = if is_huber {
            let residuals: Vec<[f64; 2]> = bases
                .iter()
                .zip(origins.iter())
                .map(|(b, o)| {
                    let delta = sub3(position, *o);
                    [dot3(b[0], delta), dot3(b[1], delta)]
                })
                .collect();
            let (normalized, _) = residual_norms(&residuals, &covariance, roundoff)?;
            weights = normalized
                .iter()
                .map(|opt| match opt {
                    Some(v) if *v > 0.0 => (policy.robust_loss_scale_sigma / *v).min(1.0),
                    _ => 1.0,
                })
                .collect();
            covariance
                .iter()
                .zip(weights.iter())
                .map(|(cov, &w)| {
                    let inv_w = 1.0 / w;
                    [
                        [cov[0][0] * inv_w, cov[0][1] * inv_w],
                        [cov[1][0] * inv_w, cov[1][1] * inv_w],
                    ]
                })
                .collect()
        } else {
            covariance
        };

        let (estimator, conditional, condition) = linear_estimator(&design, &weighted_cov)?;
        let mut delta = [0.0_f64; 3];
        for (col_vec, &off) in estimator.iter().zip(offsets.iter()) {
            delta[0] += col_vec[0] * off;
            delta[1] += col_vec[1] * off;
            delta[2] += col_vec[2] * off;
        }
        let updated = add3(anchor, delta);
        if updated.iter().any(|x| !x.is_finite())
            || conditional.iter().flatten().any(|x| !x.is_finite())
        {
            return Err(CenterError::LinAlg(
                "nonfinite weighted ray solution".to_string(),
            ));
        }
        let change = norm3(sub3(updated, position));
        position = updated;
        last_estimator = estimator;
        last_conditional = conditional;
        last_condition = condition;

        if change <= policy.convergence_tolerance_m.max(roundoff) {
            converged = true;
            break;
        }
    }

    let mut final_cov = Vec::with_capacity(n);
    let mut final_res = Vec::with_capacity(n);
    for i in 0..n {
        let delta = sub3(position, origins[i]);
        let depth = dot3(directions[i], delta);
        let d2 = depth * depth;
        let inv_s = inv_scale[i];
        final_cov.push([
            [
                (d2 * ang_cov[i][0][0] + org_cov[i][0][0]) * inv_s,
                (d2 * ang_cov[i][0][1] + org_cov[i][0][1]) * inv_s,
            ],
            [
                (d2 * ang_cov[i][1][0] + org_cov[i][1][0]) * inv_s,
                (d2 * ang_cov[i][1][1] + org_cov[i][1][1]) * inv_s,
            ],
        ]);
        final_res.push([dot3(bases[i][0], delta), dot3(bases[i][1], delta)]);
    }
    let (normalized, consistent) = residual_norms(&final_res, &final_cov, roundoff)?;

    // velocity_projection = estimator @ (dt * bases).reshape(-1, 3)
    let mut projection = ZERO3;
    for (i, ray) in rays.iter().enumerate() {
        let dt = (ray.event.midpoint_ns() - reference_ns) as f64 / 1e9;
        for b_idx in 0..2 {
            let est_col = last_estimator[2 * i + b_idx];
            let basis_row = scale3(bases[i][b_idx], dt);
            for r in 0..3 {
                for c in 0..3 {
                    projection[r][c] += est_col[r] * basis_row[c];
                }
            }
        }
    }

    Ok(RayFit {
        position,
        covariance: last_conditional,
        velocity_projection: projection,
        normalized_residuals: normalized,
        robust_weights: weights,
        iterations,
        converged,
        exact_consistent: consistent,
        condition: last_condition,
    })
}

struct LineFitResult {
    position: Vec3,
    residuals: Vec<f64>,
    depths: Vec<f64>,
    rank: usize,
    singular: Vec<f64>,
}

fn line_fit(
    rays: &[&AdmittedRay],
    reference_ns: Option<i64>,
    velocity: Option<Vec3>,
) -> Result<LineFitResult, CenterError> {
    let origins: Vec<Vec3> = match velocity {
        None => rays.iter().map(|r| r.event.ray_origin_enu_m).collect(),
        Some(vel) => {
            let ref_ns = reference_ns.expect("reference_ns required when velocity is Some");
            origins_at(rays, ref_ns, vel)
        }
    };
    let n = rays.len();
    let directions: Vec<Vec3> = rays
        .iter()
        .map(|r| {
            let d = r.event.ray_direction_enu_unit;
            scale3(d, 1.0 / norm3(d))
        })
        .collect();

    let mut anchor = [0.0_f64; 3];
    for o in &origins {
        anchor = add3(anchor, *o);
    }
    anchor = scale3(anchor, 1.0 / n as f64);

    let mut design: Vec<Vec<f64>> = Vec::with_capacity(3 * n);
    let mut offsets: Vec<f64> = Vec::with_capacity(3 * n);
    let mut projectors: Vec<Mat3> = Vec::with_capacity(n);

    for (d, o) in directions.iter().zip(origins.iter()) {
        let ddt = outer3(*d, *d);
        let mut proj = ZERO3;
        for r in 0..3 {
            for c in 0..3 {
                proj[r][c] = EYE3[r][c] - ddt[r][c];
            }
        }
        let diff = sub3(*o, anchor);
        for proj_row in &proj {
            design.push(proj_row.to_vec());
            offsets.push(dot3(*proj_row, diff));
        }
        projectors.push(proj);
    }

    let svd = svd_one_sided_jacobi(&design, 3);
    let rcond = (3 * n).max(3) as f64 * f64::EPSILON;
    let tol = rcond * svd.singular[0];
    let rank = svd.singular.iter().filter(|&&s| s > tol).count();

    let mut delta = [0.0_f64; 3];
    for k in 0..rank {
        let u_dot_b: f64 = svd.u_cols[k]
            .iter()
            .zip(offsets.iter())
            .map(|(&u, &b)| u * b)
            .sum();
        let coeff = u_dot_b / svd.singular[k];
        for (r, d_val) in delta.iter_mut().enumerate() {
            *d_val += coeff * svd.v[r][k];
        }
    }
    let position = add3(anchor, delta);

    let mut residuals = Vec::with_capacity(n);
    let mut depths = Vec::with_capacity(n);
    for i in 0..n {
        let diff = sub3(position, origins[i]);
        let res_vec = [
            dot3(projectors[i][0], diff),
            dot3(projectors[i][1], diff),
            dot3(projectors[i][2], diff),
        ];
        residuals.push(norm3(res_vec));
        depths.push(dot3(directions[i], diff));
    }

    if position.iter().any(|x| !x.is_finite())
        || residuals.iter().any(|x| !x.is_finite())
        || depths.iter().any(|x| !x.is_finite())
        || svd.singular.iter().any(|x| !x.is_finite())
    {
        return Err(CenterError::LinAlg(
            "nonfinite continuous ray solution".to_string(),
        ));
    }

    Ok(LineFitResult {
        position,
        residuals,
        depths,
        rank,
        singular: svd.singular,
    })
}

/// Conditional weighted/robust localization with explicit exact constraints (`GeometryRefinementModule`).
#[derive(Debug, Clone)]
pub struct GeometryRefinementModule {
    pub center_session_id: String,
    pub world_frame_id: String,
    pub policy: GeometryPolicy,
    pub weights: CalibrationWeightingModule,
}

impl GeometryRefinementModule {
    pub fn new(
        center_session_id: String,
        world_frame_id: String,
        policy: GeometryPolicy,
        weights: CalibrationWeightingModule,
    ) -> Result<Self, CenterError> {
        validate_geometry_policy(&policy)?;
        if policy.minimum_independent_stations < 2
            || !(0.0 <= policy.minimum_intersection_angle_rad
                && policy.minimum_intersection_angle_rad <= std::f64::consts::FRAC_PI_2)
            || !policy.maximum_condition_number.is_finite()
            || policy.maximum_condition_number < 1.0
            || !policy.maximum_residual_m.is_finite()
            || policy.maximum_residual_m < 0.0
            || !policy.robust_loss_scale_sigma.is_finite()
            || policy.robust_loss_scale_sigma <= 0.0
            || policy.maximum_solver_iterations == 0
            || !policy.convergence_tolerance_m.is_finite()
            || policy.convergence_tolerance_m <= 0.0
        {
            return Err(CenterError::InvalidInput(
                "invalid geometry policy".to_string(),
            ));
        }
        Ok(Self {
            center_session_id,
            world_frame_id,
            policy,
            weights,
        })
    }

    pub fn refine(
        &self,
        window: &SealedObservationWindow,
        association: &AssociationBatch,
        predictions: &[TrackPrediction],
    ) -> Result<GeometryBatch, CenterError> {
        if self.policy.robust_loss_definition != "least_squares"
            && self.policy.robust_loss_definition != "huber"
        {
            return Err(CenterError::Unsupported(
                "unsupported geometry loss".to_string(),
            ));
        }
        if association.window != window.key {
            return Err(CenterError::InvalidInput(
                "association and observation windows differ".to_string(),
            ));
        }
        if window.key.center_session_id != self.center_session_id
            || window
                .rays
                .iter()
                .any(|r| r.event.world_frame_id != self.world_frame_id)
        {
            return Err(CenterError::InvalidInput(
                "geometry session or world frame differs from the window".to_string(),
            ));
        }
        validate_predictions(window, &self.world_frame_id, predictions)?;

        let mut rays_map: HashMap<EventId, &AdmittedRay> =
            HashMap::with_capacity(window.rays.len());
        for ray in &window.rays {
            rays_map.insert(ray.event.event_id(), ray);
        }
        for group in &association.selected_groups {
            for eid in &group.supporting_ray_event_ids {
                if !rays_map.contains_key(eid) {
                    return Err(CenterError::InvalidInput(
                        "association references a ray outside the sealed window".to_string(),
                    ));
                }
            }
        }

        let mut results = Vec::with_capacity(association.selected_groups.len());
        for group in &association.selected_groups {
            results.push(self.refine_group(window, group, &rays_map, predictions)?);
        }
        Ok(GeometryBatch {
            window: window.key.clone(),
            results,
        })
    }

    fn refine_group(
        &self,
        window: &SealedObservationWindow,
        group: &AssociatedRayGroup,
        available: &HashMap<EventId, &AdmittedRay>,
        predictions: &[TrackPrediction],
    ) -> Result<GeometryResult, CenterError> {
        let chosen: Vec<&AdmittedRay> = group
            .supporting_ray_event_ids
            .iter()
            .map(|eid| available[eid])
            .collect();
        let stations: Vec<String> = chosen
            .iter()
            .map(|r| r.event.envelope.station_id.clone())
            .collect();
        let unique_stations: HashSet<&str> = stations.iter().map(String::as_str).collect();
        let ray_weights: Vec<RayGeometryWeight> =
            chosen.iter().map(|r| self.weights.weight(r)).collect();

        let prior: Option<&TrackPrediction> =
            if group.motion_alignment_model == MotionAlignmentModel::TrackPrediction {
                group
                    .prior_track_id
                    .as_deref()
                    .and_then(|tid| predictions.iter().find(|p| p.track_id == tid))
            } else {
                None
            };

        let unaligned =
            group.motion_alignment_model == MotionAlignmentModel::NarrowWindowWithoutPrior;
        let alignment_valid = if unaligned {
            !chosen.is_empty()
                && group.reference_time_ns == reference_time_ns(&chosen)
                && midpoint_span(&chosen) <= self.policy.maximum_unaligned_span_ns
        } else {
            self.policy.motion_alignment_model == MotionAlignmentModel::TrackPrediction
                && prior.is_some_and(|p| {
                    p.reference_time_ns == group.reference_time_ns
                        && p.valid_until_ns > group.reference_time_ns
                        && p.conditional_state_covariance_enu.is_some()
                })
                && !chosen.is_empty()
                && group.reference_time_ns == alignment_reference(&chosen)
        };

        let mut reasons: Vec<GeometryReason> = Vec::new();
        let mut status = FusionStatus::RejectedInput;
        let mut position: Option<Vec3> = None;
        let mut residuals: Vec<f64> = Vec::new();
        let mut condition: Option<f64> = None;
        let mut minimum_angle: Option<f64> = None;
        let mut motion: Option<MotionAlignmentEvidence> = None;
        let mut covariance: Option<Mat3> = None;
        let mut fit: Option<RayFit> = None;

        if group.window != window.key
            || unique_stations.len() != stations.len()
            || stations != group.supporting_station_ids
        {
            reasons.push(GeometryReason::InvalidSupportGroup);
        } else if stations.len() < self.policy.minimum_independent_stations {
            reasons.push(GeometryReason::InsufficientStations);
            status = FusionStatus::InsufficientStations;
        } else if ray_weights.iter().any(|w| w.weight_scale <= 0.0) {
            reasons.push(GeometryReason::CalibrationPolicyExcluded);
        } else if chosen
            .iter()
            .any(|r| r.event.uncertainty.model != "tangent_gaussian_v1")
        {
            reasons.push(GeometryReason::UnsupportedUncertaintyModel);
        } else if !alignment_valid {
            reasons.push(GeometryReason::ReferenceTimeAlignmentUnavailable);
        } else {
            let raw_dirs: Vec<Vec3> = chosen
                .iter()
                .map(|r| r.event.ray_direction_enu_unit)
                .collect();
            let mut angles = Vec::new();
            for i in 0..raw_dirs.len() {
                for j in (i + 1)..raw_dirs.len() {
                    let c = norm3(cross3(raw_dirs[i], raw_dirs[j]));
                    let d = dot3(raw_dirs[i], raw_dirs[j]).abs();
                    angles.push(c.atan2(d));
                }
            }
            let min_ang = angles.iter().copied().fold(f64::INFINITY, f64::min);
            let max_ang = angles.iter().copied().fold(0.0_f64, f64::max);
            minimum_angle = Some(min_ang);

            let prior_vel = prior.map(|p| p.velocity_enu_mps);
            match line_fit(&chosen, Some(group.reference_time_ns), prior_vel) {
                Err(_) => {
                    reasons.push(GeometryReason::SolverFailure);
                }
                Ok(lf) => {
                    let mut fitted = lf.position;
                    let mut errors = lf.residuals;
                    let mut depths = lf.depths;
                    let rank = lf.rank;
                    let singular = lf.singular;

                    if rank == 3 {
                        let scales: Vec<f64> = ray_weights.iter().map(|w| w.weight_scale).collect();
                        match fit_rays(
                            &chosen,
                            &self.policy,
                            &scales,
                            fitted,
                            group.reference_time_ns,
                            prior_vel,
                        ) {
                            Err(_) => {
                                reasons.push(GeometryReason::SolverFailure);
                            }
                            Ok(rf) => {
                                fitted = rf.position;
                                let origins: Vec<Vec3> = match prior_vel {
                                    None => {
                                        chosen.iter().map(|r| r.event.ray_origin_enu_m).collect()
                                    }
                                    Some(vel) => origins_at(&chosen, group.reference_time_ns, vel),
                                };
                                for (i, o) in origins.iter().enumerate() {
                                    let vec_i = sub3(fitted, *o);
                                    let unit = scale3(raw_dirs[i], 1.0 / norm3(raw_dirs[i]));
                                    let d_i = dot3(unit, vec_i);
                                    depths[i] = d_i;
                                    errors[i] = norm3(sub3(vec_i, scale3(unit, d_i)));
                                }
                                fit = Some(rf);
                            }
                        }
                    }

                    if !reasons.contains(&GeometryReason::SolverFailure) {
                        residuals = errors.clone();
                        if rank == 3 {
                            let lf_cond = (singular[0] / singular[singular.len() - 1]).powi(2);
                            let cond_val = lf_cond.max(fit.as_ref().map_or(1.0, |rf| rf.condition));
                            if cond_val.is_finite() {
                                condition = Some(cond_val);
                            }
                        }
                        if rank < 3 || max_ang < self.policy.minimum_intersection_angle_rad {
                            reasons.push(GeometryReason::NearParallelRays);
                        }
                        if condition.is_none_or(|c| c > self.policy.maximum_condition_number) {
                            reasons.push(GeometryReason::PoorCondition);
                        }
                        let max_err = errors.iter().copied().fold(0.0_f64, f64::max);
                        if max_err > self.policy.maximum_residual_m {
                            reasons.push(GeometryReason::ExcessiveResidual);
                        }
                        if depths.iter().any(|&d| d < 0.0) {
                            reasons.push(GeometryReason::NonforwardSolution);
                        }
                        if let Some(rf) = &fit {
                            if !rf.exact_consistent {
                                reasons.push(GeometryReason::InconsistentExactConstraints);
                            }
                            if !rf.converged {
                                reasons.push(GeometryReason::SolverNotConverged);
                            }
                        }

                        if !reasons.is_empty() {
                            status = FusionStatus::GeometryDegenerate;
                        } else {
                            let rf = fit.as_ref().expect("rank == 3 implies fit succeeded");
                            status = FusionStatus::Located;
                            position = Some(fitted);
                            let mut cov = rf.covariance;
                            if let Some(p) = prior {
                                let p_cov = p
                                    .conditional_state_covariance_enu
                                    .expect("alignment_valid verified prediction covariance");
                                let full_root =
                                    covariance_factor_6x6(&p_cov, "prediction covariance")?;
                                // velocity_root = full_root[3..6, :] (3x6)
                                // projected = rf.velocity_projection (3x3) @ velocity_root (3x6) -> 3x6
                                let proj = &rf.velocity_projection;
                                let mut projected = [[0.0_f64; 6]; 3];
                                for r in 0..3 {
                                    for c in 0..6 {
                                        projected[r][c] = proj[r][0] * full_root[3][c]
                                            + proj[r][1] * full_root[4][c]
                                            + proj[r][2] * full_root[5][c];
                                    }
                                }
                                for i in 0..3 {
                                    for j in 0..3 {
                                        cov[i][j] += projected[i]
                                            .iter()
                                            .zip(projected[j].iter())
                                            .map(|(&a, &b)| a * b)
                                            .sum::<f64>();
                                    }
                                }
                                motion = Some(MotionAlignmentEvidence {
                                    prior_track_id: p.track_id.clone(),
                                    velocity_enu_mps: p.velocity_enu_mps,
                                    velocity_projection_s: rf.velocity_projection,
                                    independent_position_covariance_enu_m2: rf.covariance,
                                });
                            }
                            covariance = Some(cov);
                        }
                    }
                }
            }
        }

        let mut shared_inst: Vec<InstallationStateRef> = Vec::new();
        for r in &chosen {
            let sr = &r.event.uncertainty.shared_installation_state_ref;
            if !shared_inst.contains(sr) {
                shared_inst.push(sr.clone());
            }
        }
        let mut shared_cal: Vec<CalibrationSolutionRef> = Vec::new();
        for r in &chosen {
            let cr = &r.event.uncertainty.shared_calibration_solution_ref;
            if !shared_cal.contains(cr) {
                shared_cal.push(cr.clone());
            }
        }

        let measurement = FusionMeasurement {
            center_session_id: self.center_session_id.clone(),
            measurement_id: format!(
                "measurement/{}/{}",
                window.key.start_ns, group.hypothesis_id
            ),
            clock_domain_id: window.key.capture_clock_domain_id.clone(),
            world_frame_id: self.world_frame_id.clone(),
            reference_time_ns: group.reference_time_ns,
            support_exposure_span_ns: group.support_exposure_span_ns,
            status,
            position_enu_m: position,
            conditional_position_covariance_enu_m2: covariance,
            motion_alignment: motion,
            supporting_ray_event_ids: group.supporting_ray_event_ids.clone(),
            supporting_station_ids: stations,
            residuals_m: residuals,
            geometry_condition: condition,
            minimum_intersection_angle_rad: minimum_angle,
            association_hypothesis_id: Some(group.hypothesis_id.clone()),
            reason_codes: reasons.iter().map(|r| r.as_str().to_string()).collect(),
        };

        Ok(GeometryResult {
            window: window.key.clone(),
            hypothesis_id: group.hypothesis_id.clone(),
            measurement,
            reasons,
            motion_alignment_model: group.motion_alignment_model,
            shared_installation_state_refs: shared_inst,
            shared_calibration_solution_refs: shared_cal,
            ray_weights,
            normalized_residuals: fit
                .as_ref()
                .map_or_else(Vec::new, |rf| rf.normalized_residuals.clone()),
            robust_weights: fit
                .as_ref()
                .map_or_else(Vec::new, |rf| rf.robust_weights.clone()),
            solver_iterations: fit.as_ref().map_or(0, |rf| rf.iterations),
            solver_converged: fit.as_ref().is_some_and(|rf| rf.converged),
        })
    }
}
