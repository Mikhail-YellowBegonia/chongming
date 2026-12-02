//! Online contract types and policies mirroring `chongming.contracts.{model,fusion}`.

use serde::{Deserialize, Serialize};

pub type Vec3 = [f64; 3];
pub type Mat2 = [[f64; 2]; 2];
pub type Mat3 = [[f64; 3]; 3];
pub type Mat6 = [[f64; 6]; 6];

/// `(station_id, station_session_id, sequence_no)`
pub type EventId = (String, String, i64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoreKind {
    Ranking,
    CalibratedProbability,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreDefinition {
    pub definition_id: String,
    pub kind: ScoreKind,
    #[serde(default)]
    pub minimum: Option<f64>,
    #[serde(default)]
    pub maximum: Option<f64>,
    #[serde(default)]
    pub cross_station_comparison_group: Option<String>,
}

impl ScoreDefinition {
    /// Standard station count ranking definition (`_STATION_SCORE`).
    pub fn independent_station_count_v1() -> Self {
        Self {
            definition_id: "independent_station_count_v1".to_string(),
            kind: ScoreKind::Ranking,
            minimum: Some(0.0),
            maximum: None,
            cross_station_comparison_group: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationUsage {
    Valid,
    Frozen,
    Stale,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CalibrationAction {
    Accept,
    Quarantine,
    Reject,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationUsageRule {
    pub usage: CalibrationUsage,
    pub action: CalibrationAction,
    pub geometry_weight_scale: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CaptureTime {
    pub clock_domain_id: String,
    pub exposure_start_ns: i64,
    pub exposure_end_ns: i64,
    #[serde(default)]
    pub clock_uncertainty_ns: i64,
    #[serde(default = "default_rolling_shutter")]
    pub rolling_shutter_model: String,
}

fn default_rolling_shutter() -> String {
    "none".to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EventEnvelope {
    #[serde(default = "default_schema_version")]
    pub schema_version: String,
    #[serde(default = "default_event_type")]
    pub event_type: String,
    pub station_id: String,
    pub station_session_id: String,
    pub sequence_no: i64,
    #[serde(default)]
    pub station_config_digest: String,
}

fn default_schema_version() -> String {
    "event-v1".to_string()
}

fn default_event_type() -> String {
    "ray".to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InstallationStateRef {
    pub station_id: String,
    #[serde(default)]
    pub config_digest: String,
    #[serde(default)]
    pub state_version: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CalibrationSolutionRef {
    pub station_id: String,
    pub station_session_id: String,
    pub solution_id: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RayUncertainty {
    pub model: String,
    pub tangent_u_enu_unit: Vec3,
    pub tangent_v_enu_unit: Vec3,
    pub independent_angular_covariance_rad2: Mat2,
    pub independent_origin_covariance_m2: Mat3,
    pub shared_installation_state_ref: InstallationStateRef,
    pub shared_calibration_solution_ref: CalibrationSolutionRef,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RayEvent {
    pub envelope: EventEnvelope,
    #[serde(default)]
    pub frame_id: String,
    #[serde(default)]
    pub local_track_id: Option<String>,
    pub capture_time: CaptureTime,
    pub world_frame_id: String,
    pub calibration_solution_ref: CalibrationSolutionRef,
    pub calibration_usage: CalibrationUsage,
    pub ray_origin_enu_m: Vec3,
    pub ray_direction_enu_unit: Vec3,
    pub uncertainty: RayUncertainty,
    #[serde(default)]
    pub detection_score: f64,
    #[serde(default)]
    pub track_quality: Option<f64>,
    #[serde(default)]
    pub quality_flags: Vec<String>,
}

impl RayEvent {
    /// Return canonical `(station_id, station_session_id, sequence_no)` tuple.
    pub fn event_id(&self) -> EventId {
        (
            self.envelope.station_id.clone(),
            self.envelope.station_session_id.clone(),
            self.envelope.sequence_no,
        )
    }

    /// Integer midpoint `(exposure_start_ns + exposure_end_ns).div_euclid(2)` matching Python `// 2`.
    pub fn midpoint_ns(&self) -> i64 {
        (self.capture_time.exposure_start_ns + self.capture_time.exposure_end_ns).div_euclid(2)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdmittedRay {
    pub event: RayEvent,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WindowKey {
    pub center_session_id: String,
    pub capture_clock_domain_id: String,
    pub start_ns: i64,
    pub end_ns: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SealedObservationWindow {
    pub key: WindowKey,
    pub reference_time_ns: i64,
    pub support_exposure_span_ns: i64,
    pub rays: Vec<AdmittedRay>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VoxelSearchSpec {
    pub world_frame_id: String,
    pub min_enu_m: Vec3,
    pub max_enu_m: Vec3,
    pub step_enu_m: Vec3,
    #[serde(default)]
    pub forward_range_m: Option<[f64; 2]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateMethod {
    CoarseVoxel,
    DirectGeometry,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateBatchStatus {
    CandidatesProposed,
    InsufficientStations,
    NoCandidateInVolume,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateBatch {
    pub window: WindowKey,
    pub method: CandidateMethod,
    pub search: VoxelSearchSpec,
    pub status: CandidateBatchStatus,
    pub examined_ray_event_ids: Vec<EventId>,
    pub unguided_search_performed: bool,
    pub reason_codes: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotionAlignmentModel {
    TrackPrediction,
    ConservativeSpeedBound,
    NarrowWindowWithoutPrior,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssociationPolicy {
    pub minimum_independent_stations: usize,
    pub temporal_gate_ns: i64,
    pub spatial_gate_m: f64,
    pub ambiguity_score_margin: f64,
    pub prediction_spatial_gate_m: f64,
    pub maximum_hypotheses: usize,
    pub maximum_search_nodes: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeometryPolicy {
    pub minimum_independent_stations: usize,
    pub minimum_intersection_angle_rad: f64,
    pub maximum_condition_number: f64,
    pub maximum_residual_m: f64,
    pub robust_loss_definition: String,
    pub robust_loss_scale_sigma: f64,
    pub maximum_solver_iterations: usize,
    pub convergence_tolerance_m: f64,
    pub motion_alignment_model: MotionAlignmentModel,
    #[serde(default)]
    pub conservative_speed_bound_mps: Option<f64>,
    pub maximum_unaligned_span_ns: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackingPolicy {
    pub confirmation_measurement_count: usize,
    pub confirmation_max_gap_ns: i64,
    pub coast_after_ns: i64,
    pub delete_after_ns: i64,
    pub association_gate_mahalanobis_squared: f64,
    pub initialization_spatial_gate_m: f64,
    pub association_ambiguity_margin: f64,
    pub maximum_assignment_search_nodes: usize,
    pub process_acceleration_covariance_enu_m2ps4: Mat3,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackPrediction {
    pub center_session_id: String,
    pub track_id: String,
    pub clock_domain_id: String,
    pub world_frame_id: String,
    pub reference_time_ns: i64,
    pub valid_until_ns: i64,
    pub position_enu_m: Vec3,
    pub velocity_enu_mps: Vec3,
    #[serde(default)]
    pub conditional_state_covariance_enu: Option<Mat6>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssociatedRayGroup {
    pub hypothesis_id: String,
    pub candidate_id: String,
    pub window: WindowKey,
    pub reference_time_ns: i64,
    pub support_exposure_span_ns: i64,
    pub supporting_ray_event_ids: Vec<EventId>,
    pub supporting_station_ids: Vec<String>,
    pub prior_track_id: Option<String>,
    pub motion_alignment_model: MotionAlignmentModel,
    pub score: f64,
    pub score_definition: ScoreDefinition,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssociationBatchStatus {
    AssociationsSelected,
    PartiallyAssociated,
    NoValidAssociation,
    AssociationAmbiguous,
    InsufficientStations,
    NoCandidateInVolume,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssociationBatch {
    pub window: WindowKey,
    pub selected_groups: Vec<AssociatedRayGroup>,
    pub unassigned_ray_event_ids: Vec<EventId>,
    pub status: AssociationBatchStatus,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FusionStatus {
    Located,
    GeometryDegenerate,
    AssociationAmbiguous,
    InsufficientStations,
    NoCandidateInVolume,
    RejectedInput,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GeometryReason {
    InsufficientStations,
    NearParallelRays,
    PoorCondition,
    ExcessiveResidual,
    ReferenceTimeAlignmentUnavailable,
    SolverFailure,
    NonforwardSolution,
    InvalidSupportGroup,
    UnsupportedUncertaintyModel,
    CalibrationPolicyExcluded,
    InconsistentExactConstraints,
    SolverNotConverged,
}

impl GeometryReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InsufficientStations => "insufficient_stations",
            Self::NearParallelRays => "near_parallel_rays",
            Self::PoorCondition => "poor_condition",
            Self::ExcessiveResidual => "excessive_residual",
            Self::ReferenceTimeAlignmentUnavailable => "reference_time_alignment_unavailable",
            Self::SolverFailure => "solver_failure",
            Self::NonforwardSolution => "nonforward_solution",
            Self::InvalidSupportGroup => "invalid_support_group",
            Self::UnsupportedUncertaintyModel => "unsupported_uncertainty_model",
            Self::CalibrationPolicyExcluded => "calibration_policy_excluded",
            Self::InconsistentExactConstraints => "inconsistent_exact_constraints",
            Self::SolverNotConverged => "solver_not_converged",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MotionAlignmentEvidence {
    pub prior_track_id: String,
    pub velocity_enu_mps: Vec3,
    pub velocity_projection_s: Mat3,
    pub independent_position_covariance_enu_m2: Mat3,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FusionMeasurement {
    pub center_session_id: String,
    pub measurement_id: String,
    pub clock_domain_id: String,
    pub world_frame_id: String,
    pub reference_time_ns: i64,
    pub support_exposure_span_ns: i64,
    pub status: FusionStatus,
    pub position_enu_m: Option<Vec3>,
    pub conditional_position_covariance_enu_m2: Option<Mat3>,
    pub motion_alignment: Option<MotionAlignmentEvidence>,
    pub supporting_ray_event_ids: Vec<EventId>,
    pub supporting_station_ids: Vec<String>,
    pub residuals_m: Vec<f64>,
    pub geometry_condition: Option<f64>,
    pub minimum_intersection_angle_rad: Option<f64>,
    pub association_hypothesis_id: Option<String>,
    pub reason_codes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RayGeometryWeight {
    pub event_id: EventId,
    pub weight_scale: f64,
    pub reason_codes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeometryResult {
    pub window: WindowKey,
    pub hypothesis_id: String,
    pub measurement: FusionMeasurement,
    pub reasons: Vec<GeometryReason>,
    pub motion_alignment_model: MotionAlignmentModel,
    pub shared_installation_state_refs: Vec<InstallationStateRef>,
    pub shared_calibration_solution_refs: Vec<CalibrationSolutionRef>,
    pub ray_weights: Vec<RayGeometryWeight>,
    pub normalized_residuals: Vec<Option<f64>>,
    pub robust_weights: Vec<f64>,
    pub solver_iterations: usize,
    pub solver_converged: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeometryBatch {
    pub window: WindowKey,
    pub results: Vec<GeometryResult>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrackLifecycle {
    Tentative,
    Confirmed,
    Coasting,
    Deleted,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MeasurementRef {
    pub center_session_id: String,
    pub measurement_id: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackEvent {
    pub center_session_id: String,
    pub track_id: String,
    pub clock_domain_id: String,
    pub world_frame_id: String,
    pub event_time_ns: i64,
    pub lifecycle: TrackLifecycle,
    pub position_enu_m: Option<Vec3>,
    pub velocity_enu_mps: Option<Vec3>,
    pub conditional_state_covariance: Option<Mat6>,
    pub source_measurement_refs: Vec<MeasurementRef>,
    pub reason_codes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventClockReading {
    pub clock_domain_id: String,
    pub event_time_ns: i64,
    pub mapping_uncertainty_ns: i64,
}
