//! Chongming Center fusion hot-path crate (`crates/center`).
//!
//! Pure-Rust port of the Center fusion pipeline with exact parity against Python:
//! - `epipolar`: `DirectEpipolarCandidateModule`, `EpipolarHungarianAssociationModule`
//! - `geometry`: `CalibrationWeightingModule`, `GeometryRefinementModule`, `fit_rays`
//! - `tracking`: `CenterTrackingModule`, `exclusive_components`
//! - `math`: 3x3/6x6 linear algebra, eigensolvers, one-sided Jacobi SVD, skew-ray & Hungarian assignment

pub mod epipolar;
pub mod error;
pub mod geometry;
pub mod math;
pub mod tracking;
pub mod types;

use serde::{Deserialize, Serialize};

pub use epipolar::{DirectEpipolarCandidateModule, EpipolarHungarianAssociationModule};
pub use error::CenterError;
pub use geometry::{CalibrationWeightingModule, GeometryRefinementModule, RayFit};
pub use tracking::{
    exclusive_components, CenterTrackingModule, ExclusiveChoice, ExclusiveComponent,
};
pub use types::*;

/// Optional parameters for `EpipolarHungarianAssociationModule` matching Python defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpipolarParams {
    #[serde(default = "default_min_sin_angle")]
    pub min_sin_angle: f64,
    #[serde(default = "default_min_depth_m")]
    pub min_depth_m: f64,
    #[serde(default = "default_new_track_minimum_stations")]
    pub new_track_minimum_stations: usize,
    #[serde(default = "default_density_tighten_rays_per_station")]
    pub density_tighten_rays_per_station: f64,
    #[serde(default = "default_max_unguided_rays_per_station")]
    pub max_unguided_rays_per_station: usize,
}

fn default_min_sin_angle() -> f64 {
    0.01
}
fn default_min_depth_m() -> f64 {
    0.2
}
fn default_new_track_minimum_stations() -> usize {
    3
}
fn default_density_tighten_rays_per_station() -> f64 {
    15.0
}
fn default_max_unguided_rays_per_station() -> usize {
    250
}

impl Default for EpipolarParams {
    fn default() -> Self {
        Self {
            min_sin_angle: default_min_sin_angle(),
            min_depth_m: default_min_depth_m(),
            new_track_minimum_stations: default_new_track_minimum_stations(),
            density_tighten_rays_per_station: default_density_tighten_rays_per_station(),
            max_unguided_rays_per_station: default_max_unguided_rays_per_station(),
        }
    }
}

/// Output of processing one sealed observation window through the Center hot path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CenterFrameOutput {
    pub candidates: CandidateBatch,
    pub association: AssociationBatch,
    pub geometry: GeometryBatch,
    pub measurements: Vec<FusionMeasurement>,
    pub track_events: Vec<TrackEvent>,
}

/// Complete JSON input schema for cross-language Python-vs-Rust parity testing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParityInput {
    pub center_session_id: String,
    pub clock_domain_id: String,
    pub world_frame_id: String,
    pub search: VoxelSearchSpec,
    pub association_policy: AssociationPolicy,
    #[serde(default)]
    pub epipolar_params: EpipolarParams,
    pub geometry_policy: GeometryPolicy,
    pub tracking_policy: TrackingPolicy,
    #[serde(default)]
    pub calibration_usage_rules: Vec<CalibrationUsageRule>,
    pub windows: Vec<SealedObservationWindow>,
}

/// Complete JSON output schema for cross-language Python-vs-Rust parity testing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParityOutput {
    pub frames: Vec<CenterFrameOutput>,
}

/// Stateful Center hot-path orchestrator combining:
/// `DirectEpipolarCandidateModule` -> `EpipolarHungarianAssociationModule` ->
/// `GeometryRefinementModule` -> `CenterTrackingModule`.
#[derive(Debug, Clone)]
pub struct CenterHotPath {
    pub center_session_id: String,
    pub candidates: DirectEpipolarCandidateModule,
    pub association: EpipolarHungarianAssociationModule,
    pub geometry: GeometryRefinementModule,
    pub tracker: CenterTrackingModule,
    last_window_end_ns: Option<i64>,
}

impl CenterHotPath {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        center_session_id: String,
        clock_domain_id: String,
        world_frame_id: String,
        search: VoxelSearchSpec,
        association_policy: AssociationPolicy,
        epipolar_params: EpipolarParams,
        geometry_policy: GeometryPolicy,
        tracking_policy: TrackingPolicy,
        calibration_usage_rules: Vec<CalibrationUsageRule>,
    ) -> Result<Self, CenterError> {
        let weights = if calibration_usage_rules.is_empty() {
            CalibrationWeightingModule::reference_defaults()
        } else {
            CalibrationWeightingModule::new(calibration_usage_rules)?
        };
        let candidates = DirectEpipolarCandidateModule::new(
            search,
            association_policy.minimum_independent_stations,
        );
        let association = EpipolarHungarianAssociationModule::new(
            association_policy,
            epipolar_params.min_sin_angle,
            epipolar_params.min_depth_m,
            epipolar_params.new_track_minimum_stations,
            epipolar_params.density_tighten_rays_per_station,
            epipolar_params.max_unguided_rays_per_station,
        )?;
        let geometry = GeometryRefinementModule::new(
            center_session_id.clone(),
            world_frame_id.clone(),
            geometry_policy,
            weights,
        )?;
        let tracker = CenterTrackingModule::new(
            center_session_id.clone(),
            clock_domain_id,
            world_frame_id,
            tracking_policy,
        )?;
        Ok(Self {
            center_session_id,
            candidates,
            association,
            geometry,
            tracker,
            last_window_end_ns: None,
        })
    }

    /// Process one sealed observation window matching `CenterFusionModule._finish`.
    pub fn process_window(
        &mut self,
        window: &SealedObservationWindow,
    ) -> Result<CenterFrameOutput, CenterError> {
        if window.key.center_session_id != self.center_session_id
            || self
                .last_window_end_ns
                .is_some_and(|end| window.key.start_ns < end)
        {
            return Err(CenterError::InvalidInput(
                "sealed window session/order mismatch or repeated consumption".to_string(),
            ));
        }

        let clock = &window.key.capture_clock_domain_id;
        let predictions = self.tracker.predict(clock, window.reference_time_ns)?;
        let candidate_batch = self.candidates.generate(window, &predictions);
        let association_batch =
            self.association
                .associate(window, &candidate_batch, &predictions)?;

        let geometry_batch = if association_batch.selected_groups.is_empty() {
            self.geometry
                .refine(window, &association_batch, &predictions)?
        } else {
            let mut results = Vec::with_capacity(association_batch.selected_groups.len());
            for group in &association_batch.selected_groups {
                let group_preds = self.tracker.predict(clock, group.reference_time_ns)?;
                let single_assoc = AssociationBatch {
                    window: window.key.clone(),
                    selected_groups: vec![group.clone()],
                    unassigned_ray_event_ids: Vec::new(),
                    status: association_batch.status,
                };
                results.extend(
                    self.geometry
                        .refine(window, &single_assoc, &group_preds)?
                        .results,
                );
            }
            GeometryBatch {
                window: window.key.clone(),
                results,
            }
        };

        let measurements: Vec<FusionMeasurement> = geometry_batch
            .results
            .iter()
            .map(|r| r.measurement.clone())
            .collect();

        let event_time = measurements
            .iter()
            .filter(|m| m.status == FusionStatus::Located)
            .map(|m| m.reference_time_ns)
            .max()
            .unwrap_or(window.reference_time_ns);

        let mut track_events = self.tracker.update(&measurements, clock, event_time)?;
        let horizon = window.reference_time_ns.max(event_time);
        track_events.extend(self.tracker.advance(&EventClockReading {
            clock_domain_id: clock.clone(),
            event_time_ns: horizon,
            mapping_uncertainty_ns: 0,
        })?);

        self.last_window_end_ns = Some(window.key.end_ns);

        Ok(CenterFrameOutput {
            candidates: candidate_batch,
            association: association_batch,
            geometry: geometry_batch,
            measurements,
            track_events,
        })
    }

    /// Run a sequence of sealed windows through the Center hot path.
    pub fn run_sequence(
        &mut self,
        windows: &[SealedObservationWindow],
    ) -> Result<Vec<CenterFrameOutput>, CenterError> {
        let mut frames = Vec::with_capacity(windows.len());
        for w in windows {
            frames.push(self.process_window(w)?);
        }
        Ok(frames)
    }
}

/// Deserialize a JSON `ParityInput`, execute `CenterHotPath`, and return serialized `ParityOutput`.
pub fn run_parity_json(input_json: &str) -> Result<String, CenterError> {
    let input: ParityInput = serde_json::from_str(input_json).map_err(|e| {
        CenterError::Serialization(format!("failed to parse ParityInput JSON: {e}"))
    })?;
    let mut pipeline = CenterHotPath::new(
        input.center_session_id,
        input.clock_domain_id,
        input.world_frame_id,
        input.search,
        input.association_policy,
        input.epipolar_params,
        input.geometry_policy,
        input.tracking_policy,
        input.calibration_usage_rules,
    )?;
    let frames = pipeline.run_sequence(&input.windows)?;
    let output = ParityOutput { frames };
    serde_json::to_string(&output).map_err(|e| {
        CenterError::Serialization(format!("failed to serialize ParityOutput JSON: {e}"))
    })
}
