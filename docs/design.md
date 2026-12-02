# Design

## Scope

Chongming is a research system for detecting, locating, and tracking small airborne targets with fixed daylight camera stations. Online algorithms (`Edge` and `Center`) run in standalone processes over a binary Protobuf bus (`V-Switch`), completely decoupled from scene generation, truth storage, and evaluation.

The active production runtime is implemented in Rust (`crates/vswitch`, `crates/edge`, `crates/center`). The original Python online pipeline (`src/chongming/`) is retired from the production track and no longer maintained for production performance, but is retained in-tree as a readable reference implementation and differential parity oracle.

## Architecture and ownership

```text
Godot Producer (sim/godot_producer/)
  |-- FramedVideoPacket (RAW RGB8) + BusMessage (StationConfig, virtual rays)
  |-- TruthFrame + StationTargetProjection (64-bit)
  v
V-Switch Record (crates/vswitch/)
  --> Immutable Test Scene (.pb.zst + H.264 MP4s)

Test Scene ---> V-Switch Replay (Lock-Step / Wall-Clock) <---> Scorer (chongming-scorer)
                    |      ^          |
         Video/     |      | Bus      | DisplayFrame JSON (chongming-viewer-v1)
       Progress     v      |          v
             chongming-edge     Godot Viewer (passive)
                    |      ^
                    v      |
             chongming-center-bus
```

Process responsibilities:

| Component              | Ownership                                                                                                        |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `Godot Producer`       | Scene authoring/presets, 64-bit kinematics, truth, physics raycast occlusion, raw RGB8 rendering                 |
| `V-Switch` (`vswitch`) | TCP hub, `Test Scene` recording, Lock-Step / Wall-Clock replay, live relay, Run Output `.pb.zst`                 |
| `chongming-edge`       | Auxiliary calibration, main image detection, 2D tracking, tangent-Gaussian ray generation                        |
| `chongming-center-bus` | Event admission, capture-clock windows, voxel or epipolar association, Huber/GLS geometry, 3D CV Kalman tracking |
| `chongming-scorer`     | Offline and online evaluation (`DetectionMetrics`, `CenterSizeMetrics`, timing, attribution)                     |
| `Godot Viewer`         | Passive `chongming-viewer-v1` TCP display client (`--viewer <host:port>`)                                        |

Wire protocols and `.pb.zst` package formats are specified in [Wire Protocol and Storage Specification](protocol.md).

## Source layout

`src/` contains three Python packages with strict import boundaries verified by [test_architecture.py](../tests/test_architecture.py):

| Package                 | Responsibility                                                                               | Import boundary                                                 |
| ----------------------- | -------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| `src/chongming/`        | Online contracts, ports, algorithms, policy codecs, `bus/` processes, passive viewer project | Must never import `chongming_proto.truth` or `chongming_scorer` |
| `src/chongming_proto/`  | Generated Protobuf bindings (`online` / `truth` split) and `.pb.zst` length-prefixed framing | Depends only on `proto/chongming/v1/` and standard framing      |
| `src/chongming_scorer/` | Independent verifier, scorer, attribution, and `Test Scene` / `Run Output` package storage   | Must never import `chongming`                                   |

Within `src/chongming/`, module responsibilities are:

| Path                   | Responsibility                                                      |
| ---------------------- | ------------------------------------------------------------------- |
| `contracts/`           | Immutable online records, policies, units, and strict JSON identity |
| `ports/`               | Typed behavior interfaces using `Protocol`                          |
| `modules/`             | Online device/fusion algorithms and explicit unimplemented stubs    |
| `composition/`         | Dependency wiring (`declare_station`, `declare_center`)             |
| `bus/`                 | TCP bus client, Protobuf codec, `EdgeProcess`, `CenterProcess`      |
| `reference.py`         | Reference center plugin (`ReferenceFusionAlgorithm`)                |
| `conversion/`          | Visualization contract conversions (`SparseVoxelGrid`)              |
| `rendering/godot/`     | Passive Godot Viewer (`worker.gd`, `ui.gd`, `visualization.gd`)     |
| `uncertainty.py`       | Covariance factorization helpers                                    |
| `voxel_diagnostics.py` | Opt-in raw voxel vote snapshot capture                              |
| `vision/`              | Separate frame-difference workbench and tuning tools                |

Workspace components outside `src/` are grouped into the three repository layers:

| Path                      | Layer | Responsibility                                                                      |
| ------------------------- | ----- | ----------------------------------------------------------------------------------- |
| `crates/vswitch/`         | Core  | Rust `V-Switch` library and CLI binary                                              |
| `crates/edge/`            | Core  | Rust `Edge` library and CLI binary (`online.proto` / `common.proto` only)           |
| `crates/center/`          | Core  | Rust `Center` fusion hot-path library (`epipolar`, `geometry`, `tracking`) and CLI  |
| `proto/`                  | Core  | Source `.proto` schemas for `common`, `online`, and `truth`                         |
| `scripts/`                | Core  | Operational, build, calibration, recording, and release packaging tools             |
| `benchmarks/`             | Bench | 5-axis benchmark harness (`benchmark_suite.py`), `spatial_baselines/`, `importers/` |
| `sim/godot_producer/`     | Sim   | Optional/legacy Godot 4.7.2 virtual scene generator and `V-Switch` record peer      |
| `sim/scenarios/`          | Sim   | Optional/legacy scenario configs, synthetic map fixtures, and policy profiles       |
| `sim/pack_local_asset.py` | Sim   | Deterministic `.tar.gz` archive packer for external test assets                     |

Construction does not start business work. `ModuleShell` separates lifecycle state from implementation status (`DirectGeometryCandidateModule` remains an explicit unimplemented stub whose method raises `NotImplementedError`).

## Data contracts

Online records live in [contracts/model.py](../src/chongming/contracts/model.py) using frozen dataclasses, tuples, typed identifiers, and enums.

### Coordinates and time

- World coordinates are right-handed ENU: east, north, up, in meters.
- Camera axes are right, down, forward. Pixel `(0, 0)` is the top-left pixel center.
- `R_A_from_B` maps a vector from frame B to frame A. Ray directions are unit vectors.
- Godot converts ENU `(E, N, U)` to scene `(E, U, -N)`.
- `CaptureTime` stores an exposure interval; the event time is its integer midpoint `(exposure_start_ns + exposure_end_ns) // 2`.
- `ProcessingTime` describes processing or arrival. Cross-domain comparisons require `EventClockMappingSpec`.

### Identity and truth

An event ID is `(station_id, station_session_id, sequence_no)`. All device event types share one sequence per session. Local track IDs, center track IDs, and truth target IDs belong to separate scopes.

`test_architecture.py` statically and dynamically enforces that `chongming` (especially `chongming.bus` and `chongming.vision`) never imports `chongming_proto.truth` or `chongming_scorer`, and that `chongming_scorer` never imports `chongming`.

## Scene generation (`sim/godot_producer/`)

Scene scripts inherit `ProducerSceneContract` (`sim/godot_producer/core/scene_contract.gd`), such as `airspace_base_scene.gd`, `clean_range.tscn`, and `scenic_ridge.tscn`:

- Kinematics, virtual rays (`event-v1` / `tangent_gaussian_v1`), and `TruthFrame` projections are computed in 64-bit `float64` (`PackedFloat64Array`) before setting 32-bit `Node3D` transforms for rendering.
- Known visibility uses Godot 3D physics raycasts against terrain/blocker colliders toward target reference points. Objects behind the target do not block the sight segment.
- `producer_runner.gd` streams `StationConfig`, auxiliary calibration baseline updates, raw RGB8 `FramedVideoPacket`s, `TruthFrame`s, and optional virtual `RayEvent`s to `V-Switch Record`, which writes immutable `Test Scene` packages (encoding MP4s via FFmpeg using the D3b `yuv420p` preset).

## Device processing

Python `EdgeProcess` (`chongming-edge`) and Rust `EdgeProcess` (`crates/edge`) share the same `V-Switch` TCP `BusMessage` protocol and `DevicePolicy` contract: both decode H.264/raw frames from `V-Switch` (or an abstract `FrameSource`) and process auxiliary frames before main frames within an exposure group, separating `decode_duration_ns` from `cv_duration_ns`.

### Detection and local tracking

`MotionDetectionModule` converts images to grayscale and applies MOG2 (mask value 255 -> 8-connected components). `Tracking2DModule` uses constant-velocity prediction and distance-ordered greedy assignment.

The explicit `FrameDifferencePolicy` / `KalmanTrackingPolicy` selects `WorkbenchMotionModule` and `WorkbenchTrackingModule` (and the matching Rust `WorkbenchDetector` / `KalmanTracker2D` in `crates/edge`), supporting:

- `knn_fd` (recommended open-set mode): 3-channel color KNN background subtraction (`history=100`, `dist2_threshold=400`, `downsample_factor=2`) OR-fused with an open-loop whole-frame floating-threshold frame difference (`mean + 8σ`, clamped to `[10, 40]`, EMA `0.9/0.1`, decoupled from the occupancy mask to prevent feedback oscillation).
- `knn`, `two_frame`, `three_frame`, `five_frame`, `mog2`, and pinned external `vibe`.
- Post-processing: occupancy-history suppression (`OccupancyFilterStage`) and single-pass L1 radius-subtracted blob clustering (`blob_merge_gap_px`), which merges fragmented multi-rotor blobs without reviving sub-threshold noise.

Edge detection stays open-set and CPU-only rather than running dense full-frame neural object detectors; any future semantic classification is intended for Center on low-frequency crops of confirmed tracks. See [Planar Tuning Summary](planar-tuning-summary.md) and [Planar Benchmark Report](planar-benchmark-report.md).

### Auxiliary calibration

The reference is a landscape A4 checkerboard (7x5 squares, 6x4 inner corners). OpenCV detects and refines corners, with an SB detector fallback. With full auxiliary-to-main rigid transform, the estimator fixes the main optical center and fits rotation via IPPE/PnP constrained by the installation prior:

```text
R_enu_from_main = R_enu_from_aux * R_aux_from_main
```

Failed recognition transitions solutions from `VALID` -> `FROZEN` -> `STALE`, requiring configured consecutive matches to recover.

### Motion self-calibration and main-camera drift control

For field deployments without auxiliary checkerboard cameras or IMUs, [src/chongming/vision/extrinsic_calibration.py](../src/chongming/vision/extrinsic_calibration.py) recovers per-station extrinsics directly from synchronized 2D observations of a single moving target (such as a handheld LED calibration wand or airborne target):

- **Initialization**: five-point Essential Matrix + RANSAC on the best-parallax station pair, followed by incremental PnP resectioning and DLT triangulation for remaining stations. No orientation prior is required.
- **Gauge alignment**: when at least three non-collinear stations have surveyed RTK positions (`surveyed_position_enu_m`), Umeyama `Sim(3)` aligns the station ring to ENU metres and locks all seven global degrees of freedom (leaving only 3-DoF rotation per station under fixed or prior-weighted RTK positions). Two-station baseline scale and unit-baseline local modes are also supported.
- **Refinement**: pure-NumPy Schur-complement Levenberg-Marquardt Bundle Adjustment with Huber weighting on undistorted pixel residuals and post-BA outlier rejection.

Long-term mount drift is tracked without an auxiliary camera via [src/chongming/vision/drift_monitor.py](../src/chongming/vision/drift_monitor.py):

- **Per-station visual drift (`VisualDriftMonitor`)**: matches ORB static ground/horizon features against a time-of-day anchor bank and solves depth-invariant 3-DoF pure rotation drift via 2-ray RANSAC + Kabsch SVD. High-frequency frame shifts from `StabilizationStage` (`eis_offset`) can also be mapped to small-angle rotation deltas via `rotation_delta_from_eis_offset`.
- **Cross-station watchdog (`EpipolarDriftWatchdog`)**: tracks sliding-window angular residuals between confirmed 3D tracks and per-station rays at Center to isolate a single drifting station.

### World rays

`RayGenerationModule` unprojects main detections into ENU unit vectors and propagates pixel covariance via the inverse projection Jacobian into tangent basis `(tangent_u_enu_unit, tangent_v_enu_unit)`, preserving independent vs shared installation/calibration uncertainty references.

## Center fusion

`CenterProcess` wraps `ReferenceFusionAlgorithm` over `V-Switch`:

```text
Admission -> exposure window -> candidates (voxel or direct) -> cross-station association
          -> Huber/GLS continuous position estimate -> 3D CV Kalman track update
```

### Admission and windows

Registries store immutable station configs and calibration solutions. Exposure midpoints map events into half-open windows `[origin + k * width, origin + (k + 1) * width)` aligned to `origin_ns`. Explicit `ProgressReport` messages advance watermarks even for empty frames. `timeout_basis` supports `processing_time`, `capture_time`, and `disabled` (recommended in lock-step `V-Switch` replay).

### Candidates, association, geometry, and tracking

Because Edge (`knn_fd` + Occupancy + L1 clustering) compresses raw foreground pixels into sparse object-level rays ($m \sim 1\text{–}200$/station), Center uses continuous multi-view geometry ($n \to 1$) as its online production association frontend and retains voxel voting as an archived offline baseline:

- **Production frontend — `EpipolarHungarianAssociationModule`** (`--epipolar-hungarian` / `create_epipolar_algorithm()`, $n \to 1$): skips voxel-grid discretization via `DirectEpipolarCandidateModule`, runs two-stage association with no ROI bounding-box limit:
  1. _Track-prediction-first claiming_ ($O(T \cdot m)$): matches confirmed/active track predictions to nearby forward rays first (with iterative outlier-ray rejection), allowing tight-gate 2-station continuation without clutter stealing true rays.
  2. _Unguided vectorized epipolar association_: computes pairwise skew distances with NumPy broadcasting, applies a single-station burst-frame guard (`max_unguided_rays_per_station`) and density-adaptive gate tightening, runs sparse connected-component Hungarian matching and $O(|E|\log|E|)$ common-neighbor clique extraction, and enforces a strict 3-station minimum (`new_track_minimum_stations = 3`) for new target creation so 2-station ghost intersections do not pollute Huber refinement or Kalman tracking.
- **Archived / offline-benchmark baseline — `VoxelClusterAssociationModule`** (`create_voxel_cluster_algorithm()`, $n > 1$, excluded from online `chongming-center-bus` assembly): clips forward rays to `VoxelSearchSpec` (Step 1), evaluates cross-station ray subsets per hot voxel with a closed-form 3x3 linear gate and votes valid coarse intersections into owning target voxels (Step 2), then refines winners (Step 3).
  - _Why excluded from online production_: voxel voting shines on dense back-projection ($m \sim 10^4$ raw foreground pixel rays/station), whereas post-Edge streams are sparse ($m \sim 1\text{–}200$). In the sparse CPU-only regime, voxel grids add ROI clipping and discretization overhead, and under dense clutter inside coarse voxels the per-voxel Cartesian product explodes as $O(k^S)$ (measured 9–50× slower than epipolar association in video perturbation stress tests).
  - _Retained value and GPU optimization potential_: the prior voxel-voting work remains valid for dense unclustered pixel-ray back-projection or massive multi-station swarms, especially on GPU where parallel raymarching, volumetric accumulation, and non-combinatorial Top-K peak extraction scale linearly in ray count.
- **Legacy / diagnostic modes**: `CrossStationAssociationModule` (reference exclusive assignment) and `--postintersection` (`ExhaustiveAssociationModule`, 3 m complete-link deduplication).
- **Station-count geometry**: two stations meet the mathematical triangulation minimum (1 redundant degree of freedom) and generate excessive ghost intersections under clutter; new target creation requires at least three stations, while two-station continuation is restricted to existing track predictions.
- `GeometryRefinementModule` fits transverse planes `C_perp = d^2 C_angle + T C_origin T.T` with calibrated GLS (`least_squares`) or block Huber IRLS (`huber`) to downweight single-station outlier rays; exact zero-covariance directions act as hard constraints.
- Tracking supports two backends:
  - `TemporalContinuityTrackingModule` (`--continuity-tracker`): 6-state 3D constant-velocity Kalman filter (`[E, N, U, vE, vN, vU]`) with Mahalanobis + Euclidean gated Hungarian matching, Joseph-form covariance updates fusing upstream 3x3 geometry covariances, strict `min_seed_stations` seeding, tighter `two_station_gate_m` continuation on confirmed/coasting tracks, and zero coasting position emissions.
  - `CenterTrackingModule` (default reference tracker): aligns asynchronous measurements via `[I B]` motion-alignment evidence without double-counting prior velocity.

## Rendering and display

The package under [src/chongming/rendering/godot/](../src/chongming/rendering/godot/) is strictly the passive **Godot Viewer** (`--viewer <host:port>`). `V-Switch` pushes ephemeral 4-byte BE length-prefixed `chongming-viewer-v1` JSON `DisplayFrame`s with drop-on-lag backpressure.

- 64-bit integers cross GDScript `JSON.parse_string()` as base-10 decimal strings.
- Five toggleable 3D layers (`truth`, `rays`, `measurements`, `tracks`, `voxels`) display cached state without altering outputs:
  - Rays decay after 1 s of experiment time; measurements and deleted tracks decay after 3 s; track history retains up to 100 points.
  - Voxel votes `< 2` (or `<= 2` where gated) render as wireframe alpha `0.06..0.18`.
- **No scoring in Godot**: `evaluation.gd` was removed; online `ScoreEvent`s come solely from `chongming-scorer` over `V-Switch`.

## Technical references

- [OpenCV PnP](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html) describes pose estimation APIs.
- [godot-openstreetmap](https://github.com/RodZill4/godot-openstreetmap/tree/a3a9ca5c46ddcc956a7d4798ee835d749d711e42) is an MIT-licensed implementation reference, not a runtime dependency.
- [Pixeltovoxelprojector](https://github.com/ConsistentlyInconsistentYT/Pixeltovoxelprojector) is a conceptual reference only; its [license](https://github.com/ConsistentlyInconsistentYT/Pixeltovoxelprojector/blob/011722ac4e7403de4dbf764b6877a6561a0cf45c/LICENSE) has extra restrictions.
