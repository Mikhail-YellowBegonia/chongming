# Planar / Spatial Optical Benchmark Specification

This document defines the reproducible benchmark protocol for comparing Chongming against other optical multi-camera 3D tracking pipelines. Implementation lives in [benchmarks/](../benchmarks/README.md) (`benchmarks/benchmark_suite.py`, `benchmarks/spatial_baselines/`, `benchmarks/importers/`) and `src/chongming_scorer/`.

## 1. Modular Abstraction: Planar and Spatial

Every evaluated pipeline is decomposed into two stages so baselines can be compared in **four modes**:

- **Planar-Only (2D)**: per-camera image detection and optional 2D tracking scored directly against 2D ground truth (`px` / normalized `d_eff`). Unlocks single-camera public small-object UAV datasets (no multi-camera calibration or 3D truth required) and direct comparison against YOLO, MOG2, KNN, and ViBe.
- **Spatial-Only (3D)**: cross-camera association, 3D localization, and 3D temporal tracking evaluated on frozen, identical 2D observation/ray streams (from recorded Edge rays, frozen YOLOv5 detections, or synthetic noisy rays). Isolates 3D algorithm quality, scaling, and latency from 2D detector differences.
- **Half-Swap Ablation**: swap only Planar (e.g., `YOLOv5` / `MOG2` + `Spatial = Chongming`) or only Spatial (e.g., `Planar = Chongming` + Epipolar/DLT/BA) on the same multi-camera `Test Scene`.
- **End-to-End**: full `Planar -> Spatial` replay on a calibrated multi-camera `Test Scene`.

Example comparison matrix:

| Mode               | Planar (2D)                                | Spatial (3D)                             | Purpose                                                   |
| :----------------- | :----------------------------------------- | :--------------------------------------- | :-------------------------------------------------------- |
| Planar-Only        | `Ours` / `MOG2` / `KNN` / `YOLO`           | —                                        | 2D recall, FP, latency, and small-target (`d_eff`) limits |
| Spatial-Only       | Frozen rays (e.g., `dl_data` or synthetic) | `VoxelCluster+Continuity` / Epipolar+DLT | 3D association, ghost rejection, and multi-target scaling |
| Half-Swap (Planar) | `YOLOv5` / `MOG2` / `YOLOX`                | `VoxelCluster` + `TemporalContinuity`    | Controlled Planar impact on 3D metrics                    |
| End-to-End         | Rust `frame-difference-occupancy-v1`       | `VoxelCluster` + `TemporalContinuity`    | Full-system deployment reference                          |

To prevent weighting bias across Planar swaps, all Planar detectors pass a uniform 2D pixel uncertainty (`sigma_px`) into Spatial unless a detector natively outputs calibrated covariance.

## 2. Reference Hardware Platform

Current benchmarks use a single **Apple M4** host (unified CPU, GPU, and Neural Engine) with no external hardware extensions required.

- Record exact OS version, chip model, memory, thread cap, and runtime backend (Rust native CPU, OpenCV CPU, ONNX Runtime CPU, or CoreML/MPS/ANE) in every benchmark report.
- Separate **algorithm-only execution** from video decoding, color conversion, and IPC.

## 3. Five Benchmark Audit Axes

### 3.1 Recall

- Report **overall 3D recall** over all ground-truth target-frames after warmup, and **observable conditional recall** restricted to target-frames visible in `>= 2` and `>= 3` cameras.
- Evaluate with one-to-one minimum-distance matching across three fixed 3D spatial gates: `0.25 m`, `0.50 m` (primary indoor gate), and `1.00 m`.
- Keep missing detections in the recall denominator; do not drop frames where an algorithm emits zero outputs.

### 3.2 Precision and Error Distribution

- **Unmodified precision**: always report raw `TP / (TP + FP)` over all emitted outputs (see [algorithm-evaluation.md](algorithm-evaluation.md)).
- **Domain / Class Prior disclosure**: every evaluated method must declare its supervision regime (`in-domain trained`, `out-of-domain pretrained`, or `zero-shot / class-agnostic`). Class-agnostic motion detectors (frame-difference, MOG2, KNN, ViBe) detect unlabelled moving physical objects (for example, human pilots or birds), whereas closed-set drone detectors filter non-drone classes.
- **FP attribution hints**: always report FP distance buckets alongside raw precision so readers can distinguish duplicate detections, localization near-misses, and distant false alarms:
  - Spatial (3D): `< 0.5 m` (duplicates), `0.5–1.0 m` (near-miss), `> 1.0 m` (distant: unlabelled physical actors or cross-station ghosts).
  - Planar (2D): `< gate_px` (duplicates), `1–2x gate_px` (near-miss / fragmented blob), `> 2x gate_px` (distant: unlabelled moving objects or background clutter).
  - Separate known unlabelled-object regions only in external analysis notes, never by modifying scorer precision.
- **3D localization error distribution**: report `p50`, `p90`, `p95`, `p99`, and `max` Euclidean 3D error on matched `TP`s, plus per-axis ENU mean and standard deviation to expose systematic calibration/marker offsets.

### 3.3 Compute Audit

- **Algorithm-only boundary**: exclude H.264 decoding, image format conversion, disk I/O, and V-Switch IPC.
- **Native-accelerator fairness**: let each method run on its native on-chip backend on Apple M4 (CPU for classical/Rust pipelines; CoreML/ANE/MPS for neural pipelines). Optionally include a CPU-only ONNX row explicitly labelled as a no-accelerator fallback.
- **Recorded metrics**:
  - Algorithm-only CPU core-time (`CPU-ms / camera-frame` for Planar, `CPU-ms / window` for Spatial).
  - Peak resident memory (`RSS MB`) and accelerator memory (if applicable).
  - On-chip energy (`mJ / camera-frame = avg_power_W / FPS * 1000`) when measurable on the reference host without external hardware; omit rather than estimate if unavailable.
  - Hardware-cost normalization (`FPS / $`) is deferred until multi-platform expansion benchmarks.

### 3.4 Latency and Throughput Audit

- **Throughput**: algorithm-only `FPS` (frames/s per camera for Planar; windows/s for Spatial).
- **Tail latency**: per-frame / per-window `p50`, `p95`, `p99`, and `max` latency (`ms`), checking whether `p99` stays below the capture period (`40 ms` at 25 Hz, `33.3 ms` at 30 Hz).
- **Cold-start latency**: separate background-model warmup duration (e.g., `2.0 s` indoor / `15.0 s` outdoor for motion models vs `0.0 s` for pretrained neural detectors) from tracker confirmation delay (`TTFT`, e.g., `5` frames = `200 ms` in `TemporalContinuityTrackingModule`).

### 3.5 Normalized Observation Difficulty

To compare across datasets with different target sizes, ranges, camera lenses, and algorithm working resolutions, compute the **effective pixel diameter** $d_{\text{eff}}$ per camera-target observation:

1. **Physical angular diameter** (rad):
   $$\theta \approx \frac{D_{\text{target}}}{R}$$
   where $D_{\text{target}}$ is the target characteristic diameter (for DPJAIT quadcopters, `0.5 m` bounding diagonal) and $R$ is camera-to-target 3D range.
2. **Sensor pixel diameter** (px):
   $$d_{\text{raw}} = \theta \cdot f_{\text{px}} \approx \frac{D_{\text{target}} \cdot f_{\text{px}}}{R}$$
   where $f_{\text{px}}$ is the camera focal length in pixels.
3. **Algorithm-native effective pixel diameter** (px):
   $$d_{\text{eff}} = \frac{d_{\text{raw}}}{s_{\text{scale}}}, \qquad s_{\text{scale}} = \frac{W_{\text{raw}}}{W_{\text{algo}}}$$
   where $s_{\text{scale}}$ is the horizontal downscale ratio from raw sensor width to the algorithm's working input width (e.g., `2.0` for `downsample_factor = 2`, `~3.0` for `1924 -> 640` YOLO resize, `1.0` for tiled SAHI).

For multi-camera 3D evaluation, summarize each target-frame by the **3rd-largest** visible camera $d_{\text{eff}}$ (the bottleneck camera for a 3-station baseline; or median when fewer than 3 cameras see the target). Stratify recall and error across $d_{\text{eff}}$ bins (`< 4 px`, `4–8 px`, `8–16 px`, `> 16 px`) and record **target pixel speed** (`px / frame`) and **scene clutter/lighting tags** alongside scale difficulty.

## 4. Reproducibility Rules

- Freeze dataset slices, timestamps, and camera calibrations inside immutable `Test Scene` packages.
- Do not modify ground truth or scorer formulas between compared methods.
- Audit any third-party neural checkpoint for training-set overlap with evaluation recordings before reporting accuracy numbers.
