# Planar / Spatial Optical Benchmark Specification

This document defines the reproducible benchmark protocol for comparing Chongming against other optical multi-camera 3D tracking pipelines.

## 1. Modular Abstraction: Planar and Spatial

Every evaluated pipeline is decomposed into two stages so baselines can be compared end-to-end or via half-swap ablations:

- **Planar (2D, formerly Edge)**: per-camera detection and optional 2D tracking, producing 2D observations (and rays via identical camera intrinsics/extrinsics).
- **Spatial (3D, formerly Center)**: cross-camera association, 3D localization, and 3D temporal continuity filtering.

Example comparison matrix:

| Configuration           | Planar (2D)                                       | Spatial (3D)                          | Purpose                                |
| :---------------------- | :------------------------------------------------ | :------------------------------------ | :------------------------------------- |
| Full Chongming          | Rust `frame-difference-occupancy-v1`              | `VoxelCluster` + `TemporalContinuity` | End-to-end reference                   |
| Planar swap (classical) | OpenCV `MOG2` / `KNN` / `ViBe`                    | `VoxelCluster` + `TemporalContinuity` | Classical 2D detector comparison       |
| Planar swap (neural)    | `YOLOv5` (`dl_data` control) / `YOLOX` / `YOLO11` | `VoxelCluster` + `TemporalContinuity` | Neural vs motion 2D comparison         |
| Spatial swap            | Rust `frame-difference-occupancy-v1`              | Epipolar + Hungarian + DLT/BA         | 3D association/localization comparison |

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
- **Open-set vs closed-set disclosure**: class-agnostic motion detectors (frame-difference, MOG2, KNN, ViBe) detect unlabelled moving physical objects (for example, human pilots), whereas drone-trained neural detectors filter non-drone classes. Report FP distance buckets (`< 0.5 m` duplicates, `0.5–1.0 m` near-miss, `> 1.0 m` distant) and separate known unlabelled-object regions only in external analysis notes.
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
