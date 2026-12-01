# Planar (Edge) Foreground Detector Tuning Summary

This note records the Planar (2D Edge) foreground detection exploration and parameter tuning that led to the `knn` and `knn_fd` modes in `FrameDifferencePolicy` (Python and Rust Edge).

## 1. Motivation and Baseline Gaps

Earlier DPJAIT 9-clip End-to-End and Half-Swap benchmarks established two facts:

- **Spatial fusion is near-lossless**: swapping Planar input to DPJAIT YOLOv5 (`dl_data`) while keeping our Spatial fusion (`VoxelCluster + TemporalContinuity`) achieved `F1 = 1.000` on 6/6 single-drone 4-camera clips, `0.989` on 3-camera `R17_D1_A`, `0.992` on `R01_D2`, and `0.988` on `R12_D4`.
- **Planar foreground detection was the main recall bottleneck**: fixed-threshold two-frame differencing (`FD`, `threshold=5`) missed slow or low-contrast targets (hovering multi-rotor, twilight/night scenes) and produced high false-positive rates on noisy outdoor backgrounds.

## 2. Tuning Progression

All measurements below were collected on Apple M4 (`macOS`, single-process Python/OpenCV or Rust Edge) using the 5-axis benchmark protocol defined in [benchmark-spec.md](benchmark-spec.md).

### 2.1 Single-Pass L1 Blob Merging (`blob_merge_gap_px = 10.0`)

Replacing morphological closing (`close(k=5)`) with single-pass connected-component clustering (`L1` Manhattan distance minus radius $\sqrt{A/2}$, `gap=10 px`, `blob_dilation_size=0`) prevented reviving sub-threshold noise pixels while preserving fragmented multi-rotor blobs:

| Clip (DPJAIT E2E)   | `close(k=5)` F1 / FP | `L1(gap=10, dil=0)` F1 / FP |
| ------------------- | -------------------- | --------------------------- |
| `R17_D1_A` (3-cam)  | `0.887` / `97`       | `0.956` / `39`              |
| `R12_D4` (4 drones) | `0.875` / —          | `0.872` / —                 |

### 2.2 Color History vs. Short-Window Frame Difference (FRED)

We evaluated `FD`, `MOG2`, and `KNN` across three FRED clips (`110` twilight `DJI Mini 3`, `111` 20:43 dark night slow `0.6 px/frame`, `115` fast `Betafpv air75` `4.9 px/frame`, all with `Occupancy + L1(gap=10)`):

- **Fixed `FD(th=5)`**: collapsed on dark slow clip `111` (`Recall = 7.8%`) and produced `15,337` / `18,598` FPs on `110` / `115`.
- **Decoupled floating `FD` threshold**: instead of masking `diff` with the Occupancy Mask (which risks closed-loop oscillation between mask and threshold), we compute an open-loop whole-frame noise floor:
  $$\tau_{\text{target}} = \operatorname{clip}(\mu_{\text{diff}} + 8\sigma_{\text{diff}},\ 10,\ 40), \qquad \tau_t = 0.9\,\tau_{t-1} + 0.1\,\tau_{\text{target}}$$
  This outperformed percentile (`p98`) thresholding in both accuracy and throughput (`747 FPS` vs. `562 FPS` foreground stage, no sorting).
- **Venn overlap ruled out nonlinear fusion and `MOG2`**:
  - On `111` (dark, slow): `KNN-only = 70.6%`, `FD-only = 0.0%`.
  - On `115` (fast micro-drone): `KNN-only = 1.5%`, `FD-only = 5.4%`.
  - Because neither detector universally contains the other, nonlinear gating risks discarding true positives. `MOG2` was dropped from the main path.
- **Additive OR fusion (`knn_fd`)**: because `KNN` emits a binary mask `{0, 255}` on 3-channel color frames, equal-weight linear fusion (`w_fd = 0.5, t = 0.5`) simplifies to:
  $$\text{mask} = \text{KNN}_{3\text{ch}}(\text{history}=100,\ \text{dist2}=400) \;\lor\; (\text{diff}_{\text{gray}} \ge \tau_t)$$
  Shorter `history = 100` (down from `200`) reduces ghost trails from non-target movers (such as a standing pilot in DPJAIT `R02_D1`).

### 2.3 Downsampling Factor Trade-Off (FRED 3-Clip Average)

| Config (`h=100, d2=400` + `Occ + L1(10)`) | Avg Recall  | Avg F1      | Total FPS                |
| ----------------------------------------- | ----------- | ----------- | ------------------------ |
| `KNN(s=2)` alone                          | `58.3%`     | `0.483`     | —                        |
| `KNN(s=2) \| FD(mean+8σ)`                 | **`63.2%`** | **`0.487`** | `342 FPS` (fg `747 FPS`) |
| `KNN(s=4) \| FD(mean+8σ)`                 | —           | `0.426`     | +5% vs. `s=2`            |

`downsample_factor = 2` is retained; `s = 4` degraded F1 for negligible end-to-end speedup.

### 2.4 Cross-Check on DPJAIT E2E and ETH Dataset 3 Small Targets

- **DPJAIT E2E (`Fuse(KNN + FD)`)**:
  - `R17_D1_A` (3-cam): `Recall = 100.0%`, `F1 = 0.978`, `p50 = 0.089 m`, `200.8 FPS`.
  - `R01_D2` (2 slow drones): `Recall = 92.4%` (`+15.6%` over `two_frame`), `F1 = 0.946`.
  - `R12_D4` (4 drones): `Recall = 91.6%` (`+16.4%` over `two_frame`), `Precision = 97.1%`, `F1 = 0.943`.
  - `R02_D1`: `FP = 193` (`185` far-field FPs on a standing pilot under `h = 200`; reduced by shortening `history` to `100`).
- **ETH Dataset 3 (`cam5`, 1920x1080 @ 50 fps, 100 m outdoor range, Planar-Only)**:
  - `KNN | FD(mean+8σ)` with `min_area = 6.0` achieved **`100.0%` recall at the 10 px gate across all $d\_{\text{eff}}$ bins**: `< 4 px` (`39/39`), `4-8 px` (`444/444`), `8-16 px` (`319/319`), `> 16 px` (`198/198`), with `p50 = 2.8 px` at `197.7 FPS`.
  - Lowering `min_area` from `6.0` to `2.0` added background FPs without improving recall.

## 3. Adopted Edge Configuration

Implemented in both Python ([src/chongming/vision/knn.py](../src/chongming/vision/knn.py), [src/chongming/modules/workbench_device.py](../src/chongming/modules/workbench_device.py)) and Rust ([crates/edge/src/detection.rs](../crates/edge/src/detection.rs), [crates/edge/src/policy.rs](../crates/edge/src/policy.rs)):

- `mode = "knn_fd"` (or `"knn"` without floating FD fusion)
- `downsample_factor = 2`
- `knn_history = 100`, `knn_dist2_threshold = 400.0`, `knn_detect_shadows = false`
- `fd_float_sigma_k = 8.0`, `fd_float_min_threshold = 10.0`, `fd_float_max_threshold = 40.0`, `fd_float_ema_alpha = 0.1`
- Post-processing: `apply_occupancy = true`, `apply_closing = false`, `blob_dilation_size = 0`, `blob_merge_gap_px = 10.0`

Deep Edge optimization (SIMD / ring-buffer tuning) is intentionally deferred until after benchmarking against competing classical and neural detectors on the custom 5-axis benchmark.
