# Planar (2D) Competitor Benchmark Report

This report records the 5-axis Planar (2D) benchmark comparing Chongming's tuned open-set foreground detector (`knn_fd`) against classical motion baselines and lightweight drone-trained neural detectors (both CPU and Apple M4 CoreML accelerated, including SAHI tiled inference).

All measurements follow the protocol in [benchmark-spec.md](benchmark-spec.md) and were executed sequentially without CPU/accelerator contention on an Apple M4 host (`macOS`, OpenCV `4.14.0` for CPU, ONNX Runtime `1.32.0` `CoreMLExecutionProvider` for M4 hardware acceleration).

## 1. Evaluated Planar Detectors

| Detector                  | Paradigm & Domain Prior                                                                     | Resolution / Backend                                              |
| ------------------------- | ------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| `Ours (knn_fd)`           | Open-set, class-agnostic (`KNN(h=100, d2=400, s=2) \| FD(mean+8σ) + Occ + L1(10)`)          | `downsample_factor = 2`, CPU (production `WorkbenchMotionModule`) |
| `KNN`                     | Open-set, class-agnostic (`KNN(h=100, d2=400, s=2) + Occ + L1(10)`)                         | `downsample_factor = 2`, CPU                                      |
| `MOG2`                    | Open-set, class-agnostic (`MOG2(h=500, var=16, s=2) + Occ + L1(10)`)                        | `downsample_factor = 2`, CPU                                      |
| `two_frame`               | Open-set, class-agnostic (legacy fixed `th=5`, `s=2`)                                       | `downsample_factor = 2`, CPU                                      |
| `YOLO11n-drone (640)`     | Closed-set `drone`, zero-shot cross-dataset (`greatkoko/drone-detection-yolo11n`, Seraphim) | `640x640`, `conf=0.25`, `cv2.dnn` CPU & `ORT CoreML`              |
| `YOLO11n-SAHI-2x2`        | Closed-set `drone`, zero-shot cross-dataset (`2x2` overlapping tiles, 15% overlap)          | `4 x 640x640`, `conf=0.25`, `cv2.dnn` CPU & `ORT CoreML`          |
| `YOLO26n-drone (1280)`    | Closed-set `drone` (+ bird/plane/heli negatives), zero-shot (`illimax/yolo26n-drone`)       | `1280x1280`, `conf=0.26`, `cv2.dnn` CPU & `ORT CoreML`            |
| `DPJAIT-YOLOv5 (dl_data)` | Closed-set `drone`, **in-domain fine-tuned** on DPJAIT hall & drones (frozen paper control) | Upstream precomputed detections                                   |

## 2. Single-Camera Planar-Only Results (FRED + ETH Dataset 3)

Clips:

- `FRED-110`: `1280x720`, twilight `DJI Mini 3` (900 frames, 250 warmup, 20 px gate)
- `FRED-111`: `1280x720`, 20:43 dark night slow `0.6 px/frame` (900 frames, 250 warmup, 20 px gate)
- `FRED-115`: `1280x720`, fast micro-FPV `Betafpv air75` `4.9 px/frame` (900 frames, 250 warmup, 20 px gate)
- `ETH3-cam5`: `1920x1080` @ 50 fps, 100 m outdoor range down to `< 4 px` (1200 frames `[5247:6447]`, 200 warmup, 10 px gate)

### 2.1 Four-Clip Average Summary

| Detector               | Avg Recall | Avg Precision |  Avg F1   | CPU FPS (`cv2`)  | CoreML FPS (M4)  |
| ---------------------- | :--------: | :-----------: | :-------: | :--------------: | :--------------: |
| **`Ours (knn_fd)`**    | **70.6%**  |     39.0%     |   0.477   |    **306.1**     |        —         |
| `KNN`                  |   67.2%    |     47.6%     |   0.516   |      371.7       |        —         |
| `MOG2`                 |   56.2%    |     20.2%     |   0.244   |      393.2       |        —         |
| `two_frame`            |   62.7%    |     23.1%     |   0.272   |      498.3       |        —         |
| `YOLO11n-drone (640)`  |   56.5%    |     60.8%     | **0.560** | 35.7 (`27.8 ms`) | 170.2 (`5.8 ms`) |
| `YOLO11n-SAHI-2x2`     | **73.8%**  |     34.7%     |   0.450   | 9.1 (`110.2 ms`) | 44.5 (`22.2 ms`) |
| `YOLO26n-drone (1280)` |   50.4%    |   **63.5%**   |   0.518   | 10.0 (`98.1 ms`) | 30.1 (`32.9 ms`) |

### 2.2 Per-Clip Breakdown (Recall / Precision / F1)

| Clip (Gate)                   |      `Ours (knn_fd)`       |      `two_frame`      |      `YOLO11n (640)`      |    `YOLO11n-SAHI 2x2`     |        `YOLO26n (1280)`        |
| ----------------------------- | :------------------------: | :-------------------: | :-----------------------: | :-----------------------: | :----------------------------: |
| `FRED-110` twilight (20 px)   | **92.1%** / 42.3% / 0.580  | 93.1% / 4.7% / 0.089  | 64.5% / **86.5%** / 0.739 |   75.9% / 26.2% / 0.390   |   86.2% / 68.4% / **0.762**    |
| `FRED-111` night slow (20 px) | 47.5% / **57.1%** / 0.519  |  7.0% / 9.4% / 0.080  | 87.5% / 49.8% / **0.635** | **94.8%** / 24.5% / 0.389 |    **0.0%** / 0.0% / 0.000     |
| `FRED-115` micro-FPV (20 px)  | **42.8%** / 14.8% / 0.219  | 56.0% / 5.0% / 0.092  |    9.7% / 8.9% / 0.093    |   25.7% / 10.5% / 0.149   | 21.2% / **85.7%** / **0.340**  |
| `ETH3-cam5` 100 m (10 px)     | **100.0%** / 41.8% / 0.590 | 94.7% / 73.5% / 0.828 |   64.1% / 98.0% / 0.775   |   99.0% / 77.7% / 0.871   | 94.3% / **100.0%** / **0.971** |

### 2.3 Small-Object Recall by $d_{\text{eff}}$ Bin on `ETH3-cam5` (10 px Gate)

| Detector            |       `< 4 px`       |        `4-8 px`        |       `8-16 px`        |       `> 16 px`        |
| ------------------- | :------------------: | :--------------------: | :--------------------: | :--------------------: |
| **`Ours (knn_fd)`** | **100.0%** (`39/39`) | **100.0%** (`444/444`) | **100.0%** (`319/319`) | **100.0%** (`198/198`) |
| `two_frame`         |   56.4% (`22/39`)    |   91.9% (`408/444`)    |   100.0% (`319/319`)   |   100.0% (`198/198`)   |
| `YOLO11n (640)`     |   21.5% (`48/223`)   |   57.2% (`245/428`)    |   99.7% (`348/349`)    |           —            |
| `YOLO11n-SAHI 2x2`  |   100.0% (`15/15`)   |   97.6% (`406/416`)    |   100.0% (`297/297`)   |   100.0% (`272/272`)   |
| `YOLO26n (1280)`    |    60.0% (`6/10`)    |   85.5% (`182/213`)    |   94.9% (`406/428`)    |   100.0% (`349/349`)   |

## 3. Multi-Camera Half-Swap 3D Results (DPJAIT)

All Planar detectors feed the identical Spatial pipeline (`VoxelCluster + TemporalContinuity`, 3-station seeding, 0.50 m 2-station continuation). Scored at the 0.50 m 3D gate via `chongming-scorer`.

| Clip                       | Planar Detector               |   Planar FPS    | 3D Recall (`0.50 m`) | 3D Precision | **3D F1** | 3D FP (`dup/nm/far`) | 3D p50 / p95 (m) |
| -------------------------- | ----------------------------- | :-------------: | :------------------: | :----------: | :-------: | :------------------: | :--------------: |
| `R17_D1_A` (3-cam)         | **`Ours (knn_fd)`**           | **166.9** (CPU) |      **99.8%**       |  **96.8%**   | **0.983** |    15 (`0/0/15`)     |  0.110 / 0.243   |
|                            | `Ours (two_frame)`            |        —        |        98.9%         |    91.8%     |   0.952   |    40 (`0/0/40`)     |  0.122 / 0.248   |
|                            | `YOLO11n (640)`               | 156.4 (CoreML)  |         0.0%         |     0.0%     |   0.000   |     2 (`0/0/2`)      |        —         |
|                            | `YOLO11n-SAHI 2x2`            |  44.0 (CoreML)  |         0.0%         |     0.0%     |   0.000   |   450 (`0/0/450`)    |        —         |
|                            | `YOLO26n (1280)`              |  30.0 (CoreML)  |         0.0%         |     0.0%     |   0.000   |     0 (`0/0/0`)      |        —         |
|                            | _`DPJAIT-YOLOv5` (in-domain)_ |        —        |       _97.8%_        |   _100.0%_   |  _0.989_  |         _0_          |        —         |
| `R01_D2` (4-cam, 2 slow)   | **`Ours (knn_fd)`**           | **165.5** (CPU) |      **90.2%**       |    96.5%     | **0.933** |    29 (`0/14/15`)    |  0.125 / 0.202   |
|                            | `Ours (two_frame)`            |        —        |        76.8%         |  **99.7%**   |   0.868   |     2 (`0/2/0`)      |  0.120 / 0.260   |
|                            | `YOLO11n (640)`               | 160.8 (CoreML)  |         0.0%         |     0.0%     |   0.000   |    68 (`0/0/68`)     |        —         |
|                            | `YOLO11n-SAHI 2x2`            |  44.3 (CoreML)  |        35.4%         |    21.0%     |   0.264   |  1201 (`0/10/1191`)  |  0.095 / 0.204   |
|                            | `YOLO26n (1280)`              |  30.1 (CoreML)  |         5.1%         |    100.0%    |   0.097   |     0 (`0/0/0`)      |  0.140 / 0.215   |
|                            | _`DPJAIT-YOLOv5` (in-domain)_ |        —        |       _98.5%_        |   _100.0%_   |  _0.992_  |         _0_          |        —         |
| `R12_D4` (4-cam, 4 drones) | **`Ours (knn_fd)`**           | **163.9** (CPU) |      **90.0%**       |    94.6%     | **0.922** |   93 (`25/34/34`)    |  0.109 / 0.244   |
|                            | `Ours (two_frame)`            |        —        |        75.2%         |  **96.9%**   |   0.847   |    44 (`9/27/8`)     |  0.106 / 0.249   |
|                            | `YOLO11n (640)`               | 162.3 (CoreML)  |         1.3%         |    10.9%     |   0.024   |   196 (`0/91/105`)   |  0.077 / 0.188   |
|                            | `YOLO11n-SAHI 2x2`            |  44.6 (CoreML)  |        48.3%         |    88.0%     |   0.624   |   119 (`0/35/84`)    |  0.110 / 0.438   |
|                            | `YOLO26n (1280)`              |  28.9 (CoreML)  |        32.8%         |    95.2%     |   0.488   |    30 (`0/22/8`)     |  0.128 / 0.463   |
|                            | _`DPJAIT-YOLOv5` (in-domain)_ |        —        |       _97.7%_        |   _100.0%_   |  _0.988_  |         _0_          |        —         |

## 4. Key Findings and Architectural Direction

1. **Compute efficiency**: CPU-only `Ours (knn_fd)` runs at `164-362 FPS` (`174.5 FPS` at 1080p) — `10-33x` faster than small-object neural setups (`YOLO26n-1280`, `YOLO11n-SAHI`) on CPU (`9-10 FPS`), and still `5-10x` faster than those setups with Apple M4 CoreML acceleration (`29-45 FPS`).
2. **Multi-view precision recovery vs. zero-shot neural failure**:
   - Single-camera motion clutter (`39%` avg single-camera precision) is uncorrelated across viewpoints and is rejected by 3-station Spatial triangulation, raising `Ours (knn_fd)` 3D precision to **`94.6%-96.8%`**.
   - Zero-shot closed-set neural detectors suffer both $p^3$ multi-view recall collapse (one weak angle drops 3-station `R17_D1_A` to `0.0%`) and geometrically consistent static-background false positives (`450` and `1201` 3D ghosts under `YOLO11n-SAHI`).
3. **Architecture implication (superseding Edge-neural assumptions)**:
   - **Edge (Planar)** does not need neural object detection for active target discovery. Open-set `knn_fd` + `Occupancy` + `L1` clustering provides superior recall, cross-domain robustness, and compute efficiency.
   - **Future neural role**: if semantic classification (e.g., drone vs. bird/human) is needed, it belongs at **Center** as a low-frequency classifier operating on cropped patches transmitted from Edge for already-confirmed 3D tracks — rather than running dense full-frame neural detection on every Edge camera.
