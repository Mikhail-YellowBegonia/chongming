# ETH Multi-View Dataset 3

## Source and license

- Upstream repository: `https://github.com/CenekAlbl/drone-tracking-datasets`
- Pinned revision: `2c857c97be71834d0791ae8ee4984ffb62b7680a` (`2022-02-07T13:18:17Z`)
- Upstream license: `CC BY-NC-SA 4.0`

Keep downloaded dataset files, generated Test Scenes, and Run Outputs in local gitignored paths (`external-projects/` and `results/`). Never stage, commit, or package upstream media or converted outputs into Git or release archives (see [Development: third-party assets](../development.md#third-party-assets-and-licenses)).

## Audited video and calibration inventory

Three fixed tripod views were downloaded and verified locally into `external-projects/eth-dataset3-check`:

| Camera (`station_id`)  | Device / Config            | File Size (B) | SHA-256                                                            | Stream Format                   | Frames / Duration      | Frame Timing                                                                                                 | Tripod Drift (15 anchors / 300f med)                               |
| ---------------------- | -------------------------- | ------------- | ------------------------------------------------------------------ | ------------------------------- | ---------------------- | ------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------ |
| `cam5` (`eth-d3-cam5`) | `sonyG` / `sonyG_2.json`   | `592,563,999` | `fc4882508a7eb2b85bcd608129d283b601958845a708a4764495d2c296ee780e` | `1920x1080`, `mpeg4`, `yuv420p` | `28,080` / `561.60 s`  | Exact CFR `50.0000 fps` (`dt=20.0 ms`, `grid_dev=0.0 ms`)                                                    | `1.273 px` shift, `0.0191 deg` rot, `0.000535` scale (`0.001 px`)  |
| `cam1` (`eth-d3-cam1`) | `mate7` / `mate7.json`     | `665,563,837` | `b0c406bc2cf36f965e39e645977e25421327b8f7b852066e9cca6ee25627496c` | `1920x1080`, `h264`, `yuv420p`  | `19,960` / `664.877 s` | VFR `avg_fps=30.020595`, `tb=1/90000`, `r_fps=30/1`, `dt=[18.244, 33.289, 70.134] ms`, `grid_dev=224.651 ms` | `1.285 px` shift, `0.0298 deg` rot, `0.000793` scale (`0.0043 px`) |
| `cam2` (`eth-d3-cam2`) | `mate10` / `mate10_1.json` | `495,522,974` | `08419b4fac1041ff3636b6cd1df09980f3f0b94e93652329503751a6db01fea5` | `3840x2160`, `h264`, `yuv420p`  | `17,166` / `577.427 s` | `avg_fps=29.728433` (`dt=[33.633, 33.633, 52.167] ms`, `grid_dev=18.529 ms`)                                 | `3.145 px` shift, `0.0103 deg` rot, `0.001604` scale (`0.0683 px`) |

Notes from checking calibration variants and stream metadata:

- For `sonyG` (`cam5`), `calibration/sonyG/sonyG_2.json` outperforms `sonyG_1.json` (`7.511 px` median vs `12.038 px` median against SE(3)-aligned camera centers and `cam0` reference sync).
- For `mate10` (`cam2`), `mate10_1.json` nominal `29.727612 fps` matches `cam2.mp4` (`29.728433 fps`).
- For `cam1.mp4`, all `19,960` source packet PTS values are strictly increasing in `1/90000` ticks.

## Annotation, timeline, and coordinate findings

1. **Native frame indexing**: `dataset3/detections/camX.txt` uses 1-based `frame no.` mapped 1:1 to 0-based native decoded frames (`frame_no - 1`), not fixed-fps resampled indices. Visual checks on VFR `cam1.mp4` confirm that `frame no. = 16559` aligns at native frame index `16558`, whereas fixed-30fps remapping shifts off-target (`16567`).
2. **Zero sentinel for unlabelled frames**: Entries equal to `(0.0, 0.0)` represent unlabelled or out-of-FOV frames. [import_eth_dataset3.py](../../benchmarks/importers/import_eth_dataset3.py) keeps every frame in `FrameIndexEntry` for video replay while omitting `TruthFrame` projections on `(0.0, 0.0)` frames so Edge scoring ignores `unlabelled_frames`.
3. **Permuted local camera centers**: `dataset3/camera-locations/campos.txt` is mean-centered in a local coordinate system whose row order is permuted relative to `dataset3/cameras.txt` by `(0, 4, 2, 1, 3, 5)` (`cam0 -> row 0`, `cam1 -> row 4`, `cam2 -> row 2`, `cam3 -> row 1`, `cam4 -> row 3`, `cam5 -> row 5`). After applying that permutation, SE(3) alignment to `dataset3/trajectory/rtk.txt` (`FixPosition F2 GT_ENU`) yields rotation `4.366 deg`, translation `[38.6165, 11.0634, 2.4675] m`, and `se3_rmse = 0.8459 m` (vs `62.381 m` unpermuted identity RMSE).
4. **Offline timeline synchronization**: Using `ffprobe` `packet=pts_time`, common-timeline offsets onto the `cam5` clock are `0.0 s` (`cam5`), `-31.0 s` (`cam1`), and `-15.810 s` (`cam2`). `rtk.txt` contains `3,305` three-column ENU points without timestamps; offline trajectory fitting places it at `5.0014 Hz` with `t0 = -59.025 s` on the `cam5` clock.
5. **VFR slice encoding and short GOP (`--gop`)**: [import_eth_dataset3.py](../../benchmarks/importers/import_eth_dataset3.py) slices frames with `select='between(n,start,end)',setpts=PTS-STARTPTS`, `-fps_mode passthrough`, `-enc_time_base 1:90000`, `-video_track_timescale 90000`, `-c:v libx264`, `-bf 0`, and `-g <gop>`. Explicit `-enc_time_base 1:90000` avoids FFmpeg defaulting to `r_frame_rate` (`1/30 s`), which caused `3000`-tick quantization DTS collisions when slicing VFR `cam1.mp4`. Setting `--gop 10` (default) bounds keyframe lookback in `H264StreamDecoder::decode` ([frame_source.rs](../../crates/edge/src/frame_source.rs)), cutting `cam5` mean `decode_ms` from `151.38 ms` (default GOP) to `75.29 ms` (`p95` from `322.43 ms` to `89.36 ms`, `max` from `6226.47 ms` to `158.24 ms`).

## Online scope and missing 3D prerequisites

- Upstream does not provide 3D camera orientations (`orientation_status: not_provided_upstream`) or RTK sample timestamps. Fitted camera orientations, SE(3)-aligned camera centers, and RTK clock alignment are offline verification aids only and are never passed to online Edge or Center inputs.
- [import_eth_dataset3.py](../../benchmarks/importers/import_eth_dataset3.py) writes per-station intrinsics (`K-matrix` and 5-element distortion, zero-padding 4-element vectors) into `StationConfig.camera_models` while omitting unverified extrinsics.
- Stock Rust `Edge` currently estimates extrinsics from checkerboards (`opencv-checkerboard-v1`) rather than consuming static surveyed poses, camera exposures are asynchronous across stations (`cam5` 50 Hz CFR vs `cam1` ~30.02 Hz VFR), and `CenterIncrementalScorer` requires synchronous `experiment_time_ns` steps plus `body_aabb_diagonal_m` when size metrics are enabled (`bounding_radius_m` is set to `0.5`). Consequently, `cam5` and `cam5 + cam1` runs validate 2D Edge detection/tracking; 3D geometry is verified separately offline below.

## Reproducing conversion, verification, replay, and scoring

Run all commands inside the pinned Nix environment (`--no-update-lock-file`) with frozen `uv` dependencies. Replace `external-projects/eth-dataset3-check` with your local ETH Dataset 3 checkout path:

```sh
# 1. Unit tests for importer validation, zero-frame omission, and GOP structure
nix develop --no-update-lock-file .#ci --command uv run --frozen python -m unittest tests/test_import_eth_dataset3.py -v

# 2. Import [80, 180] s single-station (cam5) and two-station (cam5 + cam1) samples with --gop 10
nix develop --no-update-lock-file --command uv run --frozen python benchmarks/importers/import_eth_dataset3.py \
  --dataset-root external-projects/eth-dataset3-check \
  --output results/eth-d3-cam5-gop10-20261128 \
  --camera cam5 --start-s 80 --duration-s 100 --gop 10

nix develop --no-update-lock-file --command uv run --frozen python benchmarks/importers/import_eth_dataset3.py \
  --dataset-root external-projects/eth-dataset3-check \
  --output results/eth-d3-cam5-cam1-gop10-20261128 \
  --camera cam5 --camera cam1 --start-s 80 --duration-s 100 --gop 10

# 3. Verify packages and decoded video frames with both scorer and Rust vswitch
nix develop --no-update-lock-file --command uv run --frozen chongming-scorer verify-scene \
  results/eth-d3-cam5-cam1-gop10-20261128 --verify-videos
nix develop --no-update-lock-file --command ./target/release/vswitch verify-scene \
  results/eth-d3-cam5-cam1-gop10-20261128 --verify-videos

# 4. Run stock Release Edge replay (vswitch --mode edge --stepping lock-step + edge --warmup-hold-s 0)
#    using sim/scenarios/policies/field/eth_dataset3_occupancy.json, then score:
nix develop --no-update-lock-file --command uv run --frozen chongming-scorer score \
  --scene results/eth-d3-cam5-gop10-20261128 \
  --run results/eth-d3-cam5-gop10-edge-run-20261128 \
  --mode edge --fixed-gate-px --gate-px 15 --warmup-s 20

nix develop --no-update-lock-file --command uv run --frozen chongming-scorer score \
  --scene results/eth-d3-cam5-cam1-gop10-20261128 \
  --run results/eth-d3-cam5-cam1-gop10-edge-run-20261128 \
  --mode edge --fixed-gate-px --gate-px 15 --warmup-s 20
```

## Measured results (`[80, 180] s` window)

### Verified Test Scene packages

| Sample Directory                           | Stations                     | GOP                  | `frame_index_entries` | `truth_frames` | Size   | `content_sha256`                                                   |
| ------------------------------------------ | ---------------------------- | -------------------- | --------------------- | -------------- | ------ | ------------------------------------------------------------------ |
| `results/eth-d3-cam5-sample-20261128`      | `eth-d3-cam5`                | `250` (x264 default) | `5,001`               | `3,018`        | `82M`  | `f88b5de8d5ea0d87d122b2f85c87ea5c3b3e357d6dadcd68e7ad0e52381cd0cc` |
| `results/eth-d3-cam5-cam1-sample-20261128` | `eth-d3-cam5`, `eth-d3-cam1` | `250` (x264 default) | `8,002`               | `5,214`        | `125M` | `d34609d08089db9bfde19f181a8ecd3cb6d03cf76b9d3d6d472004c93a83aad9` |
| `results/eth-d3-cam5-gop10-20261128`       | `eth-d3-cam5`                | `10`                 | `5,001`               | `3,018`        | `115M` | `e6e3b6c6b43af9322b74e938a4b43220a6c93cedc277a485f0a5fe9672c8d2a9` |
| `results/eth-d3-cam5-cam1-gop10-20261128`  | `eth-d3-cam5`, `eth-d3-cam1` | `10`                 | `8,002`               | `5,214`        | `179M` | `0d8d3b075b0b11199cfe65ede205dbc6ad122af5149fc8c4cc5a7933be297a36` |

All four packages passed both `chongming-scorer verify-scene --verify-videos` and `./target/release/vswitch verify-scene --verify-videos`.

### Release Rust Edge 2D baseline (`gate_px = 15`, `warmup_s = 20`)

Replays used stock unpatched `target/release/edge` and `target/release/vswitch` with [eth_dataset3_occupancy.json](../../sim/scenarios/policies/field/eth_dataset3_occupancy.json) (`frame-difference-occupancy-v1`, `threshold = 4.0`, `blob_dilation_size = 3`, matching [2026-11-26-occupancy.json](../../sim/scenarios/policies/field/2026-11-26-occupancy.json)). Under the lower synthetic default (`threshold = 2.0`, `blob_dilation_size = 5`), outdoor clutter on `cam5` produced `770,506` detections in the first `1,836` frames (`419.67` detections/frame) before timing out at `300 s`, whereas `threshold = 4.0` produced `11,954` detections across all `5,001` frames (`2.39` detections/frame) on `cam5`.

| Run (`--mode edge`)                               | Scope         | Scored / Warmup / Unlabelled | TP / FP / FN              | Recall   | Precision | F1       | `decode_ms` (mean / p50 / p95 / max) | `cv_ms` (mean / p50 / p95) |
| ------------------------------------------------- | ------------- | ---------------------------- | ------------------------- | -------- | --------- | -------- | ------------------------------------ | -------------------------- |
| `eth-d3-cam5-edge-20261128` (`gop=250`)           | `eth-d3-cam5` | `2,921` / `1,000` / `1,080`  | `2,410` / `4,486` / `511` | `82.51%` | `34.95%`  | `0.4910` | `151.38 / 133.44 / 322.43 / 6226.47` | `3.96 / 3.31 / 9.01`       |
| `eth-d3-cam5-gop10-edge-20261128` (`gop=10`)      | `eth-d3-cam5` | `2,921` / `1,000` / `1,080`  | `2,393` / `5,587` / `528` | `81.92%` | `29.99%`  | `0.4390` | `75.29 / 77.08 / 89.36 / 158.24`     | `3.79 / 3.66 / 4.46`       |
| `eth-d3-cam5-cam1-gop10-edge-20261128` (`gop=10`) | `eth-d3-cam1` | `1,978` / `600` / `423`      | `1,809` / `988` / `169`   | `91.46%` | `64.68%`  | `0.7577` | `73.09 / 74.70 / 85.24 / 120.01`     | `4.81 / 4.82 / 5.57`       |
| `eth-d3-cam5-cam1-gop10-edge-20261128` (`gop=10`) | `eth-d3-cam5` | `2,921` / `1,000` / `1,080`  | `2,393` / `5,587` / `528` | `81.92%` | `29.99%`  | `0.4390` | `75.90 / 77.85 / 89.43 / 249.43`     | `3.79 / 3.68 / 4.42`       |
| `eth-d3-cam5-cam1-gop10-edge-20261128` (`gop=10`) | Aggregate     | `4,899` / `1,600` / `1,503`  | `4,202` / `6,575` / `697` | `85.77%` | `38.99%`  | `0.5361` | `74.85 / 76.33 / 88.53 / 249.43`     | `4.17 / 4.01 / 5.34`       |

### Phase 1 single-station `cam5` evaluation and tuning (Issue `#73`)

Controlled Release Rust `edge` replays on `results/eth-d3-cam5-gop10-20261128` (`gate_px = 15`, `warmup_s = 20`, `2,921` scored frames / `5,001` total frames) compared stock binaries against a Release binary patched with [area-before-dilation.patch](../field-tests/2026-11-26/area-before-dilation.patch) (evaluated out-of-tree in Phase 1 and subsequently landed in [detection.rs](../../crates/edge/src/detection.rs)):

| Arm / Config               | Policy & Binary                                                          | TP / FP / FN                  | Recall       | Precision    | F1           | Obs/frame (mean / p95 / max) | `>10` frames | `cv_ms` mean  |
| -------------------------- | ------------------------------------------------------------------------ | ----------------------------- | ------------ | ------------ | ------------ | ---------------------------- | ------------ | ------------- |
| Arm A (synthetic baseline) | `th=2.0, blob_dil=5`, stock                                              | `2,052` / `1,158,673` / `869` | `70.25%`     | `0.18%`      | `0.0035`     | `418.52` / — / —             | `4,998`      | `15.71 ms`    |
| Arm B (2026-11-26 field)   | `th=4.0, blob_dil=3`, stock                                              | `2,393` / `5,587` / `528`     | `81.92%`     | `29.99%`     | `0.4390`     | `2.806` / — / —              | `172`        | `3.79 ms`     |
| Arm C (field + patch)      | `th=4.0, blob_dil=3, a=10`, fast occ (`4/0.1/50`), patched               | `2,326` / `47` / `595`        | `79.63%`     | `98.02%`     | `0.8787`     | `0.520` / — / `3`            | `0`          | `3.56 ms`     |
| Tuned `R5` (balanced)      | `th=5.0, blob_dil=3, a=8`, slow occ (`1.0/0.2/150, dil=20`), patched     | `2,866` / `297` / `55`        | `98.12%`     | `90.61%`     | `0.9421`     | `0.811` / `2.0` / `4`        | `0`          | `3.49 ms`     |
| **Tuned `R6` (gold std.)** | **`th=5.0, blob_dil=3, a=6`, slow occ (`1.0/0.2/150, dil=20`), patched** | **`2,894` / `942` / `27`**    | **`99.08%`** | **`75.44%`** | **`0.8566`** | **`0.999` / `2.0` / `5`**    | **`0`**      | **`3.51 ms`** |

Key attribution findings and Phase 1 decisions:

- **Pre-dilation speckle rejection**: `93.88%` (`5,245 / 5,587`) of Arm B FPs were `< 10 px^2` pre-dilation speckles on static treeline edges; [area-before-dilation.patch](../field-tests/2026-11-26/area-before-dilation.patch) eliminated `99.16%` of FPs (`5,587 -> 47`).
- **Occupancy self-masking**: `84.7%` (`504 / 595`) of Arm C FNs occurred in empty sky because `score_increment = 4.0, mask_threshold = 50.0` triggers after `13` frames (`0.26 s` at 50 fps) during slow flight/hovering. Switching to slow occupancy (`1.0 / 0.2 / 150.0`, `3 s` trigger) raised Recall from `79.63%` to `98.12%` (`R5`) and `99.08%` (`R6`, no missed streak longer than `4` frames).
- **Manual visual audit of residual FPs**: Edge detection is pure background subtraction without semantic classification. Visual inspection confirmed that `50` sky FPs in `R5` are a real fast-moving falling leaf, and `235 / 247` (`95.1%`) of `R5` ground FPs (`563 / 786` in `R6`) are a real pedestrian moving along `y ≈ 917–942` (`t = 25–42 s`). True background-noise FPs in `R5` total only `12` frames (`0.4%`). Because public drone datasets are annotated for drone-only object detectors, scorer FP counts include unlabelled real motion; periodic visual audits are recommended alongside automated scoring.
- **Gold standard and reserve prototype**: **Tuned `R6`** is selected as the current Phase 1 gold standard (`Recall 99.08%`, `Precision 75.44%`, `max 5` rays/frame, `0` frames above 10). An offline open-loop adaptive noise threshold prototype (`|Diff_t| > max(tau_0, k * MaxDilate(sigma_t))`, `sigma_t = 0.995 * sigma_{t-1} + 0.005 * min(|Diff_t|, 15)`) was evaluated across 13 parameter sets (`A1–A13`) and neither improved nor degraded the `R5`/`R6` Pareto frontier on `cam5` because residual FPs are real moving objects rather than stationary clutter. It is recorded as a reserve option for high-clutter scenes and **not adopted** at this stage.

### Phase 2 two-station cross-camera generalization (`cam5 + cam1`, Issue `#73`)

After landing [area-before-dilation.patch](../field-tests/2026-11-26/area-before-dilation.patch) in [detection.rs](../../crates/edge/src/detection.rs), Release Rust `edge` was replayed on `results/eth-d3-cam5-cam1-gop10-20261128` (`8,002` total frames, `4,899` scored frames, `gate_px = 15`, `warmup_s = 20`) using identical parameters for both stations without per-camera tuning ([eth_dataset3_r6.json](../../sim/scenarios/policies/field/eth_dataset3_r6.json) for `R6`, and `minimum_component_area_px2 = 8.0` for `R5`):

| Config / Binary                                        | Scope             | TP / FP / FN               | Recall       | Precision    | F1           | Obs/frame (mean / p95 / max) | `>10` frames | `cv_ms` mean  |
| ------------------------------------------------------ | ----------------- | -------------------------- | ------------ | ------------ | ------------ | ---------------------------- | ------------ | ------------- |
| Stock field (`eth_dataset3_occupancy.json`)            | `eth-d3-cam1`     | `1,809` / `988` / `169`    | `91.46%`     | `64.68%`     | `0.7577`     | `3.054` / `7.0` / `84`       | `118`        | `4.81 ms`     |
| Stock field (`eth_dataset3_occupancy.json`)            | `eth-d3-cam5`     | `2,393` / `5,587` / `528`  | `81.92%`     | `29.99%`     | `0.4390`     | `2.806` / `9.0` / `27`       | `172`        | `3.79 ms`     |
| Stock field (`eth_dataset3_occupancy.json`)            | Aggregate         | `4,202` / `6,575` / `697`  | `85.77%`     | `38.99%`     | `0.5361`     | `2.899` / `9.0` / `84`       | `290`        | `4.17 ms`     |
| Patched Tuned `R5` (`a=8`)                             | `eth-d3-cam1`     | `1,948` / `9` / `30`       | `98.48%`     | `99.54%`     | `0.9901`     | `0.901` / `1.0` / `3`        | `0`          | `3.61 ms`     |
| Patched Tuned `R5` (`a=8`)                             | `eth-d3-cam5`     | `2,866` / `297` / `55`     | `98.12%`     | `90.61%`     | `0.9421`     | `0.811` / `2.0` / `4`        | `0`          | `3.58 ms`     |
| Patched Tuned `R5` (`a=8`)                             | Aggregate         | `4,814` / `306` / `85`     | `98.26%`     | `94.02%`     | `0.9610`     | `0.845` / `1.9` / `4`        | `0`          | `3.60 ms`     |
| **Patched Tuned `R6` (`eth_dataset3_r6.json`, `a=6`)** | **`eth-d3-cam1`** | **`1,963` / `47` / `15`**  | **`99.24%`** | **`97.66%`** | **`0.9845`** | **`0.960` / `1.0` / `4`**    | **`0`**      | **`3.58 ms`** |
| **Patched Tuned `R6` (`eth_dataset3_r6.json`, `a=6`)** | **`eth-d3-cam5`** | **`2,894` / `942` / `27`** | **`99.08%`** | **`75.44%`** | **`0.8566`** | **`0.999` / `2.0` / `5`**    | **`0`**      | **`3.56 ms`** |
| **Patched Tuned `R6` (`eth_dataset3_r6.json`, `a=6`)** | **Aggregate**     | **`4,857` / `989` / `42`** | **`99.14%`** | **`83.08%`** | **`0.9040`** | **`0.984` / `2.0` / `5`**    | **`0`**      | **`3.57 ms`** |

- Both `R6` and `R5` generalized directly from `cam5` (`sonyG`, 50 Hz CFR) to `cam1` (`mate7`, ~30.02 Hz VFR) with zero per-camera tuning, raising `cam1` Recall from `91.46%` to `99.24%` (`R6`) / `98.48%` (`R5`), Precision from `64.68%` to `97.66%` (`R6`) / `99.54%` (`R5`), and eliminating all `>10` candidate frames (`290 -> 0`, max `5` rays/frame for `R6` and `4` for `R5`).
- `cam5` metrics match the Phase 1 single-station runs exactly, confirming deterministic multi-station isolation in Rust `edge`.

### Offline out-of-sample 3D triangulation diagnostic (`cam5 + cam1`, `[80, 180] s`)

With fixed SE(3)-aligned camera centers and camera rotations fitted only on detections outside `[80, 180] s`:

- Out-of-sample reprojection median inside `[80, 180] s`: `cam5` `5.557 px` (`4.556 px` fit outside), `cam1` `5.024 px` (`6.653 px` fit outside).
- Paired observations within `20 ms`: `2,605` of `3,018` visible `cam5` frames (`86.32%` coverage; `2,198` visible `cam1` frames).
- Ray intersection angle: `min 93.85 deg`, `median 123.03 deg`, `max 156.52 deg`.
- Closest ray-to-ray gap: `median 0.149 m`, `p90 0.324 m`, `max 0.560 m`.
- Triangulated midpoint error vs. interpolated RTK truth: **`median 0.234 m`**, `mean 0.261 m`, `p90 0.468 m`, `max 0.630 m`.
