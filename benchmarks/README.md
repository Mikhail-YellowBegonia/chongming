# Open Benchmark Layer

This directory contains the Layer 2 evaluation harness, spatial competitor baselines, and dataset importers. Independent package verification and scoring live in [src/chongming_scorer/](../src/chongming_scorer/) (`chongming-scorer`).

## Layout

| Path                                                 | Purpose                                                                                              |
| ---------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| [benchmark_suite.py](benchmark_suite.py)             | 5-axis Planar-Only (2D) and Spatial-Only (3D) optical benchmark harness                              |
| [spatial_baselines/](spatial_baselines/)             | Drop-in 3D competitor trackers (`EpipolarHungarianBAKalman`, `TriangulateJPDA3D`, `RansacRayVoting`) |
| [importers/](importers/)                             | Dataset and recording importers producing immutable `Test Scene` and `Run Output` packages           |
| [../src/chongming_scorer/](../src/chongming_scorer/) | Independent `Test Scene` / `Run Output` verifier and offline/online scorer (`chongming-scorer`)      |

## Importers

- [importers/import_dpjait.py](importers/import_dpjait.py): Synchronized 4-camera DPJAIT sequence with 3D Vicon truth.
- [importers/import_eth_dataset3.py](importers/import_eth_dataset3.py): ETH multi-view Dataset 3 clip sampler and adapter.
- [importers/import_multicam_uav.py](importers/import_multicam_uav.py): Synchronized 4-camera MultiCamUAVLocalization importer.
- [importers/import_mac_recording.py](importers/import_mac_recording.py): Single-station Mac recording importer (uses `scripts/rtk_calibrate.py` intrinsics loader).
- [importers/convert_legacy_recording.py](importers/convert_legacy_recording.py): One-way converter from legacy JSONL recordings/outputs.

## Protocol and Commands

See [Benchmark Specification](../docs/benchmark-spec.md) for the 5-axis evaluation protocol (Recall, Precision/FP buckets, Compute, Latency, and Normalized Observation Difficulty $d_{\text{eff}}$) and [Algorithm evaluation](../docs/algorithm-evaluation.md) for scoring rules.

```sh
uv run --frozen python benchmarks/benchmark_suite.py --help
uv run --frozen chongming-scorer --help
```
