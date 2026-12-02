# Godot Virtual Scene Producer (Optional / Legacy)

This directory contains Layer 3: the optional/legacy Godot 4.7.2 virtual scene generator and static scenario/policy files. It is **not required** to run the core Edge/Center online pipeline (`src/chongming/`, `crates/edge/`, `crates/vswitch/`) or to benchmark on public datasets (`benchmarks/`, `chongming-scorer`).

## Layout

| Path                                       | Purpose                                                                               |
| ------------------------------------------ | ------------------------------------------------------------------------------------- |
| [godot_producer/](godot_producer/)         | Godot 4.7.2 scene generator and `V-Switch Record` peer                                |
| [scenarios/](scenarios/)                   | Scenario definitions, synthetic map/elevation fixtures, and device/fusion policies    |
| [pack_local_asset.py](pack_local_asset.py) | Deterministic `.tar.gz` archive packer for external test assets pinned in `flake.nix` |

## Usage

Recording virtual `Test Scene` packages requires Godot 4.7.2 stable and an OpenGL 3.3 graphics context (or `xvfb-run` with `.#software` on headless Linux). See [Development: Test Scene recording and replay](../docs/development.md#test-scene-recording-and-replay) for recording commands.
