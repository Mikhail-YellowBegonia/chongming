"""Sample and adapt an ETH multi-view Dataset 3 clip into an immutable Test Scene."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from chongming_proto.online import common_pb2, online_pb2
from chongming_proto.truth import truth_pb2
from chongming_scorer.storage import TestSceneWriter, sha256_file

UPSTREAM_REPO = "CenekAlbl/drone-tracking-datasets"
DEFAULT_UPSTREAM_REVISION = "2c857c97be71834d0791ae8ee4984ffb62b7680a"
UPSTREAM_LICENSE = "CC-BY-NC-SA-4.0"

DEFAULT_CALIB_RELPATHS: dict[str, str] = {
    "cam0": "calibration/gopro3/gopro3.json",
    "cam1": "calibration/mate7/mate7.json",
    "cam2": "calibration/mate10/mate10_1.json",
    "cam3": "calibration/sony5n_1440x1080/sony5n_1440x1080.json",
    "cam4": "calibration/sony5100/sony5100.json",
    "cam5": "calibration/sonyG/sonyG_2.json",
}

# PTS-based offsets mapping each camera's ffprobe packet=pts_time onto the cam5 reference clock.
DEFAULT_TIME_OFFSETS_S: dict[str, float] = {
    "cam5": 0.0,
    "cam2": -15.810,
    "cam1": -31.000,
}

# Offline-fitted uniform 5 Hz RTK alignment onto the cam5 reference clock.
DEFAULT_RTK_HZ = 5.0014
DEFAULT_RTK_T0_S = -59.025
DEFAULT_GOP_SIZE = 10


def _find_media_tools() -> tuple[str, str]:
    ffmpeg = shutil.which(os.environ.get("CHONGMING_FFMPEG") or "ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError("FFmpeg is unavailable. Enter the repository Nix environment.")
    ffprobe_candidate = Path(ffmpeg).with_name("ffprobe")
    ffprobe = str(ffprobe_candidate) if ffprobe_candidate.exists() else shutil.which("ffprobe")
    if ffprobe is None:
        raise FileNotFoundError("ffprobe is unavailable. Enter the repository Nix environment.")
    return ffmpeg, ffprobe


def _run_media(command: list[str]) -> str:
    result = subprocess.run(command, check=False, text=True, capture_output=True)
    if result.returncode != 0:
        raise ValueError(f"{Path(command[0]).name} failed: {result.stderr.strip()}")
    return result.stdout


def load_eth_calibration(path: Path) -> dict[str, Any]:
    """Load and validate an ETH camera calibration JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in {path}")
    k_raw = data.get("K-matrix")
    dist_raw = data.get("distCoeff")
    res_raw = data.get("resolution")
    fps_raw = data.get("fps")

    if (
        not isinstance(k_raw, list)
        or len(k_raw) != 3
        or any(not isinstance(row, list) or len(row) != 3 for row in k_raw)
    ):
        raise ValueError(f"Invalid K-matrix in {path}")
    k_values: list[float] = []
    for row in k_raw:
        for entry in row:
            val = float(entry)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite K-matrix value in {path}")
            k_values.append(val)
    if k_values[0] <= 0.0 or k_values[4] <= 0.0:
        raise ValueError(f"Focal lengths must be positive in {path}")

    if not isinstance(dist_raw, list) or len(dist_raw) not in (4, 5):
        raise ValueError(f"Expected 4 or 5 distortion coefficients in {path}")
    dist = [float(x) for x in dist_raw]
    if any(not math.isfinite(x) for x in dist):
        raise ValueError(f"Non-finite distortion coefficients in {path}")
    if len(dist) == 4:
        dist.append(0.0)

    if (
        not isinstance(res_raw, list)
        or len(res_raw) != 2
        or any(type(dim) is not int or dim <= 0 for dim in res_raw)
    ):
        raise ValueError(f"Invalid resolution in {path}")

    if not isinstance(fps_raw, (int, float)) or isinstance(fps_raw, bool):
        raise TypeError(f"Invalid fps in {path}")
    fps = float(fps_raw)
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"Invalid fps in {path}")

    return {
        "matrix_values": k_values,
        "dist_coeff": dist,
        "width_px": int(res_raw[0]),
        "height_px": int(res_raw[1]),
        "fps": fps,
    }


def load_eth_detections(path: Path) -> list[tuple[int, float, float] | None]:
    """Parse ETH detections/camX.txt; (0, 0) entries become None (unlabelled/out-of-FOV)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    entries: list[tuple[int, float, float] | None] = []
    header_checked = False
    for line_num, raw in enumerate(lines, start=1):
        text = raw.strip()
        if not text:
            continue
        parts = re.split(r"[\s,]+", text)
        if not header_checked:
            header_checked = True
            try:
                float(parts[0])
            except ValueError:
                continue
        if len(parts) != 3:
            raise ValueError(f"{path}:{line_num}: expected 3 columns, got {len(parts)}")
        try:
            frame_val = float(parts[0])
            x = float(parts[1])
            y = float(parts[2])
        except ValueError as exc:
            raise ValueError(f"{path}:{line_num}: non-numeric detection entry") from exc
        if not (math.isfinite(frame_val) and math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"{path}:{line_num}: non-finite detection entry")
        expected_frame = len(entries) + 1
        frame_no = round(frame_val)
        if abs(frame_val - expected_frame) > 1e-6 or frame_no != expected_frame:
            raise ValueError(
                f"{path}:{line_num}: expected consecutive frame {expected_frame}, got {frame_val}"
            )
        if x == 0.0 and y == 0.0:
            entries.append(None)
        elif x > 0.0 and y > 0.0:
            entries.append((frame_no, x, y))
        else:
            raise ValueError(f"{path}:{line_num}: invalid pixel coordinates ({x}, {y})")
    if not entries:
        raise ValueError(f"No detection frames found in {path}")
    return entries


def load_eth_rtk(path: Path) -> list[tuple[float, float, float]]:
    """Load 3-column XYZ coordinates from ETH trajectory/rtk.txt."""
    points: list[tuple[float, float, float]] = []
    for line_num, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        parts = re.split(r"[\s,]+", text)
        if len(parts) < 3:
            raise ValueError(f"{path}:{line_num}: expected at least 3 XYZ columns")
        try:
            x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
        except ValueError as exc:
            raise ValueError(f"{path}:{line_num}: non-numeric RTK coordinate") from exc
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise ValueError(f"{path}:{line_num}: non-finite RTK coordinate")
        points.append((x, y, z))
    if not points:
        raise ValueError(f"No RTK trajectory points found in {path}")
    return points


def probe_video_pts(ffprobe_bin: str, video_path: Path) -> tuple[dict[str, Any], list[float]]:
    """Inspect video stream metadata and presentation timestamps via ffprobe."""
    meta = json.loads(
        _run_media(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=width,height,codec_name,avg_frame_rate,nb_read_frames",
                "-of",
                "json",
                str(video_path),
            ]
        )
    )
    streams = meta.get("streams") or []
    if not streams:
        raise ValueError(f"No decodable video stream in {video_path}")
    stream = streams[0]
    frame_count = int(stream.get("nb_read_frames", 0))
    if frame_count <= 0:
        raise ValueError(f"Video contains no frames: {video_path}")

    pts_out = _run_media(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ]
    )
    pts = sorted(
        float(line) for line in pts_out.splitlines() if line.strip() and line.strip() != "N/A"
    )
    if len(pts) != frame_count:
        raise ValueError(
            f"{video_path}: packet PTS count ({len(pts)}) != nb_read_frames ({frame_count})"
        )
    for prev_t, cur_t in pairwise(pts):
        if cur_t <= prev_t:
            raise ValueError(f"{video_path}: non-increasing packet PTS ({prev_t} -> {cur_t})")

    return (
        {
            "width_px": int(stream["width"]),
            "height_px": int(stream["height"]),
            "codec_name": str(stream.get("codec_name", "")),
            "avg_fps": float(Fraction(stream["avg_frame_rate"])),
            "frame_count": frame_count,
        },
        pts,
    )


def build_station_config(
    station_id: str,
    calib: Mapping[str, Any],
    world_frame_id: str,
) -> online_pb2.StationConfig:
    """Build a single-main-camera StationConfig without unverified orientation truth."""
    camera = online_pb2.CameraModel(
        intrinsics=online_pb2.CameraIntrinsics(
            image_width_px=int(calib["width_px"]),
            image_height_px=int(calib["height_px"]),
            matrix_px=common_pb2.Mat3(values=list(calib["matrix_values"])),
        ),
        distortion=online_pb2.CameraDistortion(
            model="brown_conrady",
            coefficients=list(calib["dist_coeff"]),
        ),
    )
    config = online_pb2.StationConfig(
        station_id=station_id,
        config_version="1",
        world_frame_id=world_frame_id,
        main_camera=camera,
    )
    config.config_digest = hashlib.sha256(config.SerializeToString(deterministic=True)).hexdigest()
    return config


def slice_video_exact(
    ffmpeg_bin: str,
    ffprobe_bin: str,
    src_video: Path,
    dst_video: Path,
    start_idx: int,
    end_idx: int,
    nominal_fps: float,
    crf: int,
    gop: int = DEFAULT_GOP_SIZE,
) -> dict[str, Any]:
    """Transcode an exact inclusive 0-based frame slice [start_idx, end_idx] to H.264 MP4."""
    if start_idx < 0 or end_idx < start_idx:
        raise ValueError(f"Invalid frame slice [{start_idx}, {end_idx}]")
    if gop < 1:
        raise ValueError(f"gop must be >= 1, got {gop}")
    expected_frames = end_idx - start_idx + 1
    _ = nominal_fps
    vf_expr = f"select='between(n,{start_idx},{end_idx})',setpts=PTS-STARTPTS"
    _run_media(
        [
            ffmpeg_bin,
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-noautorotate",
            "-i",
            str(src_video.resolve()),
            "-map",
            "0:v:0",
            "-vf",
            vf_expr,
            "-fps_mode",
            "passthrough",
            "-enc_time_base",
            "1:90000",
            "-c:v",
            "libx264",
            "-crf",
            str(crf),
            "-g",
            str(gop),
            "-bf",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-video_track_timescale",
            "90000",
            str(dst_video),
        ]
    )
    meta = json.loads(
        _run_media(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=width,height,avg_frame_rate,nb_read_frames,bit_rate",
                "-of",
                "json",
                str(dst_video),
            ]
        )
    )
    streams = meta.get("streams") or []
    if not streams:
        raise ValueError(f"Sliced video has no video stream: {dst_video}")
    stream = streams[0]
    actual_frames = int(stream.get("nb_read_frames", 0))
    if actual_frames != expected_frames:
        raise ValueError(
            f"Sliced frame count mismatch for {src_video.name}: "
            f"expected {expected_frames}, got {actual_frames}"
        )
    bit_rate = int(stream["bit_rate"]) if stream.get("bit_rate") else 0
    return {
        "width_px": int(stream["width"]),
        "height_px": int(stream["height"]),
        "fps": float(Fraction(stream["avg_frame_rate"])),
        "frame_count": actual_frames,
        "average_bitrate_kbps": round(bit_rate / 1000.0, 2),
    }


def _interpolate_rtk_state(
    rtk_arr: np.ndarray,
    t_common_s: float,
    rtk_hz: float,
    rtk_t0_s: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    n_pts = len(rtk_arr)
    t_end_s = rtk_t0_s + (n_pts - 1) / rtk_hz
    if t_common_s < rtk_t0_s or t_common_s > t_end_s:
        return None
    pos_idx = (t_common_s - rtk_t0_s) * rtk_hz
    i0 = min(n_pts - 2, max(0, math.floor(pos_idx)))
    frac = pos_idx - i0
    pos = (1.0 - frac) * rtk_arr[i0] + frac * rtk_arr[i0 + 1]

    if n_pts >= 2:
        dt = 1.0 / rtk_hz
        vel = (rtk_arr[i0 + 1] - rtk_arr[i0]) / dt
    else:
        vel = np.zeros(3, dtype=np.float64)
    return (
        (float(pos[0]), float(pos[1]), float(pos[2])),
        (float(vel[0]), float(vel[1]), float(vel[2])),
    )


def import_eth_dataset3(
    *,
    dataset_root: Path,
    output: Path,
    cameras: Sequence[str],
    start_s: float = 80.0,
    duration_s: float = 100.0,
    calib_overrides: Mapping[str, Path] | None = None,
    time_offset_overrides: Mapping[str, float] | None = None,
    include_rtk: bool = True,
    rtk_hz: float = DEFAULT_RTK_HZ,
    rtk_t0_s: float = DEFAULT_RTK_T0_S,
    crf: int = 18,
    gop: int = DEFAULT_GOP_SIZE,
    upstream_revision: str = DEFAULT_UPSTREAM_REVISION,
) -> dict[str, Any]:
    """Convert one or more fixed ETH Dataset 3 camera clips into an immutable Test Scene."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Test Scene output already exists: {output}")
    if not cameras:
        raise ValueError("At least one camera must be specified")
    if len(set(cameras)) != len(cameras):
        raise ValueError("Duplicate camera IDs are not allowed")
    if not (math.isfinite(start_s) and math.isfinite(duration_s) and duration_s > 0.0):
        raise ValueError("start_s must be finite and duration_s must be positive")
    if gop < 1:
        raise ValueError("gop must be >= 1")
    if include_rtk and (not math.isfinite(rtk_hz) or rtk_hz <= 0.0 or not math.isfinite(rtk_t0_s)):
        raise ValueError("rtk_hz must be positive and rtk_t0_s must be finite")

    ffmpeg_bin, ffprobe_bin = _find_media_tools()
    calib_overrides = dict(calib_overrides or {})
    time_offset_overrides = dict(time_offset_overrides or {})

    world_frame = "fixposition-f2-enu" if include_rtk else "image-only"
    clock_domain = "eth-d3-cam5-pts-clock"

    rtk_arr: np.ndarray | None = None
    rtk_sha = ""
    if include_rtk:
        rtk_path = dataset_root / "dataset3/trajectory/rtk.txt"
        rtk_pts = load_eth_rtk(rtk_path)
        rtk_arr = np.array(rtk_pts, dtype=np.float64)
        rtk_sha = sha256_file(rtk_path)

    cam_inputs: list[dict[str, Any]] = []
    min_common_s: float | None = None
    max_common_s: float | None = None

    for cam_id in cameras:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", cam_id):
            raise ValueError(f"Invalid camera ID: {cam_id!r}")
        video_rel = f"dataset3/{cam_id}.mp4"
        video_path = dataset_root / video_rel
        det_rel = f"dataset3/detections/{cam_id}.txt"
        det_path = dataset_root / det_rel
        if cam_id in calib_overrides:
            calib_path = calib_overrides[cam_id]
            calib_rel = str(calib_path)
        elif cam_id in DEFAULT_CALIB_RELPATHS:
            calib_rel = DEFAULT_CALIB_RELPATHS[cam_id]
            calib_path = dataset_root / calib_rel
        else:
            raise ValueError(f"No default calibration path for {cam_id}; pass --calib")

        if cam_id in time_offset_overrides:
            offset_s = float(time_offset_overrides[cam_id])
        elif cam_id in DEFAULT_TIME_OFFSETS_S:
            offset_s = DEFAULT_TIME_OFFSETS_S[cam_id]
        else:
            raise ValueError(f"No default time offset for {cam_id}; pass --time-offset")

        for req_path in (video_path, det_path, calib_path):
            if not req_path.is_file():
                raise FileNotFoundError(f"Missing required ETH Dataset 3 file: {req_path}")

        calib = load_eth_calibration(calib_path)
        detections = load_eth_detections(det_path)
        stream_info, pts = probe_video_pts(ffprobe_bin, video_path)

        if (stream_info["width_px"], stream_info["height_px"]) != (
            calib["width_px"],
            calib["height_px"],
        ):
            raise ValueError(
                f"{cam_id}: video dimensions {(stream_info['width_px'], stream_info['height_px'])} "
                f"do not match calibration {(calib['width_px'], calib['height_px'])}"
            )
        if len(detections) != len(pts):
            raise ValueError(
                f"{cam_id}: detection row count ({len(detections)}) != video frames ({len(pts)})"
            )

        t_common = [p + offset_s for p in pts]
        end_s = start_s + duration_s
        selected = [i for i, tc in enumerate(t_common) if start_s - 1e-9 <= tc <= end_s + 1e-9]
        if not selected:
            raise ValueError(
                f"{cam_id}: no frames fall inside [{start_s}, {end_s}] s "
                f"(available common span [{t_common[0]:.2f}, {t_common[-1]:.2f}] s)"
            )
        start_idx, end_idx = selected[0], selected[-1]
        if selected != list(range(start_idx, end_idx + 1)):
            raise ValueError(f"{cam_id}: selected frame indices are not contiguous")

        slice_first_s = t_common[start_idx]
        slice_last_s = t_common[end_idx]
        min_common_s = slice_first_s if min_common_s is None else min(min_common_s, slice_first_s)
        max_common_s = slice_last_s if max_common_s is None else max(max_common_s, slice_last_s)

        station_id = f"eth-d3-{cam_id}"
        config = build_station_config(station_id, calib, world_frame)
        cam_inputs.append(
            {
                "cam_id": cam_id,
                "station_id": station_id,
                "config": config,
                "calib": calib,
                "calib_rel": calib_rel,
                "calib_sha256": sha256_file(calib_path),
                "video_rel": video_rel,
                "video_path": video_path,
                "video_sha256": sha256_file(video_path),
                "det_rel": det_rel,
                "det_sha256": sha256_file(det_path),
                "detections": detections,
                "pts": pts,
                "t_common": t_common,
                "offset_s": offset_s,
                "start_idx": start_idx,
                "end_idx": end_idx,
                "avg_fps": stream_info["avg_fps"],
            }
        )

    assert min_common_s is not None and max_common_s is not None
    start_ns = 0
    end_ns = round((max_common_s - min_common_s) * 1e9)
    targets_meta: dict[str, dict[str, Any]] = {
        "drone-1": {
            "target_class": "hexacopter",
            "label_type": "2d_centroid_plus_optional_rtk",
        }
    }
    if include_rtk:
        targets_meta["drone-1"]["rtk_provenance"] = {
            "source_relpath": "dataset3/trajectory/rtk.txt",
            "source_sha256": rtk_sha,
            "coordinate_frame": "FixPosition F2 GT_ENU",
            "timing_evidence": "offline_fitted_uniform_5hz_no_upstream_timestamps",
            "fitted_rtk_hz": rtk_hz,
            "fitted_rtk_t0_s": rtk_t0_s,
        }

    stations = [item["config"] for item in cam_inputs]
    projections_by_time_ns: dict[int, list[truth_pb2.StationTargetProjection]] = defaultdict(list)
    common_s_by_time_ns: dict[int, float] = {}

    with TemporaryDirectory(prefix="chongming-eth-import-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        with TestSceneWriter(
            output,
            scenario_id=output.name,
            world_frame_id=world_frame,
            clock_domain_id=clock_domain,
            start_time_ns=start_ns,
            end_time_ns=end_ns,
            stations=stations,
            occlusion_mode="unknown",
            targets_meta=targets_meta,
        ) as writer:
            for item in cam_inputs:
                cam_id = item["cam_id"]
                station_id = item["station_id"]
                sliced_mp4 = tmp_root / f"{station_id}-main.mp4"
                slice_meta = slice_video_exact(
                    ffmpeg_bin,
                    ffprobe_bin,
                    item["video_path"],
                    sliced_mp4,
                    item["start_idx"],
                    item["end_idx"],
                    item["avg_fps"],
                    crf,
                    gop=gop,
                )
                relpath = f"video/{station_id}-main.mp4"
                writer.add_video_file(
                    sliced_mp4,
                    relpath,
                    {
                        "station_id": station_id,
                        "camera_role": "main",
                        "codec": "h264",
                        "container": "mp4",
                        "fps": slice_meta["fps"],
                        "frame_count": slice_meta["frame_count"],
                        "width_px": slice_meta["width_px"],
                        "height_px": slice_meta["height_px"],
                        "pixel_format": "yuv420p",
                        "encoded_pixel_format": "yuv420p",
                        "quality": f"crf{crf}",
                        "gop_size": gop,
                        "average_bitrate_kbps": slice_meta["average_bitrate_kbps"],
                        "upstream_repo": UPSTREAM_REPO,
                        "upstream_revision": upstream_revision,
                        "upstream_license": UPSTREAM_LICENSE,
                        "source_cam_id": cam_id,
                        "source_video_relpath": item["video_rel"],
                        "source_video_sha256": item["video_sha256"],
                        "source_detections_relpath": item["det_rel"],
                        "source_detections_sha256": item["det_sha256"],
                        "source_calib_relpath": item["calib_rel"],
                        "source_calib_sha256": item["calib_sha256"],
                        "source_frame_index_start": item["start_idx"],
                        "source_frame_index_end": item["end_idx"],
                        "time_offset_s": item["offset_s"],
                        "timestamp_source": "ffprobe_packet_pts_time",
                        "orientation_status": "not_provided_upstream",
                    },
                )

                session_id = f"{station_id}-{item['video_sha256'][:12]}"
                digest = item["config"].config_digest
                prev_ns: int | None = None
                for local_idx, src_idx in enumerate(range(item["start_idx"], item["end_idx"] + 1)):
                    t_common_s = item["t_common"][src_idx]
                    time_ns = round((t_common_s - min_common_s) * 1e9)
                    if prev_ns is not None and time_ns <= prev_ns:
                        raise ValueError(
                            f"{cam_id}: non-increasing capture time_ns ({prev_ns} -> {time_ns})"
                        )
                    prev_ns = time_ns
                    frame_id = f"{station_id}:src{src_idx + 1}:f{local_idx}"
                    writer.add_frame_index(
                        truth_pb2.FrameIndexEntry(
                            station_id=station_id,
                            station_session_id=session_id,
                            camera_role=common_pb2.CAMERA_ROLE_MAIN,
                            frame_index=local_idx,
                            frame_id=frame_id,
                            station_config_digest=digest,
                            capture_time=common_pb2.CaptureTime(
                                clock_domain_id=clock_domain,
                                exposure_start_ns=time_ns,
                                exposure_end_ns=time_ns,
                                rolling_shutter_model="unknown",
                            ),
                            video_relpath=relpath,
                            width_px=slice_meta["width_px"],
                            height_px=slice_meta["height_px"],
                        )
                    )
                    det = item["detections"][src_idx]
                    if det is not None:
                        _, det_x, det_y = det
                        projections_by_time_ns[time_ns].append(
                            truth_pb2.StationTargetProjection(
                                station_id=station_id,
                                target_id="drone-1",
                                occlusion_status=truth_pb2.OCCLUSION_STATUS_VISIBLE,
                                projected_centroid_px=common_pb2.Vec2(x=det_x, y=det_y),
                                frame_id=frame_id,
                            )
                        )
                        common_s_by_time_ns[time_ns] = t_common_s

            for step_index, time_ns in enumerate(sorted(projections_by_time_ns)):
                targets: list[truth_pb2.TargetTruth] = []
                if include_rtk and rtk_arr is not None:
                    rtk_state = _interpolate_rtk_state(
                        rtk_arr, common_s_by_time_ns[time_ns], rtk_hz, rtk_t0_s
                    )
                    if rtk_state is not None:
                        pos, vel = rtk_state
                        targets.append(
                            truth_pb2.TargetTruth(
                                target_id="drone-1",
                                target_class="hexacopter",
                                position_enu_m=common_pb2.Vec3(x=pos[0], y=pos[1], z=pos[2]),
                                velocity_enu_mps=common_pb2.Vec3(x=vel[0], y=vel[1], z=vel[2]),
                                bounding_radius_m=0.5,
                            )
                        )
                writer.add_truth_frame(
                    truth_pb2.TruthFrame(
                        world_frame_id=world_frame,
                        experiment_time_ns=time_ns,
                        step_index=step_index,
                        targets=targets,
                        projections=projections_by_time_ns[time_ns],
                    )
                )
            return writer.finalize()


def _parse_key_value_args(raw_items: Sequence[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in raw_items:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE argument, got {item!r}")
        key, value = item.split("=", 1)
        parsed[key.strip()] = value.strip()
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera", dest="cameras", action="append", required=True)
    parser.add_argument("--start-s", type=float, default=80.0)
    parser.add_argument("--duration-s", type=float, default=100.0)
    parser.add_argument("--calib", action="append", default=[])
    parser.add_argument("--time-offset", action="append", default=[])
    parser.add_argument("--no-rtk", action="store_true")
    parser.add_argument("--rtk-hz", type=float, default=DEFAULT_RTK_HZ)
    parser.add_argument("--rtk-t0-s", type=float, default=DEFAULT_RTK_T0_S)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--gop", type=int, default=DEFAULT_GOP_SIZE)
    parser.add_argument("--upstream-revision", default=DEFAULT_UPSTREAM_REVISION)
    args = parser.parse_args(argv)

    try:
        calib_map = {k: Path(v) for k, v in _parse_key_value_args(args.calib).items()}
        offset_map = {k: float(v) for k, v in _parse_key_value_args(args.time_offset).items()}
        manifest = import_eth_dataset3(
            dataset_root=args.dataset_root,
            output=args.output,
            cameras=args.cameras,
            start_s=args.start_s,
            duration_s=args.duration_s,
            calib_overrides=calib_map,
            time_offset_overrides=offset_map,
            include_rtk=not args.no_rtk,
            rtk_hz=args.rtk_hz,
            rtk_t0_s=args.rtk_t0_s,
            crf=args.crf,
            gop=args.gop,
            upstream_revision=args.upstream_revision,
        )
    except (OSError, TypeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    tracks = manifest["video"]
    summary = ", ".join(f"{meta['station_id']}:{meta['frame_count']}f" for meta in tracks.values())
    print(f"Imported ETH Dataset 3 ({summary}) into {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
