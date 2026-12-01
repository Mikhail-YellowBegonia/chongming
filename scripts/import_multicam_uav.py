"""Import a synchronized 4-camera MultiCamUAVLocalization slice into an immutable Test Scene."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
from datetime import datetime
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from chongming_proto.online import common_pb2, online_pb2
from chongming_proto.truth import truth_pb2
from chongming_scorer.storage import TestSceneWriter, sha256_file

UPSTREAM_REPO = "axelcerin/MultiCamUAVLocalization"
DEFAULT_UPSTREAM_REVISION = "04d6fbe734085a57dcdb59305e8015d399be7bb1"
UPSTREAM_LICENSE = "Apache-2.0"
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


def load_intrinsics_csv(path: Path) -> dict[str, Any]:
    """Load shared camera intrinsics from fieldCalibrationResults/cameraParams.csv."""
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"No rows in {path}")
    row = rows[-1]
    fx = float(row["fx"])
    fy = float(row["fy"])
    cx = float(row["cx"])
    cy = float(row["cy"])
    dist = [float(row[k]) for k in ("dist_k1", "dist_k2", "dist_p1", "dist_p2", "dist_k3")]
    if not (fx > 0.0 and fy > 0.0 and all(math.isfinite(x) for x in (fx, fy, cx, cy, *dist))):
        raise ValueError(f"Invalid intrinsics in {path}")
    return {
        "matrix_values": [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0],
        "dist_coeff": dist,
    }


def load_extrinsics_npz(path: Path) -> tuple[list[float], list[float]]:
    """Load (position_enu_m, rotation_enu_from_main_rowmajor) from extrinsics_camX.npz.

    Upstream stores `rotation` as R_cw (world -> OpenCV camera) and `position` as camera
    optical center in world coordinates. Chongming expects R_wc = R_cw^T.
    """
    data = np.load(path)
    r_cw = np.asarray(data["rotation"], dtype=np.float64).reshape(3, 3)
    pos = np.asarray(data["position"], dtype=np.float64).reshape(3)
    if not (np.isfinite(r_cw).all() and np.isfinite(pos).all()):
        raise ValueError(f"Non-finite extrinsics in {path}")
    r_wc = r_cw.T
    if not np.allclose(r_wc.T @ r_wc, np.eye(3), atol=1e-9) or not math.isclose(
        float(np.linalg.det(r_wc)), 1.0, abs_tol=1e-9
    ):
        raise ValueError(f"Extrinsic rotation is not a proper rotation in {path}")
    return [float(x) for x in pos], [float(x) for x in r_wc.reshape(9)]


def load_timestamps_csv(path: Path) -> list[float]:
    """Load per-frame Unix timestamps (seconds) from timeData.csv."""
    times: list[float] = []
    with path.open(encoding="utf-8") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            frame_no = int(row["frame"])
            if frame_no != idx:
                raise ValueError(f"{path}: expected frame {idx}, got {frame_no}")
            dt = datetime.fromisoformat(row["timeStamp"].strip())
            times.append(dt.timestamp())
    if not times:
        raise ValueError(f"No timestamps in {path}")
    for prev_t, cur_t in pairwise(times):
        if cur_t <= prev_t:
            raise ValueError(f"{path}: non-increasing timestamps ({prev_t} -> {cur_t})")
    return times


def probe_video_stream(ffprobe_bin: str, video_path: Path) -> dict[str, Any]:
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
        raise ValueError(f"No video stream in {video_path}")
    s = streams[0]
    return {
        "width_px": int(s["width"]),
        "height_px": int(s["height"]),
        "frame_count": int(s["nb_read_frames"]),
        "avg_fps": float(Fraction(s["avg_frame_rate"])),
    }


def slice_video_exact(
    ffmpeg_bin: str,
    ffprobe_bin: str,
    src_video: Path,
    dst_video: Path,
    start_idx: int,
    end_idx: int,
    crf: int,
    gop: int,
) -> dict[str, Any]:
    expected_frames = end_idx - start_idx + 1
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
    info = probe_video_stream(ffprobe_bin, dst_video)
    if info["frame_count"] != expected_frames:
        raise ValueError(
            f"Sliced frame count mismatch for {src_video}: expected {expected_frames}, got {info['frame_count']}"
        )
    return info


def build_station_config(
    station_id: str,
    width_px: int,
    height_px: int,
    intrinsics: dict[str, Any],
    pos_enu: list[float],
    rot_enu_from_main: list[float],
    world_frame_id: str,
) -> online_pb2.StationConfig:
    camera = online_pb2.CameraModel(
        intrinsics=online_pb2.CameraIntrinsics(
            image_width_px=width_px,
            image_height_px=height_px,
            matrix_px=common_pb2.Mat3(values=list(intrinsics["matrix_values"])),
        ),
        distortion=online_pb2.CameraDistortion(
            model="brown_conrady",
            coefficients=list(intrinsics["dist_coeff"]),
        ),
    )
    identity = common_pb2.Mat3(values=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    zero3 = common_pb2.Mat3(values=[0.0] * 9)
    config = online_pb2.StationConfig(
        station_id=station_id,
        config_version="1",
        world_frame_id=world_frame_id,
        geodetic_anchor=online_pb2.GeodeticAnchor(
            anchor_id="multicam-uav-local-origin",
            datum="local",
            datum_epoch="2026",
            latitude_deg=0.0,
            longitude_deg=0.0,
            height_m=0.0,
            height_reference="local_charuco_plane",
        ),
        main_camera_position_enu_m=common_pb2.Vec3(x=pos_enu[0], y=pos_enu[1], z=pos_enu[2]),
        baseline_orientation_enu_from_main=common_pb2.Mat3(values=rot_enu_from_main),
        main_camera=camera,
        auxiliary_camera=camera,
        fixed_rotation_aux_from_main=identity,
        reference_scene_version="static-baseline-v1",
        installation_uncertainty=online_pb2.InstallationUncertainty(
            state_ref=online_pb2.InstallationStateRef(
                station_id=station_id,
                config_digest="",
                state_version="1",
            ),
            position_covariance_enu_m2=zero3,
            orientation_covariance_enu_rad2=zero3,
            fixed_extrinsic_covariance_aux_rad2=zero3,
            measurement_source="charuco_static_calibration",
        ),
    )
    digest = hashlib.sha256(config.SerializeToString(deterministic=True)).hexdigest()
    config.config_digest = digest
    config.installation_uncertainty.state_ref.config_digest = digest
    return config


def import_multicam_uav(
    *,
    repo_root: Path,
    extracted_root: Path,
    output: Path,
    set_a: str = "videoSet1",
    set_b: str = "videoSet1B",
    start_s: float = 0.0,
    duration_s: float = 60.0,
    crf: int = 20,
    gop: int = DEFAULT_GOP_SIZE,
) -> dict[str, Any]:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    ffmpeg_bin, ffprobe_bin = _find_media_tools()

    intr_path = repo_root / "fieldCalibrationResults/cameraParams.csv"
    intrinsics = load_intrinsics_csv(intr_path)
    world_frame = "multicam-uav-charuco-world"
    clock_domain = "multicam-uav-ntp-clock"

    ts_a = load_timestamps_csv(extracted_root / set_a / "timeData.csv")
    ts_b = load_timestamps_csv(extracted_root / set_b / "timeData.csv")
    overlap_start = max(ts_a[0], ts_b[0])
    overlap_end = min(ts_a[-1], ts_b[-1])
    win_start = overlap_start + start_s
    win_end = win_start + duration_s
    if win_start < overlap_start - 1e-6 or win_end > overlap_end + 1e-6:
        raise ValueError(
            f"Requested [{start_s}, {start_s + duration_s}] s exceeds overlap span "
            f"[0.0, {overlap_end - overlap_start:.2f}] s"
        )

    cam_specs = [
        ("mcuav-s0-cam0", set_a, 0, ts_a),
        ("mcuav-s0-cam1", set_a, 1, ts_a),
        ("mcuav-s1-cam0", set_b, 0, ts_b),
        ("mcuav-s1-cam1", set_b, 1, ts_b),
    ]

    cam_inputs: list[dict[str, Any]] = []
    min_t: float | None = None
    max_t: float | None = None

    for station_id, vs_name, cam_idx, ts in cam_specs:
        vs_dir = extracted_root / vs_name
        video_path = vs_dir / f"output_cam_{cam_idx}.avi"
        ext_path = vs_dir / f"extrinsics_cam{cam_idx}.npz"
        stream_info = probe_video_stream(ffprobe_bin, video_path)
        if stream_info["frame_count"] != len(ts):
            raise ValueError(
                f"{station_id}: video frames ({stream_info['frame_count']}) != timestamps ({len(ts)})"
            )
        pos_enu, rot_wc = load_extrinsics_npz(ext_path)
        selected = [i for i, t in enumerate(ts) if win_start - 1e-9 <= t <= win_end + 1e-9]
        if not selected:
            raise ValueError(f"{station_id}: no frames in requested window")
        start_idx, end_idx = selected[0], selected[-1]
        min_t = ts[start_idx] if min_t is None else min(min_t, ts[start_idx])
        max_t = ts[end_idx] if max_t is None else max(max_t, ts[end_idx])
        config = build_station_config(
            station_id,
            stream_info["width_px"],
            stream_info["height_px"],
            intrinsics,
            pos_enu,
            rot_wc,
            world_frame,
        )
        cam_inputs.append(
            {
                "station_id": station_id,
                "config": config,
                "video_path": video_path,
                "video_sha256": sha256_file(video_path),
                "ts": ts,
                "start_idx": start_idx,
                "end_idx": end_idx,
            }
        )

    assert min_t is not None and max_t is not None
    start_ns = 0
    end_ns = round((max_t - min_t) * 1e9)

    with TemporaryDirectory(prefix="chongming-mcuav-import-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        with TestSceneWriter(
            output,
            scenario_id=output.name,
            world_frame_id=world_frame,
            clock_domain_id=clock_domain,
            start_time_ns=start_ns,
            end_time_ns=end_ns,
            stations=[c["config"] for c in cam_inputs],
            occlusion_mode="unknown",
            targets_meta={},
        ) as writer:
            for item in cam_inputs:
                sid = item["station_id"]
                sliced_mp4 = tmp_root / f"{sid}-main.mp4"
                slice_meta = slice_video_exact(
                    ffmpeg_bin,
                    ffprobe_bin,
                    item["video_path"],
                    sliced_mp4,
                    item["start_idx"],
                    item["end_idx"],
                    crf,
                    gop,
                )
                relpath = f"video/{sid}-main.mp4"
                writer.add_video_file(
                    sliced_mp4,
                    relpath,
                    {
                        "station_id": sid,
                        "camera_role": "main",
                        "codec": "h264",
                        "container": "mp4",
                        "fps": slice_meta["avg_fps"],
                        "frame_count": slice_meta["frame_count"],
                        "width_px": slice_meta["width_px"],
                        "height_px": slice_meta["height_px"],
                        "pixel_format": "yuv420p",
                        "encoded_pixel_format": "yuv420p",
                        "quality": f"crf{crf}",
                        "gop_size": gop,
                        "upstream_repo": UPSTREAM_REPO,
                        "upstream_revision": DEFAULT_UPSTREAM_REVISION,
                        "upstream_license": UPSTREAM_LICENSE,
                        "orientation_status": "static_charuco_extrinsics_provided_upstream",
                    },
                )
                session_id = f"{sid}-{item['video_sha256'][:12]}"
                digest = item["config"].config_digest
                for local_idx, src_idx in enumerate(range(item["start_idx"], item["end_idx"] + 1)):
                    time_ns = round((item["ts"][src_idx] - min_t) * 1e9)
                    writer.add_frame_index(
                        truth_pb2.FrameIndexEntry(
                            station_id=sid,
                            station_session_id=session_id,
                            camera_role=common_pb2.CAMERA_ROLE_MAIN,
                            frame_index=local_idx,
                            frame_id=f"{sid}:src{src_idx}:f{local_idx}",
                            station_config_digest=digest,
                            capture_time=common_pb2.CaptureTime(
                                clock_domain_id=clock_domain,
                                exposure_start_ns=time_ns,
                                exposure_end_ns=time_ns,
                                clock_uncertainty_ns=0,
                                rolling_shutter_model="none",
                            ),
                            video_relpath=relpath,
                            width_px=slice_meta["width_px"],
                            height_px=slice_meta["height_px"],
                        )
                    )
            return writer.finalize()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--extracted-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-s", type=float, default=0.0)
    parser.add_argument("--duration-s", type=float, default=60.0)
    parser.add_argument("--crf", type=int, default=20)
    parser.add_argument("--gop", type=int, default=DEFAULT_GOP_SIZE)
    args = parser.parse_args()
    manifest = import_multicam_uav(
        repo_root=args.repo_root,
        extracted_root=args.extracted_root,
        output=args.output,
        start_s=args.start_s,
        duration_s=args.duration_s,
        crf=args.crf,
        gop=args.gop,
    )
    summary = ", ".join(
        f"{m['station_id']}:{m['frame_count']}f" for m in manifest["video"].values()
    )
    print(f"Imported MultiCamUAVLocalization ({summary}) into {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
