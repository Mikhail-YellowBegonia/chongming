"""Import a synchronized 4-camera DPJAIT real sequence into an immutable Test Scene with 3D Vicon truth."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
import numpy as np

from chongming_proto.online import common_pb2, online_pb2
from chongming_proto.truth import truth_pb2
from chongming_scorer.storage import TestSceneWriter, sha256_file

UPSTREAM_DOI = "10.5281/zenodo.14748573"
UPSTREAM_LICENSE = "CC-BY-4.0"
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


def read_c3d_centroid_m(path: Path) -> tuple[float, np.ndarray]:
    """Read a Vicon C3D file and return (frame_rate_hz, marker_centroid_m[N, 3])."""
    buf = path.read_bytes()
    if len(buf) < 512:
        raise ValueError(f"C3D file too short: {path}")
    n_points = struct.unpack_from("<H", buf, 2)[0]
    n_analog_per_frame = struct.unpack_from("<H", buf, 4)[0]
    first_frame = struct.unpack_from("<H", buf, 6)[0]
    last_frame = struct.unpack_from("<H", buf, 8)[0]
    scale = struct.unpack_from("<f", buf, 12)[0]
    data_start_block = struct.unpack_from("<H", buf, 16)[0]
    frame_rate = float(struct.unpack_from("<f", buf, 20)[0])
    if n_points <= 0 or last_frame < first_frame or frame_rate <= 0.0:
        raise ValueError(f"Invalid C3D header in {path}")

    offset = (data_start_block - 1) * 512
    n_frames = last_frame - first_frame + 1
    pts = np.full((n_frames, n_points, 3), np.nan, dtype=np.float64)
    is_float = scale < 0.0
    for f in range(n_frames):
        for p in range(n_points):
            if is_float:
                x, y, z, resid = struct.unpack_from("<4f", buf, offset)
                offset += 16
                if resid >= 0.0:
                    pts[f, p] = (x, y, z)
            else:
                x, y, z, resid = struct.unpack_from("<4h", buf, offset)
                offset += 8
                if resid >= 0:
                    pts[f, p] = (x * scale, y * scale, z * scale)
        offset += n_analog_per_frame * (4 if is_float else 2)

    centroids_m = np.nanmean(pts, axis=1) / 1000.0
    return frame_rate, centroids_m


def _read_c3d_point_labels(buf: bytes) -> list[str]:
    param_start = (buf[0] - 1) * 512
    if param_start + 4 >= len(buf):
        return []
    off = param_start + 4
    groups: dict[int, str] = {}
    while off < len(buf) - 4:
        name_len = struct.unpack_from("<b", buf, off)[0]
        gid = struct.unpack_from("<b", buf, off + 1)[0]
        if name_len == 0 or gid == 0:
            break
        nlen = abs(name_len)
        name = buf[off + 2 : off + 2 + nlen].decode("latin1", errors="replace").strip()
        next_rel = struct.unpack_from("<H", buf, off + 2 + nlen)[0]
        if gid < 0:
            groups[-gid] = name
        elif groups.get(gid) == "POINT" and name == "LABELS":
            poff = off + 2 + nlen + 2
            dtype = struct.unpack_from("<b", buf, poff)[0]
            ndims = buf[poff + 1]
            dims = list(buf[poff + 2 : poff + 2 + ndims])
            doff = poff + 2 + ndims
            if dtype == -1 and len(dims) == 2:
                char_len, count = dims
                return [
                    buf[doff + i * char_len : doff + (i + 1) * char_len]
                    .decode("latin1", errors="replace")
                    .strip()
                    for i in range(count)
                ]
        if next_rel == 0:
            break
        off = off + 2 + nlen + next_rel
    return []


def read_c3d_targets_m(path: Path) -> tuple[float, dict[str, np.ndarray]]:
    """Read a Vicon C3D file and return (frame_rate_hz, {target_id: centroid_m[N, 3]})."""
    buf = path.read_bytes()
    if len(buf) < 512:
        raise ValueError(f"C3D file too short: {path}")
    n_points = struct.unpack_from("<H", buf, 2)[0]
    n_analog_per_frame = struct.unpack_from("<H", buf, 4)[0]
    first_frame = struct.unpack_from("<H", buf, 6)[0]
    last_frame = struct.unpack_from("<H", buf, 8)[0]
    scale = struct.unpack_from("<f", buf, 12)[0]
    data_start_block = struct.unpack_from("<H", buf, 16)[0]
    frame_rate = float(struct.unpack_from("<f", buf, 20)[0])
    if n_points <= 0 or last_frame < first_frame or frame_rate <= 0.0:
        raise ValueError(f"Invalid C3D header in {path}")

    offset = (data_start_block - 1) * 512
    n_frames = last_frame - first_frame + 1
    pts = np.full((n_frames, n_points, 3), np.nan, dtype=np.float64)
    is_float = scale < 0.0
    for f in range(n_frames):
        for p in range(n_points):
            if is_float:
                x, y, z, resid = struct.unpack_from("<4f", buf, offset)
                offset += 16
                if resid >= 0.0:
                    pts[f, p] = (x, y, z)
            else:
                x, y, z, resid = struct.unpack_from("<4h", buf, offset)
                offset += 8
                if resid >= 0:
                    pts[f, p] = (x * scale, y * scale, z * scale)
        offset += n_analog_per_frame * (4 if is_float else 2)

    labels = _read_c3d_point_labels(buf)
    subj_map: dict[str, list[int]] = {}
    if len(labels) >= n_points and any(":" in lb for lb in labels[:n_points]):
        for idx, lb in enumerate(labels[:n_points]):
            subj = lb.split(":", 1)[0].strip() or "drone-1"
            subj_map.setdefault(subj, []).append(idx)
    if len(subj_map) <= 1:
        with np.errstate(invalid="ignore"):
            return frame_rate, {"drone-1": np.nanmean(pts, axis=1) / 1000.0}
    targets: dict[str, np.ndarray] = {}
    for target_idx, (_, idxs) in enumerate(subj_map.items(), start=1):
        with np.errstate(invalid="ignore"):
            targets[f"drone-{target_idx}"] = np.nanmean(pts[:, idxs, :], axis=1) / 1000.0
    return frame_rate, targets


def load_dpjait_calibration(path: Path) -> list[dict[str, Any]]:
    """Parse DPJAIT cameras_calibration.csv (semicolon-delimited, mm / Rodrigues rad)."""
    cams: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter=";"):
            cid = row["cam_name"].strip()
            tvec_mm = np.array(
                [float(row["cam_x[mm]"]), float(row["cam_y[mm]"]), float(row["cam_z[mm]"])],
                dtype=np.float64,
            )
            rvec = np.array(
                [
                    float(row["cam_or_x[rad]"]),
                    float(row["cam_or_y[rad]"]),
                    float(row["cam_or_z[rad]"]),
                ],
                dtype=np.float64,
            )
            fl = float(row["focal_length"])
            cx = float(row["cx"])
            cy = float(row["cy"])
            dist = [float(row[f"coeff_{i}"]) for i in range(1, 5)] + [0.0]
            if not (
                fl > 0.0
                and np.isfinite(tvec_mm).all()
                and np.isfinite(rvec).all()
                and all(math.isfinite(v) for v in (cx, cy, *dist))
            ):
                raise ValueError(f"Invalid calibration row for {cid} in {path}")
            r_cw, _ = cv2.Rodrigues(rvec)
            r_wc = r_cw.T
            cam_pos_m = (-r_wc @ tvec_mm) / 1000.0
            cams.append(
                {
                    "cam_id": cid,
                    "tvec_mm": tvec_mm,
                    "rvec": rvec,
                    "pos_m": [float(v) for v in cam_pos_m],
                    "rot_wc": [float(v) for v in r_wc.reshape(9)],
                    "matrix_values": [fl, 0.0, cx, 0.0, fl, cy, 0.0, 0.0, 1.0],
                    "dist_coeff": dist,
                }
            )
    if not cams:
        raise ValueError(f"No camera calibration rows in {path}")
    return cams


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
    cam: dict[str, Any],
    world_frame_id: str,
) -> online_pb2.StationConfig:
    camera = online_pb2.CameraModel(
        intrinsics=online_pb2.CameraIntrinsics(
            image_width_px=width_px,
            image_height_px=height_px,
            matrix_px=common_pb2.Mat3(values=list(cam["matrix_values"])),
        ),
        distortion=online_pb2.CameraDistortion(
            model="brown_conrady",
            coefficients=list(cam["dist_coeff"]),
        ),
    )
    identity = common_pb2.Mat3(values=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    zero3 = common_pb2.Mat3(values=[0.0] * 9)
    config = online_pb2.StationConfig(
        station_id=station_id,
        config_version="1",
        world_frame_id=world_frame_id,
        geodetic_anchor=online_pb2.GeodeticAnchor(
            anchor_id="dpjait-hml-vicon-origin",
            datum="local",
            datum_epoch="2025",
            latitude_deg=0.0,
            longitude_deg=0.0,
            height_m=0.0,
            height_reference="vicon_lab_floor",
        ),
        main_camera_position_enu_m=common_pb2.Vec3(
            x=cam["pos_m"][0], y=cam["pos_m"][1], z=cam["pos_m"][2]
        ),
        baseline_orientation_enu_from_main=common_pb2.Mat3(values=list(cam["rot_wc"])),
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
            measurement_source="vicon_static_calibration",
        ),
    )
    digest = hashlib.sha256(config.SerializeToString(deterministic=True)).hexdigest()
    config.config_digest = digest
    config.installation_uncertainty.state_ref.config_digest = digest
    return config


def import_dpjait_sequence(
    *,
    seq_dir: Path,
    output: Path,
    start_s: float = 0.0,
    duration_s: float = 30.0,
    crf: int = 20,
    gop: int = DEFAULT_GOP_SIZE,
) -> dict[str, Any]:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    ffmpeg_bin, ffprobe_bin = _find_media_tools()

    seq_name = seq_dir.name
    calib_path = seq_dir / "cameras_calibration.csv"
    c3d_path = seq_dir / f"{seq_name}.c3d"
    if not c3d_path.is_file():
        c3d_candidates = sorted(seq_dir.glob("*.c3d"))
        if len(c3d_candidates) != 1:
            raise FileNotFoundError(f"Expected 1 C3D file in {seq_dir}, found {c3d_candidates}")
        c3d_path = c3d_candidates[0]
    cams = load_dpjait_calibration(calib_path)
    vicon_hz, targets_centroids_m = read_c3d_targets_m(c3d_path)

    world_frame = "dpjait-vicon-world"
    clock_domain = "dpjait-vicon-25hz-clock"

    cam_inputs: list[dict[str, Any]] = []
    fps_ref: float | None = None
    frame_count_ref: int | None = None

    for cam in cams:
        cid = cam["cam_id"]
        video_path = seq_dir / f"{cid}.avi"
        if not video_path.is_file():
            raise FileNotFoundError(f"Missing video: {video_path}")
        info = probe_video_stream(ffprobe_bin, video_path)
        if fps_ref is None:
            fps_ref = info["avg_fps"]
            frame_count_ref = info["frame_count"]
        else:
            if abs(info["avg_fps"] - fps_ref) > 1e-3 or info["frame_count"] != frame_count_ref:
                raise ValueError(f"Mismatched video stream for {cid}: {info}")
        station_id = f"dpjait-{seq_name.lower()}-{cid}"
        config = build_station_config(
            station_id, info["width_px"], info["height_px"], cam, world_frame
        )
        cam_inputs.append(
            {
                "cam": cam,
                "station_id": station_id,
                "config": config,
                "video_path": video_path,
                "video_sha256": sha256_file(video_path),
                "width_px": info["width_px"],
                "height_px": info["height_px"],
            }
        )

    assert fps_ref is not None and frame_count_ref is not None
    vicon_step = round(vicon_hz / fps_ref)
    if vicon_step < 1:
        raise ValueError(f"Invalid Vicon/video rate ratio: {vicon_hz}/{fps_ref}")

    start_idx = max(0, round(start_s * fps_ref))
    end_idx = min(frame_count_ref - 1, round((start_s + duration_s) * fps_ref) - 1)
    if end_idx < start_idx:
        raise ValueError(f"Empty frame slice [{start_idx}, {end_idx}]")
    dt_ns = round(1e9 / fps_ref)
    n_out = end_idx - start_idx + 1
    end_ns = (n_out - 1) * dt_ns

    c3d_sha256 = sha256_file(c3d_path)
    targets_meta = {
        target_id: {
            "target_class": "quadcopter",
            "label_type": "vicon_c3d_marker_centroid_3d",
            "source_c3d": c3d_path.name,
            "source_c3d_sha256": c3d_sha256,
        }
        for target_id in targets_centroids_m
    }

    with TemporaryDirectory(prefix="chongming-dpjait-import-") as tmp_dir:
        tmp_root = Path(tmp_dir)
        with TestSceneWriter(
            output,
            scenario_id=output.name,
            world_frame_id=world_frame,
            clock_domain_id=clock_domain,
            start_time_ns=0,
            end_time_ns=end_ns,
            stations=[c["config"] for c in cam_inputs],
            occlusion_mode="unknown",
            targets_meta=targets_meta,
        ) as writer:
            frame_ids_by_local: list[dict[str, str]] = [{} for _ in range(n_out)]
            for item in cam_inputs:
                sid = item["station_id"]
                sliced_mp4 = tmp_root / f"{sid}-main.mp4"
                slice_meta = slice_video_exact(
                    ffmpeg_bin,
                    ffprobe_bin,
                    item["video_path"],
                    sliced_mp4,
                    start_idx,
                    end_idx,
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
                        "upstream_doi": UPSTREAM_DOI,
                        "upstream_license": UPSTREAM_LICENSE,
                        "sequence_name": seq_name,
                        "orientation_status": "vicon_static_extrinsics_provided_upstream",
                    },
                )
                session_id = f"{sid}-{item['video_sha256'][:12]}"
                digest = item["config"].config_digest
                for local_idx, src_idx in enumerate(range(start_idx, end_idx + 1)):
                    time_ns = local_idx * dt_ns
                    fid = f"{sid}:src{src_idx}:f{local_idx}"
                    frame_ids_by_local[local_idx][sid] = fid
                    writer.add_frame_index(
                        truth_pb2.FrameIndexEntry(
                            station_id=sid,
                            station_session_id=session_id,
                            camera_role=common_pb2.CAMERA_ROLE_MAIN,
                            frame_index=local_idx,
                            frame_id=fid,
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

            # Write synchronized 25 Hz TruthFrames with Vicon 3D targets + camera 2D projections
            for local_idx, src_idx in enumerate(range(start_idx, end_idx + 1)):
                time_ns = local_idx * dt_ns
                cf = src_idx * vicon_step
                targets: list[truth_pb2.TargetTruth] = []
                projections: list[truth_pb2.StationTargetProjection] = []
                for target_id, centroids_m in targets_centroids_m.items():
                    if cf < len(centroids_m) and np.isfinite(centroids_m[cf]).all():
                        pos = centroids_m[cf]
                        if (
                            cf + vicon_step < len(centroids_m)
                            and np.isfinite(centroids_m[cf + vicon_step]).all()
                        ):
                            vel = (centroids_m[cf + vicon_step] - pos) * fps_ref
                        elif (
                            cf - vicon_step >= 0 and np.isfinite(centroids_m[cf - vicon_step]).all()
                        ):
                            vel = (pos - centroids_m[cf - vicon_step]) * fps_ref
                        else:
                            vel = np.zeros(3, dtype=np.float64)
                        targets.append(
                            truth_pb2.TargetTruth(
                                target_id=target_id,
                                target_class="quadcopter",
                                position_enu_m=common_pb2.Vec3(
                                    x=float(pos[0]), y=float(pos[1]), z=float(pos[2])
                                ),
                                velocity_enu_mps=common_pb2.Vec3(
                                    x=float(vel[0]), y=float(vel[1]), z=float(vel[2])
                                ),
                                bounding_radius_m=0.25,
                                body_aabb_diagonal_m=0.5,
                            )
                        )
                        pos_mm = (pos * 1000.0).reshape(1, 1, 3)
                        for item in cam_inputs:
                            cam = item["cam"]
                            sid = item["station_id"]
                            k_mat = np.asarray(cam["matrix_values"], dtype=np.float64).reshape(3, 3)
                            dist = np.asarray(cam["dist_coeff"], dtype=np.float64)
                            proj, _ = cv2.projectPoints(
                                pos_mm, cam["rvec"], cam["tvec_mm"], k_mat, dist
                            )
                            px, py = float(proj[0, 0, 0]), float(proj[0, 0, 1])
                            in_fov = 0.0 <= px < item["width_px"] and 0.0 <= py < item["height_px"]
                            cam_pos = np.asarray(cam["pos_m"], dtype=np.float64)
                            rng = float(np.linalg.norm(pos - cam_pos))
                            projections.append(
                                truth_pb2.StationTargetProjection(
                                    station_id=sid,
                                    target_id=target_id,
                                    occlusion_status=(
                                        truth_pb2.OCCLUSION_STATUS_VISIBLE
                                        if in_fov
                                        else truth_pb2.OCCLUSION_STATUS_OUT_OF_FOV
                                    ),
                                    projected_centroid_px=common_pb2.Vec2(x=px, y=py)
                                    if in_fov
                                    else None,
                                    range_m=rng,
                                    frame_id=frame_ids_by_local[local_idx][sid],
                                )
                            )
                writer.add_truth_frame(
                    truth_pb2.TruthFrame(
                        world_frame_id=world_frame,
                        experiment_time_ns=time_ns,
                        step_index=local_idx,
                        targets=targets,
                        projections=projections,
                    )
                )
            return writer.finalize()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-s", type=float, default=0.0)
    parser.add_argument("--duration-s", type=float, default=20.0)
    parser.add_argument("--crf", type=int, default=20)
    parser.add_argument("--gop", type=int, default=DEFAULT_GOP_SIZE)
    args = parser.parse_args()
    manifest = import_dpjait_sequence(
        seq_dir=args.seq_dir,
        output=args.output,
        start_s=args.start_s,
        duration_s=args.duration_s,
        crf=args.crf,
        gop=args.gop,
    )
    summary = ", ".join(
        f"{m['station_id']}:{m['frame_count']}f" for m in manifest["video"].values()
    )
    print(f"Imported DPJAIT ({summary}) into {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
