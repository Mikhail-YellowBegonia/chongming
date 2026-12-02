"""Offline multi-station LED wand / moving-target extrinsic calibration CLI.

Reads a JSON calibration manifest describing station intrinsics, optional RTK
GPS positions (in ENU metres or WGS84 lat/lon/alt), and either synchronized
videos (extracting bright LED wand centroids) or pre-extracted 2D detections.
Outputs calibrated extrinsics (rotation_enu_from_main, position_enu_m) and
reprojection diagnostics without requiring initial orientation priors or an IMU.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from chongming.contracts.model import (
    CameraDistortion,
    CameraIntrinsics,
    CameraModel,
    StationId,
    Vec2Px,
    Vec3M,
)
from chongming.vision.extrinsic_calibration import (
    SelfCalibrationConfig,
    StationIntrinsics,
    calibrate_extrinsics_from_motion,
    extract_clean_single_target_frames,
)

# WGS84 ellipsoid constants for exact LLH -> ECEF -> ENU conversion
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)


def llh_to_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> np.ndarray:
    """Convert WGS84 geodetic (lat_deg, lon_deg, ellipsoidal_alt_m) to ECEF metres."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    sin_lon, cos_lon = math.sin(lon), math.cos(lon)
    n_val = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * sin_lat * sin_lat)
    x = (n_val + alt_m) * cos_lat * cos_lon
    y = (n_val + alt_m) * cos_lat * sin_lon
    z = (n_val * (1.0 - _WGS84_E2) + alt_m) * sin_lat
    return np.array([x, y, z], dtype=np.float64)


def llh_to_enu(
    lat_deg: float,
    lon_deg: float,
    alt_m: float,
    origin_lat_deg: float,
    origin_lon_deg: float,
    origin_alt_m: float,
) -> Vec3M:
    """Convert WGS84 LLH to local tangent-plane ENU metres relative to origin."""
    p_ecef = llh_to_ecef(lat_deg, lon_deg, alt_m)
    o_ecef = llh_to_ecef(origin_lat_deg, origin_lon_deg, origin_alt_m)
    diff = p_ecef - o_ecef
    lat0 = math.radians(origin_lat_deg)
    lon0 = math.radians(origin_lon_deg)
    sin_lat, cos_lat = math.sin(lat0), math.cos(lat0)
    sin_lon, cos_lon = math.sin(lon0), math.cos(lon0)
    e = -sin_lon * diff[0] + cos_lon * diff[1]
    n = -sin_lat * cos_lon * diff[0] - sin_lat * sin_lon * diff[1] + cos_lat * diff[2]
    u = cos_lat * cos_lon * diff[0] + cos_lat * sin_lon * diff[1] + sin_lat * diff[2]
    return (float(e), float(n), float(u))


def extract_led_wand_centroids_from_video(
    video_path: Path,
    *,
    start_timestamp_ns: int = 0,
    fps_override: float | None = None,
    min_brightness: int = 200,
    min_motion_diff: int = 20,
    min_area_px: int = 4,
    max_area_px: int = 2500,
) -> list[tuple[int, Vec2Px]]:
    """Extract sub-pixel intensity-weighted centroids of a bright moving LED wand."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"failed to open video: {video_path}")
    fps = fps_override if fps_override is not None else float(cap.get(cv2.CAP_PROP_FPS))
    if fps <= 0.0:
        cap.release()
        raise ValueError(f"video {video_path} has non-positive FPS ({fps}); specify fps_override")

    detections: list[tuple[int, Vec2Px]] = []
    prev_gray: np.ndarray | None = None
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)
                mask = np.where((gray >= min_brightness) & (diff >= min_motion_diff), 255, 0).astype(
                    np.uint8
                )
                n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
                best_score = -1.0
                best_centroid: Vec2Px | None = None
                for lbl in range(1, n_lbl):
                    area = int(stats[lbl, cv2.CC_STAT_AREA])
                    if not (min_area_px <= area <= max_area_px):
                        continue
                    x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
                    y0 = int(stats[lbl, cv2.CC_STAT_TOP])
                    w = int(stats[lbl, cv2.CC_STAT_WIDTH])
                    h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                    roi_mask = labels[y0 : y0 + h, x0 : x0 + w] == lbl
                    weights = gray[y0 : y0 + h, x0 : x0 + w].astype(np.float64) * roi_mask
                    w_sum = float(np.sum(weights))
                    if w_sum <= 0.0:
                        continue
                    if w_sum > best_score:
                        ys, xs = np.mgrid[y0 : y0 + h, x0 : x0 + w]
                        cx = float(np.sum(xs * weights) / w_sum)
                        cy = float(np.sum(ys * weights) / w_sum)
                        best_score = w_sum
                        best_centroid = (cx, cy)
                if best_centroid is not None:
                    ts_ns = start_timestamp_ns + round(frame_idx * (1e9 / fps))
                    detections.append((ts_ns, best_centroid))
            prev_gray = gray
            frame_idx += 1
    finally:
        cap.release()
    return detections


def _parse_camera_model(data: dict[str, Any]) -> CameraModel:
    intr = data["intrinsics"]
    mat_raw = intr["matrix_px"]
    if isinstance(mat_raw, dict) and "values" in mat_raw:
        vals = mat_raw["values"]
        mat = tuple(tuple(float(vals[r * 3 + c]) for c in range(3)) for r in range(3))
    else:
        mat = tuple(tuple(float(x) for x in row) for row in mat_raw)
    dist = data.get("distortion", {"model": "none", "coefficients": []})
    return CameraModel(
        intrinsics=CameraIntrinsics(
            image_width_px=int(intr["image_width_px"]),
            image_height_px=int(intr["image_height_px"]),
            matrix_px=mat,  # type: ignore[arg-type]
        ),
        distortion=CameraDistortion(
            model=str(dist.get("model", "none")),
            coefficients=tuple(float(x) for x in dist.get("coefficients", [])),
        ),
    )


def run_wand_calibration(
    manifest_path: Path,
    *,
    output_path: Path | None = None,
    time_tolerance_ms: float = 15.0,
    fix_positions: bool = False,
    position_prior_sigma_m: float | None = 0.03,
    min_brightness: int = 200,
    min_motion_diff: int = 20,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent

    # Optional geodetic origin for RTK LLH -> ENU conversion
    origin_llh = manifest.get("geodetic_origin_llh")
    if origin_llh is None:
        llh_list = [st["rtk_llh_deg_m"] for st in manifest["stations"] if "rtk_llh_deg_m" in st]
        if llh_list:
            origin_llh = [
                sum(p[0] for p in llh_list) / len(llh_list),
                sum(p[1] for p in llh_list) / len(llh_list),
                sum(p[2] for p in llh_list) / len(llh_list),
            ]

    stations: list[StationIntrinsics] = []
    detections_by_station: dict[StationId, list[tuple[int, Vec2Px]]] = {}

    for st in manifest["stations"]:
        sid = StationId(str(st["station_id"]))
        model = _parse_camera_model(st["main_camera"])

        pos_enu: Vec3M | None = None
        if "surveyed_position_enu_m" in st and st["surveyed_position_enu_m"] is not None:
            raw_p = st["surveyed_position_enu_m"]
            if isinstance(raw_p, dict):
                pos_enu = (float(raw_p["x"]), float(raw_p["y"]), float(raw_p["z"]))
            else:
                pos_enu = (float(raw_p[0]), float(raw_p[1]), float(raw_p[2]))
        elif "rtk_llh_deg_m" in st and st["rtk_llh_deg_m"] is not None:
            assert origin_llh is not None
            lat, lon, alt = st["rtk_llh_deg_m"]
            pos_enu = llh_to_enu(
                float(lat),
                float(lon),
                float(alt),
                float(origin_llh[0]),
                float(origin_llh[1]),
                float(origin_llh[2]),
            )

        stations.append(
            StationIntrinsics(
                station_id=sid,
                camera_model=model,
                surveyed_position_enu_m=pos_enu,
            )
        )

        if "detections" in st:
            detections_by_station[sid] = [
                (int(row[0]), (float(row[1]), float(row[2]))) for row in st["detections"]
            ]
        elif "video_path" in st:
            vpath = Path(st["video_path"])
            if not vpath.is_absolute():
                vpath = base_dir / vpath
            detections_by_station[sid] = extract_led_wand_centroids_from_video(
                vpath,
                start_timestamp_ns=int(st.get("start_timestamp_ns", 0)),
                fps_override=float(st["fps"]) if "fps" in st else None,
                min_brightness=min_brightness,
                min_motion_diff=min_motion_diff,
            )
        else:
            raise ValueError(f"station {sid!r} must provide either 'video_path' or 'detections'")

    synced = extract_clean_single_target_frames(
        detections_by_station,
        time_tolerance_ns=round(time_tolerance_ms * 1e6),
        min_stations=2,
        max_detections_per_station=1,
    )

    known_baseline = None
    if "known_baseline" in manifest and manifest["known_baseline"] is not None:
        kb = manifest["known_baseline"]
        known_baseline = (StationId(str(kb[0])), StationId(str(kb[1])), float(kb[2]))

    cfg = SelfCalibrationConfig(
        fix_surveyed_positions=fix_positions,
        position_prior_sigma_m=position_prior_sigma_m,
        known_baseline=known_baseline,
    )
    result = calibrate_extrinsics_from_motion(stations, synced, cfg)

    payload: dict[str, Any] = {
        "gauge_mode": result.gauge_mode,
        "geodetic_origin_llh": origin_llh,
        "reprojection_rmse_px": result.reprojection_rmse_px,
        "median_reprojection_error_px": result.median_reprojection_error_px,
        "inlier_observation_count": result.inlier_observation_count,
        "total_observation_count": result.total_observation_count,
        "ba_iterations": result.ba_iterations,
        "converged": result.converged,
        "stations": {
            str(sid): {
                "position_enu_m": list(st_res.position_enu_m),
                "rotation_enu_from_main": [list(row) for row in st_res.rotation_enu_from_main],
                "reprojection_rmse_px": st_res.reprojection_rmse_px,
                "median_reprojection_error_px": st_res.median_reprojection_error_px,
                "angular_residual_deg": math.degrees(st_res.angular_residual_rad),
                "inlier_observation_count": st_res.inlier_observation_count,
            }
            for sid, st_res in result.stations.items()
        },
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline multi-station LED wand / moving-target extrinsic calibration."
    )
    parser.add_argument("manifest", type=Path, help="Path to calibration manifest JSON")
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output extrinsics JSON")
    parser.add_argument(
        "--time-tolerance-ms",
        type=float,
        default=15.0,
        help="Max cross-station timestamp difference in milliseconds (default: 15.0)",
    )
    parser.add_argument(
        "--fix-positions",
        action="store_true",
        help="Fix surveyed RTK station positions exactly during BA (optimize rotations only)",
    )
    parser.add_argument(
        "--position-prior-sigma-m",
        type=float,
        default=0.03,
        help="Gaussian prior sigma (metres) on surveyed RTK positions when not fixed (default: 0.03)",
    )
    parser.add_argument("--min-brightness", type=int, default=200)
    parser.add_argument("--min-motion-diff", type=int, default=20)
    args = parser.parse_args()

    payload = run_wand_calibration(
        args.manifest,
        output_path=args.output,
        time_tolerance_ms=args.time_tolerance_ms,
        fix_positions=args.fix_positions,
        position_prior_sigma_m=args.position_prior_sigma_m,
        min_brightness=args.min_brightness,
        min_motion_diff=args.min_motion_diff,
    )
    print(
        f"Calibration complete: gauge={payload['gauge_mode']} "
        f"RMSE={payload['reprojection_rmse_px']:.3f}px "
        f"median={payload['median_reprojection_error_px']:.3f}px "
        f"inliers={payload['inlier_observation_count']}/{payload['total_observation_count']}"
    )
    for sid, info in payload["stations"].items():
        print(
            f"  {sid}: rmse={info['reprojection_rmse_px']:.3f}px "
            f"ang={info['angular_residual_deg']:.4f}deg "
            f"n={info['inlier_observation_count']} "
            f"pos={tuple(round(v, 3) for v in info['position_enu_m'])}"
        )


if __name__ == "__main__":
    main()
