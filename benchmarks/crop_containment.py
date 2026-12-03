"""Crop containment benchmark for Edge target crops (issue #96).

Runs the Edge pipeline (knn_fd + Kalman + EdgeCropSampler) on DPJAIT Test Scenes. Each uploaded
crop is compared with the Test Scene truth projection of the target seen by the same station at
the same frame. The truth is used only for scoring, never by the pipeline.

Primary metric: ``contained_rate``, the share of crops whose full airframe (a circle of radius
``d_raw / 2`` around the projected centroid) lies inside the crop window.
Constraint metrics: ``crop_upload_kbps`` and ``crop_count`` must not grow past the baseline budget.
Optional metric: ``yolo_uav_hit_rate`` with a Center ONNX YOLO model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chongming.bus.codec import station_config_from_proto
from chongming.composition.station import declare_station
from chongming.contracts import device as d
from chongming.contracts import model as m
from chongming.modules.crop_sampler import CropUploadPolicy, EdgeCropSampler
from chongming.modules.device import STATIC_CALIBRATION_ESTIMATOR_ID
from chongming_scorer.storage import TestScenePackage

DEFAULT_SCENES = ("dpjait-r17d1a-20s-20261201", "dpjait-r12d4-20s-20261201")


def knn_fd_device_policy() -> d.DevicePolicy:
    """Edge policy used by the demo benchmarks (knn_fd detector, Kalman tracker)."""
    return d.DevicePolicy(
        detection=d.FrameDifferencePolicy(
            algorithm_id="frame-difference-occupancy-v1",
            downsample_factor=2,
            mode="knn_fd",
            threshold=5.0,
            morphology_kernel_size=3,
            apply_opening=False,
            apply_closing=False,
            score_increment=1.0,
            score_decay=0.2,
            mask_threshold=150.0,
            occupancy_dilation_size=20,
            minimum_component_area_px2=6.0,
            maximum_component_area_px2=None,
            blob_dilation_size=0,
            blob_merge_gap_px=10.0,
            apply_occupancy=True,
            knn_history=100,
            knn_dist2_threshold=400.0,
            knn_detect_shadows=False,
            fd_float_sigma_k=8.0,
            fd_float_min_threshold=10.0,
            fd_float_max_threshold=40.0,
            fd_float_ema_alpha=0.1,
        ),
        tracking=d.KalmanTrackingPolicy(
            algorithm_id="workbench-kalman-v1",
            confirmation_frame_count=2,
            maximum_lost_frame_count=10,
            association_gate_px=25.0,
            covariance_floor_px=4.0,
            process_noise_position=1.0,
            process_noise_velocity=2.0,
            measurement_noise_px=3.0,
        ),
        calibration=d.CalibrationPolicy(
            update_period_ns=0,
            stale_after_ns=10_000_000_000,
            recovery_success_count=1,
            minimum_reference_count=4,
            maximum_reprojection_rmse_px=5.0,
            maximum_rotation_only_parallax_px=None,
            estimator_id=STATIC_CALIBRATION_ESTIMATOR_ID,
        ),
        rays=d.RayGenerationPolicy(
            uncertainty_model_id="tangent_gaussian_v1",
            fallback_centroid_covariance_px2=((25.0, 0.0), (0.0, 25.0)),
            unmodelled_high_frequency_jitter_covariance_rad2=((0.0, 0.0), (0.0, 0.0)),
            unmodelled_relative_flex_covariance_rad2=((0.0, 0.0), (0.0, 0.0)),
        ),
    )


def load_truth_2d(
    scene: TestScenePackage, stations: dict[str, m.StationConfig]
) -> dict[tuple[str, int], list[tuple[np.ndarray, float]]]:
    """Return visible truth (centroid_px, d_raw_px) per (station, exposure_start_ns)."""
    focal = {
        sid: float(np.asarray(st.main_camera.intrinsics.matrix_px).reshape(3, 3)[0, 0])
        for sid, st in stations.items()
    }
    truth: dict[tuple[str, int], list[tuple[np.ndarray, float]]] = defaultdict(list)
    for tf in scene.iter_truth_frames():
        t_ns = int(tf.experiment_time_ns)
        diag = {tgt.target_id: float(tgt.body_aabb_diagonal_m) or 0.5 for tgt in tf.targets}
        for pr in tf.projections:
            if pr.occlusion_status != 1 or not pr.HasField("projected_centroid_px"):
                continue
            d_raw = diag.get(pr.target_id, 0.5) / max(float(pr.range_m), 0.1) * focal[pr.station_id]
            center = np.array(
                [float(pr.projected_centroid_px.x), float(pr.projected_centroid_px.y)],
                dtype=np.float64,
            )
            truth[(pr.station_id, t_ns)].append((center, d_raw))
    return truth


def run_edge_crops(
    scene_dir: Path, policy: CropUploadPolicy, max_steps: int
) -> tuple[list[tuple[str, int, m.TargetCropEvent]], int]:
    """Run Edge on every station and return (station, frame_ns, crop) plus the frame count."""
    manifest = json.loads((scene_dir / "manifest.json").read_text(encoding="utf-8"))
    scene = TestScenePackage(scene_dir, manifest)
    stations = [station_config_from_proto(sc) for sc in scene.station_configs()]
    times: dict[str, list[int]] = defaultdict(list)
    for fi in scene.iter_frame_index():
        times[str(fi.station_id)].append(int(fi.capture_time.exposure_start_ns))
    ref_times = times[str(stations[0].station_id)][:max_steps]
    cd = str(manifest["clock_domain_id"])
    device_policy = knn_fd_device_policy()
    started_at = m.ProcessingTime(clock_domain_id=cd, time_ns=ref_times[0])
    assemblies = {}
    bindings_all = []
    caps = {}
    for st in stations:
        sid = str(st.station_id)
        asm, bindings = declare_station(
            config=st,
            policy=device_policy,
            image_session_id=m.SessionId(f"sess-{sid}"),
            warmup_hold_ns=0,
        )
        for b in bindings:
            b.module.start_module(b.node.module_key, started_at)
            bindings_all.append(b)
        assemblies[sid] = asm
        caps[sid] = cv2.VideoCapture(str(scene_dir / "video" / f"{sid}-main.mp4"))
        if not caps[sid].isOpened():
            raise FileNotFoundError(f"cannot open video for {sid}")

    sampler = EdgeCropSampler(policy)
    crops: list[tuple[str, int, m.TargetCropEvent]] = []
    n_frames = 0
    for idx, t_ns in enumerate(ref_times):
        now = m.ProcessingTime(clock_domain_id=cd, time_ns=t_ns)
        ct = m.CaptureTime(
            clock_domain_id=cd,
            exposure_start_ns=t_ns,
            exposure_end_ns=t_ns,
            clock_uncertainty_ns=0,
            rolling_shutter_model="none",
        )
        for st in stations:
            sid = str(st.station_id)
            ok, bgr = caps[sid].read()
            if not ok:
                continue
            h, w = bgr.shape[:2]
            frame = m.CameraFrame(
                station_id=st.station_id,
                station_session_id=m.SessionId(f"sess-{sid}"),
                camera_role=m.CameraRole.MAIN,
                frame_id=m.FrameId(f"f-{idx}"),
                capture_time=ct,
                image=m.ImagePlane(
                    width_px=w,
                    height_px=h,
                    pixel_format=m.PixelFormat.BGR8,
                    row_stride_bytes=w * 3,
                    pixels=np.asarray(bgr, dtype=np.uint8).tobytes(),
                ),
                camera_config_ref=st.config_digest,
            )
            asm = assemblies[sid]
            asm.device.tick(now)
            res = asm.device.process_main(frame, now)
            rays = tuple(ev for ev in res.events if isinstance(ev, m.RayEvent))
            n_frames += 1
            for crop in sampler.sample(
                frame=frame,
                detections=res.detections,
                rays=rays,
                tracks=res.tracks,
            ):
                crops.append((sid, t_ns, crop))
    end_now = m.ProcessingTime(clock_domain_id=cd, time_ns=ref_times[-1])
    for b in reversed(bindings_all):
        b.module.stop_module(b.node.module_key, end_now)
    for cap in caps.values():
        cap.release()
    return crops, n_frames


def score_crops(
    crops: list[tuple[str, int, m.TargetCropEvent]],
    truth: dict[tuple[str, int], list[tuple[np.ndarray, float]]],
    n_frames: int,
    frame_rate_hz: float,
    classifier: Any | None,
) -> dict[str, Any]:
    """Score each crop against the nearest visible truth target of the same station and frame."""
    offsets: list[float] = []
    margins: list[float] = []
    contained = 0
    center_inside = 0
    unmatched = 0
    uav_hits = 0
    total_bytes = 0
    cls_wall_s = 0.0
    if classifier is not None and crops:
        t_cls0 = time.perf_counter()
        if hasattr(classifier, "classify_batch") and getattr(
            classifier, "mosaic_max_batch_size", 1
        ) > 1:
            obs_list = classifier.classify_batch([c for _, _, c in crops])
        else:
            obs_list = [classifier.classify(c) for _, _, c in crops]
        cls_wall_s = time.perf_counter() - t_cls0
        uav_hits = sum(1 for obs in obs_list if obs is not None and obs.label == "uav")

    for sid, t_ns, crop in crops:
        total_bytes += len(crop.image_bytes)
        side = float(crop.crop_width_px)
        win_center = np.array([crop.crop_x_px + side * 0.5, crop.crop_y_px + side * 0.5])
        candidates = truth.get((sid, t_ns), [])
        if not candidates:
            unmatched += 1
            continue
        center, d_raw = min(candidates, key=lambda c: float(np.linalg.norm(c[0] - win_center)))
        delta = np.abs(center - win_center)
        offsets.append(float(np.linalg.norm(center - win_center)))
        # Margin from the airframe circle edge to the nearest window edge. Negative means clipped.
        margin = side * 0.5 - float(np.max(delta)) - d_raw * 0.5
        margins.append(margin)
        contained += int(margin >= 0.0)
        center_inside += int(float(np.max(delta)) <= side * 0.5)
    scored = len(offsets)
    duration_s = n_frames / max(frame_rate_hz, 1e-9)
    result: dict[str, Any] = {
        "crop_count": len(crops),
        "crops_scored": scored,
        "crops_without_visible_truth": unmatched,
        "contained_rate": round(contained / scored, 4) if scored else None,
        "center_inside_rate": round(center_inside / scored, 4) if scored else None,
        "offset_px_p50": round(float(np.percentile(offsets, 50)), 2) if scored else None,
        "offset_px_p95": round(float(np.percentile(offsets, 95)), 2) if scored else None,
        "margin_px_p05": round(float(np.percentile(margins, 5)), 2) if scored else None,
        "crop_upload_kbps": round(total_bytes * 8.0 / 1000.0 / duration_s, 2) if duration_s else 0.0,
    }
    if classifier is not None and crops:
        result["yolo_uav_hit_rate"] = round(uav_hits / len(crops), 4)
        result["yolo_ms_per_crop"] = round(cls_wall_s * 1000.0 / len(crops), 2)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--scenes", nargs="*", default=list(DEFAULT_SCENES))
    parser.add_argument("--output", type=Path, required=True, help="New JSON output path")
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--frame-rate-hz", type=float, default=25.0)
    parser.add_argument("--source-crop-side", type=int, default=96)
    parser.add_argument("--crop-size", type=int, default=96)
    parser.add_argument("--max-source-crop-side", type=int, default=224)
    parser.add_argument("--max-crop-size", type=int, default=192)
    parser.add_argument("--disable-track-gate", action="store_true")
    parser.add_argument("--disable-dynamic-sizing", action="store_true")
    parser.add_argument("--yolo-max-upscale", type=float, default=2.0)
    parser.add_argument("--yolo-batch-size", type=int, default=4)
    parser.add_argument(
        "--yolo-mosaic-layout",
        choices=["adaptive_grid", "grid_2x2", "grid_3x3", "shelf"],
        default="adaptive_grid",
    )
    parser.add_argument(
        "--yolo-mosaic-gutter",
        choices=["edge_replicate", "gray_114", "black_0", "global_mean", "blur_gradient"],
        default="edge_replicate",
    )
    parser.add_argument("--yolo-mosaic-gutter-px", type=int, default=16)
    parser.add_argument("--max-bytes-per-sec", type=int, default=32_768)
    parser.add_argument("--jpeg-quality", type=int, default=80)
    parser.add_argument("--yolo-model", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"{args.output} exists; use a new output path")

    policy = CropUploadPolicy(
        max_crops_per_sec=2.0,
        max_bytes_per_sec=args.max_bytes_per_sec,
        min_revisit_interval_ns=500_000_000,
        crop_size_px=args.crop_size,
        source_crop_side_px=args.source_crop_side,
        max_crop_size_px=max(args.crop_size, args.max_crop_size),
        max_source_crop_side_px=max(args.source_crop_side, args.max_source_crop_side),
        dynamic_crop_sizing=not args.disable_dynamic_sizing,
        require_confirmed_track=not args.disable_track_gate,
        min_track_history_frames=1 if args.disable_track_gate else 5,
        min_track_displacement_px=0.0 if args.disable_track_gate else 3.0,
        jpeg_quality=args.jpeg_quality,
    )
    classifier = None
    if args.yolo_model is not None:
        from chongming.modules.yolo_classifier import OnnxYoloCropClassifier

        classifier = OnnxYoloCropClassifier(
            args.yolo_model,
            input_size=640,
            max_upscale=None if args.yolo_max_upscale <= 0 else float(args.yolo_max_upscale),
            class_names=("uav",),
            mosaic_max_batch_size=int(args.yolo_batch_size),
            mosaic_layout=args.yolo_mosaic_layout,
            mosaic_gutter_mode=args.yolo_mosaic_gutter,
            mosaic_gutter_px=int(args.yolo_mosaic_gutter_px),
        )

    report: dict[str, Any] = {"policy": policy.__dict__, "scenes": {}}
    for name in args.scenes:
        scene_dir = args.results_root / name
        manifest = json.loads((scene_dir / "manifest.json").read_text(encoding="utf-8"))
        scene = TestScenePackage(scene_dir, manifest)
        stations = {
            str(sc.station_id): station_config_from_proto(sc) for sc in scene.station_configs()
        }
        truth = load_truth_2d(scene, stations)
        crops, n_frames = run_edge_crops(scene_dir, policy, args.max_steps)
        report["scenes"][name] = score_crops(crops, truth, n_frames, args.frame_rate_hz, classifier)
        print(name, json.dumps(report["scenes"][name]), flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
