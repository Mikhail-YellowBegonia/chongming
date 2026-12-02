"""Planar-Only (2D) and Spatial-Only (3D) 5-axis optical benchmark harness."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import resource
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    _REPO_ROOT = Path(__file__).resolve().parent.parent
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np

from benchmarks.spatial_baselines import (
    EpipolarHungarianBAKalmanTracker,
    RansacRayVotingTracker,
    SpatialWindowTracker,
    TriangulateJPDA3DTracker,
)
from chongming.bus.center_process import default_online_clock_mapping
from chongming.bus.codec import (
    calibration_state_event_from_proto,
    progress_report_from_proto,
    ray_event_from_proto,
    station_config_from_proto,
)
from chongming.composition.center import reference_policy
from chongming.contracts.development import CenterInputStep, CenterRegistration
from chongming.contracts.model import (
    ProcessingTime,
    RayEvent,
    ReceivedEvent,
    StationConfig,
    TrackLifecycle,
    VoxelSearchSpec,
)
from chongming.modules.fusion_continuity import ContinuityPolicy
from chongming.reference import create_epipolar_algorithm, create_voxel_cluster_algorithm
from chongming_scorer.storage import RunOutputPackage, TestScenePackage

SPATIAL_TRACKER_REGISTRY: dict[str, type[SpatialWindowTracker]] = {
    "epipolar-hungarian-ba-kalman": EpipolarHungarianBAKalmanTracker,
    "triangulate-jpda-3d": TriangulateJPDA3DTracker,
    "ransac-ray-voting": RansacRayVotingTracker,
}

SRC_IDX_RE = re.compile(r":src(\d+):f(\d+)$")


def d_eff_bin(d_eff: float) -> str:
    if d_eff < 4.0:
        return "<4px"
    if d_eff < 8.0:
        return "4-8px"
    if d_eff < 16.0:
        return "8-16px"
    return ">16px"


def match_one_to_one(
    truth_pts: dict[str, np.ndarray],
    pred_pts: list[np.ndarray],
    gate: float,
) -> tuple[dict[str, tuple[int, float]], list[int]]:
    """Greedy minimum-distance 1-to-1 matching within gate."""
    pairs: list[tuple[float, str, int]] = []
    for tid, gt in truth_pts.items():
        for pi, pp in enumerate(pred_pts):
            dist = float(np.linalg.norm(pp - gt))
            if dist <= gate:
                pairs.append((dist, tid, pi))
    pairs.sort(key=lambda x: x[0])
    matched: dict[str, tuple[int, float]] = {}
    used_preds: set[int] = set()
    for dist, tid, pi in pairs:
        if tid in matched or pi in used_preds:
            continue
        matched[tid] = (pi, dist)
        used_preds.add(pi)
    unmatched_preds = [pi for pi in range(len(pred_pts)) if pi not in used_preds]
    return matched, unmatched_preds


def score_planar_only(
    *,
    gt_by_frame: dict[int, dict[str, tuple[np.ndarray, float]]],
    pred_by_frame: dict[int, list[np.ndarray]],
    s_scale: float,
    gates_px: tuple[float, ...] = (10.0, 20.0, 40.0),
    primary_gate_px: float = 20.0,
    warmup_frames: int = 50,
    label: str = "planar",
    domain_prior: str = "zero-shot / class-agnostic",
) -> dict[str, Any]:
    """Evaluate 2D Planar detections on all 5 benchmark axes (Recall, Prec/FP, Err, d_eff)."""
    frames = sorted(f for f in gt_by_frame if f >= warmup_frames)
    gate_tp = {g: 0 for g in gates_px}
    n_truth = 0
    fp_total = 0
    fp_buckets = {"dup": 0, "near_miss": 0, "far": 0}
    errs: list[float] = []
    d_raws: list[float] = []
    d_effs: list[float] = []
    speeds: list[float] = []
    bins: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    prev_pos: dict[str, np.ndarray] = {}

    for fidx in frames:
        gt_map = gt_by_frame[fidx]
        gt_pos = {tid: v[0] for tid, v in gt_map.items()}
        preds = pred_by_frame.get(fidx, [])

        for g in gates_px:
            matched, unmatched = match_one_to_one(gt_pos, preds, g)
            gate_tp[g] += len(matched)
            if math.isclose(g, primary_gate_px):
                for tid, (pos, d_raw) in gt_map.items():
                    n_truth += 1
                    de = d_raw / s_scale
                    d_raws.append(d_raw)
                    d_effs.append(de)
                    if tid in prev_pos:
                        speeds.append(float(np.linalg.norm(pos - prev_pos[tid])))
                    prev_pos[tid] = pos
                    b = d_eff_bin(de)
                    bins[b][1] += 1
                    if tid in matched:
                        bins[b][0] += 1
                        errs.append(matched[tid][1])
                for pi in unmatched:
                    fp_total += 1
                    pp = preds[pi]
                    dmin = min(float(np.linalg.norm(pp - pos)) for pos in gt_pos.values())
                    if dmin < primary_gate_px:
                        fp_buckets["dup"] += 1
                    elif dmin <= 2.0 * primary_gate_px:
                        fp_buckets["near_miss"] += 1
                    else:
                        fp_buckets["far"] += 1

    tp = gate_tp[primary_gate_px]
    rec = tp / n_truth if n_truth else 0.0
    prec = tp / (tp + fp_total) if (tp + fp_total) else 0.0
    f1 = 2 * rec * prec / (rec + prec) if (rec + prec) else 0.0
    return {
        "mode": "planar-only",
        "label": label,
        "domain_prior": domain_prior,
        "s_scale": round(s_scale, 3),
        "n_truth": n_truth,
        "recall_by_gate_px": {
            str(g): round(gate_tp[g] / n_truth, 4) if n_truth else 0.0 for g in gates_px
        },
        "primary_gate_px": primary_gate_px,
        "recall": round(rec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "fp": fp_total,
        "fp_buckets": fp_buckets,
        "err_p50_px": round(float(np.percentile(errs, 50)), 2) if errs else None,
        "err_p95_px": round(float(np.percentile(errs, 95)), 2) if errs else None,
        "err_p99_px": round(float(np.percentile(errs, 99)), 2) if errs else None,
        "d_raw_p50_px": round(float(np.percentile(d_raws, 50)), 1) if d_raws else 0.0,
        "d_eff_p50_px": round(float(np.percentile(d_effs, 50)), 1) if d_effs else 0.0,
        "px_speed_p50": round(float(np.percentile(speeds, 50)), 1) if speeds else 0.0,
        "recall_by_d_eff_bin": {
            k: {"tp": v[0], "total": v[1], "recall": round(v[0] / v[1], 4) if v[1] else 0.0}
            for k, v in sorted(bins.items())
        },
    }


def _load_dl_data_csv(csv_path: Path) -> dict[int, list[np.ndarray]]:
    out: dict[int, list[np.ndarray]] = defaultdict(list)
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row or len(row) < 8:
                continue
            fidx = int(float(row[0]))
            for off in range(1, len(row) - 6, 7):
                out[fidx].append(
                    np.array([float(row[off + 4]), float(row[off + 5])], dtype=np.float64)
                )
    return out


def _project_enu_to_px(station: StationConfig, pt_enu: np.ndarray) -> np.ndarray | None:
    pos = np.asarray(station.main_camera_position_enu_m, dtype=np.float64)
    r_wc = np.asarray(station.baseline_orientation_enu_from_main, dtype=np.float64).reshape(3, 3)
    p_cam = r_wc.T @ (pt_enu - pos)
    if p_cam[2] <= 0.1:
        return None
    k_mat = np.asarray(station.main_camera.intrinsics.matrix_px, dtype=np.float64).reshape(3, 3)
    dist = np.asarray(station.main_camera.distortion.coefficients, dtype=np.float64)
    proj, _ = cv2.projectPoints(
        p_cam.reshape(1, 1, 3), np.zeros((3, 1)), np.zeros((3, 1)), k_mat, dist
    )
    return np.array([float(proj[0, 0, 0]), float(proj[0, 0, 1])], dtype=np.float64)


def run_planar_only_from_scene(
    *,
    scene_dir: Path,
    run_dir: Path | None,
    dl_data_dir: Path | None,
    s_scale: float,
    warmup_frames: int,
    primary_gate_px: float,
    domain_prior: str,
) -> dict[str, Any]:
    """Run Planar-Only benchmark across all cameras of a Test Scene."""
    sm = json.loads((scene_dir / "manifest.json").read_text())
    scene = TestScenePackage(scene_dir, sm)
    stations = {str(sc.station_id): station_config_from_proto(sc) for sc in scene.station_configs()}
    fl_by_sid = {
        sid: float(np.asarray(st.main_camera.intrinsics.matrix_px).reshape(3, 3)[0, 0])
        for sid, st in stations.items()
    }

    # Map (sid, time_ns) -> (local_idx, src_idx)
    time_to_idx: dict[tuple[str, int], tuple[int, int]] = {}
    for fi in scene.iter_frame_index():
        t_ns = int(fi.capture_time.exposure_start_ns)
        m_re = SRC_IDX_RE.search(fi.frame_id)
        src_idx = int(m_re.group(1)) if m_re else int(fi.frame_index)
        time_to_idx[(fi.station_id, t_ns)] = (int(fi.frame_index), src_idx)

    # Build 2D GT per (sid, local_idx)
    gt_by_sid: dict[str, dict[int, dict[str, tuple[np.ndarray, float]]]] = defaultdict(dict)
    for tf in scene.iter_truth_frames():
        t_ns = int(tf.experiment_time_ns)
        diag_by_tid = {tgt.target_id: float(tgt.body_aabb_diagonal_m) or 0.5 for tgt in tf.targets}
        for pr in tf.projections:
            if pr.occlusion_status != 1 or not pr.HasField("projected_centroid_px"):
                continue
            key = (pr.station_id, t_ns)
            if key not in time_to_idx:
                continue
            local_idx, _ = time_to_idx[key]
            d_raw = (diag_by_tid.get(pr.target_id, 0.5) / max(float(pr.range_m), 0.1)) * fl_by_sid[
                pr.station_id
            ]
            gt_by_sid[pr.station_id].setdefault(local_idx, {})[pr.target_id] = (
                np.array(
                    [float(pr.projected_centroid_px.x), float(pr.projected_centroid_px.y)],
                    dtype=np.float64,
                ),
                d_raw,
            )

    # Load 2D predictions per (sid, local_idx)
    pred_by_sid: dict[str, dict[int, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    label = "unknown"
    if run_dir is not None:
        label = f"edge:{run_dir.name}"
        rm = json.loads((run_dir / "run_manifest.json").read_text())
        pkg = RunOutputPackage(run_dir, rm)
        for pb in pkg.iter_edge_events():
            if pb.WhichOneof("payload") != "ray_event":
                continue
            ev = ray_event_from_proto(pb.ray_event)
            sid = str(ev.envelope.station_id)
            t_ns = int(ev.capture_time.exposure_start_ns)
            if (sid, t_ns) not in time_to_idx:
                continue
            local_idx, _ = time_to_idx[(sid, t_ns)]
            orig = np.asarray(ev.ray_origin_enu_m, dtype=np.float64)
            dvec = np.asarray(ev.ray_direction_enu_unit, dtype=np.float64)
            uv = _project_enu_to_px(stations[sid], orig + 4.0 * dvec)
            if uv is not None:
                pred_by_sid[sid][local_idx].append(uv)
    elif dl_data_dir is not None:
        label = f"dl_data:{dl_data_dir.parent.name}"
        for sid in stations:
            cam_id = sid.split("-")[-1]
            src_map = _load_dl_data_csv(dl_data_dir / f"{cam_id}.csv")
            for (s, _t_ns), (local_idx, src_idx) in time_to_idx.items():
                if s == sid and src_idx in src_map:
                    pred_by_sid[sid][local_idx].extend(src_map[src_idx])
    else:
        raise ValueError("planar-only requires either --run-dir or --dl-data-dir")

    # Merge all cameras into a single frame-indexed table (offset by camera index)
    merged_gt: dict[int, dict[str, tuple[np.ndarray, float]]] = {}
    merged_pred: dict[int, list[np.ndarray]] = {}
    stride = 100_000
    for cam_i, sid in enumerate(sorted(stations)):
        base_f = cam_i * stride
        for lidx, gmap in gt_by_sid[sid].items():
            if lidx < warmup_frames:
                continue
            merged_gt[base_f + lidx] = gmap
        for lidx, plist in pred_by_sid[sid].items():
            if lidx < warmup_frames:
                continue
            merged_pred[base_f + lidx] = plist

    return score_planar_only(
        gt_by_frame=merged_gt,
        pred_by_frame=merged_pred,
        s_scale=s_scale,
        primary_gate_px=primary_gate_px,
        warmup_frames=0,  # already filtered per camera above
        label=label,
        domain_prior=domain_prior,
    )


def _triangulate_rays_linear(rays: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, float]:
    """Closed-form linear least-squares ray intersection (baseline DLT-equivalent)."""
    a_mat = np.zeros((3, 3), dtype=np.float64)
    b_vec = np.zeros(3, dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for o, d in rays:
        p = eye3 - np.outer(d, d)
        a_mat += p
        b_vec += p @ o
    pt = np.linalg.solve(a_mat, b_vec)
    res = [float(np.linalg.norm((pt - o) - np.dot(pt - o, d) * d)) for o, d in rays]
    return pt, max(res) if res else 0.0


def run_epipolar_dlt_window(
    rays: list[RayEvent],
    *,
    min_stations: int = 3,
    spatial_gate_m: float = 0.5,
) -> list[np.ndarray]:
    """Simple classical Spatial-Only baseline: pairwise ray-distance clustering + linear triangulation."""
    by_sid: dict[str, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    for ev in rays:
        by_sid[str(ev.envelope.station_id)].append(
            (
                np.asarray(ev.ray_origin_enu_m, dtype=np.float64),
                np.asarray(ev.ray_direction_enu_unit, dtype=np.float64),
            )
        )
    sids = sorted(by_sid)
    if len(sids) < min_stations:
        return []

    # Build candidate pairs across distinct stations within 2 * spatial_gate_m
    used: set[tuple[str, int]] = set()
    solutions: list[np.ndarray] = []
    # Seed from pairs and greedily attach best ray from each remaining station
    candidates: list[
        tuple[int, float, list[tuple[str, int, np.ndarray, np.ndarray]], np.ndarray]
    ] = []
    for i in range(len(sids)):
        for j in range(i + 1, len(sids)):
            for ri, (oi, di) in enumerate(by_sid[sids[i]]):
                for rj, (oj, dj) in enumerate(by_sid[sids[j]]):
                    cross = np.cross(di, dj)
                    denom = float(np.dot(cross, cross))
                    if denom < 1e-6:
                        continue
                    pt2, max_r = _triangulate_rays_linear([(oi, di), (oj, dj)])
                    if max_r > spatial_gate_m:
                        continue
                    # Forward check
                    if np.dot(pt2 - oi, di) <= 0 or np.dot(pt2 - oj, dj) <= 0:
                        continue
                    members = [(sids[i], ri, oi, di), (sids[j], rj, oj, dj)]
                    # Attach best ray from each other station
                    for k in range(len(sids)):
                        if k in (i, j):
                            continue
                        best_rk: tuple[float, int, np.ndarray, np.ndarray] | None = None
                        for rk, (ok, dk) in enumerate(by_sid[sids[k]]):
                            rel = pt2 - ok
                            proj = float(np.dot(rel, dk))
                            if proj <= 0:
                                continue
                            perp = float(np.linalg.norm(rel - proj * dk))
                            if perp <= spatial_gate_m and (best_rk is None or perp < best_rk[0]):
                                best_rk = (perp, rk, ok, dk)
                        if best_rk is not None:
                            members.append((sids[k], best_rk[1], best_rk[2], best_rk[3]))
                    if len(members) >= min_stations:
                        pt_all, max_r_all = _triangulate_rays_linear(
                            [(o, d) for _, _, o, d in members]
                        )
                        if max_r_all <= spatial_gate_m:
                            candidates.append((len(members), max_r_all, members, pt_all))

    candidates.sort(key=lambda x: (-x[0], x[1]))
    for _nst, _res, members, pt in candidates:
        if any((s, r) in used for s, r, _, _ in members):
            continue
        for s, r, _, _ in members:
            used.add((s, r))
        solutions.append(pt)
    return solutions


def run_spatial_only(
    *,
    scene_dir: Path,
    run_dir: Path,
    spatial_method: str,
    s_scale: float = 2.0,
    warmup_ns: int = 2_000_000_000,
    domain_prior: str = "zero-shot / class-agnostic",
) -> dict[str, Any]:
    """Evaluate a Spatial (3D) algorithm on frozen rays from a Run Output."""
    sm = json.loads((scene_dir / "manifest.json").read_text())
    scene = TestScenePackage(scene_dir, sm)
    rm = json.loads((run_dir / "run_manifest.json").read_text())
    pkg = RunOutputPackage(run_dir, rm)
    stations = tuple(station_config_from_proto(sc) for sc in scene.station_configs())
    cd = sm["clock_domain_id"]
    digest_by_sid = {str(s.station_id): s.config_digest for s in stations}

    events_by_step: dict[int, list[ReceivedEvent]] = defaultdict(list)
    solutions_by_step: dict[int, list[Any]] = defaultdict(list)
    progress_by_step: dict[int, list[Any]] = defaultdict(list)
    rays_by_ns: dict[int, list[RayEvent]] = defaultdict(list)
    total_rays = 0
    for pb in pkg.iter_edge_events():
        kind = pb.WhichOneof("payload")
        if kind == "progress_report":
            rep = pb.progress_report
            if rep.source_id not in digest_by_sid:
                continue
            t_ns = int(rep.completed_time_ns)
            progress_by_step[t_ns].append(
                progress_report_from_proto(
                    rep,
                    station_config_digest=digest_by_sid[rep.source_id],
                    capture_clock_domain_id=cd,
                    received_at=ProcessingTime(clock_domain_id=cd, time_ns=t_ns),
                    has_completed_frame=not rep.finite_end_reached,
                )
            )
        elif kind == "calibration_state":
            cal = calibration_state_event_from_proto(pb.calibration_state)
            if cal.solution is not None:
                solutions_by_step[0].append(cal.solution)
            events_by_step[0].append(
                ReceivedEvent(
                    event=cal,
                    arrival_time=ProcessingTime(clock_domain_id=cd, time_ns=0),
                )
            )
        elif kind == "ray_event":
            ev = ray_event_from_proto(pb.ray_event)
            total_rays += 1
            t_ns = int(ev.capture_time.exposure_start_ns)
            rays_by_ns[t_ns].append(ev)
            events_by_step[t_ns].append(
                ReceivedEvent(
                    event=ev,
                    arrival_time=ProcessingTime(clock_domain_id=cd, time_ns=t_ns),
                )
            )

    preds_by_ns: dict[int, list[np.ndarray]] = defaultdict(list)
    win_lat_ms: list[float] = []
    t_wall_0 = time.perf_counter()
    t_cpu_0 = time.process_time()
    n_win = 0

    if spatial_method == "epipolar-dlt":
        for t_ns in sorted(rays_by_ns):
            tw0 = time.perf_counter()
            sols = run_epipolar_dlt_window(rays_by_ns[t_ns], min_stations=3, spatial_gate_m=0.5)
            win_lat_ms.append((time.perf_counter() - tw0) * 1000.0)
            n_win += 1
            preds_by_ns[t_ns].extend(sols)
    elif spatial_method in SPATIAL_TRACKER_REGISTRY:
        tracker = SPATIAL_TRACKER_REGISTRY[spatial_method](stations)
        for t_ns in sorted(rays_by_ns):
            tw0 = time.perf_counter()
            sols = tracker.step(t_ns, rays_by_ns[t_ns])
            win_lat_ms.append((time.perf_counter() - tw0) * 1000.0)
            n_win += 1
            preds_by_ns[t_ns].extend(sols)
    elif spatial_method in (
        "voxel-cluster-continuity",
        "voxel-cluster-raw",
        "epipolar-center-continuity",
    ):
        use_cont = spatial_method in ("voxel-cluster-continuity", "epipolar-center-continuity")
        use_epipolar = spatial_method == "epipolar-center-continuity"
        min_st = 2 if use_cont else 3
        station_pos = np.array([s.main_camera_position_enu_m for s in stations], dtype=np.float64)
        lo = station_pos.min(axis=0) - np.array([2.0, 2.0, 1.0])
        hi = station_pos.max(axis=0) + np.array([2.0, 2.0, 2.0])
        lo[2], hi[2] = min(lo[2], -0.5), max(hi[2], 4.5)
        base = reference_policy(
            search=VoxelSearchSpec(
                world_frame_id=stations[0].world_frame_id,
                min_enu_m=(float(lo[0]), float(lo[1]), float(lo[2])),
                max_enu_m=(float(hi[0]), float(hi[1]), float(hi[2])),
                step_enu_m=(0.5, 0.5, 0.5),
                forward_range_m=(0.5, 25.0),
            ),
            clock_domain_id=cd,
            window_width_ns=40_000_000,
        )
        policy = replace(
            base,
            candidates=replace(
                base.candidates, minimum_independent_stations=min_st, minimum_candidate_score=min_st
            ),
            association=replace(
                base.association, minimum_independent_stations=min_st, spatial_gate_m=0.5
            ),
            geometry=replace(
                base.geometry,
                minimum_independent_stations=min_st,
                robust_loss_definition="huber"
                if use_cont
                else base.geometry.robust_loss_definition,
                robust_loss_scale_sigma=2.5 if use_cont else base.geometry.robust_loss_scale_sigma,
            ),
        )
        algo = (
            create_epipolar_algorithm(
                continuity_tracker=True,
                continuity_policy=ContinuityPolicy(),
            )
            if use_epipolar
            else create_voxel_cluster_algorithm(
                continuity_tracker=use_cont,
                continuity_policy=ContinuityPolicy() if use_cont else None,
            )
        )
        algo.start(
            CenterRegistration(
                stations=stations,
                center_session_id=f"spatial-only-{spatial_method}",
                policy=policy,
                clock_mapping=default_online_clock_mapping(policy),
                started_at=ProcessingTime(clock_domain_id=cd, time_ns=0),
            )
        )
        all_times = sorted(set(events_by_step) | set(progress_by_step) | set(solutions_by_step))
        for step_no, t_ns in enumerate(all_times):
            tw0 = time.perf_counter()
            res = algo.process(
                CenterInputStep(
                    step_no=step_no,
                    time=ProcessingTime(clock_domain_id=cd, time_ns=t_ns),
                    solutions=tuple(solutions_by_step.get(t_ns, ())),
                    events=tuple(events_by_step.get(t_ns, ())),
                    progress=tuple(progress_by_step.get(t_ns, ())),
                    stream_ended=False,
                )
            )
            tw_ms = (time.perf_counter() - tw0) * 1000.0
            sealed = sum(len(b.window_update.sealed_windows) for b in res.batches)
            if sealed > 0:
                n_win += sealed
                win_lat_ms.append(tw_ms / sealed)
            if use_cont:
                for te in res.tracks:
                    if te.lifecycle is TrackLifecycle.CONFIRMED and te.position_enu_m is not None:
                        preds_by_ns[int(te.event_time_ns)].append(
                            np.asarray(te.position_enu_m, dtype=np.float64)
                        )
            else:
                for m_out in res.measurements:
                    if m_out.position_enu_m is not None:
                        preds_by_ns[int(m_out.reference_time_ns)].append(
                            np.asarray(m_out.position_enu_m, dtype=np.float64)
                        )
        algo.close()
    else:
        raise ValueError(f"Unsupported spatial method: {spatial_method}")

    wall_s = time.perf_counter() - t_wall_0
    cpu_s = time.process_time() - t_cpu_0

    # Score against 3D ground truth
    truth_by_ns: dict[int, dict[str, np.ndarray]] = {}
    for tf in scene.iter_truth_frames():
        tmap = {
            tgt.target_id: np.array(
                [tgt.position_enu_m.x, tgt.position_enu_m.y, tgt.position_enu_m.z], dtype=np.float64
            )
            for tgt in tf.targets
        }
        if tmap:
            truth_by_ns[int(tf.experiment_time_ns)] = tmap

    truth_times = sorted(t for t in truth_by_ns if t >= warmup_ns)
    aligned: dict[int, list[np.ndarray]] = defaultdict(list)
    for t_ns, pts in preds_by_ns.items():
        if t_ns < warmup_ns:
            continue
        best_t = min(truth_times, key=lambda tt: abs(tt - t_ns))
        if abs(best_t - t_ns) <= 25_000_000:
            aligned[best_t].extend(pts)

    gate_tp = {0.25: 0, 0.50: 0, 1.00: 0}
    n_truth = 0
    fp_total = 0
    fp_buckets = {"dup": 0, "near_miss": 0, "far": 0}
    errs: list[float] = []
    for t_ns in truth_times:
        tmap = truth_by_ns[t_ns]
        preds = aligned.get(t_ns, [])
        for g in (0.25, 0.50, 1.00):
            matched, unmatched = match_one_to_one(tmap, preds, g)
            gate_tp[g] += len(matched)
            if math.isclose(g, 0.50):
                n_truth += len(tmap)
                errs.extend(d for _, d in matched.values())
                for pi in unmatched:
                    fp_total += 1
                    dmin = min(float(np.linalg.norm(preds[pi] - gt)) for gt in tmap.values())
                    if dmin < 0.50:
                        fp_buckets["dup"] += 1
                    elif dmin <= 1.00:
                        fp_buckets["near_miss"] += 1
                    else:
                        fp_buckets["far"] += 1

    tp = gate_tp[0.50]
    rec = tp / n_truth if n_truth else 0.0
    prec = tp / (tp + fp_total) if (tp + fp_total) else 0.0
    f1 = 2 * rec * prec / (rec + prec) if (rec + prec) else 0.0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    return {
        "mode": "spatial-only",
        "spatial_method": spatial_method,
        "domain_prior": domain_prior,
        "total_rays": total_rays,
        "n_truth": n_truth,
        "recall_by_gate_m": {
            str(g): round(gate_tp[g] / n_truth, 4) if n_truth else 0.0 for g in (0.25, 0.50, 1.00)
        },
        "recall": round(rec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "fp": fp_total,
        "fp_buckets": fp_buckets,
        "err_p50_m": round(float(np.percentile(errs, 50)), 3) if errs else None,
        "err_p95_m": round(float(np.percentile(errs, 95)), 3) if errs else None,
        "err_p99_m": round(float(np.percentile(errs, 99)), 3) if errs else None,
        "fps": round(n_win / wall_s, 1) if wall_s > 0 else 0.0,
        "cpu_ms_per_win": round(1000.0 * cpu_s / n_win, 2) if n_win else 0.0,
        "lat_p50_ms": round(float(np.percentile(win_lat_ms, 50)), 2) if win_lat_ms else 0.0,
        "lat_p95_ms": round(float(np.percentile(win_lat_ms, 95)), 2) if win_lat_ms else 0.0,
        "lat_p99_ms": round(float(np.percentile(win_lat_ms, 99)), 2) if win_lat_ms else 0.0,
        "peak_rss_mb": round(rss_mb, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pl = sub.add_parser("planar-only", help="Evaluate 2D Planar detections on a Test Scene")
    p_pl.add_argument("--scene-dir", type=Path, required=True)
    p_pl.add_argument("--run-dir", type=Path, default=None)
    p_pl.add_argument("--dl-data-dir", type=Path, default=None)
    p_pl.add_argument("--s-scale", type=float, default=2.0)
    p_pl.add_argument("--warmup-frames", type=int, default=50)
    p_pl.add_argument("--gate-px", type=float, default=20.0)
    p_pl.add_argument("--domain-prior", type=str, default="zero-shot / class-agnostic")

    p_sp = sub.add_parser("spatial-only", help="Evaluate 3D Spatial algorithms on frozen rays")
    p_sp.add_argument("--scene-dir", type=Path, required=True)
    p_sp.add_argument("--run-dir", type=Path, required=True)
    p_sp.add_argument(
        "--spatial-method",
        "--method",
        dest="spatial_method",
        choices=(
            "voxel-cluster-continuity",
            "voxel-cluster-raw",
            "epipolar-center-continuity",
            "epipolar-dlt",
            *SPATIAL_TRACKER_REGISTRY.keys(),
        ),
        default="voxel-cluster-continuity",
    )
    p_sp.add_argument("--warmup-ns", type=int, default=2_000_000_000)
    p_sp.add_argument("--domain-prior", type=str, default="zero-shot / class-agnostic")

    args = parser.parse_args()
    if args.cmd == "planar-only":
        res = run_planar_only_from_scene(
            scene_dir=args.scene_dir,
            run_dir=args.run_dir,
            dl_data_dir=args.dl_data_dir,
            s_scale=args.s_scale,
            warmup_frames=args.warmup_frames,
            primary_gate_px=args.gate_px,
            domain_prior=args.domain_prior,
        )
    else:
        res = run_spatial_only(
            scene_dir=args.scene_dir,
            run_dir=args.run_dir,
            spatial_method=args.spatial_method,
            warmup_ns=args.warmup_ns,
            domain_prior=args.domain_prior,
        )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
