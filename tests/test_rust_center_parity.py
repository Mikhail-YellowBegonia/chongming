"""Differential Python-vs-Rust parity tests for crates/center (`center_parity_cli`)."""

from __future__ import annotations

import dataclasses
import enum
import json
import subprocess
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from chongming.contracts import fusion as f
from chongming.contracts import model as m
from chongming.modules.fusion import CalibrationWeightingModule
from chongming.modules.fusion_epipolar import (
    DirectEpipolarCandidateModule,
    EpipolarHungarianAssociationModule,
)
from chongming.modules.fusion_geometry import GeometryRefinementModule
from chongming.modules.fusion_tracking import CenterTrackingModule
from tests import test_fusion_geometry as helpers

ROOT = Path(__file__).resolve().parent.parent


def _find_center_parity_bin() -> Path | None:
    for rel in ("target/release/center_parity_cli", "target/debug/center_parity_cli"):
        candidate = ROOT / rel
        if candidate.is_file():
            return candidate
    return None


CENTER_PARITY_BIN = _find_center_parity_bin()


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, enum.Enum):
        return obj.value
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _to_jsonable(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    return obj


def _pack_admitted_ray(ar: f.AdmittedRay) -> dict[str, Any]:
    return {
        "event": _to_jsonable(ar.event),
        "arrival_time": _to_jsonable(ar.arrival_time),
        "config": {
            "station_id": str(ar.config.station_id),
            "config_digest": str(ar.config.config_digest),
            "world_frame_id": str(ar.config.world_frame_id),
            "installation_uncertainty": _to_jsonable(ar.config.installation_uncertainty),
        },
        "calibration_solution": {
            "solution_ref": _to_jsonable(ar.calibration_solution.solution_ref),
            "station_config_digest": str(ar.calibration_solution.station_config_digest),
            "world_frame_id": str(ar.calibration_solution.world_frame_id),
            "main_camera_position_enu_m": list(ar.calibration_solution.main_camera_position_enu_m),
            "rotation_enu_from_main": [
                list(r) for r in ar.calibration_solution.rotation_enu_from_main
            ],
            "correction_covariance_enu_rad2": [
                list(r) for r in ar.calibration_solution.correction_covariance_enu_rad2
            ],
        },
    }


def _pack_window(w: f.SealedObservationWindow) -> dict[str, Any]:
    return {
        "key": _to_jsonable(w.key),
        "reference_time_ns": w.reference_time_ns,
        "support_exposure_span_ns": w.support_exposure_span_ns,
        "rays": [_pack_admitted_ray(ar) for ar in w.rays],
        "sealed_at": _to_jsonable(w.sealed_at),
    }


@unittest.skipUnless(
    CENTER_PARITY_BIN is not None,
    "compiled target/{debug,release}/center_parity_cli is required",
)
class RustCenterParityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = helpers.CleanFusionTests(methodName="runTest")
        self.fixture.setUp()

    def _run_parity_scenario(self, loss: str) -> None:
        assert CENTER_PARITY_BIN is not None
        stations = {
            "s1": (-12.0, -10.0, 2.0),
            "s2": (12.0, -10.0, 2.0),
            "s3": (10.0, 12.0, 2.0),
            "s4": (-10.0, 12.0, 2.0),
        }
        width_ns = 40_000_000
        windows: list[f.SealedObservationWindow] = []
        seq = 1
        for k in range(6):
            offset_ns = (k + 1) * width_ns
            t_ns = helpers.TIME + offset_ns
            target_a = (1.0 + 0.4 * k, -1.0 + 0.2 * k, 6.0)
            target_b = (-3.0 - 0.3 * k, 2.5 - 0.1 * k, 7.5)
            rays_list = []
            if k < 4:
                # 4-station observation of target A (with outlier on s4 at k==2)
                for sid, pos in stations.items():
                    tgt = (
                        (target_a[0] + 0.35, target_a[1], target_a[2])
                        if (k == 2 and sid == "s4")
                        else target_a
                    )
                    rays_list.append(
                        self.fixture.ray(sid, pos, target=tgt, sequence=seq, offset=offset_ns)
                    )
                    seq += 1
                # 3-station observation of target B, dropping to 2-station continuation at k==3
                b_stations = ("s1", "s2") if k == 3 else ("s1", "s2", "s3")
                for sid in b_stations:
                    rays_list.append(
                        self.fixture.ray(
                            sid, stations[sid], target=target_b, sequence=seq, offset=offset_ns
                        )
                    )
                    seq += 1
            # k == 4, 5: empty windows to exercise coasting and deletion
            base_win = self.fixture.window(tuple(rays_list))
            windows.append(
                dataclasses.replace(
                    base_win,
                    key=dataclasses.replace(
                        base_win.key, start_ns=t_ns - 20_000_000, end_ns=t_ns + 20_000_000
                    ),
                    reference_time_ns=t_ns,
                )
            )

        session_id = windows[0].key.center_session_id
        clock_id = windows[0].key.capture_clock_domain_id
        world_id = windows[0].rays[0].event.world_frame_id

        search = m.VoxelSearchSpec(
            world_frame_id=world_id,
            min_enu_m=(-20.0, -20.0, 0.0),
            max_enu_m=(20.0, 20.0, 20.0),
            step_enu_m=(1.0, 1.0, 1.0),
            forward_range_m=None,
        )
        assoc_policy = f.AssociationPolicy(
            minimum_independent_stations=2,
            temporal_gate_ns=40_000_000,
            spatial_gate_m=0.6,
            ambiguity_score_margin=0.0,
            prediction_spatial_gate_m=1.5,
            maximum_hypotheses=1024,
            maximum_search_nodes=1024,
        )
        geom_policy = f.GeometryPolicy(
            minimum_independent_stations=2,
            minimum_intersection_angle_rad=0.02,
            maximum_condition_number=1e6,
            maximum_residual_m=1.0,
            robust_loss_definition=loss,
            robust_loss_scale_sigma=2.0,
            maximum_solver_iterations=15,
            convergence_tolerance_m=1e-6,
            motion_alignment_model=f.MotionAlignmentModel.TRACK_PREDICTION,
            conservative_speed_bound_mps=None,
            maximum_unaligned_span_ns=40_000_000,
        )
        trk_policy = f.TrackingPolicy(
            confirmation_measurement_count=2,
            confirmation_max_gap_ns=120_000_000,
            coast_after_ns=40_000_000,
            delete_after_ns=80_000_000,
            association_gate_mahalanobis_squared=16.0,
            initialization_spatial_gate_m=2.0,
            association_ambiguity_margin=0.0,
            maximum_assignment_search_nodes=1024,
            process_acceleration_covariance_enu_m2ps4=(
                (4.0, 0.0, 0.0),
                (0.0, 4.0, 0.0),
                (0.0, 0.0, 4.0),
            ),
        )
        cal_rules = (
            f.CalibrationUsageRule(
                usage=m.CalibrationUsage.VALID,
                action=f.CalibrationAction.ACCEPT,
                geometry_weight_scale=1.0,
            ),
            f.CalibrationUsageRule(
                usage=m.CalibrationUsage.FROZEN,
                action=f.CalibrationAction.ACCEPT,
                geometry_weight_scale=0.5,
            ),
            f.CalibrationUsageRule(
                usage=m.CalibrationUsage.STALE,
                action=f.CalibrationAction.QUARANTINE,
                geometry_weight_scale=0.0,
            ),
        )

        cand_mod = DirectEpipolarCandidateModule(
            search=search, minimum_independent_stations=assoc_policy.minimum_independent_stations
        )
        assoc_mod = EpipolarHungarianAssociationModule(policy=assoc_policy)
        geom_mod = GeometryRefinementModule(
            center_session_id=session_id,
            world_frame_id=world_id,
            policy=geom_policy,
            weights=CalibrationWeightingModule(rules=cal_rules),
        )
        trk_mod = CenterTrackingModule(
            center_session_id=session_id,
            clock_domain_id=clock_id,
            world_frame_id=world_id,
            policy=trk_policy,
        )

        py_frames = []
        for w in windows:
            preds = trk_mod.predict(clock_id, w.reference_time_ns)
            cands = cand_mod.generate(w, preds)
            assoc = assoc_mod.associate(w, cands, preds)
            if not assoc.selected_groups:
                geom = geom_mod.refine(w, assoc, preds)
            else:
                results: list[f.GeometryResult] = []
                for g in assoc.selected_groups:
                    g_preds = trk_mod.predict(clock_id, g.reference_time_ns)
                    single = f.AssociationBatch(
                        window=w.key,
                        selected_groups=(g,),
                        unassigned_ray_event_ids=(),
                        conflicts=(),
                        status=assoc.status,
                    )
                    results.extend(geom_mod.refine(w, single, g_preds).results)
                geom = f.GeometryBatch(window=w.key, results=tuple(results))
            meas = tuple(r.measurement for r in geom.results)
            located_times = [x.reference_time_ns for x in meas if x.status == m.FusionStatus.LOCATED]
            ev_time = max(located_times) if located_times else w.reference_time_ns
            trks = list(trk_mod.update(meas, clock_id, ev_time))
            horizon = max(w.reference_time_ns, ev_time)
            trks.extend(
                trk_mod.advance(
                    f.EventClockReading(
                        clock_domain_id=clock_id,
                        event_time_ns=horizon,
                        mapping_uncertainty_ns=0,
                    )
                )
            )
            py_frames.append((meas, tuple(trks)))

        payload = {
            "center_session_id": str(session_id),
            "clock_domain_id": clock_id,
            "world_frame_id": str(world_id),
            "search": _to_jsonable(search),
            "association_policy": _to_jsonable(assoc_policy),
            "geometry_policy": _to_jsonable(geom_policy),
            "tracking_policy": _to_jsonable(trk_policy),
            "calibration_usage_rules": [_to_jsonable(r) for r in cal_rules],
            "windows": [_pack_window(w) for w in windows],
        }
        proc = subprocess.run(
            [str(CENTER_PARITY_BIN)],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            check=True,
        )
        rs_frames = json.loads(proc.stdout)["frames"]
        self.assertEqual(len(rs_frames), len(py_frames))

        for (py_meas, py_trks), rs_frame in zip(py_frames, rs_frames, strict=True):
            rs_meas = rs_frame["measurements"]
            rs_trks = rs_frame["track_events"]
            self.assertEqual(len(py_meas), len(rs_meas))
            self.assertEqual(len(py_trks), len(rs_trks))
            for pm, rm in zip(py_meas, rs_meas, strict=True):
                self.assertEqual(str(pm.measurement_id), rm["measurement_id"])
                self.assertEqual(pm.status.value, rm["status"])
                if pm.position_enu_m is not None:
                    np.testing.assert_allclose(
                        pm.position_enu_m, rm["position_enu_m"], rtol=0.0, atol=1e-11
                    )
                if pm.conditional_position_covariance_enu_m2 is not None:
                    np.testing.assert_allclose(
                        pm.conditional_position_covariance_enu_m2,
                        rm["conditional_position_covariance_enu_m2"],
                        rtol=0.0,
                        atol=1e-11,
                    )
            for pt, rt in zip(py_trks, rs_trks, strict=True):
                self.assertEqual(str(pt.track_id), rt["track_id"])
                self.assertEqual(pt.lifecycle.value, rt["lifecycle"])
                if pt.position_enu_m is not None:
                    np.testing.assert_allclose(
                        pt.position_enu_m, rt["position_enu_m"], rtol=0.0, atol=1e-11
                    )
                if pt.velocity_enu_mps is not None:
                    np.testing.assert_allclose(
                        pt.velocity_enu_mps, rt["velocity_enu_mps"], rtol=0.0, atol=1e-11
                    )

    def test_least_squares_parity(self) -> None:
        self._run_parity_scenario("least_squares")

    def test_huber_parity(self) -> None:
        self._run_parity_scenario("huber")


if __name__ == "__main__":
    unittest.main()
