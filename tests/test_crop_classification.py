"""Unit tests for Edge LRU crop sampling, proto roundtrips, and Center track classification."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from chongming.bus.codec import (
    target_crop_event_from_proto,
    target_crop_event_to_proto,
    track_classification_event_from_proto,
    track_classification_event_to_proto,
)
from chongming.contracts import model as m
from chongming.modules.classification import (
    CenterTrackClassificationModule,
    MockTargetClassifier,
    TrackClassificationPolicy,
)
from chongming.modules.crop_sampler import CropUploadPolicy, EdgeCropSampler
from chongming.modules.yolo_classifier import (
    OnnxYoloCropClassifier,
    _letterbox_bgr,
    parse_yolo_crop_scores,
)
from chongming.ports.classification import ClassificationObservation


def _dummy_frame(sid: str, fidx: int, t_ns: int) -> m.CameraFrame:
    img = np.full((240, 320, 3), 120, dtype=np.uint8)
    img[60:80, 80:100] = 240
    img[140:160, 200:220] = 30
    ct = m.CaptureTime(
        clock_domain_id="clk",
        exposure_start_ns=t_ns,
        exposure_end_ns=t_ns,
        clock_uncertainty_ns=0,
        rolling_shutter_model="none",
    )
    return m.CameraFrame(
        station_id=m.StationId(sid),
        station_session_id=m.SessionId(f"sess-{sid}"),
        camera_role=m.CameraRole.MAIN,
        frame_id=m.FrameId(f"f-{fidx}"),
        capture_time=ct,
        image=m.ImagePlane(
            width_px=320,
            height_px=240,
            pixel_format=m.PixelFormat.BGR8,
            row_stride_bytes=320 * 3,
            pixels=img.tobytes(),
        ),
        camera_config_ref=m.ConfigDigest("cfg-1"),
    )


def _dummy_ray_and_obs(
    frame: m.CameraFrame, seq: int, track_id: str, cx: float, cy: float
) -> tuple[m.RayEvent, m.Observation2D]:
    sid = frame.station_id
    sess = frame.station_session_id
    sdef = m.ScoreDefinition(
        definition_id="blob",
        kind=m.ScoreKind.RANKING,
        minimum=0.0,
        maximum=None,
        cross_station_comparison_group=None,
    )
    fref = m.FrameRef(
        station_id=sid,
        station_session_id=sess,
        camera_role=m.CameraRole.MAIN,
        frame_id=frame.frame_id,
    )
    obs = m.Observation2D(
        main_frame_ref=fref,
        capture_time=frame.capture_time,
        centroid_px=(cx, cy),
        centroid_covariance_px2=None,
        detection_score=1.0,
        detection_score_definition=sdef,
        local_track_id=m.LocalTrackId(track_id),
        track_quality=None,
        track_quality_definition=None,
    )
    cal_ref = m.CalibrationSolutionRef(
        station_id=sid,
        station_session_id=sess,
        solution_id=m.CalibrationSolutionId("cal-1"),
    )
    pt0 = m.ProcessingTime(clock_domain_id="clk", time_ns=0)
    ti = m.TimeInterval(clock_domain_id="clk", start_ns=0, end_ns=10**12)
    ray = m.RayEvent(
        envelope=m.EventEnvelope(
            schema_version="event-v1",
            event_type=m.EventType.RAY,
            station_id=sid,
            station_session_id=sess,
            sequence_no=seq,
            station_config_digest=frame.camera_config_ref,
        ),
        frame_id=frame.frame_id,
        local_track_id=m.LocalTrackId(track_id),
        capture_time=frame.capture_time,
        world_frame_id=m.WorldFrameId("world"),
        calibration_solution_ref=cal_ref,
        calibration_usage=m.CalibrationUsage.VALID,
        calibration_evidence=m.CalibrationUseEvidence(
            state_version=1,
            last_trusted_time=pt0,
            solution_accepted_time=pt0,
            solution_reference_capture_time=frame.capture_time,
            solution_valid_interval=ti,
            usable_interval=ti,
            reason_codes=(),
        ),
        ray_origin_enu_m=(0.0, 0.0, 1.0),
        ray_direction_enu_unit=(1.0, 0.0, 0.0),
        uncertainty=m.RayUncertainty(
            model="tangent_gaussian_v1",
            tangent_u_enu_unit=(0.0, 1.0, 0.0),
            tangent_v_enu_unit=(0.0, 0.0, 1.0),
            independent_angular_covariance_rad2=((1e-6, 0.0), (0.0, 1e-6)),
            independent_origin_covariance_m2=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            shared_installation_state_ref=m.InstallationStateRef(
                station_id=sid, config_digest=frame.camera_config_ref, state_version="1"
            ),
            shared_calibration_solution_ref=cal_ref,
        ),
        detection_score=1.0,
        detection_score_definition=sdef,
        track_quality=None,
        track_quality_definition=None,
        quality_flags=(),
    )
    return ray, obs


class _SequenceMockClassifier:
    def __init__(self, outputs: list[ClassificationObservation]) -> None:
        self._outputs = list(outputs)
        self._idx = 0

    @property
    def classifier_id(self) -> str:
        return "seq-mock-v1"

    def classify(self, crop: m.TargetCropEvent) -> ClassificationObservation | None:
        del crop
        if self._idx >= len(self._outputs):
            return None
        out = self._outputs[self._idx]
        self._idx += 1
        return out


class TestCropAndClassificationPipeline(unittest.TestCase):
    def test_edge_lru_fair_revisit_and_proto_roundtrip(self) -> None:
        policy = CropUploadPolicy(
            enabled=True,
            max_crops_per_sec=2.0,
            max_bytes_per_sec=16_384,
            min_revisit_interval_ns=500_000_000,
            crop_size_px=64,
            source_crop_side_px=64,
            jpeg_quality=75,
        )
        sampler = EdgeCropSampler(policy)
        counts: dict[str, int] = {"tA": 0, "tB": 0}
        emitted_crops: list[m.TargetCropEvent] = []
        seq = 1
        # Simulate 5 seconds at 25 Hz (125 frames) with two persistent targets
        for fidx in range(125):
            t_ns = fidx * 40_000_000
            frame = _dummy_frame("s1", fidx, t_ns)
            r1, o1 = _dummy_ray_and_obs(frame, seq, "tA", 90.0, 70.0)
            r2, o2 = _dummy_ray_and_obs(frame, seq + 1, "tB", 210.0, 150.0)
            seq += 2
            batch = m.DetectionBatch(
                main_frame_ref=o1.main_frame_ref,
                capture_time=frame.capture_time,
                processing_status=m.ProcessingStatus.PROCESSED,
                observations=(o1, o2),
                reason_codes=(),
            )
            crops = sampler.sample(frame=frame, detections=batch, rays=(r1, r2))
            for c in crops:
                emitted_crops.append(c)
                assert c.local_track_id is not None
                counts[str(c.local_track_id)] += 1

        # At 2 Hz over 5s, expect ~10-11 crops split evenly between tA and tB.
        self.assertGreaterEqual(len(emitted_crops), 9)
        self.assertLessEqual(len(emitted_crops), 12)
        self.assertLessEqual(abs(counts["tA"] - counts["tB"]), 1)

        # Protobuf roundtrip check
        pb = target_crop_event_to_proto(emitted_crops[0])
        restored = target_crop_event_from_proto(pb)
        self.assertEqual(restored, emitted_crops[0])

    def test_center_ray_id_binding_pending_flush_and_multiview_fusion(self) -> None:
        # 1 noisy bird observation followed by 2 strong uav observations -> fused to confirmed uav
        seq_clf = _SequenceMockClassifier(
            [
                ClassificationObservation(
                    label="bird",
                    confidence=0.60,
                    class_scores=(
                        m.ClassScore(label="bird", probability=0.60),
                        m.ClassScore(label="uav", probability=0.40),
                    ),
                    classifier_id="seq-mock-v1",
                ),
                ClassificationObservation(
                    label="uav",
                    confidence=0.92,
                    class_scores=(
                        m.ClassScore(label="uav", probability=0.92),
                        m.ClassScore(label="bird", probability=0.08),
                    ),
                    classifier_id="seq-mock-v1",
                ),
                ClassificationObservation(
                    label="uav",
                    confidence=0.95,
                    class_scores=(
                        m.ClassScore(label="uav", probability=0.95),
                        m.ClassScore(label="bird", probability=0.05),
                    ),
                    classifier_id="seq-mock-v1",
                ),
            ]
        )
        mod = CenterTrackClassificationModule(
            center_session_id=m.SessionId("center-1"),
            clock_domain_id="clk",
            classifier=seq_clf,
            policy=TrackClassificationPolicy(
                confirmation_evidence_count=2,
                confirmation_confidence=0.75,
            ),
        )
        sampler = EdgeCropSampler(
            CropUploadPolicy(max_crops_per_sec=10.0, min_revisit_interval_ns=0)
        )

        # Station 1 & Station 2 produce crops with DIFFERENT local_track_ids (t1 vs t99)
        f1 = _dummy_frame("s1", 1, 1_000_000_000)
        r1, o1 = _dummy_ray_and_obs(f1, 10, "t1", 90.0, 70.0)
        (crop1,) = sampler.sample(
            frame=f1,
            detections=m.DetectionBatch(
                main_frame_ref=o1.main_frame_ref,
                capture_time=f1.capture_time,
                processing_status=m.ProcessingStatus.PROCESSED,
                observations=(o1,),
                reason_codes=(),
            ),
            rays=(r1,),
        )
        f2 = _dummy_frame("s2", 1, 1_000_000_000)
        r2, o2 = _dummy_ray_and_obs(f2, 20, "t99", 90.0, 70.0)
        (crop2,) = sampler.sample(
            frame=f2,
            detections=m.DetectionBatch(
                main_frame_ref=o2.main_frame_ref,
                capture_time=f2.capture_time,
                processing_status=m.ProcessingStatus.PROCESSED,
                observations=(o2,),
                reason_codes=(),
            ),
            rays=(r2,),
        )

        # Crop1 arrives BEFORE Center seals the window -> buffered cleanly.
        self.assertIsNone(mod.ingest_crop(crop1))

        # Center seals measurement linking both rays -> global track_id "center:trk-42".
        meas = m.FusionMeasurement(
            center_session_id=m.SessionId("center-1"),
            measurement_id=m.MeasurementId("m-1"),
            clock_domain_id="clk",
            world_frame_id=m.WorldFrameId("world"),
            reference_time_ns=1_000_000_000,
            support_exposure_span_ns=0,
            status=m.FusionStatus.LOCATED,
            position_enu_m=(1.0, 2.0, 3.0),
            conditional_position_covariance_enu_m2=None,
            motion_alignment=None,
            supporting_ray_event_ids=(
                crop1.related_ray_event_id,
                crop2.related_ray_event_id,
            ),
            supporting_station_ids=(m.StationId("s1"), m.StationId("s2")),
            residuals_m=(0.01, 0.01),
            geometry_condition=2.0,
            minimum_intersection_angle_rad=0.5,
            association_hypothesis_id="h-1",
            reason_codes=(),
        )
        trk = m.TrackEvent(
            center_session_id=m.SessionId("center-1"),
            track_id=m.TrackId("center:trk-42"),
            clock_domain_id="clk",
            world_frame_id=m.WorldFrameId("world"),
            event_time_ns=1_000_000_000,
            lifecycle=m.TrackLifecycle.CONFIRMED,
            position_enu_m=(1.0, 2.0, 3.0),
            velocity_enu_mps=(0.0, 0.0, 0.0),
            conditional_state_covariance=None,
            source_measurement_refs=(
                m.MeasurementRef(
                    center_session_id=m.SessionId("center-1"),
                    measurement_id=m.MeasurementId("m-1"),
                ),
            ),
            reason_codes=(),
        )
        flushed = mod.observe_fusion_outputs((meas,), (trk,))
        self.assertEqual(len(flushed), 1)
        self.assertEqual(flushed[0].track_id, m.TrackId("center:trk-42"))
        self.assertEqual(flushed[0].label, "bird")
        self.assertFalse(flushed[0].confirmed)

        # Crop2 arrives from station 2 -> resolves immediately to same global track_id.
        ev2 = mod.ingest_crop(crop2)
        assert ev2 is not None
        self.assertEqual(ev2.track_id, m.TrackId("center:trk-42"))
        self.assertEqual(ev2.label, "uav")
        self.assertEqual(ev2.evidence_count, 2)

        # Crop3 arrives on the same track -> confirms "uav" above 0.75.
        ev3 = mod.ingest_crop(crop2)
        assert ev3 is not None
        self.assertEqual(ev3.label, "uav")
        self.assertTrue(ev3.confirmed)
        self.assertGreaterEqual(ev3.confidence, 0.75)

        # Protobuf roundtrip check for TrackClassificationEvent
        pb_cls = track_classification_event_to_proto(ev3)
        self.assertEqual(track_classification_event_from_proto(pb_cls), ev3)

    def test_mock_classifier_returns_expected_scores(self) -> None:
        clf = MockTargetClassifier(default_label="uav", default_confidence=0.85)
        f1 = _dummy_frame("s1", 1, 1_000_000_000)
        r1, o1 = _dummy_ray_and_obs(f1, 1, "t1", 90.0, 70.0)
        sampler = EdgeCropSampler(CropUploadPolicy())
        (crop,) = sampler.sample(
            frame=f1,
            detections=m.DetectionBatch(
                main_frame_ref=o1.main_frame_ref,
                capture_time=f1.capture_time,
                processing_status=m.ProcessingStatus.PROCESSED,
                observations=(o1,),
                reason_codes=(),
            ),
            rays=(r1,),
        )
        obs = clf.classify(crop)
        assert obs is not None
        self.assertEqual(obs.label, "uav")
        self.assertAlmostEqual(obs.confidence, 0.85)

    def test_yolo_letterbox_and_score_parser(self) -> None:
        img = np.zeros((48, 96, 3), dtype=np.uint8)
        lb = _letterbox_bgr(img, 64)
        self.assertEqual(lb.shape, (64, 64, 3))

        # 1-class (1, 5, 10) high-confidence UAV detection
        raw_pos = np.zeros((1, 5, 10), dtype=np.float32)
        raw_pos[0, 4, 3] = 0.88
        lbl, conf, scores = parse_yolo_crop_scores(raw_pos, class_names=("uav",))
        self.assertEqual(lbl, "uav")
        self.assertAlmostEqual(conf, 0.88, places=4)
        self.assertEqual(len(scores), 2)

        # 1-class (1, 5, 10) background crop
        raw_neg = np.zeros((1, 5, 10), dtype=np.float32)
        raw_neg[0, 4, :] = 0.02
        lbl_n, conf_n, _ = parse_yolo_crop_scores(raw_neg, class_names=("uav",))
        self.assertEqual(lbl_n, "non_uav")
        self.assertGreaterEqual(conf_n, 0.90)

        # Multi-class (1, 7, 8)
        raw_multi = np.zeros((1, 7, 8), dtype=np.float32)
        raw_multi[0, 5, 2] = 0.78
        lbl_m, conf_m, scores_m = parse_yolo_crop_scores(
            raw_multi, class_names=("uav", "bird", "plane")
        )
        self.assertEqual(lbl_m, "bird")
        self.assertGreater(conf_m, 0.5)
        self.assertEqual(len(scores_m), 4)

    def test_onnx_yolo_crop_classifier_smoke_when_local_model_present(self) -> None:
        model_path = (
            Path(__file__).resolve().parent.parent
            / "external-projects"
            / "benchmark-models"
            / "yolo11n_drone.onnx"
        )
        if not model_path.is_file():
            self.skipTest(f"local ONNX model not present: {model_path}")
        clf = OnnxYoloCropClassifier(model_path, input_size=640, class_names=("uav",))
        f1 = _dummy_frame("s1", 1, 1_000_000_000)
        r1, o1 = _dummy_ray_and_obs(f1, 1, "t1", 90.0, 70.0)
        (crop,) = EdgeCropSampler(CropUploadPolicy()).sample(
            frame=f1,
            detections=m.DetectionBatch(
                main_frame_ref=o1.main_frame_ref,
                capture_time=f1.capture_time,
                processing_status=m.ProcessingStatus.PROCESSED,
                observations=(o1,),
                reason_codes=(),
            ),
            rays=(r1,),
        )
        obs = clf.classify(crop)
        assert obs is not None
        self.assertIn(obs.label, {"uav", "non_uav"})
        self.assertGreater(obs.confidence, 0.0)
        self.assertLessEqual(obs.confidence, 1.0)


if __name__ == "__main__":
    unittest.main()
