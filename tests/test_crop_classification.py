"""Unit tests for Edge LRU crop sampling, proto roundtrips, and Center track classification."""

from __future__ import annotations

import unittest
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from chongming.bus.codec import (
    target_crop_event_from_proto,
    target_crop_event_to_proto,
    track_classification_event_from_proto,
    track_classification_event_to_proto,
)
from chongming.contracts import device as d
from chongming.contracts import model as m
from chongming.modules.classification import (
    CenterTrackClassificationModule,
    MockTargetClassifier,
    TrackClassificationPolicy,
)
from chongming.modules.crop_sampler import CropUploadPolicy, EdgeCropSampler
from chongming.modules.yolo_classifier import (
    MosaicGutterMode,
    MosaicLayout,
    MosaicTile,
    OnnxYoloCropClassifier,
    _compose_mosaic,
    _layout_grid_tiles,
    _layout_shelf_tiles,
    _letterbox_bgr,
    parse_yolo_crop_scores,
    parse_yolo_mosaic_scores,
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
            dynamic_crop_sizing=False,
            require_confirmed_track=False,
            min_track_history_frames=1,
            min_track_displacement_px=0.0,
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
            CropUploadPolicy(
                max_crops_per_sec=10.0,
                min_revisit_interval_ns=0,
                dynamic_crop_sizing=False,
                require_confirmed_track=False,
                min_track_history_frames=1,
                min_track_displacement_px=0.0,
            )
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
        sampler = EdgeCropSampler(
            CropUploadPolicy(
                dynamic_crop_sizing=False,
                require_confirmed_track=False,
                min_track_history_frames=1,
                min_track_displacement_px=0.0,
            )
        )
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
        (crop,) = EdgeCropSampler(
            CropUploadPolicy(
                dynamic_crop_sizing=False,
                require_confirmed_track=False,
                min_track_history_frames=1,
                min_track_displacement_px=0.0,
            )
        ).sample(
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

    def test_edge_sampler_gates_unconfirmed_short_and_static_tracks(self) -> None:
        sampler = EdgeCropSampler(
            CropUploadPolicy(
                max_crops_per_sec=10.0,
                min_revisit_interval_ns=0,
                require_confirmed_track=True,
                min_track_history_frames=5,
                min_track_displacement_px=3.0,
            )
        )

        def step(
            fidx: int,
            *,
            lifecycle: str,
            cx: float,
            cy: float,
        ) -> tuple[m.TargetCropEvent, ...]:
            frame = _dummy_frame("s1", fidx, (fidx + 1) * 40_000_000)
            ray, obs = _dummy_ray_and_obs(frame, fidx + 1, "t1", cx, cy)
            track = d.Track2DState(
                main_frame_ref=obs.main_frame_ref,
                local_track_id=m.LocalTrackId("t1"),
                capture_time=frame.capture_time,
                centroid_px=(cx, cy),
                velocity_pxps=(0.0, 0.0),
                lifecycle=lifecycle,
                track_quality=1.0 if lifecycle == "confirmed" else 0.5,
                track_quality_definition=obs.detection_score_definition,
                bounding_box_px=(cx - 10.0, cy - 10.0, 20.0, 20.0),
                area_px2=250.0,
                lifetime_frames=fidx + 1,
                consecutive_hits=fidx + 1,
            )
            batch = m.DetectionBatch(
                main_frame_ref=obs.main_frame_ref,
                capture_time=frame.capture_time,
                processing_status=m.ProcessingStatus.PROCESSED,
                observations=(obs,),
                reason_codes=(),
            )
            return sampler.sample(frame=frame, detections=batch, rays=(ray,), tracks=(track,))

        # Frame 0..3: <5 frames -> never emitted even if confirmed or moving
        for idx in range(4):
            self.assertEqual(step(idx, lifecycle="confirmed", cx=100.0 + idx * 2.0, cy=100.0), ())
        # Frame 4 (5 frames total), displaced >= 3 px, but tentative -> blocked
        self.assertEqual(step(4, lifecycle="tentative", cx=108.0, cy=100.0), ())
        # Frame 5 (6 frames total), confirmed and displaced -> sampled
        emitted = step(5, lifecycle="confirmed", cx=110.0, cy=100.0)
        self.assertEqual(len(emitted), 1)

        # Static lamp glint: confirmed and 6 frames long, but < 3 px displacement -> blocked
        sampler_static = EdgeCropSampler(
            CropUploadPolicy(
                max_crops_per_sec=10.0,
                min_revisit_interval_ns=0,
                require_confirmed_track=True,
                min_track_history_frames=5,
                min_track_displacement_px=3.0,
            )
        )
        for idx in range(6):
            frame = _dummy_frame("s1", idx, (idx + 1) * 40_000_000)
            ray, obs = _dummy_ray_and_obs(frame, idx + 1, "lamp", 50.0 + (idx % 2) * 0.4, 60.0)
            track = d.Track2DState(
                main_frame_ref=obs.main_frame_ref,
                local_track_id=m.LocalTrackId("lamp"),
                capture_time=frame.capture_time,
                centroid_px=obs.centroid_px,
                velocity_pxps=(0.0, 0.0),
                lifecycle="confirmed",
                track_quality=1.0,
                track_quality_definition=obs.detection_score_definition,
                bounding_box_px=(46.0, 56.0, 8.0, 8.0),
                area_px2=40.0,
                lifetime_frames=idx + 1,
                consecutive_hits=idx + 1,
            )
            batch = m.DetectionBatch(
                main_frame_ref=obs.main_frame_ref,
                capture_time=frame.capture_time,
                processing_status=m.ProcessingStatus.PROCESSED,
                observations=(obs,),
                reason_codes=(),
            )
            self.assertEqual(
                sampler_static.sample(frame=frame, detections=batch, rays=(ray,), tracks=(track,)),
                (),
            )

    def test_edge_sampler_scales_crop_dynamically_from_blob_size(self) -> None:
        sampler = EdgeCropSampler(
            CropUploadPolicy(
                max_crops_per_sec=10.0,
                min_revisit_interval_ns=0,
                crop_size_px=96,
                source_crop_side_px=96,
                max_crop_size_px=192,
                max_source_crop_side_px=224,
                dynamic_crop_sizing=True,
                blob_crop_scale_factor=2.0,
                require_confirmed_track=True,
                min_track_history_frames=1,
                min_track_displacement_px=0.0,
            )
        )
        frame = _dummy_frame("s1", 1, 1_000_000_000)
        ray_big, obs_big = _dummy_ray_and_obs(frame, 1, "big", 160.0, 120.0)
        track_big = d.Track2DState(
            main_frame_ref=obs_big.main_frame_ref,
            local_track_id=m.LocalTrackId("big"),
            capture_time=frame.capture_time,
            centroid_px=(160.0, 120.0),
            velocity_pxps=(20.0, 0.0),
            lifecycle="confirmed",
            track_quality=1.0,
            track_quality_definition=obs_big.detection_score_definition,
            bounding_box_px=(105.0, 80.0, 110.0, 80.0),
            area_px2=2400.0,
            lifetime_frames=5,
            consecutive_hits=5,
        )
        batch_big = m.DetectionBatch(
            main_frame_ref=obs_big.main_frame_ref,
            capture_time=frame.capture_time,
            processing_status=m.ProcessingStatus.PROCESSED,
            observations=(obs_big,),
            reason_codes=(),
        )
        (crop_big,) = sampler.sample(
            frame=frame, detections=batch_big, rays=(ray_big,), tracks=(track_big,)
        )
        self.assertEqual(crop_big.crop_width_px, 220)
        self.assertEqual(crop_big.crop_height_px, 220)
        self.assertEqual(crop_big.encoded_width_px, 192)
        self.assertEqual(crop_big.encoded_height_px, 192)

        ray_small, obs_small = _dummy_ray_and_obs(frame, 2, "small", 100.0, 100.0)
        track_small = d.Track2DState(
            main_frame_ref=obs_small.main_frame_ref,
            local_track_id=m.LocalTrackId("small"),
            capture_time=frame.capture_time,
            centroid_px=(100.0, 100.0),
            velocity_pxps=(10.0, 0.0),
            lifecycle="confirmed",
            track_quality=1.0,
            track_quality_definition=obs_small.detection_score_definition,
            bounding_box_px=(94.0, 95.0, 12.0, 10.0),
            area_px2=60.0,
            lifetime_frames=5,
            consecutive_hits=5,
        )
        batch_small = m.DetectionBatch(
            main_frame_ref=obs_small.main_frame_ref,
            capture_time=frame.capture_time,
            processing_status=m.ProcessingStatus.PROCESSED,
            observations=(obs_small,),
            reason_codes=(),
        )
        (crop_small,) = sampler.sample(
            frame=_dummy_frame("s1", 2, 2_000_000_000),
            detections=batch_small,
            rays=(ray_small,),
            tracks=(track_small,),
        )
        self.assertEqual(crop_small.crop_width_px, 96)
        self.assertEqual(crop_small.encoded_width_px, 96)

        # If a large track momentarily flickers down to a small rotor fragment,
        # rolling peak blob extent preserves the larger crop window.
        frame3 = _dummy_frame("s1", 3, 3_000_000_000)
        ray_big_frag, obs_big_frag = _dummy_ray_and_obs(frame3, 3, "big", 162.0, 121.0)
        track_big_frag = d.Track2DState(
            main_frame_ref=obs_big_frag.main_frame_ref,
            local_track_id=m.LocalTrackId("big"),
            capture_time=frame3.capture_time,
            centroid_px=(162.0, 121.0),
            velocity_pxps=(20.0, 0.0),
            lifecycle="confirmed",
            track_quality=1.0,
            track_quality_definition=obs_big_frag.detection_score_definition,
            bounding_box_px=(150.0, 110.0, 20.0, 20.0),
            area_px2=200.0,
            lifetime_frames=6,
            consecutive_hits=6,
        )
        batch_big_frag = m.DetectionBatch(
            main_frame_ref=obs_big_frag.main_frame_ref,
            capture_time=frame3.capture_time,
            processing_status=m.ProcessingStatus.PROCESSED,
            observations=(obs_big_frag,),
            reason_codes=(),
        )
        (crop_big_frag,) = sampler.sample(
            frame=frame3,
            detections=batch_big_frag,
            rays=(ray_big_frag,),
            tracks=(track_big_frag,),
        )
        self.assertEqual(crop_big_frag.crop_width_px, 220)
        self.assertEqual(crop_big_frag.encoded_width_px, 192)

    def test_letterbox_caps_upsampling_at_2x_with_padding(self) -> None:
        img = np.full((96, 96, 3), 210, dtype=np.uint8)
        canvas = _letterbox_bgr(img, 640, max_upscale=2.0)
        self.assertEqual(canvas.shape, (640, 640, 3))
        # Outer border must stay gray padding (114) while central 192x192 holds upscaled crop.
        self.assertEqual(int(canvas[0, 0, 0]), 114)
        self.assertEqual(int(canvas[223, 223, 0]), 114)
        self.assertEqual(int(canvas[224, 224, 0]), 210)
        self.assertEqual(int(canvas[415, 415, 0]), 210)
        self.assertEqual(int(canvas[416, 416, 0]), 114)

    def test_mosaic_parse_blocks_cross_tile_leakage(self) -> None:
        tiles = [
            MosaicTile(index=0, x=16, y=16, w=200, h=200, cell_x=16, cell_y=16, cell_w=296, cell_h=296),
            MosaicTile(
                index=1, x=328, y=16, w=200, h=200, cell_x=328, cell_y=16, cell_w=296, cell_h=296
            ),
        ]
        raw = np.zeros((1, 5, 4), dtype=np.float32)
        # Anchor 0: valid detection inside tile 0
        raw[0, :, 0] = [110.0, 110.0, 60.0, 60.0, 0.91]
        # Anchor 1: valid low score inside tile 1
        raw[0, :, 1] = [420.0, 110.0, 50.0, 50.0, 0.08]
        # Anchor 2: bogus giant box overflowing across cells (must be ignored by tile 1)
        raw[0, :, 2] = [420.0, 110.0, 480.0, 480.0, 0.99]
        # Anchor 3: gutter edge box outside tile content
        raw[0, :, 3] = [318.0, 318.0, 40.0, 40.0, 0.88]

        parsed = parse_yolo_mosaic_scores(raw, tiles, class_names=("uav",))
        self.assertEqual(parsed[0][0], "uav")
        self.assertAlmostEqual(parsed[0][1], 0.91, places=4)
        self.assertEqual(parsed[1][0], "non_uav")
        self.assertLess(parsed[1][2][1].probability, 0.1)

    def test_mosaic_layouts_and_all_gutter_modes_compose_cleanly(self) -> None:
        imgs = [
            np.full((96, 96, 3), 200, dtype=np.uint8),
            np.full((144, 144, 3), 80, dtype=np.uint8),
            np.full((192, 192, 3), 150, dtype=np.uint8),
            np.full((112, 128, 3), 40, dtype=np.uint8),
        ]
        modes: tuple[MosaicGutterMode, ...] = (
            "edge_replicate",
            "gray_114",
            "black_0",
            "global_mean",
            "blur_gradient",
        )
        for mode in modes:
            resized, tiles = _layout_grid_tiles(
                imgs, cols=2, rows=2, canvas_size=640, gutter_px=16, max_upscale=2.0
            )
            canvas = _compose_mosaic(
                resized, tiles, canvas_size=640, gutter_mode=mode, gutter_px=16
            )
            self.assertEqual(canvas.shape, (640, 640, 3))
            self.assertEqual(canvas.dtype, np.uint8)
            if mode == "black_0":
                self.assertEqual(int(canvas[0, 0, 0]), 0)
            elif mode == "gray_114":
                self.assertEqual(int(canvas[0, 0, 0]), 114)
            elif mode == "edge_replicate":
                # Outer border outside placed tile 0 (96*2=192 centered in 296 -> offset 52px inside cell)
                # waits for half_g=8 replicate halo adjacent to tile 0's edge (200)
                t0 = tiles[0]
                self.assertEqual(int(canvas[t0.y, t0.x - 4, 0]), 200)

        layouts: tuple[MosaicLayout, ...] = ("adaptive_grid", "grid_2x2", "grid_3x3", "shelf")
        for layout in layouts:
            if layout == "shelf":
                r_s, t_s = _layout_shelf_tiles(
                    imgs, canvas_size=640, gutter_px=16, max_upscale=2.0
                )
            else:
                cols = 3 if layout == "grid_3x3" else 2
                r_s, t_s = _layout_grid_tiles(
                    imgs, cols=cols, rows=cols, canvas_size=640, gutter_px=16, max_upscale=2.0
                )
            self.assertEqual(len(r_s), 4)
            self.assertEqual(len(t_s), 4)

    def test_batch_classifier_integration_flushes_by_size_and_timeout(self) -> None:
        from chongming.contracts.model import ClassScore

        batch_calls: list[int] = []

        class _CountingBatchClassifier:
            @property
            def classifier_id(self) -> str:
                return "counting-batch-v1"

            def classify(self, crop: m.TargetCropEvent) -> ClassificationObservation | None:
                del crop
                return ClassificationObservation(
                    label="uav",
                    confidence=0.9,
                    class_scores=(
                        ClassScore(label="uav", probability=0.9),
                        ClassScore(label="non_uav", probability=0.1),
                    ),
                    classifier_id=self.classifier_id,
                )

            def classify_batch(
                self, crops: Sequence[m.TargetCropEvent]
            ) -> list[ClassificationObservation | None]:
                batch_calls.append(len(crops))
                return [self.classify(c) for c in crops]

        mod = CenterTrackClassificationModule(
            center_session_id=m.SessionId("center-b"),
            clock_domain_id="clk",
            classifier=_CountingBatchClassifier(),
            policy=TrackClassificationPolicy(
                confirmation_evidence_count=2,
                confirmation_confidence=0.75,
                max_inference_batch_size=3,
                batch_flush_timeout_ns=200_000_000,
            ),
        )
        f0 = _dummy_frame("s1", 0, 1_000_000_000)
        f1 = _dummy_frame("s1", 1, 1_050_000_000)
        f2 = _dummy_frame("s1", 2, 1_100_000_000)
        f3 = _dummy_frame("s1", 3, 1_150_000_000)
        r0, o0 = _dummy_ray_and_obs(f0, 1, "t0", 90.0, 70.0)
        r1, o1 = _dummy_ray_and_obs(f1, 2, "t1", 95.0, 72.0)
        r2, o2 = _dummy_ray_and_obs(f2, 3, "t2", 100.0, 74.0)
        r3, o3 = _dummy_ray_and_obs(f3, 4, "t3", 105.0, 76.0)
        crops: list[tuple[int, m.RayEvent, m.TargetCropEvent]] = []
        for idx, (fr, r, o) in enumerate([(f0, r0, o0), (f1, r1, o1), (f2, r2, o2), (f3, r3, o3)]):
            (c,) = EdgeCropSampler(
                CropUploadPolicy(
                    max_crops_per_sec=100.0,
                    min_revisit_interval_ns=0,
                    dynamic_crop_sizing=False,
                    require_confirmed_track=False,
                    min_track_history_frames=1,
                    min_track_displacement_px=0.0,
                )
            ).sample(
                frame=fr,
                detections=m.DetectionBatch(
                    main_frame_ref=o.main_frame_ref,
                    capture_time=fr.capture_time,
                    processing_status=m.ProcessingStatus.PROCESSED,
                    observations=(o,),
                    reason_codes=(),
                ),
                rays=(r,),
            )
            crops.append((idx, r, c))

        # Bind all 4 rays to one global track
        meas = [
            m.FusionMeasurement(
                center_session_id=m.SessionId("center-b"),
                measurement_id=m.MeasurementId(f"m{idx}"),
                clock_domain_id="clk",
                world_frame_id=m.WorldFrameId("world"),
                reference_time_ns=1_000_000_000 + idx * 50_000_000,
                support_exposure_span_ns=0,
                status=m.FusionStatus.LOCATED,
                position_enu_m=(0.0, 100.0, 20.0),
                conditional_position_covariance_enu_m2=None,
                motion_alignment=None,
                supporting_ray_event_ids=(c.related_ray_event_id,),
                supporting_station_ids=(m.StationId("s1"),),
                residuals_m=(0.01,),
                geometry_condition=2.0,
                minimum_intersection_angle_rad=0.5,
                association_hypothesis_id="h-1",
                reason_codes=(),
            )
            for idx, r, c in crops
        ]
        tr = m.TrackEvent(
            center_session_id=m.SessionId("center-b"),
            track_id=m.TrackId("g-1"),
            clock_domain_id="clk",
            world_frame_id=m.WorldFrameId("world"),
            event_time_ns=1_000_000_000,
            lifecycle=m.TrackLifecycle.CONFIRMED,
            position_enu_m=(0.0, 100.0, 20.0),
            velocity_enu_mps=(0.0, 0.0, 0.0),
            conditional_state_covariance=None,
            source_measurement_refs=tuple(
                m.MeasurementRef(
                    center_session_id=m.SessionId("center-b"),
                    measurement_id=mm.measurement_id,
                )
                for mm in meas
            ),
            reason_codes=(),
        )
        mod.observe_fusion_outputs(meas, [tr], now_ns=1_150_000_000)

        # Ingest 2 -> stays buffered (< max_inference_batch_size=3 and < timeout 200ms)
        self.assertEqual(mod.ingest_crops([crops[0][2], crops[1][2]], now_ns=1_100_000_000), ())
        self.assertEqual(batch_calls, [])
        # Ingest 3rd -> triggers single batch call of 3!
        ev_full = mod.ingest_crops([crops[2][2]], now_ns=1_150_000_000)
        self.assertEqual(batch_calls, [3])
        self.assertEqual(len(ev_full), 3)
        self.assertTrue(ev_full[-1].confirmed)
        # Ingest 4th and flush after timeout >= 200ms -> classifies remaining 1
        self.assertEqual(mod.ingest_crops([crops[3][2]], now_ns=1_150_000_000), ())
        ev_to = mod.flush_batch(now_ns=1_400_000_000, force=False)
        self.assertEqual(len(ev_to), 1)

    def test_onnx_yolo_classify_batch_smoke_when_local_model_present(self) -> None:
        model_path = (
            Path(__file__).resolve().parent.parent
            / "external-projects"
            / "benchmark-models"
            / "yolo11n_drone.onnx"
        )
        if not model_path.is_file():
            self.skipTest(f"local ONNX model not present: {model_path}")
        clf = OnnxYoloCropClassifier(
            model_path,
            input_size=640,
            class_names=("uav",),
            mosaic_max_batch_size=4,
            mosaic_gutter_mode="edge_replicate",
        )
        sampler = EdgeCropSampler(
            CropUploadPolicy(
                max_crops_per_sec=100.0,
                min_revisit_interval_ns=0,
                dynamic_crop_sizing=False,
                require_confirmed_track=False,
                min_track_history_frames=1,
                min_track_displacement_px=0.0,
            )
        )
        batch_crops: list[m.TargetCropEvent] = []
        for idx in range(3):
            f = _dummy_frame("s1", idx, (idx + 1) * 1_000_000_000)
            r, o = _dummy_ray_and_obs(f, idx + 1, f"t{idx}", 90.0 + idx * 10.0, 70.0)
            (c,) = sampler.sample(
                frame=f,
                detections=m.DetectionBatch(
                    main_frame_ref=o.main_frame_ref,
                    capture_time=f.capture_time,
                    processing_status=m.ProcessingStatus.PROCESSED,
                    observations=(o,),
                    reason_codes=(),
                ),
                rays=(r,),
            )
            batch_crops.append(c)
        # Include an empty crop payload to check index preservation
        empty = m.TargetCropEvent(
            envelope=batch_crops[0].envelope,
            related_ray_event_id=batch_crops[0].related_ray_event_id,
            frame_id=batch_crops[0].frame_id,
            capture_time=batch_crops[0].capture_time,
            local_track_id=batch_crops[0].local_track_id,
            crop_x_px=0,
            crop_y_px=0,
            crop_width_px=32,
            crop_height_px=32,
            encoded_width_px=32,
            encoded_height_px=32,
            encoding="jpeg",
            quality=80,
            image_bytes=b"",
        )
        res = clf.classify_batch([batch_crops[0], empty, batch_crops[1], batch_crops[2]])
        self.assertEqual(len(res), 4)
        self.assertIsNotNone(res[0])
        self.assertIsNone(res[1])
        self.assertIsNotNone(res[2])
        self.assertIsNotNone(res[3])


if __name__ == "__main__":
    unittest.main()
