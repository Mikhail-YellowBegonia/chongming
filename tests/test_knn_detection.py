"""Unit tests for KNN and KNN|FD(mean+k*std) workbench foreground detection."""

from __future__ import annotations

import unittest

import numpy as np

from chongming.contracts import (
    CameraFrame,
    CameraRole,
    CaptureTime,
    ConfigDigest,
    FrameDifferencePolicy,
    FrameId,
    ImagePlane,
    PixelFormat,
    ProcessingStatus,
    SessionId,
    StationId,
)
from chongming.modules.workbench_device import DETECTION_ID, WorkbenchMotionModule
from chongming.vision.knn import KNNConfig, KNNStage
from chongming.vision.pipeline import PipelineContext


def _make_bgr_frame(
    frame_idx: int,
    width: int = 64,
    height: int = 64,
    target: tuple[int, int, int, tuple[int, int, int]] | None = None,
) -> CameraFrame:
    img = np.full((height, width, 3), 40, dtype=np.uint8)
    if target is not None:
        cx, cy, radius, color = target
        y0 = max(0, cy - radius)
        y1 = min(height, cy + radius + 1)
        x0 = max(0, cx - radius)
        x1 = min(width, cx + radius + 1)
        img[y0:y1, x0:x1] = color
    start_ns = frame_idx * 20_000_000
    return CameraFrame(
        station_id=StationId("st-1"),
        station_session_id=SessionId("sess-1"),
        camera_role=CameraRole.MAIN,
        frame_id=FrameId(f"f-{frame_idx}"),
        camera_config_ref=ConfigDigest("cfg-1"),
        capture_time=CaptureTime(
            clock_domain_id="clk-1",
            exposure_start_ns=start_ns,
            exposure_end_ns=start_ns + 1_000_000,
            clock_uncertainty_ns=100,
            rolling_shutter_model="",
        ),
        image=ImagePlane(
            width_px=width,
            height_px=height,
            pixel_format=PixelFormat.BGR8,
            row_stride_bytes=width * 3,
            pixels=img.tobytes(),
        ),
    )


def _make_knn_policy(mode: str) -> FrameDifferencePolicy:
    return FrameDifferencePolicy(
        algorithm_id=DETECTION_ID,
        downsample_factor=2,
        mode=mode,
        threshold=5.0,
        morphology_kernel_size=3,
        apply_opening=False,
        apply_closing=False,
        score_increment=1.0,
        score_decay=0.1,
        mask_threshold=5.0,
        occupancy_dilation_size=5,
        minimum_component_area_px2=4.0,
        maximum_component_area_px2=5000.0,
        blob_dilation_size=0,
        blob_merge_gap_px=10.0,
        apply_occupancy=True,
        knn_history=100,
        knn_dist2_threshold=400.0,
        fd_float_sigma_k=8.0,
        fd_float_min_threshold=10.0,
        fd_float_max_threshold=40.0,
        fd_float_ema_alpha=0.1,
    )


class TestKNNDetection(unittest.TestCase):
    def test_knn_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            KNNConfig(history=0)
        with self.assertRaises(ValueError):
            KNNConfig(dist2_threshold=0.0)
        with self.assertRaises(ValueError):
            KNNConfig(fd_float_min_threshold=50.0, fd_float_max_threshold=40.0)
        with self.assertRaises(ValueError):
            KNNConfig(fd_float_ema_alpha=0.0)

    def test_frame_difference_policy_accepts_knn_modes(self) -> None:
        for mode in ("knn", "knn_fd"):
            policy = _make_knn_policy(mode)
            self.assertEqual(policy.mode, mode)

    def test_knn_stage_detects_target_and_updates_floating_fd_ema(self) -> None:
        stage = KNNStage(KNNConfig(history=50, dist2_threshold=400.0, fuse_floating_fd=True))
        bg = np.full((32, 32, 3), 30, dtype=np.uint8)
        for i in range(15):
            ctx = PipelineContext(frame=bg, timestamp=float(i) * 0.02, preprocessed=bg)
            stage.process(ctx)
            assert ctx.motion_mask is not None
            if i >= 12:
                self.assertEqual(int(ctx.motion_mask.sum()), 0)

        fg = bg.copy()
        fg[12:18, 12:18] = (200, 200, 200)
        ctx = PipelineContext(frame=fg, timestamp=0.30, preprocessed=fg)
        stage.process(ctx)
        assert ctx.motion_mask is not None
        self.assertGreater(int(np.count_nonzero(ctx.motion_mask)), 0)
        self.assertGreaterEqual(stage._ema_th, 10.0)
        self.assertLessEqual(stage._ema_th, 40.0)

    def test_workbench_motion_module_knn_and_knn_fd(self) -> None:
        for mode in ("knn", "knn_fd"):
            policy = _make_knn_policy(mode)
            module = WorkbenchMotionModule(policy=policy)
            for idx in range(1, 20):
                batch = module.detect(_make_bgr_frame(idx))
                self.assertEqual(batch.processing_status, ProcessingStatus.PROCESSED)
                if idx >= 15:
                    self.assertEqual(len(batch.candidates), 0)

            batch = module.detect(_make_bgr_frame(20, target=(32, 32, 4, (200, 200, 200))))
            self.assertEqual(batch.processing_status, ProcessingStatus.PROCESSED)
            self.assertEqual(len(batch.candidates), 1, f"mode={mode}")
            cx, cy = batch.candidates[0].centroid_px
            self.assertAlmostEqual(cx, 32.0, delta=2.0)
            self.assertAlmostEqual(cy, 32.0, delta=2.0)


if __name__ == "__main__":
    unittest.main()
