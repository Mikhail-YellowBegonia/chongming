"""Unit tests for Route-2 Electronic Image Stabilization (StabilizationStage)."""

from __future__ import annotations

import math
import unittest

import cv2
import numpy as np

from chongming.vision.pipeline import PipelineContext
from chongming.vision.stabilization import StabilizationConfig, StabilizationStage


class TestStabilizationStage(unittest.TestCase):
    def _make_textured_scene(self, w: int = 320, h: int = 240) -> np.ndarray:
        rng = np.random.default_rng(42)
        img = np.full((h, w, 3), 100, dtype=np.uint8)
        for _ in range(80):
            x = int(rng.integers(15, w - 15))
            y = int(rng.integers(15, h - 15))
            r = int(rng.integers(4, 12))
            c = tuple(int(v) for v in rng.integers(30, 230, size=3))
            cv2.rectangle(img, (x - r, y - r), (x + r, y + r), c, -1)
        return img

    def test_recovers_rigid_shift_and_rotation_and_masks_padding(self) -> None:
        base = self._make_textured_scene()
        stage = StabilizationStage(StabilizationConfig(padding_px=4, deadband_px=0.1))

        # Reference frame
        ctx0 = PipelineContext(frame=base, timestamp=0.0, preprocessed=base.copy())
        stage.process(ctx0)
        self.assertEqual(stage.last_offset, (0.0, 0.0, 0.0))

        # Shift by (+2.5, -1.8) px and rotate by +0.6 deg around origin
        h, w = base.shape[:2]
        ang = math.radians(0.6)
        m_shift = np.array(
            [
                [math.cos(ang), -math.sin(ang), 2.5],
                [math.sin(ang), math.cos(ang), -1.8],
            ],
            dtype=np.float64,
        )
        shaken = cv2.warpAffine(base, m_shift, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        ctx1 = PipelineContext(frame=shaken, timestamp=0.04, preprocessed=shaken.copy())
        stage.process(ctx1)

        dx, dy, dtheta = stage.last_offset
        # Compensation should undo the shift within 0.25 px
        self.assertAlmostEqual(dx, -2.5, delta=0.25)
        self.assertAlmostEqual(dy, 1.8, delta=0.25)
        self.assertAlmostEqual(math.degrees(dtheta), -0.6, delta=0.15)
        assert ctx1.preprocessed is not None
        # 4 px padding border must be zeroed
        self.assertEqual(int(ctx1.preprocessed[:4, :].max()), 0)
        self.assertEqual(int(ctx1.preprocessed[:, :4].max()), 0)
        # Interior residual error against reference should be much smaller than raw shaken diff
        raw_mae = float(
            np.mean(np.abs(shaken[10:-10, 10:-10].astype(float) - base[10:-10, 10:-10]))
        )
        stab_mae = float(
            np.mean(np.abs(ctx1.preprocessed[10:-10, 10:-10].astype(float) - base[10:-10, 10:-10]))
        )
        self.assertLess(stab_mae, raw_mae * 0.35)


if __name__ == "__main__":
    unittest.main()
