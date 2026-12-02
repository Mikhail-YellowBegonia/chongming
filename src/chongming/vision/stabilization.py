"""Route-2 Electronic Image Stabilization (EIS): reference-locked sparse LK + RANSAC rigid alignment."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from chongming.vision.pipeline import PipelineContext, Stage


@dataclass(frozen=True, kw_only=True)
class StabilizationConfig:
    """Configuration for fixed-camera reference-locked electronic image stabilization."""

    enabled: bool = True
    padding_px: int = 4
    max_corners: int = 100
    quality_level: float = 0.02
    min_distance_px: float = 20.0
    ransac_reproj_threshold_px: float = 1.5
    min_inliers: int = 12
    deadband_px: float = 0.15
    max_shift_px: float = 12.0
    use_phase_correlate_fallback: bool = True

    def __post_init__(self) -> None:
        if self.padding_px < 0:
            raise ValueError("padding_px must be non-negative")
        if self.max_corners < 8:
            raise ValueError("max_corners must be >= 8")
        if not (0.0 < self.quality_level < 1.0):
            raise ValueError("quality_level must be in (0, 1)")
        if self.min_inliers < 4:
            raise ValueError("min_inliers must be >= 4")
        if self.deadband_px < 0.0 or self.max_shift_px <= 0.0:
            raise ValueError("deadband_px must be >= 0 and max_shift_px > 0")


class StabilizationStage(Stage):
    """Align each preprocessed frame back to the static reference frame using sparse LK + RANSAC.

    Designed for fixed/semi-fixed cameras whose field of view includes static ground/structure
    references. Stores the estimated rigid offset ``(dx_px, dy_px, dtheta_rad)`` in
    ``context.debug_data["eis_offset"]`` for downstream drift monitoring (#85), and zeros a
    configurable ``padding_px`` border band on the warped frame so border reflections never
    trigger false foreground blobs.
    """

    def __init__(self, config: StabilizationConfig) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        self._ref_gray: np.ndarray | None = None
        self._ref_pts: np.ndarray | None = None
        self._hann: np.ndarray | None = None
        self._last_matrix: np.ndarray = np.array(
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
        )
        self.last_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def _detect_reference_points(
        self, gray: np.ndarray, static_mask: np.ndarray | None = None
    ) -> np.ndarray | None:
        h, w = gray.shape[:2]
        pad = max(self.config.padding_px + 4, 8)
        mask: np.ndarray = np.zeros((h, w), dtype=np.uint8)
        if h > 2 * pad and w > 2 * pad:
            mask[pad : h - pad, pad : w - pad] = 255
        else:
            mask[:, :] = 255
        if static_mask is not None and static_mask.shape == mask.shape:
            mask = cv2.bitwise_and(mask, static_mask)
        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.config.max_corners,
            qualityLevel=self.config.quality_level,
            minDistance=self.config.min_distance_px,
            mask=mask,
        )
        return pts

    def refresh_reference_points(self, static_mask: np.ndarray | None = None) -> None:
        """Optionally re-seed reference corners excluding dynamic regions (~occupancy_mask)."""
        if self._ref_gray is None:
            return
        pts = self._detect_reference_points(self._ref_gray, static_mask=static_mask)
        if pts is not None and len(pts) >= self.config.min_inliers:
            self._ref_pts = pts

    def _estimate_transform(
        self, gray: np.ndarray
    ) -> tuple[np.ndarray, tuple[float, float, float], int]:
        assert self._ref_gray is not None
        h, w = gray.shape[:2]
        # Primary Route 2: sparse pyramidal LK optical flow + RANSAC rigid (partial affine) fit.
        if self._ref_pts is not None and len(self._ref_pts) >= self.config.min_inliers:
            curr_pts, status, _err = cv2.calcOpticalFlowPyrLK(
                self._ref_gray,
                gray,
                self._ref_pts,
                np.empty_like(self._ref_pts),
                winSize=(21, 21),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
            )
            if curr_pts is not None and status is not None:
                good = status.reshape(-1) == 1
                p_ref = self._ref_pts[good]
                p_cur = curr_pts[good]
                if len(p_ref) >= self.config.min_inliers:
                    mat, inliers = cv2.estimateAffinePartial2D(
                        p_cur,
                        p_ref,
                        method=cv2.RANSAC,
                        ransacReprojThreshold=self.config.ransac_reproj_threshold_px,
                        maxIters=500,
                        confidence=0.99,
                    )
                    if mat is not None and inliers is not None:
                        n_in = int(np.sum(inliers))
                        if n_in >= self.config.min_inliers:
                            dx = float(mat[0, 2])
                            dy = float(mat[1, 2])
                            dtheta = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
                            scale = math.hypot(float(mat[0, 0]), float(mat[1, 0]))
                            # Enforce pure rigid (no zoom drift) and plausible shift bound.
                            if (
                                0.98 <= scale <= 1.02
                                and math.hypot(dx, dy) <= self.config.max_shift_px
                            ):
                                cos_t = math.cos(dtheta)
                                sin_t = math.sin(dtheta)
                                rigid = np.array(
                                    [[cos_t, -sin_t, dx], [sin_t, cos_t, dy]],
                                    dtype=np.float64,
                                )
                                return rigid, (dx, dy, dtheta), n_in

        # Fallback Route 1: phase correlation pure translation when features are sparse.
        if self.config.use_phase_correlate_fallback:
            if self._hann is None or self._hann.shape != (h, w):
                self._hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
            (sx, sy), resp = cv2.phaseCorrelate(
                gray.astype(np.float32), self._ref_gray.astype(np.float32), self._hann
            )
            if resp > 0.15 and math.hypot(sx, sy) <= self.config.max_shift_px:
                trans = np.array([[1.0, 0.0, float(sx)], [0.0, 1.0, float(sy)]], dtype=np.float64)
                return trans, (float(sx), float(sy), 0.0), 0

        return self._last_matrix.copy(), self.last_offset, 0

    def process(self, context: PipelineContext) -> None:
        if context.preprocessed is None:
            raise ValueError("StabilizationStage requires a preprocessed image")
        if not self.config.enabled:
            return

        image = context.preprocessed
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        h, w = gray.shape[:2]
        pad = self.config.padding_px

        if self._ref_gray is None:
            self._ref_gray = gray.copy()
            self._ref_pts = self._detect_reference_points(self._ref_gray)
            self.last_offset = (0.0, 0.0, 0.0)
            context.debug_data["eis_offset"] = self.last_offset
            context.debug_data["eis_inliers"] = (
                len(self._ref_pts) if self._ref_pts is not None else 0
            )
            if pad > 0 and h > 2 * pad and w > 2 * pad:
                out = image.copy()
                out[:pad, :] = 0
                out[h - pad :, :] = 0
                out[:, :pad] = 0
                out[:, w - pad :] = 0
                context.preprocessed = out
            return

        mat, (dx, dy, dtheta), n_in = self._estimate_transform(gray)
        self._last_matrix = mat
        self.last_offset = (dx, dy, dtheta)
        context.debug_data["eis_offset"] = self.last_offset
        context.debug_data["eis_inliers"] = n_in

        # Deadband: skip interpolation on steady frames to avoid blurring small distant targets.
        corner_disp = math.hypot(dx, dy) + abs(dtheta) * 0.5 * math.hypot(w, h)
        if corner_disp >= self.config.deadband_px:
            warped = cv2.warpAffine(
                image,
                mat,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0) if image.ndim == 3 else 0,
            )
        else:
            warped = image.copy()

        # Zero the fixed padding border so neither warped nor unwarped frames create edge FPs.
        if pad > 0 and h > 2 * pad and w > 2 * pad:
            warped[:pad, :] = 0
            warped[h - pad :, :] = 0
            warped[:, :pad] = 0
            warped[:, w - pad :] = 0
        context.preprocessed = warped
