"""Adaptive per-pixel KNN background subtraction and KNN|FD(mean+k*std) additive fusion."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from chongming.vision.pipeline import PipelineContext, Stage


@dataclass(frozen=True)
class KNNConfig:
    """Configuration for OpenCV KNN background subtractor + optional floating-threshold FD."""

    history: int = 100
    dist2_threshold: float = 400.0
    detect_shadows: bool = False
    fuse_floating_fd: bool = False
    fd_float_sigma_k: float = 8.0
    fd_float_min_threshold: float = 10.0
    fd_float_max_threshold: float = 40.0
    fd_float_ema_alpha: float = 0.1

    def __post_init__(self) -> None:
        if type(self.history) is not int or self.history < 1:
            raise ValueError("KNN history must be a positive integer")
        if not math.isfinite(self.dist2_threshold) or self.dist2_threshold <= 0:
            raise ValueError("KNN dist2_threshold must be finite and positive")
        if type(self.detect_shadows) is not bool:
            raise ValueError("KNN detect_shadows must be boolean")
        if type(self.fuse_floating_fd) is not bool:
            raise ValueError("KNN fuse_floating_fd must be boolean")
        if not math.isfinite(self.fd_float_sigma_k) or self.fd_float_sigma_k <= 0:
            raise ValueError("fd_float_sigma_k must be finite and positive")
        if (
            not math.isfinite(self.fd_float_min_threshold)
            or self.fd_float_min_threshold <= 0
            or not math.isfinite(self.fd_float_max_threshold)
            or self.fd_float_max_threshold < self.fd_float_min_threshold
        ):
            raise ValueError("invalid floating frame-difference threshold bounds")
        if not math.isfinite(self.fd_float_ema_alpha) or not (0.0 < self.fd_float_ema_alpha <= 1.0):
            raise ValueError("fd_float_ema_alpha must be in (0, 1]")


class KNNStage(Stage):
    """Emit binary foreground mask from color KNN, optionally OR-fused with floating-threshold FD."""

    def __init__(self, config: KNNConfig) -> None:
        self.config = config
        self.reset()

    def reset(self) -> None:
        self.model = cv2.createBackgroundSubtractorKNN(
            history=self.config.history,
            dist2Threshold=self.config.dist2_threshold,
            detectShadows=self.config.detect_shadows,
        )
        self._prev_gray: np.ndarray | None = None
        self._ema_th: float = self.config.fd_float_min_threshold

    def process(self, context: PipelineContext) -> None:
        if context.preprocessed is None:
            raise ValueError("KNN requires a preprocessed image")
        image = context.preprocessed
        # Preserve 3-channel BGR color for KNN contrast advantage.
        raw_knn = self.model.apply(image)
        knn_mask = np.where(raw_knn == 255, np.uint8(255), np.uint8(0))

        if self.config.fuse_floating_fd:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
            if self._prev_gray is not None:
                diff = cv2.absdiff(gray, self._prev_gray)
                # Open-loop whole-frame noise floor (mean + k * std), decoupled from Occupancy Mask.
                target_th = float(diff.mean()) + self.config.fd_float_sigma_k * float(diff.std())
                target_th = min(
                    max(target_th, self.config.fd_float_min_threshold),
                    self.config.fd_float_max_threshold,
                )
                a = self.config.fd_float_ema_alpha
                self._ema_th = (1.0 - a) * self._ema_th + a * target_th
                fd_mask = np.where(diff >= self._ema_th, np.uint8(255), np.uint8(0))
                knn_mask = cv2.bitwise_or(knn_mask, fd_mask)
            self._prev_gray = gray

        context.motion_mask = knn_mask
        context.debug_data["motion_mask"] = knn_mask
