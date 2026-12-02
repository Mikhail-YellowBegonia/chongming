"""Drop-in Spatial (3D) competitor baselines for benchmarks/benchmark_suite.py."""

from __future__ import annotations

from .base import SpatialCandidate, SpatialWindowTracker
from .epipolar_hungarian_ba_kalman import EpipolarHungarianBAKalmanTracker
from .ransac_ray_voting import RansacRayVotingTracker
from .triangulate_jpda_3d import TriangulateJPDA3DTracker

__all__ = [
    "EpipolarHungarianBAKalmanTracker",
    "RansacRayVotingTracker",
    "SpatialCandidate",
    "SpatialWindowTracker",
    "TriangulateJPDA3DTracker",
]
