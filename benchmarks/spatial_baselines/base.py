"""Shared types and drop-in interface for Spatial (3D) benchmark baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from chongming.contracts.model import RayEvent, StationConfig

Array = NDArray[np.float64]


@dataclass(frozen=True)
class SpatialCandidate:
    """Triangulated 3D measurement candidate produced within one time window."""

    position_enu_m: Array
    covariance_enu_m2: Array
    station_count: int
    mean_angular_error_rad: float
    ray_indices: tuple[int, ...]


class SpatialWindowTracker(Protocol):
    """Causal per-window interface plugged into benchmarks/benchmark_suite.py."""

    def __init__(self, stations: tuple[StationConfig, ...]) -> None: ...

    def step(self, t_ns: int, rays: list[RayEvent]) -> list[Array]: ...
