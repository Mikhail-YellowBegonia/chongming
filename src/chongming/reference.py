"""Explicit clean-ray reference plugin; all inputs and composition are online-only."""

from __future__ import annotations

from chongming.composition.center import CenterAssembly, declare_center
from chongming.contracts.development import (
    CenterAlgorithmResult,
    CenterInputStep,
    CenterRegistration,
)
from chongming.contracts.model import ProcessingTime, SessionId
from chongming.modules.fusion_continuity import ContinuityPolicy
from chongming.ports.fusion import FusionEngine
from chongming.ports.lifecycle import ModuleBinding
from chongming.voxel_diagnostics import VoxelDiagnostics


class FusionEngineAdapter:
    """Preserve stage diagnostics as well as measurements and lifecycle events."""

    def __init__(self, engine: FusionEngine) -> None:
        self.engine = engine

    def start(self, registration: CenterRegistration) -> None:
        for station in registration.stations:
            result = self.engine.register_station(station)
            if result.status.value not in {"registered", "already_registered"}:
                raise ValueError(f"station registration failed: {result.reason_codes}")

    def process(self, step: CenterInputStep) -> CenterAlgorithmResult:
        for solution in step.solutions:
            result = self.engine.register_calibration(solution)
            if result.status.value not in {"registered", "already_registered"}:
                raise ValueError(f"calibration registration failed: {result.reason_codes}")
        batches = [self.engine.process(event) for event in step.events]
        batches.extend(self.engine.report_progress(progress) for progress in step.progress)
        batches.append(self.engine.tick(step.time))
        return CenterAlgorithmResult(
            measurements=tuple(
                measurement for batch in batches for measurement in batch.measurements
            ),
            tracks=tuple(track for batch in batches for track in batch.tracks),
            batches=tuple(batches),
        )

    def close(self) -> None:
        close_engine = getattr(self.engine, "close", None)
        if close_engine is not None:
            close_engine()


class ReferenceFusionAlgorithm:
    def __init__(
        self,
        *,
        postintersection: bool = False,
        voxel_cluster: bool = False,
        epipolar_hungarian: bool = False,
        continuity_tracker: bool = False,
        continuity_policy: ContinuityPolicy | None = None,
    ) -> None:
        if sum((postintersection, voxel_cluster, epipolar_hungarian)) > 1:
            raise ValueError(
                "postintersection, voxel_cluster, and epipolar_hungarian are mutually exclusive"
            )
        self.postintersection = postintersection
        self.voxel_cluster = voxel_cluster
        self.epipolar_hungarian = epipolar_hungarian
        self.continuity_tracker = continuity_tracker
        self.continuity_policy = continuity_policy
        self.voxel_diagnostics = VoxelDiagnostics()
        self.center: CenterAssembly | None = None
        self._adapter: FusionEngineAdapter | None = None
        self._started: list[ModuleBinding] = []
        self._now: ProcessingTime | None = None

    def start(self, registration: CenterRegistration) -> None:
        if self.center is not None:
            raise RuntimeError("reference algorithm already started")
        self._now = registration.started_at
        self.center, bindings = declare_center(
            center_session_id=SessionId(registration.center_session_id),
            policy=registration.policy,
            clock_mapping=registration.clock_mapping,
            voxel_diagnostics=self.voxel_diagnostics,
            postintersection=self.postintersection,
            voxel_cluster=self.voxel_cluster,
            epipolar_hungarian=self.epipolar_hungarian,
            continuity_tracker=self.continuity_tracker,
            continuity_policy=self.continuity_policy,
        )
        try:
            for binding in bindings:
                self._started.append(binding)
                binding.module.start_module(binding.node.module_key, registration.started_at)
            self._adapter = FusionEngineAdapter(self.center.fusion)
            self._adapter.start(registration)
        except BaseException:
            self.close()
            raise

    def process(self, step: CenterInputStep) -> CenterAlgorithmResult:
        if self._adapter is None:
            raise RuntimeError("reference algorithm is not running")
        self._now = step.time
        assert self.center is not None
        self.center.fusion.stage_timings.clear()
        self.voxel_diagnostics.clear()
        result = self._adapter.process(step)
        last_window = next(
            (
                window.key
                for batch in reversed(result.batches)
                for window in reversed(batch.window_update.sealed_windows)
            ),
            None,
        )
        # A last window without unguided voxel search must clear an earlier grid,
        # including when other windows in this invocation did run voxel search.
        if self.voxel_diagnostics.window != last_window:
            self.voxel_diagnostics.clear()
        return result

    def close(self) -> None:
        if self._adapter is not None:
            self._adapter.close()
        if self._now is not None:
            for binding in reversed(self._started):
                binding.module.stop_module(binding.node.module_key, self._now)
        self._started.clear()
        self._adapter = None
        self.voxel_diagnostics.clear()


def create_algorithm() -> ReferenceFusionAlgorithm:
    """Factory for --algorithm chongming.reference:create_algorithm."""
    return ReferenceFusionAlgorithm()


def create_postintersection_algorithm() -> ReferenceFusionAlgorithm:
    """Exhaustive refinement followed by 3 m spatial suppression before tracking."""
    return ReferenceFusionAlgorithm(postintersection=True)


def create_voxel_cluster_algorithm(
    *,
    continuity_tracker: bool = False,
    continuity_policy: ContinuityPolicy | None = None,
) -> ReferenceFusionAlgorithm:
    """Three-step coarse-linear -> second-round target-voxel clustering -> GLS refinement."""
    return ReferenceFusionAlgorithm(
        voxel_cluster=True,
        continuity_tracker=continuity_tracker,
        continuity_policy=continuity_policy,
    )


def create_epipolar_algorithm(
    *,
    continuity_tracker: bool = True,
    continuity_policy: ContinuityPolicy | None = None,
) -> ReferenceFusionAlgorithm:
    """Continuous n -> 1 sparse epipolar-Hungarian cliques -> Huber IRLS -> 3D CV Kalman."""
    return ReferenceFusionAlgorithm(
        epipolar_hungarian=True,
        continuity_tracker=continuity_tracker,
        continuity_policy=continuity_policy,
    )
