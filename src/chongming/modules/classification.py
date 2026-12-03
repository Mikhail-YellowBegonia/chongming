"""Center-side crop-to-track ID binding, multi-view evidence fusion, and mock classifier."""

from __future__ import annotations

import math
from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass

from chongming.contracts import model as m
from chongming.ports.classification import (
    BatchTargetClassifier,
    ClassificationObservation,
    TargetClassifier,
)


@dataclass(frozen=True, kw_only=True)
class TrackClassificationPolicy:
    """Multi-crop evidence aggregation and confirmation policy for global 3D tracks."""

    confirmation_evidence_count: int = 2
    confirmation_confidence: float = 0.75
    evidence_decay_half_life_s: float = 5.0
    max_ray_cache_entries: int = 4096
    max_pending_crops: int = 256
    max_source_crop_refs: int = 16
    max_inference_batch_size: int = 4
    batch_flush_timeout_ns: int = 0

    def __post_init__(self) -> None:
        if self.confirmation_evidence_count < 1:
            raise ValueError("confirmation_evidence_count must be >= 1")
        if not (0.0 < self.confirmation_confidence <= 1.0):
            raise ValueError("confirmation_confidence must be in (0, 1]")
        if (
            not math.isfinite(self.evidence_decay_half_life_s)
            or self.evidence_decay_half_life_s <= 0.0
        ):
            raise ValueError("evidence_decay_half_life_s must be finite and positive")
        if self.max_ray_cache_entries < 1 or self.max_pending_crops < 1:
            raise ValueError("cache capacities must be >= 1")
        if self.max_inference_batch_size < 1:
            raise ValueError("max_inference_batch_size must be >= 1")
        if self.batch_flush_timeout_ns < 0:
            raise ValueError("batch_flush_timeout_ns must be non-negative")


class MockTargetClassifier:
    """Deterministic mock classifier for pipeline integration before plugging in YOLO."""

    def __init__(
        self,
        *,
        default_label: str = "uav",
        default_confidence: float = 0.85,
        classifier_id: str = "mock-classifier-v1",
    ) -> None:
        if not (0.0 < default_confidence <= 1.0):
            raise ValueError("default_confidence must be in (0, 1]")
        self._label = default_label
        self._confidence = default_confidence
        self._classifier_id = classifier_id

    @property
    def classifier_id(self) -> str:
        return self._classifier_id

    def classify(self, crop: m.TargetCropEvent) -> ClassificationObservation | None:
        if not crop.image_bytes:
            return None
        rem = max(0.0, 1.0 - self._confidence)
        other_label = "non_uav" if self._label != "non_uav" else "other"
        scores = (
            m.ClassScore(label=self._label, probability=self._confidence),
            m.ClassScore(label=other_label, probability=rem),
        )
        return ClassificationObservation(
            label=self._label,
            confidence=self._confidence,
            class_scores=scores,
            classifier_id=self._classifier_id,
        )


@dataclass
class _TrackEvidenceState:
    last_time_ns: int
    weighted_scores: dict[str, float]
    evidence_count: int
    source_crop_ids: deque[m.EventId]
    confirmed: bool


class CenterTrackClassificationModule:
    """Bind TargetCropEvents to global 3D track_ids via related_ray_event_id and fuse evidence.

    Because crops are anchored to ``related_ray_event_id``, Center maps
    ``ray_event_id -> measurement_id -> track_id`` directly from its own fusion outputs,
    preserving global ID continuity even when Edge ``local_track_id`` resets.
    """

    def __init__(
        self,
        *,
        center_session_id: m.SessionId,
        clock_domain_id: str,
        classifier: TargetClassifier,
        policy: TrackClassificationPolicy | None = None,
    ) -> None:
        self.center_session_id = center_session_id
        self.clock_domain_id = clock_domain_id
        self.classifier = classifier
        self.policy = policy if policy is not None else TrackClassificationPolicy()

        self._meas_rays: OrderedDict[m.MeasurementId, tuple[m.EventId, ...]] = OrderedDict()
        self._ray_to_track: OrderedDict[m.EventId, m.TrackId] = OrderedDict()
        self._pending_crops: deque[m.TargetCropEvent] = deque(maxlen=self.policy.max_pending_crops)
        self._ready_queue: deque[tuple[m.TargetCropEvent, m.TrackId]] = deque(
            maxlen=self.policy.max_pending_crops
        )
        self._track_state: dict[m.TrackId, _TrackEvidenceState] = {}

    def _put_ray_mapping(self, ray_id: m.EventId, track_id: m.TrackId) -> None:
        self._ray_to_track[ray_id] = track_id
        self._ray_to_track.move_to_end(ray_id)
        while len(self._ray_to_track) > self.policy.max_ray_cache_entries:
            self._ray_to_track.popitem(last=False)

    def _put_meas_rays(self, meas_id: m.MeasurementId, ray_ids: tuple[m.EventId, ...]) -> None:
        self._meas_rays[meas_id] = ray_ids
        self._meas_rays.move_to_end(meas_id)
        while len(self._meas_rays) > self.policy.max_ray_cache_entries:
            self._meas_rays.popitem(last=False)

    def _crop_quality_weight(self, crop: m.TargetCropEvent) -> float:
        # Favor sharper/larger crops smoothly in [0.5, 2.0].
        area = max(1.0, float(crop.crop_width_px * crop.crop_height_px))
        return max(0.5, min(2.0, math.sqrt(area) / 64.0))

    def _record_observation(
        self,
        crop: m.TargetCropEvent,
        track_id: m.TrackId,
        obs: ClassificationObservation | None,
    ) -> m.TrackClassificationEvent | None:
        if obs is None or not obs.class_scores:
            return None

        now_ns = int(crop.capture_time.exposure_start_ns)
        crop_id: m.EventId = (
            crop.envelope.station_id,
            crop.envelope.station_session_id,
            crop.envelope.sequence_no,
        )
        weight = self._crop_quality_weight(crop)

        state = self._track_state.get(track_id)
        if state is None:
            state = _TrackEvidenceState(
                last_time_ns=now_ns,
                weighted_scores={},
                evidence_count=0,
                source_crop_ids=deque(maxlen=self.policy.max_source_crop_refs),
                confirmed=False,
            )
            self._track_state[track_id] = state

        # Exponential time decay on prior evidence so stale observations fade smoothly.
        dt_s = max(0.0, (now_ns - state.last_time_ns) * 1e-9)
        if dt_s > 0.0 and state.weighted_scores:
            decay = math.pow(0.5, dt_s / self.policy.evidence_decay_half_life_s)
            for lbl in list(state.weighted_scores):
                state.weighted_scores[lbl] *= decay
        state.last_time_ns = max(state.last_time_ns, now_ns)

        for cs in obs.class_scores:
            prob = max(0.0, float(cs.probability))
            state.weighted_scores[cs.label] = state.weighted_scores.get(cs.label, 0.0) + (
                weight * prob
            )
        state.evidence_count += 1
        state.source_crop_ids.append(crop_id)

        total = sum(state.weighted_scores.values())
        if total <= 0.0:
            return None

        normalized = sorted(
            (
                m.ClassScore(label=lbl, probability=val / total)
                for lbl, val in state.weighted_scores.items()
            ),
            key=lambda item: (-item.probability, item.label),
        )
        top = normalized[0]
        if (
            state.evidence_count >= self.policy.confirmation_evidence_count
            and top.probability >= self.policy.confirmation_confidence
        ):
            state.confirmed = True

        return m.TrackClassificationEvent(
            center_session_id=self.center_session_id,
            track_id=track_id,
            clock_domain_id=self.clock_domain_id,
            event_time_ns=state.last_time_ns,
            label=top.label,
            confidence=top.probability,
            confirmed=state.confirmed,
            evidence_count=state.evidence_count,
            class_scores=tuple(normalized),
            source_crop_event_ids=tuple(state.source_crop_ids),
            classifier_id=obs.classifier_id,
        )

    def _classify_bound_pairs(
        self, pairs: Sequence[tuple[m.TargetCropEvent, m.TrackId]]
    ) -> list[m.TrackClassificationEvent]:
        if not pairs:
            return []
        emitted: list[m.TrackClassificationEvent] = []
        bs = self.policy.max_inference_batch_size
        can_batch = isinstance(self.classifier, BatchTargetClassifier)
        for start in range(0, len(pairs), bs):
            chunk = pairs[start : start + bs]
            if can_batch and len(chunk) > 1:
                assert isinstance(self.classifier, BatchTargetClassifier)
                observations = self.classifier.classify_batch([crop for crop, _ in chunk])
            else:
                observations = [self.classifier.classify(crop) for crop, _ in chunk]
            for (crop, track_id), obs in zip(chunk, observations, strict=True):
                ev = self._record_observation(crop, track_id, obs)
                if ev is not None:
                    emitted.append(ev)
        return emitted

    def flush_batch(
        self, *, now_ns: int | None = None, force: bool = False
    ) -> tuple[m.TrackClassificationEvent, ...]:
        """Classify buffered bound crops when batch is full, timed out, or forced."""
        if not self._ready_queue:
            return ()
        timeout_ns = self.policy.batch_flush_timeout_ns
        if not force and len(self._ready_queue) < self.policy.max_inference_batch_size:
            if now_ns is None or timeout_ns <= 0:
                if timeout_ns > 0:
                    return ()
            else:
                oldest_ns = int(self._ready_queue[0][0].capture_time.exposure_start_ns)
                if (now_ns - oldest_ns) < timeout_ns:
                    return ()

        to_run: list[tuple[m.TargetCropEvent, m.TrackId]] = []
        while self._ready_queue and (force or len(to_run) < self.policy.max_inference_batch_size):
            to_run.append(self._ready_queue.popleft())
        return tuple(self._classify_bound_pairs(to_run))

    def observe_fusion_outputs(
        self,
        measurements: Sequence[m.FusionMeasurement],
        tracks: Sequence[m.TrackEvent],
        *,
        now_ns: int | None = None,
    ) -> tuple[m.TrackClassificationEvent, ...]:
        """Update ray_event_id -> track_id links and flush any pending crops."""
        for meas in measurements:
            if meas.supporting_ray_event_ids:
                self._put_meas_rays(meas.measurement_id, meas.supporting_ray_event_ids)

        for tr in tracks:
            if tr.lifecycle is m.TrackLifecycle.DELETED:
                self._track_state.pop(tr.track_id, None)
                continue
            for ref in tr.source_measurement_refs:
                ray_ids = self._meas_rays.get(ref.measurement_id)
                if ray_ids is None:
                    continue
                for ray_id in ray_ids:
                    self._put_ray_mapping(ray_id, tr.track_id)

        ready_pairs: list[tuple[m.TargetCropEvent, m.TrackId]] = []
        if self._pending_crops:
            still_pending: list[m.TargetCropEvent] = []
            while self._pending_crops:
                crop = self._pending_crops.popleft()
                track_id = self._ray_to_track.get(crop.related_ray_event_id)
                if track_id is None:
                    still_pending.append(crop)
                else:
                    ready_pairs.append((crop, track_id))
            for crop in still_pending:
                self._pending_crops.append(crop)

        if self.policy.batch_flush_timeout_ns <= 0:
            return tuple(self._classify_bound_pairs(ready_pairs))

        for item in ready_pairs:
            self._ready_queue.append(item)
        return self.flush_batch(now_ns=now_ns, force=False)

    def ingest_crops(
        self,
        crops: Sequence[m.TargetCropEvent],
        *,
        now_ns: int | None = None,
    ) -> tuple[m.TrackClassificationEvent, ...]:
        """Ingest one or more crops, leveraging batched mosaic inference when enabled."""
        bound: list[tuple[m.TargetCropEvent, m.TrackId]] = []
        for crop in crops:
            track_id = self._ray_to_track.get(crop.related_ray_event_id)
            if track_id is None:
                self._pending_crops.append(crop)
            else:
                bound.append((crop, track_id))
        if not bound:
            return self.flush_batch(now_ns=now_ns, force=False)

        if self.policy.batch_flush_timeout_ns <= 0:
            return tuple(self._classify_bound_pairs(bound))

        for item in bound:
            self._ready_queue.append(item)
        ref_ns = (
            now_ns
            if now_ns is not None
            else max(int(crop.capture_time.exposure_start_ns) for crop, _ in bound)
        )
        return self.flush_batch(now_ns=ref_ns, force=False)

    def ingest_crop(self, crop: m.TargetCropEvent) -> m.TrackClassificationEvent | None:
        """Ingest a side-channel TargetCropEvent, binding immediately or buffering briefly."""
        track_id = self._ray_to_track.get(crop.related_ray_event_id)
        if track_id is None:
            self._pending_crops.append(crop)
            return None
        if self.policy.batch_flush_timeout_ns <= 0:
            events = self._classify_bound_pairs([(crop, track_id)])
            return events[-1] if events else None
        self._ready_queue.append((crop, track_id))
        flushed = self.flush_batch(
            now_ns=int(crop.capture_time.exposure_start_ns), force=False
        )
        return flushed[-1] if flushed else None
