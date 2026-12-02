"""Center-side crop-to-track ID binding, multi-view evidence fusion, and mock classifier."""

from __future__ import annotations

import math
from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass

from chongming.contracts import model as m
from chongming.ports.classification import ClassificationObservation, TargetClassifier


@dataclass(frozen=True, kw_only=True)
class TrackClassificationPolicy:
    """Multi-crop evidence aggregation and confirmation policy for global 3D tracks."""

    confirmation_evidence_count: int = 2
    confirmation_confidence: float = 0.75
    evidence_decay_half_life_s: float = 5.0
    max_ray_cache_entries: int = 4096
    max_pending_crops: int = 256
    max_source_crop_refs: int = 16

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

    def _apply_crop_to_track(
        self, crop: m.TargetCropEvent, track_id: m.TrackId
    ) -> m.TrackClassificationEvent | None:
        obs = self.classifier.classify(crop)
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

    def observe_fusion_outputs(
        self,
        measurements: Sequence[m.FusionMeasurement],
        tracks: Sequence[m.TrackEvent],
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

        if not self._pending_crops:
            return ()

        emitted: list[m.TrackClassificationEvent] = []
        still_pending: list[m.TargetCropEvent] = []
        while self._pending_crops:
            crop = self._pending_crops.popleft()
            track_id = self._ray_to_track.get(crop.related_ray_event_id)
            if track_id is None:
                still_pending.append(crop)
                continue
            ev = self._apply_crop_to_track(crop, track_id)
            if ev is not None:
                emitted.append(ev)
        for crop in still_pending:
            self._pending_crops.append(crop)
        return tuple(emitted)

    def ingest_crop(self, crop: m.TargetCropEvent) -> m.TrackClassificationEvent | None:
        """Ingest a side-channel TargetCropEvent, binding immediately or buffering briefly."""
        track_id = self._ray_to_track.get(crop.related_ray_event_id)
        if track_id is None:
            self._pending_crops.append(crop)
            return None
        return self._apply_crop_to_track(crop, track_id)
