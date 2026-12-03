"""Online Center-side target classification port (side-channel crop -> class observation)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from chongming.contracts import model as m


@dataclass(frozen=True, kw_only=True)
class ClassificationObservation:
    """Single-crop classification result returned by a TargetClassifier."""

    label: str
    confidence: float
    class_scores: tuple[m.ClassScore, ...]
    classifier_id: str


class TargetClassifier(Protocol):
    """Side-channel classifier operating on low-frequency TargetCropEvent payloads."""

    @property
    def classifier_id(self) -> str: ...

    def classify(self, crop: m.TargetCropEvent) -> ClassificationObservation | None: ...


@runtime_checkable
class BatchTargetClassifier(TargetClassifier, Protocol):
    """Optional extension allowing multiple crops to share one batched forward pass."""

    def classify_batch(
        self, crops: Sequence[m.TargetCropEvent]
    ) -> list[ClassificationObservation | None]: ...
