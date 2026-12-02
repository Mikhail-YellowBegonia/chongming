"""ONNX YOLO crop classifier implementing TargetClassifier via OpenCV DNN (CPU-only)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from chongming.contracts import model as m
from chongming.ports.classification import ClassificationObservation


def _letterbox_bgr(image: np.ndarray, size: int, pad_value: int = 114) -> np.ndarray:
    """Resize BGR image preserving aspect ratio and pad to (size, size)."""
    h, w = image.shape[:2]
    scale = min(size / max(h, 1), size / max(w, 1))
    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))
    resized = cv2.resize(
        image,
        (nw, nh),
        interpolation=cv2.INTER_LINEAR if scale >= 1.0 else cv2.INTER_AREA,
    )
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def parse_yolo_crop_scores(
    raw_output: np.ndarray,
    *,
    class_names: tuple[str, ...],
    negative_label: str = "non_uav",
    score_floor: float = 0.05,
) -> tuple[str, float, tuple[m.ClassScore, ...]]:
    """Extract peak per-class confidence from a YOLOv8/v11/v26 (1, 4+C, N) output tensor."""
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"unexpected YOLO output shape: {raw_output.shape}")
    n_classes = len(class_names)
    expected_rows = 4 + n_classes
    if arr.shape[0] == expected_rows:
        class_rows = arr[4:, :]
    elif arr.shape[1] == expected_rows:
        class_rows = arr[:, 4:].T
    else:
        raise ValueError(
            f"YOLO output shape {raw_output.shape} does not match 4 + {n_classes} classes"
        )

    peak_per_class = [
        float(np.clip(np.max(class_rows[i]), 0.0, 1.0)) if class_rows.shape[1] > 0 else 0.0
        for i in range(n_classes)
    ]
    best_idx = int(np.argmax(peak_per_class))
    best_prob = peak_per_class[best_idx]

    if n_classes == 1:
        pos_prob = max(score_floor, min(1.0 - score_floor, best_prob))
        neg_prob = 1.0 - pos_prob
        if pos_prob >= neg_prob:
            scores = (
                m.ClassScore(label=class_names[0], probability=pos_prob),
                m.ClassScore(label=negative_label, probability=neg_prob),
            )
            return class_names[0], pos_prob, scores
        scores = (
            m.ClassScore(label=negative_label, probability=neg_prob),
            m.ClassScore(label=class_names[0], probability=pos_prob),
        )
        return negative_label, neg_prob, scores

    neg_prob = max(0.0, 1.0 - best_prob)
    raw_pairs = [(class_names[i], peak_per_class[i]) for i in range(n_classes)]
    raw_pairs.append((negative_label, neg_prob))
    total = sum(p for _, p in raw_pairs)
    if total <= 0.0:
        return negative_label, 1.0, (m.ClassScore(label=negative_label, probability=1.0),)
    ordered = sorted(
        (m.ClassScore(label=lbl, probability=p / total) for lbl, p in raw_pairs),
        key=lambda item: (-item.probability, item.label),
    )
    return ordered[0].label, ordered[0].probability, tuple(ordered)


class OnnxYoloCropClassifier:
    """CPU-only ONNX YOLO crop classifier backed by cv2.dnn (zero extra runtime deps)."""

    def __init__(
        self,
        model_path: Path,
        *,
        input_size: int = 640,
        class_names: tuple[str, ...] = ("uav",),
        negative_label: str = "non_uav",
        classifier_id: str | None = None,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX YOLO model not found: {model_path}")
        if input_size < 32 or input_size % 32 != 0:
            raise ValueError("input_size must be a positive multiple of 32")
        if not class_names:
            raise ValueError("class_names must be non-empty")
        self.model_path = model_path
        self.input_size = input_size
        self.class_names = class_names
        self.negative_label = negative_label
        self._classifier_id = classifier_id or f"onnx-yolo:{model_path.stem}"
        self._net = cv2.dnn.readNetFromONNX(str(model_path))
        self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    @property
    def classifier_id(self) -> str:
        return self._classifier_id

    def classify(self, crop: m.TargetCropEvent) -> ClassificationObservation | None:
        if not crop.image_bytes:
            return None
        buf = np.frombuffer(crop.image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return None
        letterboxed = _letterbox_bgr(bgr, self.input_size)
        blob = cv2.dnn.blobFromImage(
            letterboxed,
            scalefactor=1.0 / 255.0,
            size=(self.input_size, self.input_size),
            swapRB=True,
            crop=False,
        )
        self._net.setInput(blob)
        raw_out = self._net.forward()
        label, conf, scores = parse_yolo_crop_scores(
            raw_out,
            class_names=self.class_names,
            negative_label=self.negative_label,
        )
        return ClassificationObservation(
            label=label,
            confidence=conf,
            class_scores=scores,
            classifier_id=self._classifier_id,
        )
