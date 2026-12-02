"""Edge-side low-frequency LRU target crop sampler for weak-network side-channel upload."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from chongming.contracts import model as m


@dataclass(frozen=True, kw_only=True)
class CropUploadPolicy:
    """Rate, bandwidth, and revisit policy for Edge TargetCropEvent side-channel uploads."""

    enabled: bool = True
    max_crops_per_sec: float = 2.0
    max_bytes_per_sec: int = 16_384
    min_revisit_interval_ns: int = 500_000_000
    crop_size_px: int = 96
    source_crop_side_px: int = 96
    jpeg_quality: int = 75

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_crops_per_sec) or self.max_crops_per_sec <= 0.0:
            raise ValueError("max_crops_per_sec must be finite and positive")
        if self.max_bytes_per_sec <= 0:
            raise ValueError("max_bytes_per_sec must be positive")
        if self.min_revisit_interval_ns < 0:
            raise ValueError("min_revisit_interval_ns must be non-negative")
        if self.crop_size_px < 16 or self.source_crop_side_px < 16:
            raise ValueError("crop_size_px and source_crop_side_px must be >= 16")
        if not (1 <= self.jpeg_quality <= 100):
            raise ValueError("jpeg_quality must be in [1, 100]")


def _image_plane_to_bgr(image: m.ImagePlane) -> np.ndarray:
    """Convert an ImagePlane into a contiguous BGR uint8 array for JPEG crop encoding."""
    channels = 1 if image.pixel_format == m.PixelFormat.GRAY8 else 3
    raw = memoryview(image.pixels).cast("B")
    pixels = np.ndarray(
        (image.height_px, image.width_px, channels),
        dtype=np.uint8,
        buffer=raw,
        strides=(image.row_stride_bytes, channels, 1),
    )
    if channels == 1:
        return cv2.cvtColor(np.ascontiguousarray(pixels[:, :, 0]), cv2.COLOR_GRAY2BGR)
    arr = np.ascontiguousarray(pixels)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if image.pixel_format == m.PixelFormat.RGB8 else arr


class EdgeCropSampler:
    """Token-bucket + LRU fair-revisit crop sampler bound to emitted RayEvents.

    Operates strictly on capture timestamps so behavior is deterministic under both
    Lock-Step replay and Wall-Clock live execution.
    """

    def __init__(self, policy: CropUploadPolicy) -> None:
        self.policy = policy
        self._last_time_ns: dict[m.StationId, int] = {}
        self._crop_tokens: dict[m.StationId, float] = {}
        self._byte_tokens: dict[m.StationId, float] = {}
        self._seq_no: dict[m.StationId, int] = {}
        # (station_id, target_key) -> last crop capture timestamp ns
        self._last_crop_ns: dict[tuple[m.StationId, str], int] = {}

    def _refill(self, sid: m.StationId, now_ns: int) -> None:
        if sid not in self._last_time_ns:
            self._last_time_ns[sid] = now_ns
            self._crop_tokens[sid] = 1.0
            self._byte_tokens[sid] = float(self.policy.max_bytes_per_sec)
            return
        prev_ns = self._last_time_ns[sid]
        if now_ns <= prev_ns:
            return
        dt_s = (now_ns - prev_ns) * 1e-9
        self._last_time_ns[sid] = now_ns
        max_crop_burst = max(1.0, self.policy.max_crops_per_sec)
        self._crop_tokens[sid] = min(
            max_crop_burst, self._crop_tokens[sid] + dt_s * self.policy.max_crops_per_sec
        )
        max_byte_burst = float(self.policy.max_bytes_per_sec)
        self._byte_tokens[sid] = min(
            max_byte_burst, self._byte_tokens[sid] + dt_s * self.policy.max_bytes_per_sec
        )

    def sample(
        self,
        *,
        frame: m.CameraFrame,
        detections: m.DetectionBatch,
        rays: tuple[m.RayEvent, ...],
    ) -> tuple[m.TargetCropEvent, ...]:
        """Select at most one least-recently-sampled target from this frame and encode a crop."""
        if not self.policy.enabled or not rays or not detections.observations:
            return ()

        sid = frame.station_id
        now_ns = int(frame.capture_time.exposure_start_ns)
        self._refill(sid, now_ns)
        if self._crop_tokens[sid] < 1.0:
            return ()

        # Match each emitted RayEvent to its 2D observation centroid.
        obs_by_track: dict[m.LocalTrackId, m.Observation2D] = {
            obs.local_track_id: obs
            for obs in detections.observations
            if obs.local_track_id is not None
        }
        candidates: list[tuple[int, int, float, str, m.RayEvent, m.Observation2D]] = []
        for idx, ray in enumerate(rays):
            obs: m.Observation2D | None = None
            if ray.local_track_id is not None:
                obs = obs_by_track.get(ray.local_track_id)
            if obs is None and idx < len(detections.observations):
                obs = detections.observations[idx]
            if obs is None:
                continue
            cx, cy = obs.centroid_px
            if ray.local_track_id is not None:
                tkey = f"trk:{ray.local_track_id}"
                has_quality = ray.track_quality is not None or obs.track_quality is not None
                tier = 0 if has_quality else 1
            else:
                tkey = f"cell:{int(cx // 64)}:{int(cy // 64)}"
                tier = 2
            last_ns = self._last_crop_ns.get((sid, tkey))
            if last_ns is not None and (now_ns - last_ns) < self.policy.min_revisit_interval_ns:
                continue
            # Prefer confirmed/tracked targets first, then oldest-unvisited (LRU), then higher score.
            lru_key = -1 if last_ns is None else last_ns
            candidates.append((tier, lru_key, -float(obs.detection_score), tkey, ray, obs))

        if not candidates:
            return ()

        candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        _tier, _prio, _neg_score, tkey, ray, obs = candidates[0]

        bgr = _image_plane_to_bgr(frame.image)
        img_h, img_w = bgr.shape[:2]
        side = min(self.policy.source_crop_side_px, img_w, img_h)
        cx, cy = float(obs.centroid_px[0]), float(obs.centroid_px[1])
        x0 = round(cx - side * 0.5)
        y0 = round(cy - side * 0.5)
        x0 = max(0, min(x0, img_w - side))
        y0 = max(0, min(y0, img_h - side))
        roi = bgr[y0 : y0 + side, x0 : x0 + side]
        if side != self.policy.crop_size_px:
            roi = cv2.resize(
                roi,
                (self.policy.crop_size_px, self.policy.crop_size_px),
                interpolation=cv2.INTER_AREA
                if side > self.policy.crop_size_px
                else cv2.INTER_LINEAR,
            )
        ok, buf = cv2.imencode(
            ".jpg",
            roi,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(self.policy.jpeg_quality)],
        )
        if not ok:
            return ()
        payload = buf.tobytes()
        if float(len(payload)) > self._byte_tokens[sid]:
            return ()

        self._crop_tokens[sid] -= 1.0
        self._byte_tokens[sid] -= float(len(payload))
        self._last_crop_ns[(sid, tkey)] = now_ns
        seq = self._seq_no.get(sid, 0) + 1
        self._seq_no[sid] = seq

        related_ray_id: m.EventId = (
            ray.envelope.station_id,
            ray.envelope.station_session_id,
            ray.envelope.sequence_no,
        )
        envelope = m.EventEnvelope(
            schema_version=ray.envelope.schema_version,
            event_type=m.EventType.TARGET_CROP,
            station_id=ray.envelope.station_id,
            station_session_id=ray.envelope.station_session_id,
            sequence_no=seq,
            station_config_digest=ray.envelope.station_config_digest,
        )
        crop_event = m.TargetCropEvent(
            envelope=envelope,
            related_ray_event_id=related_ray_id,
            frame_id=ray.frame_id,
            capture_time=ray.capture_time,
            local_track_id=ray.local_track_id,
            crop_x_px=x0,
            crop_y_px=y0,
            crop_width_px=side,
            crop_height_px=side,
            encoded_width_px=self.policy.crop_size_px,
            encoded_height_px=self.policy.crop_size_px,
            encoding="jpeg",
            quality=self.policy.jpeg_quality,
            image_bytes=payload,
        )
        return (crop_event,)
