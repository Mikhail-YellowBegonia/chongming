"""ONNX YOLO crop classifier implementing TargetClassifier via OpenCV DNN (CPU-only)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

import cv2
import numpy as np

from chongming.contracts import model as m
from chongming.ports.classification import ClassificationObservation

MosaicLayout = Literal["adaptive_grid", "grid_2x2", "grid_3x3", "shelf"]
MosaicGutterMode = Literal["edge_replicate", "gray_114", "black_0", "global_mean", "blur_gradient"]

_VALID_LAYOUTS: tuple[str, ...] = get_args(MosaicLayout)
_VALID_GUTTER_MODES: tuple[str, ...] = get_args(MosaicGutterMode)


@dataclass(frozen=True, kw_only=True)
class MosaicTile:
    """Placement metadata for one crop inside a square YOLO mosaic canvas."""

    index: int
    x: int
    y: int
    w: int
    h: int
    cell_x: int
    cell_y: int
    cell_w: int
    cell_h: int


def _letterbox_bgr(
    image: np.ndarray,
    size: int,
    pad_value: int = 114,
    max_upscale: float | None = 2.0,
) -> np.ndarray:
    """Resize BGR image preserving aspect ratio (with capped upsampling) and pad to (size, size)."""
    h, w = image.shape[:2]
    scale = min(size / max(h, 1), size / max(w, 1))
    if max_upscale is not None:
        scale = min(scale, max_upscale)
    nw = min(size, max(1, round(w * scale)))
    nh = min(size, max(1, round(h * scale)))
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


def _extract_yolo_detection_rows(
    raw_output: np.ndarray,
    *,
    class_names: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize raw YOLO output into (box_rows[4, N], class_rows[C, N])."""
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"unexpected YOLO output shape: {raw_output.shape}")
    expected_rows = 4 + len(class_names)
    if arr.shape[0] == expected_rows:
        return arr[:4, :], arr[4:, :]
    if arr.shape[1] == expected_rows:
        return arr[:, :4].T, arr[:, 4:].T
    raise ValueError(
        f"YOLO output shape {raw_output.shape} does not match 4 + {len(class_names)} classes"
    )


def _build_class_scores(
    peak_per_class: list[float],
    *,
    class_names: tuple[str, ...],
    negative_label: str = "non_uav",
    score_floor: float = 0.05,
) -> tuple[str, float, tuple[m.ClassScore, ...]]:
    """Build normalized label, confidence, and sorted ClassScore tuple from per-class peaks."""
    n_classes = len(class_names)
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


def parse_yolo_crop_scores(
    raw_output: np.ndarray,
    *,
    class_names: tuple[str, ...],
    negative_label: str = "non_uav",
    score_floor: float = 0.05,
) -> tuple[str, float, tuple[m.ClassScore, ...]]:
    """Extract peak per-class confidence from a YOLOv8/v11/v26 (1, 4+C, N) output tensor."""
    _boxes, class_rows = _extract_yolo_detection_rows(raw_output, class_names=class_names)
    peak_per_class = [
        float(np.clip(np.max(class_rows[i]), 0.0, 1.0)) if class_rows.shape[1] > 0 else 0.0
        for i in range(len(class_names))
    ]
    return _build_class_scores(
        peak_per_class,
        class_names=class_names,
        negative_label=negative_label,
        score_floor=score_floor,
    )


def parse_yolo_mosaic_scores(
    raw_output: np.ndarray,
    tiles: Sequence[MosaicTile],
    *,
    class_names: tuple[str, ...],
    negative_label: str = "non_uav",
    score_floor: float = 0.05,
    box_center_margin_px: float = 4.0,
    max_box_extent_ratio: float = 1.25,
) -> list[tuple[str, float, tuple[m.ClassScore, ...]]]:
    """Decode per-tile class scores from a mosaic forward pass while blocking cross-tile boxes."""
    boxes, class_rows = _extract_yolo_detection_rows(raw_output, class_names=class_names)
    cx, cy, bw, bh = boxes[0], boxes[1], boxes[2], boxes[3]
    results: list[tuple[str, float, tuple[m.ClassScore, ...]]] = []
    n_classes = len(class_names)
    for tile in tiles:
        mask = (
            (cx >= tile.x - box_center_margin_px)
            & (cx <= tile.x + tile.w + box_center_margin_px)
            & (cy >= tile.y - box_center_margin_px)
            & (cy <= tile.y + tile.h + box_center_margin_px)
            & (bw <= tile.cell_w * max_box_extent_ratio)
            & (bh <= tile.cell_h * max_box_extent_ratio)
        )
        if np.any(mask):
            peak_per_class = [
                float(np.clip(np.max(class_rows[i, mask]), 0.0, 1.0)) for i in range(n_classes)
            ]
        else:
            peak_per_class = [0.0] * n_classes
        results.append(
            _build_class_scores(
                peak_per_class,
                class_names=class_names,
                negative_label=negative_label,
                score_floor=score_floor,
            )
        )
    return results


def _resize_to_fit(
    img: np.ndarray, max_w: int, max_h: int, max_upscale: float | None
) -> np.ndarray:
    h, w = img.shape[:2]
    scale = min(max_w / max(w, 1), max_h / max(h, 1))
    if max_upscale is not None:
        scale = min(scale, max_upscale)
    nw = min(max_w, max(1, round(w * scale)))
    nh = min(max_h, max(1, round(h * scale)))
    if nw == w and nh == h:
        return img
    return np.asarray(
        cv2.resize(
            img,
            (nw, nh),
            interpolation=cv2.INTER_LINEAR if scale >= 1.0 else cv2.INTER_AREA,
        ),
        dtype=np.uint8,
    )


def _layout_grid_tiles(
    images: Sequence[np.ndarray],
    *,
    cols: int,
    rows: int,
    canvas_size: int,
    gutter_px: int,
    max_upscale: float | None,
) -> tuple[list[np.ndarray], list[MosaicTile]]:
    cell_w = max(1, (canvas_size - (cols + 1) * gutter_px) // cols)
    cell_h = max(1, (canvas_size - (rows + 1) * gutter_px) // rows)
    resized: list[np.ndarray] = []
    tiles: list[MosaicTile] = []
    for idx, img in enumerate(images[: cols * rows]):
        r, col = divmod(idx, cols)
        cx0 = gutter_px + col * (cell_w + gutter_px)
        cy0 = gutter_px + r * (cell_h + gutter_px)
        patch = _resize_to_fit(img, cell_w, cell_h, max_upscale)
        nh, nw = patch.shape[:2]
        px0 = cx0 + (cell_w - nw) // 2
        py0 = cy0 + (cell_h - nh) // 2
        resized.append(patch)
        tiles.append(
            MosaicTile(
                index=idx,
                x=px0,
                y=py0,
                w=nw,
                h=nh,
                cell_x=cx0,
                cell_y=cy0,
                cell_w=cell_w,
                cell_h=cell_h,
            )
        )
    return resized, tiles


def _pack_shelf_coords(
    sizes_wh: Sequence[tuple[int, int]], canvas_size: int, gutter_px: int
) -> list[tuple[int, int, int, int]] | None:
    order = sorted(range(len(sizes_wh)), key=lambda i: (-sizes_wh[i][1], -sizes_wh[i][0], i))
    x = gutter_px
    y = gutter_px
    shelf_h = 0
    coords: list[tuple[int, int, int, int] | None] = [None] * len(sizes_wh)
    limit = canvas_size - gutter_px
    for idx in order:
        w, h = sizes_wh[idx]
        if gutter_px + w > limit:
            return None
        if x + w > limit:
            y += shelf_h + gutter_px
            x = gutter_px
            shelf_h = 0
        if y + h > limit:
            return None
        coords[idx] = (x, y, w, h)
        x += w + gutter_px
        shelf_h = max(shelf_h, h)
    return [c for c in coords if c is not None]


def _layout_shelf_tiles(
    images: Sequence[np.ndarray],
    *,
    canvas_size: int,
    gutter_px: int,
    max_upscale: float | None,
) -> tuple[list[np.ndarray], list[MosaicTile]]:
    orig_wh = [(im.shape[1], im.shape[0]) for im in images]
    cap = max_upscale if max_upscale is not None else 2.0
    chosen: list[tuple[int, int, int, int]] | None = None
    for trial in (2.0, 1.5, 1.25, 1.0, 0.85, 0.7, 0.5):
        sc = min(trial, cap)
        cand = [(max(16, round(w * sc)), max(16, round(h * sc))) for w, h in orig_wh]
        packed = _pack_shelf_coords(cand, canvas_size, gutter_px)
        if packed is not None:
            chosen = packed
            break
    if chosen is None:
        cols = max(1, math.ceil(math.sqrt(len(images))))
        return _layout_grid_tiles(
            images,
            cols=cols,
            rows=cols,
            canvas_size=canvas_size,
            gutter_px=gutter_px,
            max_upscale=max_upscale,
        )
    resized: list[np.ndarray] = []
    tiles: list[MosaicTile] = []
    half_g = gutter_px // 2
    for idx, (img, (x, y, w, h)) in enumerate(zip(images, chosen, strict=True)):
        patch = (
            img
            if (w == img.shape[1] and h == img.shape[0])
            else np.asarray(
                cv2.resize(
                    img,
                    (w, h),
                    interpolation=cv2.INTER_LINEAR if w >= img.shape[1] else cv2.INTER_AREA,
                ),
                dtype=np.uint8,
            )
        )
        cx0 = max(0, x - half_g)
        cy0 = max(0, y - half_g)
        cx1 = min(canvas_size, x + w + half_g)
        cy1 = min(canvas_size, y + h + half_g)
        resized.append(patch)
        tiles.append(
            MosaicTile(
                index=idx,
                x=x,
                y=y,
                w=w,
                h=h,
                cell_x=cx0,
                cell_y=cy0,
                cell_w=cx1 - cx0,
                cell_h=cy1 - cy0,
            )
        )
    return resized, tiles


def _compose_mosaic(
    resized_imgs: Sequence[np.ndarray],
    tiles: Sequence[MosaicTile],
    *,
    canvas_size: int,
    gutter_mode: MosaicGutterMode,
    gutter_px: int,
) -> np.ndarray:
    if gutter_mode == "black_0":
        bg_color = (0, 0, 0)
        canvas = np.zeros((canvas_size, canvas_size, 3), dtype=np.uint8)
    elif gutter_mode in ("gray_114", "edge_replicate"):
        bg_color = (114, 114, 114)
        canvas = np.full((canvas_size, canvas_size, 3), 114, dtype=np.uint8)
    else:
        means = (
            [im.mean(axis=(0, 1)) for im in resized_imgs]
            if resized_imgs
            else [np.array([114.0, 114.0, 114.0])]
        )
        mean_bgr = np.mean(means, axis=0).round().astype(np.uint8)
        bg_color = (int(mean_bgr[0]), int(mean_bgr[1]), int(mean_bgr[2]))
        canvas = np.empty((canvas_size, canvas_size, 3), dtype=np.uint8)
        canvas[:, :] = mean_bgr

    half_g = gutter_px // 2
    for img, tile in zip(resized_imgs, tiles, strict=True):
        if gutter_mode in ("black_0", "gray_114", "global_mean") or half_g <= 0:
            canvas[tile.y : tile.y + tile.h, tile.x : tile.x + tile.w] = img
            continue

        x0 = max(tile.cell_x - half_g, 0, tile.x - half_g)
        y0 = max(tile.cell_y - half_g, 0, tile.y - half_g)
        x1 = min(tile.cell_x + tile.cell_w + half_g, canvas_size, tile.x + tile.w + half_g)
        y1 = min(tile.cell_y + tile.cell_h + half_g, canvas_size, tile.y + tile.h + half_g)
        pt = tile.y - y0
        pb = y1 - (tile.y + tile.h)
        pl = tile.x - x0
        pr = x1 - (tile.x + tile.w)
        rep = cv2.copyMakeBorder(img, pt, pb, pl, pr, cv2.BORDER_REPLICATE)
        if gutter_mode == "edge_replicate":
            canvas[y0:y1, x0:x1] = rep
            continue

        blurred = cv2.GaussianBlur(rep, (0, 0), sigmaX=max(2.0, half_g * 0.45))
        rh, rw = rep.shape[:2]
        dy = (
            np.minimum(np.arange(rh) / max(1, pt), (rh - 1 - np.arange(rh)) / max(1, pb))
            if (pt > 0 and pb > 0)
            else np.ones(rh, dtype=np.float32)
        )
        dx = (
            np.minimum(np.arange(rw) / max(1, pl), (rw - 1 - np.arange(rw)) / max(1, pr))
            if (pl > 0 and pr > 0)
            else np.ones(rw, dtype=np.float32)
        )
        alpha = np.clip(np.minimum(dy[:, None], dx[None, :]), 0.0, 1.0)[..., None].astype(
            np.float32
        )
        bg_arr = np.array(bg_color, dtype=np.float32)
        blended = rep.astype(np.float32) * (alpha > 0.999) + (
            blurred.astype(np.float32) * alpha + bg_arr * (1.0 - alpha)
        ) * (alpha <= 0.999)
        canvas[y0:y1, x0:x1] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    return canvas


class OnnxYoloCropClassifier:
    """CPU-only ONNX YOLO crop classifier supporting single and batched mosaic inference."""

    def __init__(
        self,
        model_path: Path,
        *,
        input_size: int = 640,
        max_upscale: float | None = 2.0,
        class_names: tuple[str, ...] = ("uav",),
        negative_label: str = "non_uav",
        classifier_id: str | None = None,
        mosaic_max_batch_size: int = 4,
        mosaic_layout: MosaicLayout = "adaptive_grid",
        mosaic_gutter_mode: MosaicGutterMode = "edge_replicate",
        mosaic_gutter_px: int = 16,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX YOLO model not found: {model_path}")
        if input_size < 32 or input_size % 32 != 0:
            raise ValueError("input_size must be a positive multiple of 32")
        if max_upscale is not None and max_upscale <= 0:
            raise ValueError("max_upscale must be positive")
        if not class_names:
            raise ValueError("class_names must be non-empty")
        if not (1 <= mosaic_max_batch_size <= 9):
            raise ValueError("mosaic_max_batch_size must be in [1, 9]")
        if mosaic_layout not in _VALID_LAYOUTS:
            raise ValueError(f"unsupported mosaic_layout: {mosaic_layout!r}")
        if mosaic_gutter_mode not in _VALID_GUTTER_MODES:
            raise ValueError(f"unsupported mosaic_gutter_mode: {mosaic_gutter_mode!r}")
        if mosaic_gutter_px < 0:
            raise ValueError("mosaic_gutter_px must be non-negative")
        self.model_path = model_path
        self.input_size = input_size
        self.max_upscale = max_upscale
        self.class_names = class_names
        self.negative_label = negative_label
        self.mosaic_max_batch_size = mosaic_max_batch_size
        self.mosaic_layout: MosaicLayout = mosaic_layout
        self.mosaic_gutter_mode: MosaicGutterMode = mosaic_gutter_mode
        self.mosaic_gutter_px = mosaic_gutter_px
        self._classifier_id = classifier_id or f"onnx-yolo:{model_path.stem}"
        self._net = cv2.dnn.readNetFromONNX(str(model_path))
        self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    @property
    def classifier_id(self) -> str:
        return self._classifier_id

    def _forward_canvas(self, canvas: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(
            canvas,
            scalefactor=1.0 / 255.0,
            size=(self.input_size, self.input_size),
            swapRB=True,
            crop=False,
        )
        self._net.setInput(blob)
        return np.asarray(self._net.forward())

    def _layout_chunk(self, images: Sequence[np.ndarray]) -> tuple[list[np.ndarray], list[MosaicTile]]:
        if self.mosaic_layout == "shelf":
            return _layout_shelf_tiles(
                images,
                canvas_size=self.input_size,
                gutter_px=self.mosaic_gutter_px,
                max_upscale=self.max_upscale,
            )
        if self.mosaic_layout == "grid_2x2" or (
            self.mosaic_layout == "adaptive_grid" and len(images) <= 4
        ):
            cols = rows = 2
        else:
            cols = rows = 3
        return _layout_grid_tiles(
            images,
            cols=cols,
            rows=rows,
            canvas_size=self.input_size,
            gutter_px=self.mosaic_gutter_px,
            max_upscale=self.max_upscale,
        )

    def _classify_decoded_single(self, bgr: np.ndarray) -> ClassificationObservation:
        letterboxed = _letterbox_bgr(bgr, self.input_size, max_upscale=self.max_upscale)
        raw_out = self._forward_canvas(letterboxed)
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

    def classify(self, crop: m.TargetCropEvent) -> ClassificationObservation | None:
        if not crop.image_bytes:
            return None
        buf = np.frombuffer(crop.image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            return None
        return self._classify_decoded_single(bgr)

    def classify_batch(
        self, crops: Sequence[m.TargetCropEvent]
    ) -> list[ClassificationObservation | None]:
        """Classify multiple crops via tiled mosaic passes (falling back to single for 1-item chunks)."""
        results: list[ClassificationObservation | None] = [None] * len(crops)
        valid: list[tuple[int, np.ndarray]] = []
        for idx, crop in enumerate(crops):
            if not crop.image_bytes:
                continue
            buf = np.frombuffer(crop.image_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is not None and bgr.size > 0:
                valid.append((idx, bgr))

        for start in range(0, len(valid), self.mosaic_max_batch_size):
            chunk = valid[start : start + self.mosaic_max_batch_size]
            if len(chunk) == 1:
                orig_idx, img = chunk[0]
                results[orig_idx] = self._classify_decoded_single(img)
                continue
            chunk_imgs = [img for _, img in chunk]
            resized, tiles = self._layout_chunk(chunk_imgs)
            canvas = _compose_mosaic(
                resized,
                tiles,
                canvas_size=self.input_size,
                gutter_mode=self.mosaic_gutter_mode,
                gutter_px=self.mosaic_gutter_px,
            )
            raw_out = self._forward_canvas(canvas)
            parsed = parse_yolo_mosaic_scores(
                raw_out,
                tiles,
                class_names=self.class_names,
                negative_label=self.negative_label,
            )
            for (orig_idx, _), (label, conf, scores) in zip(chunk, parsed, strict=True):
                results[orig_idx] = ClassificationObservation(
                    label=label,
                    confidence=conf,
                    class_scores=scores,
                    classifier_id=self._classifier_id,
                )
        return results
