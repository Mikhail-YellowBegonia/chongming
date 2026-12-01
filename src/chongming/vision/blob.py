"""Blob extraction: connected component analysis."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from chongming.vision.pipeline import Blob, PipelineContext, Stage


@dataclass
class BlobExtractionConfig:
    """Configuration for blob extraction."""

    min_area_px2: float = 10.0  # Minimum component area
    max_area_px2: float | None = None  # Maximum area (None = no limit)
    apply_dilation: bool = True  # Dilate before connected components (merge target fragments)
    dilation_kernel_size: int = 5  # Size of dilation kernel (5: better multi-target separation)
    merge_gap_px: float | None = None  # Optional L1 radius-subtracted 2D blob merge gap


def merge_blobs_l1(blobs: list[Blob], merge_gap_px: float) -> list[Blob]:
    """Merge nearby blobs by Manhattan distance minus L1 45-degree-square radii (sqrt(area/2))."""
    n = len(blobs)
    if n <= 1:
        return blobs
    radii = [math.sqrt(b.area_px2 * 0.5) for b in blobs]
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        cx_i, cy_i = blobs[i].centroid_px
        for j in range(i + 1, n):
            cx_j, cy_j = blobs[j].centroid_px
            l1_dist = abs(cx_i - cx_j) + abs(cy_i - cy_j)
            if l1_dist - (radii[i] + radii[j]) <= merge_gap_px:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    merged: list[Blob] = []
    for idxs in groups.values():
        total_area = sum(blobs[i].area_px2 for i in idxs)
        cx = sum(blobs[i].centroid_px[0] * blobs[i].area_px2 for i in idxs) / total_area
        cy = sum(blobs[i].centroid_px[1] * blobs[i].area_px2 for i in idxs) / total_area
        min_x = min(blobs[i].bounding_box[0] for i in idxs)
        min_y = min(blobs[i].bounding_box[1] for i in idxs)
        max_x = max(blobs[i].bounding_box[0] + blobs[i].bounding_box[2] for i in idxs)
        max_y = max(blobs[i].bounding_box[1] + blobs[i].bounding_box[3] for i in idxs)
        merged.append(
            Blob(
                centroid_px=(cx, cy),
                area_px2=total_area,
                bounding_box=(min_x, min_y, max_x - min_x, max_y - min_y),
            )
        )
    return merged


class BlobExtractionStage(Stage):
    """Extract connected components (blobs) from filtered mask.

    Optional dilation before extraction helps merge nearby pixels.
    """

    def __init__(self, config: BlobExtractionConfig) -> None:
        self.config = config
        self.dilation_kernel: np.ndarray | None
        if config.apply_dilation:
            self.dilation_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (config.dilation_kernel_size, config.dilation_kernel_size)
            )
        else:
            self.dilation_kernel = None

    def process(self, context: PipelineContext) -> None:
        # Use filtered_mask if available, otherwise fall back to motion_mask
        if context.filtered_mask is not None:
            mask = context.filtered_mask
        elif context.motion_mask is not None:
            mask = context.motion_mask
        else:
            raise ValueError(
                "BlobExtractionStage requires either filtered_mask or motion_mask from previous stage"
            )

        # Optional dilation to merge nearby pixels
        working_mask = mask
        if self.config.apply_dilation and self.dilation_kernel is not None:
            working_mask = cv2.dilate(mask, self.dilation_kernel)

        # Connected component analysis
        num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(
            working_mask, connectivity=8
        )
        context.debug_data["component_count"] = num_labels - 1

        blobs = []
        # Skip label 0 (background)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]

            # Min-area filtering before optional L1 blob merging
            if area < self.config.min_area_px2:
                continue
            if (
                self.config.merge_gap_px is None
                and self.config.max_area_px2 is not None
                and area > self.config.max_area_px2
            ):
                continue

            centroid = (float(centroids[i, 0]), float(centroids[i, 1]))
            bbox = (
                int(stats[i, cv2.CC_STAT_LEFT]),
                int(stats[i, cv2.CC_STAT_TOP]),
                int(stats[i, cv2.CC_STAT_WIDTH]),
                int(stats[i, cv2.CC_STAT_HEIGHT]),
            )

            blobs.append(Blob(centroid_px=centroid, area_px2=float(area), bounding_box=bbox))

        if self.config.merge_gap_px is not None:
            blobs = merge_blobs_l1(blobs, self.config.merge_gap_px)
            if self.config.max_area_px2 is not None:
                blobs = [b for b in blobs if b.area_px2 <= self.config.max_area_px2]

        context.blobs = blobs
        context.debug_data["blob_count"] = len(blobs)
        context.debug_data["dilated_mask"] = working_mask if self.config.apply_dilation else None
