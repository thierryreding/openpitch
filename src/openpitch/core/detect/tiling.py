# SPDX-License-Identifier: GPL-3.0-or-later
"""Tiled (sliced) inference for small objects in large frames.

A detector sees its input scaled to ``imgsz`` (1280 by default). A 4K frame shrinks to a
third, and a player on the far side of an 11v11 pitch, 40-60 px tall in 4K, shrinks to
15-20 px, where detectors miss many. So the frame is cut into overlapping tiles that the
detector sees at full resolution, plus the whole frame scaled down for objects too big
for a tile (docs/design/pipeline.md, "Resolution").

Merging: a detection touching an inner tile edge is cut off by it; with enough overlap
the neighbouring tile holds the whole object, so such detections are dropped. Then
per-class non-maximum suppression removes duplicates from overlaps and the full-frame
pass. Besides IoU, it uses intersection over the smaller box (IoS), which also removes a
fragment that lies inside a whole detection.
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, ConfigDict

from openpitch.core.detect.base import Detections


class TileSpec(BaseModel):
    """How to tile a frame. Recorded in the analysis header's ``params``."""

    model_config = ConfigDict(frozen=True)

    #: Tile size in source pixels (square).
    size: int = 1280
    #: Overlap between neighbouring tiles, in source pixels. Must exceed the tallest
    #: object that should survive being cut by a tile edge.
    overlap: int = 256
    #: Also run the whole frame, scaled to the detector's size (for large objects).
    full_frame: bool = True
    iou: float = 0.5
    ios: float = 0.8


def _starts(length: int, size: int, overlap: int) -> list[int]:
    if length <= size:
        return [0]
    n = math.ceil((length - overlap) / (size - overlap))
    return [round(i * (length - size) / (n - 1)) for i in range(n)]


def tile_grid(width: int, height: int, spec: TileSpec) -> list[tuple[int, int, int, int]]:
    """Tiles ``(x1, y1, x2, y2)`` covering the frame, spread evenly, each at most
    ``spec.size`` square and overlapping by at least ``spec.overlap``."""
    if spec.overlap >= spec.size:
        raise ValueError("tile overlap must be smaller than the tile size")
    xs = _starts(width, spec.size, spec.overlap)
    ys = _starts(height, spec.size, spec.overlap)
    return [(x, y, min(x + spec.size, width), min(y + spec.size, height)) for y in ys for x in xs]


def _inner_edge_cut(det: Detections, tile: tuple[int, int, int, int], width: int, height: int):
    """True for detections touching an edge of ``tile`` that is not an image edge."""
    x1, y1, x2, y2 = tile
    b = det.boxes
    margin = 2.0
    cut = np.zeros(len(det), bool)
    if x1 > 0:
        cut |= b[:, 0] <= x1 + margin
    if y1 > 0:
        cut |= b[:, 1] <= y1 + margin
    if x2 < width:
        cut |= b[:, 2] >= x2 - margin
    if y2 < height:
        cut |= b[:, 3] >= y2 - margin
    return cut


def nms(det: Detections, iou: float = 0.5, ios: float = 0.8) -> Detections:
    """Greedy per-class non-maximum suppression by IoU or intersection over the smaller."""
    if len(det) == 0:
        return det
    keep_all = []
    for cls in np.unique(det.classes):
        idx = np.flatnonzero(det.classes == cls)
        idx = idx[np.argsort(-det.scores[idx], kind="stable")]
        boxes = det.boxes[idx].astype(np.float64)
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        alive = np.ones(len(idx), bool)
        for i in range(len(idx)):
            if not alive[i]:
                continue
            keep_all.append(idx[i])
            rest = np.flatnonzero(alive[i + 1 :]) + i + 1
            if len(rest) == 0:
                break
            ix1 = np.maximum(boxes[i, 0], boxes[rest, 0])
            iy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
            ix2 = np.minimum(boxes[i, 2], boxes[rest, 2])
            iy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
            inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
            union = area[i] + area[rest] - inter
            smaller = np.minimum(area[i], area[rest])
            dup = (inter / np.maximum(union, 1e-9) > iou) | (
                inter / np.maximum(smaller, 1e-9) > ios
            )
            alive[rest[dup]] = False
    keep = np.array(sorted(keep_all), dtype=np.int64)
    return det.select(keep)


def merge(
    per_tile: list[Detections],
    tiles: list[tuple[int, int, int, int]],
    width: int,
    height: int,
    spec: TileSpec,
    full: Detections | None = None,
) -> Detections:
    """Combine tile detections (in tile pixels) and an optional full-frame pass (in
    frame pixels) into one set in frame pixels."""
    parts = []
    for det, tile in zip(per_tile, tiles, strict=True):
        if len(det) == 0:
            continue
        shifted = det.shifted(tile[0], tile[1])
        parts.append(shifted.select(~_inner_edge_cut(shifted, tile, width, height)))
    if full is not None:
        parts.append(full)
    return nms(Detections.concat(parts), spec.iou, spec.ios)
