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
    #: The pitch area (source pixels): tiles cover only the far part of it (see
    #: ``area_depth``), enlarged by ``overlap`` (room for the heads of players on the far
    #: line), and tiles that do not touch it are left out. Tiles exist for small,
    #: distant players and the ball; near the camera and off the pitch the whole-frame
    #: pass is enough. None: tile the whole frame.
    area: tuple[tuple[float, float], ...] | None = None
    #: The share of the area's height, from its far (top) edge, that tiles cover. On a
    #: static wide view players in the far 40% of the pitch were 60 to 75 px tall (20 to
    #: 25 px at a 1280 px network input), nearer ones 140 px and more; the ball, about a
    #: seventh of a player's height, needs tiles a little further. 0.5 plus the overlap
    #: gave one row of 4 tiles instead of 12 (docs/design/pipeline.md).
    area_depth: float = 0.5


def _starts(length: int, size: int, overlap: int) -> list[int]:
    if length <= size:
        return [0]
    n = math.ceil((length - overlap) / (size - overlap))
    return [round(i * (length - size) / (n - 1)) for i in range(n)]


def tile_grid(width: int, height: int, spec: TileSpec) -> list[tuple[int, int, int, int]]:
    """Tiles ``(x1, y1, x2, y2)`` covering the frame (or the pitch area, ``spec.area``),
    spread evenly, each at most ``spec.size`` square and overlapping by at least
    ``spec.overlap``."""
    if spec.overlap >= spec.size:
        raise ValueError("tile overlap must be smaller than the tile size")
    left, top, right, bottom = 0, 0, width, height
    if spec.area is not None:
        pts = np.asarray(spec.area, np.float64)
        left = max(0, int(pts[:, 0].min()) - spec.overlap)
        far, near = float(pts[:, 1].min()), float(pts[:, 1].max())
        top = max(0, int(far) - spec.overlap)
        right = min(width, int(np.ceil(pts[:, 0].max())) + spec.overlap)
        reach = far + spec.area_depth * (near - far)
        bottom = min(height, int(np.ceil(reach)) + spec.overlap)
    xs = _starts(right - left, spec.size, spec.overlap)
    ys = _starts(bottom - top, spec.size, spec.overlap)
    tiles = [
        (left + x, top + y, min(left + x + spec.size, right), min(top + y + spec.size, bottom))
        for y in ys
        for x in xs
    ]
    if spec.area is not None:
        tiles = [t for t in tiles if _touches(t, spec.area)]
    return tiles


def _touches(tile: tuple[int, int, int, int], area) -> bool:
    """Whether ``tile`` and the polygon ``area`` overlap (sampled on a fine grid)."""
    from openpitch.core.pitch import PitchArea

    x1, y1, x2, y2 = tile
    xs, ys = np.meshgrid(np.linspace(x1, x2, 17), np.linspace(y1, y2, 17))
    points = np.column_stack([xs.ravel(), ys.ravel()])
    polygon = PitchArea(area)
    corners_in = ((polygon.points[:, 0] >= x1) & (polygon.points[:, 0] <= x2)) & (
        (polygon.points[:, 1] >= y1) & (polygon.points[:, 1] <= y2)
    )
    return bool(corners_in.any() or polygon.contains(points).any())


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
