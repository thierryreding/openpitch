# SPDX-License-Identifier: GPL-3.0-or-later
"""The pitch area: a polygon in the image, around the pitch, that tells players from
the people next to it.

Detectors find everyone in the picture: spectators, coaches, parents, substitutes. The
pitch area keeps the people standing on the pitch, judged by their foot point (the
bottom center of the box) against a polygon in source pixels (docs/decisions/0003).

A person standing on the touchline has their feet on the edge of the polygon, and one
running along it may be a step outside. So the test allows a margin around the polygon
that scales with the box height, so that it means about the same wherever they are in
the picture (``DEFAULT_MARGIN``).

An image polygon only works for a camera that does not move (a static wide-angle
camera). A panning camera needs the pitch outline projected through its calibration,
per frame (docs/design/pipeline.md).
"""

from __future__ import annotations

import numpy as np

#: Margin around the polygon, as a fraction of the box height. Small, because the far
#: side of the pitch is foreshortened: there a box height of image covers several meters
#: of ground, and a margin of 0.3 let in spectators standing 2 to 4 m behind the far
#: line on the synthetic benchmark (docs/design/pipeline.md). Users draw the area a
#: little outside the lines instead. A margin in meters needs pitch calibration.
DEFAULT_MARGIN = 0.1


def foot_points(boxes: np.ndarray) -> np.ndarray:
    """Bottom centers of ``boxes`` (N, 4) ``[x1, y1, x2, y2]``: (N, 2)."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1)


class PitchArea:
    """A polygon in source pixels (at least three points, in order around it)."""

    def __init__(self, points) -> None:
        pts = np.asarray(points, np.float64).reshape(-1, 2)
        if len(pts) < 3:
            raise ValueError("a pitch area needs at least three points")
        self.points = pts

    def as_list(self) -> list[tuple[float, float]]:
        return [(float(x), float(y)) for x, y in self.points]

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Which of ``points`` (N, 2) lie inside the polygon (even-odd rule)."""
        p = np.asarray(points, np.float64).reshape(-1, 2)
        x, y = p[:, 0:1], p[:, 1:2]
        a = self.points
        b = np.roll(a, -1, axis=0)
        ax, ay, bx, by = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
        # Edges crossing the horizontal line through the point, right of it.
        crosses = (ay > y) != (by > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            at_x = ax + (y - ay) * (bx - ax) / (by - ay)
        return np.count_nonzero(crosses & (x < at_x), axis=1) % 2 == 1

    def distance(self, points: np.ndarray) -> np.ndarray:
        """Distance of ``points`` (N, 2) to the polygon's outline."""
        p = np.asarray(points, np.float64).reshape(-1, 1, 2)
        a = self.points[None, :, :]
        d = np.roll(self.points, -1, axis=0)[None, :, :] - a
        length2 = np.maximum((d**2).sum(axis=2), 1e-12)
        t = np.clip(((p - a) * d).sum(axis=2) / length2, 0.0, 1.0)
        nearest = a + t[..., None] * d
        return np.sqrt(((p - nearest) ** 2).sum(axis=2)).min(axis=1)

    def on_pitch(self, boxes: np.ndarray, margin: float = DEFAULT_MARGIN) -> np.ndarray:
        """Which of ``boxes`` (N, 4) stand on the pitch: the foot point inside the
        polygon, or outside by at most ``margin`` times the box height."""
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
        if len(boxes) == 0:
            return np.zeros(0, bool)
        feet = foot_points(boxes)
        inside = self.contains(feet)
        if margin <= 0:
            return inside
        heights = boxes[:, 3] - boxes[:, 1]
        return inside | (self.distance(feet) <= margin * heights)
