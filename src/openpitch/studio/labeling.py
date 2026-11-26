# SPDX-License-Identifier: GPL-3.0-or-later
"""Labeling the ball in Studio (docs/decisions/0013): the logic, without Qt.

A click on the ball labels it in the frame on screen and moves on ``step`` frames (half a
second), so a minute of footage takes a couple of minutes to label. A click near one of
the detector's ball candidates (even the weak ones that are not drawn) takes its box,
which is precise at full resolution while the click is on the scaled preview; elsewhere
the label is a box around the click as large as the last labeled ball. "No ball" marks a
frame as done without a ball, and the chosen ball of a tracked analysis can be accepted
as it is.
"""

from __future__ import annotations

import numpy as np

from openpitch.core.schema.analysis import Detection
from openpitch.core.schema.labels import BALL, Label, Labels

#: How far a click may be from a candidate to take its box, in candidate sizes.
SNAP = 1.5
#: Label step in seconds.
STEP_SECONDS = 0.5
#: Ball size before any is labeled, as a share of the frame height.
DEFAULT_SIZE = 0.004


class BallLabeler:
    def __init__(self, labels: Labels, height: int, fps: float) -> None:
        self.labels = labels
        self.step = max(1, round(STEP_SECONDS * (fps or 30.0)))
        sizes = [label.size for label in labels.labels if label.cls == BALL]
        self.size = float(np.median(sizes)) if sizes else max(4.0, DEFAULT_SIZE * height)

    def ball(self, frame: int) -> Label | None:
        balls = [b for b in self.labels.at(frame, BALL) if b.verdict == "object"]
        return balls[-1] if balls else None

    def is_done(self, frame: int) -> bool:
        return self.labels.is_done(frame, BALL)

    @property
    def done(self) -> int:
        return len(self.labels.done_frames(BALL))

    def click(self, frame: int, pts: int, x: float, y: float, candidates: list[Detection]) -> Label:
        """Label the ball at (x, y) in source pixels, snapped to a nearby candidate."""
        box, source = None, "manual"
        best = None
        for det in candidates:
            if det.cls != BALL or det.interpolated:
                continue  # a filled-in ball is only a guess: the click is more exact
            x1, y1, x2, y2 = det.bbox
            size = max(x2 - x1, y2 - y1)
            d = float(np.hypot((x1 + x2) / 2 - x, (y1 + y2) / 2 - y))
            if d <= SNAP * max(size, 4.0) and (best is None or d < best[0]):
                best = (d, det.bbox, size)
        if best is not None:
            box, source = best[1], "verified"
            self.size = best[2]
        else:
            half = self.size / 2
            box = (x - half, y - half, x + half, y + half)
        label = self.labels.set_ball(frame, pts, box, source=source)
        assert label is not None
        return label

    def accept(self, frame: int, pts: int, chosen: Detection) -> Label:
        """Accept the chosen ball of a tracked analysis as the label of ``frame``."""
        label = self.labels.set_ball(frame, pts, chosen.bbox, source="verified")
        assert label is not None
        x1, y1, x2, y2 = chosen.bbox
        self.size = max(x2 - x1, y2 - y1)
        return label

    def no_ball(self, frame: int, pts: int) -> None:
        self.labels.set_ball(frame, pts, None)

    def clear(self, frame: int, pts: int) -> None:
        """Forget the ball of ``frame``: its labels go and it is no longer done."""
        for label in self.labels.at(frame, BALL):
            self.labels.delete(label.id)
        self.labels.undo_done(frame, pts, BALL)
