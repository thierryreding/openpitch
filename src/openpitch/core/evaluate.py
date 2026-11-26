# SPDX-License-Identifier: GPL-3.0-or-later
"""Scores of an analysis against the ground truth in a labels file (docs/decisions/0013).

Only frames that are both analyzed and ``done`` for a class count (and, with
``periods``, inside the playing time), so a partly labeled video scores fairly: a frame
done for the ball without a ball label is a frame without a ball.

Ball: a ball position is correct if its center is within ``tolerance`` label sizes of
the labeled ball's center (at least 3 px). Scored are the chosen ball of a tracked
analysis (ball detections with a track id) and, for any analysis, the detector's
candidates (was the ball among them at all: the most ball selection can find). The
detector is scored on real detections only; the chosen ball is scored as a whole and,
separately, where it was detected and where tracking filled it in across a gap
(``interpolated``): a label there tells whether the filled-in position was on the ball.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from openpitch.core.schema.analysis import Analysis, Detection
from openpitch.core.schema.annotations import in_periods
from openpitch.core.schema.labels import BALL, Label, Labels


class ChosenScores(BaseModel):
    """Scores of a part of the chosen ball (detected or interpolated positions)."""

    chosen: int = 0
    correct: int = 0
    wrong_place: int = 0
    when_none: int = 0
    on_negatives: int = 0
    precision: float = 0.0
    #: Correct ones of this part over all frames with a ball: the parts add up.
    recall: float = 0.0


class BallScores(BaseModel):
    #: Labeled (done) and analyzed frames, with and without a ball.
    frames: int
    with_ball: int
    without_ball: int
    #: Whether the analysis chose a ball (a tracked analysis); else only candidates.
    chosen_scored: bool
    #: Frames with a chosen ball: on the ball, elsewhere while there is a ball, or while
    #: there is none.
    chosen: int
    correct: int
    wrong_place: int
    when_none: int
    #: Chosen balls on a labeled negative (a box marked "not a ball").
    on_negatives: int
    #: Frames with a ball where some candidate was on it.
    candidate_hits: int
    precision: float
    recall: float
    detector_recall: float
    #: The chosen ball where it was detected, and where it was interpolated.
    detected: ChosenScores = Field(default_factory=ChosenScores)
    interpolated: ChosenScores = Field(default_factory=ChosenScores)


def _center(det: Detection) -> tuple[float, float]:
    x1, y1, x2, y2 = det.bbox
    return (x1 + x2) / 2, (y1 + y2) / 2


def _on(det: Detection, label: Label, tolerance: float) -> bool:
    (x, y), (lx, ly) = _center(det), label.center
    return float(np.hypot(x - lx, y - ly)) <= max(3.0, tolerance * label.size)


def score_ball(
    analysis: Analysis,
    labels: Labels,
    tolerance: float = 1.0,
    periods: list[tuple[int, int]] | None = None,
) -> BallScores:
    if analysis.header.video.content_hash != labels.header.video.content_hash:
        raise ValueError("the analysis and the labels belong to different videos")
    chosen_scored = "ball" in analysis.header.params
    frames = with_ball = without_ball = 0
    candidate_hits = 0
    parts = {False: ChosenScores(), True: ChosenScores()}  # by interpolated
    for f in labels.done_frames(BALL):
        frame = analysis.frames.get(f)
        if frame is None or not in_periods(frame.pts, periods):
            continue
        frames += 1
        here = labels.at(f, BALL)
        balls = [label for label in here if label.verdict == "object"]
        negatives = [label for label in here if label.verdict == "not"]
        balls_here = [d for d in frame.detections if d.cls == BALL]
        candidates = [d for d in balls_here if not d.interpolated]  # the detector's
        picked = [d for d in balls_here if d.track_id is not None] if chosen_scored else []
        if balls:
            with_ball += 1
            if any(_on(d, b, tolerance) for d in candidates for b in balls):
                candidate_hits += 1
        else:
            without_ball += 1
        for d in picked:
            part = parts[d.interpolated]
            part.chosen += 1
            if any(_on(d, b, tolerance) for b in balls):
                part.correct += 1
            elif balls:
                part.wrong_place += 1
            else:
                part.when_none += 1
            if any(_on(d, n, tolerance) for n in negatives):
                part.on_negatives += 1
    for part in parts.values():
        part.precision = part.correct / part.chosen if part.chosen else 0.0
        part.recall = part.correct / with_ball if with_ball else 0.0
    detected, interpolated = parts[False], parts[True]

    def total(name: str) -> int:
        return getattr(detected, name) + getattr(interpolated, name)

    chosen, correct = total("chosen"), total("correct")
    return BallScores(
        frames=frames,
        with_ball=with_ball,
        without_ball=without_ball,
        chosen_scored=chosen_scored,
        chosen=chosen,
        correct=correct,
        wrong_place=total("wrong_place"),
        when_none=total("when_none"),
        on_negatives=total("on_negatives"),
        candidate_hits=candidate_hits,
        precision=correct / chosen if chosen else 0.0,
        recall=correct / with_ball if with_ball else 0.0,
        detector_recall=candidate_hits / with_ball if with_ball else 0.0,
        detected=detected,
        interpolated=interpolated,
    )
