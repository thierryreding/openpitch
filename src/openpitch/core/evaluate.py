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

Filled-in positions are also split by their gap's two ends (``GapScores``): ends at one
spot (the path rested there, so the fill is too) or apart (the ball moved; a ball labeled
at one end was kicked during the gap, which a straight line cannot follow).

With ``frames``, the scores also list each frame the chosen ball got wrong (``errors``),
so that the frames can be looked at: was the label right, and what went wrong.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from openpitch.core.schema.analysis import Analysis, Detection, Frame
from openpitch.core.schema.annotations import in_periods
from openpitch.core.schema.labels import BALL, SPARE, Label, Labels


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


#: Gap ends this close (in ball sizes) are at one spot; a label this close to one end is at it.
SAME_SPOT = 2.0


class GapScores(BaseModel):
    """The filled-in chosen ball on frames with a labeled ball, by its gap's ends."""

    #: Both ends at one spot.
    still: int = 0
    still_correct: int = 0
    #: Ends apart.
    moving: int = 0
    moving_correct: int = 0
    #: Wrong, ends apart, with the labeled ball at one end.
    moving_at_end: int = 0
    #: Wrong, while one of the detector's candidates was on the ball.
    wrong_with_candidate: int = 0


class FrameError(BaseModel):
    """A labeled frame where the chosen ball was wrong."""

    frame: int
    pts: int
    #: Seconds from the first frame, as Studio shows the time.
    time: float
    #: ``elsewhere`` (a ball is labeled, the chosen one is not on it), ``no_ball`` (chosen
    #: while the frame has no ball), ``missed`` (a ball is labeled, none chosen).
    kind: Literal["elsewhere", "no_ball", "missed"]
    #: Centres of the labeled ball and of the chosen one, where there is one.
    label: tuple[float, float] | None = None
    chosen: tuple[float, float] | None = None
    #: Distance between the two (source pixels).
    distance: float | None = None
    interpolated: bool = False
    #: Whether one of the detector's candidates was on the labeled ball: if so, ball
    #: selection picked the wrong one; if not, the detector missed it.
    candidate_on_ball: bool = False
    #: The chosen ball is on a box labeled "not a ball".
    on_negative: bool = False
    #: Interpolated: analyzed frames between the gap's ends, and how far apart the ends
    #: are (in sizes of the labeled ball).
    gap_frames: int | None = None
    ends_apart: float | None = None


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
    #: Chosen balls on a labeled spare ball (any frame with one, done or not).
    on_spares: int = 0
    #: Frames with a ball where some candidate was on it.
    candidate_hits: int
    precision: float
    recall: float
    detector_recall: float
    #: The chosen ball where it was detected, and where it was interpolated.
    detected: ChosenScores = Field(default_factory=ChosenScores)
    interpolated: ChosenScores = Field(default_factory=ChosenScores)
    gaps: GapScores = Field(default_factory=GapScores)
    #: With ``frames``: the frames the chosen ball got wrong, in order.
    errors: list[FrameError] = []


def _center(det: Detection) -> tuple[float, float]:
    x1, y1, x2, y2 = det.bbox
    return (x1 + x2) / 2, (y1 + y2) / 2


def _on(det: Detection, label: Label, tolerance: float) -> bool:
    (x, y), (lx, ly) = _center(det), label.center
    return float(np.hypot(x - lx, y - ly)) <= max(3.0, tolerance * label.size)


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _gap_ends(
    analysis: Analysis, order: list[int], i: int, det: Detection, reach: int = 1000
) -> tuple[Detection, Detection, int] | None:
    """The detected ends of the gap that the interpolated ``det`` (on ``order[i]``) fills:
    the nearest analyzed frames before and after with the same track detected, and the
    number of analyzed frames between them."""

    def end(step: int) -> tuple[Detection, int] | None:
        j = i + step
        while 0 <= j < len(order) and abs(j - i) <= reach:
            for d in analysis.frames[order[j]].detections:
                if d.cls == BALL and d.track_id == det.track_id and not d.interpolated:
                    return d, j
            j += step
        return None

    before, after = end(-1), end(1)
    if before is None or after is None:
        return None
    return before[0], after[0], after[1] - before[1] - 1


def _error(
    frame: Frame,
    time: float,
    kind: str,
    balls: list[Label],
    hit: bool,
    det: Detection | None = None,
    negative: bool = False,
) -> FrameError:
    label = balls[-1].center if balls else None
    at = _center(det) if det is not None else None
    far = None
    if label is not None and at is not None:
        far = float(np.hypot(at[0] - label[0], at[1] - label[1]))
    return FrameError(
        frame=frame.frame,
        pts=frame.pts,
        time=time,
        kind=kind,
        label=label,
        chosen=at,
        distance=far,
        interpolated=det is not None and det.interpolated,
        candidate_on_ball=hit,
        on_negative=negative,
    )


def score_ball(
    analysis: Analysis,
    labels: Labels,
    tolerance: float = 1.0,
    periods: list[tuple[int, int]] | None = None,
    frames: bool = False,
) -> BallScores:
    if analysis.header.video.content_hash != labels.header.video.content_hash:
        raise ValueError("the analysis and the labels belong to different videos")
    chosen_scored = "ball" in analysis.header.params
    time_base = Fraction(analysis.header.video.time_base)
    first = analysis.frames.get(0)
    start = first.pts if first is not None else 0  # times as Studio shows them
    errors: list[FrameError] = []
    n_frames = with_ball = without_ball = 0
    candidate_hits = 0
    parts = {False: ChosenScores(), True: ChosenScores()}  # by interpolated
    gaps = GapScores()
    order = sorted(analysis.frames)
    where = {f: i for i, f in enumerate(order)}
    for f in labels.done_frames(BALL):
        frame = analysis.frames.get(f)
        if frame is None or not in_periods(frame.pts, periods):
            continue
        n_frames += 1
        here = labels.at(f, BALL)
        balls = [label for label in here if label.verdict == "object"]
        negatives = [label for label in here if label.verdict == "not"]
        balls_here = [d for d in frame.detections if d.cls == BALL]
        candidates = [d for d in balls_here if not d.interpolated]  # the detector's
        picked = [d for d in balls_here if d.track_id is not None] if chosen_scored else []
        hit = any(_on(d, b, tolerance) for d in candidates for b in balls)
        t = float((frame.pts - start) * time_base)
        if balls:
            with_ball += 1
            candidate_hits += hit
        else:
            without_ball += 1

        for d in picked:
            part = parts[d.interpolated]
            part.chosen += 1
            negative = any(_on(d, n, tolerance) for n in negatives)
            part.on_negatives += negative
            right = any(_on(d, b, tolerance) for b in balls)
            ends = _gap_ends(analysis, order, where[f], d) if d.interpolated and balls else None
            apart = None
            if ends is not None:
                a, b, n = ends
                scale = max(balls[-1].size, 1.0)
                apart = _distance(_center(a), _center(b)) / scale
                at_end = (
                    min(_distance(_center(e), balls[-1].center) for e in (a, b)) / scale
                    <= SAME_SPOT
                )
                if apart <= SAME_SPOT:
                    gaps.still += 1
                    gaps.still_correct += right
                else:
                    gaps.moving += 1
                    gaps.moving_correct += right
                    gaps.moving_at_end += not right and at_end
                gaps.wrong_with_candidate += not right and hit
            if right:
                part.correct += 1
                continue
            if balls:
                part.wrong_place += 1
            else:
                part.when_none += 1
            if frames:
                error = _error(
                    frame, t, "elsewhere" if balls else "no_ball", balls, hit, d, negative
                )
                if ends is not None:
                    error.gap_frames, error.ends_apart = ends[2], apart
                errors.append(error)
        if frames and chosen_scored and balls and not picked:
            errors.append(_error(frame, t, "missed", balls, hit))
    on_spares = 0
    if chosen_scored:
        for f in sorted({label.frame for label in labels.labels if label.cls == SPARE}):
            frame = analysis.frames.get(f)
            if frame is None or not in_periods(frame.pts, periods):
                continue
            spares = labels.at(f, SPARE)
            on_spares += any(
                _on(d, s, tolerance)
                for d in frame.detections
                if d.cls == BALL and d.track_id is not None
                for s in spares
            )
    for part in parts.values():
        part.precision = part.correct / part.chosen if part.chosen else 0.0
        part.recall = part.correct / with_ball if with_ball else 0.0
    detected, interpolated = parts[False], parts[True]

    def total(name: str) -> int:
        return getattr(detected, name) + getattr(interpolated, name)

    chosen, correct = total("chosen"), total("correct")
    return BallScores(
        frames=n_frames,
        with_ball=with_ball,
        without_ball=without_ball,
        chosen_scored=chosen_scored,
        chosen=chosen,
        correct=correct,
        wrong_place=total("wrong_place"),
        when_none=total("when_none"),
        on_negatives=total("on_negatives"),
        on_spares=on_spares,
        candidate_hits=candidate_hits,
        precision=correct / chosen if chosen else 0.0,
        recall=correct / with_ball if with_ball else 0.0,
        detector_recall=candidate_hits / with_ball if with_ball else 0.0,
        detected=detected,
        interpolated=interpolated,
        gaps=gaps,
        errors=errors,
    )


class CandidateScores(BaseModel):
    """A detector's ball candidates on labeled frames, without tracking: how often the
    ball is among them, and how often the most confident one is on it (what a set of
    weights does for ball selection, docs/decisions/0027)."""

    frames: int
    with_ball: int
    without_ball: int
    #: Frames with a ball where some candidate was on it.
    candidate_hits: int
    detector_recall: float
    #: Frames with a ball whose most confident candidate was on it.
    top_correct: int
    top_recall: float
    #: Frames without a ball with a candidate from ``conf``.
    false_alarms: int
    #: Mean confidence of the best candidate on the ball, where there was one.
    mean_conf_on_ball: float
    #: Candidates per frame.
    candidates: float


def score_candidates(
    frames: dict[int, list[Detection]],
    labels: Labels,
    tolerance: float = 1.0,
    conf: float = 0.35,
) -> CandidateScores:
    """Score the ball candidates of ``frames`` (frame -> detections) on the frames done
    for the ball among them."""
    n = with_ball = without_ball = hits = top = alarms = count = 0
    confs: list[float] = []
    for f in labels.done_frames(BALL):
        dets = frames.get(f)
        if dets is None:
            continue
        n += 1
        balls = [lab for lab in labels.at(f, BALL) if lab.verdict == "object"]
        candidates = sorted((d for d in dets if d.cls == BALL), key=lambda d: d.conf, reverse=True)
        count += len(candidates)
        if not balls:
            without_ball += 1
            alarms += any(d.conf >= conf for d in candidates)
            continue
        with_ball += 1
        on = [d for d in candidates if any(_on(d, b, tolerance) for b in balls)]
        if on:
            hits += 1
            confs.append(on[0].conf)
        if candidates and on and candidates[0] is on[0]:
            top += 1
    return CandidateScores(
        frames=n,
        with_ball=with_ball,
        without_ball=without_ball,
        candidate_hits=hits,
        detector_recall=hits / with_ball if with_ball else 0.0,
        top_correct=top,
        top_recall=top / with_ball if with_ball else 0.0,
        false_alarms=alarms,
        mean_conf_on_ball=float(np.mean(confs)) if confs else 0.0,
        candidates=count / n if n else 0.0,
    )
