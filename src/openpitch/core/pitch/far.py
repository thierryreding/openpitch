# SPDX-License-Identifier: GPL-3.0-or-later
"""How far the chosen ball is from the players: a check of ball selection without
labels.

The ball is where the players are most of the time. A chosen ball far from every
player for a while is either a long ball or a wrong choice: a cone, a spare ball, a
ball on the next pitch. This lists those stretches, so a person can look at them, and
sums them up, so two tracking runs can be compared. Distances are on the pitch (meters,
through the calibration), from the ball's ground point, which is right only when it
rolls: a ball in the air shows further away.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np


@dataclass
class FarStretch:
    """Consecutive analyzed frames where the chosen ball (one segment) was far from
    every player."""

    pts: int
    seconds: float
    #: Playing time number (1, 2, ...), 0 when outside every one.
    period: int
    track_id: int
    #: Median distance to the nearest player (m), the ball's median position (m) and
    #: how far it moved (m, the larger side of its extent).
    nearest: float
    x: float
    y: float
    moved: float
    frames: int
    interpolated: int
    #: Frames of it whose ball is off the pitch rectangle (beyond the margin).
    outside: int
    start: float  # seconds into the video


@dataclass
class FarReport:
    frames: int
    far: float
    #: Nearest-player distance percentiles: 50, 90, 99.
    percentiles: tuple[float, float, float]
    #: Share of frames with the chosen ball further than ``far`` from every player.
    share: float
    stretches: list[FarStretch] = field(default_factory=list)

    @property
    def far_seconds(self) -> float:
        return sum(s.seconds for s in self.stretches)


def far_ball(
    analysis: str | os.PathLike[str],
    far: float = 12.0,
    min_seconds: float = 0.5,
    join: float = 1.0,
    progress=None,
) -> FarReport:
    """The frames with a chosen ball in a tracked analysis, inside its playing time,
    and the stretches of at least ``min_seconds`` where the ball was more than ``far``
    meters from every tracked player on the pitch (frames of one ball segment less
    than ``join`` seconds apart belong to one stretch). Needs a calibration."""
    from openpitch.core.pitch.project import positions
    from openpitch.core.schema.analysis import read_header
    from openpitch.core.schema.annotations import periods_for_analysis

    header = read_header(analysis)
    if header is None:
        raise ValueError(f"{analysis}: not an analysis file")
    tb = Fraction(header.video.time_base)
    periods = sorted(tuple(p) for p in header.params.get("periods") or [])
    periods = periods or sorted(tuple(p) for p in periods_for_analysis(analysis))

    def period_of(pts: int) -> int:
        return next((k + 1 for k, (a, b) in enumerate(periods) if a <= pts < b), 0)

    rows: list[tuple] = []  # pts, track id, interpolated, nearest, x, y, outside

    def flush(pts, ball, players) -> None:
        if ball is None or not players:
            return
        d = np.hypot(*(np.array(players) - (ball.x, ball.y)).T)
        rows.append((pts, ball.track_id, ball.interpolated, float(d.min()), ball.x, ball.y,
                     ball.outside))  # fmt: skip

    current, ball, players = None, None, []
    for p in positions(analysis, progress=progress):
        if periods and not period_of(p.pts):
            continue
        if p.pts != current:
            flush(current, ball, players)
            current, ball, players = p.pts, None, []
        if not p.valid:
            continue
        if p.cls == "ball":
            if p.track_id is not None:
                ball = p
        elif p.track_id is not None and not p.outside:
            players.append((p.x, p.y))
    flush(current, ball, players)
    if not rows:
        return FarReport(frames=0, far=far, percentiles=(0.0, 0.0, 0.0), share=0.0)

    nearest = np.array([r[3] for r in rows])
    p50, p90, p99 = (float(v) for v in np.percentile(nearest, [50, 90, 99]))
    stretches: list[FarStretch] = []
    run: list[tuple] = []

    def close() -> None:
        if not run:
            return
        start, end = float(run[0][0] * tb), float(run[-1][0] * tb)
        if end - start >= min_seconds:
            xy = np.array([(r[4], r[5]) for r in run])
            stretches.append(
                FarStretch(
                    pts=int(run[0][0]),
                    seconds=end - start,
                    period=period_of(run[0][0]),
                    track_id=int(run[0][1]),
                    nearest=float(np.median([r[3] for r in run])),
                    x=float(np.median(xy[:, 0])),
                    y=float(np.median(xy[:, 1])),
                    moved=float(np.ptp(xy, axis=0).max()),
                    frames=len(run),
                    interpolated=sum(bool(r[2]) for r in run),
                    outside=sum(bool(r[6]) for r in run),
                    start=start,
                )
            )
        run.clear()

    for r in rows:
        t = float(r[0] * tb)
        if run and (r[1] != run[-1][1] or t - float(run[-1][0] * tb) >= join):
            close()
        if r[3] > far:
            run.append(r)
    close()
    stretches.sort(key=lambda s: -s.seconds)
    return FarReport(
        frames=len(rows),
        far=far,
        percentiles=(p50, p90, p99),
        share=float((nearest > far).mean()),
        stretches=stretches,
    )
