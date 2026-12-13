# SPDX-License-Identifier: GPL-3.0-or-later
"""How far the picture moved: a summary of a motion file (docs/design/pipeline.md,
"Camera sway").

For a set of points of the reference picture (the pitch area's corners when the video
has one, else a grid over the picture), each measured frame's homography gives where
they are in that frame. The worst point per frame is the frame's displacement: its
median, high percentiles and maximum over the video and per block of minutes, the
change between consecutive measured frames (quick sway against slow drift), the fit
errors, and the references (a knock or re-aim the estimator could not follow). NumPy
only; it reads the file, nothing is measured.
"""

from __future__ import annotations

import os
from fractions import Fraction
from pathlib import Path

import numpy as np
from pydantic import BaseModel

#: Length of the summary's time blocks (s).
BLOCK = 300.0
#: Grid over the picture when there is no pitch area (columns, rows).
GRID = (5, 4)
#: Jolts listed by default, and how far apart (s) two must be to count as two.
JOLTS = 5
JOLT_GAP = 3.0


class Stats(BaseModel):
    median: float
    p95: float
    p99: float
    max: float


class Block(BaseModel):
    #: Seconds from the first measured frame.
    start: float
    end: float
    frames: int
    median: float
    p95: float
    max: float


class Jolt(BaseModel):
    """A sudden move of the picture: the largest move of one point between two
    consecutive measured frames (a knock on the mast, a ball hitting it)."""

    #: Seconds in the video (its pts times the time base), and the frame.
    time: float
    frame: int
    #: The point's move between the measured frames, and the displacement from the
    #: reference there (source pixels).
    step: float
    displacement: float


class ReferenceInfo(BaseModel):
    id: int
    frame: int
    #: Seconds from the first measured frame.
    time: float
    #: Whether its picture could be related to the previous reference's.
    linked: bool


class MotionSummary(BaseModel):
    path: str
    #: "pitch area" or "grid", and how many points.
    points: str
    point_count: int
    #: Measured frames, and the seconds they span.
    frames: int
    seconds: float
    #: Measured frames that cannot be related to the first reference (after a
    #: reference without ``to_previous``): measured against their own reference.
    unlinked: int
    #: Displacement of the worst point per frame from the reference (source pixels).
    displacement: Stats | None
    #: Where the largest displacement was: frame and seconds from the first frame.
    max_frame: int | None = None
    max_time: float | None = None
    #: Per ``BLOCK`` seconds.
    blocks: list[Block] = []
    #: Change of the displacement between consecutive measured frames (source pixels):
    #: small against the displacement itself, the camera drifted slowly; large, it
    #: swayed. ``point_change``: the largest move of one point between them.
    change: Stats | None = None
    point_change: Stats | None = None
    #: Fit error of the estimates (median reprojection error of the matched points, in
    #: the pixels the motion was measured in); None without errors in the file.
    error_median: float | None = None
    error_p95: float | None = None
    references: list[ReferenceInfo] = []
    #: The largest sudden moves, largest first, at least ``JOLT_GAP`` s apart.
    jolts: list[Jolt] = []
    #: Length of the blocks (s).
    block: float = BLOCK


def grid_points(width: int, height: int, grid: tuple[int, int] = GRID) -> np.ndarray:
    """A grid of points over a ``width`` x ``height`` picture, its corners included."""
    xs = np.linspace(0, width, grid[0])
    ys = np.linspace(0, height, grid[1])
    return np.array([(x, y) for y in ys for x in xs], np.float64)


def _stats(values: np.ndarray) -> Stats | None:
    if len(values) == 0:
        return None
    p = np.percentile(values, [50, 95, 99])
    return Stats(median=float(p[0]), p95=float(p[1]), p99=float(p[2]), max=float(values.max()))


def _mapped(matrices: np.ndarray, points: np.ndarray) -> np.ndarray:
    """``points`` of each frame mapped into the reference picture (F, N, 2): how far
    the picture under them moved. (The inverse, where the reference's points are in
    the frame, differs by a fraction of a pixel at these sizes.)"""
    p = np.column_stack([points, np.ones(len(points))])  # (N, 3)
    q = np.einsum("fij,nj->fni", matrices, p)
    return q[..., :2] / q[..., 2:3]


def summarize_motion(
    path: str | os.PathLike[str],
    points=None,
    *,
    block: float = BLOCK,
    jolts: int = JOLTS,
) -> MotionSummary:
    """Summarize the motion file ``path`` for ``points`` of the reference picture
    (source pixels, e.g. the pitch area polygon), or a grid over the picture."""
    from openpitch.core.schema.motion import MotionTrack

    track = MotionTrack.load(path)
    video = track.header.video
    kind = "pitch area" if points is not None else "grid"
    pts = (
        grid_points(video.width, video.height)
        if points is None
        else np.asarray(points, np.float64).reshape(-1, 2)
    )
    n = len(track.frames)
    tb = float(Fraction(video.time_base))
    times = (track.pts - (track.pts[0] if n else 0)) * tb
    linked = track.linked_mask
    refs = []
    for r in track.references:
        t = (r.pts - int(track.pts[0])) * tb if n else 0.0
        refs.append(
            ReferenceInfo(id=r.id, frame=r.frame, time=t, linked=r.id == 0 or bool(r.to_previous))
        )
    summary = MotionSummary(
        path=str(path),
        points=kind,
        point_count=len(pts),
        frames=n,
        seconds=float(times[-1]) if n else 0.0,
        unlinked=int(np.count_nonzero(~linked)),
        displacement=None,
        references=refs,
        block=block,
    )
    if n == 0:
        return summary

    where = _mapped(track.matrices, pts)  # (F, N, 2)
    worst = np.linalg.norm(where - pts[None], axis=2).max(axis=1)
    k = int(np.argmax(worst))
    summary.displacement = _stats(worst)
    summary.max_frame = int(track.frames[k])
    summary.max_time = float(times[k])

    for start in np.arange(0.0, max(times[-1], 0.0) + 1e-9, block):
        inside = (times >= start) & (times < start + block)
        if inside.any():
            w = worst[inside]
            summary.blocks.append(
                Block(
                    start=float(start),
                    end=float(min(start + block, times[-1])),
                    frames=int(inside.sum()),
                    median=float(np.median(w)),
                    p95=float(np.percentile(w, 95)),
                    max=float(w.max()),
                )
            )

    if n > 1:
        same = linked[1:] == linked[:-1]
        summary.change = _stats(np.abs(np.diff(worst))[same])
        step = np.linalg.norm(where[1:] - where[:-1], axis=2).max(axis=1)
        summary.point_change = _stats(step[same])
        step = np.where(same, step, 0.0)  # a new unrelated reference is no move
        seconds = track.pts[1:] * tb
        summary.jolts = [
            Jolt(
                time=float(seconds[i]),
                frame=int(track.frames[i + 1]),
                step=float(step[i]),
                displacement=float(worst[i + 1]),
            )
            for i in _peaks(step, seconds, jolts, JOLT_GAP)
        ]
    errors = track.errors[np.isfinite(track.errors)]
    if len(errors):
        summary.error_median = float(np.median(errors))
        summary.error_p95 = float(np.percentile(errors, 95))
    return summary


def _peaks(values: np.ndarray, times: np.ndarray, count: int, gap: float) -> list[int]:
    """Indices of the ``count`` largest positive ``values``, each at least ``gap``
    seconds from a larger one."""
    out: list[int] = []
    for i in np.argsort(values)[::-1]:
        if len(out) >= count or values[i] <= 0:
            break
        if all(abs(times[i] - times[j]) >= gap for j in out):
            out.append(int(i))
    return out


def summarize_video_motion(
    video: str | os.PathLike[str],
    motion: str | os.PathLike[str] | None = None,
    *,
    jolts: int = JOLTS,
) -> MotionSummary:
    """Summarize the motion of ``video`` (its motion file, or ``motion``) over its
    pitch area, if it has one, else over a grid. Raises ``FileNotFoundError`` without a
    motion file."""
    from openpitch.core.schema.annotations import pitch_area
    from openpitch.core.schema.motion import find_motion, motion_path, read_header

    if motion is None:
        beside = motion_path(video)
        header = read_header(beside) if beside.exists() else None
        if header is not None:
            motion = beside
        else:
            from openpitch.core.video import load_frame_index

            found = find_motion(load_frame_index(video).content_hash or "", video)
            if found is None:
                raise FileNotFoundError(f"{video}: no motion file; measure it first")
            motion = found
    header = read_header(motion)
    if header is None:
        raise ValueError(f"{motion}: not a motion file")
    area = pitch_area(header.video.content_hash, Path(video))
    return summarize_motion(motion, area, jolts=jolts)


def format_summary(s: MotionSummary, short: bool = False) -> list[str]:
    """The summary as text lines (``short``: the main numbers only)."""

    def mmss(t: float | None) -> str:
        if t is None:
            return "?"
        m, sec = divmod(t, 60)
        return f"{int(m)}:{sec:04.1f}"

    if s.displacement is None:
        return [f"{s.path}: no measured frames"]
    d = s.displacement
    lines = [
        f"worst {s.points} point ({s.point_count} points) moved a median {d.median:.1f} px"
        f" (95th {d.p95:.1f}, 99th {d.p99:.1f}, max {d.max:.1f} at {mmss(s.max_time)})"
        f" over {s.frames} measured frames, {mmss(s.seconds)}",
    ]
    if s.change is not None:
        c = s.change
        lines.append(
            f"change between measured frames: 95th {c.p95:.2f}, 99th {c.p99:.2f},"
            f" max {c.max:.1f} px"
            + (
                ""
                if short or s.point_change is None
                else f" (one point: 95th {s.point_change.p95:.2f}, max {s.point_change.max:.1f})"
            )
        )
    if s.error_median is not None:
        lines.append(f"fit error: median {s.error_median:.2f}, 95th {s.error_p95:.2f} px")
    later = [r for r in s.references if r.id != 0]
    if later:
        when = ", ".join(f"{mmss(r.time)}{'' if r.linked else ' (unrelated)'}" for r in later)
        lines.append(f"references: {len(s.references)} (new at {when})")
    else:
        lines.append("references: 1 (no knock or re-aim)")
    if s.unlinked:
        lines.append(f"{s.unlinked} frames cannot be related to the first reference")
    if not short and s.jolts:
        lines.append("largest jolts (time in the video, move of one point between frames):")
        for j in s.jolts:
            lines.append(
                f"  {mmss(j.time)} (frame {j.frame}): {j.step:.1f} px,"
                f" {j.displacement:.1f} px from the reference"
            )
    if not short and s.blocks:
        lines.append(f"per {s.block / 60:g} minutes:")
        for b in s.blocks:
            lines.append(
                f"  {mmss(b.start)}-{mmss(b.end)}: median {b.median:.1f}, 95th {b.p95:.1f},"
                f" max {b.max:.1f} px ({b.frames} frames)"
            )
    return lines
