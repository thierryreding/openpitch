# SPDX-License-Identifier: GPL-3.0-or-later
"""The ball: pick the one real ball out of the detector's ball candidates.

A general detector (COCO ``sports ball``) finds the ball, but at a low score when it is
far away, and also finds leaves on the turf, floodlights, spare balls by the touchline,
signs and bright boots, often with higher scores than the ball. Scores alone cannot
tell them apart; how the candidates behave over time can (measured in
docs/design/pipeline.md, "Ball"):

1. **Static spots.** Leaves, lights and spare balls stay at one spot in the picture,
   even if they are detected only now and then. A candidate at a spot where candidates
   show up in at least ``static_share`` of the frames within ``static_window`` seconds is
   static. But the ball also lies still (before a free kick), so a static candidate is
   not dropped: it may only continue a path that arrives within ``rest_reach`` ball
   sizes of it (the ball came to rest there), never start one, and earns only
   ``rest_link`` per frame instead of its score, so a leaf the path passes cannot pull
   it away from a moving ball.
2. **Pitch area.** With a pitch area, candidates outside it are dropped. A ball in the
   air shows above the point on the ground below it, so a candidate counts as inside if
   it lands in the area when moved down by up to ``area_height`` ball sizes; never
   sideways or upwards (spectators in front of the camera). The ball passes a spot in
   the air once, so a candidate above the area at a spot where candidates keep showing
   up (``air_hits`` frames within ``air_window``: a lens flare in the sky, a bright spot
   on the fence) is dropped, even if it shows too seldom to be static.
3. **Fixed spots.** Cones marking a field, a goal's posts, a mark on a fence: they are
   there all day, at one spot in the picture, and a general detector often takes a white
   cone for a ball. A spot where candidates show up in at least ``fixed_share`` of the
   playing time's slices of ``fixed_slice`` seconds (counted over the whole analysis,
   only when it has ``fixed_min_slices`` of them) is a fixed object, and so are the
   cones clicked for the field or the calibration (``fixed_points``). Candidates there
   are not candidates: a moving ball that passes one is followed across it as across a
   missed frame (and filled in, 5.), but a path never rests or starts there. The ball
   does lie still, but not at the same spot in nearly every minute of a day.
   ``fixed_spots`` also returns the spots, which the tracked file keeps
   (``ball_spots``) for Studio to show.
4. **One path.** Of the rest, at most one candidate per frame is chosen by dynamic
   programming over the frames: every chosen candidate earns its score above
   ``min_conf``, every link to a candidate of an earlier frame that a ball could have
   reached (``max_speed``, within ``max_gap``) earns ``link`` and pays ``gap_cost`` for
   the time in between, and starting a new segment costs ``restart``. Isolated false
   candidates rarely pay for a restart, while the ball keeps being found along a
   plausible path. Segments with fewer than ``min_detections`` are dropped.
5. **Gaps.** The detector misses a small, blurred ball now and then, so a path is
   chosen in short runs. Between two chosen candidates of one segment, the analyzed
   frames without one are filled in if the ball was missed for at most ``fill_gap``
   seconds (``gaps``, ``gap_plan``). A candidate within ``fill_snap`` ball sizes of the
   straight line between the ends (``fill``), left out by the path for its low score,
   is taken as the ball there. Without one, the frame gets the position on the line
   only if the ball crossed the gap as it moved before and after it: the path's
   velocity into one end reaches the other end within ``fill_still`` ball sizes (a ball
   at rest passes). A ball kicked during the gap does not, and the line misses it
   (measured on labeled matches: 29 of 32 fills across ends apart were wrong without a
   candidate near), so no ball is better than a wrong one.

Sizes are in ball sizes (the candidate's box), times in seconds, so the settings hold
for any resolution and frame rate. Only for cameras that do not move: on a panning
camera, static spots move in the picture.
"""

from __future__ import annotations

import re
from pathlib import PurePath

import numpy as np
from pydantic import BaseModel, ConfigDict

#: Columns of a candidate array: x, y (box center), score, size (longer box side).
X, Y, CONF, SIZE = range(4)


class BallSpec(BaseModel):
    """Ball selection settings. Recorded in the tracked analysis header's ``params``."""

    model_config = ConfigDict(frozen=True)

    #: Seconds on either side of a candidate in which a static spot is looked for.
    static_window: float = 5.0
    #: Share of those frames with a candidate at the same spot that makes it static.
    #: Tracking takes ``static_share_for`` the detector unless this is given.
    static_share: float = 0.1
    #: Radius of a spot, in ball sizes.
    static_radius: float = 0.7
    #: Fastest plausible ball, in ball sizes per second (100 is about 22 m/s).
    max_speed: float = 105.0
    #: Longest gap a segment bridges: this many seconds, or ``max_gap_frames`` analyzed
    #: frames if that is longer (a run with a stride misses the ball for as many frames
    #: as one without, but they are further apart).
    max_gap: float = 0.27
    max_gap_frames: int = 8
    #: Scores below this count against a candidate.
    min_conf: float = 0.05
    link: float = 0.15
    #: Cost per second of gap between linked candidates.
    gap_cost: float = 1.5
    restart: float = 0.6
    min_detections: int = 6
    #: A static candidate continues a path arriving within this many ball sizes.
    rest_reach: float = 2.0
    #: What each frame of a resting ball earns (instead of score and ``link``).
    rest_link: float = 0.05
    #: How far above the pitch area a ball may show (in the air), in ball sizes.
    area_height: float = 10.0
    #: A candidate above the pitch area (in the air) is not the ball if candidates show
    #: up at its spot in at least ``air_hits`` other frames within ``air_window`` seconds
    #: either side, not counting the ``air_skip`` seconds around it; 0: no such test.
    air_window: float = 30.0
    air_skip: float = 1.0
    air_hits: int = 3
    #: Longest time without the ball (seconds) that is filled in between two chosen
    #: candidates of one segment; 0: no filling.
    fill_gap: float = 0.5
    #: A candidate this close to the filled-in position (in ball sizes) is taken instead.
    fill_snap: float = 2.0
    #: Without a candidate, a gap is filled in on the line only if the path's velocity
    #: into one end carries the ball to within this many ball sizes of the other end.
    fill_still: float = 2.0
    #: A spot with candidates in at least this share of the playing time's slices is a
    #: fixed object (a cone), never the ball; 0: no such test.
    fixed_share: float = 0.9
    #: The length of a slice (seconds), and how many the playing time must have for the
    #: test (a short clip cannot tell a cone from a ball lying still).
    fixed_slice: float = 60.0
    fixed_min_slices: int = 5


#: ``static_share`` for detections by weights trained on the user's own footage
#: (docs/decisions/0027). They score far fewer leaves and lights, so the ball itself is
#: most of what shows up at a spot, and a strict rule takes the real ball for static.
TRAINED_STATIC_SHARE = 0.5

#: Stock weights the detector fetches by name (``yolo26m.pt``, ``rtdetr-l.pt``).
_STOCK_WEIGHTS = re.compile(r"^(yolo|rtdetr)[\w.-]*\.pt$", re.IGNORECASE)


def trained_weights_name(weights: str) -> bool:
    """Whether detector ``weights`` (as an analysis header names them) are trained ones,
    not stock weights."""
    return not _STOCK_WEIGHTS.match(PurePath(weights).name)


def static_share_for(params: dict) -> float:
    """``static_share`` for a detection run's header ``params``: stricter for stock
    weights (many static false candidates) than for trained ones."""
    detector = params.get("detector")
    weights = detector.get("weights") if isinstance(detector, dict) else None
    if isinstance(weights, str) and trained_weights_name(weights):
        return TRAINED_STATIC_SHARE
    return BallSpec().static_share


def _spot_hits(
    times: np.ndarray, candidates: list[np.ndarray], spec: BallSpec, windows: list[float]
) -> tuple[list[np.ndarray], np.ndarray]:
    """Per window (seconds either side), per candidate: in how many other frames of
    that window a candidate sits at its spot (all candidates of all frames, in order),
    and the times of the candidates.

    Spots are cells of a grid as large as the spot radius (median ball size times
    ``static_radius``); a candidate's spot is its cell and the 8 around it. Counting is
    vectorized over all candidates: keys (cell, time) sorted once, then window counts
    by binary search.
    """
    counts = [len(c) for c in candidates]
    allc = np.concatenate([c for c in candidates if len(c)])
    t = np.repeat(np.asarray(times, np.float64), counts)
    cell = max(3.0, spec.static_radius * float(np.median(allc[:, SIZE])))
    cx = np.floor(allc[:, X] / cell).astype(np.int64)
    cy = np.floor(allc[:, Y] / cell).astype(np.int64)
    nx = int(cx.max()) + 3
    ms = np.round(t * 1000).astype(np.int64)
    widest = int(round(max(windows) * 1000))
    scale = int(ms.max()) + 2 * widest + 10
    keys = np.unique((cy + 1) * nx * scale + (cx + 1) * scale + ms)
    out = []
    for seconds in windows:
        window = int(round(seconds * 1000))
        hits = np.zeros(len(allc), np.int64)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                base = (cy + 1 + dy) * nx * scale + (cx + 1 + dx) * scale
                lo = np.searchsorted(keys, base + ms - window, "left")
                hi = np.searchsorted(keys, base + ms + window, "right")
                hits += hi - lo
        out.append(hits - 1)  # the candidate itself
    return out, ms


def static_candidates(
    times: np.ndarray, candidates: list[np.ndarray], spec: BallSpec
) -> list[np.ndarray]:
    """Per frame, which candidates sit at a static spot (bool arrays): a spot with
    candidates in at least ``static_share`` of the frames within ``static_window``."""
    counts = [len(c) for c in candidates]
    if sum(counts) == 0:
        return [np.zeros(0, bool) for _ in candidates]
    (hits,), ms = _spot_hits(times, candidates, spec, [spec.static_window])
    window = int(round(spec.static_window * 1000))
    frame_ms = np.round(np.asarray(times, np.float64) * 1000).astype(np.int64)
    frames_in = np.searchsorted(frame_ms, ms + window, "right") - np.searchsorted(
        frame_ms, ms - window, "left"
    )
    static = hits >= spec.static_share * np.maximum(frames_in - 1, 1)
    return np.split(static, np.cumsum(counts)[:-1])


def haunted_candidates(
    times: np.ndarray, candidates: list[np.ndarray], spec: BallSpec
) -> list[np.ndarray]:
    """Per frame, which candidates sit at a spot where candidates show up again and
    again: in at least ``air_hits`` frames within ``air_window`` seconds, not counting
    the ``air_skip`` seconds around the candidate itself (a slow ball's own frames).
    The ball passes a spot above the pitch area once; a lens flare or a bright spot on
    the fence beyond the pitch stays there, even if it is detected only now and then.
    """
    counts = [len(c) for c in candidates]
    if sum(counts) == 0 or spec.air_hits <= 0:
        return [np.zeros(n, bool) for n in counts]
    (wide, near), _ = _spot_hits(times, candidates, spec, [spec.air_window, spec.air_skip])
    return np.split(wide - near >= spec.air_hits, np.cumsum(counts)[:-1])


class FixedSpots(BaseModel):
    """The fixed spots of an analysis (``fixed_spots``), as the tracked file keeps them:
    in source pixels (of the reference picture, when the camera moved)."""

    #: Radius of a spot (pixels): a candidate this close to one is at it.
    radius: float
    #: Slices of the playing time counted, and the share a spot needs.
    slices: int
    share: float
    #: ``[x, y, share of slices]`` per spot found in the candidates.
    spots: list[tuple[float, float, float]] = []
    #: ``[x, y]`` per clicked cone (the field's marks, the calibration's points in m).
    points: list[tuple[float, float]] = []


def _cell(candidates: list[np.ndarray], spec: BallSpec) -> float:
    allc = np.concatenate([c for c in candidates if len(c)])
    return max(3.0, spec.static_radius * float(np.median(allc[:, SIZE])))


def fixed_spots(
    times: np.ndarray,
    candidates: list[np.ndarray],
    spec: BallSpec,
    points: list[tuple[float, float]] | None = None,
) -> tuple[list[np.ndarray], FixedSpots | None]:
    """Per frame, which candidates are at a fixed spot (bool arrays), and the spots
    (None: no test, as with ``fixed_share`` 0 or too short a playing time and no
    ``points``). ``times`` are the playing time's analyzed frames; a slice counts if it
    has one of them.

    Spots are cells of the same grid as static spots; a cell's slices are those with a
    candidate in it or in one of the 8 around it, counted once each (unique keys of
    cell and slice, vectorized)."""
    counts = [len(c) for c in candidates]
    none = [np.zeros(n, bool) for n in counts]
    if sum(counts) == 0:
        return none, None
    times = np.asarray(times, np.float64)
    slices = len(np.unique(np.floor(times / spec.fixed_slice)))
    test = spec.fixed_share > 0 and slices >= spec.fixed_min_slices
    if not test and not points:
        return none, None
    allc = np.concatenate([c for c in candidates if len(c)])
    cell = _cell(candidates, spec)
    radius = 1.5 * cell
    fixed = np.zeros(len(allc), bool)
    found: list[tuple[float, float, float]] = []
    if test:
        t = np.repeat(times, counts)
        cx = np.floor(allc[:, X] / cell).astype(np.int64)
        cy = np.floor(allc[:, Y] / cell).astype(np.int64)
        cx -= cx.min() - 1
        cy -= cy.min() - 1
        nx = int(cx.max()) + 2
        sl = np.floor(t / spec.fixed_slice).astype(np.int64)
        sl -= sl.min()
        ns = int(sl.max()) + 1
        own = cy * nx + cx
        keys = np.unique(
            np.concatenate(
                [(own + dy * nx + dx) * ns + sl for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
            )
        )
        cells, n = np.unique(keys // ns, return_counts=True)
        share = n[np.searchsorted(cells, own)] / slices
        fixed = share >= spec.fixed_share
        # One spot per group of fixed cells: the cell seen most, then none close by.
        hot = np.unique(own[fixed])
        hot_share = n[np.searchsorted(cells, hot)] / slices
        taken: list[tuple[int, int]] = []
        for k in np.argsort(-hot_share, kind="stable"):
            hy, hx = divmod(int(hot[k]), nx)
            if any(abs(hx - x) <= 2 and abs(hy - y) <= 2 for x, y in taken):
                continue
            taken.append((hx, hy))
            near = fixed & (np.abs(cx - hx) <= 1) & (np.abs(cy - hy) <= 1)
            found.append(
                (
                    round(float(allc[near, X].mean()), 1),
                    round(float(allc[near, Y].mean()), 1),
                    round(float(hot_share[k]), 3),
                )
            )
    marks = [(float(x), float(y)) for x, y in points or []]
    for x, y in marks:
        fixed |= np.hypot(allc[:, X] - x, allc[:, Y] - y) <= radius
    spots = FixedSpots(
        radius=round(radius, 1),
        slices=slices,
        share=spec.fixed_share if test else 0.0,
        spots=found,
        points=[(round(x, 1), round(y, 1)) for x, y in marks],
    )
    return np.split(fixed, np.cumsum(counts)[:-1]), spots


def in_area(candidates: np.ndarray, area, height: float) -> np.ndarray:
    """Which candidates land in ``area`` when moved down by 0 to ``height`` ball sizes."""
    steps = np.linspace(0.0, height, max(2, int(height) + 1))
    inside = np.zeros(len(candidates), bool)
    for step in steps:
        moved = np.stack([candidates[:, X], candidates[:, Y] + step * candidates[:, SIZE]], 1)
        inside |= area.contains(moved)
    return inside


def select_ball(
    times: np.ndarray,
    candidates: list[np.ndarray],
    spec: BallSpec | None = None,
    area=None,
    fixed: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Choose the ball. ``candidates[i]`` is a ``(k, 4)`` array (x, y, score, size) of
    the ball candidates of the frame at ``times[i]`` (seconds, increasing); ``area`` an
    optional ``openpitch.core.pitch.PitchArea``; ``fixed`` per frame, which candidates
    are at a fixed spot (default: ``fixed_spots`` of these candidates).

    Returns, per frame, the index of the chosen candidate (-1: none) and its segment
    number (-1: none; segments are numbered from 0 in time order).
    """
    spec = spec or BallSpec()
    times = np.asarray(times, np.float64)
    n = len(times)
    candidates = [np.asarray(c, np.float64).reshape(-1, 4) for c in candidates]
    static = static_candidates(times, candidates, spec)
    if fixed is None:
        fixed = fixed_spots(times, candidates, spec)[0]
    haunted = haunted_candidates(times, candidates, spec) if area is not None else None
    usable: list[np.ndarray] = []  # indices into the frame's candidates
    resting: list[np.ndarray] = []  # per usable candidate: at a static spot
    for i, c in enumerate(candidates):
        ok = ~fixed[i]
        if area is not None and len(c):
            ok &= in_area(c, area, spec.area_height)
            # In the air only where nothing else keeps showing up.
            ok &= ~haunted[i] | in_area(c, area, 0.0)  # type: ignore[index]
        usable.append(np.flatnonzero(ok))
        resting.append(static[i][ok])

    step = float(np.median(np.diff(times))) if n > 1 else 0.0
    max_gap = max(spec.max_gap, spec.max_gap_frames * step)
    best: list[np.ndarray] = []
    back: list[list[tuple[int, int] | None]] = []
    ever, ever_at = 0.0, None  # best total of a path ending before this frame
    recent: list[int] = []  # frames within max_gap that have usable candidates
    for i in range(n):
        idx = usable[i]
        pts = candidates[i][idx]
        score = np.full(len(idx), -np.inf)
        links: list[tuple[int, int] | None] = [ever_at] * len(idx)
        rest = resting[i]
        if len(idx):
            emit = np.where(rest, 0.0, pts[:, CONF] - spec.min_conf)
            bonus = np.where(rest, spec.rest_link, spec.link)[:, None]
            # A path never starts at a static spot.
            score = np.where(rest, -np.inf, ever - spec.restart + emit)
            recent = [u for u in recent if times[i] - times[u] <= max_gap + 1e-9]
            for u in recent:
                prev = candidates[u][usable[u]]
                dt = times[i] - times[u]
                dx = pts[:, None, X] - prev[None, :, X]
                dist = np.hypot(dx, pts[:, None, Y] - prev[None, :, Y])
                size = np.maximum(pts[:, None, SIZE], prev[None, :, SIZE])
                reach = dist <= spec.max_speed * size * dt
                # Into a static spot only from close by: the ball came to rest there.
                reach &= ~rest[:, None] | (dist <= spec.rest_reach * size)
                value = best[u][None, :] + bonus - spec.gap_cost * max(0.0, dt - step)
                value = np.where(reach, value, -np.inf)
                j = np.argmax(value, axis=1)
                v = value[np.arange(len(idx)), j] + emit
                better = v > score
                score = np.where(better, v, score)
                for k in np.flatnonzero(better):
                    links[k] = (u, int(j[k]))
        best.append(score)
        back.append(links)
        if len(idx):
            recent.append(i)
            k = int(np.argmax(score))
            # ``ever`` is used from the next frame on: a restart never links within a frame.
            if score[k] > ever:
                ever, ever_at = float(score[k]), (i, k)

    chosen = np.full(n, -1, np.int64)
    node = ever_at
    while node is not None:
        i, k = node
        chosen[i] = usable[i][k]
        node = back[i][k]

    # Segments: chosen frames joined by gaps of at most max_gap; short ones dropped.
    segment = np.full(n, -1, np.int64)
    frames = np.flatnonzero(chosen >= 0)
    groups: list[list[int]] = []
    for i in frames:
        if groups and times[i] - times[groups[-1][-1]] <= max_gap + 1e-9:
            groups[-1].append(int(i))
        else:
            groups.append([int(i)])
    number = 0
    for group in groups:
        if len(group) < spec.min_detections:
            chosen[group] = -1
            continue
        segment[group] = number
        number += 1
    return chosen, segment


def gaps(
    times: np.ndarray,
    segment: np.ndarray,
    max_gap: float,
    period: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """The gaps to fill: pairs ``(a, b)`` of frame indices, consecutive chosen frames
    (``segment >= 0``) of the same segment and ``period`` (per frame, e.g. the playing
    time span it is in) with frames between them, where the ball was missed for at most
    ``max_gap`` seconds: from ``times[a]`` to ``times[b]`` less one frame interval (the
    median one), so ``max_gap`` 0.5 at 30 analyzed frames per second fills up to 15
    missed frames. ``max_gap`` 0 fills nothing."""
    times = np.asarray(times, np.float64)
    if max_gap <= 0 or len(times) < 2:
        return []
    step = float(np.median(np.diff(times)))
    chosen = np.flatnonzero(np.asarray(segment) >= 0)
    out = []
    for a, b in zip(chosen[:-1], chosen[1:], strict=True):
        if b - a < 2 or segment[a] != segment[b]:
            continue
        if period is not None and period[a] != period[b]:
            continue
        if times[b] - times[a] - step <= max_gap + 1e-9:
            out.append((int(a), int(b)))
    return out


def gap_plan(
    times: np.ndarray,
    candidates: list[np.ndarray],
    fixed: list[np.ndarray] | None,
    chosen: np.ndarray,
    segment: np.ndarray,
    a: int,
    b: int,
    spec: BallSpec,
) -> list[tuple[int, int | None]]:
    """How to fill the gap between the chosen candidates of frames ``a`` and ``b``:
    ``(f, k)`` takes candidate ``k`` of frame ``f`` as the ball, ``(f, None)`` the
    position on the line (``fill``); frames left out stay without a ball."""
    ea, eb = candidates[a][int(chosen[a])], candidates[b][int(chosen[b])]
    size = max((ea[SIZE] + eb[SIZE]) / 2, 1.0)
    steady = _steady(times, candidates, chosen, segment, a, b, spec.fill_still * size)
    plan: list[tuple[int, int | None]] = []
    for f in range(a + 1, b):
        at = fill(times[f], times[a], times[b], ea[:2], eb[:2])
        rows = candidates[f]
        k = None
        if len(rows):
            far = np.hypot(rows[:, X] - at[0], rows[:, Y] - at[1]) / size
            if fixed is not None and len(fixed[f]):
                far = np.where(fixed[f], np.inf, far)
            near = np.flatnonzero(far <= spec.fill_snap)
            if len(near):
                k = int(near[np.argmin(far[near])])
        if k is not None or steady:
            plan.append((f, k))
    return plan


def _steady(
    times: np.ndarray,
    candidates: list[np.ndarray],
    chosen: np.ndarray,
    segment: np.ndarray,
    a: int,
    b: int,
    reach: float,
) -> bool:
    """Whether the ball crossed the gap from ``a`` to ``b`` as it moved before and after
    it: the velocity of the path into ``a`` (and out of ``b``) carries it to within
    ``reach`` pixels of the other end. A ball at rest passes; a kick in the gap does
    not. With no path on either side, only a ball at rest (ends within ``reach``) does."""

    def at(f: int) -> np.ndarray:
        return candidates[f][int(chosen[f])][:2]

    def neighbour(f: int, step: int) -> int | None:
        g = f + step
        while 0 <= g < len(chosen) and segment[g] == segment[f]:
            if chosen[g] >= 0:
                return g
            g += step
        return None

    pa, pb = at(a), at(b)
    checks = []
    for end, other, step in ((a, b, -1), (b, a, 1)):
        n = neighbour(end, step)
        if n is None or times[end] == times[n]:
            continue
        v = (at(end) - at(n)) / (times[end] - times[n])
        guess = at(end) + v * (times[other] - times[end])
        checks.append(float(np.hypot(*(guess - at(other)))) <= reach)
    if not checks:
        return float(np.hypot(*(pa - pb))) <= reach
    return all(checks)


def fill(t: float, ta: float, tb: float, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Linear interpolation at time ``t`` between ``a`` at ``ta`` and ``b`` at ``tb``
    (arrays of the same shape: a center, a box size)."""
    w = 0.0 if tb <= ta else (t - ta) / (tb - ta)
    return (1 - w) * np.asarray(a, np.float64) + w * np.asarray(b, np.float64)
