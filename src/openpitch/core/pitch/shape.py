# SPDX-License-Identifier: GPL-3.0-or-later
"""The team shape over a time range (docs/decisions/0023; docs/design/pipeline.md,
"Team shape").

Needs no player identity: at each instant, a team's players are the smoothed track
segments (``openpitch.core.pitch.smooth``) assigned to the team then. The segments are
sampled on an even time grid, so every instant weighs the same whatever the frame rate,
the stride or the gaps. Per team: a heatmap, the centroid, the width and depth of the
shape, and the share of time in each third. Goalkeepers are classes of their own: they
get a heatmap and thirds, but are not part of the shape.
"""

from __future__ import annotations

import csv
import io
import os
import struct
import zlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

from openpitch.core.pitch.model import PitchDims, lines, outside_distance
from openpitch.core.pitch.smooth import SmoothTrack

#: Classes in the analysis: team, role (keys as in ``openpitch.core.teams.assign``).
CLASSES: dict[str, tuple[int, str]] = {
    "0": (0, "player"),
    "1": (1, "player"),
    "0g": (0, "goalkeeper"),
    "1g": (1, "goalkeeper"),
}
THIRDS = ("left", "middle", "right")

#: A time range in seconds (pts times the time base), end exclusive.
Range = tuple[float, float]


@dataclass(frozen=True)
class ShapeSpec:
    #: Time grid (seconds) and heatmap cells (meters).
    step: float = 0.2
    cell: float = 1.0
    #: Positions further than this outside the pitch (meters) are left out.
    margin: float = 3.0
    #: An instant with fewer players of a team has no shape.
    min_players: int = 4
    #: From this many players on, width and depth leave out the outermost one at each
    #: side (one wrongly assigned person cannot set them).
    trim_from: int = 8
    #: A hull smaller than this (m^2) counts as bunched up (the share of time is in the
    #: summary). 300 m^2 is a circle about 20 m across.
    small_hull: float = 300.0


@dataclass
class ClassShape:
    """One class (a team's players, or its goalkeeper) over the range."""

    key: str
    team: int
    role: str
    #: Instants with at least one of the class, and person-seconds in all.
    instants: int = 0
    seconds: float = 0.0
    #: Person-seconds per cell, ``(ny, nx)``, row 0 at the near touchline (y = -w/2).
    heat: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)), repr=False)
    #: Mean position over its samples (meters), NaN if none.
    mean: tuple[float, float] = (float("nan"), float("nan"))
    #: Share of its time in the left, middle and right thirds (as seen from the camera).
    thirds: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class TeamSeries:
    """A team's shape at each instant of the grid (NaN where it has none)."""

    team: int
    players: np.ndarray
    centroid: np.ndarray  # (M, 2)
    width: np.ndarray  # across, y
    depth: np.ndarray  # along, x
    #: Area of the convex hull of the players (m^2), and their mean distance from their
    #: centroid (m), without the one furthest from it from ``trim_from`` players on.
    hull: np.ndarray = field(default_factory=lambda: np.zeros(0))
    spread: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def summary(self, small_hull: float = 300.0) -> dict[str, float]:
        """Means over the instants with a shape; ``small``: the share of them with a
        hull under ``small_hull`` m^2."""
        ok = ~np.isnan(self.width)
        if not ok.any():
            nan = float("nan")
            return {"instants": 0, "centroid_x": nan, "centroid_y": nan, "width": nan,
                    "depth": nan, "hull": nan, "spread": nan, "small": nan}  # fmt: skip
        hull = self.hull[ok] if len(self.hull) else np.full(int(ok.sum()), np.nan)
        spread = self.spread[ok] if len(self.spread) else np.full(int(ok.sum()), np.nan)
        return {
            "instants": int(ok.sum()),
            "centroid_x": float(self.centroid[ok, 0].mean()),
            "centroid_y": float(self.centroid[ok, 1].mean()),
            "width": float(self.width[ok].mean()),
            "depth": float(self.depth[ok].mean()),
            "hull": float(np.nanmean(hull)) if np.isfinite(hull).any() else float("nan"),
            "spread": float(np.nanmean(spread)) if np.isfinite(spread).any() else float("nan"),
            "small": float(np.mean(hull < small_hull)) if np.isfinite(hull).any() else float("nan"),
        }


@dataclass
class ShapeResult:
    dims: PitchDims
    spec: ShapeSpec
    ranges: list[Range]
    #: The grid's instants (seconds).
    times: np.ndarray
    classes: dict[str, ClassShape]
    series: dict[int, TeamSeries]
    #: The side each team defends ("left", "right"), from its goalkeeper; None: unknown.
    defends: dict[int, str | None]

    @property
    def edges(self) -> tuple[np.ndarray, np.ndarray]:
        """Heatmap cell edges along x and y (meters)."""
        return _edges(self.dims, self.spec.cell)


def _edges(dims: PitchDims, cell: float) -> tuple[np.ndarray, np.ndarray]:
    hl, hw = dims.half
    nx = max(1, int(np.ceil(2 * hl / cell)))
    ny = max(1, int(np.ceil(2 * hw / cell)))
    return np.linspace(-hl, hl, nx + 1), np.linspace(-hw, hw, ny + 1)


def grid(ranges: list[Range], step: float) -> np.ndarray:
    """Instants every ``step`` seconds in each range (from its start, end excluded)."""
    parts = [np.arange(a, b, step) for a, b in sorted(ranges) if b > a]
    return np.concatenate(parts) if parts else np.zeros(0)


def _samples(tracks: Iterable[SmoothTrack], times: np.ndarray, key: str):
    """Instant indices and positions of the segments of class ``key`` at ``times``."""
    team, role = CLASSES[key]
    idx, pos = [], []
    for track in tracks:
        if track.team != team or track.role != role or track.cls == "ball":
            continue
        a = np.searchsorted(times, track.start, "left")
        b = np.searchsorted(times, track.end, "right")
        if b <= a:
            continue
        idx.append(np.arange(a, b))
        pos.append(track.at(times[a:b]))
    if not idx:
        return np.zeros(0, int), np.zeros((0, 2))
    return np.concatenate(idx), np.concatenate(pos)


def _extent(idx: np.ndarray, v: np.ndarray, m: int, spec: ShapeSpec) -> np.ndarray:
    """Per instant, the range of ``v`` among its samples, without the outermost one at
    each side from ``spec.trim_from`` samples on; NaN under ``spec.min_players``."""
    out = np.full(m, np.nan)
    if len(idx) == 0:
        return out
    order = np.lexsort((v, idx))
    i, s = idx[order], v[order]
    starts = np.flatnonzero(np.r_[True, i[1:] != i[:-1]])
    ends = np.r_[starts[1:], len(i)]
    count = ends - starts
    trim = (count >= spec.trim_from).astype(int)
    ok = count >= spec.min_players
    lo = s[starts + trim]
    hi = s[ends - 1 - trim]
    out[i[starts[ok]]] = (hi - lo)[ok]
    return out


def hull_area(points: np.ndarray) -> float:
    """Area of the convex hull of ``points`` ``(N, 2)`` (Andrew's monotone chain); 0 for
    fewer than 3 points or points on a line."""
    pts = np.unique(np.asarray(points, np.float64), axis=0)
    if len(pts) < 3:
        return 0.0

    def cross(o, a, b) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list = []
    upper: list = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = np.array(lower[:-1] + upper[:-1])
    x, y = hull[:, 0], hull[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def _hull_and_spread(
    idx: np.ndarray, pos: np.ndarray, m: int, spec: ShapeSpec
) -> tuple[np.ndarray, np.ndarray]:
    """Per instant, the hull area and the mean distance from the centroid of its
    samples, without the one furthest from the centroid from ``spec.trim_from`` samples
    on; NaN under ``spec.min_players``."""
    hull = np.full(m, np.nan)
    spread = np.full(m, np.nan)
    if len(idx) == 0:
        return hull, spread
    order = np.argsort(idx, kind="stable")
    i, p = idx[order], pos[order]
    starts = np.flatnonzero(np.r_[True, i[1:] != i[:-1]])
    ends = np.r_[starts[1:], len(i)]
    for a, b in zip(starts, ends, strict=True):
        if b - a < spec.min_players:
            continue
        group = p[a:b]
        d = np.linalg.norm(group - group.mean(axis=0), axis=1)
        if len(group) >= spec.trim_from:
            keep = np.ones(len(group), bool)
            keep[int(np.argmax(d))] = False
            group = group[keep]
            d = np.linalg.norm(group - group.mean(axis=0), axis=1)
        hull[i[a]] = hull_area(group)
        spread[i[a]] = float(d.mean())
    return hull, spread


def team_shape(
    tracks: list[SmoothTrack],
    dims: PitchDims,
    ranges: list[Range],
    spec: ShapeSpec | None = None,
) -> ShapeResult:
    """The team shape of smoothed segments over ``ranges`` (seconds)."""
    spec = spec or ShapeSpec()
    times = grid(ranges, spec.step)
    m = len(times)
    xe, ye = _edges(dims, spec.cell)
    hl, hw = dims.half
    classes: dict[str, ClassShape] = {}
    series: dict[int, TeamSeries] = {}
    for key, (team, role) in CLASSES.items():
        idx, pos = _samples(tracks, times, key)
        keep = ~np.isnan(pos).any(axis=1)
        keep[keep] = outside_distance(dims, pos[keep]) <= spec.margin
        idx, pos = idx[keep], pos[keep]
        shape = ClassShape(key, team, role)
        x = np.clip(pos[:, 0], -hl, hl)
        y = np.clip(pos[:, 1], -hw, hw)
        heat, _, _ = np.histogram2d(y, x, bins=(ye, xe))
        shape.heat = heat * spec.step
        if len(idx):
            shape.instants = len(np.unique(idx))
            shape.seconds = len(idx) * spec.step
            shape.mean = (float(pos[:, 0].mean()), float(pos[:, 1].mean()))
            third = np.digitize(pos[:, 0], [-hl / 3, hl / 3])
            share = np.bincount(third, minlength=3) / len(idx)
            shape.thirds = (float(share[0]), float(share[1]), float(share[2]))
        classes[key] = shape
        if role == "player":
            count = np.bincount(idx, minlength=m)
            centroid = np.full((m, 2), np.nan)
            if len(idx):
                with np.errstate(invalid="ignore", divide="ignore"):
                    for axis in (0, 1):
                        centroid[:, axis] = np.bincount(idx, pos[:, axis], m) / count
            centroid[count < spec.min_players] = np.nan
            hull, spread = _hull_and_spread(idx, pos, m, spec)
            series[team] = TeamSeries(
                team,
                count,
                centroid,
                _extent(idx, pos[:, 1], m, spec),
                _extent(idx, pos[:, 0], m, spec),
                hull,
                spread,
            )
    defends: dict[int, str | None] = {}
    for team in (0, 1):
        g = classes[f"{team}g"]
        defends[team] = None if g.instants == 0 else ("left" if g.mean[0] < 0 else "right")
    return ShapeResult(dims, spec, sorted(ranges), times, classes, series, defends)


# -- time ranges ---------------------------------------------------------------------------


def _annotations_for_analysis(analysis: str | os.PathLike[str]):
    from openpitch.core.schema.analysis import read_header, video_candidates
    from openpitch.core.schema.annotations import Annotations, find_annotations

    header = read_header(analysis)
    if header is None:
        raise ValueError(f"{analysis}: not an analysis file")
    content_hash = header.video.content_hash
    for video in [*video_candidates(analysis, header), None]:
        path = find_annotations(content_hash, video)
        if path is not None:
            annotations = Annotations.load(path)
            if annotations.header.video.content_hash == content_hash:
                return annotations
    return None


def ranges_for_analysis(
    analysis: str | os.PathLike[str],
    *,
    period: int | None = None,
    clip: str | None = None,
    start: float | None = None,
    end: float | None = None,
) -> tuple[list[Range], str]:
    """The time ranges (seconds, pts times the time base) to analyze, and what they
    are: period ``period`` (1, 2, ... in time order) or the clip named ``clip`` from the
    video's annotations; else all periods, if any are marked; else the whole analysis.
    ``start`` and ``end`` (seconds) cut the result. Raises ``ValueError`` if a period
    or clip is not found, or nothing is left."""
    from openpitch.core.schema.analysis import read_header
    from openpitch.core.schema.annotations import clips, find_clip, periods

    header = read_header(analysis)
    if header is None:
        raise ValueError(f"{analysis}: not an analysis file")
    tb = float(Fraction(header.video.time_base))
    annotations = _annotations_for_analysis(analysis)
    spans = periods(annotations) if annotations is not None else []
    if clip is not None:
        events = clips(annotations) if annotations is not None else []
        event = find_clip(events, clip)
        if event is None:
            raise ValueError(f"no clip {clip!r} in the video's annotations")
        ranges = [(event.pts_start * tb, event.pts_end * tb)]
        what = f"clip {event.title or clip}"
    elif period is not None:
        if not 1 <= period <= len(spans):
            raise ValueError(f"no period {period}: the video has {len(spans)} marked")
        a, b = spans[period - 1]
        ranges = [(a * tb, b * tb)]
        what = f"period {period}"
    elif spans:
        ranges = [(a * tb, b * tb) for a, b in spans]
        what = "1 period" if len(spans) == 1 else f"{len(spans)} periods"
    else:
        ranges = [(-np.inf, np.inf)]
        what = "the whole analysis"
    if start is not None or end is not None:
        lo = -np.inf if start is None else start
        hi = np.inf if end is None else end
        ranges = [(max(a, lo), min(b, hi)) for a, b in ranges]
        ranges = [(a, b) for a, b in ranges if b > a]
        a = "the start" if start is None else _clock(start)
        b = "the end" if end is None else _clock(end)
        what += f", {a} to {b}"
    if not ranges:
        raise ValueError("the time range is empty")
    return ranges, what


def _clock(seconds: float) -> str:
    """``M:SS.s`` (or ``H:MM:SS.s``), as Studio's timeline shows times."""
    whole, tenths = divmod(round(seconds * 10), 10)
    hours, rest = divmod(int(whole), 3600)
    minutes, secs = divmod(rest, 60)
    clock = f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"
    return f"{clock}.{tenths}"


def bound_ranges(ranges: list[Range], tracks: list[SmoothTrack]) -> list[Range]:
    """``ranges`` with open ends set to the first and last time of ``tracks``."""
    if not tracks:
        return [(a, b) for a, b in ranges if np.isfinite(a) and np.isfinite(b)]
    first = min(t.start for t in tracks)
    last = max(t.end for t in tracks)
    out = [(max(a, first), min(b, last + 1e-9)) for a, b in ranges]
    return [(a, b) for a, b in out if b > a]


# -- the whole analysis ----------------------------------------------------------------------


def shape_for_analysis(
    analysis: str | os.PathLike[str],
    *,
    period: int | None = None,
    clip: str | None = None,
    start: float | None = None,
    end: float | None = None,
    spec: ShapeSpec | None = None,
    smooth_spec=None,
    motion: bool = True,
    teams=None,
    progress=None,
) -> tuple[ShapeResult, str]:
    """The team shape of a tracked analysis over a time range (``ranges_for_analysis``),
    from its video's calibration and team assignment (by default from the colour
    samples; ``teams``: an ``openpitch.core.teams.assign.TeamAssignment``). Returns it
    and what the range is. Raises ``CalibrationError`` without a calibration and
    ``ValueError`` without colour samples or a time range."""
    from openpitch.core.pitch.project import positions, projector_for_analysis
    from openpitch.core.pitch.smooth import smooth_positions
    from openpitch.core.schema.analysis import read_header

    spec = spec or ShapeSpec()
    header = read_header(analysis)
    if header is None:
        raise ValueError(f"{analysis}: not an analysis file")
    tb = Fraction(header.video.time_base)
    ranges, what = ranges_for_analysis(analysis, period=period, clip=clip, start=start, end=end)
    projector = projector_for_analysis(analysis, margin=spec.margin, motion=motion)
    if teams is None:
        from openpitch.core.teams.assign import teams_for_analysis
        from openpitch.core.teams.sample import find_colors

        if find_colors(analysis) is None:
            raise ValueError("no team assignment: openpitch teams sample ANALYSIS first")
        teams = teams_for_analysis(analysis)
    lo = min(a for a, _ in ranges)
    hi = max(b for _, b in ranges)
    # A second either side, so the smoother has its run-up at the range's ends.
    window = (
        int((lo - 1.0) / tb) if np.isfinite(lo) else -(2**62),
        int((hi + 1.0) / tb) + 1 if np.isfinite(hi) else 2**62,
    )
    rows = (
        p
        for p in positions(
            analysis, projector, progress, teams=teams, jacobian=True, pts_range=window
        )
        if p.cls != "ball"
    )
    tracks = smooth_positions(rows, tb, smooth_spec)
    ranges = bound_ranges(ranges, tracks)
    return team_shape(tracks, projector.dims, ranges, spec), what


def tracks_by_class(smoothed, teams, frame_times: np.ndarray) -> list[SmoothTrack]:
    """The smoothed tracks of a whole analysis (``openpitch.core.pitch.smooth.
    SmoothedTracks``) cut where their class changes in the team assignment ``teams``
    (``openpitch.core.teams.assign.TeamAssignment``), as ``team_shape`` takes them.
    ``frame_times``: the time (seconds) of each frame of the video, increasing.

    Unlike ``shape_for_analysis``, the smoothing ran before the cut: a track whose
    identity switched is smoothed across the switch, over a fraction of a second. In
    return, new marks only need this cut again, not the smoothing."""
    frame_times = np.asarray(frame_times, np.float64)
    out: list[SmoothTrack] = []
    for track_id, parts in smoothed.segments.items():
        track = teams.tracks.get(track_id)
        if track is None:
            continue
        for t, xy in parts:
            frames = np.searchsorted(frame_times, t + 1e-6, "right") - 1
            for segment in track.segments:
                if segment.role is None:
                    continue
                inside = (frames >= segment.start) & (frames <= segment.end)
                if not inside.any():
                    continue
                p = xy[inside]
                out.append(
                    SmoothTrack(
                        track_id,
                        "person",
                        segment.team,
                        segment.role,
                        t[inside],
                        p,
                        p,
                        np.zeros_like(p),
                        np.ones(len(p), bool),
                    )  # fmt: skip
                )
    return out


def shape_of_tracks(
    tracks: list[SmoothTrack], dims: PitchDims, ranges: list[Range], spec: ShapeSpec | None = None
) -> ShapeResult:
    """``team_shape`` over ``ranges`` (seconds; open ends stop at the tracks' ends)."""
    return team_shape(tracks, dims, bound_ranges(ranges, tracks), spec)


# -- output ----------------------------------------------------------------------------------

SUMMARY_FIELDS = [
    "class",
    "team",
    "role",
    "person_seconds",
    "instants",
    "mean_x",
    "mean_y",
    "shape_instants",
    "centroid_x",
    "centroid_y",
    "width",
    "depth",
    "hull",
    "spread",
    "small_hull",
    "left",
    "middle",
    "right",
    "defends",
    "defensive",
    "attacking",
]


def _f(v: float, digits: int = 2) -> str:
    return "" if v is None or not np.isfinite(v) else f"{v:.{digits}f}"


def write_summary(result: ShapeResult, out: io.TextIOBase) -> None:
    """One row per class: time, mean position, the shape (players), the thirds, and the
    side the team defends (from its goalkeeper) with its own and the far third."""
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(SUMMARY_FIELDS)
    for key, c in result.classes.items():
        s = result.series[c.team].summary(result.spec.small_hull) if c.role == "player" else None
        defends = result.defends.get(c.team)
        own = far = None
        if defends is not None and c.instants:
            own, far = (c.thirds[0], c.thirds[2])[:: 1 if defends == "left" else -1]
        writer.writerow(
            [
                key,
                c.team,
                c.role,
                _f(c.seconds, 1),
                c.instants,
                _f(c.mean[0]),
                _f(c.mean[1]),
                "" if s is None else s["instants"],
                "" if s is None else _f(s["centroid_x"]),
                "" if s is None else _f(s["centroid_y"]),
                "" if s is None else _f(s["width"]),
                "" if s is None else _f(s["depth"]),
                "" if s is None else _f(s["hull"], 1),
                "" if s is None else _f(s["spread"]),
                "" if s is None else _f(s["small"], 3),
                *(_f(v, 3) if c.instants else "" for v in c.thirds),
                defends or "",
                "" if own is None else _f(own, 3),
                "" if far is None else _f(far, 3),
            ]
        )


def write_series(result: ShapeResult, out: io.TextIOBase) -> int:
    """Per instant and team: players, centroid, width, depth, hull area and spread
    (empty: no shape)."""
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        ["time", "team", "players", "centroid_x", "centroid_y", "width", "depth", "hull",
         "spread"]
    )  # fmt: skip
    n = 0
    for i, t in enumerate(result.times):
        for team, s in result.series.items():
            writer.writerow(
                [
                    f"{t:.3f}",
                    team,
                    int(s.players[i]),
                    _f(s.centroid[i, 0]),
                    _f(s.centroid[i, 1]),
                    _f(s.width[i]),
                    _f(s.depth[i]),
                    _f(s.hull[i], 1),
                    _f(s.spread[i]),
                ]
            )
            n += 1
    return n


def write_heat(result: ShapeResult, out: io.TextIOBase) -> int:
    """Cells with time in them: class, the cell's centre (meters), person-seconds."""
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["class", "x", "y", "seconds"])
    xe, ye = result.edges
    xc, yc = (xe[1:] + xe[:-1]) / 2, (ye[1:] + ye[:-1]) / 2
    n = 0
    for key, c in result.classes.items():
        for j, i in zip(*np.nonzero(c.heat), strict=True):
            writer.writerow([key, f"{xc[i]:.2f}", f"{yc[j]:.2f}", f"{c.heat[j, i]:.2f}"])
            n += 1
    return n


#: Sequential ramp, light to dark, for the heatmap PNG; empty cells stay white.
#: Percentile of the visited cells at which the colour scale tops out.
HEAT_TOP_PERCENTILE = 99.0
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
LINE = (140, 140, 140)


def _rgb(hex_: str) -> tuple[int, int, int]:
    return int(hex_[1:3], 16), int(hex_[3:5], 16), int(hex_[5:7], 16)


def heat_image(
    heat: np.ndarray, dims: PitchDims, cell: float, scale: int = 8, border: float = 2.0
) -> np.ndarray:
    """An RGB picture ``(H, W, 3)`` of a heatmap on the pitch: far touchline at the top,
    ``scale`` pixels per meter, ``border`` meters around the lines."""
    hl, hw = dims.half
    width = int(round((2 * hl + 2 * border) * scale))
    height = int(round((2 * hw + 2 * border) * scale))
    image = np.full((height, width, 3), 255, np.uint8)
    # Pixel centres to pitch meters, then to cells.
    px = (np.arange(width) + 0.5) / scale - border - hl
    py = hw + border - (np.arange(height) + 0.5) / scale
    ix = np.floor((px + hl) / cell).astype(int)
    iy = np.floor((py + hw) / cell).astype(int)
    ny, nx = heat.shape
    inside_x = (ix >= 0) & (ix < nx) & (px >= -hl) & (px <= hl)
    inside_y = (iy >= 0) & (iy < ny) & (py >= -hw) & (py <= hw)
    # The top of the scale: a high percentile of the cells visited, not the maximum, so a
    # few cells where people stand still (a bench at the touchline) do not wash out the
    # rest of the pitch. Cells above it get the darkest colour.
    visited = heat[heat > 0]
    top = float(np.percentile(visited, HEAT_TOP_PERCENTILE)) if visited.size else 0.0
    if top > 0:
        ramp = np.array([_rgb(c) for c in RAMP], np.float64)
        values = heat[np.clip(iy, 0, ny - 1)][:, np.clip(ix, 0, nx - 1)] / top
        pos = np.minimum(values, 1.0) * (len(RAMP) - 1)
        lo = np.floor(pos).astype(int).clip(0, len(RAMP) - 2)
        frac = (pos - lo)[..., None]
        colour = ramp[lo] * (1 - frac) + ramp[lo + 1] * frac
        show = (values > 0) & inside_y[:, None] & inside_x[None, :]
        image[show] = colour[show].round().astype(np.uint8)
    for line in lines(dims):
        from openpitch.core.pitch.model import densify

        p = densify(line, 0.5 / scale)
        u = np.floor((p[:, 0] + hl + border) * scale).astype(int)
        v = np.floor((hw + border - p[:, 1]) * scale).astype(int)
        ok = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        image[v[ok], u[ok]] = LINE
    return image


def write_png(image: np.ndarray, path: str | os.PathLike[str]) -> Path:
    """An RGB picture ``(H, W, 3)`` as a PNG file (zlib only, no image library)."""
    image = np.ascontiguousarray(image, np.uint8)
    height, width = image.shape[:2]
    raw = np.zeros((height, width * 3 + 1), np.uint8)
    raw[:, 1:] = image.reshape(height, -1)

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
    data += chunk(b"IDAT", zlib.compress(raw.tobytes(), 6)) + chunk(b"IEND", b"")
    path = Path(path)
    path.write_bytes(data)
    return path
