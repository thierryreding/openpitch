# SPDX-License-Identifier: GPL-3.0-or-later
"""How two analyses of one video differ (docs/design/pipeline.md, "Comparing two
analyses").

Two runs of the pipeline on the same video (another detector, tiles, stride, with or
without the camera motion) are compared frame by frame over the frames both analyzed:
people per frame, overall and standing on the pitch area (foot point inside) when the
video has one, small people (under ``SMALL_PX`` tall) on it, ball candidates, and of
tracked analyses the chosen ball (ball detections with a track id). Where the chosen
balls disagree, the frames are grouped into clusters by place and time, with the time
to look at in Studio, whether the spot stayed still (a leaf or a light taken for a
resting ball) and whether the other run had a candidate there (its selection differed,
not its detection).

Analysis files of a half are about 300 MB, so frames are read with the standard JSON
parser into arrays rather than validated record by record; the header is validated.
"""

from __future__ import annotations

import json
import os
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel

#: People shorter than this (source pixels) count as small (far players).
SMALL_PX = 80.0
#: Chosen balls within this (source pixels) are in the same place.
SAME_PX = 10.0
#: Disagreement frames join a cluster within this time (s) and distance (px) of its
#: last frame.
CLUSTER_GAP = 2.0
CLUSTER_PX = 60.0
#: A cluster whose frames stay within this of its median spot (px, 90% of them) is still.
STILL_PX = 10.0
#: Clusters reported per kind, largest first.
MAX_CLUSTERS = 10


class CompareError(ValueError):
    pass


class _Frames:
    """The per-frame facts of one analysis file the comparison needs, as arrays."""

    def __init__(self) -> None:
        self.frames: list[int] = []
        self.pts: list[int] = []
        self.people: list[int] = []
        #: People boxes: frame row, foot x, foot y, height.
        self.person_rows: list[tuple[int, float, float, float]] = []
        self.candidates: list[int] = []
        #: Ball candidate centres: frame row, x, y.
        self.ball_rows: list[tuple[int, float, float]] = []
        #: Chosen ball centre per frame (NaN: none).
        self.chosen: list[tuple[float, float]] = []


def _read(path: Path):
    from openpitch.core.schema.analysis import AnalysisError, read_header

    header = read_header(path)
    if header is None:
        raise CompareError(f"{path}: not an analysis file")
    data = _Frames()
    nan = (float("nan"), float("nan"))
    with path.open("rb") as f:
        f.readline()
        for number, line in enumerate(f, 2):
            if not line.endswith(b"\n"):
                break  # a torn last line from an interrupted run
            if not line.startswith(b'{"type":"frame"'):
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                raise AnalysisError(f"{path}:{number}: {e}") from e
            row = len(data.frames)
            data.frames.append(r["frame"])
            data.pts.append(r["pts"])
            people = candidates = 0
            chosen = nan
            for d in r.get("detections", ()):
                x1, y1, x2, y2 = d["bbox"]
                if d["cls"] == "ball":
                    c = ((x1 + x2) / 2, (y1 + y2) / 2)
                    if not d.get("interpolated"):  # a filled-in ball is no candidate
                        candidates += 1
                        data.ball_rows.append((row, *c))
                    if d.get("track_id") is not None:
                        chosen = c
                else:
                    people += 1
                    fx, fy = d.get("foot") or ((x1 + x2) / 2, y2)
                    data.person_rows.append((row, fx, fy, y2 - y1))
            data.people.append(people)
            data.candidates.append(candidates)
            data.chosen.append(chosen)
    return header, data


def _area(path: Path, header) -> list[tuple[float, float]] | None:
    from openpitch.core.schema.analysis import video_candidates
    from openpitch.core.schema.annotations import find_annotations, pitch_area

    content_hash = header.video.content_hash
    for video in video_candidates(path, header):
        if find_annotations(content_hash, video) is not None:
            return pitch_area(content_hash, video)
    return pitch_area(content_hash)


# -- results --------------------------------------------------------------------------


class PerFrame(BaseModel):
    """Means per common frame (None: not available, e.g. no pitch area)."""

    people: float
    people_on_area: float | None = None
    small_on_area: float | None = None
    candidates: float


class Cluster(BaseModel):
    frames: int
    #: Stream seconds (pts) of the first and last frame.
    start: float
    end: float
    #: Median spot (source pixels) and whether it stayed there.
    x: float
    y: float
    still: bool
    #: Frames where the other run had a ball candidate at this run's chosen ball.
    other_had_candidate: int
    first_frame: int


class BallComparison(BaseModel):
    #: Whether each run chose a ball (tracked analyses do).
    a_tracked: bool
    b_tracked: bool
    a_chosen: int
    b_chosen: int
    #: Frames where both chose a ball: in the same place or not.
    both: int = 0
    same: int = 0
    different: int = 0
    a_only: int = 0
    b_only: int = 0
    #: Of the frames where A chose a ball and B did not choose the same (every frame
    #: with a chosen ball when B is not tracked): B had a candidate at A's chosen
    #: ball; and the other way round.
    a_spot_b_candidate: int = 0
    b_spot_a_candidate: int = 0
    #: Disagreements by place and time: A's chosen ball where B chose none or another
    #: one, and B's where A did.
    a_clusters: list[Cluster] = []
    b_clusters: list[Cluster] = []
    a_cluster_count: int = 0
    b_cluster_count: int = 0


class Comparison(BaseModel):
    a: str
    b: str
    content_hash: str
    frames_a: int
    frames_b: int
    common: int
    #: Stream seconds of the first and last common frame.
    span: tuple[float, float] | None = None
    area: bool
    a_per_frame: PerFrame | None = None
    b_per_frame: PerFrame | None = None
    ball: BallComparison
    #: Run parameters, flattened ("tiles.size": ...), of both, and which differ.
    params_a: dict[str, Any]
    params_b: dict[str, Any]
    differs: list[str]
    #: Seconds the comparison took.
    seconds: float = 0.0


def _flatten(params: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in params.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            out.update(_flatten(value, name + "."))
        else:
            out[name] = value
    return out


def run_params(params: dict[str, Any]) -> dict[str, Any]:
    """A run's parameters, flattened, with a tracked run's detection settings
    (``detections.params``) lifted to the top, so that a detection run and a tracked
    one compare key by key."""
    params = dict(params)
    detections = params.pop("detections", None)
    flat: dict[str, Any] = {}
    if isinstance(detections, dict):
        inner = detections.get("params") or {}
        flat.update(_flatten({k: v for k, v in inner.items() if k != "stage"}))
        flat["detections.file"] = detections.get("file")
    flat.update(_flatten(params))
    return flat


def _per_frame(d: _Frames, rows: np.ndarray, area, persons: np.ndarray) -> PerFrame:
    people = np.asarray(d.people)[rows]
    candidates = np.asarray(d.candidates)[rows]
    out = PerFrame(people=float(people.mean()), candidates=float(candidates.mean()))
    if area is not None:
        n = len(d.frames)
        keep = np.zeros(n, bool)
        keep[rows] = True
        if len(persons):
            p = persons[keep[persons[:, 0].astype(np.int64)]]
            inside = area.contains(p[:, 1:3])
            row = p[:, 0].astype(np.int64)
            on = np.bincount(row[inside], minlength=n)[rows]
            small = np.bincount(row[inside & (p[:, 3] < SMALL_PX)], minlength=n)[rows]
        else:
            on = small = np.zeros(len(rows))
        out.people_on_area = float(on.mean())
        out.small_on_area = float(small.mean())
    return out


def _candidate_at(balls: np.ndarray, rows: np.ndarray, spots: np.ndarray, n: int) -> np.ndarray:
    """For each (row, spot): whether ``balls`` (row, x, y) has a candidate within
    ``SAME_PX`` of the spot in that row."""
    if len(rows) == 0 or len(balls) == 0:
        return np.zeros(len(rows), bool)
    order = np.argsort(balls[:, 0], kind="stable")
    b = balls[order]
    starts = np.searchsorted(b[:, 0], np.arange(n + 1))
    out = np.zeros(len(rows), bool)
    for k, (r, (x, y)) in enumerate(zip(rows, spots, strict=True)):
        c = b[starts[r] : starts[r + 1], 1:3]
        if len(c):
            out[k] = bool((np.hypot(c[:, 0] - x, c[:, 1] - y) <= SAME_PX).any())
    return out


def _clusters(times: np.ndarray, spots: np.ndarray, frames: np.ndarray, other: np.ndarray):
    """Disagreement frames (in time order) grouped by place and time."""
    groups: list[list[int]] = []
    for k in range(len(times)):
        if groups:
            last = groups[-1][-1]
            near = np.hypot(*(spots[k] - spots[last])) <= CLUSTER_PX
            if times[k] - times[last] <= CLUSTER_GAP and near:
                groups[-1].append(k)
                continue
        groups.append([k])
    out = []
    for g in groups:
        s = spots[g]
        mx, my = np.median(s[:, 0]), np.median(s[:, 1])
        spread = np.hypot(s[:, 0] - mx, s[:, 1] - my)
        out.append(
            Cluster(
                frames=len(g),
                start=float(times[g[0]]),
                end=float(times[g[-1]]),
                x=float(mx),
                y=float(my),
                still=bool(np.percentile(spread, 90) <= STILL_PX),
                other_had_candidate=int(other[g].sum()),
                first_frame=int(frames[g[0]]),
            )
        )
    out.sort(key=lambda c: (-c.frames, c.start))
    return out


def compare_analyses(a: str | os.PathLike[str], b: str | os.PathLike[str]) -> Comparison:
    """Compare two analysis files of the same video (see the module docstring). Raises
    ``CompareError`` for files of different videos."""
    import time

    from openpitch.core.pitch import PitchArea

    started = time.perf_counter()
    a, b = Path(a), Path(b)
    ha, da = _read(a)
    hb, db = _read(b)
    if ha.video.content_hash != hb.video.content_hash:
        raise CompareError(
            f"the analyses are of different videos ({ha.video.content_hash[:18]}... and"
            f" {hb.video.content_hash[:18]}...)"
        )
    polygon = _area(a, ha) or _area(b, hb)
    area = PitchArea(polygon) if polygon else None
    fa, fb = np.asarray(da.frames, np.int64), np.asarray(db.frames, np.int64)
    common, ra, rb = np.intersect1d(fa, fb, assume_unique=False, return_indices=True)
    tb = float(Fraction(ha.video.time_base))
    pts = np.asarray(da.pts, np.int64)[ra] if len(ra) else np.zeros(0, np.int64)
    times = pts * tb

    persons_a = np.asarray(da.person_rows, np.float64).reshape(-1, 4)
    persons_b = np.asarray(db.person_rows, np.float64).reshape(-1, 4)
    balls_a = np.asarray(da.ball_rows, np.float64).reshape(-1, 3)
    balls_b = np.asarray(db.ball_rows, np.float64).reshape(-1, 3)

    tracked_a = ha.params.get("stage") == "track"
    tracked_b = hb.params.get("stage") == "track"
    ca = np.asarray(da.chosen, np.float64).reshape(-1, 2)[ra]
    cb = np.asarray(db.chosen, np.float64).reshape(-1, 2)[rb]
    has_a, has_b = ~np.isnan(ca[:, 0]), ~np.isnan(cb[:, 0])
    ball = BallComparison(
        a_tracked=tracked_a,
        b_tracked=tracked_b,
        a_chosen=int(has_a.sum()),
        b_chosen=int(has_b.sum()),
    )
    # A's chosen ball against B's candidates, and the other way round, wherever one
    # chose and the other did not choose the same.
    both = has_a & has_b
    dist = np.where(both, np.hypot(*(ca - cb).T), np.inf)
    same = both & (dist <= SAME_PX)
    if tracked_a and tracked_b:
        ball.both, ball.same = int(both.sum()), int(same.sum())
        ball.different = ball.both - ball.same
        ball.a_only, ball.b_only = int((has_a & ~has_b).sum()), int((has_b & ~has_a).sum())
    # Where one chose a ball and the other did not choose the same (with one run
    # untracked: every chosen ball), did the other have a candidate there?
    sides = (
        ("a", has_a & ~same, ca, rb, balls_b, len(db.frames)),
        ("b", has_b & ~same, cb, ra, balls_a, len(da.frames)),
    )
    for side, mine, chosen, other_rows, other_balls, n_other in sides:
        idx = np.flatnonzero(mine)
        had = _candidate_at(other_balls, other_rows[idx], chosen[idx], n_other)
        if side == "a":
            ball.a_spot_b_candidate = int(had.sum())
        else:
            ball.b_spot_a_candidate = int(had.sum())
        if tracked_a and tracked_b:
            clusters = _clusters(times[idx], chosen[idx], common[idx], had)
            setattr(ball, f"{side}_clusters", clusters[:MAX_CLUSTERS])
            setattr(ball, f"{side}_cluster_count", len(clusters))

    params_a, params_b = run_params(ha.params), run_params(hb.params)
    keys = list(dict.fromkeys([*params_a, *params_b]))
    differs = [k for k in keys if params_a.get(k) != params_b.get(k)]
    return Comparison(
        a=str(a),
        b=str(b),
        content_hash=ha.video.content_hash,
        frames_a=len(fa),
        frames_b=len(fb),
        common=len(common),
        span=(float(times[0]), float(times[-1])) if len(times) else None,
        area=area is not None,
        a_per_frame=_per_frame(da, ra, area, persons_a) if len(ra) else None,
        b_per_frame=_per_frame(db, rb, area, persons_b) if len(rb) else None,
        ball=ball,
        params_a=params_a,
        params_b=params_b,
        differs=differs,
        seconds=time.perf_counter() - started,
    )
