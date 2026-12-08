# SPDX-License-Identifier: GPL-3.0-or-later
"""Team assignment, derived on load from colour samples, tracks and marks
(docs/decisions/0020; docs/design/pipeline.md, "Team assignment").

Nothing here is stored: ``assign_teams`` takes well under a second for a half, so it is
redone whenever a mark changes.

1. Every colour sample becomes a vector (``colors.embed``); a track's vector is the mean
   of its samples'.
2. Classes: players of team 0 and 1, their goalkeepers, referees, other. A class that
   has marks gets their samples as its prototype. Teams without marks are found by a
   weighted k-means of the tracks with enough samples, started from the densest track
   and the densest track far from it; the larger cluster is team 0. Tracks far from
   every prototype are outliers (other).
3. Every sample votes for its nearest class, or other when it is far from all of them.
   Along a track the votes are smoothed, and a lasting change splits the track into
   segments (an identity switch); each segment takes its majority.
4. Marks win: the segment a mark lies on gets its class. Two marks of different classes
   on one segment split it halfway between them.
5. Substitutes (docs/decisions/0030): on a calibrated pitch, a team's player segment
   whose feet stay off the playing area most of the time is that team's substitute. A
   substitute's mark only corrects, it is no seed: the shirt is the team's.
6. Carried marks: a goalkeeper's or referee's mark carries to the rest of its track
   where the colours change, and across track breaks to the track that starts right
   after and close to where the marked one ended, and on.
7. Goalkeepers by position (docs/decisions/0031): on a calibrated pitch, a segment
   that keeps its feet in front of one goal is the goalkeeper of the team defending
   that end in its playing time (from a goalkeeper mark, else the kick-off). One per
   team at once, never where a marked or carried goalkeeper of that team is; no seed.
8. Limits: at most one referee and one goalkeeper per team at once (``AssignSpec``).
   Where more segments claim such a class at the same time, the ones that fit it best
   keep it (marks first, then carried, then by position); the others get their nearest
   other class for the overlap. Each such overlap is a ``Conflict``, a place worth a
   mark.
"""

from __future__ import annotations

import bisect
import os
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from openpitch.core.teams.colors import embed_many, lab_hex

#: Class keys: (team, role).
CLASSES: dict[str, tuple[int | None, str]] = {
    "0": (0, "player"),
    "1": (1, "player"),
    "0g": (0, "goalkeeper"),
    "1g": (1, "goalkeeper"),
    "0s": (0, "substitute"),
    "1s": (1, "substitute"),
    "r": (None, "referee"),
    "o": (None, "other"),
}
OTHER = "o"
#: Classes that are found only by marks and the pitch, never by colour.
UNSEEDED = frozenset({"0s", "1s"})


def class_key(team: int | None, role: str) -> str:
    for key, value in CLASSES.items():
        if value == (team, role):
            return key
    raise ValueError(f"no class for team {team} and role {role}")


class AssignSpec(BaseModel):
    #: Tracks with at least this many samples shape the clusters.
    fit_samples: int = 3
    #: A track's weight in the clustering is its sample count, up to this.
    max_weight: int = 30
    #: Samples within this many seconds of a mark are its class's prototype.
    mark_window: float = 20.0
    #: Outliers: further from a prototype than its members' median distance plus this
    #: many robust standard deviations, and at least ``min_outlier``.
    outlier_sigma: float = 3.0
    min_outlier: float = 0.3
    #: Votes are smoothed over this many samples; a change of class shorter than
    #: ``min_run`` samples does not split a track.
    smooth: int = 5
    min_run: int = 4
    #: At most this many people of a class at once: one referee, one goalkeeper per team
    #: (0 or less: no limit). Where more tracks claim it, the ones whose colours fit it
    #: worst get their next class for that time (``Conflict``).
    referees: int = 1
    goalkeepers: int = 1
    #: Overlaps shorter than this (seconds) are left alone: a track that lingers for a
    #: moment after its person got a new one.
    overlap_tolerance: float = 1.0
    #: Substitutes, on a calibrated pitch: a team's player segment whose feet are more
    #: than ``sub_margin`` meters off the playing area in at least ``sub_share`` of its
    #: frames (0 or less: no such test).
    sub_margin: float = 1.0
    sub_share: float = 0.8
    #: Carried marks: a track starting within ``carry_gap`` seconds after a goalkeeper's
    #: or referee's track ended, within ``carry_reach`` meters of its end (on a
    #: calibrated pitch, else ``carry_heights`` box heights), takes its class (0: never).
    carry_gap: float = 2.0
    carry_reach: float = 3.0
    carry_heights: float = 2.0
    #: Goalkeepers by position, on a calibrated pitch: a segment of at least
    #: ``keeper_min`` seconds whose feet are in one end's goal zone in at least
    #: ``keeper_share`` of its frames (0 or less: no such test). The zone reaches
    #: ``keeper_depth`` of the length in from the goal line, across the middle
    #: ``keeper_width`` of the width, and ``sub_margin`` behind the line.
    keeper_share: float = 0.7
    keeper_min: float = 20.0
    keeper_depth: float = 0.2
    keeper_width: float = 0.6
    #: Which team defends which end, where no goalkeeper mark says: the teams' players'
    #: median positions along the length in the first ``kickoff_window`` seconds of the
    #: playing time, at least ``kickoff_gap`` meters apart.
    kickoff_window: float = 10.0
    kickoff_gap: float = 5.0

    def limits(self) -> dict[str, int]:
        out = {"r": self.referees, "0g": self.goalkeepers, "1g": self.goalkeepers}
        return {k: v for k, v in out.items() if v > 0}


@dataclass(frozen=True)
class Segment:
    """A part of a track with one class."""

    #: Frames, inclusive.
    start: int
    end: int
    team: int | None
    #: player, goalkeeper, referee, other; None: unknown (no samples).
    role: str | None
    #: 0..1: the share of the segment's votes for its class (1 for a mark).
    confidence: float
    #: "auto" (colours), "manual" (a mark), "carried" (a mark across a track break),
    #: "position" (a substitute off the playing area, a goalkeeper in front of a goal,
    #: docs/decisions/0030 and 0031) or "none" (nothing to go by).
    source: str
    samples: int = 0

    @property
    def key(self) -> str | None:
        return None if self.role is None else class_key(self.team, self.role)


@dataclass
class TrackTeams:
    track_id: int
    first: int
    last: int
    detections: int
    samples: int
    segments: list[Segment]
    #: Every sample's vote: (frame, class key), in time order.
    votes: list[tuple[int, str]] = field(default_factory=list)

    def at(self, frame: int) -> Segment:
        for segment in self.segments:
            if frame <= segment.end:
                return segment
        return self.segments[-1]


@dataclass(frozen=True)
class ClassInfo:
    key: str
    team: int | None
    role: str
    #: ``#rrggbb`` of its shirts (None: no members).
    color: str | None
    #: Tracks whose longest segment is of this class, and marks of it.
    tracks: int
    marks: int


@dataclass(frozen=True)
class MarkResult:
    mark_id: str
    key: str
    frame: int
    #: The track it landed on (None: no detection matched its box).
    track_id: int | None


@dataclass(frozen=True)
class Conflict:
    """More tracks claimed a limited class (referee, a goalkeeper) at once than it
    allows: ``loser`` got ``given`` instead for ``start..end`` (frames, inclusive), while
    ``winner`` kept it."""

    key: str
    start: int
    end: int
    winner: int
    loser: int
    given: str


@dataclass
class TeamAssignment:
    classes: dict[str, ClassInfo]
    tracks: dict[int, TrackTeams]
    marks: list[MarkResult]
    conflicts: list[Conflict] = field(default_factory=list)

    def at(self, track_id: int | None, frame: int) -> Segment | None:
        """The segment of ``track_id`` at ``frame`` (None: untracked or unknown)."""
        if track_id is None:
            return None
        track = self.tracks.get(track_id)
        return None if track is None else track.at(frame)

    def team_of(self, track_id: int | None, frame: int) -> tuple[int | None, str | None]:
        segment = self.at(track_id, frame)
        return (None, None) if segment is None else (segment.team, segment.role)

    def summary(self, fps: float = 30.0, long_seconds: float = 10.0) -> dict:
        """Numbers for a report: classes, tracks and detections assigned, marks."""
        total = sum(t.detections for t in self.tracks.values())
        assigned = 0.0
        long: dict[str, int] = {}
        with_class = 0
        for track in self.tracks.values():
            span = max(1, track.last - track.first + 1)
            share = sum(s.end - s.start + 1 for s in track.segments if s.role is not None)
            assigned += track.detections * min(1.0, share / span)
            with_class += share > 0
            if (track.last - track.first) / fps >= long_seconds:
                key = max(track.segments, key=lambda s: s.end - s.start).key
                if key is not None:
                    long[key] = long.get(key, 0) + 1
        return {
            "tracks": len(self.tracks),
            "assigned_tracks": with_class,
            "assigned_detections": assigned / total if total else 0.0,
            "classes": [
                {
                    "key": c.key,
                    "team": c.team,
                    "role": c.role,
                    "color": c.color,
                    "tracks": c.tracks,
                    "long_tracks": long.get(c.key, 0),
                    "marks": c.marks,
                }
                for c in self.classes.values()
            ],
            "marks": [
                {"id": m.mark_id, "key": m.key, "frame": m.frame, "track_id": m.track_id}
                for m in self.marks
            ],
            "carried": [
                {"track_id": t.track_id, "key": s.key, "start": s.start, "end": s.end}
                for t in self.tracks.values()
                for s in t.segments
                if s.source == "carried"
            ],
            "substitutes_by_position": sum(
                1
                for t in self.tracks.values()
                for s in t.segments
                if s.source == "position" and s.role == "substitute"
            ),
            "goalkeepers_by_position": sum(
                1
                for t in self.tracks.values()
                for s in t.segments
                if s.source == "position" and s.role == "goalkeeper"
            ),
        }


# -- what the tracked analysis says --------------------------------------------------------------


@dataclass
class TrackIndex:
    """What assignment needs of a tracked analysis: the tracked people of every analyzed
    frame and each track's span."""

    #: The analyzed frames, in order.
    frames: list[int]
    #: frame -> (detection indices, track ids, boxes ``(N, 4)``) of its tracked people.
    people: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]
    #: track id -> [first frame, last frame, detections].
    spans: dict[int, list[int]]
    #: frame -> pts of the analyzed frames.
    pts: dict[int, int] = field(default_factory=dict)

    @classmethod
    def build(cls, frames: Iterable) -> TrackIndex:
        """From analysis ``Frame`` records in frame order (an ``Analysis``'s frames or
        ``iter_records``)."""
        order: list[int] = []
        people: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        spans: dict[int, list[int]] = {}
        pts: dict[int, int] = {}
        for record in frames:
            if getattr(record, "type", None) != "frame":
                continue
            f = record.frame
            order.append(f)
            pts[f] = record.pts
            rows = [
                (i, d.track_id, d.bbox)
                for i, d in enumerate(record.detections)
                if d.track_id is not None and d.cls != "ball"
            ]
            for _, t, _ in rows:
                span = spans.get(t)
                if span is None:
                    spans[t] = [f, f, 1]
                else:
                    span[1] = f
                    span[2] += 1
            people[f] = (
                np.array([i for i, _, _ in rows], np.int32),
                np.array([t for _, t, _ in rows], np.int64),
                np.array([b for _, _, b in rows], np.float32).reshape(-1, 4),
            )
        order.sort()
        return cls(order, people, spans, pts)

    def near(self, frame: int) -> int | None:
        """The analyzed frame nearest ``frame`` (None: no frames)."""
        if not self.frames:
            return None
        return nearest_frame(self.frames, frame)

    def track_at(self, frame: int, bbox, min_iou: float = 0.3) -> tuple[int, int | None]:
        """The analyzed frame nearest ``frame`` and the track whose box there overlaps
        ``bbox`` most (None: none by ``min_iou``)."""
        near = self.near(frame)
        if near is None:
            return frame, None
        _, tracks, boxes = self.people[near]
        if not len(tracks):
            return near, None
        iou = _ious(np.asarray(bbox, np.float64), boxes.astype(np.float64))
        best = int(np.argmax(iou))
        return near, (int(tracks[best]) if iou[best] > min_iou else None)


def _ious(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    iw = np.clip(np.minimum(boxes[:, 2], box[2]) - np.maximum(boxes[:, 0], box[0]), 0, None)
    ih = np.clip(np.minimum(boxes[:, 3], box[3]) - np.maximum(boxes[:, 1], box[1]), 0, None)
    inter = iw * ih
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area + (box[2] - box[0]) * (box[3] - box[1]) - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


# -- clustering ----------------------------------------------------------------------------------


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def _sq_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances between the rows of ``a`` and ``b``."""
    d2 = (a**2).sum(axis=1)[:, None] + (b**2).sum(axis=1)[None] - 2 * a @ b.T
    return np.maximum(d2, 0.0)


def _distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sqrt(_sq_distances(a, b))


def _density(vectors: np.ndarray, weights: np.ndarray, scale: float = 0.2) -> np.ndarray:
    d2 = _sq_distances(vectors, vectors)
    return (weights[None] * np.exp(-0.5 * d2 / scale**2)).sum(axis=1)


def _robust_limit(distances: np.ndarray, weights: np.ndarray, spec: AssignSpec) -> float:
    if len(distances) == 0:
        return spec.min_outlier
    order = np.argsort(distances)
    d, w = distances[order], weights[order]
    cum = np.cumsum(w) / w.sum()
    median = float(d[np.searchsorted(cum, 0.5)])
    dev = np.abs(distances - median)
    order = np.argsort(dev)
    cum = np.cumsum(weights[order]) / weights.sum()
    mad = float(dev[order][np.searchsorted(cum, 0.5)])
    return max(spec.min_outlier, median + spec.outlier_sigma * 1.4826 * mad)


def _smooth_votes(votes: list[str], window: int) -> list[str]:
    """Each vote replaced by the majority of the ``window`` votes around it (ties keep
    the vote)."""
    if window <= 1 or len(votes) <= 2:
        return list(votes)
    keys = sorted(set(votes))
    codes = np.array([keys.index(v) for v in votes])
    onehot = np.zeros((len(votes) + 1, len(keys)), np.int32)
    onehot[np.arange(1, len(votes) + 1), codes] = 1
    cum = onehot.cumsum(axis=0)
    half = window // 2
    lo = np.clip(np.arange(len(votes)) - half, 0, None)
    hi = np.clip(np.arange(len(votes)) + half + 1, None, len(votes))
    counts = cum[hi] - cum[lo]
    own = counts[np.arange(len(votes)), codes] == counts.max(axis=1)
    best = np.where(own, codes, counts.argmax(axis=1))
    return [keys[int(k)] for k in best]


def _runs(votes: list[str], min_run: int) -> list[tuple[int, int, str]]:
    """Runs ``(first, last, key)`` of equal votes; runs shorter than ``min_run`` are
    merged into a neighbour, shortest first."""
    runs: list[list] = []
    for i, v in enumerate(votes):
        if runs and runs[-1][2] == v:
            runs[-1][1] = i
        else:
            runs.append([i, i, v])
    while len(runs) > 1:
        lengths = [r[1] - r[0] + 1 for r in runs]
        k = int(np.argmin(lengths))
        if lengths[k] >= min_run:
            break
        if k == 0:
            runs[1][0] = runs[0][0]
        elif k == len(runs) - 1:
            runs[-2][1] = runs[-1][1]
        else:  # into the longer neighbour
            j = k - 1 if lengths[k - 1] >= lengths[k + 1] else k + 1
            runs[j][0] = min(runs[j][0], runs[k][0])
            runs[j][1] = max(runs[j][1], runs[k][1])
        del runs[k]
        merged: list[list] = []
        for r in runs:
            if merged and merged[-1][2] == r[2]:
                merged[-1][1] = r[1]
            else:
                merged.append(r)
        runs = merged
    return [(a, b, v) for a, b, v in runs]


class TeamModel:
    """The colour samples of a tracked analysis, prepared for assignment: each track's
    samples as vectors, in time order. Making one embeds every sample (about two seconds
    for a half); ``assign`` is then quick, so Studio keeps one and assigns again after
    every mark."""

    def __init__(
        self,
        index: TrackIndex,
        samples: dict[int, list],
        fps: float = 30.0,
        projector=None,
        periods: list[tuple[int, int]] | None = None,
    ) -> None:
        """``samples``: frame -> colour samples (``openpitch.core.schema.colors.Sample``)
        of that frame; ``fps``: frames per second (for the mark window). ``projector``
        (``openpitch.core.pitch.project.Projector``): the calibrated pitch, for
        substitutes and carried marks; ``periods``: the playing time (pts spans), which
        a carried mark never leaves."""
        self.index = index
        self.fps = fps
        self.periods = sorted(periods) if periods else []
        #: track id -> its analyzed frames, and its feet on the pitch ``(N, 2)`` with
        #: their distance outside the playing area (meters); empty without a projector.
        self.ground: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = (
            _ground(index, projector) if projector is not None else {}
        )
        #: The playing area's half length and half width (meters), goals at both ends
        #: of the length; None without a projector.
        self.half: tuple[float, float] | None = (
            tuple(projector.dims.half) if projector is not None else None
        )
        found: list[tuple[int, int, list]] = []
        for frame in sorted(samples):
            people = index.people.get(frame)
            if people is None or not len(people[0]):
                continue
            where = {int(i): k for k, i in enumerate(people[0])}
            for s in samples[frame]:
                k = where.get(s.index)
                if k is None:
                    continue
                box = people[2][k]
                if np.abs(box - np.asarray(s.bbox, np.float32)).max() > 1.0:
                    continue  # another detection: the samples are of another run
                found.append((int(people[1][k]), frame, s.colors))
        embedded = embed_many([c for _, _, c in found]).astype(np.float64)
        rows: dict[int, list[int]] = {}
        for n, (track_id, _, _) in enumerate(found):
            rows.setdefault(track_id, []).append(n)
        #: track id -> sample frames, vectors ``(N, D)`` and dominant colours.
        self.frames = {t: np.array([found[n][1] for n in r]) for t, r in rows.items()}
        self.vectors = {t: embedded[r] for t, r in rows.items()}
        self.colors = {t: [found[n][2] for n in r] for t, r in rows.items()}

    def assign(self, marks: list | None = None, spec: AssignSpec | None = None) -> TeamAssignment:
        """Assign classes to the tracks, with ``marks`` (``TeamMark`` records)."""
        return _assign(self, marks or [], spec or AssignSpec())


def _ground(index: TrackIndex, projector) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Every track's feet on the pitch (``TeamModel.ground``): the bottom centres of its
    boxes, through the motion and the calibration, once per model."""
    from openpitch.core.pitch.model import outside_distance
    from openpitch.core.pitch.project import ground_points

    frames, tracks, points = [], [], []
    for f in index.frames:
        _, t, boxes = index.people[f]
        if len(t):
            frames.append(np.full(len(t), f, np.int64))
            tracks.append(t)
            points.append(ground_points(boxes))
    if not frames:
        return {}
    frame = np.concatenate(frames)
    track = np.concatenate(tracks)
    pts = np.concatenate(points)
    if projector.motion is None:
        xy = projector.to_pitch(pts)
    else:
        xy = np.empty_like(pts)
        bounds = np.flatnonzero(np.diff(frame)) + 1
        for a, b in zip(np.r_[0, bounds], np.r_[bounds, len(frame)], strict=True):
            xy[a:b] = projector.to_pitch(pts[a:b], int(frame[a]))
    off = outside_distance(projector.dims, np.nan_to_num(xy, nan=1e9))
    order = np.lexsort((frame, track))
    frame, track, xy, off = frame[order], track[order], xy[order], off[order]
    bounds = np.flatnonzero(np.diff(track)) + 1
    return {
        int(track[a]): (frame[a:b], xy[a:b], off[a:b])
        for a, b in zip(np.r_[0, bounds], np.r_[bounds, len(track)], strict=True)
    }


def assign_teams(
    index: TrackIndex,
    samples: dict[int, list],
    marks: list | None = None,
    spec: AssignSpec | None = None,
    fps: float = 30.0,
) -> TeamAssignment:
    """Assign classes to the tracks of ``index`` (see ``TeamModel``)."""
    return TeamModel(index, samples, fps).assign(marks, spec)


def _assign(model: TeamModel, marks: list, spec: AssignSpec) -> TeamAssignment:
    index = model.index
    track_ids = sorted(model.vectors)
    vectors = model.vectors
    means = {t: _unit(vectors[t].mean(axis=0)) for t in track_ids}

    # Marks: their tracks and prototypes.
    mark_results: list[MarkResult] = []
    mark_vectors: dict[str, list[np.ndarray]] = {}
    window = spec.mark_window * model.fps
    for mark in marks:
        key = class_key(mark.team, mark.role)
        frame, track_id = index.track_at(mark.frame, mark.bbox)
        mark_results.append(MarkResult(mark.id, key, frame, track_id))
        if track_id is None or track_id not in vectors or key in UNSEEDED:
            continue
        frames = model.frames[track_id]
        gap = np.abs(frames - frame)
        close = gap <= window
        if not close.any():
            close = gap == gap.min()
        mark_vectors.setdefault(key, []).append(_unit(vectors[track_id][close].mean(axis=0)))

    marked = {k: _unit(np.mean(v, axis=0)) for k, v in mark_vectors.items()}
    fit = [t for t in track_ids if len(vectors[t]) >= spec.fit_samples]
    fit_vectors = np.array([means[t] for t in fit]).reshape(len(fit), -1)
    fit_weights = np.array([min(len(vectors[t]), spec.max_weight) for t in fit], np.float64)
    prototypes = dict(marked)
    free = [k for k in ("0", "1") if k not in prototypes]
    if free and len(fit):
        density = _density(fit_vectors, fit_weights)
        taken = list(prototypes.values())
        for _ in free:
            if taken:
                far = _distances(fit_vectors, np.array(taken)).min(axis=1)
                score = density * far**2
            else:
                score = density
            taken.append(fit_vectors[int(np.argmax(score))])
        for k, p in zip(free, taken[len(prototypes) :], strict=True):
            prototypes[k] = p

    keys = list(prototypes)
    limits = {k: np.inf for k in keys}
    for _ in range(30):
        if not keys or not len(fit):
            break
        p = np.array([prototypes[k] for k in keys])
        d = _distances(fit_vectors, p)
        nearest = d.argmin(axis=1)
        dist = d[np.arange(len(fit)), nearest]
        changed = False
        new_limits = {}
        for j, k in enumerate(keys):
            members = (nearest == j) & (dist <= limits[k])
            if members.any():
                new_limits[k] = _robust_limit(dist[nearest == j], fit_weights[nearest == j], spec)
            else:
                new_limits[k] = spec.min_outlier
            parts = [fit_vectors[members] * fit_weights[members, None]]
            total = fit_weights[members].sum()
            if k in marked:
                # Marks keep their class where they are: they count like long tracks.
                n = len(mark_vectors[k])
                parts.append(marked[k][None] * spec.max_weight * n)
                total += spec.max_weight * n
            if total > 0:
                new = _unit(np.concatenate(parts).sum(axis=0))
                changed |= not np.allclose(new, prototypes[k], atol=1e-6)
                prototypes[k] = new
        changed |= any(new_limits[k] != limits[k] for k in keys)
        limits = new_limits
        if not changed:
            break

    # Unmarked teams: the larger one is team 0.
    if set(free) == {"0", "1"} and len(fit):
        p = np.array([prototypes[k] for k in keys])
        nearest = _distances(fit_vectors, p).argmin(axis=1)
        size = {k: fit_weights[nearest == j].sum() for j, k in enumerate(keys)}
        if size["1"] > size["0"]:
            prototypes["0"], prototypes["1"] = prototypes["1"], prototypes["0"]
            limits["0"], limits["1"] = limits["1"], limits["0"]

    # Sample limits: the same rule on the samples' distances to their own class.
    keys = list(prototypes)
    p = np.array([prototypes[k] for k in keys]).reshape(len(keys), -1)
    if keys and track_ids:
        sample_vectors = np.concatenate([vectors[t] for t in track_ids])
        sd = _distances(sample_vectors, p)
        sn = sd.argmin(axis=1)
        sdist = sd[np.arange(len(sd)), sn]
        sample_limits = {}
        for j, k in enumerate(keys):
            mine = sn == j
            sample_limits[k] = (
                _robust_limit(sdist[mine], np.ones(mine.sum()), spec)
                if mine.any()
                else spec.min_outlier
            )
        votes_all = [
            keys[int(n)] if dist <= sample_limits[keys[int(n)]] else OTHER
            for n, dist in zip(sn, sdist, strict=True)
        ]
    else:
        votes_all = []
    votes: dict[int, list[str]] = {}
    pos = 0
    for t in track_ids:
        n = len(vectors[t])
        votes[t] = votes_all[pos : pos + n]
        pos += n

    # Segments from the votes.
    result: dict[int, TrackTeams] = {}
    for t, (first, last, count) in index.spans.items():
        frames = model.frames[t].tolist() if t in model.frames else []
        if not frames:
            segments = [Segment(first, last, None, None, 0.0, "none")]
        else:
            v = votes[t]
            runs = _runs(_smooth_votes(v, spec.smooth), spec.min_run)
            segments = []
            for n, (a, b, _) in enumerate(runs):
                start = first if n == 0 else (frames[runs[n - 1][1]] + frames[a]) // 2 + 1
                end = last if n == len(runs) - 1 else (frames[b] + frames[runs[n + 1][0]]) // 2
                counts = Counter(v[a : b + 1])
                key, top = counts.most_common(1)[0]
                share = top / (b - a + 1)
                confidence = share * min(1.0, (b - a + 1) / spec.fit_samples)
                team, role = CLASSES[key]
                segments.append(Segment(start, end, team, role, confidence, "auto", b - a + 1))
        sample_votes = list(zip(frames, votes.get(t, []), strict=True))
        result[t] = TrackTeams(t, first, last, count, len(frames), segments, sample_votes)

    # Marks win on their segments.
    by_track: dict[int, list[MarkResult]] = {}
    for m in mark_results:
        if m.track_id is not None and m.track_id in result:
            by_track.setdefault(m.track_id, []).append(m)
    for t, ms in by_track.items():
        track = result[t]
        new: list[Segment] = []
        for segment in track.segments:
            inside = sorted(
                (m for m in ms if segment.start <= m.frame <= segment.end), key=lambda m: m.frame
            )
            if track.segments[0] is segment:
                inside += [m for m in ms if m.frame < segment.start]
            if track.segments[-1] is segment:
                inside += [m for m in ms if m.frame > segment.end]
            inside.sort(key=lambda m: m.frame)
            if not inside:
                new.append(segment)
                continue
            start = segment.start
            for n, m in enumerate(inside):
                if n + 1 < len(inside) and inside[n + 1].key == m.key:
                    inside[n + 1] = MarkResult(
                        inside[n + 1].mark_id, m.key, inside[n + 1].frame, m.track_id
                    )
                    continue
                end = segment.end if n == len(inside) - 1 else (m.frame + inside[n + 1].frame) // 2
                team, role = CLASSES[m.key]
                new.append(Segment(start, end, team, role, 1.0, "manual", segment.samples))
                start = end + 1
        track.segments = _merge_segments(new)

    _substitutes(result, model, spec)
    _carry(result, model, spec)
    _keepers(result, model, spec)
    conflicts = _limit(result, model, prototypes, spec)

    # Classes, with a colour each from their members' shirts.
    members: dict[str, list[int]] = {}
    for t, track in result.items():
        longest = max(track.segments, key=lambda s: s.end - s.start)
        if longest.key is not None:
            members.setdefault(longest.key, []).append(t)
    classes: dict[str, ClassInfo] = {}
    for key, (team, role) in CLASSES.items():
        tracks = members.get(key, [])
        n_marks = sum(1 for m in mark_results if m.key == key)
        if not tracks and not n_marks and key not in prototypes:
            continue
        color = _class_color(_main_colors(model, tracks))
        classes[key] = ClassInfo(key, team, role, color, len(tracks), n_marks)
    return TeamAssignment(classes, result, mark_results, conflicts)


def _substitutes(result: dict[int, TrackTeams], model: TeamModel, spec: AssignSpec) -> None:
    """A team's player segment (by colour) whose feet stay off the playing area is that
    team's substitute (step 5 of the module docstring); changes ``result``."""
    if not model.ground or spec.sub_margin <= 0:
        return
    for t, track in result.items():
        ground = model.ground.get(t)
        if ground is None:
            continue
        frames, _, off = ground
        changed = False
        segments = []
        for seg in track.segments:
            if seg.source == "auto" and seg.role == "player":
                inside = (frames >= seg.start) & (frames <= seg.end)
                if inside.any():
                    share = float((off[inside] > spec.sub_margin).mean())
                    if share >= spec.sub_share:
                        seg = Segment(
                            seg.start, seg.end, seg.team, "substitute", share, "position",
                            seg.samples,
                        )  # fmt: skip
                        changed = True
            segments.append(seg)
        if changed:
            track.segments = _merge_segments(segments)


def _carry(result: dict[int, TrackTeams], model: TeamModel, spec: AssignSpec) -> None:
    """Goalkeeper and referee marks carried (step 6 of the module docstring): to the
    rest of the track where its colours change, and across track breaks to a track
    starting soon and close by; changes ``result``."""
    limited = set(spec.limits())
    if spec.carry_gap <= 0 or not limited:
        return
    index = model.index
    gap = spec.carry_gap * model.fps
    starts = sorted((track.first, t) for t, track in result.items())
    firsts = [f for f, _ in starts]
    manual: dict[str, list[tuple[int, int, int]]] = {}
    for t, track in result.items():
        for seg in track.segments:
            if seg.source == "manual" and seg.key in limited:
                manual.setdefault(seg.key, []).append((seg.start, seg.end, t))

    def period(frame: int) -> int | None:
        pts = index.pts.get(frame)
        if pts is None or not model.periods:
            return None
        return next((n for n, (a, b) in enumerate(model.periods) if a <= pts < b), -1)

    def place(t: int, frame: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        """The track's feet on the pitch at ``frame`` and its box there."""
        xy = None
        ground = model.ground.get(t)
        if ground is not None:
            i = np.searchsorted(ground[0], frame)
            if i < len(ground[0]) and ground[0][i] == frame and np.isfinite(ground[1][i]).all():
                xy = ground[1][i]
        people = index.people.get(frame)
        box = None
        if people is not None:
            hit = np.flatnonzero(people[1] == t)
            if len(hit):
                box = people[2][hit[0]].astype(np.float64)
        return xy, box

    def take(u: int, head: Segment, seg: Segment) -> Segment | None:
        """``head`` of track ``u`` carried as ``seg``'s class, unless another marked
        segment holds the class then."""
        held = any(
            a <= head.end and head.start <= b and w != u for a, b, w in manual.get(seg.key, [])
        )
        if held:
            return None
        carried = Segment(head.start, head.end, seg.team, seg.role, 0.75, "carried", head.samples)
        segments = result[u].segments
        i = next(n for n, x in enumerate(segments) if x is head)
        result[u].segments = _merge_segments([*segments[:i], carried, *segments[i + 1 :]])
        return next(x for x in result[u].segments if x.start <= carried.start <= x.end)

    queue = [
        (t, seg)
        for t, track in result.items()
        for seg in track.segments
        if seg.source == "manual" and seg.key in limited
    ]
    while queue:
        t, seg = queue.pop()
        if seg.end < result[t].last:
            # The colours changed along the track: the same person, until a mark says
            # otherwise (an identity switch is rarer than a shirt in other light).
            segments = result[t].segments
            nxt = next((x for x in segments if x.start > seg.end), None)
            if nxt is not None and nxt.source not in ("manual", "carried"):
                carried = take(t, nxt, seg)
                if carried is not None:
                    queue.append((t, carried))
            continue
        end_xy, end_box = place(t, seg.end)
        best = None
        lo = bisect.bisect_right(firsts, seg.end)
        hi = bisect.bisect_right(firsts, seg.end + gap)
        for first, u in starts[lo:hi]:
            if u == t or period(first) != period(seg.end):
                continue
            head = result[u].segments[0]
            if head.source in ("manual", "carried"):
                continue
            xy, box = place(u, first)
            if end_xy is not None and xy is not None:
                far = float(np.hypot(*(xy - end_xy)))
                ok = far <= spec.carry_reach
            elif end_box is not None and box is not None:
                height = max(end_box[3] - end_box[1], 1.0)
                cx = (box[0] + box[2]) / 2 - (end_box[0] + end_box[2]) / 2
                far = float(np.hypot(cx, box[3] - end_box[3])) / height
                ok = far <= spec.carry_heights
            else:
                continue
            if ok and (best is None or far < best[0]):
                best = (far, u, head)
        if best is None:
            continue
        _, u, head = best
        carried = take(u, head, seg)
        if carried is not None:
            queue.append((u, carried))


def _period_of(model: TeamModel, frame: int) -> int:
    """The playing time ``frame`` lies in (its index; -1 outside all; 0 without any)."""
    if not model.periods:
        return 0
    pts = model.index.pts.get(frame)
    if pts is None:
        return -1
    return next((n for n, (a, b) in enumerate(model.periods) if a <= pts < b), -1)


def _feet(model: TeamModel, t: int, start: int, end: int) -> np.ndarray:
    """Track ``t``'s feet on the pitch ``(N, 2)`` from frame ``start`` to ``end``."""
    ground = model.ground.get(t)
    if ground is None:
        return np.zeros((0, 2))
    frames, xy, _ = ground
    xy = xy[(frames >= start) & (frames <= end)]
    return xy[np.isfinite(xy).all(axis=1)]


def _ends(result: dict[int, TrackTeams], model: TeamModel, spec: AssignSpec) -> dict:
    """Per playing time, the end each team defends: ``{period: {team: -1 or 1}}`` (the
    sign of the goal along the length). A marked or carried goalkeeper tells it, else
    the teams' players at the kick-off; a playing time neither tells is left out."""
    keepers: dict[int, dict[int, list[np.ndarray]]] = {}
    for t, track in result.items():
        for seg in track.segments:
            if seg.role == "goalkeeper" and seg.source in ("manual", "carried"):
                xy = _feet(model, t, seg.start, seg.end)
                if len(xy):
                    p = _period_of(model, (seg.start + seg.end) // 2)
                    keepers.setdefault(p, {}).setdefault(seg.team, []).append(xy[:, 0])
    out: dict[int, dict[int, int]] = {}
    for p, teams in keepers.items():
        if p < 0:
            continue
        sides = {team: float(np.median(np.concatenate(x))) for team, x in teams.items()}
        if len(sides) == 2 and np.sign(sides[0]) == np.sign(sides[1]):
            continue  # both at one end: no answer
        for team, x in sides.items():
            end = 1 if x > 0 else -1
            out.setdefault(p, {}).update({team: end, 1 - team: -end})

    # Kick-offs: the first seconds of every playing time.
    index = model.index
    if model.periods:
        starts = {
            n: next((f for f in index.frames if index.pts.get(f, -1) >= a), None)
            for n, (a, _b) in enumerate(model.periods)
        }
    else:
        starts = {0: index.frames[0] if index.frames else None}
    window = spec.kickoff_window * model.fps
    for p, first in starts.items():
        if p in out or first is None:
            continue
        xs: dict[int, list[np.ndarray]] = {0: [], 1: []}
        for t, track in result.items():
            if track.last < first or track.first > first + window:
                continue
            for seg in track.segments:
                if seg.role == "player" and seg.team in (0, 1):
                    xy = _feet(model, t, max(seg.start, first), min(seg.end, first + window))
                    if len(xy):
                        xs[seg.team].append(xy[:, 0])
        if not xs[0] or not xs[1]:
            continue
        m0, m1 = (float(np.median(np.concatenate(xs[k]))) for k in (0, 1))
        if abs(m0 - m1) < spec.kickoff_gap:
            continue
        end = -1 if m0 < m1 else 1
        out[p] = {0: end, 1: -end}
    return out


def _keepers(result: dict[int, TrackTeams], model: TeamModel, spec: AssignSpec) -> None:
    """Goalkeepers found by position (step 7 of the module docstring); changes
    ``result``."""
    if not model.ground or model.half is None or spec.keeper_share <= 0:
        return
    ends = _ends(result, model, spec)
    if not ends:
        return
    hl, hw = model.half
    depth = spec.keeper_depth * 2 * hl
    tolerance = spec.overlap_tolerance * model.fps
    claims: dict[int, list[tuple[float, int, Segment]]] = {0: [], 1: []}
    for t, track in result.items():
        for seg in track.segments:
            if seg.source not in ("auto", "none") or seg.role in ("referee", "substitute"):
                continue
            if (seg.end - seg.start) / model.fps < spec.keeper_min:
                continue
            sides = ends.get(_period_of(model, (seg.start + seg.end) // 2))
            if sides is None:
                continue
            xy = _feet(model, t, seg.start, seg.end)
            if len(xy) < 2:
                continue
            across = np.abs(xy[:, 1]) <= spec.keeper_width * hw
            for team, end in sides.items():
                along = end * xy[:, 0]
                zone = across & (along >= hl - depth) & (along <= hl + spec.sub_margin)
                share = float(zone.mean())
                if share >= spec.keeper_share:
                    claims[team].append((share, t, seg))
    for team, found in claims.items():
        # Marked and carried goalkeepers hold their place; then the claims that stay in
        # the zone the most, one at a time.
        kept = [
            (seg.start, seg.end, t)
            for t, track in result.items()
            for seg in track.segments
            if seg.team == team and seg.role == "goalkeeper"
            and seg.source in ("manual", "carried")
        ]  # fmt: skip
        for share, t, seg in sorted(
            found, key=lambda c: (c[0], c[2].end - c[2].start), reverse=True
        ):
            blocked = [
                (a, b, w) for a, b, w in _blocked(seg.start, seg.end, kept, 1)
                if b - a + 1 > tolerance
            ]  # fmt: skip
            pieces: list[Segment] = []
            start = seg.start
            for a, b, _w in [*blocked, (seg.end + 1, seg.end, -1)]:
                if a > start:
                    pieces.append(
                        Segment(start, a - 1, team, "goalkeeper", share, "position", seg.samples)
                    )
                    kept.append((start, a - 1, t))
                if b >= a:
                    pieces.append(_span(seg, a, b))
                start = b + 1
            segments = result[t].segments
            i = next(n for n, x in enumerate(segments) if x is seg)
            result[t].segments = _merge_segments([*segments[:i], *pieces, *segments[i + 1 :]])


def _merge_segments(segments: list[Segment]) -> list[Segment]:
    """Neighbours of one class from one source become one segment."""
    merged: list[Segment] = []
    for s in segments:
        if merged and (merged[-1].key, merged[-1].source) == (s.key, s.source):
            last_one = merged[-1]
            merged[-1] = Segment(
                last_one.start,
                s.end,
                s.team,
                s.role,
                max(last_one.confidence, s.confidence),
                s.source,
                last_one.samples + s.samples,
            )
        else:
            merged.append(s)
    return merged


def _limit(
    result: dict[int, TrackTeams],
    model: TeamModel,
    prototypes: dict[str, np.ndarray],
    spec: AssignSpec,
) -> list[Conflict]:
    """Keep the limited classes within their limits (step 5 of the module docstring);
    changes ``result``'s segments, returns the conflicts."""
    limits = {k: n for k, n in spec.limits().items() if k in prototypes}
    if not limits:
        return []
    tolerance = spec.overlap_tolerance * model.fps
    keys = list(prototypes)
    p = np.array([prototypes[k] for k in keys])
    # Where a demoted part may go: the classes without a limit.
    open_keys = [k for k in keys if k not in limits] or [OTHER]

    def fit(track_id: int, seg: Segment) -> tuple[np.ndarray | None, float]:
        """Distances of the segment's mean colour to every class, and how much better
        it fits its own class than the next one (infinite for a mark)."""
        frames = model.frames.get(track_id)
        if frames is None:
            return None, 0.0
        inside = (frames >= seg.start) & (frames <= seg.end)
        if not inside.any():
            return None, 0.0
        d = _distances(_unit(model.vectors[track_id][inside].mean(axis=0))[None], p)[0]
        if seg.source == "manual":
            return d, np.inf
        if seg.source == "carried":
            return d, 1e9  # beats the colours, not a mark
        if seg.source == "position":
            return d, 1e8  # beats the colours, not a mark or a carried class
        own = d[keys.index(seg.key)]
        others = np.delete(d, keys.index(seg.key))
        margin = float(others.min() - own) if len(others) else 0.0
        return d, margin * min(1.0, inside.sum() / spec.fit_samples)

    conflicts: list[Conflict] = []
    replaced: dict[int, list[tuple[Segment, list[Segment]]]] = {}
    for key, limit in limits.items():
        claims = []
        for t, track in result.items():
            for seg in track.segments:
                if seg.key == key:
                    d, strength = fit(t, seg)
                    claims.append((strength, seg.end - seg.start, t, seg, d))
        claims.sort(key=lambda c: (c[0], c[1]), reverse=True)
        kept: list[tuple[int, int, int]] = []  # (start, end, track)
        for _strength, _length, t, seg, d in claims:
            blocked = _blocked(seg.start, seg.end, kept, limit)
            blocked = [(a, b, w) for a, b, w in blocked if b - a + 1 > tolerance]
            if not blocked or seg.source == "manual":
                kept.append((seg.start, seg.end, t))
                continue
            given = (
                OTHER
                if d is None
                else open_keys[int(np.argmin([d[keys.index(k)] for k in open_keys]))]
            )
            team, role = CLASSES[given]
            pieces: list[Segment] = []
            start = seg.start
            for a, b, w in blocked:
                if a > start:
                    pieces.append(_span(seg, start, a - 1))
                    kept.append((start, a - 1, t))
                pieces.append(Segment(a, b, team, role, 0.5, "auto", seg.samples))
                conflicts.append(Conflict(key, a, b, w, t, given))
                start = b + 1
            if start <= seg.end:
                pieces.append(_span(seg, start, seg.end))
                kept.append((start, seg.end, t))
            replaced.setdefault(t, []).append((seg, pieces))
    for t, changes in replaced.items():
        track = result[t]
        segments = list(track.segments)
        for old, pieces in changes:
            i = next(n for n, s in enumerate(segments) if s is old)
            segments[i : i + 1] = pieces
        track.segments = _merge_segments(segments)
    conflicts.sort(key=lambda c: (c.start, c.key))
    return conflicts


def _span(seg: Segment, start: int, end: int) -> Segment:
    return Segment(start, end, seg.team, seg.role, seg.confidence, seg.source, seg.samples)


def _blocked(
    start: int, end: int, kept: list[tuple[int, int, int]], limit: int
) -> list[tuple[int, int, int]]:
    """The parts of ``start..end`` where ``limit`` kept spans already overlap, merged,
    each with one of the tracks that hold it."""
    events: list[tuple[int, int, int]] = []
    for a, b, t in kept:
        a, b = max(a, start), min(b, end)
        if a <= b:
            events.append((a, 1, t))
            events.append((b + 1, -1, t))
    if not events:
        return []
    events.sort()
    out: list[list[int]] = []
    active: dict[int, int] = {}
    i = 0
    while i < len(events):
        x = events[i][0]
        while i < len(events) and events[i][0] == x:
            _, delta, t = events[i]
            active[t] = active.get(t, 0) + delta
            if active[t] == 0:
                del active[t]
            i += 1
        nxt = events[i][0] if i < len(events) else end + 1
        if len(active) >= limit and x <= end:
            holder = next(iter(active))
            if out and out[-1][1] == x - 1 and out[-1][2] == holder:
                out[-1][1] = nxt - 1
            else:
                out.append([x, nxt - 1, holder])
    return [(a, min(b, end), t) for a, b, t in out]


def _main_colors(model: TeamModel, tracks: Iterable[int]) -> list[tuple]:
    """The main colour of every sample of ``tracks``: a white collar or a highlight is
    small but tightly bunched, and would outweigh a green shirt spread out by light."""
    return [
        (*max(cs, key=lambda c: c[3])[:3], 1.0)
        for t in tracks
        for cs in model.colors.get(t, [])
        if len(cs)
    ]


def track_color(model: TeamModel, track_id: int) -> str | None:
    """The typical shirt colour of one track (``#rrggbb``), as a class's: a player in a
    clear stretch of the video shows a team's kit better than all of them together,
    when fog or low sun washed some stretches out."""
    return _class_color(_main_colors(model, [track_id]))


def _class_color(colors: list) -> str | None:
    """The typical shirt colour of a class: the median, per CIELAB channel, of its
    members' samples' main colours. Not the densest colour: a light kit washed out by
    the sun spreads over many shades, and its palest ones bunch up close to white."""
    if not colors:
        return None
    lab = np.asarray(colors, np.float64).reshape(-1, 4)[:, :3]
    return lab_hex(np.median(lab, axis=0))


CSV_FIELDS = [
    "track_id",
    "start_frame",
    "end_frame",
    "start",
    "end",
    "team",
    "role",
    "confidence",
    "source",
    "samples",
]


def write_csv(assignment: TeamAssignment, out, fps: float | None = None) -> int:
    """Every track segment as CSV (times in seconds from the frame numbers and ``fps``,
    empty without it); the row count."""
    import csv

    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(CSV_FIELDS)
    n = 0
    for t in sorted(assignment.tracks):
        for s in assignment.tracks[t].segments:
            writer.writerow(
                [
                    t,
                    s.start,
                    s.end,
                    f"{s.start / fps:.3f}" if fps else "",
                    f"{s.end / fps:.3f}" if fps else "",
                    "" if s.team is None else s.team,
                    s.role or "",
                    f"{s.confidence:.2f}",
                    s.source,
                    s.samples,
                ]
            )
            n += 1
    return n


# -- loading ----------------------------------------------------------------------------------


def marks_for_analysis(analysis: str | os.PathLike[str]):
    """The team marks and team names of the video an analysis belongs to (from its
    annotations file): ``(marks, teams, annotations path or None)``."""
    from openpitch.core.schema.analysis import read_header, video_candidates
    from openpitch.core.schema.annotations import Annotations, find_annotations

    header = read_header(analysis)
    if header is None:
        raise ValueError(f"{analysis}: not an analysis file")
    content_hash = header.video.content_hash
    found = None
    for video in video_candidates(analysis, header):
        found = find_annotations(content_hash, video)
        if found is not None:
            break
    if found is None:
        found = find_annotations(content_hash)
    if found is None:
        return [], [], None
    annotations = Annotations.load(found)
    if annotations.header.video.content_hash != content_hash:
        return [], [], None
    view = annotations.view(header.view.id)
    return annotations.team_marks(header.view.id), (view.teams if view else []), found


def model_for_analysis(
    analysis: str | os.PathLike[str],
    *,
    colors: str | os.PathLike[str] | None = None,
    frames: Iterable | None = None,
) -> TeamModel:
    """The ``TeamModel`` of a tracked analysis: its colour samples (``colors``, by default
    found next to it) and its tracks (``frames``: its frame records if already loaded).
    Raises ``ValueError`` when there are no colour samples of its detection run."""
    from openpitch.core.schema.analysis import iter_records, read_header
    from openpitch.core.schema.colors import Colors
    from openpitch.core.teams.sample import detection_run, find_colors

    analysis = Path(analysis)
    header = read_header(analysis)
    if header is None:
        raise ValueError(f"{analysis}: not an analysis file")
    if colors is None:
        colors = find_colors(analysis)
        if colors is None:
            raise ValueError(f"{analysis}: no colour samples: openpitch teams sample")
    loaded = Colors.load(colors)
    if loaded.header.detections.digest != detection_run(analysis, header).digest:
        raise ValueError(f"{colors}: colour samples of another detection run")
    index = TrackIndex.build(frames if frames is not None else iter_records(analysis))
    samples = {f: r.samples for f, r in loaded.frames.items()}
    from openpitch.core.schema.annotations import periods_for_analysis

    return TeamModel(
        index,
        samples,
        fps=header.video.fps_nominal or 30.0,
        projector=_projector(analysis),
        periods=periods_for_analysis(analysis),
    )


def _projector(analysis: Path):
    """The calibrated pitch of an analysis's video, or None (not calibrated)."""
    from openpitch.core.pitch.project import projector_for_analysis

    try:
        return projector_for_analysis(analysis)
    except Exception:  # no calibration, no annotations: no pitch
        return None


def teams_for_analysis(
    analysis: str | os.PathLike[str],
    *,
    colors: str | os.PathLike[str] | None = None,
    marks: list | None = None,
    spec: AssignSpec | None = None,
    frames: Iterable | None = None,
) -> TeamAssignment:
    """The team assignment of a tracked analysis (``model_for_analysis``), with the marks
    of its video (``marks``, by default from the annotations file)."""
    model = model_for_analysis(analysis, colors=colors, frames=frames)
    if marks is None:
        marks, _, _ = marks_for_analysis(analysis)
    return model.assign(marks, spec)


@dataclass(frozen=True)
class Moment:
    """Conflicts close together in time: one place to look at and mark."""

    start: int
    end: int
    conflicts: tuple[Conflict, ...]


def conflict_moments(conflicts: list[Conflict], gap: int) -> list[Moment]:
    """``conflicts`` grouped into moments: those starting within ``gap`` frames of the
    previous one's end belong together."""
    moments: list[list] = []
    for c in sorted(conflicts, key=lambda c: c.start):
        if moments and c.start <= moments[-1][1] + gap:
            moments[-1][1] = max(moments[-1][1], c.end)
            moments[-1][2].append(c)
        else:
            moments.append([c.start, c.end, [c]])
    return [Moment(a, b, tuple(cs)) for a, b, cs in moments]


def nearest_frame(frames: list[int], frame: int) -> int:
    """The analyzed frame nearest ``frame`` (``frames`` sorted)."""
    i = bisect.bisect_left(frames, frame)
    candidates = [frames[j] for j in (i - 1, i) if 0 <= j < len(frames)]
    return min(candidates, key=lambda f: abs(f - frame))
