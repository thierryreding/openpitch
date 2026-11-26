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
    "r": (None, "referee"),
    "o": (None, "other"),
}
OTHER = "o"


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
    #: "auto", "manual" (a mark) or "none" (nothing to go by).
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


@dataclass
class TeamAssignment:
    classes: dict[str, ClassInfo]
    tracks: dict[int, TrackTeams]
    marks: list[MarkResult]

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

    @classmethod
    def build(cls, frames: Iterable) -> TrackIndex:
        """From analysis ``Frame`` records in frame order (an ``Analysis``'s frames or
        ``iter_records``)."""
        order: list[int] = []
        people: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        spans: dict[int, list[int]] = {}
        for record in frames:
            if getattr(record, "type", None) != "frame":
                continue
            f = record.frame
            order.append(f)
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
        return cls(order, people, spans)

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

    def __init__(self, index: TrackIndex, samples: dict[int, list], fps: float = 30.0) -> None:
        """``samples``: frame -> colour samples (``openpitch.core.schema.colors.Sample``)
        of that frame; ``fps``: frames per second (for the mark window)."""
        self.index = index
        self.fps = fps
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
        if track_id is None or track_id not in vectors:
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
        # Neighbours of one class from one source become one segment.
        merged: list[Segment] = []
        for s in new:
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
        track.segments = merged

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
        colors = [c for t in tracks for cs in model.colors.get(t, []) for c in cs]
        classes[key] = ClassInfo(key, team, role, _class_color(colors), len(tracks), n_marks)
    return TeamAssignment(classes, result, mark_results)


def _class_color(colors: list) -> str | None:
    """The most common shirt colour of a class: the densest of its members' dominant
    colours (weighted), averaged with its neighbours."""
    if not colors:
        return None
    c = np.asarray(colors, np.float64).reshape(-1, 4)
    if len(c) > 1500:
        c = c[np.linspace(0, len(c) - 1, 1500).astype(int)]
    lab, w = c[:, :3], c[:, 3]
    d = _distances(lab, lab)
    density = (w[None] * (d < 12)).sum(axis=1)
    near = d[int(np.argmax(density))] < 12
    return lab_hex((lab[near] * w[near, None]).sum(axis=0) / w[near].sum())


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
    return TeamModel(index, samples, fps=header.video.fps_nominal or 30.0)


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


def nearest_frame(frames: list[int], frame: int) -> int:
    """The analyzed frame nearest ``frame`` (``frames`` sorted)."""
    i = bisect.bisect_left(frames, frame)
    candidates = [frames[j] for j in (i - 1, i) if 0 <= j < len(frames)]
    return min(candidates, key=lambda f: abs(f - frame))
