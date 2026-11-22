# SPDX-License-Identifier: GPL-3.0-or-later
"""Multi-object tracking by detection, after ByteTrack (Zhang et al., ECCV 2022).

Each track has a constant-velocity Kalman filter over the box (center x, center y,
aspect ratio, height and their velocities). Per frame:
1. Predict every track.
2. Match confident detections (score >= ``high``) to tracked and recently lost tracks
   by IoU.
3. Match the remaining confirmed tracks, lost ones too, to the low-score detections
   (``low`` .. ``high``): the ByteTrack idea, which keeps players through occlusions
   where the detector's confidence drops instead of losing them. Original ByteTrack
   leaves lost tracks out of this round; then a distant player, who often scores below
   ``high`` for a while, could only get their track back from a confident detection.
4. Unmatched confident detections (score >= ``new``) start new tracks, which are
   confirmed after ``confirm`` frames in a row (or at once in the first frame).
5. Tracks unmatched for longer than ``lost_for`` seconds are removed.

Matching is an optimal assignment (Hungarian method, in NumPy: no SciPy) on a buffered
IoU: both boxes are enlarged by ``iou_buffer`` of their size before the IoU is taken
(after C-BIoU, Yang et al., WACV 2023), which keeps matches through jittery boxes and
irregular motion. A lost track is also compared by its last observed box, and the better
overlap counts (after OC-SORT, Cao et al., CVPR 2023): its prediction runs on with the
last velocity while the player may have stopped. On the synthetic benchmark
(docs/design/pipeline.md) optimal assignment on buffered IoU cut id switches from 49 to
40 per minute and raised IDF1 from 0.86 to 0.90 against greedy plain IoU. Pure NumPy,
so tracking runs on a coach laptop from a detection file.

Frame gaps (a detection run with a stride) are given as ``dt`` in frames, so the motion
model stays in frames of the video; ``fps`` turns ``lost_for`` into frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict


class TrackerSpec(BaseModel):
    """Tracker settings. Recorded in the analysis header's ``params``."""

    model_config = ConfigDict(frozen=True)

    #: Detections at least this confident are matched first and can start tracks.
    high: float = 0.5
    #: Detections below this are ignored.
    low: float = 0.1
    #: Minimum score to start a new track.
    new: float = 0.6
    #: Minimum IoU for a match (first round, against predicted boxes).
    match_iou: float = 0.2
    #: Minimum IoU in the second (low-score) round.
    low_iou: float = 0.5
    #: Seconds a lost track is kept for re-identification by position. People standing
    #: close together hide each other for longer than a player running past someone:
    #: on real footage before a kick-off, 0.5 s gave 349 tracks for about 42 people in
    #: 100 s, 2 s gave 220 (docs/design/pipeline.md).
    lost_for: float = 2.0
    #: Frames in a row a new track must be matched before it gets an id.
    confirm: int = 2
    #: Boxes are enlarged by this share of their width and height for matching.
    iou_buffer: float = 0.3


# -- Kalman filter --------------------------------------------------------------------
# State: x, y, a, h, vx, vy, va, vh (box center, aspect w/h, height). Noise scales with
# the box height, as in SORT/ByteTrack (pixel noise grows with apparent size).

_STD_POS = 1.0 / 20
_STD_VEL = 1.0 / 160


def _xyah(box: np.ndarray) -> np.ndarray:
    w, h = box[2] - box[0], box[3] - box[1]
    return np.array([box[0] + w / 2, box[1] + h / 2, w / max(h, 1e-6), h], np.float64)


def _box(state: np.ndarray) -> np.ndarray:
    x, y, a, h = state[:4]
    w = a * h
    return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])


@dataclass
class _Kalman:
    mean: np.ndarray
    cov: np.ndarray

    @classmethod
    def start(cls, box: np.ndarray) -> _Kalman:
        m = _xyah(box)
        h = m[3]
        std = [2 * _STD_POS * h, 2 * _STD_POS * h, 1e-2, 2 * _STD_POS * h]
        std += [10 * _STD_VEL * h, 10 * _STD_VEL * h, 1e-5, 10 * _STD_VEL * h]
        return cls(np.r_[m, np.zeros(4)], np.diag(np.square(std)))

    def predict(self, dt: float) -> None:
        f = np.eye(8)
        f[:4, 4:] = np.eye(4) * dt
        h = self.mean[3]
        std = [_STD_POS * h, _STD_POS * h, 1e-2, _STD_POS * h]
        std += [_STD_VEL * h, _STD_VEL * h, 1e-5, _STD_VEL * h]
        q = np.diag(np.square(std)) * dt
        self.mean = f @ self.mean
        self.cov = f @ self.cov @ f.T + q

    def update(self, box: np.ndarray) -> None:
        z = _xyah(box)
        h = self.mean[3]
        r = np.diag(np.square([_STD_POS * h, _STD_POS * h, 1e-1, _STD_POS * h]))
        hm = np.eye(4, 8)
        s = hm @ self.cov @ hm.T + r
        k = np.linalg.solve(s.T, (self.cov @ hm.T).T).T
        self.mean = self.mean + k @ (z - hm @ self.mean)
        self.cov = (np.eye(8) - k @ hm) @ self.cov


# -- tracks ---------------------------------------------------------------------------


@dataclass
class _Track:
    kf: _Kalman
    score: float
    cls: str
    hits: int = 1
    #: Frames since the last match.
    missed: float = 0.0
    id: int | None = None  # set once confirmed
    #: The last matched detection's box.
    seen: np.ndarray | None = None

    @property
    def box(self) -> np.ndarray:
        return _box(self.kf.mean)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in ``a`` (N, 4) with every box in ``b`` (M, 4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def buffered(boxes: np.ndarray, share: float) -> np.ndarray:
    """``boxes`` (N, 4) enlarged by ``share`` of their width and height on each side."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    if share == 0:
        return boxes
    w = (boxes[:, 2] - boxes[:, 0]) * share
    h = (boxes[:, 3] - boxes[:, 1]) * share
    return boxes + np.stack([-w, -h, w, h], axis=1)


def optimal_match(iou: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """Pairs (row, column) maximizing the total IoU, each row and column used once, pairs
    below ``threshold`` left out (Hungarian method, O(n^3), vectorized per row)."""
    rows, cols = iou.shape
    if rows == 0 or cols == 0:
        return []
    n = max(rows, cols)
    cost = np.ones((n, n))
    cost[:rows, :cols] = 1.0 - np.where(iou >= threshold, iou, 0.0)
    # Potentials u (rows), v (columns); p[j]: row assigned to column j (1-based, 0: none).
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    p = np.zeros(n + 1, np.int64)
    way = np.zeros(n + 1, np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf)
        used = np.zeros(n + 1, bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            free = ~used[1:]
            reduced = cost[i0 - 1] - u[i0] - v[1:]
            better = free & (reduced < minv[1:])
            minv[1:][better] = reduced[better]
            way[1:][better] = j0
            candidates = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(candidates)) + 1
            delta = candidates[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[~used] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    pairs = []
    for j in range(1, cols + 1):
        i = int(p[j])
        if 0 < i <= rows and iou[i - 1, j - 1] >= threshold:
            pairs.append((i - 1, j - 1))
    return sorted(pairs)


def greedy_match(iou: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """Pairs (row, column) by descending IoU, each row and column used once."""
    if iou.size == 0:
        return []
    rows, cols = np.nonzero(iou >= threshold)
    order = np.argsort(-iou[rows, cols], kind="stable")
    used_r, used_c, pairs = set(), set(), []
    for i in order:
        r, c = int(rows[i]), int(cols[i])
        if r not in used_r and c not in used_c:
            used_r.add(r)
            used_c.add(c)
            pairs.append((r, c))
    return pairs


class ByteTracker:
    """Online tracker: call ``update`` once per analyzed frame, in order."""

    def __init__(
        self, spec: TrackerSpec | None = None, first_id: int = 1, fps: float = 30.0
    ) -> None:
        self.spec = spec or TrackerSpec()
        #: Frames a lost track is kept.
        self.max_missed = self.spec.lost_for * fps
        self.tracks: list[_Track] = []
        self._next_id = first_id
        self._frames = 0

    def update(
        self, boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, dt: float = 1.0
    ) -> np.ndarray:
        """Track one frame. Returns a track id per detection (0: not tracked)."""
        spec = self.spec
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
        scores = np.asarray(scores, np.float64)
        ids = np.zeros(len(boxes), np.int64)
        first = self._frames == 0
        self._frames += 1

        for t in self.tracks:
            t.kf.predict(dt)

        high = np.flatnonzero(scores >= spec.high)
        low = np.flatnonzero((scores >= spec.low) & (scores < spec.high))
        matched_det: dict[int, _Track] = {}  # detection -> its track
        matched_trk: set[int] = set()

        def assign(track_idx: list[int], det_idx: np.ndarray, threshold: float) -> None:
            if not track_idx or len(det_idx) == 0:
                return
            pred = np.array([self.tracks[i].box for i in track_idx])
            dets = buffered(boxes[det_idx], spec.iou_buffer)
            iou = iou_matrix(buffered(pred, spec.iou_buffer), dets)
            # A lost track's prediction drifts with its last velocity: also compare its
            # last observed box (after OC-SORT), and take the better overlap.
            lost = [r for r, i in enumerate(track_idx) if self.tracks[i].missed > 0]
            if lost:
                seen = np.array([self.tracks[track_idx[r]].seen for r in lost])
                iou[lost] = np.maximum(iou[lost], iou_matrix(buffered(seen, spec.iou_buffer), dets))
            # Never match across classes.
            same = np.array(
                [[self.tracks[i].cls == classes[d] for d in det_idx] for i in track_idx]
            )
            for r, c in optimal_match(np.where(same, iou, 0.0), threshold):
                track, det = self.tracks[track_idx[r]], int(det_idx[c])
                track.kf.update(boxes[det])
                track.seen = boxes[det]
                track.score, track.missed = float(scores[det]), 0.0
                track.hits += 1
                matched_trk.add(track_idx[r])
                matched_det[det] = track

        # 1. Confident detections against all tracks (tracked, lost and tentative).
        assign(list(range(len(self.tracks))), high, spec.match_iou)
        # 2. Low-score detections against confirmed tracks still unmatched, lost ones too:
        #    a distant player often scores below ``high`` for a while, and would otherwise
        #    only get their track back from a confident detection.
        rest = [i for i, t in enumerate(self.tracks) if i not in matched_trk and t.id is not None]
        assign(rest, low, spec.low_iou)

        # Confirm, age and drop tracks.
        alive = []
        for i, t in enumerate(self.tracks):
            if i in matched_trk:
                if t.id is None and (t.hits >= spec.confirm):
                    t.id = self._next_id
                    self._next_id += 1
                alive.append(t)
            else:
                t.missed += dt
                # Tentative tracks die at the first miss; confirmed ones are kept a while.
                if t.id is not None and t.missed <= self.max_missed:
                    alive.append(t)
        self.tracks = alive

        # 3. New tracks from unmatched confident detections.
        for d in high:
            d = int(d)
            if d in matched_det or scores[d] < spec.new:
                continue
            track = _Track(
                _Kalman.start(boxes[d]), float(scores[d]), str(classes[d]), seen=boxes[d]
            )
            if first:
                track.id = self._next_id
                self._next_id += 1
            self.tracks.append(track)
            matched_det[d] = track

        # Ids of confirmed tracks, for the detections they matched in this frame.
        for d, track in matched_det.items():
            if track.id is not None:
                ids[d] = track.id
        return ids
