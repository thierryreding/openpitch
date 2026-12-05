# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoothed pitch positions, per track segment (docs/decisions/0023; docs/design/
pipeline.md, "Smoothed positions").

Raw positions jitter with their box's bottom, by a metre or more on the far side of the
pitch. A constant-velocity Kalman filter and a Rauch-Tung-Striebel smoother, stepped by
pts, take each detection with its own noise: its pixel error times the calibration's
meters per pixel at that point (``Position.jacobian``). Derived on load, never stored.

Segments are smoothed in windows of a fixed length that overlap, all windows at once in
NumPy: a half's million detections take seconds, not minutes, with no loop per track.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np


@dataclass(frozen=True)
class SmoothSpec:
    #: Process noise: white acceleration (m/s^2 over a second) of people and the ball.
    accel: float = 3.0
    ball_accel: float = 40.0
    #: A detection's error in pixels: a floor plus a share of its box's height.
    pixel_error: float = 1.0
    box_error: float = 0.02
    #: Least error in meters, whatever the calibration says.
    floor: float = 0.05
    #: A gap longer than this (seconds) ends a segment.
    max_gap: float = 1.0
    #: A detection further than this many standard deviations from the prediction is
    #: skipped (a wrong box, an identity switch).
    gate: float = 4.0
    #: Windows: detections per window, and how many at each end overlap the neighbour.
    window: int = 512
    overlap: int = 64
    #: Windows smoothed at once (bounds the memory: about 50 MB at 256 x 512).
    batch: int = 256


@dataclass
class SmoothTrack:
    """A smoothed segment of one track: one person (or the ball), no gap longer than
    ``SmoothSpec.max_gap``."""

    track_id: int | None
    cls: str
    team: int | None
    role: str | None
    #: Seconds (pts times the time base), increasing.
    t: np.ndarray
    #: Raw and smoothed positions (meters), velocity (m/s), ``(N, 2)``.
    raw: np.ndarray
    xy: np.ndarray
    v: np.ndarray
    #: Detections the filter took (False: skipped by the gate).
    inlier: np.ndarray = field(repr=False)

    @property
    def start(self) -> float:
        return float(self.t[0])

    @property
    def end(self) -> float:
        return float(self.t[-1])

    def at(self, times: np.ndarray) -> np.ndarray:
        """Smoothed positions ``(M, 2)`` at ``times`` (seconds), linear between
        detections, NaN outside the segment."""
        times = np.asarray(times, np.float64)
        out = np.full((len(times), 2), np.nan)
        inside = (times >= self.t[0]) & (times <= self.t[-1])
        if inside.any():
            for axis in (0, 1):
                out[inside, axis] = np.interp(times[inside], self.t, self.xy[:, axis])
        return out

    def distance(self, smoothed: bool = True) -> float:
        """Path length (meters) of the smoothed (or raw) positions."""
        p = self.xy if smoothed else self.raw
        return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


def measurement_cov(
    jacobian: np.ndarray, box_height: np.ndarray, spec: SmoothSpec | None = None
) -> np.ndarray:
    """Covariances ``(N, 2, 2)`` (m^2) of positions from their meters per pixel
    ``(N, 2, 2)`` and box heights ``(N,)``: ``J diag(s^2) J^T`` plus the floor."""
    spec = spec or SmoothSpec()
    j = np.asarray(jacobian, np.float64).reshape(-1, 2, 2)
    h = np.nan_to_num(np.asarray(box_height, np.float64).reshape(-1), nan=0.0)
    s = spec.pixel_error + spec.box_error * h
    cov = np.einsum("nij,nkj->nik", j, j) * (s * s)[:, None, None]
    cov[:, 0, 0] += spec.floor**2
    cov[:, 1, 1] += spec.floor**2
    return cov


def _windows(n: int, window: int, overlap: int) -> list[tuple[int, int, int, int]]:
    """Windows of ``n`` samples: (start, end, keep_from, keep_to), end exclusive."""
    if n <= window:
        return [(0, n, 0, n)]
    step = window - 2 * overlap
    out = []
    start = 0
    while True:
        end = min(start + window, n)
        last = end == n
        out.append((start, end, 0 if start == 0 else start + overlap, n if last else end - overlap))
        if last:
            return out
        start += step


def _rts(
    dt: np.ndarray, z: np.ndarray, r: np.ndarray, valid: np.ndarray, q: np.ndarray, gate: float
) -> tuple[np.ndarray, np.ndarray]:
    """Kalman filter and RTS smoother over a batch of windows.

    ``dt`` (K, W) seconds since the previous sample (0 at padding), ``z`` (K, W, 2),
    ``r`` (K, W, 2, 2), ``valid`` (K, W), ``q`` (K,) acceleration density. Returns the
    smoothed states (K, W, 4) and which samples were taken (K, W)."""
    k_, w_ = dt.shape
    xf = np.zeros((k_, w_, 4))
    pf = np.zeros((k_, w_, 4, 4))
    xp = np.zeros((k_, w_, 4))
    pp = np.zeros((k_, w_, 4, 4))
    taken = np.zeros((k_, w_), bool)
    eye2 = np.eye(2)
    x = np.zeros((k_, 4))
    x[:, :2] = z[:, 0]
    p = np.zeros((k_, 4, 4))
    p[:, :2, :2] = r[:, 0]
    p[:, 2, 2] = p[:, 3, 3] = 25.0
    xp[:, 0], pp[:, 0], xf[:, 0], pf[:, 0] = x, p, x, p
    taken[:, 0] = valid[:, 0]
    gate2 = gate * gate
    for i in range(1, w_):
        d = dt[:, i]
        # Predict: x' = F x, P' = F P F^T + Q (white acceleration).
        xn = x.copy()
        xn[:, :2] += x[:, 2:] * d[:, None]
        f = np.broadcast_to(np.eye(4), (k_, 4, 4)).copy()
        f[:, 0, 2] = f[:, 1, 3] = d
        pn = f @ p @ f.transpose(0, 2, 1)
        qd = q * d
        pn[:, 0, 0] += qd * d * d / 3
        pn[:, 1, 1] += qd * d * d / 3
        pn[:, 0, 2] += qd * d / 2
        pn[:, 2, 0] += qd * d / 2
        pn[:, 1, 3] += qd * d / 2
        pn[:, 3, 1] += qd * d / 2
        pn[:, 2, 2] += qd
        pn[:, 3, 3] += qd
        xp[:, i], pp[:, i] = xn, pn
        # Update with the detection, unless it is too far for its noise.
        s = pn[:, :2, :2] + r[:, i]
        s_inv = np.linalg.inv(s + 1e-12 * eye2)
        y = z[:, i] - xn[:, :2]
        d2 = np.einsum("ki,kij,kj->k", y, s_inv, y)
        ok = valid[:, i] & (d2 < gate2)
        gain = pn[:, :, :2] @ s_inv
        x = xn + np.where(ok[:, None], np.einsum("kij,kj->ki", gain, y), 0.0)
        p = pn - np.where(ok[:, None, None], gain @ pn[:, :2, :], 0.0)
        xf[:, i], pf[:, i], taken[:, i] = x, p, ok
    xs = xf.copy()
    for i in range(w_ - 2, -1, -1):
        d = dt[:, i + 1]
        f = np.broadcast_to(np.eye(4), (k_, 4, 4)).copy()
        f[:, 0, 2] = f[:, 1, 3] = d
        # C = P F^T P'^-1, solved as P'^T C^T = F P^T (P' is symmetric).
        c = np.linalg.solve(pp[:, i + 1], f @ pf[:, i]).transpose(0, 2, 1)
        xs[:, i] = xf[:, i] + np.einsum("kij,kj->ki", c, xs[:, i + 1] - xp[:, i + 1])
    return xs, taken


def smooth_many(
    items: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    spec: SmoothSpec | None = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Smooth segments ``(t, xy, cov, accel)``: times (N,) in seconds, increasing;
    positions (N, 2); covariances (N, 2, 2); acceleration (m/s^2). Returns per segment
    the smoothed positions (N, 2), velocities (N, 2) and which detections were taken."""
    spec = spec or SmoothSpec()
    w = spec.window
    jobs = []  # (item, start, end, keep_from, keep_to)
    for n, (t, _, _, _) in enumerate(items):
        for start, end, a, b in _windows(len(t), w, spec.overlap):
            jobs.append((n, start, end, a, b))
    out = [
        (np.empty((len(t), 2)), np.empty((len(t), 2)), np.empty(len(t), bool))
        for t, _, _, _ in items
    ]
    for first in range(0, len(jobs), spec.batch):
        chunk = jobs[first : first + spec.batch]
        width = max(end - start for _, start, end, _, _ in chunk)
        k = len(chunk)
        dt = np.zeros((k, width))
        z = np.zeros((k, width, 2))
        r = np.broadcast_to(np.eye(2), (k, width, 2, 2)).copy()
        valid = np.zeros((k, width), bool)
        q = np.empty(k)
        for row, (n, start, end, _, _) in enumerate(chunk):
            t, xy, cov, accel = items[n]
            m = end - start
            dt[row, 1:m] = np.diff(t[start:end])
            z[row, :m] = xy[start:end]
            r[row, :m] = cov[start:end]
            valid[row, :m] = True
            z[row, m:] = xy[end - 1]
            q[row] = accel * accel
        xs, taken = _rts(dt, z, r, valid, q, spec.gate)
        for row, (n, start, _, a, b) in enumerate(chunk):
            pos, vel, ok = out[n]
            pos[a:b] = xs[row, a - start : b - start, :2]
            vel[a:b] = xs[row, a - start : b - start, 2:]
            ok[a:b] = taken[row, a - start : b - start]
    return out


def smooth(
    t: np.ndarray,
    xy: np.ndarray,
    cov: np.ndarray,
    accel: float | None = None,
    spec: SmoothSpec | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One segment (see ``smooth_many``)."""
    spec = spec or SmoothSpec()
    item = (
        np.asarray(t, np.float64),
        np.asarray(xy, np.float64),
        np.asarray(cov, np.float64),
        spec.accel if accel is None else accel,
    )
    return smooth_many([item], spec)[0]


def _split(t: np.ndarray, keys: list, max_gap: float) -> list[tuple[int, int]]:
    """Runs [a, b) of one key without a gap longer than ``max_gap``."""
    out = []
    a = 0
    for i in range(1, len(t) + 1):
        if i == len(t) or keys[i] != keys[a] or t[i] - t[i - 1] > max_gap:
            out.append((a, i))
            a = i
    return out


def smooth_positions(
    rows: Iterable, time_base: Fraction | float, spec: SmoothSpec | None = None
) -> list[SmoothTrack]:
    """Smoothed segments of tracked positions (``openpitch.core.pitch.project.Position``,
    with ``jacobian``; others get the floor as their error). A segment ends where its
    track ends, where its class (cls, team, role) changes, and at a gap longer than
    ``spec.max_gap``. Positions off the ground and untracked detections are left out."""
    spec = spec or SmoothSpec()
    tb = float(time_base)
    by_track: dict[int, list] = {}
    for p in rows:
        if p.track_id is None or not p.valid:
            continue
        by_track.setdefault(p.track_id, []).append(p)
    items = []
    meta = []
    nan_j = (np.nan,) * 4
    for track_id, ps in by_track.items():
        ps.sort(key=lambda p: p.pts)
        t = np.array([p.pts for p in ps], np.float64) * tb
        # Two detections of one track at one time (should not happen): keep the first.
        keep = np.concatenate([[True], np.diff(t) > 0])
        ps = [p for p, k in zip(ps, keep, strict=True) if k]
        t = t[keep]
        xy = np.array([(p.x, p.y) for p in ps], np.float64)
        jac = np.array([p.jacobian or nan_j for p in ps], np.float64).reshape(-1, 2, 2)
        h = np.array([p.box_height or 0.0 for p in ps], np.float64)
        cov = measurement_cov(np.nan_to_num(jac, nan=0.0), h, spec)
        keys = [(p.cls, p.team, p.role) for p in ps]
        for a, b in _split(t, keys, spec.max_gap):
            cls, team, role = keys[a]
            accel = spec.ball_accel if cls == "ball" else spec.accel
            items.append((t[a:b], xy[a:b], cov[a:b], accel))
            meta.append((track_id, cls, team, role))
    smoothed = smooth_many(items, spec)
    return [
        SmoothTrack(track_id, cls, team, role, t, xy, s, v, ok)
        for (track_id, cls, team, role), (t, xy, _, _), (s, v, ok) in zip(
            meta, items, smoothed, strict=True
        )
    ]


@dataclass
class SmoothedTracks:
    """The smoothed segments of a whole analysis, by track, for looking up where a
    tracked person was at a time (Studio's pitch view)."""

    #: Per track id: its segments' times (seconds) and smoothed positions (meters).
    segments: dict[int, list[tuple[np.ndarray, np.ndarray]]]

    @classmethod
    def of(cls, tracks: Iterable[SmoothTrack]) -> SmoothedTracks:
        segments: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
        for track in tracks:
            if track.track_id is not None:
                segments.setdefault(track.track_id, []).append((track.t, track.xy))
        for parts in segments.values():
            parts.sort(key=lambda part: part[0][0])
        return cls(segments)

    def at(self, track_id: int | None, t: float) -> tuple[float, float] | None:
        """The smoothed position of ``track_id`` at ``t`` (seconds), linear between its
        detections; None outside its segments."""
        for times, xy in self.segments.get(track_id, ()) if track_id is not None else ():
            if times[0] <= t <= times[-1]:
                i = int(np.searchsorted(times, t))
                if i < len(times) and times[i] == t:
                    return float(xy[i, 0]), float(xy[i, 1])
                w = (t - times[i - 1]) / (times[i] - times[i - 1])
                p = xy[i - 1] * (1 - w) + xy[i] * w
                return float(p[0]), float(p[1])
        return None


def smooth_job(
    analysis: str,
    calibration,
    dims,
    motion: str | None = None,
    field=None,
    *,
    spec: SmoothSpec | None = None,
    progress=None,
    cancel=None,
) -> SmoothedTracks:
    """Every track of a tracked analysis smoothed, as a job (``openpitch.core.jobs``),
    with the calibration, pitch and field given (Studio's, which may be newer than the
    saved ones; ``field``: the pitch played on, docs/decisions/0024) and the motion file
    ``motion`` (None: the camera does not move). Segments end
    at track ends and gaps only: teams are left to the caller, so marks do not need it
    again."""
    from openpitch.core.jobs import checked_progress
    from openpitch.core.pitch.project import Projector, positions
    from openpitch.core.schema.analysis import read_header
    from openpitch.core.schema.motion import MotionTrack

    header = read_header(analysis)
    if header is None:
        raise ValueError(f"{analysis}: not an analysis file")
    track = MotionTrack.load(motion) if motion else None
    projector = Projector(calibration, dims, track, field=field)
    rows = positions(analysis, projector, checked_progress(progress, cancel), jacobian=True)
    tracks = smooth_positions(rows, Fraction(header.video.time_base), spec)
    return SmoothedTracks.of(tracks)
