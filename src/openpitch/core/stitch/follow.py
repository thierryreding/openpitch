# SPDX-License-Identifier: GPL-3.0-or-later
"""Following the action: a camera path for a clip of a panorama, from its tracking
(docs/decisions/0016, docs/design/panorama.md, "Following the action").

1. **Target**, per analyzed frame, in yaw and pitch (degrees, ``panorama_to_angles``):
   the chosen ball (a tracked analysis' ball path, ``openpitch.core.track.ball``) when
   it is there with a score of at least ``ball_conf`` (also where tracking filled it
   in across a gap: such a ball has the lower score of the two detections around it);
   else, for ``ball_memory`` seconds after the ball was last seen, the players within
   ``near_ball`` degrees of where it was (their centre, weighted by score); else all
   players on the pitch (the tracked ones when the tracking had a pitch area). Frames
   with none of these keep the last target.
2. **Zoom**: the spread of those players (``spread_low`` to ``spread_high`` quantiles of
   their yaw) times ``margin``, clamped to ``min_fov``..``max_fov``.
3. **Smoothing**: on a regular grid of ``grid`` seconds, a Gaussian-weighted mean of
   the targets over about ``smooth`` seconds (sigma ``smooth / 2``), which also bridges
   gaps.
4. **Dead zone**: the camera only moves when the smoothed target leaves the middle
   ``dead_zone`` of the view (a fraction of half its width and height), and then just
   enough to keep it at the zone's edge; the fov changes only by more than
   ``fov_dead`` degrees. A second, shorter Gaussian (``ease``) rounds off the starts
   and stops this makes.
5. **Keyframes** every ``key_interval`` seconds from the clip's start to its end, each
   clamped to the panorama (``clamp_view``), stored as a suggested path (0005) whose
   generator digest is that of these settings.
"""

from __future__ import annotations

import math
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from openpitch.core.schema.analysis import Frame, Header, iter_records, read_header
from openpitch.core.schema.annotations import (
    Annotations,
    CameraKey,
    CameraPath,
    Generator,
    params_digest,
)
from openpitch.core.stitch.camerapath import layout_id
from openpitch.core.stitch.panorama import PanoramaLayout
from openpitch.core.stitch.view import View, clamp_view, panorama_to_angles

STAGE = "follow"
#: Classes that count as players (``person``: detectors that cannot tell roles apart).
PLAYERS = frozenset({"player", "goalkeeper", "person"})
BALL = "ball"


class FollowSpec(BaseModel):
    """How the camera follows the action. Recorded as the path's generator digest."""

    model_config = ConfigDict(frozen=True)

    #: Seconds between keyframes.
    key_interval: float = 0.5
    #: Seconds the targets are averaged over (Gaussian sigma: half of it).
    smooth: float = 1.0
    #: Seconds of the Gaussian that rounds off the dead zone's starts and stops.
    ease: float = 0.3
    #: Seconds between samples of the smoothed target.
    grid: float = 0.1
    #: The middle of the view, as a fraction of half its width and height, in which the
    #: target may move without moving the camera.
    dead_zone: float = 0.3
    #: Changes of the field of view (degrees) smaller than this are ignored.
    fov_dead: float = 6.0
    #: The chosen ball counts from this score up.
    ball_conf: float = 0.1
    #: Seconds after the ball was last seen during which players near it are followed.
    ball_memory: float = 2.0
    #: Players within this many degrees of the ball count as near it.
    near_ball: float = 15.0
    #: Zoom: the players' spread (between these quantiles of their yaw) times margin.
    spread_low: float = 0.1
    spread_high: float = 0.9
    margin: float = 1.4
    min_fov: float = 50.0
    max_fov: float = 90.0
    #: The rendered view's aspect ratio (for the vertical dead zone and clamping).
    width: int = 1920
    height: int = 1080


class Target(BaseModel):
    """What the camera aims at in one analyzed frame."""

    model_config = ConfigDict(frozen=True)

    pts: int
    yaw: float
    pitch: float
    #: The players' spread (degrees of yaw), None: one player or none.
    spread: float | None
    #: ``ball``, ``near`` (players near the ball's last position) or ``players``.
    kind: str


class FollowResult(BaseModel):
    #: Paths by clip (event) id.
    paths: dict[str, CameraPath] = {}
    analysis: str | None = None
    #: Analyzed frames aimed at the ball, at players near it, at all players, at nothing.
    ball: int = 0
    near: int = 0
    players: int = 0
    none: int = 0
    seconds: float = 0.0


def _angles(layout: PanoramaLayout, size, points: np.ndarray) -> np.ndarray:
    yaw, pitch = panorama_to_angles(layout, points[:, 0], points[:, 1], size)
    return np.stack([yaw, pitch], axis=1)


def _centre(boxes: np.ndarray) -> np.ndarray:
    return np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], axis=1)


def _spread(yaws: np.ndarray, spec: FollowSpec) -> float | None:
    if len(yaws) < 2:
        return None
    lo, hi = np.quantile(yaws, [spec.spread_low, spec.spread_high])
    return float(hi - lo)


def frame_targets(
    layout: PanoramaLayout,
    frames: list[Frame],
    size: tuple[int, int],
    time_base: Fraction,
    spec: FollowSpec | None = None,
    *,
    ball_chosen: bool = True,
    on_pitch_only: bool = False,
) -> list[Target | None]:
    """The target of each frame (in pts order; None: nothing to aim at yet).
    ``ball_chosen``: the analysis has a chosen ball (a tracked file), else ball
    candidates are ignored. ``on_pitch_only``: only tracked players count (the tracking
    left those outside its pitch area without an id)."""
    spec = spec or FollowSpec()
    last_ball: tuple[float, np.ndarray] | None = None
    out: list[Target | None] = []
    for frame in frames:
        t = float(frame.pts * time_base)
        dets = frame.detections
        players = [
            d for d in dets if d.cls in PLAYERS and (d.track_id is not None or not on_pitch_only)
        ]
        p_boxes = np.array([d.bbox for d in players], np.float64).reshape(-1, 4)
        p_conf = np.array([d.conf for d in players], np.float64)
        p_ang = _angles(layout, size, _centre(p_boxes)) if len(players) else np.zeros((0, 2))
        balls = (
            [
                d
                for d in dets
                if d.cls == BALL and d.track_id is not None and d.conf >= spec.ball_conf
            ]
            if ball_chosen
            else []
        )
        if balls:
            ball = max(balls, key=lambda d: d.conf)
            b = _angles(layout, size, _centre(np.array([ball.bbox], np.float64)))[0]
            last_ball = (t, b)
            near = np.hypot(*(p_ang - b).T) <= spec.near_ball if len(p_ang) else []
            spread = _spread(p_ang[near, 0], spec) if len(p_ang) else None
            out.append(Target(pts=frame.pts, yaw=b[0], pitch=b[1], spread=spread, kind="ball"))
            continue
        if len(p_ang) and last_ball is not None and t - last_ball[0] <= spec.ball_memory:
            near = np.hypot(*(p_ang - last_ball[1]).T) <= spec.near_ball
            if near.any():
                w = p_conf[near]
                c = (p_ang[near] * w[:, None]).sum(axis=0) / w.sum()
                out.append(
                    Target(
                        pts=frame.pts,
                        yaw=c[0],
                        pitch=c[1],
                        spread=_spread(p_ang[near, 0], spec),
                        kind="near",
                    )
                )
                continue
        if len(p_ang):
            w = p_conf
            c = (p_ang * w[:, None]).sum(axis=0) / w.sum()
            out.append(
                Target(
                    pts=frame.pts,
                    yaw=c[0],
                    pitch=c[1],
                    spread=_spread(p_ang[:, 0], spec),
                    kind="players",
                )
            )
            continue
        out.append(None)
    return out


def _gauss(ts: np.ndarray, xs: np.ndarray, grid: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian-weighted mean of samples ``xs`` at ``ts``, at each time of the regular
    ``grid`` (the samples are binned to it first, so a whole half costs no more than its
    length); where no sample is near, the nearest one."""
    nearest = np.interp(grid, ts, xs)
    if sigma <= 0 or len(grid) < 2:
        return nearest
    step = grid[1] - grid[0]
    bins = np.clip(np.round((ts - grid[0]) / step).astype(np.int64), 0, len(grid) - 1)
    sums = np.bincount(bins, weights=xs, minlength=len(grid))
    counts = np.bincount(bins, minlength=len(grid)).astype(np.float64)
    radius = max(1, int(math.ceil(3 * sigma / step)))
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) * step / sigma) ** 2)
    num, den = _conv(sums, k), _conv(counts, k)
    ok = den > 1e-6
    return np.where(ok, num / np.where(ok, den, 1.0), nearest)


def _conv(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    """``x`` convolved with the odd-length kernel ``k``, centred, as long as ``x``."""
    full = np.convolve(x, k, mode="full")
    start = (len(k) - 1) // 2
    return full[start : start + len(x)]


def _dead_zone(xs: np.ndarray, zone: np.ndarray) -> np.ndarray:
    """A camera that moves only when ``xs`` leaves ``+-zone`` around it, then just enough
    to keep it at the edge."""
    out = np.empty_like(xs)
    c = xs[0]
    for i, (x, z) in enumerate(zip(xs, zone, strict=True)):
        if x > c + z:
            c = x - z
        elif x < c - z:
            c = x + z
        out[i] = c
    return out


def follow_path(
    layout: PanoramaLayout,
    targets: list[Target | None],
    pts_start: int,
    pts_end: int,
    time_base: Fraction,
    spec: FollowSpec | None = None,
) -> CameraPath | None:
    """A suggested camera path for the clip ``[pts_start, pts_end)`` from the targets of
    its frames (``frame_targets``); None when there is nothing to aim at."""
    spec = spec or FollowSpec()
    known = [t for t in targets if t is not None]
    if not known:
        return None
    tb = float(time_base)
    ts = np.array([t.pts * tb for t in known])
    yaw = np.array([t.yaw for t in known])
    pitch = np.array([t.pitch for t in known])
    spreads = [(t.pts * tb, t.spread) for t in known if t.spread is not None]
    t0, t1 = pts_start * tb, max(pts_start + 1, pts_end - 1) * tb
    n = max(2, int(math.ceil((t1 - t0) / spec.grid)) + 1)
    grid = np.linspace(t0, t1, n)
    sigma = spec.smooth / 2
    g_yaw = _gauss(ts, yaw, grid, sigma)
    g_pitch = _gauss(ts, pitch, grid, sigma)
    if spreads:
        st = np.array([s[0] for s in spreads])
        sv = np.array([s[1] for s in spreads])
        fov = np.clip(_gauss(st, sv, grid, sigma) * spec.margin, spec.min_fov, spec.max_fov)
    else:
        fov = np.full(n, spec.min_fov)
    fov = _dead_zone(fov, np.full(n, spec.fov_dead))
    half_v = np.degrees(np.arctan(np.tan(np.radians(fov) / 2) * spec.height / spec.width))
    c_yaw = _dead_zone(g_yaw, spec.dead_zone * fov / 2)
    c_pitch = _dead_zone(g_pitch, spec.dead_zone * half_v)
    if spec.ease > 0:
        c_yaw, c_pitch, fov = (_gauss(grid, x, grid, spec.ease / 2) for x in (c_yaw, c_pitch, fov))
    steps = max(1, int(round((t1 - t0) / spec.key_interval)))
    key_t = np.linspace(t0, t1, steps + 1)
    keys = []
    for t, y, p, f in zip(
        key_t,
        np.interp(key_t, grid, c_yaw),
        np.interp(key_t, grid, c_pitch),
        np.interp(key_t, grid, fov),
        strict=True,
    ):
        view = clamp_view(
            layout,
            View(yaw=float(y), pitch=float(p), fov=float(f), width=spec.width, height=spec.height),
        )
        pts = int(round(t / tb))
        if keys and pts <= keys[-1].pts:
            continue
        keys.append(CameraKey(pts=pts, yaw=view.yaw, pitch=view.pitch, fov=view.fov))
    return CameraPath(
        keys=keys,
        layout=layout_id(layout),
        source="auto",
        status="suggested",
        generator=Generator(stage=STAGE, params=params_digest(spec.model_dump())),
    )


# -- the job ------------------------------------------------------------------------------


def find_tracking(video: str | os.PathLike[str], content_hash: str) -> Path | None:
    """The tracked analysis of a video (the newest of its tracked files), or None."""
    from openpitch.core.schema.analysis import find_analyses

    tracked = [
        p
        for p in find_analyses(video, content_hash)
        if (h := read_header(p)) is not None and h.params.get("stage") == "track"
    ]
    return max(tracked, key=lambda p: p.stat().st_mtime) if tracked else None


class ClipSpan(BaseModel):
    """A clip to follow: its event id and range (pts of the panorama)."""

    model_config = ConfigDict(frozen=True)

    id: str
    pts_start: int
    pts_end: int


def follow_clips(
    panorama: str | os.PathLike[str],
    analysis: str | os.PathLike[str],
    clips: list[ClipSpan],
    spec: FollowSpec | None = None,
    *,
    layout: PanoramaLayout | None = None,
    progress=None,
    cancel=None,
) -> FollowResult:
    """Suggested camera paths for ``clips`` of ``panorama`` from its tracked
    ``analysis`` (a job, ``openpitch.core.jobs``). The caller puts them into the
    annotations (``apply_paths``), so a Studio that holds the file stays in step."""
    import time

    from openpitch.core.jobs import checked_progress
    from openpitch.core.stitch.view import find_layout

    started = time.perf_counter()
    report = checked_progress(progress, cancel)
    report(0.0)
    spec = spec or FollowSpec()
    layout = layout or find_layout(panorama)
    if layout is None:
        raise ValueError(f"{Path(panorama).name} is not a panorama (no layout found)")
    analysis = Path(analysis)
    records = iter_records(analysis)
    header = next(records)
    assert isinstance(header, Header)
    if header.params.get("stage") != "track":
        raise ValueError(f"{analysis.name} is not tracked: run openpitch track first")
    size = (header.video.width, header.video.height)
    time_base = Fraction(header.video.time_base)
    ball_chosen = "ball" in header.params
    on_pitch_only = "area" in header.params
    spans = sorted(clips, key=lambda c: c.pts_start)
    frames: dict[str, list[Frame]] = {c.id: [] for c in spans}
    total = max(1, header.video.frame_count)
    for i, record in enumerate(records):
        if i % 500 == 0:
            report(0.8 * min(1.0, i / total))
        if not isinstance(record, Frame):
            continue
        for clip in spans:
            if clip.pts_start <= record.pts < clip.pts_end:
                frames[clip.id].append(record)
    result = FollowResult(analysis=str(analysis))
    counts = {"ball": 0, "near": 0, "players": 0, "none": 0}
    for n, clip in enumerate(spans):
        clip_frames = sorted(frames[clip.id], key=lambda f: f.pts)
        targets = frame_targets(
            layout,
            clip_frames,
            size,
            time_base,
            spec,
            ball_chosen=ball_chosen,
            on_pitch_only=on_pitch_only,
        )
        for t in targets:
            counts[t.kind if t is not None else "none"] += 1
        path = follow_path(layout, targets, clip.pts_start, clip.pts_end, time_base, spec)
        if path is not None:
            result.paths[clip.id] = path
        report(0.8 + 0.2 * (n + 1) / len(spans))
    report(1.0)
    return result.model_copy(update={**counts, "seconds": time.perf_counter() - started})


class ApplyResult(BaseModel):
    #: Paths put on clips, and clips whose confirmed or hand-made path was kept.
    applied: int = 0
    kept: int = 0
    unchanged: int = 0


def apply_paths(annotations: Annotations, paths: dict[str, CameraPath]) -> ApplyResult:
    """Put followed paths into the annotations: only where the clip has no path or a
    suggested one (``Annotations.suggest_path``)."""
    result = ApplyResult()
    for event_id, path in paths.items():
        event = annotations.get(event_id)
        if event is None:
            continue
        old = event.camera_path
        if old is not None and not old.suggested:
            result.kept += 1
        elif annotations.suggest_path(event_id, path):
            result.applied += 1
        else:
            result.unchanged += 1
    return result
