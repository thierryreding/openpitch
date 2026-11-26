# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic detections: what a detector would report for a simulated scene, written
as an ordinary detection analysis file, plus the exact ground truth.

The noise follows what real footage showed (docs/design/pipeline.md, "Ball"):
- people: jittered boxes, missed more often when small or covered by someone nearer,
  confidence falling with size;
- the ball: found less often and with a lower score the smaller it is (0.05 to about
  0.7), less often when at a player's feet;
- false ball candidates: leaves flickering at fixed spots on the turf (scores up to
  0.5), floodlights above the pitch, a spare ball beyond the touchline, bright boots next
  to the ball, random one-offs and, optionally, bright spots on the fence just above the
  pitch area.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from openpitch.core.motion import map_boxes
from openpitch.core.schema.analysis import (
    AnalysisVideo,
    AnalysisWriter,
    Detection,
    Frame,
    Header,
    ModelRef,
)
from openpitch.core.sim.camera import Camera, SwaySpec
from openpitch.core.sim.scene import CARRIED, Scene

#: pts units per second.
TIME_BASE = 30000


@dataclass(frozen=True)
class NoiseSpec:
    #: Box edge noise, as a fraction of the box height.
    jitter: float = 0.04
    #: Miss rate of a large, unoccluded person.
    miss: float = 0.03
    #: Extra miss rate of a person 15 px tall, fading out by 60 px.
    small_miss: float = 0.5
    #: Miss rate of a person mostly covered by a nearer one.
    occluded_miss: float = 0.6
    #: People below this confidence are not reported (the detector's threshold).
    person_conf: float = 0.25
    #: Ball size (px) at which the ball is found half of the time.
    ball_half_px: float = 8.0
    #: Factor on the ball's detection rate while a player has it at their feet.
    ball_carried: float = 0.7
    #: Extra chance per frame that the ball is missed, whatever its size (motion blur
    #: on real footage): it is then found in short runs with short gaps.
    ball_dropout: float = 0.0
    #: Seconds (start, end) in which the ball is never reported, as when it is out of
    #: the picture or hidden: ball selection then has only false candidates to choose.
    ball_gone: tuple[float, float] | None = None
    leaves: int = 8
    leaf_rate: float = 0.3
    lights: int = 2
    light_rate: float = 0.5
    spare_ball: bool = True
    #: Bright spots on the fence beyond the far touchline (2 m behind it, 1 m up): they
    #: show just above the pitch area, where a ball in the air would, and are found
    #: now and then (``fence_rate``, too seldom to count as a static spot).
    fence: int = 0
    fence_rate: float = 0.08
    #: Chance per frame of a boot next to the ball being taken for it.
    boots: float = 0.15
    #: Random one-off ball candidates per frame.
    false_rate: float = 0.3

    @classmethod
    def perfect(cls) -> NoiseSpec:
        """Exact boxes, nothing missed, no false candidates."""
        return cls(
            jitter=0.0,
            miss=0.0,
            small_miss=0.0,
            occluded_miss=0.0,
            ball_half_px=0.0,
            ball_carried=1.0,
            leaves=0,
            lights=0,
            spare_ball=False,
            boots=0.0,
            false_rate=0.0,
        )


@dataclass
class Truth:
    """Ground truth of the analyzed frames, in source pixels."""

    frames: np.ndarray
    times: np.ndarray
    #: Per frame: ids (indices into the scene's people) of the players and referee in
    #: view, and their boxes.
    ids: list[np.ndarray] = field(default_factory=list)
    boxes: list[np.ndarray] = field(default_factory=list)
    #: Per frame: boxes of the spectators in view.
    spectators: list[np.ndarray] = field(default_factory=list)
    #: (F, 3): the ball's center u, v and size (px); ``ball_visible``: in the image.
    ball: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    ball_visible: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    #: Frames in which the true ball was reported as a candidate.
    ball_detected: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    #: (F,) the ball's state (``scene.CARRIED`` ... ``scene.DEAD``).
    ball_state: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    #: The pitch area a user would draw (image polygon), on the reference (unswayed)
    #: picture.
    area: list[tuple[float, float]] = field(default_factory=list)
    #: With sway: (F, 3, 3) each analyzed frame's homography to the reference picture
    #: (what the motion stage estimates); None without sway.
    motion: np.ndarray | None = None


def _visible(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """Boxes at least half inside the image."""
    ok = ~np.isnan(boxes).any(axis=1)
    b = np.where(ok[:, None], boxes, 0.0)
    cw = np.clip(b[:, 2], 0, width) - np.clip(b[:, 0], 0, width)
    ch = np.clip(b[:, 3], 0, height) - np.clip(b[:, 1], 0, height)
    area = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-9)
    return ok & (cw * ch >= 0.5 * area)


def _clip(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    out = boxes.copy()
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, width)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, height)
    return out


def _occluded(boxes: np.ndarray, dist: np.ndarray) -> np.ndarray:
    """Which boxes are mostly covered (over half their area) by a nearer box."""
    n = len(boxes)
    if n < 2:
        return np.zeros(n, bool)
    ix = np.clip(
        np.minimum(boxes[:, None, 2], boxes[None, :, 2])
        - np.maximum(boxes[:, None, 0], boxes[None, :, 0]),
        0,
        None,
    )
    iy = np.clip(
        np.minimum(boxes[:, None, 3], boxes[None, :, 3])
        - np.maximum(boxes[:, None, 1], boxes[None, :, 1]),
        0,
        None,
    )
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    covered = ix * iy / np.maximum(area[:, None], 1e-9)
    nearer = dist[None, :] < dist[:, None]
    np.fill_diagonal(covered, 0)
    return ((covered > 0.5) & nearer).any(axis=1)


def synthesize(
    scene: Scene,
    camera: Camera,
    path: str | os.PathLike[str],
    *,
    noise: NoiseSpec | None = None,
    stride: int = 1,
    oracle: bool = False,
    seed: int | None = None,
    sway: SwaySpec | None = None,
) -> Truth:
    """Write the detections of every ``stride``-th frame of ``scene`` to ``path`` and
    return the ground truth.

    ``oracle``: write the ground truth as a tracked analysis instead (people get their
    scene index + 2 as track id, the ball 1): a perfect tracker's output, for checking
    the metrics.

    ``sway``: the camera sways (``SwaySpec``): everything is seen through each frame's
    swayed picture, while the pitch area stays the one drawn on the reference picture.
    ``Truth.motion`` holds the exact homographies back to the reference.
    """
    noise = noise or NoiseSpec()
    spec = scene.spec
    rng = np.random.default_rng(spec.seed + 1000 if seed is None else seed)
    w, h = camera.width, camera.height
    step = int(round(TIME_BASE / spec.fps))
    frames = np.arange(0, len(scene.times), stride)
    truth = Truth(frames=frames, times=scene.times[frames], ball_state=scene.ball_state[frames])
    truth.area = camera.pitch_area(spec.length, spec.width)
    warps: np.ndarray | None = None
    if sway is not None:
        warps = sway.homographies(camera, scene.times[frames])
        truth.motion = np.stack([np.linalg.inv(h) for h in warps])

    # Fixed false ball candidates: leaves on the turf, floodlights at the far corners
    # (12 m up, beyond the far touchline), a spare ball beyond the near touchline.
    leaves = np.column_stack(
        [
            rng.uniform(0.1, 0.9, noise.leaves) * spec.length,
            rng.uniform(0.0, 0.5, noise.leaves) * spec.width,  # the near half: larger
            np.full(noise.leaves, 0.05),
        ]
    )
    lights = np.array(
        [(0.2 * spec.length, spec.width + 8, 12.0), (0.8 * spec.length, spec.width + 8, 12.0)]
    )[: noise.lights]
    spare = np.array([(0.8 * spec.length, -1.0, 0.11)])
    fixed = [
        (camera.ball_boxes(leaves, 0.18), noise.leaf_rate, (0.1, 0.5)),
        (camera.ball_boxes(lights, 0.5), noise.light_rate, (0.15, 0.5)),
    ]
    if noise.spare_ball:
        fixed.append((camera.ball_boxes(spare), 0.7, (0.3, 0.6)))
    if noise.fence:
        along = (np.arange(noise.fence) + 0.5) / noise.fence * spec.length
        fence = np.column_stack(
            [along, np.full(noise.fence, spec.width + 2.0), np.full(noise.fence, 1.0)]
        )
        fixed.append((camera.ball_boxes(fence), noise.fence_rate, (0.1, 0.4)))

    on_pitch = np.flatnonzero(scene.on_pitch)
    crowd = np.flatnonzero(~scene.on_pitch)
    video = AnalysisVideo(
        content_hash=f"sim:{spec.seed:08x}",
        path_hint="synthetic.mp4",
        width=w,
        height=h,
        time_base=f"1/{TIME_BASE}",
        frame_count=len(scene.times),
        fps_nominal=spec.fps,
    )
    params = {"stage": "detect", "stride": stride, "sim": {"seed": spec.seed}}
    if oracle:
        params = {"stage": "track", "sim": {"seed": spec.seed, "oracle": True}}
    header = Header(
        video=video, models=[ModelRef(role="detector", name="openpitch-sim")], params=params
    )
    path = Path(path)
    if path.exists():
        path.unlink()
    ball_uv, ball_vis, ball_det = [], [], []
    with AnalysisWriter.open(path, header) as writer:
        for k_frame, f in enumerate(frames):
            warp = warps[k_frame] if warps is not None else None

            def seen(b, warp=warp):
                """Boxes as the swayed camera sees them."""
                if warp is None:
                    return b
                ok = ~np.isnan(b).any(axis=1)
                out = b.copy()
                out[ok] = map_boxes(b[ok], warp)
                return out

            ground = scene.people[f]
            dist = np.hypot(*(ground - camera.position[:2]).T)
            boxes = seen(camera.person_boxes(ground, scene.heights))
            visible = _visible(boxes, w, h)
            ids = on_pitch[visible[on_pitch]]
            truth.ids.append(ids)
            truth.boxes.append(_clip(boxes[ids], w, h))
            truth.spectators.append(_clip(boxes[crowd[visible[crowd]]], w, h))

            dets: list[Detection] = []
            shown = np.flatnonzero(visible)
            occluded = _occluded(boxes[shown], dist[shown])
            for k, i in enumerate(shown):
                box = boxes[i]
                bh = box[3] - box[1]
                p_miss = noise.miss + noise.small_miss * float(np.clip((60 - bh) / 45, 0, 1))
                if occluded[k]:
                    p_miss = max(p_miss, noise.occluded_miss)
                if rng.random() < p_miss:
                    continue
                jittered = box + rng.normal(0, noise.jitter * bh, 4)
                conf = 0.9 - 0.5 * np.exp(-bh / 60) + rng.normal(0, 0.06 if noise.jitter else 0)
                conf = float(np.clip(conf, 0.0, 0.99))
                if conf < noise.person_conf:
                    continue
                track = int(i) + 2 if oracle and scene.on_pitch[i] else None
                dets.append(_det("person", conf, _clip(jittered[None], w, h)[0], track))

            # The ball.
            bbox = seen(camera.ball_boxes(scene.ball[f][None]))[0]
            size = bbox[2] - bbox[0]
            in_view = bool(_visible(bbox[None], w, h)[0])
            ball_uv.append(((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2, size))
            ball_vis.append(in_view)
            found = False
            if in_view:
                if noise.ball_half_px > 0:
                    p = 1 / (1 + np.exp(-(size - noise.ball_half_px) / 2.5))
                    if scene.ball_state[f] == CARRIED:
                        p *= noise.ball_carried
                    found = rng.random() < 0.9 * p
                else:
                    found = True
                if noise.ball_dropout > 0 and rng.random() < noise.ball_dropout:
                    found = False
                gone = noise.ball_gone
                if gone is not None and gone[0] <= scene.times[f] < gone[1]:
                    found = False
            if found:
                if noise.ball_half_px > 0:
                    conf = 0.05 + 0.65 / (1 + np.exp(-(size - 18) / 5)) + rng.normal(0, 0.03)
                    shake = rng.normal(0, 0.1 * size, 4)
                else:
                    conf, shake = 0.9, np.zeros(4)
                dets.append(
                    _det(
                        "ball",
                        float(np.clip(conf, 0.05, 0.95)),
                        bbox + shake,
                        1 if oracle else None,
                    )
                )
            ball_det.append(found)

            # False ball candidates.
            for fixed_boxes, rate, (lo, hi) in fixed:
                for box in seen(fixed_boxes):
                    if _visible(box[None], w, h)[0] and rng.random() < rate:
                        jit = rng.normal(0, 0.5, 4)
                        dets.append(_det("ball", float(rng.uniform(lo, hi)), box + jit, None))
            carrier = scene.carrier[f]
            if carrier >= 0 and rng.random() < noise.boots:
                foot = ground[carrier] + rng.normal(0, 0.3, 2)
                box = seen(camera.ball_boxes(np.array([[*foot, 0.08]]), 0.18))[0]
                if _visible(box[None], w, h)[0]:
                    dets.append(_det("ball", float(rng.uniform(0.05, 0.3)), box, None))
            for _ in range(rng.poisson(noise.false_rate)):
                spot = (rng.uniform(0, spec.length), rng.uniform(0, spec.width), 0.05)
                box = seen(camera.ball_boxes(np.array([spot]), 0.18))[0]
                if _visible(box[None], w, h)[0]:
                    dets.append(_det("ball", float(rng.uniform(0.05, 0.15)), box, None))

            writer.write(Frame(frame=int(f), pts=int(f) * step, detections=dets))

    truth.ball = np.array(ball_uv).reshape(-1, 3)
    truth.ball_visible = np.array(ball_vis, bool)
    truth.ball_detected = np.array(ball_det, bool)
    return truth


def _det(cls: str, conf: float, box: np.ndarray, track: int | None) -> Detection:
    x1, y1, x2, y2 = (float(v) for v in box)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return Detection(track_id=track, cls=cls, conf=conf, bbox=(x1, y1, x2, y2))
