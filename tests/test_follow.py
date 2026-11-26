# SPDX-License-Identifier: GPL-3.0-or-later
"""Following the action (docs/decisions/0016): a camera path from synthetic tracks on a
synthetic panorama layout."""

import math
from fractions import Fraction

import numpy as np
import pytest

from openpitch.core.schema.analysis import (
    AnalysisVideo,
    AnalysisWriter,
    Detection,
    Frame,
    Header,
)
from openpitch.core.schema.annotations import (
    Annotations,
    CameraKey,
    CameraPath,
    Event,
    VideoRef,
)
from openpitch.core.stitch.camerapath import PathCurve, layout_id
from openpitch.core.stitch.follow import (
    ClipSpan,
    FollowSpec,
    apply_paths,
    follow_clips,
    follow_path,
    frame_targets,
)
from stitchscene import level_layout

LAYOUT = level_layout(300.0)
SIZE = (LAYOUT.width, LAYOUT.height)
TB = Fraction(1, 1000)
FPS = 25
CONTENT = "opfp1:" + "ef" * 32


def _px(yaw: float, pitch: float = -10.0) -> tuple[float, float]:
    x = (math.radians(yaw) - LAYOUT.theta0) * LAYOUT.focal
    y = (-math.tan(math.radians(pitch)) - LAYOUT.h0) * LAYOUT.focal
    return x, y


def _box(yaw: float, pitch: float, half: float) -> tuple[float, float, float, float]:
    x, y = _px(yaw, pitch)
    return (x - half, y - 2 * half, x + half, y + 2 * half)


def _frame(i: int, ball: float | None, players: list[float], ball_id: int | None = 1) -> Frame:
    dets = [
        Detection(track_id=10 + k, cls="player", conf=0.9, bbox=_box(y, -10.0, 4))
        for k, y in enumerate(players)
    ]
    if ball is not None:
        dets.append(Detection(track_id=ball_id, cls="ball", conf=0.5, bbox=_box(ball, -12.0, 1)))
    return Frame(frame=i, pts=int(i * 1000 / FPS), detections=dets)


def _frames(seconds: float, ball, players) -> list[Frame]:
    """``ball(t)`` (None: not seen) and ``players(t)`` (yaws) per frame."""
    return [_frame(i, ball(i / FPS), players(i / FPS)) for i in range(int(seconds * FPS))]


def _path(frames, spec=None, **kw) -> CameraPath:
    targets = frame_targets(LAYOUT, frames, SIZE, TB, spec, **kw)
    path = follow_path(LAYOUT, targets, frames[0].pts, frames[-1].pts + 40, TB, spec)
    assert path is not None
    return path


def _yaws(path: CameraPath, frames) -> np.ndarray:
    curve = PathCurve(path)
    return np.array([curve.at(f.pts)[0] for f in frames])


def test_path_is_a_suggestion_on_this_layout():
    frames = _frames(4, lambda t: 0.0, lambda t: [-5.0, 5.0])
    path = _path(frames)
    assert path.source == "auto" and path.status == "suggested"
    assert path.generator.stage == "follow" and path.generator.params
    assert path.layout == layout_id(LAYOUT)
    assert path.keys[0].pts == 0 and path.keys[-1].pts == frames[-1].pts + 39
    gaps = np.diff([k.pts for k in path.keys])
    assert gaps.max() <= 520 and gaps.min() >= 400  # about every 0.5 s
    other = _path(frames, FollowSpec(dead_zone=0.1))
    assert other.generator.params != path.generator.params


def test_follows_a_moving_ball():
    """A ball crossing from -40 to +40 degrees in 8 s: the camera goes along, never more
    than the dead zone plus some lag behind it, and ends up on it."""
    frames = _frames(10, lambda t: -40 + 10 * min(t, 8.0), lambda t: [-40 + 10 * min(t, 8.0)])
    path = _path(frames)
    yaws = _yaws(path, frames)
    truth = np.array([-40 + 10 * min(f.pts / 1000, 8.0) for f in frames])
    assert np.abs(yaws - truth).max() < 16
    assert abs(yaws[-1] - 40) < 8
    assert np.all(np.diff(yaws) > -0.05)  # one way only
    assert path.keys[0].fov == pytest.approx(50, abs=1)  # one player near: zoomed in


def test_noisy_target_does_not_jitter():
    """A ball moving steadily, measured with 2 degrees of noise per frame: the camera
    pans without turning back and travels hardly more than the ball did."""
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 2.0, 400)
    frames = [_frame(i, -30 + 6 * i / FPS + noise[i], [-30 + 6 * i / FPS]) for i in range(250)]
    yaws = _yaws(_path(frames), frames)
    steps = np.diff(yaws)
    assert steps.min() > -0.05
    travel = np.abs(steps).sum()
    assert travel < (yaws[-1] - yaws[0]) * 1.01 + 0.1
    assert yaws[-1] - yaws[0] > 40


def test_dead_zone_keeps_the_camera_still():
    """A ball moving back and forth by +-5 degrees in the middle of a 50 degree view
    (dead zone +-7.5): the camera does not move at all."""
    frames = _frames(8, lambda t: 10 + 5 * math.sin(t * 2), lambda t: [10.0])
    path = _path(frames)
    yaws = [k.yaw for k in path.keys]
    assert max(yaws) - min(yaws) < 0.01
    # Without a dead zone it would.
    loose = _path(frames, FollowSpec(dead_zone=0.0))
    assert max(k.yaw for k in loose.keys) - min(k.yaw for k in loose.keys) > 2


def test_missing_ball_falls_back_to_players():
    """The ball at +20 for 3 s, then gone: first the players near where it was, after
    ``ball_memory`` all players."""
    near, far = [18.0, 20.0, 22.0], [-40.0, -42.0, -44.0, -46.0, -48.0]
    frames = _frames(9, lambda t: 20.0 if t < 3 else None, lambda t: near + far)
    targets = frame_targets(LAYOUT, frames, SIZE, TB)
    kinds = [t.kind for t in targets]
    assert kinds[: 3 * FPS] == ["ball"] * (3 * FPS)
    assert set(kinds[3 * FPS + 1 : 5 * FPS - 1]) == {"near"}
    assert set(kinds[5 * FPS + 1 :]) == {"players"}
    assert targets[4 * FPS].yaw == pytest.approx(20.0, abs=0.01)
    everyone = np.mean(near + far)
    assert targets[-1].yaw == pytest.approx(everyone, abs=0.01)
    path = _path(frames)
    assert path.keys[0].yaw == pytest.approx(20.0, abs=2)
    assert path.keys[-1].yaw < 0  # gone towards all players' centre
    assert path.keys[-1].fov > 90 - 6.5  # their spread is wide (within the fov dead zone)


def test_unchosen_ball_candidates_are_ignored():
    """Without a chosen ball (a detection file, or a candidate without a track id), the
    players are followed."""
    frames = [_frame(i, 30.0, [-20.0, -10.0]) for i in range(50)]
    assert {t.kind for t in frame_targets(LAYOUT, frames, SIZE, TB, ball_chosen=False)} == {
        "players"
    }
    frames = [_frame(i, 30.0, [-20.0, -10.0], ball_id=None) for i in range(50)]
    assert {t.kind for t in frame_targets(LAYOUT, frames, SIZE, TB)} == {"players"}


def test_on_pitch_only_uses_tracked_players():
    frames = [
        Frame(
            frame=i,
            pts=i * 40,
            detections=[
                Detection(track_id=3, cls="player", conf=0.9, bbox=_box(10.0, -10, 4)),
                Detection(cls="player", conf=0.9, bbox=_box(-60.0, -10, 4)),  # off the pitch
            ],
        )
        for i in range(20)
    ]
    targets = frame_targets(LAYOUT, frames, SIZE, TB, on_pitch_only=True)
    assert targets[0].yaw == pytest.approx(10.0, abs=0.01)


def _analysis(path, frames, params=None):
    header = Header(
        video=AnalysisVideo(
            content_hash=CONTENT,
            width=SIZE[0],
            height=SIZE[1],
            time_base="1/1000",
            frame_count=len(frames),
        ),
        params=params or {"stage": "track", "ball": {}},
    )
    with AnalysisWriter.open(path, header) as writer:
        for frame in frames:
            writer.write(frame)
    return path


def test_follow_clips_and_apply(tmp_path):
    frames = _frames(12, lambda t: -30 + 5 * t, lambda t: [-30 + 5 * t, -25 + 5 * t])
    analysis = _analysis(tmp_path / "pano.mp4.tracks.analysis.jsonl", frames)
    annotations = Annotations.open(
        tmp_path / "pano.mp4.annotations.jsonl",
        VideoRef(content_hash=CONTENT, time_base="1/1000"),
    )
    a = annotations.put(Event(pts_start=0, pts_end=4000))
    b = annotations.put(Event(pts_start=6000, pts_end=10000))
    hand = CameraPath(keys=[CameraKey(pts=6000, yaw=0.0, pitch=-8.0, fov=70.0)])
    annotations.put_path(b.id, hand)
    spans = [ClipSpan(id=e.id, pts_start=e.pts_start, pts_end=e.pts_end) for e in (a, b)]
    seen = []
    result = follow_clips(
        tmp_path / "pano.mp4", analysis, spans, layout=LAYOUT, progress=seen.append
    )
    assert set(result.paths) == {a.id, b.id} and result.ball == 200 and seen[-1] == 1.0
    applied = apply_paths(annotations, result.paths)
    assert (applied.applied, applied.kept) == (1, 1)
    assert annotations.get(a.id).camera_path.suggested
    assert annotations.get(b.id).camera_path == hand  # a hand-made path stays
    again = apply_paths(annotations, result.paths)
    assert (again.applied, again.unchanged, again.kept) == (0, 1, 1)

    with pytest.raises(ValueError, match="not tracked"):
        follow_clips(
            tmp_path / "pano.mp4",
            _analysis(tmp_path / "d.analysis.jsonl", frames, {"stage": "detect"}),
            spans,
            layout=LAYOUT,
        )


def test_follow_cli(tmp_path):
    import json

    from click.testing import CliRunner

    from openpitch.cli import main
    from openpitch.core.video import load_frame_index
    from stitchscene import write_video

    small = level_layout(40.0)
    black = np.zeros((small.height, small.width, 3), np.uint8)
    video = write_video(tmp_path / "pano.mp4", [black] * 30)
    stitch = {"kind": "stitch", "layout": small.model_dump()}
    (tmp_path / "pano.mp4.stitch.json").write_text(json.dumps(stitch))
    index = load_frame_index(video)
    tb = index.time_base
    scale = small.focal / LAYOUT.focal
    frames = []
    for i in range(30):
        f = _frame(i, -20 + 2 * i, [-20 + 2 * i])
        dets = [
            d.model_copy(update={"bbox": tuple(v * scale for v in d.bbox)}) for d in f.detections
        ]
        frames.append(Frame(frame=i, pts=index.pts_of(i), detections=dets))
    header = Header(
        video=AnalysisVideo(
            content_hash=index.content_hash,
            width=small.width,
            height=small.height,
            time_base=str(tb),
            frame_count=30,
        ),
        params={"stage": "track", "ball": {}},
    )
    with AnalysisWriter.open(tmp_path / "pano.mp4.tracks.analysis.jsonl", header) as w:
        for f in frames:
            w.write(f)
    runner = CliRunner()
    res = runner.invoke(main, ["follow", str(video), "--all"])
    assert res.exit_code != 0 and "no clips" in res.output
    annotations = Annotations.open(
        tmp_path / "pano.mp4.annotations.jsonl",
        VideoRef(content_hash=index.content_hash, time_base=str(tb)),
    )
    clip = annotations.put(Event(pts_start=index.pts_of(0), pts_end=index.pts_of(29), title="Run"))
    res = runner.invoke(main, ["follow", str(video)])
    assert res.exit_code != 0 and "--all" in res.output
    res = runner.invoke(main, ["follow", str(video), "--clip", "Run"])
    assert res.exit_code == 0, res.output
    assert "suggested on 1 clips" in res.output and "ball 29" in res.output
    path = Annotations.load(annotations.path).get(clip.id).camera_path
    assert path.suggested and path.keys[-1].yaw > path.keys[0].yaw
    res = runner.invoke(main, ["follow", str(video), "--clip", "2"])
    assert res.exit_code != 0 and "no clip" in res.output


def test_an_interpolated_ball_is_a_target(tmp_path):
    # Tracking filled in the ball between two detections; its score is the lower of
    # theirs, so it counts wherever they do.
    frame = _frame(0, 10.0, [-30.0])
    filled = [
        d.model_copy(update={"interpolated": True}) if d.cls == "ball" else d
        for d in frame.detections
    ]
    targets = frame_targets(
        LAYOUT, [frame.model_copy(update={"detections": filled})], SIZE, TB, ball_chosen=True
    )
    assert targets[0].kind == "ball" and targets[0].yaw == pytest.approx(10.0, abs=0.1)
