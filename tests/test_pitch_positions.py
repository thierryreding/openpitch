# SPDX-License-Identifier: GPL-3.0-or-later
"""Pitch positions derived on load, and the ``openpitch pitch`` commands
(docs/decisions/0019)."""

import csv
import io

import numpy as np
import pytest
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.motion import write_motion
from openpitch.core.pitch.calibration import Camera, CameraPose, rotation_vector
from openpitch.core.pitch.lens import PinholeLens
from openpitch.core.pitch.model import PitchDims, landmarks
from openpitch.core.pitch.project import (
    Projector,
    ground_points,
    positions,
    projector_for_analysis,
    save_calibration,
    view_for_analysis,
)
from openpitch.core.schema.analysis import (
    AnalysisVideo,
    AnalysisWriter,
    Detection,
    Frame,
    Header,
    analysis_path,
)
from openpitch.core.schema.annotations import Annotations, annotations_path
from openpitch.core.schema.motion import motion_path
from openpitch.core.video import load_frame_index

DIMS = PitchDims(
    length=60.0,
    width=40.0,
    penalty_depth=12.0,
    penalty_width=24.0,
    goal_area_depth=4.0,
    goal_area_width=12.0,
    penalty_spot=9.0,
    circle_radius=6.0,
)
#: The synthetic test videos are 64x48: a 77-degree lens at that size.
LENS = PinholeLens(width=64, height=48, fx=40.0, fy=40.0, cx=32.0, cy=24.0, source="given")


def _pose() -> CameraPose:
    c = np.array([0.0, -30.0, 8.0])
    forward = np.array([0.0, 6.0, 0.0]) - c
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    r = np.stack([right, np.cross(forward, right), forward])
    return CameraPose(position=tuple(c), rotation=tuple(rotation_vector(r)))


POSE = _pose()
CAMERA = Camera(LENS, POSE)
NAMES = [
    "corner_far_left",
    "corner_far_right",
    "halfway_far",
    "centre",
    "left_box_far",
    "right_box_far",
    "circle_near",
]


@pytest.fixture
def video(videos, tmp_path):
    path = tmp_path / "game.mp4"
    path.write_bytes(videos["regular"].read_bytes())
    return path


def _pixel(xy, h=None):
    px = CAMERA.to_image(np.array([xy]))[0][0]
    if h is not None:  # where it is in a frame that moved by h (reference -> frame)
        q = np.linalg.inv(h) @ np.array([px[0], px[1], 1.0])
        px = q[:2] / q[2]
    return float(px[0]), float(px[1])


def _box(xy, h=None, height=4.0):
    """A box standing on ``xy``: its bottom centre is the ground point."""
    x, y = _pixel(xy, h)
    return (x - 1.0, y - height, x + 1.0, y)


def _analysis(video, players, ball, shift=None):
    """An analysis of ``video``: frame 0 still, frame 2 moved by ``shift`` (px)."""
    index = load_frame_index(video)
    header = Header(
        video=AnalysisVideo(
            content_hash=index.content_hash,
            path_hint=video.name,
            width=64,
            height=48,
            time_base=str(index.time_base),
            frame_count=len(index),
        ),
        params={"stage": "track"},
    )
    h = None if shift is None else np.array([[1, 0, -shift], [0, 1, 0], [0, 0, 1.0]])
    path = analysis_path(video)
    with AnalysisWriter.open(path, header) as w:
        for frame, warp in ((0, None), (2, h)):
            dets = [
                Detection(track_id=i, cls="player", conf=0.9, bbox=_box(p, warp), team=i % 2)
                for i, p in enumerate(players)
            ]
            dets.append(Detection(track_id=99, cls="ball", conf=0.5, bbox=_box(ball, warp, 1)))
            w.write(Frame(frame=frame, pts=index.pts_of(frame), detections=dets))
    if h is not None:
        # The motion file maps a frame to the reference: frame 2 by h.
        write_motion(
            motion_path(video),
            header.video,
            [0, 2],
            [index.pts_of(0), index.pts_of(2)],
            [np.eye(3), h],
        )
    return path


def _points():
    from openpitch.core.pitch.calibration import CalibrationPoint

    lm = landmarks(DIMS)
    return [CalibrationPoint(name=n, image=_pixel(lm[n])) for n in NAMES]


def test_ground_points_use_the_foot_when_given():
    boxes = np.array([(10, 20, 30, 60), (0, 0, 4, 8)], float)
    g = ground_points(boxes, [None, (1.0, 7.0)])
    assert g.tolist() == [[20.0, 60.0], [1.0, 7.0]]


def test_positions_follow_the_calibration_and_the_motion(video):
    calibration, path = save_calibration(video, _points(), LENS, DIMS)
    assert calibration.ready and calibration.fit.rms_px < 0.01
    assert path == annotations_path(video)
    players = [(-10.0, 5.0), (12.0, -3.0), (35.0, 0.0)]  # the last is behind the right goal
    analysis = _analysis(video, players, (0.0, 10.0), shift=3.0)
    view, found = view_for_analysis(analysis)
    assert found == video and view.pitch == DIMS
    projector = projector_for_analysis(analysis)
    assert projector.motion is not None
    rows = list(positions(analysis, projector))
    assert len(rows) == 8
    for frame in (0, 2):  # the moved frame lands in the same places through the motion
        got = [(p.x, p.y) for p in rows if p.frame == frame and p.cls == "player"]
        assert np.allclose(got, players, atol=0.3)  # boxes are stored to 0.1 px
    outside = {p.track_id: p.outside for p in rows if p.frame == 0}
    assert outside == {0: False, 1: False, 2: True, 99: False}
    ball = [p for p in rows if p.cls == "ball"]
    assert all(p.approximate for p in ball)
    # Without the motion, the moved frame is off.
    still = projector_for_analysis(analysis, motion=False)
    moved = [p for p in positions(analysis, still) if p.frame == 2 and p.track_id == 0][0]
    assert abs(moved.x - players[0][0]) > 1.0


def test_partial_calibration_is_saved_but_does_not_project(video):
    from openpitch.core.pitch.calibration import CalibrationError

    calibration, path = save_calibration(video, _points()[:3], LENS, DIMS)
    assert not calibration.ready
    assert Annotations.load(path).view().calibration.points == calibration.points
    analysis = _analysis(video, [(0.0, 0.0)], (0.0, 0.0))
    with pytest.raises(CalibrationError, match="3 points"):
        projector_for_analysis(analysis)


def test_projector_without_motion_maps_reference_pixels():
    from openpitch.core.pitch.calibration import calibrate

    projector = Projector(calibrate(_points(), LENS, DIMS), DIMS)
    xy = projector.to_pitch(np.array([_pixel((5.0, 5.0))]))
    assert np.allclose(xy, [(5.0, 5.0)], atol=1e-3)


def _point_args():
    lm = landmarks(DIMS)
    args = []
    for n in NAMES:
        x, y = _pixel(lm[n])
        args += ["-p", f"{n}={x:.4f},{y:.4f}"]
    return args


SIZE = ["--length", "60", "--width", "40", "--box", "12x24", "--six", "4x12", "--spot", "9"]
SIZE += ["--circle", "6"]


def test_cli_calibrate_check_and_positions(video):
    runner = CliRunner()
    result = runner.invoke(main, ["pitch", "landmarks", *SIZE])
    assert result.exit_code == 0 and "right_box_far" in result.output
    args = ["pitch", "calibrate", str(video), "--focal", "40", *SIZE, *_point_args()]
    result = runner.invoke(main, [*args, "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "height 8.00 m" in result.output and "saved" not in result.output
    assert not annotations_path(video).exists()
    result = runner.invoke(main, args)
    assert result.exit_code == 0, result.output
    assert "saved in" in result.output
    result = runner.invoke(main, ["pitch", "check", str(video)])
    assert result.exit_code == 0, result.output
    assert "camera moves 0.00 m" in result.output
    assert "homography check: RMS 0.00 m" in result.output
    # A custom point in meters, added to the saved ones.
    x, y = _pixel((-20.0, -15.0))
    result = runner.invoke(
        main,
        ["pitch", "calibrate", str(video), "--focal", "40", "--add", "-p", f"@-20,-15={x},{y}"],
    )
    assert result.exit_code == 0, result.output
    assert f"points: {len(NAMES) + 1}" in result.output and "-20,-15" in result.output

    analysis = _analysis(video, [(-10.0, 5.0), (12.0, -3.0)], (0.0, 10.0))
    result = runner.invoke(main, ["pitch", "positions", str(analysis)])
    assert result.exit_code == 0, result.output
    assert "2 frames, without camera motion" in result.output
    result = runner.invoke(main, ["pitch", "positions", str(analysis), "--csv", "-"])
    assert result.exit_code == 0, result.output
    rows = list(csv.DictReader(io.StringIO(result.output)))
    assert len(rows) == 6
    first = rows[0]
    assert first["cls"] == "player" and first["track_id"] == "0" and first["team"] == "0"
    assert abs(float(first["x"]) + 10) < 0.3 and abs(float(first["y"]) - 5) < 0.3
    assert rows[2]["cls"] == "ball" and rows[2]["approximate"] == "1"


def test_cli_errors(video):
    runner = CliRunner()
    result = runner.invoke(main, ["pitch", "calibrate", str(video), "-p", "nowhere=1,2"])
    assert result.exit_code != 0 and "not a landmark" in result.output
    result = runner.invoke(main, ["pitch", "calibrate", str(video), "-p", "centre=1"])
    assert result.exit_code != 0
    result = runner.invoke(main, ["pitch", "check", str(video)])
    assert result.exit_code != 0 and "no pitch calibration" in result.output
    analysis = _analysis(video, [(0.0, 0.0)], (0.0, 0.0))
    result = runner.invoke(main, ["pitch", "positions", str(analysis)])
    assert result.exit_code != 0 and "no pitch calibration" in result.output


def test_far_ball_lists_where_the_chosen_ball_is_far_from_the_players(video):
    from openpitch.core.pitch.far import far_ball

    save_calibration(video, _points(), LENS, DIMS)
    index = load_frame_index(video)
    header = Header(
        video=AnalysisVideo(
            content_hash=index.content_hash,
            path_hint=video.name,
            width=64,
            height=48,
            time_base=str(index.time_base),
            frame_count=len(index),
        ),
        params={"stage": "track"},
    )
    path = analysis_path(video)
    n = len(index)
    far_frames = range(n // 2, n)  # the second half: the ball 20 m away, standing still
    with AnalysisWriter.open(path, header) as w:
        for f in range(n):
            ball = (20.0, 15.0) if f in far_frames else (1.0, 1.0)
            dets = [
                Detection(track_id=1, cls="player", conf=0.9, bbox=_box((0.0, 0.0))),
                Detection(track_id=2, cls="ball", conf=0.5, bbox=_box(ball, height=1)),
            ]
            w.write(Frame(frame=f, pts=index.pts_of(f), detections=dets))
    report = far_ball(path, min_seconds=0.1)
    assert report.frames == n
    assert report.share == pytest.approx(len(far_frames) / n)
    (stretch,) = report.stretches
    assert stretch.frames == len(far_frames) and stretch.track_id == 2
    assert stretch.moved < 0.5 and stretch.nearest == pytest.approx(25.0, abs=0.5)
    assert (round(stretch.x), round(stretch.y)) == (20, 15)

    out = CliRunner().invoke(main, ["pitch", "far-ball", str(path), "--min-seconds", "0.1"])
    assert out.exit_code == 0, out.output
    assert "1 stretches of 0.1 s or more" in out.output and "at (20, 15) m" in out.output
    out = CliRunner().invoke(main, ["pitch", "far-ball", str(path), "--json"])
    assert out.exit_code == 0 and '"far_seconds"' in out.output


def test_cone_marks_are_the_clicked_points_on_the_ground(video):
    from openpitch.core.pitch.calibration import CalibrationPoint
    from openpitch.core.pitch.project import cone_marks

    cone = CalibrationPoint(pitch=(-20.0, -15.0), image=_pixel((-20.0, -15.0)))
    save_calibration(video, [*_points(), cone], LENS, DIMS)
    view = Annotations.load(annotations_path(video)).view()
    assert cone_marks(view) == [cone.image]  # not the landmarks (line crossings)
    assert cone_marks(None) == []
