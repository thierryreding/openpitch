# SPDX-License-Identifier: GPL-3.0-or-later
"""The motion summary: how far the picture moved (docs/design/pipeline.md, "Camera
sway")."""

import json

import numpy as np
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.motion import apply, displacement, write_motion
from openpitch.core.motion.summary import format_summary, summarize_motion
from openpitch.core.schema.analysis import AnalysisVideo
from openpitch.core.schema.motion import Header, Motion, MotionWriter, Reference
from openpitch.core.sim import Camera, SwaySpec

VIDEO = AnalysisVideo(
    content_hash="opfp1:" + "cd" * 32, width=640, height=360, time_base="1/30", frame_count=18000
)


def _shift(dx: float, dy: float = 0.0) -> np.ndarray:
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]])


def test_drift_by_translation(tmp_path):
    # Ten minutes, one measured frame per second: the picture drifts 0 -> 6 px over
    # the first five minutes, then sits at 6 px, with a 3 px jump at 400 s.
    frames = np.arange(0, 18000, 30)
    t = frames / 30
    dx = np.where(t < 300, 6 * t / 300, 6.0) + np.where(t >= 400, 3.0, 0.0)
    path = tmp_path / "m.motion.jsonl"
    write_motion(path, VIDEO, frames, frames, [_shift(x) for x in dx])
    s = summarize_motion(path)
    assert s.points == "grid" and s.point_count == 20 and s.frames == len(frames)
    # Frames within a pixel store no homography: they count as unmoved.
    expected = np.where(dx >= 1.0, dx, 0.0)
    assert abs(s.displacement.max - 9.0) < 1e-6
    assert abs(s.displacement.median - np.median(expected)) < 1e-6
    assert abs(s.max_time - 400.0) < 1e-6 and s.max_frame == 12000
    assert [round(b.start) for b in s.blocks] == [0, 300]
    assert abs(s.blocks[1].median - 9.0) < 1e-6 and abs(s.blocks[0].max - 6.0) < 0.05
    assert abs(s.change.max - 3.0) < 1e-6  # the jump
    assert s.change.median < 0.05  # otherwise slow drift
    assert s.error_median is None
    assert [r.id for r in s.references] == [0] and s.unlinked == 0
    assert abs(s.jolts[0].time - 400.0) < 1e-6 and abs(s.jolts[0].step - 3.0) < 1e-6
    text = "\n".join(format_summary(s))
    assert "max 9.0 at 6:40.0" in text and "per 5 minutes" in text
    assert "6:40.0 (frame 12000): 3.0 px" in text


def test_jolts_are_the_sudden_moves_far_apart(tmp_path):
    # Measured from 100 s on: a shake of 5 frames at 130 s (up to 8 px), a smaller one
    # at 170 s (4 px), and slow drift of a few pixels in between.
    frames = np.arange(3000, 6000, 2)
    t = frames / 30
    dx = 2.0 + 2.0 * np.sin(t / 20)
    for at, size in ((130.0, 8.0), (170.0, 4.0)):
        near = np.abs(t - at) < 0.2
        dx = dx + np.where(near, size * np.cos((t - at) * 40), 0.0)
    path = tmp_path / "m.motion.jsonl"
    write_motion(path, VIDEO, frames, frames, [_shift(x) for x in dx])
    s = summarize_motion(path, jolts=3)
    assert len(s.jolts) == 3
    assert abs(s.jolts[0].time - 130.0) < 0.3 and abs(s.jolts[1].time - 170.0) < 0.3
    assert s.jolts[0].step > s.jolts[1].step > 2 * s.jolts[2].step
    assert abs(s.jolts[2].time - 130.0) >= 3.0 and abs(s.jolts[2].time - 170.0) >= 3.0


def test_sway_over_given_points(tmp_path):
    camera = Camera((0.0, 0.0, 6.0), 640, 360, focal=500.0)
    frames = np.arange(0, 1800, 2)
    to_frame = SwaySpec(seed=3).homographies(camera, frames / 30)
    to_ref = np.linalg.inv(to_frame)
    path = tmp_path / "m.motion.jsonl"
    write_motion(path, VIDEO, frames, frames, to_ref)
    area = [(100, 200), (540, 200), (600, 340), (40, 340)]
    s = summarize_motion(path, area)
    assert s.points == "pitch area" and s.point_count == 4
    worst = np.array(
        [np.linalg.norm(apply(h, np.array(area)) - area, axis=1).max() for h in to_ref]
    )
    stored = [displacement(h, 640, 360) >= 1.0 for h in to_ref]  # as write_motion does
    worst = np.where(stored, worst, 0.0)
    assert abs(s.displacement.max - worst.max()) < 1e-3
    assert abs(s.displacement.p95 - np.percentile(worst, 95)) < 1e-3
    # A swing of about a hertz: the picture changes a lot between measured frames.
    assert s.change.p95 > 0.2 * s.displacement.p95


def test_references_and_errors(tmp_path):
    path = tmp_path / "m.motion.jsonl"
    with MotionWriter.open(path, Header(video=VIDEO)) as w:
        w.write(Reference(id=0, frame=0, pts=0))
        for f in range(0, 60, 2):
            w.write(Motion(frame=f, pts=f, h=list(_shift(2.0).ravel()), error=0.5))
        w.write(Reference(id=1, frame=60, pts=60, to_previous=list(_shift(10.0).ravel())))
        for f in range(60, 90, 2):
            w.write(Motion(frame=f, pts=f, error=0.7))
        w.write(Reference(id=2, frame=90, pts=90))  # could not be related
        for f in range(90, 120, 2):
            w.write(Motion(frame=f, pts=f, error=1.5))
    s = summarize_motion(path)
    assert [(r.id, r.linked) for r in s.references] == [(0, True), (1, True), (2, False)]
    assert abs(s.references[1].time - 2.0) < 1e-9
    assert s.unlinked == 15
    assert abs(s.displacement.max - 10.0) < 1e-6  # through the second reference
    assert abs(s.error_median - 0.6) < 1e-9  # 30 frames at 0.5, 15 at 0.7, 15 at 1.5
    text = "\n".join(format_summary(s, short=True))
    assert "references: 3" in text and "(unrelated)" in text and "per 5" not in text


def test_cli_summary(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"")  # never opened: the motion file is given
    frames = np.arange(0, 300, 2)
    path = tmp_path / "m.motion.jsonl"
    write_motion(path, VIDEO, frames, frames, [_shift(4.0) for _ in frames])
    result = CliRunner().invoke(main, ["motion", str(video), "-o", str(path), "--summary"])
    assert result.exit_code == 0, result.output
    assert "median 4.0 px" in result.output
    result = CliRunner().invoke(
        main, ["motion", str(video), "-o", str(path), "--summary", "--json"]
    )
    assert json.loads(result.output)["displacement"]["max"] == 4.0
    missing = CliRunner().invoke(main, ["motion", str(video), "--summary"])
    assert missing.exit_code != 0
