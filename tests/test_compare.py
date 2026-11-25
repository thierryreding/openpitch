# SPDX-License-Identifier: GPL-3.0-or-later
"""Comparing two analyses of one video (``openpitch compare``)."""

import json

import pytest
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.compare import CompareError, compare_analyses, run_params
from openpitch.core.schema.analysis import AnalysisVideo, AnalysisWriter, Detection, Frame, Header
from openpitch.core.schema.annotations import Annotations, VideoRef, View, annotations_path

HASH = "opfp1:" + "ef" * 32
VIDEO = AnalysisVideo(
    content_hash=HASH, path_hint="g.mp4", width=640, height=360, time_base="1/10", frame_count=900
)
AREA = [(0, 100), (640, 100), (640, 360), (0, 360)]


def ball(x, y, track=None):
    return Detection(cls="ball", conf=0.2, bbox=(x - 4, y - 4, x + 4, y + 4), track_id=track)


def person(x, foot_y, height):
    return Detection(cls="person", conf=0.9, bbox=(x - 10, foot_y - height, x + 10, foot_y))


def _write(path, params, frames, video=VIDEO):
    with AnalysisWriter.open(path, Header(video=video, params=params)) as w:
        for f, dets in frames.items():
            w.write(Frame(frame=f, pts=f, detections=dets))
    return path


def _people():
    # One far player on the area (small), one near (big), a spectator above the area.
    return [person(100, 150, 40), person(300, 300, 120), person(500, 60, 100)]


@pytest.fixture
def runs(tmp_path):
    """Two tracked runs over 60 s at 10 frames/s (every frame analyzed)."""
    a_frames, b_frames = {}, {}
    for f in range(0, 600):
        moving = (100 + f, 200)  # the real ball, rolling
        leaf = (400, 250)  # a leaf that looks like a resting ball
        a, b = [*_people(), ball(*leaf)], [*_people(), ball(*leaf)]
        if f < 200:  # both choose the ball
            a.append(ball(*moving, track=1))
            b.append(ball(*moving, track=1))
        elif f < 300:  # A takes the leaf (B has it as a candidate), B the ball
            a[-1] = ball(*leaf, track=1)
            b.append(ball(*moving, track=1))
        elif f < 380:  # only A chooses: the leaf; B had it among its candidates
            a[-1] = ball(*leaf, track=1)
        elif f < 400:  # only B chooses, at a spot where A had no candidate
            b.append(ball(3 * f - 900, 300, track=2))
        a_frames[f], b_frames[f] = a, b
    b_frames[600] = _people()  # one frame only B analyzed
    pa = {"stage": "track", "stride": 1, "tiles": {"size": 640}, "motion": {"file": "m"}}
    pb = {"stage": "track", "stride": 1, "tiles": {"size": 1280}}
    a = _write(tmp_path / "g.mp4.analysis.jsonl", pa, a_frames)
    b = _write(tmp_path / "g.mp4.other.analysis.jsonl", pb, b_frames)
    return a, b


def test_compare_tracked_runs(runs, tmp_path):
    a, b = runs
    c = compare_analyses(a, b)
    assert (c.frames_a, c.frames_b, c.common) == (600, 601, 600)
    assert not c.area and c.a_per_frame.people == 3 and c.a_per_frame.people_on_area is None
    bc = c.ball
    assert bc.a_tracked and bc.b_tracked
    assert (bc.a_chosen, bc.b_chosen) == (380, 320)
    assert (bc.both, bc.same, bc.different) == (300, 200, 100)
    assert (bc.a_only, bc.b_only) == (80, 20)
    # A's leaf: 180 frames (100 apart + 80 alone), B had a candidate there every time.
    assert bc.a_spot_b_candidate == 180 and bc.a_cluster_count == 1
    leaf = bc.a_clusters[0]
    assert leaf.frames == 180 and leaf.still and (leaf.x, leaf.y) == (400, 250)
    assert abs(leaf.start - 20.0) < 1e-9 and abs(leaf.end - 37.9) < 1e-9
    assert leaf.other_had_candidate == 180
    # B's: the rolling ball while A had the leaf, then its own spot.
    assert bc.b_cluster_count == 2
    rolling, other = sorted(bc.b_clusters, key=lambda k: k.start)
    assert rolling.frames == 100 and not rolling.still and rolling.other_had_candidate == 0
    assert other.frames == 20 and other.first_frame == 380 and not other.still
    assert "tiles.size" in c.differs and "motion.file" in c.differs
    assert "stride" not in c.differs

    result = CliRunner().invoke(main, ["compare", str(a), str(b)])
    assert result.exit_code == 0, result.output
    out = result.output
    assert "same place in 200 (66.7%)" in out
    assert "180 frames over 18 s at (400, 250) from 0:20 (frame 200), still" in out
    assert "tiles.size" in out and "motion.file" in out
    assert "180 frames in 1 cluster;" in out
    data = json.loads(CliRunner().invoke(main, ["compare", "--json", str(a), str(b)]).output)
    assert data["ball"]["a_only"] == 80


def test_compare_on_the_pitch_area_and_untracked(tmp_path):
    frames = {f: [*_people(), ball(200, 200), ball(300, 150)] for f in range(0, 100, 2)}
    tracked = {f: [*_people(), ball(200, 200, track=1), ball(300, 150)] for f in range(0, 100, 2)}
    a = _write(tmp_path / "g.mp4.analysis.jsonl", {"stage": "detect", "stride": 2}, frames)
    b = _write(tmp_path / "g.mp4.tracks.analysis.jsonl", {"stage": "track"}, tracked)
    ref = VideoRef(content_hash=HASH, path_hint="g.mp4", time_base="1/10")
    Annotations.open(annotations_path(tmp_path / "g.mp4"), ref).put_view(View(area=AREA))
    c = compare_analyses(a, b)
    assert c.area and c.common == 50
    assert c.a_per_frame.people_on_area == 2 and c.a_per_frame.small_on_area == 1
    assert c.a_per_frame.candidates == 2
    assert not c.ball.a_tracked and c.ball.b_chosen == 50
    assert c.ball.b_spot_a_candidate == 50 and c.ball.both == 0 and not c.ball.b_clusters
    out = CliRunner().invoke(main, ["compare", str(a), str(b)]).output
    assert "A: not tracked" in out and "in 50 (100.0%) of those frames" in out
    assert "people on the pitch area" in out


def test_compare_refuses_other_videos(tmp_path):
    other = VIDEO.model_copy(update={"content_hash": "opfp1:" + "00" * 32})
    a = _write(tmp_path / "a.analysis.jsonl", {}, {0: []})
    b = _write(tmp_path / "b.analysis.jsonl", {}, {0: []}, video=other)
    with pytest.raises(CompareError, match="different videos"):
        compare_analyses(a, b)
    result = CliRunner().invoke(main, ["compare", str(a), str(b)])
    assert result.exit_code != 0 and "different videos" in result.output


def test_run_params_lift_the_detection_settings():
    tracked = {
        "stage": "track",
        "detections": {"file": "x", "params": {"stage": "detect", "stride": 2}},
        "tracker": {"high": 0.5},
    }
    assert run_params(tracked) == {
        "stride": 2,
        "detections.file": "x",
        "stage": "track",
        "tracker.high": 0.5,
    }
