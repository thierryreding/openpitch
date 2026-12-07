# SPDX-License-Identifier: GPL-3.0-or-later
"""Scoring an analysis against labels, and ``openpitch eval``."""

import json

import numpy as np
import pytest
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.evaluate import score_ball
from openpitch.core.schema.analysis import (
    Analysis,
    AnalysisVideo,
    AnalysisWriter,
    Detection,
    Frame,
    Header,
)
from openpitch.core.schema.annotations import VideoRef
from openpitch.core.schema.labels import SPARE, Label, Labels, labels_path

HASH = "opfp1:" + "ab" * 32
VIDEO = AnalysisVideo(
    content_hash=HASH, path_hint="g.mp4", width=640, height=360, time_base="1/30", frame_count=10
)


def ball(x, y, size=10, track=None, conf=0.1):
    return Detection(
        cls="ball",
        conf=conf,
        bbox=(x - size / 2, y - size / 2, x + size / 2, y + size / 2),
        track_id=track,
    )


def _analysis(path, chosen=True):
    params = {"stage": "track", "ball": {}} if chosen else {"stage": "detect"}
    with AnalysisWriter.open(path, Header(video=VIDEO, params=params)) as w:
        frames = {
            0: [ball(100, 100, track=1), ball(300, 300)],  # right
            1: [ball(110, 100), ball(300, 300, track=1)],  # wrong place, ball among candidates
            2: [ball(300, 300, track=1)],  # chosen, no ball there
            3: [],  # missed
            4: [ball(500, 50, track=1)],  # chosen, on a labeled non-ball, while no ball
            5: [ball(100, 100, track=1)],  # not labeled: does not count
        }
        for f, dets in frames.items():
            w.write(Frame(frame=f, pts=f, detections=dets))
    return path


def _labels(path):
    labels = Labels.open(path, VideoRef(content_hash=HASH, path_hint="g.mp4", time_base="1/30"))
    labels.set_ball(0, 0, (95, 95, 105, 105))
    labels.set_ball(1, 1, (105, 95, 115, 105))
    labels.set_ball(2, 2, None)
    labels.set_ball(3, 3, (200, 200, 210, 210))
    labels.set_ball(4, 4, None)
    labels.put(Label(frame=4, pts=4, cls="ball", bbox=(495, 45, 505, 55), verdict="not"))
    labels.set_ball(9, 9, None)  # not analyzed: does not count
    return labels


def test_ball_scores(tmp_path):
    analysis = Analysis.load(_analysis(tmp_path / "g.mp4.tracks.analysis.jsonl"))
    s = score_ball(analysis, _labels(tmp_path / "g.mp4.labels.jsonl"))
    assert (s.frames, s.with_ball, s.without_ball) == (5, 3, 2)
    assert (s.chosen, s.correct, s.wrong_place, s.when_none) == (4, 1, 1, 2)
    assert s.on_negatives == 1
    assert s.precision == pytest.approx(1 / 4) and s.recall == pytest.approx(1 / 3)
    assert s.detector_recall == pytest.approx(2 / 3)  # frames 0 and 1, not 3

    # A spare ball labeled where the ball was chosen (frame 5, not done for the ball):
    # counted as a choice on a spare, the frame still not scored.
    labels = Labels.load(tmp_path / "g.mp4.labels.jsonl")
    labels.put(Label(frame=5, pts=5, cls=SPARE, bbox=(95, 95, 105, 105), source="verified"))
    s = score_ball(analysis, labels)
    assert s.on_spares == 1 and s.frames == 5

    detect_only = Analysis.load(_analysis(tmp_path / "d.analysis.jsonl", chosen=False))
    s = score_ball(detect_only, Labels.load(tmp_path / "g.mp4.labels.jsonl"))
    assert not s.chosen_scored and s.chosen == 0 and s.detector_recall == pytest.approx(2 / 3)


def test_eval_cli_finds_the_labels_of_the_video(tmp_path):
    path = _analysis(tmp_path / "g.mp4.tracks.analysis.jsonl")
    runner = CliRunner()
    result = runner.invoke(main, ["eval", str(path)])
    assert result.exit_code != 0 and "no labels" in result.output
    _labels(labels_path(tmp_path / "g.mp4"))
    result = runner.invoke(main, ["eval", str(path)])
    assert result.exit_code == 0, result.output
    assert "5 labeled frames (3 with a ball, 2 without)" in result.output
    assert "precision 25%, recall 33%" in result.output
    result = runner.invoke(main, ["eval", str(path), "--json"])
    assert json.loads(result.output)["correct"] == 1


def test_scores_only_the_playing_time(tmp_path):
    analysis = Analysis.load(_analysis(tmp_path / "g.mp4.tracks.analysis.jsonl"))
    labels = _labels(tmp_path / "g.mp4.labels.jsonl")
    s = score_ball(analysis, labels, periods=[(0, 2)])  # frames 0 and 1 (pts = frame)
    assert (s.frames, s.correct, s.wrong_place) == (2, 1, 1)


def test_interpolated_balls_are_scored_apart(tmp_path):
    def filled(x, y):
        return ball(x, y, track=1).model_copy(update={"interpolated": True})

    path = tmp_path / "g.mp4.tracks.analysis.jsonl"
    with AnalysisWriter.open(path, Header(video=VIDEO, params={"stage": "track", "ball": {}})) as w:
        frames = {
            0: [ball(100, 100, track=1)],  # detected, right
            1: [filled(105, 100)],  # filled in, on the ball
            2: [filled(300, 300)],  # filled in, no ball there
            3: [filled(150, 200)],  # filled in, off the ball: not a detector hit
        }
        for f, dets in frames.items():
            w.write(Frame(frame=f, pts=f, detections=dets))
    labels = Labels.open(
        tmp_path / "g.mp4.labels.jsonl",
        VideoRef(content_hash=HASH, path_hint="g.mp4", time_base="1/30"),
    )
    labels.set_ball(0, 0, (95, 95, 105, 105))
    labels.set_ball(1, 1, (100, 95, 110, 105))
    labels.set_ball(2, 2, None)
    labels.set_ball(3, 3, (95, 95, 105, 105))
    s = score_ball(Analysis.load(path), labels)
    assert (s.chosen, s.correct, s.wrong_place, s.when_none) == (4, 2, 1, 1)
    assert s.recall == pytest.approx(2 / 3) and s.precision == pytest.approx(2 / 4)
    d, i = s.detected, s.interpolated
    assert (d.chosen, d.correct, d.precision) == (1, 1, 1.0)
    assert (i.chosen, i.correct, i.wrong_place, i.when_none) == (3, 1, 1, 1)
    assert d.recall + i.recall == pytest.approx(s.recall)
    # The detector found the ball in frame 0 only: a filled-in ball is not a candidate.
    assert s.detector_recall == pytest.approx(1 / 3)
    result = CliRunner().invoke(main, ["eval", str(path), "--labels", str(labels.path)])
    assert result.exit_code == 0, result.output
    assert "detected: 1 frames, precision 100%" in result.output
    assert "interpolated: 3 frames, precision 33%" in result.output


def test_filled_in_balls_by_their_gap_ends(tmp_path):
    def filled(x, y):
        return ball(x, y, track=1).model_copy(update={"interpolated": True})

    path = tmp_path / "g.mp4.tracks.analysis.jsonl"
    with AnalysisWriter.open(path, Header(video=VIDEO, params={"stage": "track", "ball": {}})) as w:
        frames = {
            # Track 1 rests at (300, 300); the ball is at (100, 100), a candidate.
            0: [ball(300, 300, track=1)],
            1: [filled(300, 300), ball(100, 100)],
            2: [ball(301, 300, track=1)],
            # Track 1 moves from (100, 100) to (300, 100); the ball stayed at the start.
            3: [ball(100, 100, track=1)],
            4: [filled(150, 100)],
            5: [filled(200, 100)],
            6: [ball(300, 100, track=1)],
        }
        for f, dets in frames.items():
            w.write(Frame(frame=f, pts=f, detections=dets))
    labels = Labels.open(
        tmp_path / "g.mp4.labels.jsonl",
        VideoRef(content_hash=HASH, path_hint="g.mp4", time_base="1/30"),
    )
    labels.set_ball(1, 1, (95, 95, 105, 105))
    labels.set_ball(4, 4, (95, 95, 105, 105))
    labels.set_ball(5, 5, (195, 95, 205, 105))  # on the line: right
    s = score_ball(Analysis.load(path), labels, frames=True)
    g = s.gaps
    assert (g.still, g.still_correct) == (1, 0)
    assert (g.moving, g.moving_correct, g.moving_at_end) == (2, 1, 1)
    assert g.wrong_with_candidate == 1
    by = {e.frame: e for e in s.errors}
    assert by[1].gap_frames == 1 and by[1].ends_apart == pytest.approx(0.1)
    assert by[4].gap_frames == 2 and by[4].ends_apart == pytest.approx(20.0)
    result = CliRunner().invoke(main, ["eval", str(path), "--labels", str(labels.path)])
    assert "gap ends at one spot: 1 (0 right); apart: 2 (1 right, 1 wrong" in result.output


def test_eval_lists_the_wrong_frames(tmp_path):
    analysis = Analysis.load(_analysis(tmp_path / "g.mp4.tracks.analysis.jsonl"))
    labels = _labels(labels_path(tmp_path / "g.mp4"))
    assert score_ball(analysis, labels).errors == []  # only on request
    errors = score_ball(analysis, labels, frames=True).errors
    by_frame = {e.frame: e for e in errors}
    assert [e.frame for e in errors] == [1, 2, 3, 4]
    assert by_frame[1].kind == "elsewhere" and by_frame[1].candidate_on_ball
    assert by_frame[1].distance == pytest.approx(np.hypot(190, 200))
    assert by_frame[2].kind == "no_ball" and by_frame[2].label is None
    assert by_frame[3].kind == "missed" and not by_frame[3].candidate_on_ball
    assert by_frame[3].chosen is None and by_frame[3].label == (205, 205)
    assert by_frame[4].kind == "no_ball" and by_frame[4].on_negative
    assert by_frame[3].time == pytest.approx(3 / 30)

    result = CliRunner().invoke(
        main, ["eval", str(tmp_path / "g.mp4.tracks.analysis.jsonl"), "--frames"]
    )
    assert result.exit_code == 0, result.output
    assert "wrong frames: 4" in result.output
    assert "0:00.10        3  no ball chosen, the detector did not find it" in result.output
    assert "the detector had it (ball selection)" in result.output
    result = CliRunner().invoke(
        main, ["eval", str(tmp_path / "g.mp4.tracks.analysis.jsonl"), "--frames", "--json"]
    )
    assert len(json.loads(result.output)["errors"]) == 4
    result = CliRunner().invoke(
        main, ["eval", str(tmp_path / "g.mp4.tracks.analysis.jsonl"), "--json"]
    )
    assert "errors" not in json.loads(result.output)
