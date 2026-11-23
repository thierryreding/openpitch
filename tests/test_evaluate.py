# SPDX-License-Identifier: GPL-3.0-or-later
"""Scoring an analysis against labels, and ``openpitch eval``."""

import json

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
from openpitch.core.schema.labels import Label, Labels, labels_path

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
