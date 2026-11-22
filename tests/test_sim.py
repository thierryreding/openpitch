# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic matches: scene, camera, detection noise, metrics."""

import numpy as np
import pytest

from openpitch.core.pitch import PitchArea
from openpitch.core.schema.analysis import Analysis
from openpitch.core.sim import (
    Camera,
    NoiseSpec,
    SceneSpec,
    ball_metrics,
    simulate,
    synthesize,
    tracking_metrics,
)
from openpitch.core.track.run import track_analysis

SMALL = SceneSpec(per_team=4, spectators=3, duration=10.0, length=40, width=25)


def test_simulation_is_deterministic():
    a, b = simulate(SMALL), simulate(SMALL)
    assert np.array_equal(a.people, b.people) and np.array_equal(a.ball, b.ball)
    c = simulate(SceneSpec(**{**SMALL.__dict__, "seed": 1}))
    assert not np.array_equal(a.people, c.people)
    players = a.people[:, a.roles == "player"]
    speed = np.hypot(*np.diff(players, axis=0).T) * SMALL.fps
    assert speed.max() <= 7.5 and np.median(speed) > 0.3
    assert (a.ball[:, 2] >= 0.1).all()


@pytest.mark.parametrize("kind", ["cylinder", "pinhole"])
def test_projection(kind):
    camera = Camera.for_pitch(60, 40, kind=kind)
    (near, far), _ = camera.project(np.array([(30, 0, 0), (30, 40, 0)], float))
    assert near[1] > far[1]  # the near touchline is lower in the image
    assert abs(near[0] - camera.width / 2) < 1 and abs(far[0] - camera.width / 2) < 1
    boxes = camera.person_boxes(np.array([(30, 2), (30, 35)], float), np.array([1.5, 1.5]))
    heights = boxes[:, 3] - boxes[:, 1]
    assert heights[0] > 3 * heights[1] > 0  # boxes shrink with distance
    (behind,), _ = camera.project(np.array([(30, -20, 0)], float))
    assert np.isnan(behind).all()


def test_pitch_area_surrounds_the_pitch():
    camera = Camera.for_pitch(60, 40)
    area = PitchArea(camera.pitch_area(60, 40))
    inside, _ = camera.project(np.array([(30, 20, 0), (2, 2, 0), (58, 38, 0)], float))
    outside, _ = camera.project(np.array([(30, 45, 0)], float))
    assert area.contains(inside).all() and not area.contains(outside).any()


def test_detections_track_and_score(tmp_path):
    scene = simulate(SMALL)
    camera = Camera.for_pitch(SMALL.length, SMALL.width)
    det = tmp_path / "s.analysis.jsonl"
    truth = synthesize(scene, camera, det)
    analysis = Analysis.load(det)
    assert len(analysis.frames) == len(truth.frames) == 300
    assert analysis.header.params["stage"] == "detect"
    # Leaves, lights and boots: more ball candidates than balls.
    balls = sum(d.cls == "ball" for f in analysis.frames.values() for d in f.detections)
    assert balls > truth.ball_detected.sum()

    result = track_analysis(det, tmp_path / "t.jsonl", area=truth.area)
    tracked = Analysis.load(result.output)
    t = tracking_metrics(tracked, truth)
    assert t.people == 9 and t.mota > 0.5 and t.mostly_tracked > 0.8
    b = ball_metrics(tracked, truth)
    assert b.chosen > 0 and b.precision > 0.5

    # Same seed, same detections.
    again = synthesize(scene, camera, tmp_path / "again.jsonl")
    assert Analysis.load(tmp_path / "again.jsonl").frames == analysis.frames
    assert np.array_equal(again.ball, truth.ball)


def test_metrics_of_perfect_tracks_are_perfect(tmp_path):
    scene = simulate(SMALL)
    camera = Camera.for_pitch(SMALL.length, SMALL.width)
    path = tmp_path / "oracle.jsonl"
    truth = synthesize(scene, camera, path, noise=NoiseSpec.perfect(), oracle=True, stride=2)
    analysis = Analysis.load(path)
    t = tracking_metrics(analysis, truth)
    assert (t.missed, t.false_positives, t.id_switches, t.fragmentations) == (0, 0, 0, 0)
    assert t.mota == 1.0 and t.idf1 == 1.0 and t.mostly_tracked == 1.0
    assert t.tracks == t.people == 9
    b = ball_metrics(analysis, truth)
    assert b.precision == b.recall == b.selection_recall == 1.0 and b.segments == 1
