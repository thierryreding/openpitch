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


def test_sway_angles_and_knock():
    from openpitch.core.sim import SwaySpec

    t = np.arange(0, 60, 1 / 30)
    calm = SwaySpec().angles(t)
    assert calm.shape == (len(t), 3)
    assert np.abs(calm[:, 0]).max() <= 0.5 + 0.2 + 1e-9  # swing plus drift
    assert np.abs(calm[:, 0]).max() > 0.3 and np.abs(np.diff(calm[:, 0])).max() < 0.2
    knocked = SwaySpec(knock_at=30.0).angles(t)
    assert np.allclose(knocked[t < 30], calm[t < 30])
    assert np.allclose(knocked[t >= 30] - calm[t >= 30], (1.5, 0.8, 0.3))


def test_sway_moves_the_picture_and_truth_maps_it_back(tmp_path):
    from openpitch.core.motion import map_boxes
    from openpitch.core.sim import SwaySpec

    scene = simulate(SMALL)
    camera = Camera.for_pitch(SMALL.length, SMALL.width)
    still = synthesize(scene, camera, tmp_path / "a.jsonl", noise=NoiseSpec.perfect())
    swayed = synthesize(
        scene, camera, tmp_path / "b.jsonl", noise=NoiseSpec.perfect(), sway=SwaySpec()
    )
    assert still.motion is None and swayed.motion.shape == (len(swayed.frames), 3, 3)
    assert swayed.area == still.area  # drawn on the reference picture
    moved, back = [], []
    for k in range(0, len(swayed.frames), 15):
        a, b = still.boxes[k], swayed.boxes[k]
        if len(a) != len(b) or not np.array_equal(still.ids[k], swayed.ids[k]):
            continue  # someone at the image edge came into view or left it
        moved.append(np.abs(a - b).max())
        back.append(np.abs(map_boxes(b, swayed.motion[k]) - a).max())
    assert np.median(moved) > 5 and max(back) < 1.0


def test_filling_ball_gaps_raises_recall_and_keeps_precision(tmp_path):
    from openpitch.core.track.ball import BallSpec

    scene = simulate(SMALL)
    camera = Camera.for_pitch(SMALL.length, SMALL.width)
    det = tmp_path / "s.analysis.jsonl"
    truth = synthesize(scene, camera, det, noise=NoiseSpec(ball_dropout=0.3), stride=2)
    off = track_analysis(det, tmp_path / "off.jsonl", area=truth.area, ball=BallSpec(fill_gap=0))
    on = track_analysis(det, tmp_path / "on.jsonl", area=truth.area)
    assert off.ball_interpolated == 0 and on.ball_interpolated > 0
    b_off = ball_metrics(Analysis.load(off.output), truth)
    b_on = ball_metrics(Analysis.load(on.output), truth)
    assert b_on.chosen == b_off.chosen + on.ball_interpolated
    assert b_on.recall > b_off.recall + 0.05
    assert b_on.precision > b_off.precision - 0.03


def test_spots_on_the_fence_above_the_area_are_not_taken_for_the_ball(tmp_path):
    from openpitch.core.track.ball import BallSpec

    spec = SceneSpec(**{**SMALL.__dict__, "duration": 30.0})
    scene = simulate(spec)
    camera = Camera.for_pitch(spec.length, spec.width)
    det = tmp_path / "s.analysis.jsonl"
    # The ball out of the picture for 10 s: only false candidates to choose from.
    noise = NoiseSpec(fence=3, ball_gone=(10.0, 20.0))
    truth = synthesize(scene, camera, det, noise=noise)
    area = PitchArea(truth.area)
    runs = {}
    for name, ball in (("off", BallSpec(air_hits=0)), ("on", BallSpec())):
        result = track_analysis(det, tmp_path / f"{name}.jsonl", area=truth.area, ball=ball)
        analysis = Analysis.load(result.output)
        above = 0
        for frame in analysis.frames.values():
            for d in frame.detections:
                if d.cls == "ball" and d.track_id is not None and not d.interpolated:
                    x1, y1, x2, y2 = d.bbox
                    above += not area.contains(np.array([[(x1 + x2) / 2, (y1 + y2) / 2]]))[0]
        runs[name] = above, ball_metrics(analysis, truth)
    assert runs["off"][0] > 0  # without the test, the fence is taken while the ball is gone
    assert runs["on"][0] == 0
    assert runs["on"][1].precision > runs["off"][1].precision
    assert runs["on"][1].recall > runs["off"][1].recall - 0.02
