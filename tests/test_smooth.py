# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoothed pitch positions on synthetic tracks (docs/decisions/0023)."""

import numpy as np
import pytest

from openpitch.core.pitch.calibration import Camera, CameraPose, calibrate, rotation_vector
from openpitch.core.pitch.lens import PinholeLens
from openpitch.core.pitch.model import PitchDims, landmarks
from openpitch.core.pitch.project import Position, Projector
from openpitch.core.pitch.smooth import (
    SmoothSpec,
    _windows,
    measurement_cov,
    smooth,
    smooth_many,
    smooth_positions,
)

SPEC = SmoothSpec()


def _path_length(p: np.ndarray) -> float:
    return float(np.hypot(*np.diff(p, axis=0).T).sum())


def _noisy(truth: np.ndarray, jac: np.ndarray, height: float, rng) -> np.ndarray:
    """``truth`` plus pixel noise of a box ``height`` px tall, through ``jac``."""
    s = SPEC.pixel_error + SPEC.box_error * height
    return truth + np.einsum("nij,nj->ni", jac, rng.normal(0.0, s, (len(truth), 2)))


def _far_side(n: int) -> np.ndarray:
    """Meters per pixel on the far side of a pitch from a low camera: 0.1 m across,
    1 m of depth per pixel down the picture."""
    return np.tile(np.array([[0.1, 0.0], [0.0, 1.0]]), (n, 1, 1))


@pytest.mark.parametrize("stride", [1, 2, 4])
def test_a_straight_run_far_away_gets_its_distance_back(stride):
    rng = np.random.default_rng(stride)
    t = np.arange(0, 20, 1 / 60)[::stride]
    truth = np.column_stack([-30 + 4.0 * t, np.full(len(t), 25.0)])
    jac = _far_side(len(t))
    raw = _noisy(truth, jac, 30.0, rng)
    xy, v, ok = smooth(t, raw, measurement_cov(jac, np.full(len(t), 30.0), SPEC))
    true_d = _path_length(truth)
    raw_err = abs(_path_length(raw) - true_d) / true_d
    smooth_err = abs(_path_length(xy) - true_d) / true_d
    assert raw_err > 2.0  # the jitter alone "runs" more than the player
    assert smooth_err < 0.05
    assert smooth_err < raw_err / 40
    rms_raw = np.sqrt(((raw - truth) ** 2).sum(axis=1).mean())
    rms = np.sqrt(((xy - truth) ** 2).sum(axis=1).mean())
    assert rms < rms_raw / 3
    assert np.allclose(np.median(v, axis=0), (4.0, 0.0), atol=0.2)
    assert ok.all()


def test_a_curved_run_is_not_cut_short():
    rng = np.random.default_rng(3)
    t = np.arange(0, 30, 1 / 30)
    truth = np.column_stack([8 * np.cos(t / 3), 8 * np.sin(t / 3)])  # 2.7 m/s in a circle
    jac = np.tile(np.eye(2) * 0.15, (len(t), 1, 1))
    raw = _noisy(truth, jac, 40.0, rng)
    xy, _, _ = smooth(t, raw, measurement_cov(jac, np.full(len(t), 40.0), SPEC))
    true_d = _path_length(truth)
    assert abs(_path_length(xy) - true_d) / true_d < 0.03
    assert np.abs(xy - truth).max() < 0.5


def test_noise_that_grows_with_depth_is_weighted_by_the_calibration():
    """Walking away from the camera: near detections are precise, far ones are not.
    The calibration's noise beats one noise for all."""
    rng = np.random.default_rng(5)
    t = np.arange(0, 20, 1 / 25)
    truth = np.column_stack([np.full(len(t), 5.0), -30 + 3.0 * t])  # 60 m, near to far
    depth = np.linspace(0.05, 1.2, len(t))  # meters per pixel along y
    jac = np.zeros((len(t), 2, 2))
    jac[:, 0, 0] = depth / 8
    jac[:, 1, 1] = depth
    raw = _noisy(truth, jac, 25.0, rng)
    true_d = _path_length(truth)
    weighted, _, _ = smooth(t, raw, measurement_cov(jac, np.full(len(t), 25.0), SPEC))
    mean = measurement_cov(jac, np.full(len(t), 25.0), SPEC).mean(axis=0)
    flat, _, _ = smooth(t, raw, np.tile(mean, (len(t), 1, 1)))
    err_w = np.sqrt(((weighted - truth) ** 2).sum(axis=1).mean())
    err_f = np.sqrt(((flat - truth) ** 2).sum(axis=1).mean())
    assert err_w < err_f
    assert abs(_path_length(weighted) - true_d) / true_d < 0.05
    assert abs(_path_length(raw) - true_d) / true_d > 1.0


def test_an_outlier_is_skipped_by_the_gate():
    rng = np.random.default_rng(7)
    t = np.arange(0, 10, 1 / 30)
    truth = np.column_stack([2.0 * t, np.zeros(len(t))])
    jac = np.tile(np.eye(2) * 0.1, (len(t), 1, 1))
    raw = _noisy(truth, jac, 20.0, rng)
    raw[150] += (0.0, 12.0)  # another person's box for one frame
    xy, _, ok = smooth(t, raw, measurement_cov(jac, np.full(len(t), 20.0), SPEC))
    assert not ok[150] and ok.sum() >= len(t) - 3
    assert np.abs(xy[145:156, 1]).max() < 0.3


def test_long_segments_are_smoothed_in_overlapping_windows():
    windows = _windows(1300, 512, 64)
    kept = [i for _, _, a, b in windows for i in range(a, b)]
    assert kept == list(range(1300))
    assert all(end - start <= 512 for start, end, _, _ in windows)
    rng = np.random.default_rng(11)
    t = np.arange(0, 60, 1 / 25)  # 1500 detections, three windows
    truth = np.column_stack([-20 + 0.5 * t, 10 * np.sin(t / 10)])
    jac = np.tile(np.eye(2) * 0.3, (len(t), 1, 1))
    raw = _noisy(truth, jac, 20.0, rng)
    cov = measurement_cov(jac, np.full(len(t), 20.0), SPEC)
    windowed, _, _ = smooth(t, raw, cov)
    whole, _, _ = smooth(t, raw, cov, spec=SmoothSpec(window=4096))
    assert np.abs(windowed - whole).max() < 0.02


def test_many_segments_at_once_match_one_at_a_time():
    rng = np.random.default_rng(13)
    items = []
    for n in (5, 40, 700):
        t = np.sort(rng.uniform(0, n / 20, n))
        t += np.arange(n) * 1e-6  # strictly increasing
        xy = rng.normal(0, 1, (n, 2)) + t[:, None]
        items.append((t, xy, np.tile(np.eye(2) * 0.04, (n, 1, 1)), 3.0))
    together = smooth_many(items)
    for item, (xy, v, ok) in zip(items, together, strict=True):
        alone = smooth(*item)
        assert np.allclose(xy, alone[0]) and np.allclose(v, alone[1])
        assert (ok == alone[2]).all()


def _position(track, pts, x, y, team=0, role="player", jac=(0.1, 0, 0, 0.1), cls="player"):
    return Position(
        frame=pts,
        pts=pts,
        track_id=track,
        cls=cls,
        team=team,
        x=x,
        y=y,
        approximate=cls == "ball",
        outside=False,
        role=role,
        jacobian=jac,
        box_height=20.0,
    )


def test_tracks_are_split_at_gaps_and_class_changes():
    rows = []
    for pts in range(0, 100):  # pts in 1/50 s: two seconds
        rows.append(_position(1, pts, pts / 50, 0.0))
    for pts in range(200, 300):  # after a gap of 2 s: a new segment
        rows.append(_position(1, pts, pts / 50, 0.0))
    for pts in range(0, 50):
        rows.append(_position(2, pts, 0.0, 1.0, team=0))
    for pts in range(50, 100):  # an identity switch: the other team from here on
        rows.append(_position(2, pts, 0.0, 1.0, team=1))
    rows.append(_position(None, 5, 0.0, 0.0))  # untracked: left out
    rows.append(_position(3, 5, float("nan"), 0.0))  # off the ground: left out
    tracks = smooth_positions(reversed(rows), 1 / 50)
    spans = sorted((t.track_id, t.team, round(t.start, 2), round(t.end, 2)) for t in tracks)
    assert spans == [(1, 0, 0.0, 1.98), (1, 0, 4.0, 5.98), (2, 0, 0.0, 0.98), (2, 1, 1.0, 1.98)]
    track = next(t for t in tracks if t.track_id == 1 and t.start == 0)
    assert np.allclose(track.at(np.array([0.5, 1.0, 3.0]))[:2, 0], (0.5, 1.0), atol=0.05)
    assert np.isnan(track.at(np.array([3.0]))).all()
    assert track.distance() == pytest.approx(1.98, abs=0.05)


def test_the_ball_gets_more_process_noise():
    t = np.arange(0, 2, 1 / 50)
    x = np.where(t < 1, 0.0, (t - 1) * 20.0)  # a kick: 0 to 20 m/s at once
    rows = [_position(9, i, float(v), 0.0, team=None, role=None, cls="ball") for i, v in
            enumerate(x)]  # fmt: skip
    ball = smooth_positions(rows, 1 / 50)[0]
    person = smooth_positions([_position(9, p.pts, p.x, p.y) for p in rows], 1 / 50)[0]
    late = t > 1.3
    assert np.abs(ball.xy[late, 0] - x[late]).max() < np.abs(person.xy[late, 0] - x[late]).max()


def test_meters_per_pixel_grow_towards_the_far_side():
    dims = PitchDims()
    lens = PinholeLens(width=1920, height=1080, fx=900.0, fy=900.0, cx=960, cy=540,
                       source="given")  # fmt: skip
    c = np.array([0.0, -38.0, 5.0])
    forward = np.array([0.0, 5.0, 0.0]) - c
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    r = np.stack([right, np.cross(forward, right), forward])
    camera = Camera(lens, CameraPose(position=tuple(c), rotation=tuple(rotation_vector(r))))
    from openpitch.core.pitch.calibration import CalibrationPoint

    lm = landmarks(dims)
    names = ["corner_far_left", "corner_far_right", "corner_near_left", "corner_near_right",
             "centre", "halfway_far"]  # fmt: skip
    points = [
        CalibrationPoint(name=n, image=tuple(camera.to_image(np.array([lm[n]]))[0][0]))
        for n in names
    ]
    projector = Projector(calibrate(points, lens, dims), dims)
    near, far = camera.to_image(np.array([(0.0, -30.0), (0.0, 30.0)]))[0]
    j = projector.jacobian(np.array([near, far]))
    depth = np.abs(j[:, 1, 1])  # meters of y per pixel down the picture
    assert depth[1] > 5 * depth[0]
    assert depth[1] > 5 * np.abs(j[1, 0, 0])  # far away, depth is much coarser than across
    # The derivative matches a step of one pixel.
    step = projector.to_pitch(np.array([far + (0.0, 1.0)])) - projector.to_pitch(np.array([far]))
    assert np.allclose(step[0], j[1][:, 1], rtol=0.05)
