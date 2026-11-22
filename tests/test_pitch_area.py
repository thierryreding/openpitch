# SPDX-License-Identifier: GPL-3.0-or-later
"""The pitch area: point in polygon, distance to the outline, the margin."""

import numpy as np
import pytest

from openpitch.core.pitch import PitchArea, foot_points

# A trapezoid, like a pitch seen from the side: wide near the camera, narrow far away.
PITCH = PitchArea([(100, 100), (900, 100), (1000, 500), (0, 500)])


def test_contains():
    points = [(500, 300), (50, 120), (950, 300), (500, 99), (500, 501), (20, 480)]
    assert PITCH.contains(points).tolist() == [True, False, False, False, False, True]


def test_concave_polygon():
    # An L shape: the notch is outside.
    area = PitchArea([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)])
    assert area.contains([(2, 8), (8, 2), (8, 8)]).tolist() == [True, True, False]


def test_distance_to_the_outline():
    d = PITCH.distance([(500, 90), (500, 300), (-30, 500)])
    assert np.allclose(d, [10, 200, 30])


def test_on_pitch_by_the_feet_with_a_margin_by_height():
    def person(cx, foot_y, h):
        return [cx - h / 4, foot_y - h, cx + h / 4, foot_y]

    boxes = [
        person(500, 300, 60),  # on the pitch
        person(500, 515, 100),  # near the camera, a step outside: 15 px < 0.3 * 100
        person(500, 515, 40),  # far smaller, same distance: 15 px > 0.3 * 40
        person(500, 102, 40),  # head outside, feet just inside the far line
        person(500, 50, 40),  # behind the far line
    ]
    assert PITCH.on_pitch(boxes, margin=0.3).tolist() == [True, True, False, True, False]
    assert PITCH.on_pitch(boxes).tolist() == [True, False, False, True, False]  # 0.1
    assert PITCH.on_pitch(boxes, margin=0).tolist() == [True, False, False, True, False]
    assert PITCH.on_pitch(np.zeros((0, 4))).tolist() == []


def test_foot_points_and_validation():
    assert foot_points([[0, 0, 10, 20]]).tolist() == [[5, 20]]
    with pytest.raises(ValueError):
        PitchArea([(0, 0), (1, 1)])
