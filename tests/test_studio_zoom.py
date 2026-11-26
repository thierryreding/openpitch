# SPDX-License-Identifier: GPL-3.0-or-later
"""The video view's zoom arithmetic, without Qt."""

import pytest

from openpitch.studio.zoom import MAX_SCALE, MIN_RANGE, Zoom

SIZE = (3840, 2160)
FIT = (40.0, 0.0, 960.0, 540.0)  # 0.25 screen pixels per source pixel


def _source(target, pos):
    left, top, w, h = target
    return (pos[0] - left) * SIZE[0] / w, (pos[1] - top) * SIZE[1] / h


def test_fit_is_the_whole_picture():
    zoom = Zoom()
    assert not zoom.zoomed and zoom.target(FIT, FIT, SIZE) == FIT
    assert zoom.limit(FIT, SIZE) == MAX_SCALE / 0.25  # 32x: 8 screen pixels per pixel
    assert Zoom().limit((0, 0, 640, 480), (64, 48)) == MIN_RANGE  # a small video


def test_zoom_about_the_cursor_keeps_the_point_under_it():
    zoom = Zoom()
    pos = (300.0, 200.0)
    before = _source(zoom.target(FIT, FIT, SIZE), pos)
    for step in (1.25, 1.25, 2.0, 3.0):
        assert zoom.zoom_at(FIT, FIT, SIZE, pos, step)
        after = _source(zoom.target(FIT, FIT, SIZE), pos)
        assert after == pytest.approx(before)
    assert zoom.factor == pytest.approx(1.25 * 1.25 * 6)


def test_zoom_stops_at_the_limits_and_clamps_to_the_picture():
    zoom = Zoom()
    assert not zoom.zoom_at(FIT, FIT, SIZE, (500, 270), 0.5)  # never smaller than fit
    zoom.zoom_at(FIT, FIT, SIZE, (500, 270), 1000)
    assert zoom.factor == zoom.limit(FIT, SIZE)
    assert zoom.scale(FIT, SIZE) == pytest.approx(MAX_SCALE)
    # Zoom in at the top left corner: the picture still covers the view.
    zoom.reset()
    zoom.zoom_at(FIT, FIT, SIZE, (40, 0), 4)
    left, top, w, h = zoom.target(FIT, FIT, SIZE)
    assert (left, top) == (40, 0) and w == 4 * 960
    zoom.pan(FIT, FIT, SIZE, 100, 100)  # cannot pan past the edge
    assert zoom.target(FIT, FIT, SIZE)[:2] == (40, 0)
    zoom.pan(FIT, FIT, SIZE, -100, -50)
    assert zoom.target(FIT, FIT, SIZE)[:2] == (-60, -50)


def test_center_on_and_reset():
    zoom = Zoom()
    zoom.zoom_at(FIT, FIT, SIZE, (500, 270), 8)
    zoom.center_on(FIT, FIT, SIZE, 1000, 900)
    target = zoom.target(FIT, FIT, SIZE)
    assert _source(target, (40 + 480, 270)) == pytest.approx((1000, 900))
    zoom.center_on(FIT, FIT, SIZE, 0, 0)  # clamped: the corner, not the middle
    assert zoom.target(FIT, FIT, SIZE)[:2] == (40, 0)
    assert zoom.describe() == "8x"
    zoom.reset()
    assert not zoom.zoomed and zoom.target(FIT, FIT, SIZE) == FIT
    zoom.factor = 1.5
    assert zoom.describe() == "1.5x"
