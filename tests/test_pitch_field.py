# SPDX-License-Identifier: GPL-3.0-or-later
"""A field placed on the calibrated pitch (docs/decisions/0024): fitted from its marks
clicked in the video, measured, and used for positions."""

import math

import numpy as np
import pytest

from openpitch.core.pitch.calibration import CalibrationError, CalibrationPoint
from openpitch.core.pitch.field import (
    FieldPoint,
    PitchField,
    field_area,
    fit_field,
    new_field,
    place_field,
)
from openpitch.core.pitch.measure import pitch_dims
from openpitch.core.pitch.model import landmarks
from openpitch.core.pitch.project import Projector, save_calibration, save_field
from test_pitch_positions import CAMERA, DIMS, LENS, NAMES, _pixel


@pytest.fixture
def video(videos, tmp_path):
    path = tmp_path / "game.mp4"
    path.write_bytes(videos["regular"].read_bytes())
    return path


CORNERS = ["corner_near_left", "corner_far_left", "corner_near_right", "corner_far_right"]


def _placed(centre, angle, length, width, names, goal_width=5.0):
    """Points of a field (named as in its own axes) on the reference pitch."""
    d = pitch_dims(length, width, {"goal_width": goal_width})
    a = math.radians(angle)
    r = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    lm = landmarks(d)
    return [(n, tuple(np.asarray(centre) + r @ np.asarray(lm[n]))) for n in names]


def test_fit_measures_and_places_a_field():
    pts = _placed((10.0, 4.0), 25.0, 30.0, 20.0, CORNERS + ["left_post_near", "halfway_far"])
    rng = np.random.default_rng(3)
    noisy = [(n, tuple(np.asarray(p) + rng.normal(0, 0.2, 2))) for n, p in pts]
    centre, angle, size, err = fit_field(noisy)
    assert centre == pytest.approx((10.0, 4.0), abs=0.2)
    assert angle == pytest.approx(25.0, abs=1.0)
    assert size == pytest.approx((30.0, 20.0), abs=0.5)
    assert err.max() < 1.0

    # Of a given size (either way round), two marks place it.
    centre, angle, size, _ = fit_field([pts[0], pts[2]], size=(20.0, 30.0))
    assert centre == pytest.approx((10.0, 4.0), abs=0.01) and size == (30.0, 20.0)

    with pytest.raises(CalibrationError, match="span its length and its width"):
        fit_field(pts[:2])  # one side only
    with pytest.raises(CalibrationError, match="field is placed from"):
        fit_field(pts[:3] + [("left_box_far", (0.0, 0.0))])


def _field_points(centre, angle, length, width, names):
    return [
        FieldPoint(name=n, image=_pixel(xy))
        for n, xy in _placed(centre, angle, length, width, names)
    ]


def test_a_field_across_the_pitch_is_turned_lengthwise():
    # A 30 x 20 m field across the reference pitch: its length runs away from the camera.
    # Named as seen, its near side is the short one.
    seen = _field_points((-12.0, 6.0), 0.0, 20.0, 30.0, CORNERS)
    field = place_field(new_field().model_copy(update={"points": seen}), CAMERA)
    assert field.ready and not field.size_given and field.fit.measured
    assert (field.dims.length, field.dims.width) == pytest.approx((30.0, 20.0), abs=0.3)
    assert field.dims.goal_width == 5.0
    assert field.centre == pytest.approx((-12.0, 6.0), abs=0.2)
    assert field.angle == pytest.approx(90.0, abs=1.0)  # x along the length, away
    assert field.fit.rms_m < 0.2
    # Its far end, as seen, is its right end now.
    far = field.to_field(np.array([[-12.0, 21.0]]))[0]
    assert far == pytest.approx((15.0, 0.0), abs=0.3)


def test_positions_on_the_field(video):
    points = [CalibrationPoint(name=n, image=_pixel(landmarks(DIMS)[n])) for n in NAMES]
    calibration, _ = save_calibration(video, points, LENS, DIMS)
    marks = _field_points((10.0, 4.0), 0.0, 24.0, 16.0, CORNERS)
    field, path = save_field(video, marks)
    assert field.ready and path.exists()
    assert (field.dims.length, field.dims.width) == pytest.approx((24.0, 16.0), abs=0.2)

    projector = Projector(calibration, DIMS, field=field)
    assert projector.dims == field.dims
    xy = projector.to_pitch(np.array([_pixel((10.0, 4.0)), _pixel((22.0, 12.0))]))
    assert xy[0] == pytest.approx((0.0, 0.0), abs=0.1)  # the field's centre
    assert xy[1] == pytest.approx((12.0, 8.0), abs=0.1)  # its far right corner
    # The field's lines in the picture: where its corners are.
    px, ok = projector.camera.to_image(np.array([[12.0, 8.0]]))
    assert ok[0] and px[0] == pytest.approx(_pixel((22.0, 12.0)), abs=0.01)

    # Calibrating again fits the field again from the same clicks.
    calibration, _ = save_calibration(video, points[:-1], LENS, DIMS)
    from openpitch.core.schema.annotations import open_for_video
    from openpitch.core.video import load_frame_index

    view = open_for_video(video, load_frame_index(video)).view()
    assert view.field is not None and view.field.ready
    assert view.field.created_at >= field.created_at
    assert view.field.points == field.points

    # Adding a mark keeps the others; removing the field.
    field, _ = save_field(video, _field_points((10.0, 4.0), 0.0, 24.0, 16.0, ["centre"]), add=True)
    assert len(field.points) == 5
    field, _ = save_field(video, None)
    assert field is None
    assert open_for_video(video, load_frame_index(video)).view().field is None


def test_a_field_needs_the_calibration(video):
    with pytest.raises(CalibrationError, match="calibrate the camera on the full-size"):
        save_field(video, _field_points((0.0, 0.0), 0.0, 20.0, 10.0, CORNERS))


def test_a_pitch_area_from_the_field():
    marks = _field_points((0.0, 4.0), 0.0, 24.0, 16.0, CORNERS)
    field = place_field(new_field().model_copy(update={"points": marks}), CAMERA)
    area = field_area(field, CAMERA, margin=2.0)
    assert area is not None and len(area) >= 4
    poly = np.array(area)
    # Around the field's corners widened by 2 m, inside the picture.
    corner = np.array(_pixel((14.0, 14.0)))
    assert np.min(np.linalg.norm(poly - corner, axis=1)) < 3.0
    assert poly[:, 0].min() >= 0 and poly[:, 0].max() <= LENS.width - 1


def test_field_marks_are_checked():
    with pytest.raises(ValueError, match="not a field mark"):
        FieldPoint(name="left_box_far", image=(1.0, 2.0))
    assert not PitchField(dims=pitch_dims(30, 20)).ready


def test_cli_field(video):
    from click.testing import CliRunner

    from openpitch.cli import main

    runner = CliRunner()
    marks = _placed((10.0, 4.0), 0.0, 24.0, 16.0, CORNERS)
    args = [f"-p{n}={_pixel(xy)[0]:.3f},{_pixel(xy)[1]:.3f}" for n, xy in marks]
    result = runner.invoke(main, ["pitch", "field", str(video), *args])
    assert result.exit_code == 1 and "calibrate the camera on the full-size pitch" in result.output

    points = [CalibrationPoint(name=n, image=_pixel(landmarks(DIMS)[n])) for n in NAMES]
    save_calibration(video, points, LENS, DIMS)
    result = runner.invoke(main, ["pitch", "field", str(video), *args, "--area", "--margin", "1.5"])
    assert result.exit_code == 0, result.output
    assert "field: 24.0 x 16.0 m (measured), goals 5 m wide" in result.output
    assert (
        "4 marks: RMS 0.00 m" in result.output
        and "pitch area: the field and 1.5 m around it" in result.output
    )
    result = runner.invoke(main, ["pitch", "check", str(video)])
    assert "field: 24.0 x 16.0 m" in result.output

    result = runner.invoke(
        main, ["pitch", "field", str(video), args[0], args[3], "--size", "16x24"]
    )
    assert result.exit_code == 0, result.output
    assert "field: 24.0 x 16.0 m (given)" in result.output
    result = runner.invoke(main, ["pitch", "field", str(video), "-pleft_box_far=1,2"])
    assert result.exit_code == 2 and "not a field mark" in result.output
    result = runner.invoke(main, ["pitch", "field", str(video), "--remove"])
    assert result.exit_code == 0 and "field removed" in result.output
