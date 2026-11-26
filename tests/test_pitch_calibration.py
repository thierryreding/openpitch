# SPDX-License-Identifier: GPL-3.0-or-later
"""Pitch calibration on synthetic cameras: a known pose projects the landmarks, the fit
must find the pose again (docs/decisions/0019)."""

import math

import numpy as np
import pytest

from openpitch.core.pitch.calibration import (
    CalibrationError,
    CalibrationPoint,
    Camera,
    CameraPose,
    calibrate,
    evaluate,
    fit_camera,
    fit_homography,
    homography_check,
    rotation_vector,
)
from openpitch.core.pitch.lens import CylinderLens, PinholeLens, lens_from_layout, unknown_lens
from openpitch.core.pitch.model import (
    LANDMARK_NAMES,
    PitchDims,
    densify,
    landmarks,
    lines,
    outside_distance,
)

#: A youth pitch, smaller boxes.
YOUTH = PitchDims(
    length=64.0,
    width=45.0,
    penalty_depth=12.0,
    penalty_width=26.0,
    goal_area_depth=4.0,
    goal_area_width=12.0,
    penalty_spot=9.0,
    circle_radius=6.0,
    goal_width=5.0,
)

OSMO = PinholeLens(width=3840, height=2160, fx=1515.0, fy=1515.0, cx=1920.0, cy=1080.0)
#: A rig panorama like the one of panorama.md: 185 degrees, 1515 px per radian.
PANORAMA = CylinderLens(
    width=4892,
    height=1926,
    layout_width=4892,
    layout_height=1926,
    focal=1515.0,
    theta0=-1.6144,
    h0=-0.5774,
)


def look_at(position, target) -> CameraPose:
    """A level camera at ``position`` looking at ``target`` (pitch meters)."""
    c = np.asarray(position, float)
    forward = np.asarray(target, float) - c
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    r = np.stack([right, down, forward])
    return CameraPose(position=tuple(c), rotation=tuple(rotation_vector(r)))


def clicked(lens, pose, dims, names=None, noise=0.0, seed=0):
    """The landmarks the camera sees, as calibration points (with pixel noise)."""
    camera = Camera(lens, pose)
    rng = np.random.default_rng(seed)
    points = []
    for name, xy in landmarks(dims).items():
        if names is not None and name not in names:
            continue
        px, ok = camera.to_image(np.array([xy]))
        x, y = px[0]
        if ok[0] and 0 <= x < lens.width and 0 <= y < lens.height:
            x, y = np.array([x, y]) + rng.normal(0, noise, 2)
            points.append(CalibrationPoint(name=name, image=(float(x), float(y))))
    return points


MAST = look_at((2.0, -YOUTH.width / 2 - 4.0, 6.0), (0.0, 2.0, 0.0))
CORNERS_AND_BOXES = [
    "corner_near_left",
    "corner_far_left",
    "corner_near_right",
    "corner_far_right",
    "halfway_near",
    "halfway_far",
    "left_box_near",
    "right_box_far",
    "centre",
]


def angle_error(a: CameraPose, b: CameraPose) -> float:
    d = a.r @ b.r.T
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(d) - 1) / 2))))


def test_landmarks_of_the_model():
    lm = landmarks(YOUTH)
    assert list(lm) == LANDMARK_NAMES
    assert lm["corner_near_left"] == (-32.0, -22.5)
    assert lm["left_penalty_spot"] == (-23.0, 0.0)
    assert lm["right_box_far"] == (20.0, 13.0)
    assert lm["left_post_far"] == (-32.0, 2.5)
    x, y = lm["left_arc_near"]  # on the box front, at the arc's radius from the spot
    assert x == -20.0 and math.isclose(math.hypot(x + 23.0, y), 6.0)
    assert all(len(line) >= 2 for line in lines(YOUTH))
    d = densify(np.array([(0.0, 0.0), (10.0, 0.0)]), 1.0)
    assert len(d) == 11 and d[-1, 0] == 10.0
    out = outside_distance(YOUTH, np.array([(0.0, 0.0), (35.0, 0.0), (35.0, 26.5)]))
    assert out[0] == 0 and math.isclose(out[1], 3.0) and math.isclose(out[2], 5.0)
    with pytest.raises(ValueError):
        PitchDims(length=40, width=30)  # full-size boxes do not fit


@pytest.mark.parametrize("lens", [OSMO, PANORAMA], ids=["pinhole", "panorama"])
def test_fit_recovers_the_pose_exactly(lens):
    points = clicked(lens, MAST, YOUTH, CORNERS_AND_BOXES)
    assert len(points) >= 5
    fitted, pose, fit = fit_camera(points, lens, YOUTH)
    assert np.allclose(pose.position, MAST.position, atol=1e-3)
    assert angle_error(pose, MAST) < 1e-3
    assert fit.rms_px < 0.01 and fit.rms_m < 0.01
    assert fit.redundancy == 2 * len(points) - 6


@pytest.mark.parametrize("lens", [OSMO, PANORAMA], ids=["pinhole", "panorama"])
def test_fit_with_clicking_noise(lens):
    points = clicked(lens, MAST, YOUTH, noise=1.5, seed=3)
    _, pose, fit = fit_camera(points, lens, YOUTH)
    assert np.linalg.norm(np.subtract(pose.position, MAST.position)) < 0.5
    assert angle_error(pose, MAST) < 0.3
    assert 0.5 < fit.rms_px < 3.0
    assert fit.rms_m < 0.5
    assert all(r.ground_m is not None and r.image_px is not None for r in fit.residuals)


def test_a_wrong_point_stands_out_in_the_residuals():
    points = clicked(OSMO, MAST, YOUTH, CORNERS_AND_BOXES)
    wrong = points[2].model_copy(update={"image": (points[2].image[0] + 60, points[2].image[1])})
    points[2] = wrong
    _, _, fit = fit_camera(points, OSMO, YOUTH)
    worst = max(fit.residuals, key=lambda r: r.image_px or 0)
    assert worst.key == wrong.name


def test_panorama_of_more_than_180_degrees():
    """A camera close to the near touchline sees both far corners and the near ones
    almost behind it on each side: no homography could map that."""
    pose = look_at((0.0, -YOUTH.width / 2 - 2.0, 5.0), (0.0, 10.0, 0.0))
    points = clicked(PANORAMA, pose, YOUTH, noise=0.5, seed=1)
    names = {p.name for p in points}
    assert {"corner_near_left", "corner_near_right", "corner_far_left"} <= names
    _, fitted, fit = fit_camera(points, PANORAMA, YOUTH)
    assert np.linalg.norm(np.subtract(fitted.position, pose.position)) < 0.2
    assert fit.rms_px < 1.5
    assert homography_check(points, PANORAMA, YOUTH) is None


def test_unknown_lens_fits_the_focal_length():
    points = clicked(OSMO, MAST, YOUTH, noise=0.5, seed=2)
    lens, pose, fit = fit_camera(points, unknown_lens(3840, 2160), YOUTH)
    assert abs(lens.fx - OSMO.fx) / OSMO.fx < 0.02
    assert np.linalg.norm(np.subtract(pose.position, MAST.position)) < 0.5
    assert fit.redundancy == 2 * len(points) - 7


def test_distorted_lens_round_trip():
    lens = OSMO.model_copy(update={"distortion": (-0.12, 0.03, 0.001, -0.0005, 0.0)})
    px = np.array([(100.0, 80.0), (1920.0, 1080.0), (3700.0, 2000.0)])
    back, ok = lens.project(lens.rays(px))
    assert ok.all() and np.allclose(back, px, atol=1e-3)
    points = clicked(lens, MAST, YOUTH, CORNERS_AND_BOXES)
    _, pose, fit = fit_camera(points, lens, YOUTH)
    assert fit.rms_px < 0.01 and angle_error(pose, MAST) < 1e-3


def test_camera_angles_and_projection():
    yaw, pitch, roll = MAST.angles()
    assert abs(roll) < 1e-6 and pitch < 0  # level, looking down
    camera = Camera(OSMO, MAST)
    xy = np.array([(0.0, 0.0), (10.0, 5.0)])
    px, ok = camera.to_image(xy)
    back, hits = camera.to_pitch(px)
    assert ok.all() and hits.all() and np.allclose(back, xy, atol=1e-6)
    # Above the horizon there is no ground.
    sky, hits = camera.to_pitch(np.array([(1920.0, 0.0)]))
    assert not hits[0] and np.isnan(sky).all()


def test_too_few_points_and_points_on_a_line():
    points = clicked(OSMO, MAST, YOUTH, CORNERS_AND_BOXES)
    with pytest.raises(CalibrationError, match="at least 4"):
        fit_camera(points[:3], OSMO, YOUTH)
    with pytest.raises(CalibrationError, match="at least 5"):
        fit_camera(points[:4], unknown_lens(3840, 2160), YOUTH)
    camera = Camera(OSMO, MAST)
    on_line = [(0.0, y) for y in (-6.0, 0.0, 6.0, 12.0)]
    line = [
        CalibrationPoint(pitch=xy, image=tuple(px))
        for xy, px in zip(on_line, camera.to_image(np.array(on_line))[0], strict=True)
    ]
    with pytest.raises(CalibrationError, match="one line"):
        fit_camera(line, OSMO, YOUTH)
    # calibrate() keeps a calibration in progress without a pose.
    partial = calibrate(points[:3], OSMO, YOUTH)
    assert partial.pose is None and not partial.ready and len(partial.points) == 3
    full = calibrate(points, OSMO, YOUTH)
    assert full.ready and full.fit.rms_px < 0.01


def test_custom_points_in_meters():
    camera = Camera(OSMO, MAST)
    cones = [(-20.0, -10.0), (-5.0, 12.0), (8.0, -15.0), (18.0, 9.0), (0.0, 0.0)]
    px, _ = camera.to_image(np.array(cones))
    points = [CalibrationPoint(pitch=c, image=tuple(p)) for c, p in zip(cones, px, strict=True)]
    _, pose, fit = fit_camera(points, OSMO, YOUTH)
    assert angle_error(pose, MAST) < 1e-3
    assert fit.residuals[0].key == "-20,-10"
    with pytest.raises(ValueError):
        CalibrationPoint(name="corner_near_left", pitch=(0, 0), image=(0, 0))
    with pytest.raises(ValueError):
        CalibrationPoint(name="nowhere", image=(0, 0))


def test_homography_check_of_a_pinhole_camera():
    points = clicked(OSMO, MAST, YOUTH, CORNERS_AND_BOXES)
    h, rms = homography_check(points, OSMO, YOUTH)
    assert rms < 1e-6
    src = np.array([(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.2)], float)
    m = np.array([[2.0, 0.1, 3.0], [0.0, 1.5, -1.0], [0.01, 0.0, 1.0]])
    q = np.column_stack([src, np.ones(5)]) @ m.T
    assert np.allclose(fit_homography(src, q[:, :2] / q[:, 2:]), m, atol=1e-9)


def test_evaluate_reports_missing_ground():
    points = clicked(OSMO, MAST, YOUTH, CORNERS_AND_BOXES)
    sky = CalibrationPoint(pitch=(0.0, 0.0), image=(1920.0, 5.0))
    fit = evaluate([*points, sky], OSMO, MAST, YOUTH)
    assert fit.residuals[-1].ground_m is None and fit.residuals[-1].image_px > 100


def test_lens_from_a_layout():
    from openpitch.core.stitch.panorama import PanoramaLayout

    layout = PanoramaLayout(
        width=4892,
        height=1926,
        focal=1515.0,
        theta0=-1.6,
        h0=-0.57,
        basis=np.eye(3).tolist(),
        top_deg=30,
        bottom_deg=-35,
        azimuth_deg=185,
    )
    full = lens_from_layout(layout, 4892, 1926)
    half = lens_from_layout(layout, 2446, 963)  # a proxy
    assert np.allclose(
        full.rays(np.array([(1000.0, 500.0)])), half.rays(np.array([(500.0, 250.0)]))
    )
    assert math.isclose(full.hfov, math.degrees(4892 / 1515.0))


@pytest.mark.parametrize("lens", [OSMO, PANORAMA], ids=["pinhole", "panorama"])
def test_projected_pitch_lines(lens):
    from openpitch.core.pitch.project import project_lines

    camera = Camera(lens, MAST)
    drawn = project_lines(camera, YOUTH)
    assert drawn and all(len(line) >= 2 for line in drawn)
    for line in drawn:
        assert np.isfinite(line).all()
        steps = np.abs(np.diff(line, axis=0)).max(axis=1)
        assert (steps <= lens.width / 4).all()  # never across the picture
    # The far touchline is seen whole by both lenses.
    far = camera.to_image(np.array([(0.0, YOUTH.width / 2)]))[0][0]
    assert any(np.linalg.norm(line - far, axis=1).min() < 30 for line in drawn)


def test_files_written_without_none_read_back():
    """Files are written with exclude_none: every field that may be None needs a
    default, or a saved None (a point whose ray misses the ground) makes the whole
    annotations file unreadable."""
    import types
    import typing

    from pydantic import BaseModel

    from openpitch.core.pitch import library
    from openpitch.core.schema import annotations, colors, labels

    def models(tp, seen):
        if isinstance(tp, type) and issubclass(tp, BaseModel):
            if tp in seen:
                return
            seen.add(tp)
            for f in tp.model_fields.values():
                models(f.annotation, seen)
        for arg in typing.get_args(tp):
            models(arg, seen)

    seen: set = set()
    for module in (annotations, labels, colors, library):
        for value in vars(module).values():
            if isinstance(value, type) and issubclass(value, BaseModel):
                models(value, seen)
    bad = []
    for model in seen:
        for name, f in model.model_fields.items():
            args = typing.get_args(f.annotation)
            optional = type(None) in args or f.annotation is type(None)
            if isinstance(f.annotation, types.UnionType):
                optional = type(None) in typing.get_args(f.annotation)
            if optional and f.is_required():
                bad.append(f"{model.__name__}.{name}")
    assert bad == []


def _ultra():
    """An action camera's Ultra Wide FOV: about 115 degrees across, barrel distortion."""
    from openpitch.core.pitch.lens import FisheyeLens

    return FisheyeLens(
        width=3840, height=2880, focal=1500.0, cx=1920.0, cy=1440.0, k1=0.05, k2=0.01,
        source="given",
    )  # fmt: skip


def test_fisheye_rays_and_project_round_trip():
    lens = _ultra()
    pixels = np.array([[1920.5, 1440.5], [10, 10], [3830, 2870], [100, 1500], [2500, 300]])
    back, ok = lens.project(lens.rays(pixels))
    assert ok.all()
    np.testing.assert_allclose(back, pixels, atol=1e-6)
    # Wider than a pinhole of the same focal length could be.
    assert lens.hfov > 110
    # A ray behind the camera has no pixel.
    _, ok = lens.project(np.array([[0.0, 0.0, -1.0]]))
    assert not ok[0]


def test_fitted_fisheye_finds_pose_focal_and_distortion():
    from openpitch.core.pitch.lens import FisheyeLens, unknown_fisheye

    true = _ultra()
    pose = look_at((-3.0, -37.0, 4.7), (0.0, 0.0, 0.0))
    points = clicked(true, pose, PitchDims(length=100, width=64), noise=1.0)
    assert len(points) >= 12
    lens, fitted, result = fit_camera(
        points, unknown_fisheye(3840, 2880), PitchDims(length=100, width=64)
    )
    assert isinstance(lens, FisheyeLens)
    assert np.linalg.norm(np.array(fitted.position) - np.array(pose.position)) < 0.5
    assert lens.focal == pytest.approx(1500, rel=0.03)
    assert result.rms_px < 2.5
    # A rectilinear lens cannot follow it.
    _, _, flat = fit_camera(points, unknown_lens(3840, 2880), PitchDims(length=100, width=64))
    assert flat.rms_px > 5 * result.rms_px


def test_calibration_with_a_fisheye_round_trips():
    from openpitch.core.pitch.calibration import PitchCalibration
    from openpitch.core.pitch.lens import unknown_fisheye

    pose = look_at((-3.0, -37.0, 4.7), (0.0, 0.0, 0.0))
    points = clicked(_ultra(), pose, PitchDims(length=100, width=64))
    calibration = calibrate(points, unknown_fisheye(3840, 2880), PitchDims(length=100, width=64))
    assert calibration.lens.kind == "fisheye" and calibration.lens.source == "fitted"
    again = PitchCalibration.model_validate_json(calibration.model_dump_json(exclude_none=True))
    assert again == calibration
