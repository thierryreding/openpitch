# SPDX-License-Identifier: GPL-3.0-or-later
"""Rig geometry and the cylindrical panorama, on two pinhole views rendered from a known
scene (docs/design/panorama.md, steps 3-6)."""

import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from openpitch.core.stitch.geometry import (  # noqa: E402
    GeometryError,
    Lens,
    StitchGeometry,
    estimate_geometry,
    kabsch,
    lens_for,
    rotation_matrix,
    rotation_vector,
)
from openpitch.core.stitch.panorama import (  # noqa: E402
    PanoramaSpec,
    build_maps,
    make_layout,
    measure_gains,
    warp,
)
from stitchscene import LENS, render_view, scene_texture, world_panorama  # noqa: E402


def ry(deg):
    return rotation_matrix(np.array([0.0, math.radians(deg), 0.0]))


def test_rotations_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(20):
        v = rng.normal(size=3)
        v *= rng.uniform(0.01, 3.1) / np.linalg.norm(v)  # angles below 180 degrees
        assert np.allclose(rotation_vector(rotation_matrix(v)), v, atol=1e-9)
    r = rotation_matrix(np.array([0.1, -1.2, 0.3]))
    a = rng.normal(size=(30, 3))
    assert np.allclose(kabsch(a @ r.T, a), r, atol=1e-9)


def test_lens_bearings_and_projection():
    lens = Lens(width=640, height=480, focal=300, cx=320, cy=240)
    p = np.array([[0.0, 0.0], [320, 240], [639.5, 10.25]])
    assert np.allclose(lens.project(lens.bearings(p)), p)
    assert abs(lens.hfov - 2 * math.degrees(math.atan(320 / 300))) < 1e-9


@pytest.fixture(scope="module")
def views():
    texture = scene_texture(seed=3)
    left = render_view(texture, yaw=-40)
    right = render_view(texture, yaw=40)
    return texture, left, right


@pytest.fixture(scope="module")
def geometry(views):
    _, left, right = views
    return estimate_geometry([(left, right)], LENS, LENS)


def test_geometry_recovers_the_rotation(geometry):
    # d_left = R d_right: the right camera is 80 degrees to the right.
    err = rotation_vector(geometry.r @ ry(80).T)
    assert math.degrees(np.linalg.norm(err)) < 0.2
    assert abs(geometry.angle_deg - 80) < 0.2
    assert geometry.inliers >= 60
    assert geometry.median_px < 0.5


def test_geometry_json_round_trip(geometry, tmp_path):
    path = tmp_path / "rig.json"
    geometry.save(path)
    back = StitchGeometry.load(path)
    assert back == geometry
    assert np.allclose(back.r, geometry.r)


def test_unrelated_images_fail(views):
    texture, left, _ = views
    other = render_view(scene_texture(seed=9), yaw=40)
    with pytest.raises(GeometryError, match="agree|matches"):
        estimate_geometry([(left, other)], LENS, LENS)


def _compare(pano, expected, maps):
    """Mean absolute difference over the pixels some camera sees."""
    seen = pano.max(axis=-1) > 0
    diff = np.abs(pano.astype(float) - expected.astype(float)).mean(axis=-1)
    return float(diff[seen].mean()), seen


def test_panorama_matches_the_scene(views, geometry):
    texture, left, right = views
    spec = PanoramaSpec(feather=5)
    layout = make_layout(geometry, spec)
    # 80 degrees apart, each about 100 wide: 180 degrees, 20 of them overlap.
    assert abs(layout.azimuth_deg - (80 + LENS.hfov)) < 1
    assert layout.width % 2 == 0 and layout.height % 2 == 0
    maps = build_maps(geometry, layout, spec)
    assert maps.o1 > maps.o0
    pano = warp(maps, left, right)
    expected = world_panorama(texture, layout)
    error, seen = _compare(pano, expected, maps)
    assert seen.mean() > 0.9
    assert error < 6  # interpolation only (twice: render and warp)
    # In the overlap the blend matches the scene as well as either camera does.
    band = slice(maps.o0, maps.o1)
    overlap = np.abs(pano[:, band].astype(float) - expected[:, band].astype(float)).mean()
    assert overlap < 6


def test_tilt_levels_a_rig_that_looks_down(views):
    texture, _, _ = views
    left = render_view(texture, yaw=-40, pitch=12)
    right = render_view(texture, yaw=40, pitch=12)
    geometry = estimate_geometry([(left, right)], LENS, LENS)
    level = PanoramaSpec(tilt=12, top=20, bottom=-20)
    layout = make_layout(geometry, level)
    pano = warp(build_maps(geometry, layout, level), left, right)
    expected = world_panorama(texture, layout)
    assert _compare(pano, expected, None)[0] < 6
    # Without the tilt the horizon is not where it belongs.
    tilted = PanoramaSpec(top=20, bottom=-20)
    layout = make_layout(geometry, tilted)
    pano = warp(build_maps(geometry, layout, tilted), left, right)
    assert _compare(pano, world_panorama(texture, layout), None)[0] > 15


def test_gains_match_the_exposures(views, geometry):
    texture, left, right = views
    darker = (right.astype(float) * [0.8, 0.85, 0.9]).astype(np.uint8)
    spec = PanoramaSpec()
    layout = make_layout(geometry, spec)
    maps = build_maps(geometry, layout, spec)
    gl, gr = measure_gains(maps, left, darker)
    ratio = np.array(gr) / np.array(gl)  # what the right camera is multiplied by, relative
    assert np.allclose(ratio, [1 / 0.8, 1 / 0.85, 1 / 0.9], rtol=0.03)
    assert np.allclose(np.array(gl) * np.array(gr), 1, atol=1e-9)  # meet in the middle


def test_crop_by_elevation(geometry):
    layout = make_layout(geometry, PanoramaSpec(top=10, bottom=-30))
    assert abs(layout.top_deg - 10) < 0.1 and abs(layout.bottom_deg + 30) < 0.1
    rows = (math.tan(math.radians(30)) + math.tan(math.radians(10))) * layout.focal
    assert abs(layout.height - rows) <= 2
    half = make_layout(geometry, PanoramaSpec(scale=0.5, top=10, bottom=-30))
    assert abs(half.width - layout.width / 2) <= 2


def test_lens_profile_needs_a_known_camera(tmp_path, videos):
    from openpitch.core.stitch.geometry import LensError

    path = videos["regular"]
    with pytest.raises(LensError, match="focal"):
        lens_for(path, 64, 48)
    lens, warning = lens_for(path, 64, 48, focal=50.0)
    assert lens.focal == 50.0 and lens.cx == 32 and warning is None


@pytest.mark.gpu
def test_torch_warp_matches_opencv(views, geometry):
    from openpitch.core.stitch.panorama import TorchWarper, torch_available

    if not torch_available():
        pytest.skip("no CUDA GPU")
    _, left, right = views
    spec = PanoramaSpec()
    maps = build_maps(geometry, make_layout(geometry, spec), spec)
    maps.gain_left, maps.gain_right = (1.0, 1.05, 0.95), (1.0, 0.95, 1.05)
    a = warp(maps, left, right).astype(float)
    tw = TorchWarper(maps)
    b = tw.warp(left, right).astype(float)
    assert np.abs(a - b).mean() < 1.0
    yuv = tw.warp_yuv420(left, right)
    assert yuv.shape == (maps.size[1] * 3 // 2, maps.size[0])
