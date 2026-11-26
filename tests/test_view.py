# SPDX-License-Identifier: GPL-3.0-or-later
"""The virtual camera on a panorama (docs/decisions/0016): views, maps, point mapping,
finding the layout, stills and the CLI."""

import json
import math

import av
import numpy as np
import pytest
from click.testing import CliRunner

cv2 = pytest.importorskip("cv2")

from openpitch.cli import main  # noqa: E402
from openpitch.core.stitch.geometry import Lens, rotation_matrix  # noqa: E402
from openpitch.core.stitch.view import (  # noqa: E402
    View,
    box_to_view,
    clamp_view,
    find_layout,
    overview,
    panorama_to_view,
    polygon_to_view,
    remap,
    render_view,
    view_maps,
    view_to_panorama,
)
from stitchscene import _sample as sample_scene  # noqa: E402
from stitchscene import level_layout, scene_texture, world_panorama, write_video  # noqa: E402
from stitchscene import render_view as camera_view  # noqa: E402

FOCAL = 300.0


LAYOUT = level_layout(FOCAL)


@pytest.fixture(scope="module")
def texture():
    return scene_texture(seed=3)


@pytest.fixture(scope="module")
def panorama(texture):
    return world_panorama(texture, LAYOUT)


def test_centre_pixel_looks_along_yaw():
    for yaw, pitch in ((0, 0), (40, 0), (-60, -10), (25, 12)):
        view = View(yaw=yaw, pitch=pitch, fov=70, width=640, height=360)
        x, y = view_to_panorama(LAYOUT, view, np.array(320.0), np.array(180.0))
        assert float(x) == pytest.approx((math.radians(yaw) - LAYOUT.theta0) * FOCAL, abs=1e-6)
        h = -math.tan(math.radians(pitch))
        assert float(y) == pytest.approx((h - LAYOUT.h0) * FOCAL, abs=1e-6)


def test_points_round_trip():
    rng = np.random.default_rng(1)
    for view in (
        View(yaw=30, pitch=-15, fov=60, width=800, height=450),
        overview(LAYOUT, 900),
    ):
        u = rng.uniform(0, view.width, 200)
        v = rng.uniform(0, view.height, 200)
        x, y = view_to_panorama(LAYOUT, view, u, v)
        u2, v2, front = panorama_to_view(LAYOUT, view, x, y)
        assert front.all()
        np.testing.assert_allclose(u2, u, atol=1e-6)
        np.testing.assert_allclose(v2, v, atol=1e-6)
        # In another image size (a proxy) the positions scale.
        xs, ys = view_to_panorama(LAYOUT, view, u, v, (LAYOUT.width // 2, LAYOUT.height // 2))
        np.testing.assert_allclose(xs, x / 2 * (LAYOUT.width // 2) * 2 / LAYOUT.width)
        np.testing.assert_allclose(ys, y / 2 * (LAYOUT.height // 2) * 2 / LAYOUT.height)


def test_point_behind_the_camera():
    view = View(yaw=60, fov=60, width=640, height=360)
    x = (math.radians(-120) - LAYOUT.theta0) * FOCAL  # straight behind
    _, _, front = panorama_to_view(LAYOUT, view, np.array([x]), np.array([100.0]))
    assert not front[0]


def test_maps_match_the_point_mapping():
    view = View(yaw=-20, pitch=-5, fov=90, width=320, height=180)
    mx, my = view_maps(LAYOUT, view)
    assert mx.dtype == np.float32 and mx.shape == (180, 320)
    x, y = view_to_panorama(LAYOUT, view, np.array([10.5, 200.5]), np.array([3.5, 150.5]))
    np.testing.assert_allclose(mx[[3, 150], [10, 200]], x - 0.5, atol=2e-3)
    np.testing.assert_allclose(my[[3, 150], [10, 200]], y - 0.5, atol=2e-3)


def pinhole(texture, yaw: float, pitch: float, lens: Lens) -> np.ndarray:
    """What a pinhole camera turned right by ``yaw`` and up by ``pitch`` sees (the
    camera tilts, not the rig: verticals converge)."""
    u, v = np.meshgrid(np.arange(lens.width) + 0.5, np.arange(lens.height) + 0.5)
    d = np.stack([(u - lens.cx) / lens.focal, (v - lens.cy) / lens.focal, np.ones_like(u)], -1)
    turn = rotation_matrix(np.array([0.0, math.radians(yaw), 0.0]))
    up = rotation_matrix(np.array([math.radians(pitch), 0.0, 0.0]))
    return sample_scene(texture, d @ (turn @ up).T)


def test_rectilinear_view_is_a_pinhole_camera(texture, panorama):
    """The view of the panorama looks like a pinhole camera turned the same way."""
    lens = Lens(width=320, height=240, focal=160.0, cx=160.0, cy=120.0)
    fov = math.degrees(2 * math.atan(160 / 160))
    for yaw, pitch in ((0, 0), (35, -10), (-50, 8)):
        view = View(yaw=yaw, pitch=pitch, fov=fov, width=320, height=240)
        got = render_view(LAYOUT, view, panorama).astype(np.float32)
        want = pinhole(texture, yaw, pitch, lens).astype(np.float32)
        inner = (slice(10, -10), slice(10, -10))
        seen = got[inner].max(axis=-1) > 0  # looking up, the top is above the panorama
        assert seen.mean() > 0.7
        assert np.abs(got[inner] - want[inner])[seen].mean() < 6
    # The rig's own cameras at pitch 0, from the stitch tests' scene.
    view = View(yaw=35, fov=fov, width=320, height=240)
    want = camera_view(texture, yaw=35, lens=lens).astype(np.float32)
    got = render_view(LAYOUT, view, panorama).astype(np.float32)
    assert np.abs(got[inner] - want[inner]).mean() < 6


def test_vertical_lines_stay_vertical():
    """A panorama column is a vertical line in a rectilinear view at pitch 0."""
    view = View(yaw=20, pitch=0, fov=90, width=640, height=360)
    x = np.full(50, (math.radians(45) - LAYOUT.theta0) * FOCAL)
    y = np.linspace(0, LAYOUT.height, 50)
    u, v, front = panorama_to_view(LAYOUT, view, x, y)
    assert front.all()
    assert np.ptp(u) < 1e-6 and np.ptp(v) > 100
    # Tilted, verticals converge: a column off centre is no longer vertical.
    u, _, _ = panorama_to_view(LAYOUT, view.model_copy(update={"pitch": -20}), x, y)
    assert np.ptp(u) > 5


def test_overview_covers_the_whole_width(panorama):
    view = overview(LAYOUT, 800)
    assert view.projection == "panini"
    assert view.fov == pytest.approx(math.degrees(LAYOUT.width / FOCAL))
    x, y = view_to_panorama(
        LAYOUT,
        view,
        np.array([0.0, 800.0, 400.0, 400.0]),
        np.array([view.height / 2, view.height / 2, 0.0, view.height]),
    )
    np.testing.assert_allclose(x[:2], [0, LAYOUT.width], atol=1e-6)
    np.testing.assert_allclose(y[2:], [0, LAYOUT.height], atol=1.5)  # even height
    image = remap(panorama, view_maps(LAYOUT, view))
    assert image.shape == (view.height, 800, 3)
    # No black columns: every column samples the panorama.
    assert (image.max(axis=(0, 2)) > 0).all()


def test_outside_the_panorama_is_black(panorama):
    view = View(yaw=0, pitch=0, fov=60, width=200, height=100)
    small = cv2.resize(panorama, (LAYOUT.width // 2, LAYOUT.height // 2))
    image = render_view(LAYOUT, view, small)
    assert image.mean() > 30  # sees the scene through the proxy-sized maps
    # Looking far up: the top of the view is above the panorama.
    up = render_view(LAYOUT, View(pitch=60, fov=60, width=200, height=100), panorama)
    assert (up[:10] == 0).all()


def test_clamp_view():
    v = clamp_view(LAYOUT, View(yaw=170, pitch=80, fov=200, width=1600, height=900))
    assert v.fov == 120
    assert v.yaw < 90 - 120 / 2 * 0.7
    assert v.pitch < 30
    v = clamp_view(LAYOUT, View(yaw=-170, fov=80))
    assert v.yaw == pytest.approx(-95 + 40 * 0.8)
    assert clamp_view(LAYOUT, View(yaw=10, pitch=-5)) == View(yaw=10, pitch=-5)


def test_boxes_and_polygons():
    view = View(yaw=10, pitch=-5, fov=60, width=640, height=360)
    x = (math.radians(10) - LAYOUT.theta0) * FOCAL
    y = (math.tan(math.radians(5)) - LAYOUT.h0) * FOCAL
    box = box_to_view(LAYOUT, view, (x - 3, y - 6, x + 3, y + 6))
    assert box is not None
    assert (box[0] + box[2]) / 2 == pytest.approx(320, abs=0.2)
    assert (box[1] + box[3]) / 2 == pytest.approx(180, abs=0.2)
    x_behind = (math.radians(10 - 180 + 5) - LAYOUT.theta0) * FOCAL
    assert box_to_view(LAYOUT, view, (x_behind, y, x_behind + 5, y + 5)) is None
    # A band across the whole panorama: clipped behind the camera, still around the
    # picture's middle row and wider than the picture.
    band = [(1.0, y - 20), (LAYOUT.width - 1.0, y - 20), (LAYOUT.width - 1.0, y + 20)]
    band.append((1.0, y + 20))
    poly = np.array(polygon_to_view(LAYOUT, view, band))
    assert len(poly) > 50 and np.isfinite(poly).all()
    assert poly[:, 0].min() < -1000 and poly[:, 0].max() > 640 + 1000
    inside = (poly[:, 0] > 0) & (poly[:, 0] < 640)
    assert np.abs(poly[inside, 1] - 180).max() < 60
    # In the overview, all of it is in front.
    wide = overview(LAYOUT, 800)
    poly = np.array(polygon_to_view(LAYOUT, wide, band))
    assert poly[:, 0].min() == pytest.approx(0, abs=2)  # the band starts 1 px in
    assert poly[:, 0].max() == pytest.approx(800, abs=2)  # the band starts 1 px in
    assert polygon_to_view(LAYOUT, view, []) == []


# -- finding the layout, stills, CLI ------------------------------------------------------


@pytest.fixture(scope="module")
def pano_video(tmp_path_factory, panorama):
    """A 2 s panorama video with a stitch file that holds only its layout."""
    d = tmp_path_factory.mktemp("pano")
    frames = [panorama] * 20
    video = write_video(d / "pano.mp4", frames)
    stitch = {"kind": "stitch", "version": 1, "layout": LAYOUT.model_dump()}
    (d / "pano.mp4.stitch.json").write_text(json.dumps(stitch))
    return video


def test_find_layout(pano_video, tmp_path):
    assert find_layout(pano_video) == LAYOUT
    other = write_video(tmp_path / "plain.mp4", [np.zeros((48, 64, 3), np.uint8)] * 3)
    assert find_layout(other) is None


def test_find_layout_from_lineage(pano_video, tmp_path):
    """A clip of a panorama has no stitch file but its lineage's stitch step."""
    from openpitch.core.video.provenance import METADATA_KEY

    step = {
        "op": "stitch",
        "source": {
            "content_hash": "x",
            "file_name": "left.mp4",
            "width": 480,
            "height": 360,
            "time_base": "1/10",
        },
        "pts_offset": 0,
        "created_at": "2026-01-01T00:00:00Z",
        "tool": "openpitch",
        "geometry": {"kind": "stitch", "layout": LAYOUT.model_dump()},
    }
    clip = tmp_path / "clip.mkv"  # Matroska keeps any tag without muxer options
    with av.open(str(pano_video)) as src, av.open(str(clip), "w") as out:
        out.metadata[METADATA_KEY] = json.dumps({"v": 1, "steps": [step]})
        vin = src.streams.video[0]
        vout = out.add_stream_from_template(vin)
        for packet in src.demux(vin):
            if packet.dts is None:
                continue
            packet.stream = vout
            out.mux(packet)
    assert find_layout(clip) == LAYOUT
    from openpitch.core.video import probe

    assert find_layout(clip, probe(clip).provenance) == LAYOUT
    assert find_layout(clip, []) is None


def test_view_cli(pano_video, tmp_path, texture):
    out = tmp_path / "still.jpg"
    args = ["view", str(pano_video), "--at", "0:01", "--size", "320x240", "--no-hwdec"]
    fov = math.degrees(2 * math.atan(160 / 160))
    res = CliRunner().invoke(
        main, [*args, "--yaw", "35", "--pitch", "0", "--fov", str(fov), "-o", str(out)]
    )
    assert res.exit_code == 0, res.output
    assert "320x240" in res.output and "at 1.000 s" in res.output
    got = cv2.cvtColor(cv2.imread(str(out)), cv2.COLOR_BGR2RGB).astype(np.float32)
    lens = Lens(width=320, height=240, focal=160.0, cx=160.0, cy=120.0)
    want = camera_view(texture, yaw=35, lens=lens).astype(np.float32)
    assert np.abs(got[10:-10, 10:-10] - want[10:-10, 10:-10]).mean() < 12

    res = CliRunner().invoke(main, [*args, "--yaw", "-30", "--yaw", "30", "-o", str(out)])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "still_yaw-30.jpg").exists() and (tmp_path / "still_yaw+30.jpg").exists()

    wide = tmp_path / "wide.png"
    res = CliRunner().invoke(main, ["view", str(pano_video), "--panini", "-o", str(wide)])
    assert res.exit_code == 0, res.output
    assert cv2.imread(str(wide)).shape[1] == 1920

    res = CliRunner().invoke(main, [*args, "-o", str(out)])
    assert res.exit_code != 0 and "exists" in res.output
    plain = write_video(tmp_path / "plain.mp4", [np.zeros((48, 64, 3), np.uint8)] * 3)
    res = CliRunner().invoke(main, ["view", str(plain), "-o", str(tmp_path / "x.jpg")])
    assert res.exit_code != 0 and "not a panorama" in res.output
