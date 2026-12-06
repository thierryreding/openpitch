# SPDX-License-Identifier: GPL-3.0-or-later
"""Recodes cropped to the pitch, and their data carried (docs/decisions/0028)."""

import os
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.pitch.calibration import CameraPose, PitchCalibration
from openpitch.core.pitch.lens import unknown_lens
from openpitch.core.schema import analysis as A
from openpitch.core.schema import colors as C
from openpitch.core.schema.annotations import Annotations, find_annotations
from openpitch.core.schema.labels import Labels, find_labels
from openpitch.core.teams.sample import find_colors
from openpitch.core.video import load_frame_index
from openpitch.core.video.carry import carry, clip_polygon, mapping
from openpitch.core.video.crop import CropError, choose_crop, parse_crop
from openpitch.core.video.probe import probe
from openpitch.core.video.provenance import ProvenanceStep, SourceRef, pixel_map
from openpitch.core.video.recode import RecodeSettings, recode
from test_carry import FIRST, _box, _export, recording  # noqa: F401 (a fixture)

#: A pitch area as seen from a mast: a fifth of a 4:3 picture's height.
AREA = [(555, 1434), (3094, 1434), (2700, 878), (900, 878)]
SIZE = (3840, 2880)


def _even(rect):
    return all(v % 2 == 0 for v in rect)


def test_parse_crop():
    assert parse_crop("16:9") == (16, 9)
    assert parse_crop("2.35:1") == (2.35, 1)
    assert parse_crop("10, 20, 640, 360") == (10, 20, 640, 360)
    with pytest.raises(CropError):
        parse_crop("wide")


def test_tight_crop_holds_the_area_and_room_above_it():
    choice = choose_crop(AREA, SIZE)
    x, y, w, h = choice.rect
    assert _even(choice.rect) and abs(w / h - 16 / 9) < 0.01
    assert x <= 555 and x + w >= 3094 and y + h >= 1434
    # Head room without a calibration: a share of the area's height above it.
    assert y <= 878 - 0.2 * (1434 - 878) and choice.head_room == "estimate"
    assert choice.cut == 0
    assert x >= 0 and x + w <= SIZE[0] and y >= 0 and y + h <= SIZE[1]
    assert w < 3200  # tight: much less than the picture


def test_width_fit_takes_the_whole_width():
    choice = choose_crop(AREA, SIZE, fit="width")
    x, y, w, h = choice.rect
    assert (x, w, h) == (0, 3840, 2160) and choice.cut == 0
    assert y <= 878 and y + h >= 1434


def test_an_area_too_tall_for_the_ratio_is_cut_and_says_so():
    tall = [(100, 100), (3700, 100), (3700, 2800), (100, 2800)]
    choice = choose_crop(tall, SIZE)
    x, y, w, h = choice.rect
    assert (w, h) == (3840, 2160)
    assert choice.cut == pytest.approx(1 - 2160 / 2700, abs=0.02)


def test_head_room_from_the_calibration():
    # A camera on a mast, looking across the pitch.
    lens = unknown_lens(*SIZE)
    calibration = PitchCalibration(
        lens=lens, pose=CameraPose(position=(0, -20, 8), rotation=(1.75, 0.0, 0.0))
    )
    camera = calibration.camera()
    ground = np.array([[-20, 0], [20, 0], [20, 30], [-20, 30]], dtype=float)
    area, ok = camera.to_image(ground)
    assert ok.all()
    choice = choose_crop(area, SIZE, calibration=calibration)
    assert choice.head_room == "calibration"
    heads, _ = camera.to_image(ground, z=2.0)
    assert choice.rect[1] <= heads[:, 1].min()
    assert choice.rect[1] + choice.rect[3] >= area[:, 1].max()


def test_clip_polygon():
    square = [(-5, -5), (5, -5), (5, 5), (-5, 5)]
    clipped = clip_polygon(square, (10, 10))
    assert sorted(clipped) == sorted([(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)])
    assert clip_polygon([(20, 20), (30, 20), (30, 30)], (10, 10)) == []


def _step(op, w, h, crop=None):
    return ProvenanceStep(
        op=op,
        source=SourceRef(content_hash="x", file_name="x", width=w, height=h, time_base="1/30"),
        pts_offset=0,
        created_at="",
        tool="",
        crop=crop,
    )


def test_pixel_map_composes_crops_and_scales():
    # 3840x2880, cropped to 3200x1800 at (320, 600), recoded to 1920x1080, then cropped
    # again to 960x540 at (480, 270) and kept at that size.
    steps = [_step("recode", 3840, 2880, (320, 600, 3200, 1800)),
             _step("recode", 1920, 1080, (480, 270, 960, 540))]  # fmt: skip
    m = pixel_map(steps, (960, 540))
    assert m.source_size == (3840, 2880) and m.cropped
    assert m.scale == pytest.approx((0.6, 0.6))
    assert m.origin == pytest.approx((320 + 480 / 0.6, 600 + 270 / 0.6))
    assert not pixel_map([_step("recode", 3840, 2880)], (1920, 1440)).cropped


def test_a_cropped_recode_carries_moved_and_clipped(recording, tmp_path):  # noqa: F811
    path, index = recording
    game = _export(recording, tmp_path)
    carry(game, path)
    small = tmp_path / "game_crop.mp4"
    recode(game, small, RecodeSettings(height=16, encoder="software", crop=(16, 8, 32, 32)))
    info = probe(small)
    assert (info.width, info.height) == (16, 16)
    assert info.provenance[-1].crop == (16, 8, 32, 32)
    m = mapping(small)
    assert m.origin == (16, 8) and m.scale == (0.5, 0.5)

    result = carry(small)
    h = load_frame_index(small).content_hash
    detections = A.Analysis.load(A.find_analyses(small, h)[0])
    # Moved and scaled ...
    x1, y1, x2, y2 = _box(FIRST + 3)
    assert detections.frames[3].detections[0].bbox == (
        (x1 - 16) / 2, (y1 - 8) / 2, (x2 - 16) / 2, (y2 - 8) / 2,
    )  # fmt: skip
    # ... dropped when outside (frame 40: x 0..8), clipped when cut by the edge.
    assert detections.frames[10].detections == []
    assert detections.frames[19].detections[0].bbox[0] == 0
    # Colour samples of dropped detections go too.
    colors = find_colors(A.find_analyses(small, h)[0])
    frames = {f.frame: f for f in C.iter_records(colors) if isinstance(f, C.Frame)}
    assert frames[10].samples == [] and frames[0].samples[0].index == 0
    # The pitch area clipped to the picture.
    view = Annotations.load(find_annotations(h, small)).view()
    assert all(0 <= x <= 16 and 0 <= y <= 16 for x, y in view.area)
    # The ball label at frame 40 was at (10, 10): outside the crop, so gone.
    assert Labels.load(find_labels(h, small)).labels == []
    # The camera is the same camera: it sees a ground point at the moved pixel.
    lens = view.calibration.lens
    assert (lens.width, lens.height, lens.cx, lens.cy) == (16, 16, 8, 8)
    before = PitchCalibration(
        lens=unknown_lens(64, 48),
        pose=CameraPose(position=(0, -30, 8), rotation=(1.2, 0.1, 0.0)),
    ).camera()
    point = np.array([[3.0, 4.0]])
    expected = (before.to_image(point)[0] - np.array([16, 8])) / 2
    assert np.allclose(view.calibration.camera().to_image(point)[0], expected)
    assert len(result.files) == 6


def test_recode_cli_crops_around_the_pitch_and_carries(recording, tmp_path):  # noqa: F811
    path, _ = recording
    runner = CliRunner()
    out = tmp_path / "day_crop.mp4"
    args = ["recode", str(path), "--encoder", "software", "-o", str(out), "--crop", "16:9"]
    res = runner.invoke(main, [*args, "--carry"])
    assert res.exit_code == 0, res.output
    assert "crop " in res.output and "head room from the calibration" in res.output
    assert "annotations: day_crop.mp4.annotations.jsonl" in res.output
    info = probe(out)
    x, y, w, h = info.provenance[-1].crop
    assert (info.width, info.height) == (w, h) and abs(w / h - 16 / 9) < 0.1

    bare = tmp_path / "bare.mp4"
    out.rename(bare)
    res = runner.invoke(main, ["recode", str(bare), "--crop", "16:9", "-o", str(out), "-f"])
    assert res.exit_code != 0 and "no pitch area to crop around" in res.output
    res = runner.invoke(main, ["recode", str(bare), "--crop", "1,2,30,20", "-o", str(out)])
    assert res.exit_code != 0 and "even numbers" in res.output
    res = runner.invoke(main, [*args[:-1], "2,2,30,20", "-f"])
    assert res.exit_code == 0, res.output


def test_a_cropped_recode_keeps_its_camera_profile(recording, tmp_path, monkeypatch):  # noqa: F811
    from openpitch.core.video import dji as dji_module
    from test_camera_share import _profile

    path, _ = recording
    header = dji_module.DjiHeader(model="DJI OsmoAction6", fov="standard", stabilization=False)
    real = dji_module.read_header
    monkeypatch.setattr(
        dji_module,
        "read_header",
        lambda p: header if Path(p).name == path.name else real(p),
    )
    users = Path(os.environ["OPENPITCH_DATA_DIR"]) / "cameras"
    users.mkdir(parents=True, exist_ok=True)
    from openpitch.core.camera.profile import save_profile

    save_profile(_profile(width=64, height=48, fx=40.0), users / "mine.camera.json")
    out = tmp_path / "crop.mp4"
    recode(path, out, RecodeSettings(encoder="software", crop=(8, 6, 48, 28)))
    # The recode keeps the recording's header as a tag ...
    assert real(out) == header
    from openpitch.core.pitch.lens import lens_for_video

    # ... and the profile's lens is mapped through the crop.
    lens = lens_for_video(out, 48, 28)
    assert lens.source == "profile"
    assert (lens.fx, lens.cx, lens.cy) == pytest.approx((40.0, 32 - 8, 24 - 6))
    half = lens_for_video(out, 24, 14)  # a proxy at half the size
    assert (half.fx, half.cx) == pytest.approx((20.0, 12.0))
