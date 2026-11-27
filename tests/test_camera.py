# SPDX-License-Identifier: GPL-3.0-or-later
import json
import math
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.camera import load_board, load_profile, make_board
from openpitch.core.camera.board import layout

cv2 = pytest.importorskip("cv2")

#: The synthetic camera: 960x720, about 69 degrees horizontally.
SIZE = (960, 720)
K_TRUE = np.array([[700.0, 0, 480], [0, 700.0, 360], [0, 0, 1]])


def _rotation(rx, ry, rz):
    return cv2.Rodrigues(np.radians([rx, ry, rz]))[0]


def _board_video(path, spec, frames=36, seed=7):
    """Video of the board seen by K_TRUE (no distortion) from varied poses."""
    from openpitch.core.camera.board import cv_board

    cols, rows = spec.squares
    sq_px, margin = spec.square_px, spec.square_px // 2
    board_img = cv_board(spec).generateImage((cols * sq_px, rows * sq_px), marginSize=0)
    padded = cv2.copyMakeBorder(
        board_img, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255
    )
    unit = 1.0 / sq_px  # board units (squares) per board pixel
    to_world = np.array([[unit, 0, -margin * unit], [0, unit, -margin * unit], [0, 0, 1]])
    center = np.array([cols / 2, rows / 2, 0])
    rng = np.random.default_rng(seed)
    with av.open(str(path), "w", format="mp4") as out:
        stream = out.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = *SIZE, "yuv420p"
        stream.options = {"qp": "0", "preset": "ultrafast"}
        for i in range(frames):
            R = _rotation(*rng.uniform(-35, 35, 2), rng.uniform(-10, 10))
            depth = rng.uniform(13, 18)
            target = np.array([rng.uniform(150, 810), rng.uniform(120, 600), 1.0])
            t = depth * np.linalg.inv(K_TRUE) @ target - R @ center
            H = K_TRUE @ np.column_stack([R[:, 0], R[:, 1], t]) @ to_world
            gray = cv2.warpPerspective(padded, H, SIZE, borderValue=110)
            frame = av.VideoFrame.from_ndarray(np.dstack([gray] * 3), format="rgb24")
            frame.pts = i
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return path


#: The synthetic fisheye: OpenCV's model, about 128 degrees across 960 px.
FISHEYE_F = 430.0
FISHEYE_K = (0.02, -0.01, 0.0, 0.0)


def _fisheye_board_video(path, spec, frames=40, seed=11):
    """Video of the board seen through the fisheye from varied poses (by remapping
    every output pixel through the lens onto the board)."""
    from openpitch.core.camera.board import cv_board

    cols, rows = spec.squares
    sq_px, margin = spec.square_px, spec.square_px // 2
    board_img = cv_board(spec).generateImage((cols * sq_px, rows * sq_px), marginSize=0)
    padded = cv2.copyMakeBorder(
        board_img, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255
    )
    unit = 1.0 / sq_px
    to_world = np.array([[unit, 0, -margin * unit], [0, unit, -margin * unit], [0, 0, 1]])
    center = np.array([cols / 2, rows / 2, 0])
    # Every output pixel's ray, from the fisheye model (theta_d -> theta by Newton).
    u, v = np.meshgrid(np.arange(SIZE[0]) + 0.0, np.arange(SIZE[1]) + 0.0)
    x, y = (u - SIZE[0] / 2) / FISHEYE_F, (v - SIZE[1] / 2) / FISHEYE_F
    rd = np.hypot(x, y)
    theta = rd.copy()
    k1, k2, k3, k4 = FISHEYE_K
    for _ in range(30):
        t2 = theta * theta
        f = theta * (1 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - rd
        df = 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + 9 * k4 * t2)))
        theta -= f / df
    s = np.where(rd > 1e-12, np.tan(theta) / np.maximum(rd, 1e-12), 1.0)
    plane = np.stack([x * s, y * s, np.ones_like(x)], axis=-1)  # on z = 1
    rng = np.random.default_rng(seed)
    with av.open(str(path), "w", format="mp4") as out:
        stream = out.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = *SIZE, "yuv420p"
        stream.options = {"qp": "0", "preset": "ultrafast"}
        for i in range(frames):
            R = _rotation(*rng.uniform(-30, 30, 2), rng.uniform(-10, 10))
            depth = rng.uniform(8, 11)
            # Aim at points all over the picture, edges included.
            a = np.radians(rng.uniform(-55, 55)), np.radians(rng.uniform(-40, 40))
            aim = np.array([math.tan(a[0]), math.tan(a[1]), 1.0])
            t = depth * aim / np.linalg.norm(aim) - R @ center
            h = np.column_stack([R[:, 0], R[:, 1], t]) @ to_world  # board px -> plane
            back = plane @ np.linalg.inv(h).T
            ok = back[..., 2] > 0
            mx = np.where(ok, back[..., 0] / back[..., 2], -1).astype(np.float32)
            my = np.where(ok, back[..., 1] / back[..., 2], -1).astype(np.float32)
            gray = cv2.remap(padded, mx, my, cv2.INTER_LINEAR, borderValue=110)
            frame = av.VideoFrame.from_ndarray(np.dstack([gray] * 3), format="rgb24")
            frame.pts = i
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return path


@pytest.fixture(scope="module")
def board_files(tmp_path_factory):
    d = tmp_path_factory.mktemp("camera")
    result = CliRunner().invoke(
        main,
        [
            "camera",
            "board",
            "--size",
            "1280x800",
            "--screen-mm",
            "300x187.5",
            "--rows",
            "7",
            "-o",
            str(d / "board.png"),
        ],
    )
    assert result.exit_code == 0, result.output
    spec = load_board(d / "board.json")
    return d, spec, _board_video(d / "board.mp4", spec)


def test_layout_fills_the_screen():
    assert layout(2560, 1600) == (15, 9, 160)
    assert layout(1920, 1080) == (16, 9, 108)
    assert layout(1080, 1920) == (9, 16, 108)  # portrait
    with pytest.raises(ValueError):
        layout(100, 80)
    with pytest.raises(ValueError):
        make_board(3840, 2160, rows=40)  # more markers than the dictionary has


def test_board_files(board_files):
    d, spec, _ = board_files
    assert spec.squares == (11, 7)
    assert spec.square_px == 100
    assert spec.square_mm == pytest.approx(23.438, abs=1e-3)
    image = cv2.imread(str(d / "board.png"), cv2.IMREAD_GRAYSCALE)
    assert image.shape == (800, 1280)
    detector = cv2.aruco.CharucoDetector(
        __import__("openpitch.core.camera.board", fromlist=["cv_board"]).cv_board(spec)
    )
    _, ids, _, _ = detector.detectBoard(image)
    assert len(ids) == spec.inner_corners


def test_calibration_recovers_the_camera(board_files):
    from openpitch.core.camera import calibrate

    _, spec, video = board_files
    profile = calibrate(video, spec, stride=1, hwaccel=None)
    k = profile.intrinsics
    assert k.fx == pytest.approx(700, rel=0.01)
    assert k.fy == pytest.approx(700, rel=0.01)
    assert k.cx == pytest.approx(480, abs=6)
    assert k.cy == pytest.approx(360, abs=6)
    assert profile.distortion_model == "none"  # a pinhole camera needs no terms
    assert profile.rms_px < 0.5
    hfov = math.degrees(2 * math.atan(480 / 700))
    assert profile.fov.horizontal == pytest.approx(hfov, abs=0.5)
    assert (profile.mode.width, profile.mode.height) == SIZE
    assert Fraction(profile.mode.fps) == 30
    assert profile.mode.fov_setting is None and profile.camera.model is None  # not DJI
    assert [f.distortion_model for f in profile.fits] == ["none", "k1k2", "fisheye", "k1k2p1p2k3"]
    assert len(profile.coverage) == 6 and all(len(r) == 8 for r in profile.coverage)


def test_calibration_recovers_a_fisheye(board_files, tmp_path):
    from openpitch.core.camera import calibrate
    from openpitch.core.pitch.lens import FisheyeLens, lens_from_profile

    _, spec, _ = board_files
    video = _fisheye_board_video(tmp_path / "fisheye.mp4", spec)
    profile = calibrate(video, spec, stride=1, hwaccel=None)
    assert profile.distortion_model == "fisheye"
    fits = {f.distortion_model: f for f in profile.fits}
    assert fits["fisheye"].rms_px < 0.6
    assert all(f.rms_px > 2 * fits["fisheye"].rms_px for m, f in fits.items() if m != "fisheye")
    k = profile.intrinsics
    assert k.fx == pytest.approx(FISHEYE_F, rel=0.01)
    assert k.cx == pytest.approx(480, abs=3) and k.cy == pytest.approx(360, abs=3)
    # Across the picture: 2 theta where theta_d = 480 / f.
    assert profile.fov.horizontal == pytest.approx(127.5, abs=1.5)
    # The pitch calibration takes it as its fisheye lens: same rays as the true lens.
    lens = lens_from_profile(profile, *SIZE)
    assert isinstance(lens, FisheyeLens) and lens.source == "profile"
    true = FisheyeLens(
        width=SIZE[0], height=SIZE[1], focal=FISHEYE_F, cx=480.0, cy=360.0,
        k1=FISHEYE_K[0], k2=FISHEYE_K[1], source="given",
    )  # fmt: skip
    pixels = np.array([[480.0, 360.0], [100.0, 360.0], [860.0, 100.0], [300.0, 650.0]])
    angle = np.degrees(np.arccos(np.clip((lens.rays(pixels) * true.rays(pixels)).sum(1), -1, 1)))
    assert angle.max() < 0.5


def test_calibration_rejects_footage_without_the_board(videos, tmp_path):
    from openpitch.core.camera import calibrate

    spec = make_board(1280, 800, rows=7)
    with pytest.raises(ValueError, match="found in only"):
        calibrate(videos["regular"], spec, hwaccel=None)


def test_cli_calibrate_writes_a_profile(board_files, tmp_path):
    d, _, video = board_files
    out = tmp_path / "cam.json"
    args = [
        "camera",
        "calibrate",
        str(video),
        "-b",
        str(d / "board.json"),
        "-o",
        str(out),
        "--stride",
        "2",
        "--no-hwdec",
    ]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert "* written to" in result.output and "*none" in result.output
    profile = load_profile(out)
    assert profile.intrinsics.fx == pytest.approx(700, rel=0.01)
    assert json.loads(out.read_text())["kind"] == "camera_profile"
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 1 and "--force" in result.output


def test_cli_calibrate_falls_back_to_the_data_dir(board_files, tmp_path, monkeypatch):
    """A clip on a read-only card: the profile goes to the user data directory, and the
    output says so; an unwritable --output fails before decoding."""
    import os
    import shutil

    d, _, video = board_files
    card = tmp_path / "card"
    card.mkdir()
    clip = card / "clip.mp4"
    shutil.copy(video, clip)
    card.chmod(0o555)
    try:
        if os.access(card, os.W_OK):
            pytest.skip("running as a user who can write anywhere")
        args = ["camera", "calibrate", str(clip), "-b", str(d / "board.json"), "--no-hwdec"]
        result = CliRunner().invoke(main, [*args, "--stride", "2"])
        assert result.exit_code == 0, result.output
        saved = Path(os.environ["OPENPITCH_DATA_DIR"]) / "cameras" / "clip.camera.json"
        assert saved.exists()
        assert f"* written to {saved}" in result.output
        assert f"warning: {card} is not writable, writing to {saved}" in result.output
        result = CliRunner().invoke(main, [*args, "-o", str(card / "x.camera.json")])
        assert result.exit_code == 1
        assert f"cannot write {card / 'x.camera.json'}" in result.output
        assert "detecting" not in result.output
    finally:
        card.chmod(0o755)


def test_cli_lists_models_that_could_not_be_fitted(board_files, tmp_path, monkeypatch):
    import importlib

    calibration = importlib.import_module("openpitch.core.camera.calibrate")
    real = calibration.fit

    def fit(detections, spec, size, model, guess=None):
        if model == "fisheye":
            raise ValueError("OpenCV(5.0.0) /x/y.cpp:1: error: (-215:Assertion failed) bad in f")
        return real(detections, spec, size, model, guess)

    monkeypatch.setattr(calibration, "fit", fit)
    d, _, video = board_files
    out = tmp_path / "cam.json"
    args = ["camera", "calibrate", str(video), "-b", str(d / "board.json"), "-o", str(out)]
    result = CliRunner().invoke(main, [*args, "--stride", "3", "--no-hwdec"])
    assert result.exit_code == 0, result.output
    assert " fisheye     could not be fitted: bad in f\n" in result.output
    assert [u.distortion_model for u in load_profile(out).unfitted] == ["fisheye"]


def test_profile_of_another_aspect_ratio_is_refused(board_files):
    from openpitch.core.camera import calibrate
    from openpitch.core.pitch.lens import lens_from_profile

    _, spec, video = board_files
    profile = calibrate(video, spec, stride=3, hwaccel=None)
    assert lens_from_profile(profile, 480, 360).fx == pytest.approx(profile.intrinsics.fx / 2)
    with pytest.raises(ValueError, match="another aspect ratio"):
        lens_from_profile(profile, 960, 540)  # 16:9 from a 4:3 profile
