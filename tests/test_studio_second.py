# SPDX-License-Identifier: GPL-3.0-or-later
"""The second camera of a rig in Studio, next to the main video (offscreen)."""

import os
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")

from audiogen import RATE, camera, video_with_audio, world  # noqa: E402

#: Frame numbers are drawn as BITS black or white blocks across the top, and the
#: second camera adds SECOND to its numbers, so the two pictures can be told apart.
BITS, BLOCK, ROWS = 12, 16, 16
SIZE = (BITS * BLOCK, 64)
SECOND = 2048


def _numbered(offset: int = 0):
    def frame(i: int) -> np.ndarray:
        img = np.full((SIZE[1], SIZE[0], 3), 128, np.uint8)
        for b in range(BITS):
            img[:ROWS, b * BLOCK : (b + 1) * BLOCK] = 255 if ((i + offset) >> b) & 1 else 0
        return img

    return frame


def _read_number(image) -> int:
    image = image.convertToFormat(image.Format.Format_RGB888)
    w, h = image.width(), image.height()
    rows = np.frombuffer(image.constBits(), np.uint8).reshape(h, image.bytesPerLine())
    rgb = rows[:, : w * 3].reshape(h, w, 3)
    block = w // BITS
    rows_px = ROWS * h // SIZE[1]
    value = 0
    for b in range(BITS):
        cell = rgb[2 : rows_px - 2, b * block + 2 : (b + 1) * block - 2]
        if cell.mean() > 127:
            value |= 1 << b
    return value


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    """Two 60 s cameras: the second started 3.25 s after the main one, at 15 fps."""
    d = tmp_path_factory.mktemp("rig")
    (d / "Left").mkdir()
    (d / "Right").mkdir()
    scene = world(64.0, 10)
    main = video_with_audio(
        d / "Left" / "part.mp4",
        scene[: 60 * RATE],
        "2026-01-01T10:00:00Z",
        frame=_numbered(),
        size=SIZE,
    )
    right_track = camera(scene, 3.25, 0.0, 11)[: 50 * RATE]  # stops 6.75 s early
    other = video_with_audio(
        d / "Right" / "part.mp4",
        right_track,
        "2026-01-01T10:00:03Z",
        fps=15,
        frame=_numbered(SECOND),
        size=SIZE,
    )
    unrelated = video_with_audio(
        d / "other.mp4", world(60.0, 12)[: 60 * RATE], "2026-01-01T10:00:00Z", size=SIZE
    )
    return main, other, unrelated


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _until(app, condition, timeout=60.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError("condition not met")
        app.processEvents()
        time.sleep(0.005)


@pytest.fixture
def window(app, rig):
    from openpitch.studio.window import MainWindow

    w = MainWindow(hwaccel=None)
    w.resize(1400, 800)
    w.show()
    w.open(rig[0])
    _until(app, lambda: w.video is not None and w.view.image is not None)
    yield w
    w.close()


def _second_shows(window) -> int | None:
    image = window.second_view.image
    return None if image is None else _read_number(image) - SECOND


def _settle(app, window, main_frame: int, second_frame: int | None) -> None:
    def ok():
        if window.shown != main_frame or _read_number(window.view.image) != main_frame:
            return False
        if second_frame is None:
            return window.second_view.image is None
        return _second_shows(window) == second_frame

    _until(app, ok)


def test_second_camera_follows_the_main_one(app, window, rig):
    _, other, _ = rig
    window.seek(100)  # 10 s
    _until(app, lambda: window.shown == 100)
    job = window.open_second(other)
    assert job is not None and window.second_view.isVisible()
    _until(app, lambda: window.job is None and window.second.sync is not None)
    sync = window.second.sync
    assert abs(sync.offset - 3.25) < 1e-3 and sync.confident
    assert "starts 3.25" in window.second_label.text() and "after" in window.second_label.text()
    assert "in sync" in window.second_label.text()
    # Main 10 s is second 6.75 s: frame 101.25 at 15 fps.
    _settle(app, window, 100, 101)
    assert window.second_view.caption == "Right/part.mp4"
    assert window.view.caption == "Left/part.mp4"

    # Seeking, stepping and scrubbing move it along.
    window.seek(200)  # 20 s -> 16.75 s, frame 251.25
    _settle(app, window, 200, 251)
    window.step(1)  # 20.1 s -> 16.85 s, 252.75
    _settle(app, window, 201, 253)
    window._scrubbed(300, False)  # 30 s -> 26.75 s, 401.25
    _settle(app, window, 300, 401)

    # Nudging: one of its frames later, then 0.1 s earlier.
    window.nudge_second(1)
    assert window.second.offset == pytest.approx(sync.offset - 1 / 15, abs=1e-6)
    _settle(app, window, 300, 402)
    window.nudge_second(seconds=-0.1)
    assert window.second.offset == pytest.approx(sync.offset - 1 / 15 + 0.1, abs=1e-6)
    _settle(app, window, 300, 401)  # 401.25 + 1 - 1.5
    assert "shifted" in window.second_label.text()

    # No frame before it started or after it stopped: blank, with a note.
    window.seek(10)  # 1 s: the second camera starts 3.25 s in
    _settle(app, window, 10, None)
    assert "starts later" in window.second_view.placeholder
    window.seek(590)  # 59 s -> 55.75 s, after its 50 s
    _settle(app, window, 590, None)
    assert "has ended" in window.second_view.placeholder

    # Playback carries it along.
    window.seek(100)
    _settle(app, window, 100, 101)  # still nudged: 101.25 + 1 - 1.5
    window.toggle_play()
    _until(app, lambda: window.current >= 110)
    window.pause()
    frame = window.current
    expected = window.second.frame_for(window.index, frame)
    _settle(app, window, frame, expected)


def test_swap_sides_seam_view_and_close(app, window, rig):
    _, other, _ = rig
    window.open_second(other)
    _until(app, lambda: window.job is None and window.second.sync is not None)
    _settle(app, window, 0, None)
    row = window.pictures_row
    assert row.indexOf(window.view) == 0 and row.indexOf(window.second_view) == 1

    window.swap_action.trigger()
    assert row.indexOf(window.second_view) == 0 and row.indexOf(window.view) == 1

    # Seam view: the left picture's right half and the right picture's left half.
    window.seam_action.trigger()
    assert window.seam_action.isChecked()
    assert window.second_view.crop == (0.5, 1.0) and window.view.crop == (0.0, 0.5)
    window.swap_sides()
    assert window.view.crop == (0.5, 1.0) and window.second_view.crop == (0.0, 0.5)
    # Larger: a half fills as much of the widget as a whole picture did.
    window.seek(100)
    _settle(app, window, 100, 101)
    app.processEvents()
    visible = window.view._visible
    assert visible is not None and window.view._target.width() > visible.width() * 1.9
    # The inner halves meet: the left picture against its right edge.
    assert visible.right() == pytest.approx(window.view.width(), abs=1)
    # Source pixels still map through the crop (overlays stay in place).
    x, y = window.view.to_source(visible.center())
    assert x == pytest.approx(SIZE[0] * 0.75, abs=2) and y == pytest.approx(SIZE[1] / 2, abs=2)
    window.seam_action.trigger()
    assert window.view.crop == (0.0, 1.0)

    window.close_second_action.trigger()
    assert not window.second.active and not window.second_view.isVisible()
    assert window.view.caption == "" and not window.second_label.isVisible()
    assert not window.swap_action.isEnabled()
    window.seek(120)
    _until(app, lambda: window.shown == 120)
    assert window.second_view.image is None


def test_no_common_sound_then_offset_by_hand(app, window, rig):
    _, _, unrelated = rig
    window.seek(100)
    window.open_second(unrelated)
    _until(app, lambda: window.job is None and window.second.video is not None)
    assert window.second.sync is None
    assert "no common sound" in window.statusBar().currentMessage()
    assert "not synchronized" in window.second_label.text()
    window.set_second_offset(-2.0)  # started 2 s before: main 10 s is its 12 s
    assert window.second.offset == -2.0
    assert "starts 2.0000 s before" in window.second_label.text()
    _until(app, lambda: window.second.wanted == 120)


def test_sync_from_a_stitch_file(app, window, rig, tmp_path):
    import json

    from openpitch.core.fingerprint import fingerprint
    from openpitch.core.stitch.sync import SyncResult

    main, other, _ = rig
    # The main video was the stitch's right camera this time; the geometry and the rest
    # of a stitch file are not needed for this.
    sync = SyncResult.by_hand(-3.25, str(other), str(main))
    data = {
        "kind": "stitch",
        "left": str(other),
        "right": str(main),
        "left_hash": fingerprint(other),
        "right_hash": window.index.content_hash,
        "sync": sync.model_dump(),
        "geometry": {},
    }
    path = tmp_path / "pano.mp4.stitch.json"
    path.write_text(json.dumps(data))
    assert window.open_from_stitch(path)
    assert window.job is None  # no audio sync needed
    assert window.second_left  # it was the stitch's left camera
    assert window.second.offset == pytest.approx(3.25)
    assert window.pictures_row.indexOf(window.second_view) == 0
    window.seek(100)
    _settle(app, window, 100, 101)


def test_labeling_and_the_second_camera_take_turns(app, window, rig):
    """They share Alt+arrows (label jumps, camera nudges), so only one is on at a time."""
    _, other, _ = rig
    window.open_second(other)
    _until(app, lambda: window.job is None and window.second.sync is not None)
    assert not any(a.isEnabled() for a in window.label_jump_actions)
    assert all(a.isEnabled() for a in window.second_actions[2:6])  # the nudges
    window.toggle_labeling()  # closes the second camera
    assert window.labeler is not None and not window.second.active
    assert all(a.isEnabled() for a in window.label_jump_actions)
    assert not any(a.isEnabled() for a in window.second_actions[2:6])
    window.open_second(other)  # ends labeling
    _until(app, lambda: window.job is None and window.second.sync is not None)
    assert window.labeler is None and window.second.active
    window.close_second()
