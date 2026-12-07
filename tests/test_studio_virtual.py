# SPDX-License-Identifier: GPL-3.0-or-later
"""Studio's virtual camera on a panorama (offscreen): toggling, dragging, zooming, the
overview, overlays mapped into the view."""

import json
import os
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("cv2")

from stitchscene import level_layout, scene_texture, world_panorama, write_video  # noqa: E402

LAYOUT = level_layout(300.0)


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    d = tmp_path_factory.mktemp("virtual")
    pano = world_panorama(scene_texture(seed=4), LAYOUT)
    video = write_video(d / "pano.mp4", [pano] * 20)
    stitch = {"kind": "stitch", "version": 1, "layout": LAYOUT.model_dump()}
    (d / "pano.mp4.stitch.json").write_text(json.dumps(stitch))
    plain = write_video(d / "plain.mp4", [np.full((96, 128, 3), 90, np.uint8)] * 5)
    return video, plain


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _until(app, condition, timeout=30.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError("condition not met")
        app.processEvents()
        time.sleep(0.005)


@pytest.fixture
def window(app, videos, tmp_path, monkeypatch):
    from openpitch.studio.window import MainWindow

    monkeypatch.setenv("OPENPITCH_DATA_DIR", str(tmp_path / "data"))
    w = MainWindow(hwaccel=None)
    w.resize(1400, 800)
    w.show()
    w.open(videos[0])
    _until(app, lambda: w.video is not None and w.view.image is not None)
    yield w
    w.close()


def _mouse(view, kind, pos, button=None):
    """A mouse event at widget ``pos``; the middle button (panning) by default."""
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    types = {
        "press": QEvent.Type.MouseButtonPress,
        "move": QEvent.Type.MouseMove,
        "release": QEvent.Type.MouseButtonRelease,
    }
    button = button or Qt.MouseButton.MiddleButton
    held = Qt.MouseButton.NoButton if kind == "release" else button
    p = QPointF(*pos)
    event = QMouseEvent(types[kind], p, p, button, held, Qt.KeyboardModifier.NoModifier)
    {"press": view.mousePressEvent, "move": view.mouseMoveEvent}.get(kind, view.mouseReleaseEvent)(
        event
    )


def _wheel(view, notches):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent

    p = QPointF(view.width() / 2, view.height() / 2)
    event = QWheelEvent(
        p,
        p,
        QPoint(0, 0),
        QPoint(0, int(120 * notches)),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    view.wheelEvent(event)


def test_toggle_drag_zoom_and_overview(app, window, videos):
    from openpitch.studio.virtual import VIEW_SIZE

    assert window.virtual is not None and window.virtual_action.isEnabled()
    raw = window.view.image
    assert (raw.width(), raw.height()) == (LAYOUT.width, LAYOUT.height)

    window.virtual_action.trigger()
    assert window.virtual_on and window.virtual_action.isChecked()
    image = window.view.image
    assert (image.width(), image.height()) == VIEW_SIZE
    assert window.view.source_size == VIEW_SIZE
    assert "fov 80" in window.view_label.text()
    start = window.virtual.camera

    # Drag right: the scene follows the pointer, so the camera turns left.
    window.repaint()
    app.processEvents()
    cx, cy = window.view.width() / 2, window.view.height() / 2
    from PySide6.QtCore import Qt

    left = Qt.MouseButton.LeftButton
    _mouse(window.view, "press", (cx, cy), left)  # the left button never pans
    _mouse(window.view, "move", (cx + 100, cy + 40), left)
    _mouse(window.view, "release", (cx + 100, cy + 40), left)
    assert window.virtual.camera == start
    right = Qt.MouseButton.RightButton
    _mouse(window.view, "press", (cx, cy), right)
    _mouse(window.view, "move", (cx + 100, cy + 40), right)
    _mouse(window.view, "release", (cx + 100, cy + 40), right)
    _until(app, lambda: window.view.image is not image)
    moved = window.virtual.camera
    assert moved.yaw < start.yaw - 2 and moved.pitch > start.pitch + 0.5
    assert f"yaw {moved.yaw:+.0f}" in window.view_label.text()

    _wheel(window.view, 2)  # zoom in
    _until(app, lambda: window.virtual.camera.fov < moved.fov)
    assert window.virtual.camera.fov == pytest.approx(80 * 0.81)
    _wheel(window.view, -50)
    _until(app, lambda: window.virtual.camera.fov == 100)

    # Playback keeps going through the view.
    window.seek(10)
    _until(app, lambda: window.shown == 10)
    assert window.view.image.width() == VIEW_SIZE[0]

    window.panini_action.trigger()
    assert window.virtual.panini and window.panini_action.isChecked()
    assert not window.virtual_action.isChecked()
    image = window.view.image
    assert image.width() == VIEW_SIZE[0] and image.height() < VIEW_SIZE[1]
    before = window.virtual.camera
    _mouse(window.view, "press", (cx, cy))
    _mouse(window.view, "move", (cx + 100, cy))
    _mouse(window.view, "release", (cx + 100, cy))
    app.processEvents()
    assert window.virtual.camera == before  # the overview does not pan

    window.panini_action.trigger()  # back to the camera it was opened from
    assert window.virtual_on and not window.virtual.panini
    window.panini_action.trigger()
    window.virtual_action.trigger()  # from the overview to the camera
    assert window.virtual_on and not window.virtual.panini
    window.virtual_action.trigger()  # back to the panorama
    assert not window.virtual_on
    window.panini_action.trigger()
    window.panini_action.trigger()  # opened from the panorama: back to it
    assert not window.virtual_on
    image = window.view.image
    assert (image.width(), image.height()) == (LAYOUT.width, LAYOUT.height)
    assert window.view.source_size == (LAYOUT.width, LAYOUT.height)


def test_overlays_in_the_view(app, window):
    from openpitch.core.schema.analysis import Detection
    from openpitch.core.stitch.view import panorama_to_view

    window.virtual_action.trigger()
    cam = window.virtual
    view = cam.view
    # A box straight ahead of the camera lands in the middle of the picture.
    x = (np.radians(view.yaw) - LAYOUT.theta0) * LAYOUT.focal
    y = (-np.tan(np.radians(view.pitch)) - LAYOUT.h0) * LAYOUT.focal
    ahead = Detection(cls="player", conf=0.9, bbox=(x - 5, y - 10, x + 5, y + 10))
    behind_x = (np.radians(view.yaw) + np.pi - LAYOUT.theta0) * LAYOUT.focal
    behind = Detection(cls="player", conf=0.9, bbox=(behind_x, y, behind_x + 4, y + 8))
    size = (LAYOUT.width, LAYOUT.height)
    shown, off = cam.detections([ahead, behind], [False, True], size)
    assert len(shown) == 1 and off == [False]
    x1, y1, x2, y2 = shown[0].bbox
    assert (x1 + x2) / 2 == pytest.approx(view.width / 2, abs=0.5)
    assert (y1 + y2) / 2 == pytest.approx(view.height / 2, abs=0.5)
    assert x2 - x1 > 10  # zoomed in from the panorama

    # The pitch area is drawn through the view, clipped behind the camera.
    area = [(10.0, 200.0), (LAYOUT.width - 10.0, 200.0), (LAYOUT.width - 10.0, 400.0)]
    area.append((10.0, 400.0))
    poly = cam.polygon(area, size)
    assert len(poly) > 20
    u, v, front = panorama_to_view(LAYOUT, view, np.array([x]), np.array([300.0]))
    assert front[0]

    # Drawing the area works on the panorama itself: it leaves the virtual camera.
    window.start_area()
    assert not window.virtual_on and window.view.area_draft == []
    window.cancel_area()


def test_plain_video_has_no_virtual_camera(app, window, videos):
    window.open(videos[1])
    _until(app, lambda: window.video is not None and window.view.image is not None)
    assert window.virtual is None
    assert not window.virtual_action.isEnabled()
    window.toggle_virtual()
    assert not window.virtual_on


def _drag(app, window, dx):
    cx, cy = window.view.width() / 2, window.view.height() / 2
    _mouse(window.view, "press", (cx, cy))
    _mouse(window.view, "move", (cx + dx, cy))
    _mouse(window.view, "release", (cx + dx, cy))
    app.processEvents()


def _show(app, window, frame):
    window.seek(frame)
    _until(app, lambda: window.shown == frame)


def test_camera_keyframes_on_a_clip(app, window):
    """K sets a keyframe from the view, playing and scrubbing follow the path until the
    user drags, Shift+K deletes, C confirms a suggested path."""
    from openpitch.core.schema.annotations import CameraKey, CameraPath, Event, Generator
    from openpitch.core.stitch.camerapath import layout_id

    index = window.index
    clip = window.annotations.put(Event(pts_start=index.pts_of(2), pts_end=index.pts_of(18)))
    window._refresh_clips()
    window.set_camera_key()  # not in the virtual camera
    assert window.annotations.get(clip.id).camera_path is None

    window.virtual_action.trigger()
    _show(app, window, 1)
    window.set_key_action.trigger()  # outside the clip
    assert window.annotations.get(clip.id).camera_path is None

    _show(app, window, 4)
    _drag(app, window, 200)
    left = window.virtual.camera
    window.set_key_action.trigger()
    path = window.annotations.get(clip.id).camera_path
    assert path is not None and path.layout == layout_id(LAYOUT) and path.source == "manual"
    assert path.keys[0].pts == index.pts_of(4) and path.keys[0].yaw == pytest.approx(left.yaw)

    _show(app, window, 14)
    _drag(app, window, -400)
    right = window.virtual.camera
    assert right.yaw > left.yaw + 10
    window.set_key_action.trigger()
    assert len(window.annotations.get(clip.id).camera_path.keys) == 2
    assert window.timeline.clips[0].keys == (4, 14)

    # Scrubbing follows the path: between the keyframes, between their yaws.
    _show(app, window, 9)
    middle = window.virtual.camera.yaw
    assert left.yaw < middle < right.yaw
    # Before the first keyframe the camera holds still.
    _show(app, window, 2)
    assert window.virtual.camera.yaw == pytest.approx(left.yaw)

    # Dragging pauses following: the next frame shown keeps the dragged view...
    _show(app, window, 9)
    _drag(app, window, 100)
    dragged = window.virtual.camera.yaw
    assert dragged != pytest.approx(middle)
    window.server.request(10, "play")
    _until(app, lambda: window.shown == 10)
    assert window.virtual.camera.yaw == pytest.approx(dragged)
    # ...until the next seek.
    _show(app, window, 9)
    assert window.virtual.camera.yaw == pytest.approx(middle)

    # K at a keyframe (within a frame) moves it instead of adding one.
    _show(app, window, 14)
    _drag(app, window, 50)
    window.set_key_action.trigger()
    path = window.annotations.get(clip.id).camera_path
    assert [k.pts for k in path.keys] == [index.pts_of(4), index.pts_of(14)]
    assert path.keys[1].yaw == pytest.approx(window.virtual.camera.yaw)

    window.delete_key_action.trigger()
    assert [k.pts for k in window.annotations.get(clip.id).camera_path.keys] == [index.pts_of(4)]
    _show(app, window, 10)
    window.delete_key_action.trigger()  # no keyframe here
    assert len(window.annotations.get(clip.id).camera_path.keys) == 1

    # A suggested path: hollow marks, C confirms it; one for another stitch is flagged.
    suggested = CameraPath(
        keys=[CameraKey(pts=index.pts_of(5), yaw=0.0, pitch=-8.0, fov=70.0)],
        layout="000000000000",
        source="auto",
        status="suggested",
        generator=Generator(stage="follow"),
    )
    window.annotations.put_path(clip.id, None)
    assert window.annotations.suggest_path(clip.id, suggested)
    window._refresh_clips()
    assert window.timeline.clips[0].path_suggested
    text = window.clip_list.topLevelItem(0).text(4)
    assert "suggested" in text and "another stitch" in text
    window.selected = clip.id
    window.confirm_action.trigger()
    assert window.annotations.get(clip.id).camera_path.status == "confirmed"
    assert not window.timeline.clips[0].path_suggested


def test_follow_the_action_job(app, window, tmp_path, monkeypatch):
    """Analysis > Follow the action runs as a job and suggests a path on the clip at the
    playhead, which the view then follows."""
    from openpitch.core.schema.analysis import (
        AnalysisVideo,
        AnalysisWriter,
        Detection,
        Frame,
        Header,
    )
    from openpitch.core.schema.annotations import Event

    index = window.index
    header = Header(
        video=AnalysisVideo(
            content_hash=window.annotations.header.video.content_hash,
            width=LAYOUT.width,
            height=LAYOUT.height,
            time_base=str(index.time_base),
            frame_count=len(index),
        ),
        params={"stage": "track", "ball": {}},
    )
    tracking = tmp_path / "tracks.analysis.jsonl"
    with AnalysisWriter.open(tracking, header) as writer:
        for i in range(len(index)):
            yaw = np.radians(-30 + 3 * i)
            x = (yaw - LAYOUT.theta0) * LAYOUT.focal
            y = (np.tan(np.radians(10)) - LAYOUT.h0) * LAYOUT.focal
            ball = Detection(track_id=1, cls="ball", conf=0.6, bbox=(x - 2, y - 2, x + 2, y + 2))
            writer.write(Frame(frame=i, pts=index.pts_of(i), detections=[ball]))
    monkeypatch.setattr(window, "_tracking_file", lambda: tracking)
    errors = []
    monkeypatch.setattr(
        "openpitch.studio.window.QMessageBox.critical", lambda *a: errors.append(a[-1])
    )
    clip = window.annotations.put(Event(pts_start=index.pts_of(0), pts_end=index.pts_of(19)))
    window.selected = clip.id  # the clip of the earlier test is in the same file
    window._refresh_clips()
    window.virtual_action.trigger()
    _show(app, window, 15)
    assert window.follow_action.isEnabled()
    job = window.follow_action_job()
    assert job is not None
    _until(app, lambda: window.job is None, timeout=60)
    assert not errors, errors[0]
    path = window.annotations.get(clip.id).camera_path
    assert path is not None and path.suggested
    assert "suggested" in window.statusBar().currentMessage()
    assert next(c for c in window.timeline.clips if c.id == clip.id).path_suggested
    assert window.virtual.camera.yaw > -10  # following the ball to the right

    # Export renders a clip with a path through it, 1080p.
    import av

    out = tmp_path / "export"
    out.mkdir()
    window.export([window.annotations.get(clip.id)], out)
    _until(app, lambda: window.job is None, timeout=120)
    assert not errors, errors[0]
    assert "rendered through their camera path" in window.statusBar().currentMessage()
    (rendered,) = out.iterdir()
    with av.open(str(rendered)) as c:
        cc = c.streams.video[0].codec_context
        assert (cc.width, cc.height, cc.name) == (1920, 1080, "h264")
