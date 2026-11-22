# SPDX-License-Identifier: GPL-3.0-or-later
"""The Studio main window on Qt's offscreen platform: open, scrub, mark, export."""

import json
import os
import time

import av
import pytest

pytest.importorskip("PySide6")

from videogen import frame_id  # noqa: E402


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
def window(app, videos, tmp_path):
    from openpitch.studio.window import MainWindow

    src = tmp_path / "game.mp4"
    src.write_bytes(videos["regular"].read_bytes())  # 90 frames, keyframes every 30
    w = MainWindow(hwaccel=None)
    w.show()
    w.open(src)
    _until(app, lambda: w.video is not None and w.view.image is not None)
    yield w
    w.close()


def _shown_frame(window) -> int:
    from openpitch.studio.frames import preview_size

    image = window.view.image.convertToFormat(window.view.image.Format.Format_RGB888)
    import numpy as np

    width, height = image.width(), image.height()
    assert (width, height) == preview_size(width, height)
    rows = np.frombuffer(image.constBits(), np.uint8).reshape(height, image.bytesPerLine())
    return frame_id(rows[:, : width * 3].reshape(height, width, 3))


def test_seek_step_and_scrub(app, window):
    window.seek(42)
    _until(app, lambda: window.shown == 42)
    assert _shown_frame(window) == 42
    window.step(1)
    _until(app, lambda: window.shown == 43)
    assert _shown_frame(window) == 43
    window._scrubbed(50, True)  # dragging: the keyframe at or before
    _until(app, lambda: window.shown == 30)
    assert window.current == 50 and "showing keyframe 30" in window.frame_label.text()
    window.jump_keyframe(1)
    _until(app, lambda: window.shown == 60)
    window.jump_keyframe(-1)
    _until(app, lambda: window.shown == 30)


def test_mark_clip_saves_and_shows_snapped_range(app, window):
    index = window.index
    window.seek(10)
    window.mark_in()
    window.seek(40)
    window.mark_out()  # includes frame 40: Out is the start of frame 41

    path = window.video.path.with_name("game.mp4.annotations.jsonl")
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["type"] for line in lines] == ["header", "event"]
    assert (lines[1]["pts_start"], lines[1]["pts_end"]) == (index.pts_of(10), index.pts_of(41))

    (mark,) = window.timeline.clips
    assert (mark.start, mark.end, mark.snapped_start, mark.snapped_end) == (10, 41, 0, 60)
    assert window.clip_list.topLevelItemCount() == 1
    assert window.clip_list.topLevelItem(0).text(4) == "00:00.000 – 00:02.000"

    # Shift+I/O move the selected clip's In/Out; I/O always make a new clip.
    assert window.selected == mark.id
    window.seek(31)
    window.move_in()
    window.seek(70)
    window.move_out()
    (mark,) = window.timeline.clips
    assert (mark.start, mark.snapped_start, mark.end, mark.snapped_end) == (31, 30, 71, 90)
    window.seek(80)
    window.mark_in()
    window.seek(85)
    window.mark_out()
    assert len(window.timeline.clips) == 2
    window.selected = window.timeline.clips[1].id
    window.delete_clips()
    assert [m.id for m in window.timeline.clips] == [mark.id]

    # Edits and deletes are appended, and survive reopening.
    item = window.clip_list.topLevelItem(0)
    item.setText(0, "Corner")
    assert window.annotations.get(mark.id).title == "Corner"
    window.open(window.video.path)
    _until(app, lambda: window.video is not None and window.view.image is not None)
    assert window.clip_list.topLevelItem(0).text(0) == "Corner"
    window.selected = mark.id
    window.delete_clips()
    assert window.timeline.clips == []
    assert json.loads(path.read_text().splitlines()[-1])["type"] == "delete"


def test_export_runs_in_a_worker_process(app, window, tmp_path):
    window.seek(35)
    window.mark_in()
    window.seek(50)
    window.mark_out()
    out = tmp_path / "clips"
    out.mkdir()
    job = window.export(window.annotations.events, out)
    _until(app, lambda: window.job is None, timeout=120)
    assert job.outcome.kind == "done", job.outcome
    (clip,) = out.iterdir()
    assert clip.name == "game_000001-000001.mp4"
    with av.open(str(clip)) as container:
        assert sum(1 for _ in container.decode(video=0)) == 30  # [30, 60)


def test_playback_follows_the_clock(app, window):
    window.toggle_play()
    assert window.playing
    time.sleep(0.3)
    _until(app, lambda: window.current >= 5)
    window.toggle_play()
    assert not window.playing
    frame = window.current
    _until(app, lambda: window.shown == frame)


def test_proxy_preview_then_exact_frame(app, videos, tmp_path):
    from openpitch.core.video.proxy import make_proxy
    from openpitch.studio.window import MainWindow

    src = tmp_path / "game.mp4"
    src.write_bytes(videos["regular"].read_bytes())
    make_proxy(src, encoder="software")
    w = MainWindow(hwaccel=None)
    w.show()
    try:
        w.open(src)
        _until(app, lambda: w.video is not None and w.view.image is not None)
        assert w.video.proxy is not None and w.video.proxy.kind == "made"
        w.seek(47)
        # The proxy frame first, then the exact frame of the original.
        _until(app, lambda: w._exact_for == 47)
        assert _shown_frame(w) == 47
        assert not w.showing_proxy and "proxy" not in w.frame_label.text()
        w.step(1)
        assert w.showing_proxy

        w.use_proxy_action.trigger()  # off: decode the original directly
        _until(app, lambda: w.video is not None and w.video.proxy is None)
        assert w.current == 48
        _until(app, lambda: w.shown == 48 and w.view.image is not None)
        assert _shown_frame(w) == 48
    finally:
        w.close()


def test_make_proxy_from_studio(app, window):
    import openpitch.core.video.proxy as proxy_module

    job = window.make_proxy()
    _until(app, lambda: window.job is None, timeout=120)
    assert job.outcome.kind == "done", job.outcome
    _until(app, lambda: window.video is not None and window.video.proxy is not None)
    assert window.video.proxy.path == proxy_module.proxy_cache_path(window.index.content_hash)


def test_drag_clip_edges(app, window):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtTest import QTest

    from openpitch.studio.timeline import CLIP_LANE_H, RULER_H

    window.seek(10)
    window.mark_in()
    window.seek(40)
    window.mark_out()  # [10, 41)
    tl = window.timeline
    tl.resize(900, tl.height())
    y = RULER_H + CLIP_LANE_H // 2

    def x(frame):
        return round(tl.x_of(tl.time_of(frame)))

    left, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier

    assert tl.edge_at(QPointF(x(41), y)) == (window.selected, "out")
    assert tl.edge_at(QPointF(x(25), y)) is None
    QTest.mousePress(tl, left, none, QPoint(x(41), y))
    QTest.mouseMove(tl, QPoint(x(70), y))
    (mark,) = tl.clips
    assert (mark.end, mark.snapped_end) == (70, 90)  # previewed, not saved yet
    lines = window.annotations.path.read_text().splitlines()
    QTest.mouseRelease(tl, left, none, QPoint(x(70), y))
    assert len(window.annotations.path.read_text().splitlines()) == len(lines) + 1
    (event,) = window.annotations.events
    assert event.pts_end == window.index.pts_of(70)
    assert window.current == 69  # shows the last frame of the clip

    # Dragging In past Out stops one frame before it.
    QTest.mousePress(tl, left, none, QPoint(x(10), y))
    QTest.mouseRelease(tl, left, none, QPoint(x(85), y))
    (event,) = window.annotations.events
    assert (event.pts_start, event.pts_end) == (window.index.pts_of(69), window.index.pts_of(70))


def test_detections_overlay(app, videos, tmp_path):
    from openpitch.core.detect import DetectorSpec
    from openpitch.core.detect.run import detect_video
    from openpitch.core.schema.analysis import Crop, View
    from openpitch.studio.window import MainWindow

    src = tmp_path / "game.mp4"
    src.write_bytes(videos["regular"].read_bytes())
    view = View(crop=Crop(x=8, y=4, w=32, h=40))
    detect_video(src, detector=DetectorSpec(backend="detect_fake:whole"), stride=10, view=view)
    w = MainWindow(hwaccel=None)
    w.show()
    try:
        w.open(src)
        _until(app, lambda: w.overlay is not None and w.view.image is not None)
        assert "Analysis game.mp4.analysis.jsonl: 9 frames" in w.statusBar().currentMessage()
        w.seek(25)
        _until(app, lambda: w.shown == 25)
        (det,) = w.view.detections  # from frame 20, within the stride
        assert det.bbox == (8.0, 4.0, 40.0, 44.0)
        w.show_detections_action.trigger()
        assert w.view.detections == []
        w.show_detections_action.trigger()
        w.view.grab()  # paints the boxes
        assert w.view.detections
    finally:
        w.close()


def test_detect_from_studio(app, window):
    from openpitch.core.detect import DetectorSpec

    window.detect_reason = None  # the fake backend works everywhere
    window.detect_options = {"tiles": None, "detector": DetectorSpec(backend="detect_fake:whole")}
    job = window.detect()
    assert window.progress.isVisibleTo(window) and window.cancel_button.isVisibleTo(window)
    _until(app, lambda: window.job is None, timeout=120)
    assert job.outcome.kind == "done", job.outcome
    assert not window.progress.isVisibleTo(window)
    _until(app, lambda: window.overlay is not None)
    assert len(window.overlay.frames) == 90

    assert window.track_action.isEnabled()
    job = window.track()
    _until(app, lambda: window.job is None, timeout=120)
    assert job.outcome.kind == "done", job.outcome
    _until(app, lambda: window.overlay.analysis.header.params["stage"] == "track")
    assert not window.track_action.isEnabled()
    window.seek(10)
    _until(app, lambda: window.shown == 10)
    assert [d.track_id for d in window.view.detections] == [1]


def test_detection_capability_check():
    from openpitch.studio.window import detection_unavailable

    reason = detection_unavailable()
    assert reason is None or "not installed" in reason


def test_tracked_analysis_is_preferred(tmp_path):
    from openpitch.core.schema.analysis import AnalysisVideo, AnalysisWriter, Header
    from openpitch.studio.overlay import pick_analysis

    video = AnalysisVideo(
        content_hash="opfp1:00", width=8, height=8, time_base="1/30", frame_count=1
    )
    paths = []
    for name, stage in (("a.analysis.jsonl", "detect"), ("b.analysis.jsonl", "track")):
        AnalysisWriter.open(tmp_path / name, Header(video=video, params={"stage": stage})).close()
        paths.append(tmp_path / name)
    assert pick_analysis(paths) == tmp_path / "b.analysis.jsonl"
    assert pick_analysis(paths[:1]) == paths[0]


def test_opening_a_camera_proxy_opens_the_original(app, videos, tmp_path):
    from openpitch.studio.window import MainWindow

    original = tmp_path / "DJI_0001.MP4"
    original.write_bytes(videos["regular"].read_bytes())
    lrf = tmp_path / "DJI_0001.LRF"
    lrf.write_bytes(videos["regular"].read_bytes())
    w = MainWindow(hwaccel=None)
    w.show()
    try:
        w.open(lrf)
        _until(app, lambda: w.video is not None and w.annotations is not None)
        assert w.video.path == original
        assert w.video.proxy is not None and w.video.proxy.path == lrf
        assert w.annotations.path.name == "DJI_0001.MP4.annotations.jsonl"
    finally:
        w.close()


def test_read_only_folder_warns_and_exports_elsewhere(app, videos, tmp_path):
    from openpitch.studio.window import MainWindow

    folder = tmp_path / "card"
    folder.mkdir()
    src = folder / "game.mp4"
    src.write_bytes(videos["regular"].read_bytes())
    folder.chmod(0o555)
    if os.access(folder, os.W_OK):  # root
        folder.chmod(0o755)
        pytest.skip("cannot make a read-only folder")
    w = MainWindow(hwaccel=None)
    w.show()
    try:
        w.open(src)
        _until(app, lambda: w.video is not None and w.annotations is not None)
        assert w.annotations.path.parent != folder
        assert not w.saved_label.isHidden()
        assert str(w.annotations.path) in w.saved_label.toolTip()
        assert w._export_start_dir() != str(folder)
        w.export_dir = tmp_path
        assert w._export_start_dir() == str(tmp_path)
    finally:
        w.close()
        folder.chmod(0o755)


def test_writable_folder_shows_no_warning(app, window):
    assert window.saved_label.isHidden()
    assert window._export_start_dir() == str(window.video.path.parent)
