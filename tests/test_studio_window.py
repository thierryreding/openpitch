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
    (clip,) = out.glob("*.mp4")
    assert clip.name == "game_000001-000001.mp4"
    # The video's data for the range comes along (docs/decisions/0026): here the clip
    # itself, the one event.
    carried = clip.with_name(clip.name + ".annotations.jsonl")
    assert carried.exists()
    assert sum('"type":"event"' in line for line in carried.read_text().splitlines()) == 1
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


def test_transport_bar(app, window):
    from PySide6.QtWidgets import QToolButton

    bar = window.transport_bar
    buttons = [bar.itemAt(i).widget() for i in range(bar.count())]
    assert len(buttons) == 7 and all(isinstance(b, QToolButton) for b in buttons)
    tips = [b.defaultAction().toolTip() for b in buttons]
    assert tips[0].startswith("Start (") and tips[4].startswith("Next frame (")
    window.seek(10)
    buttons[4].click()  # next frame
    assert window.current == 11
    buttons[1].click()  # previous keyframe
    assert window.current == 0
    buttons[6].click()  # end
    assert window.current == window._frames() - 1
    assert buttons[3] is window.play_button
    window.play_button.click()
    assert window.playing and window.play_action.toolTip().startswith("Pause")
    window.play_button.click()
    assert not window.playing and window.play_action.toolTip().startswith("Play")


def test_timeline_pans_with_middle_and_right_drag(app, window):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    tl = window.timeline
    tl.resize(900, tl.height())
    tl.set_view(1.0, 1.0)  # zoomed in: one second of three
    none = Qt.KeyboardModifier.NoModifier
    current = window.current
    for button in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
        tl.set_view(1.0, 1.0)
        QTest.mousePress(tl, button, none, QPoint(600, 40))
        assert tl.cursor().shape() == Qt.CursorShape.ClosedHandCursor
        QTest.mouseMove(tl, QPoint(150, 40))  # half the width to the left: later
        QTest.mouseRelease(tl, button, none, QPoint(150, 40))
        assert abs(tl.view[0] - 1.5) < 1e-6 and abs(tl.span - 1.0) < 1e-6
        assert tl.cursor().shape() == Qt.CursorShape.ArrowCursor
    assert window.current == current  # panning never seeks


def test_mark_layers_expand_and_seek(app, window):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtTest import QTest

    from openpitch.core.schema.annotations import Event
    from openpitch.core.teams.marks import add_mark
    from openpitch.studio.timeline import LAYER_H, TOGGLE_W

    index = window.index
    window.annotations.put(Event(event_type="goal", pts=index.pts_of(60), title="1:0"))
    window.annotations.put(Event(event_type="corner", pts=index.pts_of(20)))
    add_mark(
        window.video.path,
        frame=45,
        pts=index.pts_of(45),
        bbox=(1, 1, 5, 9),
        team=0,
        annotations=window.annotations,
    )
    window._refresh_clips()
    tl = window.timeline
    tl.resize(900, tl.height())
    assert [la.name for la in tl.layers] == ["Team marks", "Corner", "Goal"]
    collapsed = tl.height()
    window.layers_action.trigger()
    assert tl.expanded and tl.height() == collapsed - 12 + 3 * LAYER_H
    image = tl.grab().toImage()  # paints the lanes and their names
    assert image.width() == 900

    def lane_y(i):
        return round(tl.whistle_top + i * LAYER_H + LAYER_H - 3)

    x = round(tl.x_of(tl.time_of(60)))
    assert "1:0" in tl.mark_at(QPointF(x, lane_y(2))).text
    assert tl.mark_at(QPointF(x, lane_y(1))) is None  # the corner lane: not there
    QTest.mouseClick(tl, Qt.MouseButton.LeftButton, pos=QPoint(x, lane_y(2)))
    assert window.current == 60
    # The triangle collapses them again, and the View action follows.
    QTest.mouseClick(tl, Qt.MouseButton.LeftButton, pos=QPoint(TOGGLE_W // 2, lane_y(0)))
    assert not tl.expanded and not window.layers_action.isChecked()
    assert tl.height() == collapsed


def test_clip_list_hidden_and_the_timeline_does_its_work(app, window, monkeypatch):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QInputDialog

    from openpitch.studio.recent import Recent
    from openpitch.studio.timeline import CLIP_LANE_H, RULER_H

    # Hidden by default; the toggle is remembered.
    assert not window.clip_list.isVisible() and not window.clip_list_action.isChecked()
    window.clip_list_action.trigger()
    assert window.clip_list.isVisible() and Recent().option("clip_list", False) is True
    window.clip_list_action.trigger()
    assert not window.clip_list.isVisible() and Recent().option("clip_list", True) is False

    window.seek(10)
    window.mark_in()
    window.seek(40)
    window.mark_out()  # [10, 41)
    window.cancel_mark()
    tl = window.timeline
    tl.resize(900, tl.height())
    (mark,) = tl.clips
    assert mark.label == "Clip 1" and "In 00:00.333" in mark.tip
    y = RULER_H + CLIP_LANE_H // 2
    x = round(tl.x_of(tl.time_of(25)))

    # Double-click renames.
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Nice pass", True))
    QTest.mouseDClick(tl, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(x, y))
    (event,) = window.annotations.events
    assert event.title == "Nice pass" and tl.clips[0].label == "Nice pass"

    # A right click without dragging asks for the clip's menu; a right drag pans.
    asked = []
    tl.clipMenuRequested.disconnect()
    tl.clipMenuRequested.connect(lambda clip, pos: asked.append(clip))
    right, none = Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier
    QTest.mousePress(tl, right, none, QPoint(x, y))
    QTest.mouseRelease(tl, right, none, QPoint(x + 1, y))
    assert asked == [event.id]
    tl.set_view(0.5, 1.0)
    QTest.mousePress(tl, right, none, QPoint(x, y))
    QTest.mouseMove(tl, QPoint(x - 300, y))
    QTest.mouseRelease(tl, right, none, QPoint(x - 300, y))
    assert asked == [event.id] and tl.view[0] > 0.5

    # The menu does what the list did: playing time, rename, delete.
    window.selected = None
    menu = window.clip_menu(event.id)
    assert window.selected == event.id
    texts = [a.text() for a in menu.actions() if a.text()]
    assert texts == [
        "Rename…",
        "Go to In",
        "Go to Out",
        "Make it playing time",
        "Export…",
        "Delete",
    ]
    menu.actions()[1].trigger()
    assert window.current == 10
    next(a for a in menu.actions() if a.text() == "Make it playing time").trigger()
    assert window.annotations.events[0].event_type == "period"
    assert window.timeline.clips[0].label == "Nice pass"
    assert tl.mark_at(QPointF(x, y)) is None  # the clip lane holds no marks
    # Every clip action is in the Clips menu.
    clips_menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "&Clips")
    names = {a.text() for a in clips_menu.actions()}
    assert {"&Rename clip…", "&Export clips…", "&Delete clip", "&Playing time"} <= names
    from PySide6.QtWidgets import QMessageBox

    yes = QMessageBox.StandardButton.Yes
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: yes)  # playing time: asks
    next(a for a in window.clip_menu(event.id).actions() if a.text() == "Delete").trigger()
    assert window.annotations.events == []


def test_ctrl_click_selects_several_clips_on_the_timeline(app, window):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from openpitch.studio.timeline import CLIP_LANE_H, RULER_H

    for a, b in ((5, 20), (40, 60)):
        window.seek(a)
        window.mark_in()
        window.seek(b)
        window.mark_out()
    window.cancel_mark()
    tl = window.timeline
    tl.resize(900, tl.height())
    first, second = (m.id for m in tl.clips)
    y = RULER_H + CLIP_LANE_H // 2
    at = {i: QPoint(round(tl.x_of(tl.time_of(f))), y) for i, f in ((first, 12), (second, 50))}
    ctrl, none = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.NoModifier
    left = Qt.MouseButton.LeftButton

    QTest.mouseClick(tl, left, none, at[first])
    QTest.mouseClick(tl, left, ctrl, at[second])
    assert tl.selection == {first, second}
    assert set(window.clip_list.selected_ids()) == {first, second}
    window.toggle_period()  # acts on both, and both stay selected
    assert all(e.event_type == "period" for e in window.annotations.events)
    assert tl.selection == {first, second}
    QTest.mouseClick(tl, left, ctrl, at[first])  # Ctrl+click again: out
    assert tl.selection == {second} and window.selected == second
    QTest.mouseClick(tl, left, none, at[first])  # a plain click: this one alone
    assert tl.selection == {first}
    assert window.clip_list.selected_ids() == [first]


def test_ruler_scrubs_over_clips(app, window):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from openpitch.studio.timeline import RULER_H

    window.seek(10)
    window.mark_in()
    window.seek(40)
    window.mark_out()  # [10, 41), selected
    window.cancel_mark()  # deselects
    tl = window.timeline
    tl.resize(900, tl.height())
    x = round(tl.x_of(tl.time_of(25)))
    left, none = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    QTest.mousePress(tl, left, none, QPoint(x, RULER_H // 2))
    QTest.mouseMove(tl, QPoint(round(tl.x_of(tl.time_of(30))), RULER_H // 2))
    QTest.mouseRelease(tl, left, none, QPoint(round(tl.x_of(tl.time_of(30))), RULER_H // 2))
    assert window.current == 30 and window.selected is None  # seeks, selects nothing
    image = tl.grab().toImage()
    px = round(tl.x_of(tl.time_of(30)))
    assert image.pixelColor(px, RULER_H // 2).name() != image.pixelColor(2, 2).name()  # box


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


def test_detect_from_studio_then_tracks(app, window):
    from openpitch.core.detect import DetectorSpec

    window.detect_reason = None  # the fake backend works everywhere
    window.detect_options = {"detector": DetectorSpec(backend="detect_fake:whole")}
    assert window.detection_settings()["tiles"] is None
    job = window.detect()
    assert window.progress.isVisibleTo(window) and window.cancel_button.isVisibleTo(window)
    _until(app, lambda: job.finished, timeout=120)
    assert job.outcome.kind == "done", job.outcome
    # Tracking follows on its own, and its result is shown.
    _until(
        app,
        lambda: (
            window.job is None
            and window.overlay is not None
            and window.overlay.analysis.header.params["stage"] == "track"
        ),
        timeout=120,
    )
    assert not window.progress.isVisibleTo(window)
    assert len(window.overlay.frames) == 90
    assert "ball" in window.overlay.analysis.header.params
    assert window.track_action.isEnabled()  # again from its detection run (pitch area)
    window.seek(10)
    _until(app, lambda: window.shown == 10)
    assert [d.track_id for d in window.view.detections] == [1]

    # Tiles, every 2nd frame: another file, the whole-frame run stays.
    window.tiles_action.trigger()
    window.stride2_action.trigger()
    settings = window.detection_settings()
    assert settings["tiles"] is not None and settings["stride"] == 2
    job = window.detect()
    _until(app, lambda: job.finished, timeout=120)
    assert job.outcome.kind == "done", job.outcome
    assert job.outcome.value.output.endswith(".tiles-s2.analysis.jsonl")
    _until(app, lambda: window.job is None, timeout=120)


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


def test_detections_among_headers(tmp_path):
    from openpitch.core.schema.analysis import AnalysisVideo, AnalysisWriter, Header
    from openpitch.studio.overlay import detections_among

    video = AnalysisVideo(
        content_hash="opfp1:00", width=8, height=8, time_base="1/30", frame_count=1
    )

    def write(name, params):
        AnalysisWriter.open(tmp_path / name, Header(video=video, params=params)).close()
        return tmp_path / name

    tracks = write(
        "t.analysis.jsonl", {"stage": "track", "detections": {"file": "d.analysis.jsonl"}}
    )
    assert detections_among([tracks]) is None  # its detection run is gone
    other = write("o.analysis.jsonl", {"stage": "detect"})
    assert detections_among([tracks, other]) == other
    detections = write("d.analysis.jsonl", {"stage": "detect"})
    assert detections_among([other, tracks, detections]) == detections  # the tracked one's


def test_track_players_says_why_it_waits(app, window):
    # Nothing next to the video: detect first.
    _until(app, lambda: window._found_detections is not None)
    assert not window.track_action.isEnabled()
    assert "Detect players first" in window.track_action.toolTip()
    # A large analysis loading: shown in the status bar, and tracking need not wait for
    # it once the headers named the detection run.
    path = window.video.path.with_name("game.mp4.analysis.jsonl")
    window._analysis_loading(path)
    assert window.waits.isVisibleTo(window)
    assert "game.mp4.analysis.jsonl" in window.waits.text()
    assert "to load" in window.track_action.toolTip()
    window._analyses_found(window.video.index.content_hash, path)
    assert window.track_action.isEnabled()
    assert window._detections_file() == path
    window._analyses_found("opfp1:another", None)  # a late answer about another video
    assert window._detections_file() == path
    window._set_loading_analysis(None)
    assert not window.waits.isVisibleTo(window)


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


def _click_source(app, window, x, y):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    window.view.grab()  # lays out the picture, so source <-> widget mapping is known
    QTest.mouseClick(
        window.view, Qt.MouseButton.LeftButton, pos=window.view.to_widget(x, y).toPoint()
    )
    app.processEvents()


def test_draw_pitch_area(app, window):
    from openpitch.core.schema.annotations import Annotations

    assert window.area_action.isEnabled() and not window.clear_area_action.isEnabled()
    window.area_action.trigger()
    assert window.drawing_area and not window.finish_area_action.isEnabled()
    for x, y in [(4, 4), (60, 4), (30, 30), (60, 44)]:
        _click_source(app, window, x, y)
    assert len(window.view.area_draft) == 4
    window.delete_clips()  # Backspace: removes the last point, never a clip
    assert len(window.view.area_draft) == 3
    _click_source(app, window, 4, 44)
    assert window.finish_area_action.isEnabled()
    _click_source(app, window, 4, 4)  # on the first point: finishes
    assert not window.drawing_area
    area = window.view.area
    assert len(area) == 4 and abs(area[0][0] - 4) < 1.5 and abs(area[3][1] - 44) < 1.5
    saved = Annotations.load(window.annotations.path).view()
    assert saved.area == area
    window.view.grab()  # paints the area

    # Esc while drawing cancels and keeps the saved area.
    window.area_action.trigger()
    _click_source(app, window, 10, 10)
    window.cancel_mark()
    assert not window.drawing_area and window.view.area == area

    # Reopening restores it; clearing removes it.
    window._reopen()
    _until(app, lambda: window.video is not None and window.annotations is not None)
    assert window.view.area == area
    window.clear_area_action.trigger()
    assert window.view.area is None
    assert Annotations.load(window.annotations.path).view().area is None


def test_people_off_the_pitch_are_hidden_and_not_tracked(app, window):
    from openpitch.core.schema.analysis import (
        Analysis,
        AnalysisVideo,
        AnalysisWriter,
        Detection,
        Frame,
        Header,
        default_analysis_path,
    )

    index = window.video.index
    video = AnalysisVideo(
        content_hash=index.content_hash, width=64, height=48, time_base="1/30", frame_count=90
    )
    path = default_analysis_path(window.video.path, index.content_hash)
    with AnalysisWriter.open(path, Header(video=video, params={"stage": "detect"})) as w:
        for f in range(90):
            dets = [
                Detection(cls="person", conf=0.9, bbox=(10, 10, 16, 30)),  # on the pitch
                Detection(cls="person", conf=0.9, bbox=(50, 30, 56, 46)),  # beside it
                Detection(cls="ball", conf=0.5, bbox=(52, 40, 54, 42)),  # balls stay
            ]
            w.write(Frame(frame=f, pts=index.pts_of(f), detections=dets))
    window.loader.load(path)
    _until(app, lambda: window.overlay is not None)
    window._save_area([(0, 0), (40, 0), (40, 34), (0, 34)])
    window.seek(5)
    _until(app, lambda: window.shown == 5)
    assert [d.cls for d in window.view.detections] == ["person", "ball"]
    window.show_off_pitch_action.trigger()
    assert window.view.off_pitch == [False, True, False]
    window.view.grab()  # paints them faint
    window.show_off_pitch_action.trigger()

    job = window.track()
    _until(app, lambda: window.job is None, timeout=120)
    assert job.outcome.kind == "done", job.outcome
    tracked = Analysis.load(job.outcome.value.output)
    assert tracked.header.params["area"] == [[0, 0], [40, 0], [40, 34], [0, 34]]
    assert [d.track_id for d in tracked.frames[5].detections] == [1, None, None]

    # The tracked file is shown next; its ball candidate never moves, so it is not
    # chosen and no longer drawn.
    _until(app, lambda: window.overlay.analysis.header.params.get("stage") == "track")
    window.seek(6)
    _until(app, lambda: window.shown == 6)
    assert [d.cls for d in window.view.detections] == ["person"]


def test_label_the_ball(app, window):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from openpitch.core.schema.analysis import (
        AnalysisVideo,
        AnalysisWriter,
        Detection,
        Frame,
        Header,
        default_analysis_path,
    )
    from openpitch.core.schema.labels import Labels

    index = window.video.index
    video = AnalysisVideo(
        content_hash=index.content_hash, width=64, height=48, time_base="1/30", frame_count=90
    )
    path = default_analysis_path(window.video.path, index.content_hash)
    header = Header(video=video, params={"stage": "track", "ball": {}})
    with AnalysisWriter.open(path, header) as w:
        for f in range(90):
            ball = Detection(cls="ball", conf=0.1, bbox=(30, 20, 34, 24), track_id=1)
            w.write(Frame(frame=f, pts=index.pts_of(f), detections=[ball]))
    window.loader.load(path)
    _until(app, lambda: window.overlay is not None)

    window.label_action.trigger()
    assert window.labeler is not None and window.view.labeling
    assert not window.area_action.isEnabled()
    step = window.labeler.step
    _until(app, lambda: window.shown == 0)
    window.view.grab()
    pos = window.view.to_widget(33, 21).toPoint()  # near the candidate: snaps to it
    QTest.mouseClick(window.view, Qt.MouseButton.LeftButton, pos=pos)
    app.processEvents()
    assert window.current == step
    QTest.keyClick(window, Qt.Key.Key_N)  # no ball in this frame
    assert window.current == 2 * step
    QTest.keyClick(window, Qt.Key.Key_Return)  # accept the chosen ball
    assert window.current == 3 * step

    labels = Labels.load(window.labeler.labels.path)
    assert labels.done_frames("ball") == [0, step, 2 * step]
    assert [b.bbox for b in labels.at(0, "ball")] == [(30, 20, 34, 24)]
    assert labels.at(step, "ball") == []

    window.seek(0)
    _until(app, lambda: window.shown == 0)
    assert window.view.ball_label == (30, 20, 34, 24)
    window.view.grab()  # paints the label
    window.delete_clips()  # Backspace while labeling: clears the frame, never a clip
    assert window.view.ball_label is None and "not labeled" in window.view.label_caption
    window.cancel_mark()  # Esc ends labeling
    assert window.labeler is None and not window.view.labeling
    assert Labels.load(labels.path).done_frames("ball") == [step, 2 * step]


def test_labeling_moves_on_to_analyzed_frames(app, window):
    from openpitch.core.schema.analysis import (
        AnalysisVideo,
        AnalysisWriter,
        Detection,
        Frame,
        Header,
        default_analysis_path,
    )

    index = window.video.index
    video = AnalysisVideo(
        content_hash=index.content_hash, width=64, height=48, time_base="1/30", frame_count=90
    )
    path = default_analysis_path(window.video.path, index.content_hash)
    detect = {"stage": "detect", "stride": 2}
    header = Header(video=video, params={"stage": "track", "detections": {"params": detect}})
    with AnalysisWriter.open(path, header) as w:
        for f in range(0, 90, 2):
            ball = Detection(cls="ball", conf=0.1, bbox=(30, 20, 34, 24), track_id=1)
            w.write(Frame(frame=f, pts=index.pts_of(f), detections=[ball]))
    window.loader.load(path)
    _until(app, lambda: window.overlay is not None)

    window.label_action.trigger()
    step = window.labeler.step
    assert step % 2 == 1  # half a second at 30 fps: would land on skipped frames
    window.label_no_ball()
    assert window.current == step + 1
    window.label_no_ball()
    assert window.current == 2 * step + 2
    window.seek(1)
    _until(app, lambda: window.shown == 1)
    window._update_label_view()
    assert "not analyzed" in window.view.label_caption
    window.seek(2)
    _until(app, lambda: window.shown == 2)
    window._update_label_view()
    assert "not analyzed" not in window.view.label_caption
    window.cancel_mark()


def _tracked_with_ball(window, every=1, filled=()):
    from openpitch.core.schema.analysis import (
        AnalysisVideo,
        AnalysisWriter,
        Detection,
        Frame,
        Header,
        default_analysis_path,
    )

    index = window.video.index
    video = AnalysisVideo(
        content_hash=index.content_hash, width=64, height=48, time_base="1/30", frame_count=90
    )
    path = default_analysis_path(window.video.path, index.content_hash)
    with AnalysisWriter.open(path, Header(video=video, params={"stage": "track", "ball": {}})) as w:
        for f in range(0, 90, every):
            ball = Detection(
                cls="ball", conf=0.1, bbox=(30, 20, 34, 24), track_id=1, interpolated=f in filled
            )
            w.write(Frame(frame=f, pts=index.pts_of(f), detections=[ball]))
    return path


def test_review_pick_and_crop(app, window, tmp_path):
    import numpy as np

    from openpitch.core.schema.analysis import Analysis
    from openpitch.core.schema.labels import Label, open_for_video
    from openpitch.studio.review import MIN_CROP, crop, pick

    analysis = Analysis.load(_tracked_with_ball(window))
    labels = open_for_video(window.video.path, window.video.index)
    labels.set_ball(0, 0, (1, 1, 5, 5))
    labels.put(Label(frame=1, pts=1, cls="ball", bbox=(1, 1, 5, 5), verdict="not"))
    items = pick(analysis, labels, window.video.index, 10)
    frames = [it.frame for it in items]
    assert len(frames) == 10 and frames[0] == 2 and frames[-1] == 89  # spread, 0 and 1 skipped
    # Keyframes first (every 30 frames here; 0 is labeled): they decode on their own.
    assert [it.frame for it in pick(analysis, labels, window.video.index, 2)] == [30, 60]

    # Filled-in balls are reviewed too: the verdict is on their position.
    analysis_path = _tracked_with_ball(window)
    analysis_path.unlink()
    filled = Analysis.load(_tracked_with_ball(window, filled={2, 3}))
    assert {it.frame for it in pick(filled, labels, window.video.index, 100)} >= {2, 3}

    image = np.zeros((300, 400, 3), np.uint8)
    part, box = crop(image, (390, 5, 398, 13))  # at the corner: shifted inside
    assert part.shape == (MIN_CROP, MIN_CROP, 3)
    assert box == (390 - (400 - MIN_CROP), 5, 398 - (400 - MIN_CROP), 13)


def test_review_dialog_labels_right_and_wrong(app, window):
    from openpitch.core.schema.analysis import Analysis
    from openpitch.core.schema.labels import Labels, open_for_video
    from openpitch.studio.review import PAGE, BallReview

    path = _tracked_with_ball(window, every=2)  # 45 frames: a full page and 5 more
    window.loader.load(path)
    _until(app, lambda: window.overlay is not None)
    assert window.review_action.isEnabled()
    labels = open_for_video(window.video.path, window.video.index)
    dialog = BallReview(
        window.video.path, window.video.index, Analysis.load(path), labels, None, window
    )
    try:
        assert len(dialog.items) == PAGE
        _until(app, lambda: all(it.image is not None for it in dialog.items), timeout=60)
        dialog.grab()  # paints the crops
        dialog.tiles[3].mousePressEvent(None)  # a click: the ball
        assert dialog.items[3].verdict == "ball"
        dialog._toggle(3, "not")  # changed its mind: not a ball
        wrong = dialog.items[3].frame
        dialog.grab()  # paints the cross
        unsure = dialog.items[7].frame  # left unmarked
        dialog._toggle(9)
        dialog._toggle(9)  # the same click again takes it back
        assert dialog.items[9].verdict is None
        dialog._toggle(7)
        dialog._toggle(7)  # unmarked again
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        QTest.mouseClick(
            dialog.tiles[5], Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier
        )
        assert dialog.items[5].verdict == "spare"
        spare = dialog.items[5].frame
        dialog.items[7].image = None  # not decoded yet: the rest skips it
        dialog.mark_rest()  # every other unmarked crop: the ball
        assert dialog.items[7].verdict is None and dialog.items[3].verdict == "not"
        dialog.items[7].image = dialog.items[8].image
        dialog.grab()
        dialog.save()
        assert (dialog.saved_right, dialog.saved_wrong, dialog.saved_spare) == (PAGE - 3, 1, 1)
        assert dialog.skipped == {unsure}
        shown = [it.frame for it in dialog.items]
        assert len(dialog.items) == 5 and wrong not in shown and unsure not in shown
        assert spare not in shown
        again = Labels.load(labels.path)
        assert len(again.done_frames("ball")) == PAGE - 3
        # A spare is a ball, not the one in play: labeled, the frame not done.
        assert len(again.at(spare, "spare_ball")) == 1 and not again.is_done(spare, "ball")
        assert [label.verdict for label in again.at(wrong, "ball")] == ["not"]
        assert again.at(unsure, "ball") == [] and not again.is_done(unsure, "ball")
    finally:
        dialog.done(0)


def test_playing_time(app, window, tmp_path):
    from openpitch.core.schema.analysis import Analysis
    from openpitch.core.schema.annotations import PERIOD, Annotations

    window.seek(10)
    window.mark_in()
    window.seek(60)
    window.mark_out()  # a clip [10, 60)
    window.seek(70)
    window.mark_in()
    window.seek(80)
    window.mark_out()  # another clip, stays a clip
    first = window.clip_list.topLevelItem(0)
    window.clip_list.clearSelection()
    first.setSelected(True)
    window.period_action.trigger()  # P
    saved = Annotations.load(window.annotations.path)
    assert [e.event_type for e in sorted(saved.events, key=lambda e: e.pts_start)] == [
        PERIOD,
        "clip",
    ]
    index = window.video.index
    assert window.periods() == [(index.pts_of(10), index.pts_of(61))]  # Out includes 60
    item = window.clip_list.topLevelItem(0)
    assert item.text(0) == "Playing time 1" and item.font(0).italic()
    assert item.text(4) == "playing time"
    assert window.clip_list.topLevelItem(1).text(0) == "Clip 1"
    assert [m.period for m in window.timeline.clips] == [True, False]
    window.timeline.grab()  # shades outside the playing time

    # Export without a selection: clips only.
    window.clip_list.clearSelection()
    out = tmp_path / "clips"
    out.mkdir()
    from openpitch.studio import window as window_module

    assert [e.event_type for e in window_module._exportable(window.annotations)] == ["clip"]

    # Tracking from Studio passes the playing time.
    path = _tracked_with_ball(window)  # a tracked file stands in for a detection run
    from openpitch.core.schema.analysis import (
        AnalysisWriter,
        Detection,
        Frame,
        default_analysis_path,
    )

    det = default_analysis_path(window.video.path, index.content_hash).with_name("d.analysis.jsonl")
    header = Analysis.load(path).header.model_copy(update={"params": {"stage": "detect"}})
    with AnalysisWriter.open(det, header) as w:
        for f in range(90):
            box = Detection(cls="person", conf=0.9, bbox=(10, 10, 16, 30))
            w.write(Frame(frame=f, pts=index.pts_of(f), detections=[box]))
    job = window.track(det)
    _until(app, lambda: window.job is None, timeout=120)
    assert job.outcome.kind == "done", job.outcome
    tracked = Analysis.load(job.outcome.value.output)
    assert tracked.header.params["periods"] == [[index.pts_of(10), index.pts_of(61)]]
    assert not any(d.track_id for d in tracked.frames[5].detections)
    assert any(d.track_id for d in tracked.frames[20].detections)

    # And back to a clip.
    window.clip_list.clearSelection()
    window.clip_list.topLevelItem(0).setSelected(True)
    window.period_action.trigger()
    assert window.periods() == []


def test_review_picks_only_the_playing_time(app, window):
    from openpitch.core.schema.analysis import Analysis
    from openpitch.core.schema.labels import open_for_video
    from openpitch.studio.review import pick

    analysis = Analysis.load(_tracked_with_ball(window))
    labels = open_for_video(window.video.path, window.video.index)
    p = window.video.index.pts_of
    items = pick(analysis, labels, window.video.index, 100, [(p(20), p(30))])
    assert [it.frame for it in items] == list(range(20, 30))


def _mouse(view, kind, x, y, button=None):
    """Send a mouse event at source pixel (x, y) to the view."""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QMouseEvent

    button = button or Qt.MouseButton.LeftButton
    pos = view.to_widget(x, y)
    types = {
        "press": QEvent.Type.MouseButtonPress,
        "move": QEvent.Type.MouseMove,
        "release": QEvent.Type.MouseButtonRelease,
        "double": QEvent.Type.MouseButtonDblClick,
    }
    held = Qt.MouseButton.NoButton if kind == "release" else button
    event = QMouseEvent(types[kind], pos, pos, button, held, Qt.KeyboardModifier.NoModifier)
    if kind == "move":
        view.mouseMoveEvent(event)
    elif kind == "press":
        view.mousePressEvent(event)
    elif kind == "release":
        view.mouseReleaseEvent(event)
    else:
        view.mouseDoubleClickEvent(event)


def test_edit_pitch_area_points(app, window):
    from PySide6.QtCore import Qt

    from openpitch.core.schema.annotations import Annotations

    assert not window.edit_area_action.isEnabled()  # no area yet
    window._save_area([(4, 4), (60, 4), (60, 44), (4, 44)])
    assert window.edit_area_action.isEnabled()
    window.edit_area_action.trigger()
    assert window.view.editing_area and not window.area_action.isEnabled()
    window.view.grab()  # lays out the picture

    # Drag the first point.
    _mouse(window.view, "move", 4, 4)
    assert window.view.hover_point == 0
    _mouse(window.view, "press", 4, 4)
    _mouse(window.view, "move", 10, 9)
    window.view.grab()  # paints the drag
    _mouse(window.view, "release", 10, 9)
    area = window.view.area
    assert abs(area[0][0] - 10) < 0.5 and abs(area[0][1] - 9) < 0.5 and len(area) == 4

    # Double-click on the right edge inserts a point after (60, 4).
    _mouse(window.view, "double", 60, 24)
    assert len(window.view.area) == 5 and abs(window.view.area[2][1] - 24) < 0.5

    # Right-click deletes it; Delete over a point deletes too, but never below 3 points.
    _mouse(window.view, "press", 60, 24, Qt.MouseButton.RightButton)
    assert len(window.view.area) == 4
    _mouse(window.view, "move", 4, 44)
    window.delete_clips()  # Delete while editing: the point under the pointer
    assert len(window.view.area) == 3
    _mouse(window.view, "move", 60, 44)
    window.delete_clips()
    assert len(window.view.area) == 3
    assert len(Annotations.load(window.annotations.path).view().area) == 3

    window.cancel_mark()  # Esc ends editing
    assert not window.view.editing_area and window.area_action.isEnabled()


def test_area_point_dragged_off_the_picture_stays_on_its_edge(app, window):
    window._save_area([(4, 4), (60, 4), (60, 44), (4, 44)])
    window.edit_area_action.trigger()
    window.view.grab()
    w, h = window.view.source_size
    _mouse(window.view, "move", 4, 4)
    _mouse(window.view, "press", 4, 4)
    _mouse(window.view, "move", -40, h + 100)  # past the left and bottom edges
    window.view.grab()
    _mouse(window.view, "release", -40, h + 100)
    x, y = window.view.area[0]
    assert (x, y) == (0, h)  # the picture's edges, in continuous pixels
    # Past the right edge too, on the first and last pixel row.
    _mouse(window.view, "move", 60, 4)
    _mouse(window.view, "press", 60, 4)
    _mouse(window.view, "release", w + 50, -20)
    x, y = window.view.area[1]
    assert (x, y) == (w, 0)
    assert len(window.view.area) == 4


def test_dragging_past_the_edge_pans_the_zoomed_picture(app, window):
    import time

    window._save_area([(10, 10), (40, 10), (40, 30), (10, 30)])
    window.edit_area_action.trigger()
    view = window.view
    view.grab()
    view.zoom_by(3, view.to_widget(12, 12))
    view.grab()
    center = view.zoom.center
    visible = view._drag_view()
    _mouse(view, "move", 40, 30)
    _mouse(view, "press", 40, 30)
    # Hold the pointer far past the right edge of the view.
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    beyond = QPointF(visible.right() + 120, visible.center().y())
    event = QMouseEvent(QEvent.Type.MouseMove, beyond, beyond, Qt.MouseButton.LeftButton,
                        Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)  # fmt: skip
    view.mouseMoveEvent(event)
    deadline = time.monotonic() + 5
    while view.zoom.center[0] <= center[0] + 5 and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert view.zoom.center[0] > center[0] + 5  # panned to the right
    assert view.drag.pos.x() == visible.right()  # the point rides on the edge
    # Panning stops at the picture's border; the point ends on it.
    deadline = time.monotonic() + 10
    w = view.source_size[0]
    while view.to_source(view.drag.pos)[0] < w - 0.01 and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    release = QMouseEvent(QEvent.Type.MouseButtonRelease, beyond, beyond,
                          Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton,
                          Qt.KeyboardModifier.NoModifier)  # fmt: skip
    view.mouseReleaseEvent(release)
    assert view.area[2][0] == pytest.approx(w, abs=0.05)
    assert not view.drag.active and not view.drag._timer.isActive()


def test_edge_speed_has_a_dead_zone_and_a_cap():
    from openpitch.studio.drag import DEAD_ZONE, MAX_SPEED, edge_speed

    rect = (0.0, 0.0, 100.0, 50.0)
    assert edge_speed(50, 25, rect) == (0.0, 0.0)
    assert edge_speed(100 + DEAD_ZONE - 1, 25, rect) == (0.0, 0.0)  # a small overshoot
    slow, _ = edge_speed(100 + DEAD_ZONE + 2, 25, rect)
    fast, _ = edge_speed(100 + DEAD_ZONE + 60, 25, rect)
    assert 0 < slow < fast
    assert edge_speed(-1000, -1000, rect) == (-MAX_SPEED, -MAX_SPEED)


def test_edit_pitch_area_on_a_moving_camera(app, window):
    import numpy as np

    shift = np.array([[1.0, 0, 5], [0, 1.0, 3], [0, 0, 1]])  # frame -> reference

    class Moved:
        def at(self, frame):
            return shift

    window._save_area([(10, 10), (50, 10), (50, 40), (10, 40)])  # reference picture
    window.motion = Moved()
    window._update_overlay()
    window.edit_area_action.trigger()
    window.view.grab()
    assert window.view.frame_area()[0] == (5, 7)  # where it is in this frame
    _mouse(window.view, "press", 5, 7)
    _mouse(window.view, "release", 8, 9)  # moved by (3, 2) in the frame
    stored = window.view.area[0]
    assert abs(stored[0] - 13) < 0.5 and abs(stored[1] - 12) < 0.5  # same move, reference
    window.cancel_mark()


def test_suggestions_confirm_adjust_reject(app, window):
    from openpitch.core.schema.annotations import PERIOD, Annotations, Event, Generator

    index = window.video.index

    def suggestion(a, b):
        return Event(
            id=f"auto-{a}",
            event_type=PERIOD,
            pts_start=index.pts_of(a),
            pts_end=index.pts_of(b),
            source="auto",
            status="suggested",
            generator=Generator(stage="whistles"),
            confidence=0.6,
        )

    window.annotations.seed([suggestion(5, 20), suggestion(30, 40), suggestion(50, 60)], "whistles")
    window._refresh_clips()
    assert [m.suggested for m in window.timeline.clips] == [True, True, True]
    assert window.clip_list.topLevelItem(0).text(4).startswith("suggested (0.6)")
    window.timeline.grab()  # draws suggestions hatched

    def select(row):
        window.clip_list.clearSelection()
        window.clip_list.topLevelItem(row).setSelected(True)

    select(0)
    window.confirm_action.trigger()  # C
    select(1)
    window.seek(42)
    window.move_out()  # adjusting confirms it
    select(2)
    window.delete_clips()  # rejects it
    saved = Annotations.load(window.annotations.path)
    assert [(e.id, e.status) for e in saved.events] == [
        ("auto-5", "confirmed"),
        ("auto-30", "confirmed"),
    ]
    assert set(saved.rejected) == {"auto-50"}
    assert [m.suggested for m in window.timeline.clips] == [False, False]


def test_suggest_playing_time_from_whistles(app, tmp_path, monkeypatch):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from audiogen import video_with_audio
    from openpitch.core.events.whistles import RefereeSpec
    from openpitch.studio import whistles as dialog_module
    from openpitch.studio.window import MainWindow
    from test_whistles import match_audio, pink

    folder = tmp_path / "match"
    folder.mkdir()
    game = video_with_audio(folder / "game.mp4", match_audio(), "2026-01-01T10:00:00.000000Z")
    video_with_audio(folder / "warmup.mp4", pink(3.0), "2026-01-01T09:40:00.000000Z")
    video_with_audio(folder / "other.mp4", pink(3.0), "2026-01-03T10:00:00.000000Z")

    w = MainWindow(hwaccel=None)
    w.whistle_options = {"referee_spec": RefereeSpec(min_half=5.0, min_break=1.0)}
    w.show()
    w.open(game)
    _until(app, lambda: w.video is not None and w.view.image is not None)
    assert w.timeline.whistles == [] and w.whistles_action.isEnabled()

    shown = {}

    def exec_(dialog):
        shown["files"] = [(f.path.rsplit("/", 1)[-1], f.same_day) for f in dialog.files]
        shown["checked"] = [p.name for p in dialog.checked_paths()]
        return 1

    monkeypatch.setattr(dialog_module.MatchFilesDialog, "exec", exec_)
    w.whistles_dialog()
    assert shown["files"] == [("warmup.mp4", True), ("game.mp4", True), ("other.mp4", False)]
    assert shown["checked"] == ["warmup.mp4", "game.mp4"]
    assert w.job is not None
    _until(app, lambda: w.job is None, timeout=60)

    # The suggestion is in the clip list and hatched on the timeline, without reopening.
    assert [(m.period, m.suggested) for m in w.timeline.clips] == [(True, True)]
    assert "suggested" in w.clip_list.topLevelItem(0).text(4)
    (event,) = w.annotations.events
    assert abs(event.pts_start * w.video.index.time_base - 2.0) < 0.15
    message = w.statusBar().currentMessage()
    assert "referee whistle 3" in message and "1 half of playing time" in message
    assert (folder / "game.mp4.whistles.jsonl").exists()
    assert (folder / "warmup.mp4.whistles.jsonl").exists()

    # Whistle ticks: the referee's, the end of the half taller.
    referee = [m for m in w.timeline.whistles if m.referee]
    assert len(referee) == 5 and [m.tall for m in referee] == [False] * 4 + [True]
    image = w.timeline.grab().toImage()
    x = round(w.timeline.x_of(referee[-1].t + 0.5))
    y = round(w.timeline.whistle_top + 10)
    assert image.pixelColor(x, y).name() == "#e8730c"

    # Next / previous whistle.
    w.seek(0)
    _until(app, lambda: w.shown == 0)
    w.jump_whistle(1)
    assert w.current == w.timeline.frame_at_time(referee[0].t)
    w.jump_whistle(1)
    assert w.current == w.timeline.frame_at_time(referee[1].t)
    w.jump_whistle(-1)
    assert w.current == w.timeline.frame_at_time(referee[0].t)

    # Hover and click on a tick.
    tick = QPoint(x, y)
    assert w.timeline.whistle_at(tick.toPointF()) == referee[-1]
    assert "referee whistle" in referee[-1].describe()
    QTest.mouseClick(w.timeline, Qt.MouseButton.LeftButton, pos=tick)
    assert w.current == w.timeline.frame_at_time(referee[-1].t)

    # Seeded through the window's annotations: the file agrees, and C confirms.
    w.confirm_action.trigger()
    from openpitch.core.schema.annotations import Annotations

    assert [e.status for e in Annotations.load(w.annotations.path).events] == ["confirmed"]
    w.close()


def test_recent_videos_and_the_open_dialogs_folder(app, window, tmp_path):
    from openpitch.studio.recent import MAX_RECENT, Recent

    opened = str((tmp_path / "game.mp4").resolve())
    assert window.recent.files[0] == opened
    again = Recent()  # what the next Studio run reads
    assert again.files == [opened] and again.start_dir() == str(tmp_path.resolve())
    window._fill_recent()
    names = [a.text() for a in window.recent_menu.actions() if a.text()]
    assert names[0].startswith("&1 game.mp4") and window.recent_menu.actions()[0].isEnabled()

    for i in range(MAX_RECENT + 2):
        again.add(tmp_path / f"v{i}.mp4")
    assert len(again.files) == MAX_RECENT and again.files[0].endswith(f"v{MAX_RECENT + 1}.mp4")
    again.add(tmp_path / "v3.mp4")  # opened again: moves to the front, once
    assert again.files[0].endswith("v3.mp4") and len(set(again.files)) == len(again.files)
    window.recent = Recent()
    window._fill_recent()
    first = window.recent_menu.actions()[0]
    assert "v3.mp4" in first.text() and not first.isEnabled()  # no such file
    window.recent.clear()
    assert Recent().files == []
    again.path.write_text("{not json")
    assert Recent().files == []  # a damaged history is an empty one


def _wheel(view, pos, notches=1):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent

    event = QWheelEvent(
        QPointF(pos),
        QPointF(pos),
        QPoint(0, 0),
        QPoint(0, 120 * notches),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    view.wheelEvent(event)


def test_zoom_and_pan_the_picture(app, window):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest

    view = window.view
    view.grab()
    pos = view.to_widget(20, 15)
    _wheel(view, pos, 3)  # zooms about the pointer
    assert view.zoom.zoomed
    x, y = view.to_source(pos)
    assert abs(x - 20) < 1e-6 and abs(y - 15) < 1e-6
    # The keys: Ctrl+= in, Ctrl+- out, Ctrl+0 fits.
    factor = view.zoom.factor
    QTest.keyClick(window, Qt.Key.Key_Equal, Qt.KeyboardModifier.ControlModifier)
    assert view.zoom.factor > factor
    QTest.keyClick(window, Qt.Key.Key_Minus, Qt.KeyboardModifier.ControlModifier)
    assert abs(view.zoom.factor - factor) < 1e-6

    # Middle-drag pans: the picture follows the pointer.
    before = view.to_source(pos)
    _mouse(view, "press", *before, Qt.MouseButton.MiddleButton)
    _mouse(view, "move", before[0] - 2, before[1] - 1, Qt.MouseButton.MiddleButton)
    _mouse(view, "release", before[0] - 2, before[1] - 1, Qt.MouseButton.MiddleButton)
    after = view.to_source(pos)
    assert abs(after[0] - (before[0] + 2)) < 1e-6 and abs(after[1] - (before[1] + 1)) < 1e-6
    view.grab()  # paints the zoomed picture and the indicator

    # Kept across steps and seeks.
    center = view.zoom.center
    window.step(1)
    _until(app, lambda: window.shown == 1)
    window.seek(60)
    _until(app, lambda: window.shown == 60)
    view.grab()
    assert view.zoom.factor == factor and view.zoom.center == center
    QTest.keyClick(window, Qt.Key.Key_0, Qt.KeyboardModifier.ControlModifier)
    assert not view.zoom.zoomed and view._target == view._fit

    # Opening a video fits it again.
    view.zoom_by(4)
    window.open(window.video.path)
    _until(app, lambda: window.video is not None and window.view.image is not None)
    assert not view.zoom.zoomed
    # The plain wheel is unchanged in the second camera's view.
    assert not window.second_view.zoomable
    assert view.to_source(QPointF(-5, -5)) is None


def test_label_the_ball_zoomed_in(app, window):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    window.label_action.trigger()
    _until(app, lambda: window.shown == 0)
    view = window.view
    view.grab()
    view.zoom_by(4, view.to_widget(40, 30))
    view.pan_by(30, 20)
    view.grab()
    pos = view.to_widget(37.5, 26.5)
    QTest.mouseClick(view, Qt.MouseButton.LeftButton, pos=pos.toPoint())
    app.processEvents()
    label = window.labeler.ball(0)
    x1, y1, x2, y2 = label.bbox
    # The click lands on the source pixel under it (to the screen pixel: 1/4 pixel).
    assert abs((x1 + x2) / 2 - 37.5) < 0.3 and abs((y1 + y2) / 2 - 26.5) < 0.3
    # The view is centred on the ball as labeling moves on; N keeps it where it is.
    cx, cy = view.zoom.center
    assert abs(cx - (x1 + x2) / 2) < 1e-6 and abs(cy - (y1 + y2) / 2) < 1e-6
    step = window.labeler.step
    assert window.current == step and view.zoom.factor == 4
    view.pan_by(-8, 0)
    center = view.zoom.center
    QTest.keyClick(window, Qt.Key.Key_N)
    assert window.current == 2 * step and view.zoom.center == center
    view.grab()  # paints the label caption in the visible corner


def test_only_middle_or_right_drag_pans_zoomed_in(app, window):
    from PySide6.QtCore import Qt

    window.label_action.trigger()
    _until(app, lambda: window.shown == 0)
    view = window.view
    view.grab()
    view.zoom_by(4, view.to_widget(40, 30))
    view.grab()
    center = view.zoom.center
    # A right-drag (or middle-drag) pans the picture and labels nothing.
    for button in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
        _mouse(view, "press", 40, 30, button)
        _mouse(view, "move", 34, 27, button)
        _mouse(view, "release", 34, 27, button)
        assert view.zoom.center != center
        center = view.zoom.center
    assert window.labeler.ball(0) is None and window.current == 0
    assert view.cursor().shape() == Qt.CursorShape.CrossCursor
    # The left button labels where it goes down, and a drag does not pan.
    cx, cy = view.zoom.center
    _mouse(view, "press", cx, cy)
    assert window.labeler.ball(0) is not None
    window._stop_labeling()

    # Marking teams zoomed in: a left click marks, it never pans.
    clicks = []
    view.teamClicked.connect(lambda x, y: clicks.append((x, y)))
    view.marking_teams = True
    _mouse(view, "press", cx, cy)
    _mouse(view, "move", cx - 3, cy - 2)
    _mouse(view, "release", cx - 3, cy - 2)
    assert view.zoom.center == center
    assert len(clicks) == 1 and abs(clicks[0][0] - cx) < 0.5
    view.marking_teams = False


def test_edit_pitch_area_zoomed_in(app, window):
    from PySide6.QtCore import Qt

    window._save_area([(10, 10), (40, 10), (40, 30), (10, 30)])
    window.edit_area_action.trigger()
    view = window.view
    view.grab()
    view.zoom_by(3, view.to_widget(12, 12))
    view.grab()
    _mouse(view, "move", 10, 10)
    assert view.hover_point == 0
    _mouse(view, "press", 10, 10)
    _mouse(view, "move", 13, 11.5)
    view.grab()  # paints the drag
    _mouse(view, "release", 13, 11.5)
    x, y = view.area[0]
    assert abs(x - 13) < 0.2 and abs(y - 11.5) < 0.2
    # Right-drag off the points pans; a right-click on a point still deletes it.
    center = view.zoom.center
    _mouse(view, "press", 16, 16, Qt.MouseButton.RightButton)
    _mouse(view, "move", 17, 16, Qt.MouseButton.RightButton)
    _mouse(view, "release", 17, 16, Qt.MouseButton.RightButton)
    assert view.zoom.center != center and len(view.area) == 4
    _mouse(view, "press", *view.area[0], Qt.MouseButton.RightButton)
    assert len(view.area) == 3


def test_zoomed_in_shows_the_full_resolution_frame(app, videos, tmp_path):
    import numpy as np

    from openpitch.studio.window import MainWindow

    src = tmp_path / "game.mp4"
    src.write_bytes(videos["regular"].read_bytes())
    w = MainWindow(hwaccel=None)
    w.server.box = (32, 24)  # a preview smaller than the 64x48 video
    w.show()
    try:
        w.open(src)
        _until(app, lambda: w.video is not None and w.view.image is not None)
        view = w.view
        w.seek(40)
        _until(app, lambda: w.shown == 40)
        view.grab()
        assert view.image.width() == 32 and not view.wants_detail()
        image, part = view.paint_source()
        assert image is view.image and part.width() == 32
        view.zoom_by(4, view.to_widget(20, 20))
        assert view.wants_detail()
        _until(app, lambda: view.detail is not None)
        image, part = view.paint_source()
        assert image is view.detail and image.width() == 64
        # Only the visible quarter of the picture is drawn, in full-resolution pixels.
        assert abs(part.width() - 16) < 1e-6 and abs(part.height() - 12) < 1e-6
        x, y = view.to_source(view._visible.topLeft())
        assert abs(part.left() - x) < 1e-6 and abs(part.top() - y) < 1e-6
        rgb = image.convertToFormat(image.Format.Format_RGB888)
        rows = np.frombuffer(rgb.constBits(), np.uint8).reshape(48, rgb.bytesPerLine())
        assert frame_id(rows[:, : 64 * 3].reshape(48, 64, 3)) == 40

        # Another frame: the preview until its own full-resolution frame arrives.
        w.step(1)
        assert view.detail is None and view.paint_source()[0] is view.image
        _until(app, lambda: view.detail is not None and w._detail_for == 41)
        view.zoom_fit()
        assert view.paint_source()[0] is view.image
    finally:
        w.close()


def test_an_interpolated_ball_is_a_dashed_ring(app):
    import math

    from PySide6.QtGui import QColor, QImage

    from openpitch.core.schema.analysis import Detection
    from openpitch.studio.window import VideoView

    view = VideoView()
    view.resize(400, 200)
    image = QImage(400, 200, QImage.Format.Format_RGB32)
    image.fill(QColor("#206020"))
    view.set_image(image)
    view.source_size = (400, 200)
    ball = Detection(cls="ball", conf=0.3, bbox=(96, 96, 104, 104), track_id=1)
    filled = Detection(
        cls="ball", conf=0.3, bbox=(296, 96, 304, 104), track_id=1, interpolated=True
    )
    view.set_detections([ball, filled])
    picture = view.grab().toImage()
    r = VideoView.BALL_RING

    def yellow_share(cx, cy):
        hits = 0
        for k in range(72):
            a = 2 * math.pi * k / 72
            colors = [
                picture.pixelColor(round(cx + d * math.cos(a)), round(cy + d * math.sin(a)))
                for d in (r - 1, r, r + 1)
            ]
            hits += any(c.red() > 180 and c.green() > 150 and c.blue() < 100 for c in colors)
        return hits / 72

    assert yellow_share(100, 100) > 0.95  # solid
    assert 0.4 < yellow_share(300, 100) < 0.9  # dashed


def test_parse_position():
    from openpitch.studio.timeline import parse_position

    assert parse_position("10:00.90") == ("time", 600.9)
    assert parse_position(" 1:02:03,5 ") == ("time", 3723.5)
    assert parse_position("95.5") == ("time", 95.5)
    assert parse_position("f36018") == ("frame", 36018)
    assert parse_position("#12") == ("frame", 12)
    for bad in ("", "abc", "1:75", "f", "f1.5", "-3", "1:2:3:4"):
        assert parse_position(bad) is None, bad


def test_go_to_time_or_frame(app, window):
    fps = len(window.timeline._times) / window.timeline.duration
    assert window.go_to("0:01.5")
    _until(app, lambda: window.shown == window.current)
    assert abs(window.current - round(1.5 * fps)) <= 1
    assert window.go_to("f42")
    _until(app, lambda: window.shown == 42)
    assert window.go_to("f100000") and window.current == 89  # clamped to the last frame
    assert not window.go_to("soon")


def test_unavailable_actions_say_why(app, window):
    from PySide6.QtGui import QAction

    from openpitch.studio.feedback import set_available

    action = QAction("&Do it", window)
    action.setToolTip("Does it")
    set_available(action, "Not now.")
    assert not action.isEnabled() and action.toolTip() == "Does it\n\nNot now."
    set_available(action, None)
    assert action.isEnabled() and action.toolTip() == "Does it"
    plain = QAction("&Plain", window)  # no tooltip of its own: only the reason
    set_available(plain, "Not now.")
    assert plain.toolTip() == "Not now."

    # In the window: no clips yet, no analysis, no area.
    assert "Mark a clip first" in window.export_action.toolTip()
    assert "Track players first" in window.mark_teams_action.toolTip()
    assert "Draw a pitch area first" in window.edit_area_action.toolTip()
    assert window.edit_area_action.toolTip().startswith("Drag a point")
    window.waits.begin("teams", "Sorting the tracks into teams…")
    window._update_enabled()
    assert window.waits.isVisibleTo(window) and "Sorting" in window.waits.text()
    window._reset_teams()
    assert not window.waits.isVisibleTo(window)


def test_a_data_pack_is_unpacked_on_opening(app, videos, tmp_path):
    """A video with no data of its own and a pack beside it (docs/decisions/0029)."""
    from openpitch.core.pack import make_pack, pack_path
    from openpitch.core.schema import analysis as A
    from openpitch.core.schema.annotations import Annotations, Event, VideoRef
    from openpitch.core.schema.annotations import annotations_path as ann_path
    from openpitch.core.video import load_frame_index
    from openpitch.studio.window import MainWindow

    made = tmp_path / "made"
    made.mkdir()
    src = made / "game.mp4"
    src.write_bytes(videos["regular"].read_bytes())
    index = load_frame_index(src)
    ref = VideoRef(content_hash=index.content_hash, time_base=str(index.time_base))
    Annotations.open(ann_path(src), ref).put(Event(event_type="goal", pts=index.pts_of(40)))
    video = A.AnalysisVideo(
        content_hash=index.content_hash,
        width=64,
        height=48,
        time_base=str(index.time_base),
        frame_count=len(index),
    )
    header = A.Header(video=video, params={"stage": "track", "detections": {"params": {}}})
    tracks = src.with_name(src.name + ".tracks.analysis.jsonl")
    with A.AnalysisWriter.open(tracks, header) as w:
        for f in range(0, 90, 3):
            box = (10.0, 10.0, 20.0, 30.0)
            w.write(A.Frame(frame=f, pts=index.pts_of(f), detections=[
                A.Detection(track_id=3, cls="person", conf=0.9, bbox=box),
            ]))  # fmt: skip
    make_pack(src)

    shared = tmp_path / "shared"
    shared.mkdir()
    game = shared / "game.mp4"
    game.write_bytes(src.read_bytes())
    pack_path(src).rename(pack_path(game))
    w = MainWindow(hwaccel=None)
    w.show()
    try:
        w.open(game)
        _until(app, lambda: w.video is not None and w.job is not None)
        _until(app, lambda: w.job is None and w.video is not None, timeout=60)
        _until(app, lambda: w.annotations is not None and len(w.annotations.events) == 1)
        assert game.with_name("game.mp4.tracks.analysis.jsonl").exists()
        assert "Unpacked the data of game.mp4" in w.statusBar().currentMessage()
        # Opened again: it has data now, nothing to unpack.
        w.open(game)
        _until(app, lambda: w.video is not None)
        assert w.job is None
    finally:
        w.close()


def test_fixed_ball_spots_are_shown(app, window):
    from openpitch.core.schema.analysis import (
        AnalysisVideo,
        AnalysisWriter,
        Detection,
        Frame,
        Header,
        default_analysis_path,
    )

    index = window.video.index
    video = AnalysisVideo(
        content_hash=index.content_hash, width=64, height=48, time_base="1/30", frame_count=90
    )
    spots = {
        "radius": 3.0,
        "slices": 12,
        "share": 0.9,
        "spots": [[20, 30, 0.95]],
        "points": [[5, 6]],
    }
    path = default_analysis_path(window.video.path, index.content_hash)
    path = path.with_name(path.name.replace(".analysis", ".tracks.analysis"))
    header = Header(video=video, params={"stage": "track", "ball": {}, "ball_spots": spots})
    with AnalysisWriter.open(path, header) as w:
        for f in range(90):
            dets = [Detection(cls="person", conf=0.9, bbox=(10, 10, 16, 30), track_id=2)]
            w.write(Frame(frame=f, pts=index.pts_of(f), detections=dets))
    window.loader.load(path)
    _until(app, lambda: window.overlay is not None)
    assert window.view.fixed_spots is None
    window.show_fixed_spots_action.trigger()
    assert window.view.fixed_spots == [(20, 30, 3.0), (5, 6, 3.0)]
    assert "1 with ball candidates in at least 90% of 12 minutes, 1 clicked cones" in (
        window.statusBar().currentMessage()
    )
    window.view.grab()  # paints the rings
    window.show_fixed_spots_action.trigger()
    assert window.view.fixed_spots is None


def test_ball_labels_show_on_the_timeline_and_can_be_jumped_to(app, window):
    from openpitch.core.schema.annotations import VideoRef
    from openpitch.core.schema.labels import SPARE, Label, Labels, find_labels, locate
    from openpitch.studio.window import NO_BALL_LABEL

    video = window.video
    h = video.index.content_hash
    # No labels file: nothing shown, and none is made by showing.
    assert window.label_stops() == []
    assert find_labels(h, video.path) is None
    window.jump_label(1)
    assert "No ball labels" in window.statusBar().currentMessage()

    pts = video.index.pts_of
    labels = Labels.open(locate(video.path, h), VideoRef(content_hash=h, time_base="1/30"))
    labels.set_ball(10, pts(10), (5.0, 5.0, 9.0, 9.0), source="verified")
    labels.set_ball(20, pts(20), None)
    labels.put(Label(frame=30, pts=pts(30), cls="ball", bbox=(1, 1, 4, 4), verdict="not"))
    labels.put(Label(frame=40, pts=pts(40), cls=SPARE, bbox=(1, 1, 4, 4), source="verified"))
    labels.set_ball(50, pts(50), None)
    window.open(video.path)
    _until(app, lambda: window.video is not None and window.view.image is not None)

    layers = {la.key: la for la in window.timeline.layers}
    count = {k: len(la.marks) for k, la in layers.items() if k.startswith("labels:")}
    assert count == {
        "labels:ball": 1,
        "labels:no ball": 2,
        "labels:not a ball": 1,
        "labels:spare ball": 1,
    }
    assert "verified" in layers["labels:ball"].marks[0].text

    window.seek(0)
    window.jump_label(1)
    assert window.current == 10
    assert window.statusBar().currentMessage() == "label 1 of 5: ball (verified)"
    window.jump_label(1)
    assert window.current == 20
    window.jump_label(-1)
    assert window.current == 10
    assert window.labeler is None
    window.jump_label(1, NO_BALL_LABEL)
    assert window.current == 20
    assert window.labeler is not None  # checking no-ball labels: label mode is on
    window.toggle_labeling()
    window.jump_label(1, NO_BALL_LABEL)
    assert window.current == 50
    assert window.statusBar().currentMessage() == "label 2 of 2: no ball (manual)"
    window.jump_label(1, NO_BALL_LABEL)
    assert window.current == 50 and "No more labels after" in window.statusBar().currentMessage()

    # In label mode (still on from the no-ball jumps) the layers follow each change:
    # Backspace clears, a click labels.
    assert window.labeler is not None
    window.seek(20)
    window.clear_ball_label()
    nb = next(la for la in window.timeline.layers if la.key == "labels:no ball")
    assert [m.source.frame for m in nb.marks] == [50]
    window.label_no_ball()  # on frame 20 again: back to two
    nb = next(la for la in window.timeline.layers if la.key == "labels:no ball")
    assert sorted(m.source.frame for m in nb.marks) == [20, 50]
    window.toggle_labeling()
    assert len(window.label_stops()) == 5


def test_deleting_playing_time_asks_first(app, window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    window.seek(10)
    window.mark_in()
    window.seek(40)
    window.mark_out()
    window.cancel_mark()
    (event,) = window.annotations.events
    window.selected = event.id
    window.toggle_period()
    assert window.annotations.events[0].event_type == "period"
    asked = []

    def answer(button):
        def question(*args, **kwargs):
            asked.append(args[2])
            return button

        return question

    monkeypatch.setattr(QMessageBox, "question", answer(QMessageBox.StandardButton.No))
    window.delete_clips()
    assert "this playing time" in asked[0] and len(window.annotations.events) == 1
    monkeypatch.setattr(QMessageBox, "question", answer(QMessageBox.StandardButton.Yes))
    window.selected = event.id
    window.delete_clips()
    assert window.annotations.events == []
    # A plain clip goes without asking.
    window.seek(50)
    window.mark_in()
    window.seek(60)
    window.mark_out()
    window.cancel_mark()
    window.selected = window.annotations.events[0].id
    window.delete_clips()
    assert window.annotations.events == [] and len(asked) == 2


def test_alt_arrows_jump_between_labels(app, window):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from openpitch.core.schema.annotations import VideoRef
    from openpitch.core.schema.labels import Labels, locate

    video = window.video
    h, pts = video.index.content_hash, video.index.pts_of
    labels = Labels.open(locate(video.path, h), VideoRef(content_hash=h, time_base="1/30"))
    labels.set_ball(10, pts(10), (5.0, 5.0, 9.0, 9.0))
    labels.set_ball(20, pts(20), None)
    labels.set_ball(30, pts(30), (5.0, 5.0, 9.0, 9.0))
    window.open(video.path)
    _until(app, lambda: window.video is not None and window.view.image is not None)
    window.toggle_labeling()
    window.seek(0)
    alt = Qt.KeyboardModifier.AltModifier
    QTest.keyClick(window, Qt.Key.Key_Right, alt)
    assert window.current == 10
    QTest.keyClick(window, Qt.Key.Key_Right, alt)
    assert window.current == 20
    QTest.keyClick(window, Qt.Key.Key_Left, alt)
    assert window.current == 10
    QTest.keyClick(window, Qt.Key.Key_Right, alt | Qt.KeyboardModifier.ShiftModifier)
    assert window.current == 20  # the next no-ball label
    QTest.keyClick(window, Qt.Key.Key_Backspace)  # in label mode: clears the frame
    assert not window.labeler.labels.is_done(20, "ball")
    window.toggle_labeling()


def test_no_two_actions_share_a_key(window):
    """Qt runs neither of two enabled actions with the same key, so a clash silently
    breaks both. Only actions that are never enabled together may share one."""
    from collections import defaultdict

    from PySide6.QtGui import QAction

    keys = defaultdict(set)
    for action in window.findChildren(QAction):
        for key in action.shortcuts():
            if not key.isEmpty():
                keys[key.toString()].add(action.text())
    shared = {k: v for k, v in keys.items() if len(v) > 1}
    exclusive = [
        {"Finish pitch area", "Accept the chosen ball"},  # drawing vs labeling
        # Labels vs the second camera: never available together.
        {"Next label", "Second camera 1 frame later"},
        {"Previous label", "Second camera 1 frame earlier"},
        {"Next no-ball label", "Second camera 0.1 s later"},
        {"Previous no-ball label", "Second camera 0.1 s earlier"},
    ]
    assert all(v in exclusive for v in shared.values()), shared
