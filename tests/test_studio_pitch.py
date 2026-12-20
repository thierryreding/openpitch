# SPDX-License-Identifier: GPL-3.0-or-later
"""Studio: calibrate the pitch by clicking landmarks, and the top-down pitch view
(docs/decisions/0019), on Qt's offscreen platform."""

import os
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")

from openpitch.core.pitch.model import landmarks  # noqa: E402
from test_pitch_positions import CAMERA, DIMS, LENS, NAMES, _pixel  # noqa: E402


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
    from openpitch.studio import pitchcal
    from openpitch.studio.window import MainWindow

    # The test video is no known camera: give it the synthetic camera's lens.
    monkeypatch.setattr(pitchcal.PitchTools, "_video_lens", lambda self: LENS)
    src = tmp_path / "game.mp4"
    src.write_bytes(videos["regular"].read_bytes())
    w = MainWindow(hwaccel=None)
    w.resize(1000, 700)
    w.show()
    w.open(src)
    _until(app, lambda: w.video is not None and w.view.image is not None)
    yield w
    w.close()


def _mouse_at(view, kind, x, y):
    """A left-button mouse event at source pixel (x, y)."""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QMouseEvent

    pos = view.to_widget(x, y)
    kinds = {"press": QEvent.Type.MouseButtonPress, "move": QEvent.Type.MouseMove,
             "release": QEvent.Type.MouseButtonRelease}  # fmt: skip
    held = Qt.MouseButton.NoButton if kind == "release" else Qt.MouseButton.LeftButton
    event = QMouseEvent(kinds[kind], pos, pos, Qt.MouseButton.LeftButton, held,
                        Qt.KeyboardModifier.NoModifier)  # fmt: skip
    {"press": view.mousePressEvent, "move": view.mouseMoveEvent,
     "release": view.mouseReleaseEvent}[kind](event)  # fmt: skip


def _click_source(app, window, x, y):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    window.view.grab()
    QTest.mouseClick(
        window.view, Qt.MouseButton.LeftButton, pos=window.view.to_widget(x, y).toPoint()
    )
    app.processEvents()


def test_calibrate_by_clicking_landmarks(app, window):
    from openpitch.core.schema.annotations import Annotations

    assert window.calibrate_action.isEnabled()
    window.show_clip_list(True)  # hidden by default; shown, it makes room while calibrating
    window.calibrate_action.trigger()
    assert window.calibrating and window.calibrate_dock.isVisible()
    # The clip list makes room for the picture, and comes back afterwards (below).
    assert not window.clip_list.isVisible() and not window.clip_list_action.isChecked()
    assert not window.area_action.isEnabled()  # one clicking tool at a time
    panel = window.calibrate_panel
    panel.set_dims(DIMS)
    panel._spun()  # as if typed: the pitch's size is saved
    assert window.pitch_dims == DIMS
    lm = landmarks(DIMS)
    for name in NAMES:
        panel.select(name)
        _click_source(app, window, *_pixel(lm[name]))
    calibration = window.calibration
    assert [p.name for p in calibration.points] == NAMES
    assert calibration.ready
    # Clicks land on whole widget pixels: a fraction of a source pixel here.
    assert calibration.fit.rms_px < 0.5
    assert np.linalg.norm(np.subtract(calibration.pose.position, CAMERA.pose.position)) < 1.5
    assert panel.table.rowCount() == len(NAMES)
    assert "Camera" in panel.summary.text()
    assert window.view.pitch_lines and len(window.view.calib_marks) == len(NAMES)
    window.view.grab()  # paints the lines and the points
    saved = Annotations.load(window.annotations.path).view()
    assert saved.calibration == calibration and saved.pitch == DIMS

    # A point dragged moves (refitted as it goes), and is saved where it ends.
    view = window.view
    x, y, _, _ = view.calib_marks[0]
    _mouse_at(view, "move", x, y)
    assert view.calib_point_at(view.to_widget(x, y)) == 0
    _mouse_at(view, "press", x, y)
    _mouse_at(view, "move", x + 15, y + 10)
    window.view.grab()
    _mouse_at(view, "release", x + 15, y + 10)
    moved = window.calibration.points[0]
    assert moved.name == NAMES[0]
    assert abs(moved.image[0] - (x + 15)) < 1.5 and abs(moved.image[1] - (y + 10)) < 1.5
    assert Annotations.load(window.annotations.path).view().calibration.points[0] == moved
    assert window.calibration.fit.rms_px > 1  # off its landmark now
    _mouse_at(view, "press", x + 15, y + 10)
    _mouse_at(view, "release", x, y)  # and back
    assert window.calibration.fit.rms_px < 0.5

    # A point clicked again replaces the old one; deleting removes it.
    panel.select("centre")
    _click_source(app, window, *_pixel(lm["centre"]))
    assert len(window.calibration.points) == len(NAMES)
    panel._delete()  # no row selected: the last point
    assert len(window.calibration.points) == len(NAMES) - 1

    # Esc ends calibrating and hides the lines; the calibration stays.
    window.cancel_mark()
    assert not window.calibrating and not window.view.pitch_lines
    assert window.clip_list.isVisible() and window.clip_list_action.isChecked()
    assert window.area_action.isEnabled()

    # Reopening the video brings it back.
    window._reopen()
    _until(app, lambda: window.video is not None and window.annotations is not None)
    assert window.calibration is not None and window.calibration.ready
    assert window.pitch_dims == DIMS


def test_pitch_view_shows_players_at_the_playhead(app, window):
    from openpitch.core.pitch.calibration import CalibrationPoint
    from openpitch.core.schema.analysis import (
        AnalysisVideo,
        AnalysisWriter,
        Detection,
        Frame,
        Header,
        default_analysis_path,
    )

    window.pitch_view_action.trigger()
    assert window.pitch_dock.isVisible()
    assert "No pitch calibration" in window.pitch_panel.caption.text()
    lm = landmarks(DIMS)
    window.pitch_dims = DIMS
    window._save_calibration([CalibrationPoint(name=n, image=_pixel(lm[n])) for n in NAMES])
    assert window.calibration.ready

    index = window.video.index
    video = AnalysisVideo(
        content_hash=index.content_hash, width=64, height=48, time_base="1/30", frame_count=90
    )
    path = default_analysis_path(window.video.path, index.content_hash)
    on, off = _pixel((5.0, 5.0)), _pixel((-36.0, 0.0))
    with AnalysisWriter.open(path, Header(video=video, params={"stage": "track"})) as w:
        for f in range(90):
            dets = [
                Detection(track_id=1, cls="player", conf=0.9, team=0, bbox=(*on, *on)),
                Detection(track_id=2, cls="player", conf=0.9, team=1, bbox=(*off, *off)),
            ]
            w.write(Frame(frame=f, pts=index.pts_of(f), detections=dets))
    window.loader.load(path)
    _until(app, lambda: window.overlay is not None)
    window.seek(5)
    _until(app, lambda: window.shown == 5)
    markers = window.pitch_panel.diagram.markers
    assert len(markers) == 2
    inside = [m for m in markers if m.label == "1"][0]
    assert abs(inside.x - 5.0) < 0.5 and abs(inside.y - 5.0) < 0.5 and not inside.faint
    assert [m for m in markers if m.label == "2"][0].faint  # behind the goal line
    assert window.pitch_panel.caption.text().startswith("1 on the pitch")
    window.pitch_dock.grab()  # paints the diagram
    window.pitch_view_action.trigger()
    assert not window.pitch_dock.isVisible()


def test_landmark_picking_on_the_diagram(app):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from openpitch.studio.pitchcal import CalibrationPanel

    panel = CalibrationPanel()
    panel.resize(400, 600)
    panel.show()
    panel.set_dims(DIMS)
    picked = []
    panel.diagram.landmarkPicked.connect(picked.append)
    diagram = panel.diagram
    pos = diagram.to_widget(*landmarks(DIMS)["right_penalty_spot"]).toPoint()
    QTest.mouseClick(diagram, Qt.MouseButton.LeftButton, pos=pos)
    assert picked == ["right_penalty_spot"] and panel.selected == "right_penalty_spot"
    assert panel.next_landmark("right_penalty_spot") == "right_arc_near"
    panel._spins["width"].setValue(10.0)  # narrower than the boxes
    assert panel.dims() is None and panel.dims_error.text()
    panel.close()


def test_measure_pitch_on_a_map_picture(app, tmp_path):
    from PySide6.QtGui import QColor, QImage

    from openpitch.core.pitch.library import find_pitch
    from openpitch.studio.pitchcal import CalibrationPanel
    from openpitch.studio.pitchmap import MapMeasureDialog

    picture = QImage(800, 600, QImage.Format.Format_RGB32)
    picture.fill(QColor("#2e6b34"))
    path = tmp_path / "map.png"
    picture.save(str(path))
    dialog = MapMeasureDialog(image=path)
    assert not dialog.save_button.isEnabled()
    # Scale bar 20 m = 100 px; a 60 x 40 m pitch (300 x 200 px).
    dialog.bar_meters.setValue(20)
    for x, y in [(50, 550), (150, 550), (100, 100), (400, 100), (400, 300), (100, 300)]:
        dialog.clicked(x, y)
    assert dialog.measurement.length == pytest.approx(60)
    assert dialog.measurement.width == pytest.approx(40)
    # A placed point is dragged; a press on it alone does not move it.
    dialog.clicked(401, 301, radius=3)
    assert dialog.points[4] == (400, 300) and dialog.is_dragging()
    dialog.release()
    dialog.clicked(399, 300, radius=3)
    dialog.drag(401, 300)
    dialog.release()
    assert dialog.points[4] == (401, 300) and not dialog.is_dragging()
    # The last point undone and placed again.
    dialog.undo()
    assert dialog.measurement is None
    dialog.clicked(100, 300)
    dialog.name.setCurrentText("Training ground")
    dialog.save()
    assert dialog.saved is not None
    entry = find_pitch("training ground")
    assert (entry.dims.length, entry.dims.width) == (60.1, 40)  # the moved corner
    assert entry.dims.penalty_width < 40
    assert entry.measurement.markings == ()

    panel = CalibrationPanel()
    got = []
    panel.dimsChanged.connect(got.append)
    panel.fill_library(select="Training ground")
    panel._library_picked(panel.library.currentIndex())
    assert got and got[-1].length == 60.1
    assert panel.dims().width == 40


def test_pitch_view_smooths_positions(app, window):
    from openpitch.core.pitch.calibration import CalibrationPoint
    from openpitch.core.schema.analysis import (
        AnalysisVideo,
        AnalysisWriter,
        Detection,
        Frame,
        Header,
        default_analysis_path,
    )

    window.smoother._settle.setInterval(0)
    window.pitch_dims = DIMS
    lm = landmarks(DIMS)
    window._save_calibration([CalibrationPoint(name=n, image=_pixel(lm[n])) for n in NAMES])
    index = window.video.index
    video = AnalysisVideo(
        content_hash=index.content_hash,
        width=64,
        height=48,
        time_base=str(index.time_base),
        frame_count=90,
    )
    path = default_analysis_path(window.video.path, index.content_hash)
    x, y = _pixel((5.0, 5.0))
    with AnalysisWriter.open(path, Header(video=video, params={"stage": "track"})) as w:
        for f in range(90):
            dy = 0.6 if f % 2 else -0.6  # the box's bottom jitters by a pixel
            box = (x - 1, y - 3 + dy, x + 1, y + dy)
            det = Detection(track_id=1, cls="player", conf=0.9, bbox=box)
            w.write(Frame(frame=f, pts=index.pts_of(f), detections=[det]))
    window.pitch_view_action.trigger()
    window.loader.load(path)
    _until(app, lambda: window.overlay is not None)

    def shown_at(frame):
        window.seek(frame)
        _until(app, lambda: window.shown == frame)
        return window.pitch_panel.diagram.markers[0]

    raw = [shown_at(f) for f in (40, 41)]
    raw_jump = abs(raw[0].x - raw[1].x) + abs(raw[0].y - raw[1].y)
    assert raw_jump > 0.3  # the jitter is visible, raw
    _until(app, lambda: window._smoothed is not None, timeout=60)
    assert not window.waits.waiting("smooth")
    smooth = [shown_at(f) for f in (40, 41)]
    smooth_jump = abs(smooth[0].x - smooth[1].x) + abs(smooth[0].y - smooth[1].y)
    assert smooth_jump < raw_jump / 4
    assert abs(smooth[0].x - 5.0) < 0.5 and abs(smooth[0].y - 5.0) < 0.5

    # A new calibration drops the smoothed positions and smooths again.
    window._save_calibration([CalibrationPoint(name=n, image=_pixel(lm[n])) for n in NAMES[:-1]])
    assert window._smoothed is None


def test_a_field_on_the_calibrated_pitch(app, window):
    """docs/decisions/0024: tick the field mode, click its cones, and the pitch view,
    the lines and the pitch area follow the field."""
    from openpitch.core.pitch.calibration import CalibrationPoint
    from openpitch.core.schema.annotations import Annotations

    window.calibrate_action.trigger()
    panel = window.calibrate_panel
    assert not panel.field_check.isEnabled()  # not calibrated yet
    assert "Calibrate the camera on the full-size pitch" in panel.field_check.toolTip()
    window.pitch_dims = DIMS
    lm = landmarks(DIMS)
    window._save_calibration([CalibrationPoint(name=n, image=_pixel(lm[n])) for n in NAMES])
    assert panel.field_check.isEnabled()

    panel.field_check.setChecked(True)
    assert panel.field_mode and panel.field_box.isVisibleTo(panel)
    assert not panel.pitch_box.isVisibleTo(panel)
    assert panel.diagram.pickable is not None and "left_box_far" not in panel.diagram.pickable
    assert panel.selected == "corner_near_left"
    # A 16 x 10 m field around (8, 6) on the pitch: its corners clicked as seen.
    corners = {
        "corner_near_left": (0.0, 1.0),
        "corner_far_left": (0.0, 11.0),
        "corner_near_right": (16.0, 1.0),
        "corner_far_right": (16.0, 11.0),
    }
    for name, xy in corners.items():
        panel.select(name)
        _click_source(app, window, *_pixel(xy))
    field = window.field
    assert field is not None and field.ready and field.fit.measured
    # Clicks land on whole widget pixels: the far side moves most.
    assert (field.dims.length, field.dims.width) == pytest.approx((16.0, 10.0), abs=1.0)
    assert panel.summary.text().startswith("Field 1")
    assert window.calibration.ready and len(window.calibration.points) == len(NAMES)
    assert window.view.field_lines  # drawn in the video while calibrating
    assert len(window.view.calib_marks) == 4  # the field's marks, draggable
    assert window.play_dims == field.dims
    saved = Annotations.load(window.annotations.path).view()
    assert saved.field is not None and saved.field.ready

    # The pitch view is the field's.
    window.pitch_view_action.trigger()
    _until(app, lambda: window.pitch_panel.diagram.dims == field.dims)

    # A pitch area from the field, with the margin chosen: a smaller one is inside.
    panel.field_area_button.click()
    wide = np.array(window.view.area)
    assert len(wide) >= 4
    panel.field_margin.setValue(0.5)
    panel.field_area_button.click()
    narrow = np.array(window.view.area)
    assert np.ptp(narrow[:, 1]) < np.ptp(wide[:, 1])
    assert "0.5 m around it" in window.statusBar().currentMessage()

    # Its size known: given, two marks are enough.
    panel.field_size_mode.setCurrentIndex(1)
    panel.field_spins["length"].setValue(18.0)
    assert window.field.size_given and window.field.dims.length == 18.0

    # Off again: the pitch's own controls; removing the field.
    panel.field_check.setChecked(False)
    assert panel.pitch_box.isVisibleTo(panel) and panel.diagram.pickable is None
    panel.field_check.setChecked(True)
    panel.field_remove_button.click()
    assert window.field is None and not panel.field_mode
    assert window.play_dims == DIMS
    assert Annotations.load(window.annotations.path).view().field is None


def test_delete_key_in_the_points_table(app, window):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from openpitch.core.pitch.calibration import CalibrationPoint
    from openpitch.core.schema.annotations import Event

    pts = window.video.index.pts
    clip = window.annotations.put(Event(title="kept", pts_start=int(pts[0]), pts_end=int(pts[30])))
    window._refresh_clips()
    window.selected = clip.id  # a selected clip, which the window's Delete would delete
    window.calibrate_action.trigger()
    window.pitch_dims = DIMS
    lm = landmarks(DIMS)
    window._save_calibration([CalibrationPoint(name=n, image=_pixel(lm[n])) for n in NAMES])
    table = window.calibrate_panel.table
    assert table.rowCount() == len(NAMES)
    table.setFocus()
    QTest.keyClick(table, Qt.Key.Key_Delete)  # nothing selected: nothing deleted
    assert len(window.calibration.points) == len(NAMES)
    table.selectRow(1)
    QTest.keyClick(table, Qt.Key.Key_Delete)
    names = [p.name for p in window.calibration.points]
    assert names == NAMES[:1] + NAMES[2:]
    # The next row is selected: Backspace deletes it too.
    assert table.selectionModel().selectedRows()[0].row() == 1
    QTest.keyClick(table, Qt.Key.Key_Backspace)
    assert [p.name for p in window.calibration.points] == NAMES[:1] + NAMES[3:]
    # The window's Delete clip shortcut did not get the keys.
    assert window.annotations.get(clip.id) is not None


def test_fit_markings_on_a_map_picture(app, tmp_path):
    from PySide6.QtGui import QColor, QImage

    from openpitch.core.pitch.library import find_pitch
    from openpitch.core.pitch.measure import apply_homography, marking_handles
    from openpitch.studio.pitchmap import MapMeasureDialog

    picture = QImage(1400, 1000, QImage.Format.Format_RGB32)
    picture.fill(QColor("#2e6b34"))
    path = tmp_path / "map.png"
    picture.save(str(path))
    dialog = MapMeasureDialog(image=path)
    assert not dialog.marking_spins["penalty_width"].isEnabled()
    # 10 px per meter: a 100 x 66 m pitch.
    dialog.bar_meters.setValue(20)
    for x, y in [(50, 950), (250, 950), (100, 100), (1100, 100), (1100, 760), (100, 760)]:
        dialog.clicked(x, y)
    dims = dialog.dims()
    assert dims.penalty_width == pytest.approx(40.32)
    assert dialog.marking_spins["penalty_width"].isEnabled()
    assert not dialog.reset_markings.isEnabled()

    # Drag a front corner of a penalty area out to 21 m from the long axis.
    corner = marking_handles(dims)["penalty_width"][0]
    x, y = apply_homography(dialog._homography, [corner])[0]
    dialog.clicked(float(x), float(y), radius=5)
    assert dialog.dragging == "penalty_width"
    tx, ty = apply_homography(dialog._homography, [(corner[0], -21.0)])[0]
    dialog.drag(float(tx), float(ty))
    dialog.release()
    assert dialog.dragging is None
    assert dialog.dims().penalty_width == pytest.approx(42.0, abs=0.01)
    # Typed sizes count as fitted too.
    dialog.marking_spins["goal_area_depth"].setValue(5.0)
    assert dialog.adjusted == {"penalty_width", "goal_area_depth"}
    assert "Fitted on the map" in dialog.result.text()
    # Moving a corner keeps the fitted markings; the others follow the size.
    dialog.clicked(1100, 760, radius=3)
    dialog.drag(1101, 760)
    dialog.release()
    assert dialog.points[4] == (1101, 760)
    assert dialog.dims().penalty_width == pytest.approx(42.0, abs=0.01)

    # Markings that cannot fit (a goal area wider than the penalty area) block saving.
    dialog.marking_spins["goal_area_width"].setValue(45.0)
    assert dialog.dims() is None and not dialog.save_button.isEnabled()
    assert "do not fit" in dialog.result.text()
    dialog.marking_spins["goal_area_width"].setValue(18.32)
    dialog.adjusted.discard("goal_area_width")

    dialog.name.setCurrentText("Club ground")
    dialog.save()
    entry = find_pitch("club ground")
    assert entry.dims.penalty_width == 42.0 and entry.dims.goal_area_depth == 5.0
    assert entry.dims.penalty_depth == 16.5
    assert entry.measurement.markings == ("penalty_width", "goal_area_depth")

    dialog.standard_markings()
    assert dialog.adjusted == set()
    assert dialog.dims().penalty_width == pytest.approx(40.32)


def test_measure_again_on_the_map(app, tmp_path):
    from PySide6.QtGui import QColor, QImage

    from openpitch.core.pitch.library import find_pitch
    from openpitch.studio.pitchmap import MapMeasureDialog

    picture = QImage(1400, 1000, QImage.Format.Format_RGB32)
    picture.fill(QColor("#2e6b34"))
    path = tmp_path / "map.png"
    picture.save(str(path))
    points = [(50, 950), (250, 950), (100, 100), (1100, 100), (1100, 760), (100, 760)]
    dialog = MapMeasureDialog(image=path)
    dialog.bar_meters.setValue(20)
    for x, y in points:
        dialog.clicked(x, y)
    dialog.marking_spins["penalty_width"].setValue(42.0)
    dialog.name.setCurrentText("Ground")
    dialog.note.setText("autumn")
    dialog.save()
    entry = find_pitch("ground")
    from openpitch.core.pitch.library import library_path, map_picture

    # A copy is kept with the library, named by content; the original's name is shown.
    copy = map_picture(entry)
    assert copy.parent == library_path().parent / "maps" and copy.read_bytes()
    assert entry.measurement.picture == f"maps/{copy.name}"
    assert entry.measurement.picture_name == "map.png"
    assert len(entry.measurement.points) == 6

    path.unlink()  # the original is gone: the copy is what opens
    again = MapMeasureDialog(entry=entry)
    assert again.points == [tuple(map(float, p)) for p in points]
    assert again.measurement.length == pytest.approx(100.0)
    assert again.adjusted == {"penalty_width"}
    assert again.dims().penalty_width == 42.0
    assert again.name.currentText() == "Ground" and again.note.text() == "autumn"
    # Saving again keeps the one copy and the original name.
    again.save()
    resaved = find_pitch("ground")
    assert resaved.measurement.picture == entry.measurement.picture
    assert resaved.measurement.picture_name == "map.png"

    # Without the copy, the points wait until a picture is opened.
    moved = tmp_path / "moved.png"
    moved.write_bytes(copy.read_bytes())
    copy.unlink()
    waiting = MapMeasureDialog(entry=entry)
    assert waiting.points == [] and "map.png" in waiting.result.text()
    waiting.load(moved)
    assert len(waiting.points) == 6 and waiting.dims().penalty_width == 42.0


def test_pitch_library_dialog(app, tmp_path):
    from openpitch.core.pitch.library import find_pitch, load_library, map_entry, save_pitch
    from openpitch.core.pitch.measure import Scale, measure_pitch, pitch_dims
    from openpitch.studio.pitchlib import PitchLibraryDialog

    m = measure_pitch([(0, 0), (1000, 0), (1000, 660), (0, 660)], Scale(meters_per_pixel=0.1))
    save_pitch(map_entry("Home", m, pitch_dims(m.length, m.width), "turf", points=((0, 0),) * 6))
    save_pitch(map_entry("Away", m, pitch_dims(m.length, m.width)))
    dialog = PitchLibraryDialog()
    assert dialog.table.rowCount() == 2
    dialog.table.selectRow(1)
    assert dialog.current_name() == "Home" and dialog.again_button.isEnabled()
    assert dialog.spins["length"].value() == 100.0
    dialog.table.selectRow(0)
    assert not dialog.again_button.isEnabled()  # saved without its map points

    # Edit and rename.
    dialog.table.selectRow(1)
    dialog.spins["penalty_width"].setValue(42.0)
    dialog.name.setText("Home ground")
    assert dialog.save_changes()
    assert set(load_library()) == {"Away", "Home ground"}
    assert find_pitch("home ground").dims.penalty_width == 42.0
    assert find_pitch("home ground").source == "map"
    assert dialog.current_name() == "Home ground" and dialog.changed
    # Sizes that cannot be a pitch are refused with the reason.
    dialog.spins["goal_area_width"].setValue(45.0)
    assert not dialog.save_changes() and "narrower" in dialog.message.text()
    dialog.spins["goal_area_width"].setValue(18.32)
    # A name another pitch has is refused.
    dialog.name.setText("away")
    assert not dialog.save_changes() and "already" in dialog.message.text()

    assert dialog.duplicate() == "Home ground (copy)"
    assert dialog.duplicate() == "Home ground (copy) (copy)"
    dialog.remove(confirm=False)
    assert "Home ground (copy) (copy)" not in load_library()
    map_dialog = dialog.map_dialog(find_pitch("home ground"))
    assert map_dialog.name.currentText() == "Home ground"


def test_pitch_library_needs_no_video(app):
    from PySide6.QtWidgets import QMenu

    from openpitch.studio.window import MainWindow

    w = MainWindow(hwaccel=None)
    try:
        assert w.video is None
        assert w.pitch_library_action.isEnabled()
        assert w.measure_map_action.isEnabled()
        assert not w.calibrate_action.isEnabled()
        menus = {m.title(): m for m in w.menuBar().findChildren(QMenu)}
        tools = [a.text() for a in menus["&Tools"].actions()]
        assert tools == ["Measure pitch on a &map…", "Pitch &library…"]
    finally:
        w.close()
