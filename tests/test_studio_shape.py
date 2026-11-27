# SPDX-License-Identifier: GPL-3.0-or-later
"""The team shape panel (docs/decisions/0023): ranges from the annotations, why it
cannot compute yet, and a result shown. The computation itself is tested in
test_team_shape.py."""

import os
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")

from openpitch.core.pitch.shape import ShapeSpec, team_shape  # noqa: E402
from openpitch.core.schema.annotations import Event  # noqa: E402
from test_team_shape import FULL, _team, _track  # noqa: E402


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
    src.write_bytes(videos["regular"].read_bytes())
    w = MainWindow(hwaccel=None)
    w.show()
    w.open(src)
    _until(app, lambda: w.video is not None and w.view.image is not None)
    yield w
    w.close()


def _result():
    xs = np.repeat([-30.0, -20.0, -10.0], [4, 3, 3])
    ys = np.concatenate([np.linspace(-15, 15, 4), np.linspace(-10, 10, 3), [-5, 0, 5.0]])
    tracks = _team(0, xs, ys) + _team(1, -xs, ys)
    tracks.append(_track((-50.0, 0.0), team=0, role="goalkeeper", track_id=50))
    tracks.append(_track((50.0, 0.0), team=1, role="goalkeeper", track_id=150))
    return team_shape(tracks, FULL, [(0.0, 10.0)], ShapeSpec(step=0.5))


def test_panel_shows_a_result(app):
    from openpitch.studio.shape import ShapePanel

    panel = ShapePanel()
    panel.show()
    assert not panel.heat_view.isVisibleTo(panel)
    names = {"0": "Blue", "1": "Red", "0g": "Blue goalkeeper", "1g": "Red goalkeeper"}
    panel.show_result(_result(), "period 1", names)
    assert panel.status.text().startswith("Period 1: 0.2 min")
    assert [panel.class_combo.itemText(i) for i in range(panel.class_combo.count())] == [
        "Blue", "Red", "Blue goalkeeper", "Red goalkeeper"
    ]  # fmt: skip
    assert panel.heat_view.image is not None and panel.heat_view.image.width() > 600
    # Ten players up to x = -10, the middle third starting at -17.5.
    assert "left third 70%, middle 30%, right 0%" in panel.heat_caption.text()
    table = {
        panel.table.verticalHeaderItem(r).text(): [
            panel.table.item(r, c).text() for c in range(panel.table.columnCount())
        ]
        for r in range(panel.table.rowCount())
    }
    assert table["Players seen (mean)"] == ["10.0", "10.0"]
    assert table["Defends"] == ["left", "right"]
    assert table["Own third"] == ["70%", "70%"]  # mirrored
    assert table["Attacking third"] == ["0%", "0%"]
    assert table["Hull area (mean)"][0].endswith(" m²")
    assert table["Hull under 300 m²"] == ["0%", "0%"]
    assert table["Spread (mean)"][0].endswith(" m")

    # The shape over time: a line per team, hull area first, a click asks to go there.
    timeline = panel.timeline
    assert timeline.isVisibleTo(panel) and len(timeline.lines) == 2
    assert timeline.threshold == 300.0 and timeline.unit == "Hull area (m²)"
    assert np.nanmax(timeline.lines[0][1]) > 300
    panel.metric_combo.setCurrentText("Width")
    assert timeline.threshold is None and timeline.unit == "Width (m)"
    timeline.resize(400, 150)
    timeline.grab()  # paints
    asked = []
    panel.seekRequested.connect(asked.append)
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    rect = timeline._plot_rect()
    middle = QPointF(rect.center().x(), rect.center().y())
    press = QMouseEvent(QMouseEvent.Type.MouseButtonPress, middle, middle,
                        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                        Qt.KeyboardModifier.NoModifier)  # fmt: skip
    timeline.mousePressEvent(press)
    assert asked and abs(asked[0] - 5.0) <= 0.5
    timeline.set_cursor(5.0)
    assert timeline.cursor is not None
    timeline.set_cursor(99.0)
    assert timeline.cursor is None
    panel.class_combo.setCurrentIndex(1)
    assert "right 70%" in panel.heat_caption.text()
    panel.clear()
    assert not panel.table.isVisibleTo(panel)


def test_window_offers_ranges_and_says_why_not(app, window):
    window.shape_action.trigger()
    assert window.shape_dock.isVisible()
    panel = window.shape_panel
    labels = [panel.range_combo.itemText(i) for i in range(panel.range_combo.count())]
    assert labels == ["The whole analysis"]
    assert not panel.compute_button.isEnabled()
    assert "Track players first" in panel.status.text()

    # Two periods and a clip; an In mark.
    pts = window.video.index.pts
    for start, end, kind, title in (
        (0, 30, "period", None),
        (40, 80, "period", None),
        (10, 20, "clip", "Corner"),
    ):
        window.annotations.put(
            Event(event_type=kind, title=title, pts_start=int(pts[start]), pts_end=int(pts[end]))
        )
    window.seek(5)
    _until(app, lambda: window.current == 5)
    window.mark_in()
    window._refresh_clips()
    labels = [panel.range_combo.itemText(i) for i in range(panel.range_combo.count())]
    assert labels[:3] == ["All playing time", "Period 1", "Period 2"]
    assert labels[3].startswith("From In (") and labels[3].endswith(") to the playhead")
    assert labels[4] == "Clip: Corner"
    assert panel.range_combo.itemData(1).kwargs == {"period": 1}


def test_window_computes_from_what_it_holds(app, window, monkeypatch):
    """The shape comes from the smoothed positions and the team assignment in memory:
    it waits for the smoothing, and new marks compute it again."""
    from openpitch.core.pitch.smooth import SmoothedTracks
    from openpitch.core.schema.analysis import (
        AnalysisVideo,
        AnalysisWriter,
        Header,
        default_analysis_path,
    )
    from openpitch.core.teams.assign import Segment, TeamAssignment, TrackTeams
    from openpitch.studio.shape import RangeChoice

    index = window.video.index
    path = default_analysis_path(window.video.path, index.content_hash)
    video = AnalysisVideo(
        content_hash=index.content_hash,
        width=64,
        height=48,
        time_base=str(index.time_base),
        frame_count=len(index),
    )
    AnalysisWriter.open(path, Header(video=video, params={"stage": "track"})).close()
    monkeypatch.setattr(window, "_tracked_path", lambda: path)
    monkeypatch.setattr(window, "_shape_reason", lambda: None)
    window.pitch_dims = FULL

    xs = [-30.0, -30.0, -20.0, -20.0, -10.0]
    ys = [-10.0, 10.0, -5.0, 5.0, 0.0]
    tracks = _team(0, xs, ys, end=2.9) + _team(1, [-x for x in xs], ys, end=2.9)

    def assignment(team_of):
        return TeamAssignment(
            classes={},
            tracks={
                t.track_id: TrackTeams(t.track_id, 0, len(index) - 1, 30, 3, [
                    Segment(0, len(index) - 1, team_of(t), "player", 1.0, "manual")
                ])
                for t in tracks
            },
            marks=[],
        )  # fmt: skip

    window.teams = assignment(lambda t: t.team)
    window.shape_action.trigger()
    window._smoothed = None
    window.compute_shape(RangeChoice("The whole analysis"))
    assert "Waits for the positions to be smoothed" in window.shape_panel.status.text()

    window._smooth_ready(SmoothedTracks.of(tracks))  # the smoothing is done
    _until(app, lambda: window._shape_of == path)
    panel = window.shape_panel
    assert panel.status.text().startswith("The whole analysis: ")
    assert panel.table.item(0, 0).text() == "5.0"  # players seen, team 0
    assert panel.timeline.isVisibleTo(panel)

    # A mark moves a player of team 1 to team 0: computed again, at once.
    moved = tracks[5].track_id
    window.teams = assignment(lambda t: 0 if t.track_id == moved else t.team)
    window._shape_teams_changed()
    _until(app, lambda: panel.table.item(0, 0).text() == "6.0")
    assert panel.table.item(0, 1).text() == "4.0"

    window._shape_seek(2.0)
    _until(app, lambda: window.shown is not None and abs(window.current - 60) <= 1)
