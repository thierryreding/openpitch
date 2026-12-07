# SPDX-License-Identifier: GPL-3.0-or-later
"""Studio: boxes in team colours and marking who someone is (docs/decisions/0020), on
Qt's offscreen platform."""

import os
import time

import pytest

pytest.importorskip("PySide6")

from openpitch.core.schema.annotations import Annotations, annotations_path  # noqa: E402
from openpitch.core.teams.sample import sample_colors  # noqa: E402
from test_teams import KIT_OF, _boxes, _write, make_match  # noqa: E402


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
def window(app, tmp_path):
    from openpitch.studio.window import MainWindow

    video = make_match(tmp_path / "match.mp4")
    sample_colors(_write(video))
    w = MainWindow(hwaccel=None)
    w.resize(1000, 700)
    w.show()
    w.open(video)
    _until(app, lambda: w.video is not None and w.view.image is not None)
    _until(app, lambda: w.teams is not None)
    yield w
    w.close()


def test_boxes_in_team_colours_and_marking(app, window, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    colors = window.view.team_colors
    assert len(colors) == len(KIT_OF)
    reds, stripes = colors[:4], colors[4:8]
    assert len(set(reds)) == 1 and len(set(stripes)) == 1 and reds[0] != stripes[0]
    assert colors[8] == colors[9]  # goalkeeper and referee: other, until marked
    window.view.grab()  # paints the boxes in their colours

    assert window.mark_teams_action.isEnabled()
    window.mark_teams_action.trigger()
    assert window.marking_teams and window.view.marking_teams
    monkeypatch.setattr(type(window), "_choose_class", lambda self, d, current, marked: "r")
    x1, y1, x2, y2 = _boxes(0)[9]
    window.view.grab()
    QTest.mouseClick(
        window.view,
        Qt.MouseButton.LeftButton,
        pos=window.view.to_widget((x1 + x2) / 2, (y1 + y2) / 2).toPoint(),
    )
    app.processEvents()
    marks = Annotations.load(annotations_path(window.video.path)).marks
    assert [(m.role, m.frame) for m in marks] == [("referee", 0)]
    assert window.teams.at(10, 0).key == "r"
    assert window.view.team_colors[9] != window.view.team_colors[8]

    # Removing the mark brings the colours back.
    monkeypatch.setattr(type(window), "_choose_class", lambda self, d, current, marked: "remove")
    QTest.mouseClick(
        window.view,
        Qt.MouseButton.LeftButton,
        pos=window.view.to_widget((x1 + x2) / 2, (y1 + y2) / 2).toPoint(),
    )
    app.processEvents()
    assert Annotations.load(annotations_path(window.video.path)).marks == []
    assert window.teams.at(10, 0).key == "o"

    window.cancel_mark()
    assert not window.marking_teams


def test_a_team_drawn_in_one_players_shirt_colour(app, window, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from openpitch.core.teams.assign import track_color

    window.mark_teams_action.trigger()
    x1, y1, x2, y2 = _boxes(0)[0]  # a player of a team
    person = window._person_at((x1 + x2) / 2, (y1 + y2) / 2, 0)
    key = window.teams.at(person.track_id, 0).key
    assert key in ("0", "1")
    offered = []

    def choose(self, d, current, marked):
        offered.append(current)
        return "color"

    monkeypatch.setattr(type(window), "_choose_class", choose)
    window.view.grab()
    QTest.mouseClick(
        window.view,
        Qt.MouseButton.LeftButton,
        pos=window.view.to_widget((x1 + x2) / 2, (y1 + y2) / 2).toPoint(),
    )
    app.processEvents()
    assert offered == [key]
    expected = track_color(window.team_model, person.track_id)
    view = Annotations.load(annotations_path(window.video.path)).view()
    assert {t.id: t.color for t in view.teams}[int(key)] == expected
    assert window.view.team_colors[0] == expected
    assert Annotations.load(annotations_path(window.video.path)).marks == []
    window.cancel_mark()


def test_substitutes_are_named_and_drawn_faded(app, window):
    assert window._class_name("0s") == window._class_name("0") + " substitute"
    team, sub = window._class_color("0"), window._class_color("0s")
    assert sub != team and sub.startswith("#") and len(sub) == 7


def test_next_team_conflict_seeks_to_it(app, window):
    from openpitch.core.teams.assign import Conflict

    window.teams.conflicts = [Conflict("r", 20, 30, 1, 2, "0"), Conflict("0g", 200, 210, 3, 4, "1")]
    window._update_enabled()
    assert window.next_conflict_action.isEnabled()
    window.seek(0)
    assert window.next_team_conflict()
    assert window.current == 20
    assert "conflict 1 of 2" in window.statusBar().currentMessage()
    assert window.next_team_conflict()
    assert window.current == 200
    assert window.next_team_conflict()  # around again
    assert window.current == 20
    window.teams.conflicts = []
    assert not window.next_team_conflict()


def test_name_teams_for_the_whole_video_or_one_playing_time(app, window, monkeypatch):
    from openpitch.core.schema.annotations import PERIOD, Event
    from openpitch.studio import teams as studio_teams

    index = window.video.index
    n = len(index)
    window.annotations.put(
        Event(event_type=PERIOD, pts_start=index.pts_of(n // 2), pts_end=index.pts_of(n - 1))
    )
    typed = {}

    def run(dialog):
        if typed.get("period"):
            dialog.game.setChecked(True)
        assert dialog.colors[0].isEnabled()
        dialog.names[0].setText(typed["name"])
        if "color" in typed:
            dialog.colors[1].setText(typed["color"])
        return True

    monkeypatch.setattr(studio_teams.TeamNamesDialog, "exec", run)
    assert window.name_teams_action.isEnabled()

    typed.update(name="Blue")
    window.name_teams()
    assert window._class_name("0") == "Blue"

    window.seek(n // 2 + 1)
    assert window._period_at_cursor() == 1
    typed.update(name="Blue 2", period=True)
    window.name_teams()
    assert window._class_name("0") == "Blue 2"
    window.seek(1)  # outside the playing time: the whole video's name
    assert window._class_name("0") == "Blue"

    # A colour for the game only (0030): team 1 in the game's kit there.
    window.seek(n // 2 + 1)
    typed.update(name="Blue 2", color="#00ff00")
    window.name_teams()
    assert window._class_color("1") == "#00ff00"
    window.seek(1)
    assert window._class_color("1") != "#00ff00"
    assert window._class_name("0") == "Blue"

    # Picking a shirt colour in the game colours the game, which has its own entry.
    window.seek(n // 2 + 1)
    x1, y1, x2, y2 = _boxes(0)[4]
    person = window._person_at((x1 + x2) / 2, (y1 + y2) / 2, 0)
    key = window.teams.at(person.track_id, 0).key
    window._team_color_from(person, key)
    from openpitch.core.schema.annotations import period_events

    own = {t.id: t.color for t in period_events(window.annotations)[0].teams}
    if key == "1":
        assert own[1] not in (None, "#00ff00")
    else:  # team 0's game entry has its own name: the game gets the colour
        assert own[0] is not None
