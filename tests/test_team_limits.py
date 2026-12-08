# SPDX-License-Identifier: GPL-3.0-or-later
"""At most one referee and one goalkeeper per team at once (docs/decisions/0020,
docs/design/pipeline.md, "Team assignment"): conflicts and how they are resolved."""

import numpy as np
from click.testing import CliRunner

from openpitch.core.schema.annotations import TeamMark
from openpitch.core.teams.assign import (
    AssignSpec,
    TeamModel,
    TrackIndex,
    _blocked,
    conflict_moments,
)

FPS = 10.0
FRAMES = 400
#: Colour vectors: two teams, the referee's yellow and a team 1 shirt close to it.
RED = np.array([1.0, 0.0, 0.0])
BLUE = np.array([0.0, 1.0, 0.0])
YELLOW = np.array([0.0, 0.3, 1.0])
CREAM = np.array([0.0, 0.55, 0.85])


def _unit(v):
    return v / np.linalg.norm(v)


def _model(tracks: dict[int, tuple[int, int, np.ndarray]]) -> TeamModel:
    """A model of tracks ``id -> (first, last, colour)``, one box per track, a sample
    every 5 frames."""
    people = {}
    spans = {}
    for f in range(FRAMES):
        on = [t for t, (a, b, _) in tracks.items() if a <= f <= b]
        people[f] = (
            np.arange(len(on), dtype=np.int32),
            np.array(on, np.int64),
            np.array([[10.0 * t, 0, 10.0 * t + 5, 20] for t in on], np.float32).reshape(-1, 4),
        )
    for t, (a, b, _) in tracks.items():
        spans[t] = [a, b, b - a + 1]
    index = TrackIndex(list(range(FRAMES)), people, spans, {f: f * 100 for f in range(FRAMES)})
    model = TeamModel.__new__(TeamModel)
    model.index = index
    model.fps = FPS
    model.ground, model.periods, model.half = {}, [], None
    rng = np.random.default_rng(1)
    model.frames, model.vectors, model.colors = {}, {}, {}
    for t, (a, b, colour) in tracks.items():
        frames = np.arange(a, b + 1, 5)
        noise = rng.normal(0, 0.01, (len(frames), 3))
        model.frames[t] = frames
        model.vectors[t] = np.array([_unit(colour + n) for n in noise])
        model.colors[t] = [[] for _ in frames]
    return model


def _mark(t, frame, team=None, role="referee"):
    return TeamMark(
        frame=frame, pts=frame * 100, bbox=(10.0 * t, 0, 10.0 * t + 5, 20), team=team, role=role
    )


TRACKS = {
    # Team 0 and team 1 players.
    1: (0, FRAMES - 1, RED),
    2: (0, FRAMES - 1, RED),
    3: (0, FRAMES - 1, BLUE),
    4: (0, FRAMES - 1, BLUE),
    # The referee, and a team 1 player in a cream shirt that looks like the referee.
    5: (0, FRAMES - 1, YELLOW),
    6: (100, 250, CREAM),
}


def test_a_second_referee_gets_its_next_class():
    model = _model(TRACKS)
    marks = [_mark(5, 10), _mark(3, 10, team=1, role="player")]
    free = model.assign(marks, AssignSpec(referees=0))
    assert free.at(6, 150).key == "r"
    assert free.conflicts == []

    a = model.assign(marks)
    # The cream shirt is the referee only where the referee is not: never, here.
    assert a.at(5, 150).key == "r"
    assert a.at(6, 150).key == "1"
    assert len(a.conflicts) == 1
    c = a.conflicts[0]
    assert (c.key, c.winner, c.loser, c.given) == ("r", 5, 6, "1")
    assert (c.start, c.end) == (100, 250)


def test_a_mark_keeps_its_class_and_wins():
    model = _model(TRACKS)
    # Marked as the referee: the cream shirt keeps it; the real one, unmarked, gives way
    # while they overlap.
    a = model.assign([_mark(6, 150), _mark(3, 10, team=1, role="player")])
    assert a.at(6, 150).key == "r" and a.at(6, 150).source == "manual"
    assert a.at(5, 150).key != "r"
    assert a.at(5, 50).key == "r" and a.at(5, 300).key == "r"
    assert [(c.winner, c.loser) for c in a.conflicts] == [(6, 5)]


def test_short_overlaps_are_left_alone():
    # A referee track that lingers half a second after the next one starts.
    tracks = {**TRACKS, 5: (0, 205, YELLOW), 7: (200, FRAMES - 1, YELLOW)}
    del tracks[6]
    a = _model(tracks).assign([_mark(5, 10), _mark(3, 10, team=1, role="player")])
    assert a.at(5, 203).key == "r" and a.at(7, 203).key == "r"
    assert a.conflicts == []


def test_three_referees_allowed():
    model = _model(TRACKS)
    a = model.assign([_mark(5, 10), _mark(3, 10, team=1, role="player")], AssignSpec(referees=3))
    assert a.at(6, 150).key == "r"
    assert a.conflicts == []


def test_blocked_spans():
    kept = [(0, 10, 1), (5, 20, 2)]
    assert _blocked(0, 30, kept, 1) == [(0, 10, 1), (11, 20, 2)]
    assert _blocked(0, 30, kept, 2) == [(5, 10, 1)]
    assert _blocked(21, 30, kept, 1) == []


def test_conflict_moments_group_nearby_conflicts():
    from openpitch.core.teams.assign import Conflict

    cs = [Conflict("r", 0, 10, 1, 2, "0"), Conflict("0g", 12, 20, 3, 4, "1")]
    cs.append(Conflict("r", 100, 110, 1, 5, "1"))
    moments = conflict_moments(cs, gap=5)
    assert [(m.start, m.end, len(m.conflicts)) for m in moments] == [(0, 20, 2), (100, 110, 1)]


def test_check_command_lists_moments(monkeypatch, tmp_path):
    from openpitch.cli import main
    from openpitch.core.teams import assign

    model = _model(TRACKS)
    monkeypatch.setattr(assign, "model_for_analysis", lambda *a, **k: model)
    monkeypatch.setattr(
        assign,
        "marks_for_analysis",
        lambda *a: ([_mark(5, 10), _mark(3, 10, team=1, role="player")], [], None),
    )
    from openpitch.core.schema import analysis as schema

    class Header:
        class video:
            fps_nominal = FPS
            time_base = "1/1000"

    monkeypatch.setattr(schema, "read_header", lambda path: Header)
    path = tmp_path / "x.tracks.analysis.jsonl"
    path.write_text("")
    result = CliRunner().invoke(main, ["teams", "check", str(path)])
    assert result.exit_code == 0, result.output
    assert "1 moments, 1 conflicts" in result.output
    assert "0:10.0" in result.output  # frame 100, pts 10000 at 1/1000
    assert "referee: track 5 kept it, track 6 -> team 1" in result.output
    result = CliRunner().invoke(main, ["teams", "check", str(path), "--referees", "3"])
    assert "no conflicts" in result.output
