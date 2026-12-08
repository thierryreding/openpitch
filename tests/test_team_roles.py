# SPDX-License-Identifier: GPL-3.0-or-later
"""Substitutes per team, marks carried across track breaks (docs/decisions/0030) and
goalkeepers found by position (0031)."""

import numpy as np
from click.testing import CliRunner

from openpitch.core.pitch.model import PitchDims
from openpitch.core.schema.annotations import TeamMark
from openpitch.core.teams.assign import AssignSpec, TrackIndex, _ground
from test_team_limits import BLUE, FRAMES, RED, _mark, _model, _unit

#: A goalkeeper's shirt close to team 1's kit.
TEAL = _unit(np.array([0.0, 1.0, 0.25]))

TEAMS = {
    1: (0, FRAMES - 1, RED),
    2: (0, FRAMES - 1, RED),
    3: (0, FRAMES - 1, BLUE),
    4: (0, FRAMES - 1, BLUE),
}


def _off(model, outside: dict[int, float]) -> None:
    """Feet on the pitch for every track: ``outside[t]`` is the share of its frames off
    the playing area (2 m off), the rest on it."""
    model.ground = {}
    for t, (a, b, _) in model.tracks.items():
        frames = np.arange(a, b + 1)
        off = np.zeros(len(frames))
        off[: int(round(outside.get(t, 0.0) * len(frames)))] = 2.0
        xy = np.column_stack([np.full(len(frames), 10.0 * t), np.zeros(len(frames))])
        model.ground[t] = (frames, xy, off)


def _with(tracks):
    model = _model(tracks)
    model.tracks = tracks
    return model


def test_substitutes_off_the_playing_area():
    tracks = {**TEAMS, 7: (0, FRAMES - 1, RED), 8: (0, FRAMES - 1, RED)}
    model = _with(tracks)
    # 7 waits at the line; 8 takes a throw-in now and then (off a third of the time).
    _off(model, {7: 0.9, 8: 0.3})
    a = model.assign([])
    seg = a.at(7, 10)
    assert (seg.key, seg.source) == ("0s", "position") and seg.confidence > 0.85
    assert a.at(8, 10).key == "0" and a.at(1, 10).key == "0"
    assert a.summary()["substitutes_by_position"] == 1
    # Without a calibrated pitch, only marks make substitutes.
    model.ground = {}
    assert model.assign([]).at(7, 10).key == "0"
    # The test can be turned off.
    _off(model, {7: 0.9})
    assert model.assign([], AssignSpec(sub_margin=0)).at(7, 10).key == "0"


def test_a_substitute_mark_corrects_but_teaches_no_colours():
    model = _with({**TEAMS, 7: (0, FRAMES - 1, RED)})
    mark = _mark(7, 50, team=0, role="substitute")
    a = model.assign([mark])
    assert (a.at(7, 50).key, a.at(7, 50).source) == ("0s", "manual")
    # The other red shirts stay players: "0s" has no prototype pulling them in.
    assert all(a.at(t, 50).key == "0" for t in (1, 2))
    assert a.classes["0s"].marks == 1
    assert a.classes["0"].tracks == 2


def _keeper(break_at=150, restart=160, far=False, second=(None, None)):
    """Team 0's goalkeeper in a shirt close to team 1's (track 8), whose track breaks at
    ``break_at`` and goes on as track 9 (or 30, far away) from ``restart``, where the
    light makes the shirt look like team 1's."""
    on = 30 if far else 9
    tracks = {**TEAMS, 8: (0, break_at, TEAL), on: (restart, FRAMES - 1, BLUE)}
    if second[0] is not None:
        tracks[second[0]] = second[1]
    return _with(tracks), on


def test_a_goalkeeper_mark_carries_across_track_breaks():
    model, on = _keeper()
    mark = _mark(8, 10, team=0, role="goalkeeper")
    a = model.assign([mark])
    assert a.at(8, 10).key == "0g"
    # Without carrying, the colours say team 1; carried, the goalkeeper stays.
    plain = model.assign([mark], AssignSpec(carry_gap=0))
    assert plain.at(on, 200).key == plain.at(3, 200).key  # a blue player
    seg = a.at(on, 200)
    assert (seg.key, seg.source) == ("0g", "carried")
    carried = a.summary()["carried"]
    assert [(c["track_id"], c["key"]) for c in carried] == [(on, "0g")]


def test_a_carry_needs_a_close_restart():
    mark = _mark(8, 10, team=0, role="goalkeeper")
    model, on = _keeper(restart=180)  # 3 s later: another person
    a = model.assign([mark])
    assert a.at(on, 200).key == a.at(3, 200).key
    model, on = _keeper(far=True)  # far away
    a = model.assign([mark])
    assert a.at(on, 200).key == a.at(3, 200).key


def test_a_carry_stops_at_a_mark_and_where_the_class_is_held():
    model, on = _keeper()
    marks = [_mark(8, 10, team=0, role="goalkeeper"), _mark(on, 300, team=1, role="player")]
    a = model.assign(marks)
    assert a.at(on, 300).key == "1" and a.at(on, 300).source == "manual"
    # Another marked goalkeeper of team 0 holds the class then: no carry.
    model, on = _keeper(second=(12, (0, FRAMES - 1, TEAL)))
    marks = [_mark(8, 10, team=0, role="goalkeeper"), _mark(12, 200, team=0, role="goalkeeper")]
    a = model.assign(marks)
    assert a.at(on, 200).source != "carried"


def test_carried_marks_stay_in_their_playing_time():
    model, on = _keeper()
    model.periods = [(0, 155 * 100), (155 * 100, FRAMES * 100)]
    mark = _mark(8, 10, team=0, role="goalkeeper")
    assert model.assign([mark]).at(on, 200).source != "carried"


class _Flat:
    """Pixels to meters: x = u / 10 - 50, y = v / 10 - 30, a still camera."""

    motion = None
    dims = PitchDims()

    def to_pitch(self, points, frame=None):
        p = np.asarray(points, np.float64).reshape(-1, 2)
        return np.column_stack([p[:, 0] / 10 - 50, p[:, 1] / 10 - 30])


def test_ground_projects_every_tracks_feet():
    boxes0 = np.array([[0, 0, 10, 300], [990, 0, 1010, 300]], np.float32)
    people = {
        0: (np.array([0, 1], np.int32), np.array([1, 2]), boxes0),
        1: (np.array([0], np.int32), np.array([1]), np.array([[0, 0, 10, 310]], np.float32)),
    }
    index = TrackIndex([0, 1], people, {1: [0, 1, 2], 2: [0, 0, 1]}, {0: 0, 1: 100})
    ground = _ground(index, _Flat())
    frames, xy, off = ground[1]
    assert frames.tolist() == [0, 1]
    assert np.allclose(xy, [[-49.5, 0.0], [-49.5, 1.0]]) and np.allclose(off, 0)
    frames, xy, off = ground[2]
    # Its feet at x = 50, inside the 105 m pitch (half 52.5).
    assert np.allclose(xy, [[50.0, 0.0]]) and np.allclose(off, 0)


def test_teams_mark_and_name_cli_take_the_new_roles(tmp_path):
    from openpitch.cli import main
    from test_teams import _write, make_match

    video = make_match(tmp_path / "m.mp4")
    analysis = _write(video)
    runner = CliRunner()
    res = runner.invoke(
        main,
        ["teams", "mark", str(video), "--frame", "0", "--track", "1", "--analysis",
         str(analysis), "--team", "0", "--role", "substitute"],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    from openpitch.core.schema.annotations import Annotations, annotations_path

    marks = Annotations.load(annotations_path(video)).marks
    assert [(m.team, m.role) for m in marks] == [(0, "substitute")]
    TeamMark.model_validate(marks[0].model_dump())


def test_a_goalkeeper_mark_holds_where_the_shirt_changes_along_its_track():
    # One track all along; from frame 200 on the light makes the shirt look like
    # team 1's, so the colours split the track there.
    model = _with({**TEAMS, 8: (0, FRAMES - 1, TEAL)})
    later = model.frames[8] >= 200
    noise = np.random.default_rng(2).normal(0, 0.01, (int(later.sum()), 3))
    model.vectors[8][later] = [_unit(BLUE + n) for n in noise]
    mark = _mark(8, 10, team=0, role="goalkeeper")
    plain = model.assign([mark], AssignSpec(carry_gap=0))
    assert plain.at(8, 300).key == plain.at(3, 300).key
    a = model.assign([mark])
    assert (a.at(8, 300).key, a.at(8, 300).source) == ("0g", "carried")
    # A mark later on the track says otherwise: it wins from there.
    a = model.assign([mark, _mark(8, 350, team=1, role="player")])
    assert a.at(8, 360).source == "manual" and a.at(8, 360).key == "1"


#: A 40 x 30 m field: goals at x = -20 (team 0's at the kick-off below) and x = 20.
HALF = (20.0, 15.0)
#: One player of each team marked: red is team 0, blue team 1.
SIDES = [_mark(1, 300, team=0, role="player"), _mark(3, 300, team=1, role="player")]


def _stand(model, at: dict[int, float | tuple[float, float]]) -> None:
    """Feet on the field for every track: ``at[t]`` is x (y 0), or (x, share): at x for
    that share of its frames, at the centre spot for the rest. Unlisted tracks stand in
    their team's half: team 0 at x -8, team 1 at x 8."""
    model.half = HALF
    model.ground = {}
    for t, (a, b, colour) in model.tracks.items():
        frames = np.arange(a, b + 1)
        x, share = at.get(t, (-8.0 if colour is RED else 8.0, 1.0)), 1.0
        if isinstance(x, tuple):
            x, share = x
        xs = np.zeros(len(frames))
        xs[: int(round(share * len(frames)))] = x
        xy = np.column_stack([xs, np.zeros(len(frames))])
        model.ground[t] = (frames, xy, np.zeros(len(frames)))


def test_goalkeepers_found_in_front_of_their_goal():
    # 8 wears a shirt close to team 1's, but stands in front of team 0's goal; 9 is in
    # team 1's colours in front of its own goal; 10 is a blue player who comes back.
    tracks = {**TEAMS, 8: (0, FRAMES - 1, TEAL), 9: (0, FRAMES - 1, BLUE)}
    tracks[10] = (0, FRAMES - 1, BLUE)
    model = _with(tracks)
    _stand(model, {8: -18.0, 9: 19.0, 10: (17.0, 0.5)})
    a = model.assign(SIDES)
    assert (a.at(8, 100).key, a.at(8, 100).source) == ("0g", "position")
    assert (a.at(9, 100).key, a.at(9, 100).source) == ("1g", "position")
    assert a.at(10, 100).key == "1" and a.at(1, 100).key == "0"
    assert a.summary()["goalkeepers_by_position"] == 2
    assert a.summary()["substitutes_by_position"] == 0
    # Behind the line by more than a meter is not the goal zone.
    _stand(model, {8: -22.0, 9: 19.0})
    assert model.assign(SIDES).at(8, 100).key != "0g"
    # Turned off, or without a calibrated pitch: colours only.
    _stand(model, {8: -18.0, 9: 19.0})
    assert model.assign(SIDES, AssignSpec(keeper_share=0)).at(8, 100).source == "auto"
    model.ground, model.half = {}, None
    assert model.assign(SIDES).at(8, 100).source == "auto"


def test_goalkeepers_by_position_need_time_in_the_zone():
    # 9 is in front of team 1's goal for 15 s only (10 fps): a defender, not a keeper.
    tracks = {**TEAMS, 9: (0, 149, BLUE)}
    model = _with(tracks)
    _stand(model, {9: 19.0})
    assert model.assign(SIDES).at(9, 100).key == "1"
    assert model.assign(SIDES, AssignSpec(keeper_min=10)).at(9, 100).key == "1g"


def test_the_ends_come_from_a_goalkeeper_mark_else_the_kick_off():
    tracks = {**TEAMS, 8: (0, FRAMES - 1, TEAL), 9: (0, FRAMES - 1, BLUE)}
    model = _with(tracks)
    # Everyone at the centre spot at the kick-off: it tells no ends.
    _stand(model, {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 8: -18.0, 9: 19.0})
    a = model.assign(SIDES)
    assert a.at(8, 100).key != "0g" and a.at(9, 100).key != "1g"
    # A goalkeeper mark of team 1 at the -x end gives the ends the other way round.
    marks = [_mark(8, 100, team=1, role="goalkeeper")]
    a = model.assign([*SIDES, *marks])
    assert (a.at(8, 100).key, a.at(8, 100).source) == ("1g", "manual")
    assert (a.at(9, 100).key, a.at(9, 100).source) == ("0g", "position")


def test_one_goalkeeper_by_position_per_team_and_marks_first():
    # 8 and 11 both stand in front of team 0's goal; 8 more of the time.
    tracks = {**TEAMS, 8: (0, FRAMES - 1, TEAL), 11: (0, FRAMES - 1, RED)}
    model = _with(tracks)
    _stand(model, {8: -18.0, 11: (-17.0, 0.8)})
    a = model.assign(SIDES)
    assert a.at(8, 100).key == "0g" and a.at(11, 100).key == "0"
    # A marked goalkeeper of team 0 holds the place: 8 keeps its colours' class.
    a = model.assign([*SIDES, _mark(11, 100, team=0, role="goalkeeper")])
    assert a.at(11, 100).key == "0g" and a.at(11, 100).source == "manual"
    assert a.at(8, 100).key != "0g"
