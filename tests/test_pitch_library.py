# SPDX-License-Identifier: GPL-3.0-or-later
"""Measuring a pitch on a map picture, and the pitch library (docs/decisions/0021)."""

import math

import pytest
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.pitch.library import (
    Header,
    LibraryError,
    PitchEntry,
    PitchRemoved,
    dump_record,
    find_pitch,
    library_path,
    load_library,
    map_entry,
    parse_record,
    remove_pitch,
    save_pitch,
)
from openpitch.core.pitch.measure import (
    MeasureError,
    Scale,
    measure_pitch,
    order_corners,
    pitch_dims,
)
from openpitch.core.pitch.model import PitchDims

#: A 64 x 45 m pitch, turned 20 degrees, at 4 px per meter (scale bar: 20 m = 80 px).
TURN = math.radians(20)
PX = 4.0


def _picture(x: float, y: float) -> tuple[float, float]:
    """A point of the pitch (meters, centre origin) in the picture."""
    c, s = math.cos(TURN), math.sin(TURN)
    return 600 + PX * (c * x - s * y), 400 + PX * (s * x + c * y)


CORNERS = [_picture(x, y) for x, y in [(-32, -22.5), (32, -22.5), (32, 22.5), (-32, 22.5)]]
BAR = ((50.0, 750.0), (130.0, 750.0))


def test_measure_a_turned_pitch():
    scale = Scale.from_bar(*BAR, 20)
    assert scale.meters_per_pixel == pytest.approx(0.25)
    # Corners in any order.
    shuffled = [CORNERS[2], CORNERS[0], CORNERS[3], CORNERS[1]]
    m = measure_pitch(shuffled, scale)
    assert m.length == pytest.approx(64)
    assert m.width == pytest.approx(45)
    assert max(abs(a) for a in m.corner_angles) < 1e-6
    assert m.side_mismatch < 1e-6
    assert m.warnings() == []
    # A 1 px click on an 80 px bar: about 1.8% of the length, plus the corners.
    assert 0.9 < m.length_error < 1.5
    assert m.width_error < m.length_error


def test_wrong_corner_warns():
    bad = list(CORNERS)
    bad[2] = (bad[2][0] + 30, bad[2][1])
    m = measure_pitch(bad, Scale.from_bar(*BAR, 20))
    assert any("off square" in w for w in m.warnings())


def test_order_corners_and_errors():
    square = [(0, 0), (10, 10), (10, 0), (0, 10)]
    assert order_corners(square)[0] == (0, 0)
    assert set(order_corners(square)) == set(square)
    with pytest.raises(MeasureError):
        order_corners(square[:3])
    with pytest.raises(MeasureError):
        Scale.from_bar((1, 1), (1, 1), 20)


def test_pitch_dims_scales_markings_of_a_small_pitch():
    full = pitch_dims(100, 64)
    assert full.penalty_width == PitchDims().penalty_width
    small = pitch_dims(40, 25, {"goal_width": 5.0})
    assert small.goal_width == 5.0
    assert small.penalty_width < 25
    assert small.penalty_depth < 20


def test_library_save_replace_remove(tmp_path):
    path = tmp_path / "pitches.jsonl"
    assert load_library(path) == {}
    save_pitch(PitchEntry(name="Ground A", dims=pitch_dims(90, 60)), path)
    save_pitch(PitchEntry(name="b", dims=pitch_dims(60, 40), note="youth"), path)
    save_pitch(PitchEntry(name="ground a", dims=pitch_dims(92, 61)), path)
    entries = load_library(path)
    assert list(entries) == ["b", "ground a"]
    assert find_pitch("GROUND A", path).dims.length == 92
    remove_pitch("Ground a", path)
    assert list(load_library(path)) == ["b"]
    with pytest.raises(LibraryError, match="known: b"):
        find_pitch("ground a", path)
    # Append-only: a header and every record kept.
    lines = path.read_text().splitlines()
    assert len(lines) == 5
    assert parse_record(lines[0]).type == "header"
    # A line cut short at the end (a crash) is skipped.
    with open(path, "a") as f:
        f.write('{"type": "pitch", "na')
    assert list(load_library(path)) == ["b"]


def test_library_round_trip():
    m = measure_pitch(CORNERS, Scale.from_bar(*BAR, 20))
    records = [
        Header(),
        PitchEntry(name="x", dims=PitchDims(), note="n"),
        map_entry("y", m, pitch_dims(m.length, m.width)),
        PitchRemoved(name="x"),
    ]
    for record in records:
        assert parse_record(dump_record(record)) == record


def test_library_lives_in_the_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENPITCH_DATA_DIR", str(tmp_path / "d"))
    assert library_path() == tmp_path / "d" / "pitches.jsonl"
    monkeypatch.setenv("OPENPITCH_PITCHES", str(tmp_path / "p.jsonl"))
    assert library_path() == tmp_path / "p.jsonl"


def _arg(p):
    return f"{p[0]:.2f},{p[1]:.2f}"


def test_cli_measure_save_and_use():
    runner = CliRunner()
    args = ["pitch", "measure", "--scale", f"{_arg(BAR[0])}:{_arg(BAR[1])}=20"]
    for c in CORNERS:
        args += ["-c", _arg(c)]
    goal = (_picture(-32, -2.5), _picture(-32, 2.5))
    args += ["-m", f"goal_width={_arg(goal[0])}:{_arg(goal[1])}", "--save", "Home"]
    result = runner.invoke(main, args)
    assert result.exit_code == 0, result.output
    assert "pitch: 64.0 x 45.0 m" in result.output
    assert "goal_width: 5.00 m" in result.output
    entry = find_pitch("home")
    assert entry.source == "map"
    assert (entry.dims.length, entry.dims.width, entry.dims.goal_width) == (64, 45, 5)

    result = runner.invoke(main, ["pitch", "library", "list"])
    assert "Home: 64 x 45 m" in result.output
    result = runner.invoke(main, ["pitch", "landmarks", "--pitch", "HOME"])
    assert result.exit_code == 0, result.output
    assert "-32.00   -22.50" in result.output
    # The options change a library pitch.
    result = runner.invoke(main, ["pitch", "landmarks", "--pitch", "home", "--width", "42"])
    assert "-32.00   -21.00" in result.output
    result = runner.invoke(main, ["pitch", "landmarks", "--pitch", "nowhere"])
    assert result.exit_code != 0
    assert "no pitch 'nowhere'" in result.output


def test_cli_library_add_remove():
    runner = CliRunner()
    result = runner.invoke(main, ["pitch", "library", "list"])
    assert "no pitches yet" in result.output
    result = runner.invoke(
        main, ["pitch", "library", "add", "Small", "--length", "50", "--width", "30"]
    )
    assert result.exit_code == 0, result.output
    assert find_pitch("small").source == "given"
    result = runner.invoke(main, ["pitch", "library", "add", "Nothing"])
    assert result.exit_code != 0
    result = runner.invoke(main, ["pitch", "library", "remove", "small"])
    assert result.exit_code == 0, result.output
    assert load_library() == {}
    result = runner.invoke(main, ["pitch", "library", "remove", "small"])
    assert result.exit_code != 0


def test_cli_measure_needs_a_scale():
    result = CliRunner().invoke(main, ["pitch", "measure", "-c", "0,0"])
    assert result.exit_code != 0
    assert "scale" in result.output
