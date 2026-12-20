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


def test_markings_drawn_onto_the_picture_and_fitted():
    from openpitch.core.pitch.measure import (
        apply_homography,
        marking_handles,
        marking_value,
        pitch_to_picture,
    )

    m = measure_pitch(CORNERS, Scale.from_bar(*BAR, 20))
    h = pitch_to_picture(list(reversed(CORNERS)), m.length, m.width)
    # Markings are symmetric, so the turned pitch maps exactly whichever corner is first.
    spot = apply_homography(h, [(32 - 11, 0)])[0]
    assert spot == pytest.approx(_picture(21, 0), abs=1e-6) or spot == pytest.approx(
        _picture(-21, 0), abs=1e-6
    )
    corners = apply_homography(h, [(-32, -22.5), (32, 22.5)])
    assert {tuple(round(v, 6) for v in c) for c in corners} <= {
        tuple(round(v, 6) for v in p) for p in CORNERS
    }
    # Each handle gives back its own size; a moved handle gives the new one.
    dims = pitch_dims(m.length, m.width)
    for name, points in marking_handles(dims).items():
        for p in points:
            assert marking_value(name, p, dims) == pytest.approx(getattr(dims, name))
    assert marking_value("penalty_width", (20.0, -21.0), dims) == pytest.approx(42.0)
    assert marking_value("goal_area_depth", (-27.0, 3.0), dims) == pytest.approx(5.0)
    assert marking_value("circle_radius", (3.0, 4.0), dims) == pytest.approx(5.0)
    with pytest.raises(MeasureError):
        marking_value("length", (0, 0), dims)


def test_library_records_markings_fitted_on_the_map(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENPITCH_PITCHES", str(tmp_path / "pitches.jsonl"))
    m = measure_pitch(CORNERS, Scale.from_bar(*BAR, 20))
    dims = pitch_dims(m.length, m.width, {"penalty_width": 30.0})
    save_pitch(map_entry("Club", m, dims, markings=("penalty_width",)))
    entry = find_pitch("club")
    assert entry.dims.penalty_width == 30.0
    assert entry.measurement.markings == ("penalty_width",)
    # Entries written before the field read as no markings fitted.
    old = parse_record(dump_record(map_entry("Old", m, dims)).replace(',"markings":[]', ""))
    assert old.measurement.markings == ()


def test_update_renames_and_edits(tmp_path, monkeypatch):
    from openpitch.core.pitch.library import edited, update_pitch

    monkeypatch.setenv("OPENPITCH_PITCHES", str(tmp_path / "pitches.jsonl"))
    m = measure_pitch(CORNERS, Scale.from_bar(*BAR, 20))
    pic = tmp_path / "map.png"
    entry = map_entry(
        "Club", m, pitch_dims(m.length, m.width), picture=pic, points=((1, 2), (3, 4)),
        bar_meters=20.0,
    )  # fmt: skip
    save_pitch(entry)
    save_pitch(map_entry("Other", m, pitch_dims(m.length, m.width)))
    saved = find_pitch("club")
    assert saved.measurement.picture == "map.png"  # inside the library's folder: relative
    assert saved.measurement.points == ((1.0, 2.0), (3.0, 4.0))
    assert saved.measurement.bar_meters == 20.0

    # Markings typed over keep a map pitch a map pitch; its length makes it given.
    boxes = saved.dims.model_copy(update={"penalty_width": 30.0})
    assert edited(saved, boxes).source == "map"
    longer = saved.dims.model_copy(update={"length": saved.dims.length + 2})
    changed = edited(saved, longer, name=" Club B ", note="")
    assert changed.source == "given" and changed.name == "Club B" and changed.note is None
    assert changed.measurement.points  # can still be measured again

    update_pitch("club", changed)
    assert set(load_library()) == {"Club B", "Other"}
    with pytest.raises(LibraryError, match="already"):
        update_pitch("Club B", changed.model_copy(update={"name": "other"}))
    update_pitch("club b", changed.model_copy(update={"name": "CLUB B"}))  # case only
    assert set(load_library()) == {"CLUB B", "Other"}
    with pytest.raises(LibraryError):
        update_pitch("nowhere", changed)


def test_cli_library_rename(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENPITCH_PITCHES", str(tmp_path / "pitches.jsonl"))
    runner = CliRunner()
    assert runner.invoke(main, ["pitch", "library", "add", "A", "--length", "60"]).exit_code == 0
    result = runner.invoke(main, ["pitch", "library", "rename", "a", "B"])
    assert result.exit_code == 0, result.output
    assert list(load_library()) == ["B"]
    result = runner.invoke(main, ["pitch", "library", "rename", "x", "y"])
    assert result.exit_code != 0 and "no pitch" in result.output


def test_map_pictures_are_kept_with_the_library(tmp_path, monkeypatch):
    from openpitch.core.pitch.library import map_picture, maps_dir, store_map_picture

    monkeypatch.setenv("OPENPITCH_PITCHES", str(tmp_path / "lib" / "pitches.jsonl"))
    original = tmp_path / "Screenshot.PNG"
    original.write_bytes(b"picture")
    copy = store_map_picture(original)
    assert copy.parent == maps_dir() == tmp_path / "lib" / "maps"
    assert copy.suffix == ".png" and copy.read_bytes() == b"picture"
    assert store_map_picture(original) == copy  # kept once
    assert store_map_picture(copy) == copy
    m = measure_pitch(CORNERS, Scale.from_bar(*BAR, 20))
    entry = map_entry("A", m, pitch_dims(m.length, m.width), picture=copy, picture_name="x.png")
    assert entry.measurement.picture == f"maps/{copy.name}"
    assert map_picture(entry) == copy
    # The library and its maps move together.
    moved = tmp_path / "elsewhere"
    (tmp_path / "lib").rename(moved)
    monkeypatch.setenv("OPENPITCH_PITCHES", str(moved / "pitches.jsonl"))
    assert map_picture(entry) == moved / "maps" / copy.name
    copy_gone = map_entry("B", m, pitch_dims(m.length, m.width), picture=tmp_path / "no.png")
    assert map_picture(copy_gone) is None
