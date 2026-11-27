# SPDX-License-Identifier: GPL-3.0-or-later
"""The team shape over a time range, and ``openpitch shape`` (docs/decisions/0023)."""

import csv
import struct
import zlib
from fractions import Fraction

import numpy as np
import pytest
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.pitch.model import PitchDims
from openpitch.core.pitch.project import save_calibration
from openpitch.core.pitch.shape import (
    ShapeSpec,
    grid,
    heat_image,
    ranges_for_analysis,
    team_shape,
    write_png,
)
from openpitch.core.pitch.smooth import SmoothTrack
from openpitch.core.schema.analysis import (
    AnalysisVideo,
    AnalysisWriter,
    Detection,
    Frame,
    Header,
    analysis_path,
)
from openpitch.core.schema.annotations import Event, open_for_video
from openpitch.core.teams.assign import Segment
from openpitch.core.video import load_frame_index
from test_pitch_positions import DIMS, LENS, _pixel, _points

FULL = PitchDims()


def _track(xy, start=0.0, end=10.0, team=0, role="player", track_id=0, step=0.1):
    t = np.arange(start, end + 1e-9, step)
    p = np.tile(np.asarray(xy, float), (len(t), 1))
    return SmoothTrack(track_id, "player", team, role, t, p, p, np.zeros_like(p),
                       np.ones(len(t), bool))  # fmt: skip


def _team(team, xs, ys, **kw):
    return [
        _track((x, y), team=team, track_id=100 * team + i, **kw)
        for i, (x, y) in enumerate(zip(xs, ys, strict=True))
    ]


def test_grid_weighs_every_instant_the_same():
    assert np.allclose(grid([(0.0, 1.0), (5.0, 5.5)], 0.25), [0, 0.25, 0.5, 0.75, 5, 5.25])
    assert len(grid([], 0.2)) == 0


def test_shape_of_two_teams_and_their_goalkeepers():
    # Team 0: ten players in its own (left) half, 30 m wide and 20 m deep.
    xs = np.repeat([-30.0, -20.0, -10.0], [4, 3, 3])
    ys = np.concatenate([np.linspace(-15, 15, 4), np.linspace(-10, 10, 3), [-5, 0, 5.0]])
    tracks = _team(0, xs, ys)
    tracks += _team(1, -xs, ys)  # team 1 mirrored on the right
    tracks.append(_track((-50.0, 0.0), team=0, role="goalkeeper", track_id=50))
    tracks.append(_track((50.0, 0.0), team=1, role="goalkeeper", track_id=150))
    # Someone of team 0 along the far touchline beyond the margin: left out.
    tracks.append(_track((0.0, 40.0), team=0, track_id=60))
    result = team_shape(tracks, FULL, [(0.0, 10.0)], ShapeSpec(step=0.5))
    assert len(result.times) == 20
    s0 = result.series[0].summary()
    assert s0["instants"] == 20
    assert s0["centroid_x"] == pytest.approx(xs.mean())
    assert s0["centroid_y"] == pytest.approx(ys.mean())
    # Ten players: the outermost at each side are left out of the extent.
    assert s0["depth"] == pytest.approx(20.0)  # -30 .. -10 (two at each end remain)
    assert s0["width"] == pytest.approx(20.0)  # -15 and 15 dropped: -10 .. 10 remain
    assert result.series[1].summary()["centroid_x"] == pytest.approx(-xs.mean())
    # The goalkeeper is not in the shape: the depth would be 40 m otherwise.
    g0 = result.classes["0g"]
    assert g0.thirds == (1.0, 0.0, 0.0) and g0.seconds == pytest.approx(10.0)
    assert result.defends == {0: "left", 1: "right"}
    p0 = result.classes["0"]
    assert p0.seconds == pytest.approx(10 * 10.0)  # ten players, 10 s each
    # Thirds of 35 m: -30 and -20 in the left third, -10 in the middle.
    assert p0.thirds == pytest.approx((0.7, 0.3, 0.0))
    assert result.classes["1"].thirds == pytest.approx((0.0, 0.3, 0.7))
    # Heatmap: person-seconds per cell, all of it on the pitch.
    assert p0.heat.shape == (68, 105)
    assert p0.heat.sum() == pytest.approx(100.0)
    ix = int((-30.0 + 52.5) // 1.0)
    iy = int((-15.0 + 34.0) // 1.0)
    assert p0.heat[iy, ix] == pytest.approx(10.0)


def test_few_players_give_no_shape_and_gaps_do_not_count():
    tracks = _team(0, [0.0, 10.0, 20.0], [0.0, 0.0, 0.0])  # three: below min_players
    tracks += _team(1, [0.0] * 5, [0.0, 1, 2, 3, 4], start=0.0, end=4.0)
    tracks += _team(1, [0.0] * 5, [0.0, 2, 4, 6, 8], start=6.0, end=10.0)
    result = team_shape(tracks, FULL, [(0.0, 10.0)], ShapeSpec(step=1.0))
    assert result.series[0].summary()["instants"] == 0
    assert np.isnan(result.series[0].width).all()
    w = result.series[1].width
    assert np.allclose(w[:5], 4.0) and np.isnan(w[5]) and np.allclose(w[6:], 8.0)
    assert result.series[1].summary()["width"] == pytest.approx((5 * 4 + 4 * 8) / 9)
    assert result.defends == {0: None, 1: None}


def test_heatmap_png_is_a_valid_picture(tmp_path):
    result = team_shape(_team(0, [-30.0] * 4, [0, 1, 2, 3.0]), FULL, [(0.0, 2.0)])
    image = heat_image(result.classes["0"].heat, FULL, 1.0, scale=4)
    assert image.shape == (int((68 + 4) * 4), int((105 + 4) * 4), 3)
    # The cell with time is the darkest blue; the empty pitch is white with grey lines.
    u = int((-30 + 52.5 + 2) * 4)  # cells start at -52.5: x = -30 is in [-30.5, -29.5)
    v = int((34 + 2 - 0.5) * 4)
    assert tuple(image[v, u]) == (0x0E, 0x3D, 0x7E)
    assert tuple(image[10, 10]) == (255, 255, 255)
    path = write_png(image, tmp_path / "heat.png")
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", data[16:24])
    assert (width, height) == (image.shape[1], image.shape[0])
    # IDAT: one filter byte per row, then the RGB pixels.
    size = struct.unpack(">I", data[33:37])[0]
    raw = zlib.decompress(data[41 : 41 + size])
    rows = np.frombuffer(raw, np.uint8).reshape(height, width * 3 + 1)
    assert np.array_equal(rows[:, 1:].reshape(image.shape), image)


# -- an analysis on the pitch ----------------------------------------------------------------


@pytest.fixture
def video(videos, tmp_path):
    path = tmp_path / "game.mp4"
    path.write_bytes(videos["regular"].read_bytes())
    return path


#: People of the analysis: track id -> (team, role, position).
PEOPLE = {
    **{i: (0, "player", (-20.0 + 3 * (i % 3), -10.0 + 5 * i)) for i in range(5)},
    **{10 + i: (1, "player", (12.0 + 3 * (i % 3), -10.0 + 5 * i)) for i in range(5)},
    20: (0, "goalkeeper", (-27.0, 0.0)),
    21: (1, "goalkeeper", (27.0, 0.0)),
}


def _analysis(video, seconds=20.0, fps=5.0):
    index = load_frame_index(video)
    tb = Fraction(index.time_base)
    header = Header(
        video=AnalysisVideo(
            content_hash=index.content_hash,
            path_hint=video.name,
            width=64,
            height=48,
            time_base=str(index.time_base),
            frame_count=len(index),
        ),
        params={"stage": "track"},
    )
    path = analysis_path(video)
    rng = np.random.default_rng(0)
    with AnalysisWriter.open(path, header) as w:
        for frame in range(int(seconds * fps)):
            dets = []
            for track_id, (_, _, xy) in PEOPLE.items():
                x, y = _pixel(xy)
                jitter = rng.normal(0, 0.05, 2)  # a little pixel noise
                dets.append(
                    Detection(
                        track_id=track_id,
                        cls="player",
                        conf=0.9,
                        bbox=(x - 1 + jitter[0], y - 4, x + 1 + jitter[0], y + jitter[1]),
                    )
                )
            pts = int(round(frame / fps / tb))
            w.write(Frame(frame=frame, pts=pts, detections=dets))
    return path, tb


class _Teams:
    def at(self, track_id, frame):
        team, role, _ = PEOPLE[track_id]
        return Segment(0, 10**9, team, role, 1.0, "manual")


@pytest.fixture
def teams(monkeypatch):
    import openpitch.core.teams.assign as assign
    import openpitch.core.teams.sample as sample

    monkeypatch.setattr(sample, "find_colors", lambda analysis: analysis)
    monkeypatch.setattr(assign, "teams_for_analysis", lambda analysis: _Teams())


def test_ranges_come_from_periods_clips_and_seconds(video):
    analysis, tb = _analysis(video, seconds=1.0)
    assert ranges_for_analysis(analysis)[0] == [(-np.inf, np.inf)]
    annotations = open_for_video(video, load_frame_index(video))
    s = 1 / tb
    annotations.put(Event(event_type="period", pts_start=int(2 * s), pts_end=int(8 * s)))
    annotations.put(Event(event_type="period", pts_start=int(10 * s), pts_end=int(16 * s)))
    annotations.put(Event(title="press", pts_start=int(4 * s), pts_end=int(6 * s)))
    ranges, what = ranges_for_analysis(analysis)
    assert np.allclose(ranges, [(2.0, 8.0), (10.0, 16.0)]) and what == "2 periods"
    assert np.allclose(ranges_for_analysis(analysis, period=2)[0], [(10.0, 16.0)])
    assert np.allclose(ranges_for_analysis(analysis, clip="press")[0], [(4.0, 6.0)])
    cut = ranges_for_analysis(analysis, start=5.0, end=12.0)[0]
    assert np.allclose(cut, [(5.0, 8.0), (10.0, 12.0)])
    with pytest.raises(ValueError, match="no period 3"):
        ranges_for_analysis(analysis, period=3)
    with pytest.raises(ValueError, match="no clip"):
        ranges_for_analysis(analysis, clip="nothing")
    with pytest.raises(ValueError, match="empty"):
        ranges_for_analysis(analysis, start=8.5, end=9.5)


def test_shape_command_writes_csv_and_png(video, teams, tmp_path):
    save_calibration(video, _points(), LENS, DIMS)
    analysis, _ = _analysis(video)
    out = tmp_path / "out" / "half"
    result = CliRunner().invoke(main, ["shape", str(analysis), "-o", str(out), "--to", "10"])
    assert result.exit_code == 0, result.output
    assert "the whole analysis, the start to 0:10.0: 10 s" in result.output
    assert "defends left" in result.output
    with open(f"{out}.summary.csv", newline="") as f:
        summary = {row["class"]: row for row in csv.DictReader(f)}
    assert set(summary) == {"0", "1", "0g", "1g"}
    p0 = summary["0"]
    xs = [xy[0] for team, role, xy in PEOPLE.values() if (team, role) == (0, "player")]
    assert float(p0["centroid_x"]) == pytest.approx(np.mean(xs), abs=0.5)
    assert float(p0["centroid_y"]) == pytest.approx(0.0, abs=0.5)
    assert float(p0["width"]) == pytest.approx(20.0, abs=1.0)  # five players: no trim
    assert float(p0["depth"]) == pytest.approx(6.0, abs=1.0)
    assert float(p0["person_seconds"]) == pytest.approx(50.0, abs=1.5)
    assert p0["defends"] == "left" and float(p0["defensive"]) == pytest.approx(1.0)
    assert summary["1"]["defends"] == "right" and float(summary["1"]["attacking"]) == 0.0
    assert summary["0g"]["width"] == ""  # goalkeepers have no shape
    with open(f"{out}.series.csv", newline="") as f:
        series = list(csv.DictReader(f))
    assert len(series) == 2 * 50  # 10 s every 0.2 s, two teams
    assert {r["players"] for r in series} == {"5"}
    with open(f"{out}.heat.csv", newline="") as f:
        heat = list(csv.DictReader(f))
    total = sum(float(r["seconds"]) for r in heat if r["class"] == "0")
    assert total == pytest.approx(50.0, abs=1.5)
    for key in ("0", "1", "0g", "1g"):
        assert (tmp_path / "out" / f"half.{key}.png").read_bytes()[:4] == b"\x89PNG"
    result = CliRunner().invoke(main, ["shape", str(analysis), "--period", "1"])
    assert result.exit_code != 0 and "no period 1" in result.output


def test_shape_command_needs_a_calibration(video, teams):
    analysis, _ = _analysis(video, seconds=1.0)
    result = CliRunner().invoke(main, ["shape", str(analysis), "--no-png"])
    assert result.exit_code != 0 and "no pitch calibration" in result.output


def test_hull_area_and_spread():
    from openpitch.core.pitch.shape import hull_area

    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [5, 5]], float)
    assert hull_area(square) == pytest.approx(100.0)
    assert hull_area(square[:2]) == 0.0
    assert hull_area(np.array([[0, 0], [1, 1], [2, 2.0]])) == 0.0  # on a line

    # Team 0: 8 players on a 20 x 20 m square's corners and edge midpoints, and one
    # far off (left out as the furthest); team 1 bunched in a 4 x 4 m square.
    corners = [(-20, -10), (0, -10), (0, 10), (-20, 10), (-10, -10), (0, 0), (-10, 10), (-20, 0)]
    tracks = _team(0, [c[0] for c in corners] + [30.0], [c[1] for c in corners] + [30.0])
    tracks += _team(1, [10, 14, 14, 10.0], [0, 0, 4, 4.0])
    result = team_shape(tracks, FULL, [(0.0, 10.0)], ShapeSpec(step=1.0))
    s0, s1 = result.series[0].summary(), result.series[1].summary()
    assert s0["hull"] == pytest.approx(400.0) and s0["small"] == 0.0
    assert s1["hull"] == pytest.approx(16.0) and s1["small"] == 1.0
    assert s1["spread"] == pytest.approx(np.hypot(2, 2))
