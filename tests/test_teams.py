# SPDX-License-Identifier: GPL-3.0-or-later
"""Team assignment from shirt colours (docs/decisions/0020): colours, the samples file,
sampling a synthetic video, the assignment with and without marks, and the commands."""

import csv
import io
import json

import numpy as np
import pytest
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.data.compact import compact
from openpitch.core.schema import colors as colors_schema
from openpitch.core.schema.analysis import (
    AnalysisVideo,
    AnalysisWriter,
    Detection,
    Frame,
    Header,
)
from openpitch.core.schema.annotations import (
    Annotations,
    TeamMark,
    VideoRef,
    annotations_path,
    dump_record,
    parse_record,
)
from openpitch.core.teams.assign import teams_for_analysis
from openpitch.core.teams.colors import (
    embed,
    lab_hex,
    lab_to_rgb,
    occluded,
    rgb_to_lab,
    shirt_colors,
)
from openpitch.core.teams.marks import add_mark, name_team, remove_mark
from openpitch.core.teams.sample import colors_path, find_colors, plan_frames, sample_colors
from openpitch.core.video import load_frame_index
from videogen import make_rgb_video

GRASS = (60, 120, 50)
SKIN = (220, 180, 150)
#: Shirt patterns: one colour, or two in vertical stripes.
KITS = {
    "red": [(200, 30, 30)],
    "stripes": [(235, 235, 235), (40, 60, 160)],
    "yellow": [(230, 210, 40)],
    "black": [(20, 20, 20)],
}


def _person(img, box, kit, shorts=(30, 30, 30)):
    x1, y1, x2, y2 = (int(v) for v in box)
    h = y2 - y1
    img[y1 : y1 + h * 15 // 100, x1 + (x2 - x1) // 3 : x2 - (x2 - x1) // 3] = SKIN  # head
    top, bottom = y1 + h * 15 // 100, y1 + h * 55 // 100
    colours = KITS[kit]
    for x in range(x1, x2):
        img[top:bottom, x] = colours[(x // 4) % len(colours)]
    img[bottom : y1 + h * 70 // 100, x1:x2] = shorts
    img[y1 + h * 70 // 100 : y2, x1 + 2 : x1 + 6] = SKIN  # legs
    img[y1 + h * 70 // 100 : y2, x2 - 6 : x2 - 2] = SKIN


def _grass(h, w, rng):
    img = np.empty((h, w, 3), np.float64)
    img[:] = GRASS
    img += rng.normal(0, 6, (h, w, 1))
    return np.clip(img, 0, 255).astype(np.uint8)


# -- the scene: 4 red, 4 striped, a yellow goalkeeper, a black referee ---------------------------

KIT_OF = ["red"] * 4 + ["stripes"] * 4 + ["yellow", "black"]
FRAMES = 240
SWITCH = 120
W, H = 640, 360


def _boxes(frame: int) -> list[tuple[float, float, float, float]]:
    out = []
    for p in range(len(KIT_OF)):
        x = 20 + p * 60 + 10 * np.sin(frame / 20 + p)
        y = 80 + (p % 3) * 90
        out.append((float(x), float(y), float(x + 26), float(y + 64)))
    return out


def _track_of(person: int, frame: int, renumber: int = 0) -> int:
    """Track ids: one per person, except that after ``SWITCH`` the tracker swapped:
    track 3 (a red player) goes on with a striped player (person 6), and red person 2
    gets a new track 50."""
    t = person + 1
    if frame >= SWITCH:
        if person == 6:
            t = 3
        elif person == 2:
            t = 50
    return t + renumber


@pytest.fixture(scope="module")
def match(tmp_path_factory):
    return make_match(tmp_path_factory.mktemp("teams") / "match.mp4")


def make_match(path):
    """The synthetic match video at ``path``."""
    rng = np.random.default_rng(3)

    def frames():
        for f in range(FRAMES):
            img = _grass(H, W, rng)
            for box, kit in zip(_boxes(f), KIT_OF, strict=True):
                _person(img, box, kit)
            yield img

    return make_rgb_video(path, frames(), fps=30, gop=15)


def _write(video, renumber=0, name="match.mp4.tracks.analysis.jsonl"):
    index = load_frame_index(video)
    vid = AnalysisVideo(
        content_hash=index.content_hash,
        path_hint=video.name,
        width=W,
        height=H,
        time_base=str(index.time_base),
        frame_count=len(index),
        fps_nominal=30.0,
    )
    detect = {"stage": "detect", "stride": 1}
    header = Header(
        video=vid,
        params={
            "stage": "track",
            "renumber": renumber,
            "detections": {"file": "match.mp4.analysis.jsonl", "params": detect},
        },
    )
    path = video.with_name(name)
    if path.exists():
        path.unlink()
    with AnalysisWriter.open(path, header) as w:
        for f in range(FRAMES):
            dets = [
                Detection(track_id=_track_of(p, f, renumber), cls="person", conf=0.9, bbox=b)
                for p, b in enumerate(_boxes(f))
            ]
            w.write(Frame(frame=f, pts=index.pts_of(f), detections=dets))
    return path


@pytest.fixture(scope="module")
def tracked(match):
    path = _write(match)
    sample_colors(path, spec=None)
    return path


# -- colours -------------------------------------------------------------------------------------


def test_lab_conversion():
    white, black = rgb_to_lab(np.array([[255, 255, 255], [0, 0, 0]], np.uint8))
    assert white == pytest.approx([100, 0, 0], abs=0.05)
    assert black == pytest.approx([0, 0, 0], abs=0.05)
    rgb = np.array([[0.8, 0.2, 0.1], [0.1, 0.5, 0.9]])
    assert lab_to_rgb(rgb_to_lab(rgb)) == pytest.approx(rgb, abs=1e-6)
    assert lab_hex(rgb_to_lab(np.array([255, 0, 0], np.uint8))) == "#ff0000"


def test_shirt_colors_drop_the_grass_and_find_stripes():
    rng = np.random.default_rng(0)
    img = _grass(120, 120, rng)
    box = (40, 20, 70, 100)
    _person(img, box, "stripes")
    colours, share = shirt_colors(img, box)
    assert share > 0.9
    labs = [c[:3] for c in colours if c[3] > 0.2]
    assert len(labs) == 2
    light = max(labs, key=lambda c: c[0])
    assert light[0] > 85
    # A box much wider than the person: the grass beside the shirt is dropped.
    img2 = _grass(120, 120, rng)
    _person(img2, (50, 20, 70, 100), "red")
    colours, share = shirt_colors(img2, (30, 20, 80, 100))
    assert share < 0.9
    assert colours[0][1] > 40  # red: large a*


def test_occluded_by_someone_in_front():
    boxes = np.array([[0, 0, 20, 60], [2, 10, 22, 70], [100, 0, 120, 60]], float)
    assert occluded(boxes).tolist() == [True, False, False]


def test_embedding_is_a_unit_vector_close_for_close_colours():
    a = embed([(50, 60, 40, 1.0)])
    b = embed([(52, 58, 42, 1.0)])
    c = embed([(90, 0, 0, 1.0)])
    assert np.linalg.norm(a) == pytest.approx(1.0)
    assert np.linalg.norm(a - b) < 0.2 < np.linalg.norm(a - c)


# -- files ---------------------------------------------------------------------------------------


def test_colors_records_round_trip():
    sample = colors_schema.Sample(
        index=2, bbox=(1, 2, 3, 4), colors=[(50.123, 1.0, -2.0, 0.6), (90, 0, 0, 0.4)], shirt=0.8
    )
    frame = colors_schema.Frame(frame=30, pts=1000, samples=[sample])
    back = colors_schema.parse_record(colors_schema.dump_record(frame))
    assert back.samples[0].colors[0] == pytest.approx((50.1, 1.0, -2.0, 0.6))
    video = AnalysisVideo(
        content_hash="opfp1:x", width=4, height=4, time_base="1/30", frame_count=1
    )
    header = colors_schema.Header(
        video=video, detections=colors_schema.DetectionRun(file="a.analysis.jsonl", digest="d")
    )
    assert colors_schema.parse_record(colors_schema.dump_record(header)) == header
    assert colors_schema.colors_name("x.mp4.analysis.jsonl") == "x.mp4.colors.jsonl"


def test_team_mark_round_trip_and_validation():
    mark = TeamMark(frame=3, pts=90, bbox=(1, 2, 3, 4), team=1, role="goalkeeper")
    assert parse_record(dump_record(mark)) == mark
    with pytest.raises(ValueError):
        TeamMark(frame=3, pts=90, bbox=(1, 2, 3, 4), role="player")
    with pytest.raises(ValueError):
        TeamMark(frame=3, pts=90, bbox=(1, 2, 3, 4), team=0, role="referee")


def test_marks_in_annotations_load_delete_and_compact(tmp_path):
    path = tmp_path / "v.mp4.annotations.jsonl"
    a = Annotations.open(path, VideoRef(content_hash="opfp1:x", time_base="1/30"))
    m1 = a.put_mark(TeamMark(frame=3, pts=90, bbox=(1, 2, 3, 4), team=0))
    m2 = a.put_mark(TeamMark(frame=5, pts=150, bbox=(1, 2, 3, 4), role="referee"))
    a.put_mark(m1.model_copy(update={"team": 1}))
    a.delete_mark(m2.id)
    a.update_view(teams=[{"id": 0, "label": "Home", "color": "#ff0000"}])
    loaded = Annotations.load(path)
    assert [(m.id, m.team) for m in loaded.marks] == [(m1.id, 1)]
    assert loaded.view().teams[0].label == "Home"
    compact(path, backup=False)
    again = Annotations.load(path)
    assert [(m.id, m.team) for m in again.marks] == [(m1.id, 1)]
    assert len(path.read_text().splitlines()) == 3


# -- sampling ------------------------------------------------------------------------------------


def test_plan_frames_takes_keyframes_or_the_next_analyzed_frame():
    analyzed = [(f, f * 10) for f in range(1, 100, 2)]  # stride 2, odd frames
    plan = plan_frames(analyzed, np.array([0, 30, 60, 90]), 1 / 300, every=0.0)
    assert plan == [(1, 0), (31, 30), (61, 60), (91, 90)]
    # At most one per second: 30 frames are 1 s at 300 pts/s and 10 pts/frame.
    plan = plan_frames(analyzed, np.arange(0, 100, 10), 1 / 300, every=1.0)
    assert [f for f, _ in plan] == [1, 31, 61, 91]
    plan = plan_frames(analyzed, np.array([0, 30, 60, 90]), 1 / 300, 0.0, periods=[(300, 700)])
    assert [f for f, _ in plan] == [31, 61]


def test_sample_decodes_keyframes_and_resumes(match, tracked):
    path = find_colors(tracked)
    assert path == colors_path(tracked) == match.with_name("match.mp4.colors.jsonl")
    loaded = colors_schema.Colors.load(path)
    assert sorted(loaded.frames) == list(range(0, FRAMES, 30))  # one keyframe per second
    first = loaded.frames[0]
    assert len(first.samples) == len(KIT_OF)
    again = sample_colors(tracked)
    assert again.decoded == 0 and again.frames == len(loaded.frames)


# -- assignment ----------------------------------------------------------------------------------


def _people_of(assignment, frame):
    """Class key per person at ``frame``."""
    return [assignment.at(_track_of(p, frame), frame).key for p in range(len(KIT_OF))]


def test_automatic_clusters_find_the_teams_and_split_a_switched_track(tracked):
    a = teams_for_analysis(tracked, marks=[])
    early = _people_of(a, 30)
    late = _people_of(a, FRAMES - 10)
    for keys in (early, late):
        reds, stripes = keys[:4], keys[4:8]
        assert len(set(reds)) == 1 and len(set(stripes)) == 1
        assert {reds[0], stripes[0]} == {"0", "1"}
        # Goalkeeper and referee are unlike both teams: other, until marked.
        assert keys[8:] == ["o", "o"]
    switched = a.tracks[3]
    assert len(switched.segments) == 2
    assert switched.segments[0].key != switched.segments[1].key
    assert switched.segments[0].end == pytest.approx(SWITCH, abs=30)
    assert a.classes[early[0]].color is not None


def test_marks_seed_name_and_correct(match, tracked):
    index = load_frame_index(match)
    boxes = _boxes(60)

    def mark(person, team, role="player"):
        return TeamMark(frame=60, pts=index.pts_of(60), bbox=boxes[person], team=team, role=role)

    marks = [mark(0, 1), mark(5, 0), mark(8, 0, "goalkeeper"), mark(9, None, "referee")]
    a = teams_for_analysis(tracked, marks=marks)
    keys = _people_of(a, 30)
    # The marks name the teams: red is team 1 because a red player was marked so.
    assert keys == ["1"] * 4 + ["0"] * 4 + ["0g", "r"]
    assert all(m.track_id is not None for m in a.marks)
    # A correction wins against the colours on its segment only.
    wrong = [*marks, mark(1, 0)]
    b = teams_for_analysis(tracked, marks=wrong)
    assert b.at(2, 60).key == "0" and b.at(2, 60).source == "manual"
    assert b.at(1, 60).key == "1"


def test_marks_survive_tracking_again(match, tracked):
    index = load_frame_index(match)
    marks = [
        TeamMark(frame=60, pts=index.pts_of(60), bbox=_boxes(60)[0], team=1),
        TeamMark(frame=60, pts=index.pts_of(60), bbox=_boxes(60)[9], role="referee"),
    ]
    other = _write(match, renumber=100, name="match.mp4.other.tracks.analysis.jsonl")
    # The same detection run: the samples are reused, not made again.
    assert find_colors(other) == find_colors(tracked)
    a = teams_for_analysis(other, marks=marks)
    assert a.at(_track_of(0, 30, 100), 30).key == "1"
    assert a.at(_track_of(9, 30, 100), 30).key == "r"


# -- commands ------------------------------------------------------------------------------------


def test_commands(match, tracked, tmp_path):
    runner = CliRunner()
    result = runner.invoke(
        main,
        ["teams", "mark", str(match), "--frame", "61", "--track", "1"]
        + ["--analysis", str(tracked), "--team", "0"],
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(
        main,
        ["teams", "mark", str(match), "--frame", "60", "--box"]
        + [",".join(str(v) for v in _boxes(60)[9]), "--role", "referee"],
    )
    assert result.exit_code == 0, result.output
    result = runner.invoke(
        main, ["teams", "name", str(match), "--team", "0", "--label", "Home", "--color", "#AA0000"]
    )
    assert result.exit_code == 0, result.output
    assert "Home #aa0000" in result.output

    result = runner.invoke(main, ["teams", "show", str(tracked), "--json"])
    assert result.exit_code == 0, result.output
    summary = json.loads(result.output)
    keys = {c["key"]: c for c in summary["classes"]}
    assert keys["0"]["marks"] == 1 and keys["r"]["marks"] == 1
    assert all(m["track_id"] is not None for m in summary["marks"])
    out = tmp_path / "teams.csv"
    result = runner.invoke(main, ["teams", "show", str(tracked), "--csv", str(out)])
    assert result.exit_code == 0, result.output
    rows = list(csv.DictReader(io.StringIO(out.read_text())))
    track1 = [r for r in rows if r["track_id"] == "1"]
    assert track1[0]["team"] == "0" and track1[0]["source"] == "manual"

    annotations = Annotations.load(annotations_path(match))
    referee = next(m for m in annotations.marks if m.role == "referee")
    result = runner.invoke(main, ["teams", "unmark", str(match), referee.id[:6]])
    assert result.exit_code == 0, result.output
    assert len(Annotations.load(annotations_path(match)).marks) == 1
    # Clean up for other tests of this module.
    remove_mark(match, annotations.marks[0].id)
    annotations_path(match).unlink()


def test_add_mark_replaces_a_mark_on_the_same_box(match, tmp_path):
    index = load_frame_index(match)
    box = _boxes(30)[0]
    a = Annotations.open(
        tmp_path / "x.annotations.jsonl",
        VideoRef(content_hash=index.content_hash, time_base=str(index.time_base)),
    )
    first = add_mark(match, frame=30, pts=0, bbox=box, team=0, annotations=a)
    second = add_mark(match, frame=30, pts=0, bbox=box, team=1, annotations=a)
    assert first.id == second.id and [m.team for m in a.marks] == [1]
    teams = name_team(match, 1, color="#00ff00", annotations=a)
    assert [(t.id, t.color) for t in teams] == [(1, "#00ff00")]


def test_positions_take_the_team_and_role(match, tracked):
    from openpitch.core.pitch.project import Position, positions

    class Flat:
        """A stand-in projector: every detection at the origin."""

        def frame(self, record):
            return [
                Position(
                    record.frame, record.pts, d.track_id, d.cls, d.team, 0.0, 0.0, False, False
                )
                for d in record.detections
            ]

    index = load_frame_index(match)
    referee = TeamMark(frame=60, pts=index.pts_of(60), bbox=_boxes(60)[9], role="referee")
    teams = teams_for_analysis(tracked, marks=[referee])
    rows = [p for p in positions(tracked, Flat(), teams=teams) if p.frame == 30]
    assert rows[9].role == "referee" and rows[9].team is None
    assert {rows[0].team, rows[5].team} == {0, 1}
    assert rows[0].role == "player"
