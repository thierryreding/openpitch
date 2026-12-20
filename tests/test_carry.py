# SPDX-License-Identifier: GPL-3.0-or-later
"""Carrying a recording's data onto files exported from it (docs/decisions/0026)."""

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.fingerprint import fingerprint
from openpitch.core.pitch.calibration import CameraPose, PitchCalibration
from openpitch.core.pitch.lens import unknown_lens
from openpitch.core.schema import analysis as A
from openpitch.core.schema import colors as C
from openpitch.core.schema import motion as M
from openpitch.core.schema.annotations import (
    PERIOD,
    Annotations,
    Event,
    TeamInfo,
    TeamMark,
    VideoRef,
    View,
    find_annotations,
    teams_at,
    teams_in,
)
from openpitch.core.schema.annotations import (
    annotations_path as ann_path,
)
from openpitch.core.schema.labels import Label, Labels, find_labels
from openpitch.core.schema.labels import locate as labels_locate
from openpitch.core.teams.marks import MarkError, name_team
from openpitch.core.teams.sample import find_colors
from openpitch.core.video import export_clip, load_frame_index
from openpitch.core.video.carry import CarryError, carry, carry_events, mapping
from openpitch.core.video.recode import RecodeSettings, recode
from videogen import VideoSpec, make_video

#: The exported range: frames [30, 60) of 90, on keyframes (GOP 15).
FIRST, END = 30, 60


def _box(frame: int) -> tuple[float, float, float, float]:
    """A box that says which frame it was detected in."""
    return (float(frame % 40), 10.0, float(frame % 40) + 8.0, 30.0)


def _video_info(path, index):
    return A.AnalysisVideo(
        content_hash=index.content_hash,
        path_hint=path.name,
        width=64,
        height=48,
        time_base=str(index.time_base),
        frame_count=len(index),
    )


@pytest.fixture
def recording(tmp_path):
    """A recording with everything: annotations, detections, tracks, colours, labels and
    motion."""
    path = make_video(tmp_path / "day.mp4", VideoSpec(frames=90, gop=15))
    index = load_frame_index(path)
    pts = index.pts_of
    video = _video_info(path, index)

    ann = Annotations.open(
        ann_path(path),
        VideoRef(content_hash=index.content_hash, time_base=str(index.time_base)),
    )
    lens = unknown_lens(64, 48)
    ann.put_view(
        View(
            area=[(4, 40), (60, 40), (50, 20), (14, 20)],
            calibration=PitchCalibration(
                lens=lens, pose=CameraPose(position=(0, -30, 8), rotation=(1.2, 0.1, 0.0))
            ),
            teams=[TeamInfo(id=0, label="Home", color="#ff0000"), TeamInfo(id=1, label="Away")],
        )
    )
    ann.put(Event(event_type=PERIOD, pts_start=pts(0), pts_end=pts(28)))
    ann.put(
        Event(
            event_type=PERIOD,
            pts_start=pts(32),
            pts_end=pts(58),
            # Another team in kit 0, and kit 1 in its own colour (0030).
            teams=[TeamInfo(id=0, label="Home 2"), TeamInfo(id=1, color="#00ff00")],
        )
    )
    ann.put(Event(event_type="goal", pts=pts(40), title="inside"))
    ann.put(Event(event_type="goal", pts=pts(70), title="outside"))
    ann.put(Event(pts_start=pts(20), pts_end=pts(40), title="across the start"))
    ann.put_mark(TeamMark(frame=45, pts=pts(45), bbox=_box(45), team=0))
    ann.put_mark(TeamMark(frame=10, pts=pts(10), bbox=_box(10), team=1))

    periods = [[pts(0), pts(28)], [pts(32), pts(58)]]
    detect = A.Header(
        video=video,
        params={"stage": "detect", "stride": 1, "start": 0, "end": 90, "periods": periods,
                "tiles": {"area": [[4, 40], [60, 40], [50, 20]]}},
    )  # fmt: skip
    detections = A.analysis_path(path)
    with A.AnalysisWriter.open(detections, detect) as w:
        for f in range(90):
            w.write(A.Frame(frame=f, pts=pts(f), detections=[
                A.Detection(cls="person", conf=0.9, bbox=_box(f), foot=(_box(f)[0] + 4, 30.0)),
            ]))  # fmt: skip
    tracked = A.Header(
        video=video,
        params={"stage": "track", "detections": {"file": detections.name, "params": detect.params}},
    )
    tracks = detections.with_name(path.name + ".tracks.analysis.jsonl")
    with A.AnalysisWriter.open(tracks, tracked) as w:
        for f in range(90):
            w.write(A.Frame(frame=f, pts=pts(f), detections=[
                A.Detection(track_id=1, cls="person", conf=0.9, bbox=_box(f)),
            ]))  # fmt: skip

    from openpitch.core.schema.annotations import params_digest

    colors = path.with_name(path.name + ".colors.jsonl")
    header = C.Header(
        video=video,
        detections=C.DetectionRun(file=detections.name, digest=params_digest(detect.params)),
        params={"periods": periods},
    )
    lines = [C.dump_record(header)]
    for f in range(0, 90, 5):
        sample = C.Sample(index=0, bbox=_box(f), colors=[(50.0, 0.0, 0.0, 1.0)], shirt=1.0)
        lines.append(C.dump_record(C.Frame(frame=f, pts=pts(f), samples=[sample])))
    colors.write_text("\n".join(lines) + "\n")

    labels = Labels.open(
        labels_locate(path, index.content_hash),
        VideoRef(content_hash=index.content_hash, time_base=str(index.time_base)),
    )
    labels.put(Label(frame=40, pts=pts(40), cls="ball", bbox=(10, 10, 14, 14)))
    labels.put(Label(frame=5, pts=pts(5), cls="ball", bbox=(10, 10, 14, 14)))
    labels.mark_done(41, pts(41), ["ball"])

    shift = [1, 0, 2, 0, 1, 0, 0, 0, 1]
    motion = M.motion_path(path)
    lines = [M.dump_record(M.Header(video=video))]
    lines.append(M.dump_record(M.Reference(id=0, frame=0, pts=pts(0))))
    for f in range(90):
        lines.append(M.dump_record(M.Motion(frame=f, pts=pts(f), h=shift if f >= 20 else None)))
    motion.write_text("\n".join(lines) + "\n")
    return path, index


def _export(recording, tmp_path):
    path, index = recording
    game = tmp_path / "game.mp4"
    export_clip(path, game, index.pts_of(FIRST), index.pts_of(END), index=index)
    return game


def test_mapping_follows_the_lineage(recording, tmp_path):
    path, index = recording
    game = _export(recording, tmp_path)
    m = mapping(game)
    assert m.source_hash == index.content_hash and m.source_name == path.name
    assert m.shift == index.pts_of(FIRST) * index.time_base
    assert m.scale == (1.0, 1.0)
    assert m.frame(index.pts_of(FIRST + 3), index.time_base) == (3, m.index.pts_of(3))
    assert m.frame(index.pts_of(FIRST - 1), index.time_base) is None
    assert m.frame(index.pts_of(END), index.time_base) is None
    with pytest.raises(CarryError, match="not made from"):
        mapping(game, "opfp1:nothing")
    with pytest.raises(CarryError, match="no lineage"):
        mapping(path)


def test_an_export_carries_everything_of_its_range(recording, tmp_path):
    path, index = recording
    game = _export(recording, tmp_path)
    result = carry(game, path)
    kinds = sorted(f.kind for f in result.files)
    assert kinds == ["annotations", "colours", "detections", "labels", "motion", "tracks"]
    gi = load_frame_index(game)
    h = gi.content_hash

    # Analyses: the range's frames, numbered and timed on the game's timeline.
    found = A.find_analyses(game, h)
    assert [p.name for p in found] == ["game.mp4.analysis.jsonl", "game.mp4.tracks.analysis.jsonl"]
    detections = A.Analysis.load(found[0])
    assert [f.frame for f in detections.frames.values()] == list(range(END - FIRST))
    assert [f.pts for f in detections.frames.values()] == [gi.pts_of(k) for k in range(END - FIRST)]
    assert detections.frames[3].detections[0].bbox == _box(FIRST + 3)
    header = detections.header
    assert header.video.content_hash == h and header.video.frame_count == END - FIRST
    assert header.derived_from.content_hash == index.content_hash
    assert header.derived_from.file == path.name + ".analysis.jsonl"
    assert (header.derived_from.pts_start, header.derived_from.pts_end) == (
        index.pts_of(FIRST),
        index.pts_of(END),
    )
    # Run parameters on the game: its periods, its frames.
    assert header.params["periods"] == [[gi.pts_of(2), gi.pts_of(28)]]
    assert (header.params["start"], header.params["end"]) == (0, END - FIRST)
    tracks = A.Analysis.load(found[1])
    assert tracks.header.params["detections"]["file"] == "game.mp4.analysis.jsonl"
    # Colour samples belong to the carried detection run.
    colors = find_colors(found[1])
    assert colors is not None
    frames = [r for r in C.iter_records(colors) if isinstance(r, C.Frame)]
    assert [f.frame for f in frames] == [0, 5, 10, 15, 20, 25]
    assert frames[1].samples[0].bbox == _box(FIRST + 5)

    # Annotations: the view, the events inside (cut to the range), the marks inside.
    ann = Annotations.load(find_annotations(h, game))
    assert ann.header.derived_from[-1].op == "clip"
    view = ann.view()
    assert view.area == [(4, 40), (60, 40), (50, 20), (14, 20)]
    assert view.calibration.lens.cx == 32 and view.calibration.pose.position == (0, -30, 8)
    # The game falls in the second playing time, which names team 0 on its own and
    # colours team 1 on its own.
    assert [(t.label, t.color) for t in view.teams] == [
        ("Home 2", "#ff0000"),
        ("Away", "#00ff00"),
    ]
    titles = {e.title: e for e in ann.events}
    assert set(titles) == {"inside", "across the start", None}
    assert titles["inside"].pts == gi.pts_of(10)
    assert (titles["across the start"].pts_start, titles["across the start"].pts_end) == (
        gi.pts_of(0),
        gi.pts_of(10),
    )
    (period,) = [e for e in ann.events if e.event_type == PERIOD]
    assert (period.pts_start, period.pts_end) == (gi.pts_of(2), gi.pts_of(28))
    (mark,) = ann.marks
    assert (mark.frame, mark.pts, mark.bbox) == (15, gi.pts_of(15), _box(45))

    # Labels and done frames inside.
    labels = Labels.load(find_labels(h, game))
    assert [(x.frame, x.pts) for x in labels.labels] == [(10, gi.pts_of(10))]
    assert labels.is_done(11, "ball")

    # Motion: the reference before the range moves to the first frame.
    records = list(M.iter_records(M.find_motion(h, game)))
    assert isinstance(records[1], M.Reference) and records[1].frame == 0
    moved = [r for r in records if isinstance(r, M.Motion)]
    assert len(moved) == END - FIRST and moved[0].h is not None
    assert tracks.header.derived_from.file == path.name + ".tracks.analysis.jsonl"


def test_carrying_again_keeps_what_is_there_unless_forced(recording, tmp_path):
    path, _ = recording
    game = _export(recording, tmp_path)
    carry(game, path)
    again = carry(game, path)
    assert again.files == [] and any("exists already" in n for n in again.notes)
    forced = carry(game, path, force=True)
    assert len(forced.files) == 6
    # A person's files are kept under another name, never deleted.
    assert len(list(tmp_path.glob("game.mp4.annotations.jsonl.replaced-*"))) == 1
    assert len(list(tmp_path.glob("game.mp4.labels.jsonl.replaced-*"))) == 1


def test_a_recode_of_an_export_carries_scaled(recording, tmp_path):
    path, index = recording
    game = _export(recording, tmp_path)
    carry(game, path)
    small = tmp_path / "game_small.mp4"
    recode(game, small, RecodeSettings(height=24, encoder="software"))
    m = mapping(small)
    assert m.scale == (0.5, 0.5) and m.source_name == "game.mp4"
    # From the nearest file with data (the game), or from the recording itself.
    for source in (None, index.content_hash):
        result = carry(small, path if source else None, source_hash=source, force=True)
        assert len(result.files) == 6
        h = load_frame_index(small).content_hash
        detections = A.Analysis.load(A.find_analyses(small, h)[0])
        x1, y1, x2, y2 = _box(FIRST + 3)
        assert detections.frames[3].detections[0].bbox == (x1 / 2, y1 / 2, x2 / 2, y2 / 2)
        view = Annotations.load(find_annotations(h, small)).view()
        assert view.area[0] == (2, 20)
        lens = view.calibration.lens
        assert (lens.width, lens.height, lens.cx, lens.cy) == (32, 24, 16, 12)
        # The camera sees the same ground point at the scaled pixel.
        before = PitchCalibration(
            lens=unknown_lens(64, 48),
            pose=CameraPose(position=(0, -30, 8), rotation=(1.2, 0.1, 0.0)),
        ).camera()
        after = view.calibration.camera()
        point = np.array([[3.0, 4.0]])
        assert np.allclose(after.to_image(point)[0], before.to_image(point)[0] / 2)


def test_teams_named_per_playing_time(recording):
    path, index = recording
    ann = Annotations.load(find_annotations(index.content_hash, path))
    pts = index.pts_of
    assert [t.label for t in teams_at(ann, pts(10))] == ["Home", "Away"]
    assert [t.label for t in teams_at(ann, pts(40))] == ["Home 2", "Away"]
    # A range over two playing times keeps the view's names.
    assert [t.label for t in teams_in(ann, pts(10), pts(40))] == ["Home", "Away"]
    named = name_team(path, 1, label="Away 2", period=2, annotations=ann)
    assert [t.label for t in named] == ["Home 2", "Away 2"]
    assert [t.label for t in name_team(path, 0, label="", period=2, annotations=ann)] == [
        "Home",
        "Away 2",
    ]
    with pytest.raises(MarkError, match="no playing time 3"):
        name_team(path, 0, label="x", period=3, annotations=ann)
    # Colours per playing time (0030): the view's elsewhere, an empty one removes it.
    assert [t.color for t in teams_at(ann, pts(10))] == ["#ff0000", None]
    assert [t.color for t in teams_at(ann, pts(40))] == ["#ff0000", "#00ff00"]
    colored = name_team(path, 0, color="#0000FF", period=1, annotations=ann)
    assert [(t.label, t.color) for t in colored] == [("Home", "#0000ff"), ("Away", None)]
    assert [t.color for t in teams_at(ann, pts(40))] == ["#ff0000", "#00ff00"]
    assert [t.color for t in name_team(path, 0, color="", period=1, annotations=ann)] == [
        "#ff0000",
        None,
    ]
    with pytest.raises(MarkError, match="colour"):
        name_team(path, 0, color="green", period=1, annotations=ann)
    # Only playing time has team names.
    with pytest.raises(ValueError, match="only playing time"):
        Event(pts=pts(3), teams=[TeamInfo(id=0, label="x")])


def test_event_teams_round_trip():
    event = Event(event_type=PERIOD, pts_start=0, pts_end=10, teams=[TeamInfo(id=1, label="B2")])
    from openpitch.core.schema.annotations import dump_record, parse_record

    assert parse_record(dump_record(event)) == event
    assert '"teams"' not in dump_record(Event(pts=3))


def test_derived_from_round_trip():
    derived = A.DerivedFrom(
        content_hash="opfp1:ab", file="x.analysis.jsonl", pts_start=1, pts_end=9,
        time_base="1/30",
    )  # fmt: skip
    header = A.Header(
        video=A.AnalysisVideo(
            content_hash="opfp1:cd", width=64, height=48, time_base="1/30", frame_count=8
        ),
        derived_from=derived,
    )
    assert A.parse_record(A.dump_record(header)) == header


def test_clip_cli_exports_a_playing_time_with_its_data(recording, tmp_path):
    path, index = recording
    runner = CliRunner()
    res = runner.invoke(main, ["clip", str(path), "--period", "2", "-o", str(tmp_path / "g.mp4")])
    assert res.exit_code == 0, res.output
    assert "annotations: g.mp4.annotations.jsonl" in res.output
    assert "tracks: g.mp4.tracks.analysis.jsonl" in res.output
    gi = load_frame_index(tmp_path / "g.mp4")
    # Playing time 2 is [32, 58), snapped out to the keyframes at 30 and 60.
    assert len(gi) == END - FIRST
    assert gi.content_hash == fingerprint(tmp_path / "g.mp4")

    res = runner.invoke(main, ["clip", str(path), "0-1", "-o", str(tmp_path / "bare.mp4"),
                               "--no-carry"])  # fmt: skip
    assert res.exit_code == 0 and "annotations" not in res.output
    assert not (tmp_path / "bare.mp4.annotations.jsonl").exists()
    res = runner.invoke(main, ["clip", "--carry", str(tmp_path / "bare.mp4")])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "bare.mp4.annotations.jsonl").exists()

    res = runner.invoke(main, ["clip", str(path), "--period", "3"])
    assert res.exit_code != 0 and "no playing time 3" in res.output
    res = runner.invoke(main, ["clip", str(path), "0-1", "--period", "1"])
    assert res.exit_code != 0 and "one of them" in res.output


def test_teams_name_cli_per_playing_time(recording):
    path, _ = recording
    res = CliRunner().invoke(
        main, ["teams", "name", str(path), "--team", "1", "--label", "B2", "--period", "1"]
    )
    assert res.exit_code == 0, res.output
    assert "team 1: B2" in res.output and "team 0: Home" in res.output


def test_recode_cli_carries_on_request(recording, tmp_path):
    path, _ = recording
    game = _export(recording, tmp_path)
    runner = CliRunner()
    small = tmp_path / "small.mp4"
    args = ["recode", str(game), "--height", "24", "--encoder", "software", "-o", str(small)]
    res = runner.invoke(main, args)
    assert res.exit_code == 0, res.output
    assert not (tmp_path / "small.mp4.annotations.jsonl").exists()
    carry(game, path)
    res = runner.invoke(main, [*args, "--carry", "--force"])
    assert res.exit_code == 0, res.output
    assert "annotations: small.mp4.annotations.jsonl" in res.output
    view = Annotations.load(tmp_path / "small.mp4.annotations.jsonl").view()
    assert view.area[0] == (2, 20)


def _stitched(monkeypatch, steps: dict):
    """Make ``probe`` report a stitch step for the files in ``steps`` (name -> step)."""
    import importlib

    probe_module = importlib.import_module("openpitch.core.video.probe")

    real = probe_module.probe

    def fake(path, *args, **kwargs):
        info = real(path, *args, **kwargs)
        step = steps.get(path.name if hasattr(path, "name") else str(path).rsplit("/", 1)[-1])
        return info if step is None else info.model_copy(update={"provenance": [step]})

    monkeypatch.setattr(probe_module, "probe", fake)


def _stitch_step(
    pts_offset: int,
    offset: float = 41.0,
    left: str = "opfp1:left",
    right: str = "opfp1:right",
    parts: tuple[list[str] | None, list[str] | None] = (None, None),
    geometry: dict | None = None,
):
    from openpitch.core.video.provenance import SourceRef, StepInput, make_step

    def ref(h):
        return SourceRef(content_hash=h, file_name=h, width=64, height=48, time_base="1/1000")

    step = make_step("stitch", Path(left), left, 64, 48, Fraction(1, 1000), pts_offset)
    return step.model_copy(
        update={
            "inputs": [
                StepInput(source=ref(left), parts=parts[0]),
                StepInput(source=ref(right), offset=offset, parts=parts[1]),
            ],
            "geometry": geometry,
        }
    )


def _rig(roll_deg: float = 0.0) -> dict:
    """A stitch's geometry and layout: two cameras 80 degrees apart, the right one
    rolled by ``roll_deg`` about its view direction."""
    import math

    from openpitch.core.stitch.geometry import Lens, StitchGeometry, rotation_matrix
    from openpitch.core.stitch.panorama import make_layout

    lens = Lens(width=640, height=480, focal=300, cx=320, cy=240)
    r = rotation_matrix(np.array([0, math.radians(80), 0])) @ rotation_matrix(
        np.array([0, 0, math.radians(roll_deg)])
    )
    g = StitchGeometry(
        left=lens,
        right=lens,
        rotation=r.tolist(),
        rotation_vector_deg=[0, 80, 0],
        angle_deg=80,
        matches=0,
        inliers=0,
        median_px=0,
        p95_px=0,
    )
    return {"geometry": g.model_dump(mode="json"), "layout": make_layout(g).model_dump(mode="json")}


def test_carry_events_onto_another_stitch(recording, tmp_path, monkeypatch):
    """A panorama stitched again (another crop, starting 0.5 s later on the first
    camera) gets the playing time, clips and teams, moved; nothing placed on pixels."""
    path, index = recording
    again = make_video(tmp_path / "again.mp4", VideoSpec(frames=90, gop=15))
    tb = index.time_base
    half = round(Fraction(1, 2) / tb)
    _stitched(monkeypatch, {"day.mp4": _stitch_step(0), "again.mp4": _stitch_step(500)})
    result = runner_invoke(["carry", str(path), str(again)])
    assert result.exit_code == 0, result.output
    assert "pitch area and calibration" in result.output
    assert "2 team marks" in result.output
    new_index = load_frame_index(again)
    ann = Annotations.load(find_annotations(new_index.content_hash, again))
    periods = sorted((e.pts_start, e.pts_end) for e in ann.events if e.event_type == PERIOD)
    pts = index.pts_of
    assert periods == [(0, pts(28) - half), (pts(32) - half, pts(58) - half)]
    assert ann.view().area is None and ann.view().calibration is None
    assert [t.label for t in ann.view().teams] == ["Home", "Away"]
    assert not ann.marks
    # Not again unless forced; then the old file is set aside.
    assert "exists already" in runner_invoke(["carry", str(path), str(again)]).output
    assert "kept as" in runner_invoke(["carry", str(path), str(again), "--force"]).output


def test_carry_events_needs_the_same_recordings_and_sync(recording, tmp_path, monkeypatch):
    path, _ = recording
    again = make_video(tmp_path / "again.mp4", VideoSpec(frames=30, gop=15))
    _stitched(monkeypatch, {"day.mp4": _stitch_step(0), "again.mp4": _stitch_step(0, 40.0)})
    with pytest.raises(CarryError, match="sync"):
        carry_events(path, again)
    _stitched(
        monkeypatch, {"day.mp4": _stitch_step(0), "again.mp4": _stitch_step(0, left="opfp1:x")}
    )
    with pytest.raises(CarryError, match="other recordings"):
        carry_events(path, again)


def runner_invoke(args):
    return CliRunner().invoke(main, args)


def test_carry_events_moves_the_pitch_area_between_geometries(recording, tmp_path, monkeypatch):
    """With both stitches' geometries known, the pitch area goes across: unchanged for
    the same geometry, moved on the right camera's side for a corrected one."""
    path, _ = recording
    source_area = Annotations.load(find_annotations(load_frame_index(path).content_hash, path))
    area = source_area.view().area
    assert area is not None
    again = make_video(tmp_path / "again.mp4", VideoSpec(frames=60, gop=15))
    same = _rig()
    _stitched(
        monkeypatch,
        {"day.mp4": _stitch_step(0, geometry=same), "again.mp4": _stitch_step(0, geometry=same)},
    )
    result = carry_events(path, again)
    assert "pitch area" in result.files[0].summary
    ann = Annotations.load(find_annotations(load_frame_index(again).content_hash, again))
    assert np.allclose(ann.view().area, area, atol=0.02)
    assert any("calibration is not a panorama" in n for n in result.notes)

    _stitched(
        monkeypatch,
        {
            "day.mp4": _stitch_step(0, geometry=same),
            "again.mp4": _stitch_step(0, geometry=_rig(roll_deg=2.0)),
        },
    )
    carry_events(path, again, force=True)
    ann = Annotations.load(find_annotations(load_frame_index(again).content_hash, again))
    moved = np.array(ann.view().area)
    assert not np.allclose(moved, area, atol=0.05)


def test_moving_points_between_stitches_round_trips():
    from openpitch.core.stitch.geometry import StitchGeometry
    from openpitch.core.stitch.panorama import PanoramaLayout, move_points, panorama_rays

    def side(d):
        return StitchGeometry.model_validate(d["geometry"]), PanoramaLayout.model_validate(
            d["layout"]
        )

    a, b = side(_rig()), side(_rig(roll_deg=2.0))
    rng = np.random.default_rng(0)
    p = rng.uniform([0, 0], [a[1].width, a[1].height], (200, 2))
    assert np.allclose(move_points(a, a, p), p, atol=1e-6)
    q = move_points(a, b, p)
    # Back again through the same camera: where both stitches put a pixel on the same
    # side of their seam (near it, the seams of the two differ).
    same = panorama_rays(*a, p)[0] == panorama_rays(*b, q)[0]
    assert same.mean() > 0.9
    assert np.allclose(move_points(b, a, q)[same], p[same], atol=1e-3)
    # The corrected geometry turns the two halves against each other.
    left_side = p[:, 0] < a[1].width * 0.3
    right_side = p[:, 0] > a[1].width * 0.7
    turn = np.median((q - p)[right_side], axis=0) - np.median((q - p)[left_side], axis=0)
    assert np.linalg.norm(turn) > 2


def test_rejoined_recordings_are_the_same(recording, tmp_path, monkeypatch):
    """A camera's file joined again from the same pieces has another fingerprint but is
    the same recording; without pieces recorded, the other camera is recognised by the
    sync."""
    path, _ = recording
    again = make_video(tmp_path / "again.mp4", VideoSpec(frames=30, gop=15))
    pieces = (["opfp1:a1", "opfp1:a2"], ["opfp1:b1", "opfp1:b2"])
    _stitched(
        monkeypatch,
        {
            "day.mp4": _stitch_step(0, parts=pieces),
            "again.mp4": _stitch_step(0, left="opfp1:L2", right="opfp1:R2", parts=pieces),
        },
    )
    carry_events(path, again)  # no "other recordings"
    _stitched(
        monkeypatch,
        {
            "day.mp4": _stitch_step(0, parts=(pieces[0], None)),
            "again.mp4": _stitch_step(0, left="opfp1:L2", right="opfp1:R2", parts=pieces),
        },
    )
    result = carry_events(path, again, force=True)
    assert any("recognised as the same recording by the sync" in n for n in result.notes)
    _stitched(
        monkeypatch,
        {
            "day.mp4": _stitch_step(0, parts=pieces),
            "again.mp4": _stitch_step(
                0, left="opfp1:L2", right="opfp1:R2", parts=(pieces[0], ["opfp1:other"])
            ),
        },
    )
    with pytest.raises(CarryError, match="other recordings"):
        carry_events(path, again, force=True)
