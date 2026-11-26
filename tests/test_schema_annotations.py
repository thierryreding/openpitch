# SPDX-License-Identifier: GPL-3.0-or-later
"""The annotations file (docs/decisions/0005): records, superseding, crash safety."""

import json
import os

import pytest
from pydantic import ValidationError

from openpitch.core.pitch.calibration import CalibrationPoint, CameraPose, PitchCalibration
from openpitch.core.pitch.lens import CylinderLens, unknown_lens
from openpitch.core.pitch.model import PitchDims
from openpitch.core.schema.annotations import (
    Annotations,
    AnnotationsError,
    AreaSource,
    Delete,
    Event,
    Header,
    VideoRef,
    View,
    annotations_path,
    dump_record,
    find_annotations,
    open_for_video,
    parse_record,
    pitch_area,
)
from openpitch.core.video import load_frame_index
from openpitch.core.video.provenance import ProvenanceStep, SourceRef

CALIBRATION = PitchCalibration(
    points=[
        CalibrationPoint(name="corner_near_left", image=(10.5, 900.0), pts=3000),
        CalibrationPoint(pitch=(12.0, -3.5), image=(800.0, 600.0)),
    ],
    lens=CylinderLens(
        width=4892, height=1926, layout_width=4892, layout_height=1926, focal=1515.0,
        theta0=-1.6, h0=-0.57,
    ),
    pose=CameraPose(position=(1.0, -40.0, 6.5), rotation=(1.2, 0.1, 0.0)),
)  # fmt: skip

VIDEO = VideoRef(content_hash="opfp1:" + "ab" * 32, path_hint="game.mp4", time_base="1/30000")


@pytest.mark.parametrize(
    "record",
    [
        Header(video=VIDEO),
        Header(
            video=VIDEO,
            derived_from=[
                ProvenanceStep(
                    op="clip",
                    source=SourceRef(
                        content_hash="opfp1:" + "cd" * 32,
                        file_name="raw.mp4",
                        width=3840,
                        height=2160,
                        time_base="1/1000000",
                    ),
                    pts_offset=1234,
                    created_at="2026-11-22T10:00:00+00:00",
                    tool="openpitch 0.1",
                )
            ],
        ),
        Event(pts_start=0, pts_end=3000, title="Corner", tags=["set piece"], note="far post"),
        Event(event_type="goal", pts=9000, author="coach"),
        Delete(id="abc"),
        View(area=[(0.0, 10.5), (100.0, 10.0), (50.0, 80.0)], label="Pitch"),
        View(
            area=[(0.0, 10.5), (100.0, 10.0), (50.0, 80.0)],
            area_from=AreaSource(content_hash="opfp1:" + "cd" * 32, inliers=412, error=0.8),
        ),
        View(id="b"),
        View(pitch=PitchDims(length=60, width=40, penalty_width=24, penalty_depth=12)),
        View(area=[(0, 0), (10, 0), (10, 10)], calibration=CALIBRATION),
        View(calibration=PitchCalibration(lens=unknown_lens(3840, 2160))),
    ],
)
def test_record_round_trip(record):
    line = dump_record(record)
    assert "\n" not in line
    assert json.loads(line)["type"] == record.type
    assert parse_record(line) == record


def test_event_time_must_be_a_point_or_a_span():
    with pytest.raises(ValidationError):
        Event()
    with pytest.raises(ValidationError):
        Event(pts=1, pts_start=0, pts_end=2)
    with pytest.raises(ValidationError):
        Event(pts_start=5)
    with pytest.raises(ValidationError):
        Event(pts_start=5, pts_end=5)
    assert Event(pts_start=0, pts_end=1).is_span and not Event(pts=3).is_span


def test_put_supersedes_and_delete_hides(tmp_path):
    path = tmp_path / "game.mp4.annotations.jsonl"
    a = Annotations.open(path, VIDEO)
    first = a.put(Event(pts_start=0, pts_end=100))
    second = a.put(Event(pts_start=200, pts_end=300))
    a.put(first.model_copy(update={"title": "Kickoff"}))
    a.delete(second.id)

    lines = path.read_text().splitlines()
    assert [json.loads(line)["type"] for line in lines] == [
        "header",
        "event",
        "event",
        "event",
        "delete",
    ]
    again = Annotations.load(path)
    assert [(e.id, e.title) for e in again.events] == [(first.id, "Kickoff")]
    assert [(e.id, e.title) for e in a.events] == [(first.id, "Kickoff")]
    with pytest.raises(KeyError):
        a.delete(second.id)


def test_torn_last_line_is_skipped_and_cut_on_append(tmp_path):
    path = tmp_path / "a.jsonl"
    a = Annotations.open(path, VIDEO)
    kept = a.put(Event(pts_start=0, pts_end=100))
    with path.open("ab") as f:
        f.write(b'{"type":"event","pts_sta')  # crash in the middle of a write

    b = Annotations.load(path)
    assert b.skipped == [3]
    assert [e.id for e in b.events] == [kept.id]
    later = b.put(Event(pts_start=500, pts_end=600))
    c = Annotations.load(path)
    assert [e.id for e in c.events] == [kept.id, later.id]
    assert c.skipped == []


def test_complete_last_line_without_newline_is_kept_on_append(tmp_path):
    path = tmp_path / "a.jsonl"
    a = Annotations.open(path, VIDEO)
    kept = a.put(Event(pts_start=0, pts_end=100))
    path.write_bytes(path.read_bytes().rstrip(b"\n"))  # e.g. saved by an editor

    b = Annotations.load(path)
    assert b.skipped == [] and [e.id for e in b.events] == [kept.id]
    later = b.put(Event(pts_start=500, pts_end=600))
    c = Annotations.load(path)
    assert [e.id for e in c.events] == [kept.id, later.id]


def test_damaged_line_in_the_middle_is_an_error(tmp_path):
    path = tmp_path / "a.jsonl"
    Annotations.open(path, VIDEO).put(Event(pts_start=0, pts_end=100))
    text = path.read_text().splitlines()
    path.write_text("\n".join([text[0], "{nonsense", text[1]]) + "\n")
    with pytest.raises(AnnotationsError, match=":2:"):
        Annotations.load(path)


def test_header_rules(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text(dump_record(Event(pts=1)) + "\n")
    with pytest.raises(AnnotationsError, match="not a header"):
        Annotations.load(path)
    newer = Header(video=VIDEO).model_copy(update={"schema_version": 99})
    path.write_text(dump_record(newer) + "\n")
    with pytest.raises(AnnotationsError, match="newer"):
        Annotations.load(path)


def test_file_of_another_video_is_refused(tmp_path):
    path = tmp_path / "a.jsonl"
    Annotations.open(path, VIDEO)
    other = VIDEO.model_copy(update={"content_hash": "opfp1:" + "00" * 32})
    with pytest.raises(AnnotationsError, match="another video"):
        Annotations.open(path, other)


def test_open_for_video(videos, tmp_path):
    src = tmp_path / "game.mp4"
    src.write_bytes(videos["regular"].read_bytes())
    index = load_frame_index(src)
    a = open_for_video(src, index)
    assert a.path == annotations_path(src) == tmp_path / "game.mp4.annotations.jsonl"
    assert a.header.video.content_hash == index.content_hash
    assert a.header.video.time_base == str(index.time_base)
    assert a.header.video.path_hint == "game.mp4"
    event = a.put(Event(pts_start=index.pts_of(10), pts_end=index.pts_of(20)))
    assert [e.id for e in open_for_video(src, index).events] == [event.id]


def test_locate_falls_back_for_read_only_folders(tmp_path, monkeypatch):
    from openpitch.core.schema.annotations import fallback_path, locate

    folder = tmp_path / "card"
    folder.mkdir()
    video = folder / "game.mp4"
    video.touch()
    h = VIDEO.content_hash
    assert locate(video, h) == folder / "game.mp4.annotations.jsonl"

    writable = {str(folder): False}
    real_access = os.access
    monkeypatch.setattr(
        "openpitch.core.schema.annotations.os.access",
        lambda p, mode: writable.get(str(p), real_access(p, mode)),
    )
    target = locate(video, h)
    assert target == fallback_path(h) and target.is_relative_to(tmp_path / "data")

    # A read-only file next to the video (from another coach) is copied, then edited.
    Annotations.open(folder / "game.mp4.annotations.jsonl", VIDEO).put(Event(pts=5))
    writable[str(folder / "game.mp4.annotations.jsonl")] = False
    copy = locate(video, h)
    assert copy == fallback_path(h)
    assert copy.read_bytes() == (folder / "game.mp4.annotations.jsonl").read_bytes()
    assert locate(video, h) == copy  # the copy wins from now on


def test_views_supersede_and_reload(tmp_path):
    path = tmp_path / "a.annotations.jsonl"
    ann = Annotations.open(path, VIDEO)
    ann.put_view(View(area=[(0, 0), (10, 0), (10, 10)]))
    ann.put_view(View(area=[(0, 0), (20, 0), (20, 20), (0, 20)]))
    ann.put(Event(pts_start=0, pts_end=10))
    again = Annotations.load(path)
    assert len(again.views) == 1 and len(again.view().area) == 4
    assert len(again.events) == 1
    with pytest.raises(ValidationError):
        View(area=[(0, 0), (1, 1)])


def test_update_view_keeps_the_other_fields(tmp_path):
    path = tmp_path / "a.annotations.jsonl"
    ann = Annotations.open(path, VIDEO)
    ann.update_view(area=[(0, 0), (10, 0), (10, 10)])
    ann.update_view(calibration=CALIBRATION, pitch=PitchDims())
    ann.update_view(area=[(0, 0), (20, 0), (20, 20)])
    view = Annotations.load(path).view()
    assert view.area[1] == (20, 0)
    assert view.calibration == CALIBRATION and view.pitch == PitchDims()
    with pytest.raises(ValidationError):
        ann.update_view(area=[(0, 0)])


def test_pitch_area_lookup(tmp_path):
    video = tmp_path / "game.mp4"
    assert find_annotations(VIDEO.content_hash, video) is None
    assert pitch_area(VIDEO.content_hash, video) is None
    ann = Annotations.open(annotations_path(video), VIDEO)
    assert pitch_area(VIDEO.content_hash, video) is None  # no view yet
    ann.put_view(View(area=[(0, 0), (10, 0), (10, 10)]))
    assert pitch_area(VIDEO.content_hash, video) == [(0, 0), (10, 0), (10, 10)]
    assert pitch_area("opfp1:" + "00" * 32, video) is None  # another video


def test_periods(videos, tmp_path):
    from openpitch.core.schema.annotations import (
        PERIOD,
        in_periods,
        period_frames,
        periods,
        periods_for_analysis,
        periods_of,
    )

    src = tmp_path / "game.mp4"
    src.write_bytes(videos["regular"].read_bytes())  # 90 frames
    index = load_frame_index(src)
    ann = open_for_video(src, index)
    assert periods(ann) == [] and in_periods(123, [])
    p = index.pts_of
    ann.put(Event(event_type=PERIOD, pts_start=p(50), pts_end=p(70)))
    ann.put(Event(event_type=PERIOD, pts_start=p(10), pts_end=p(30)))
    ann.put(Event(pts_start=p(0), pts_end=p(5)))  # a clip, not playing time
    ann.put(Event(event_type=PERIOD, pts=p(40)))  # a point: not a period
    spans = periods(ann)
    assert spans == [(p(10), p(30)), (p(50), p(70))]
    assert in_periods(p(10), spans) and not in_periods(p(30), spans)
    assert not in_periods(p(40), spans) and in_periods(p(69), spans)
    assert period_frames(index, spans) == [(10, 30), (50, 70)]
    assert period_frames(index, [(p(10), p(30)), (p(25), p(40))]) == [(10, 40)]
    assert periods_of(index.content_hash, src) == spans

    from openpitch.core.schema.analysis import AnalysisVideo, AnalysisWriter
    from openpitch.core.schema.analysis import Header as AHeader

    video = AnalysisVideo(
        content_hash=index.content_hash, width=64, height=48, time_base="1/30", frame_count=90
    )
    path = tmp_path / "game.mp4.analysis.jsonl"
    AnalysisWriter.open(path, AHeader(video=video, params={"stage": "detect"})).close()
    assert periods_for_analysis(path) == spans


def _suggestion(start, end, stage="whistles", digest="a"):
    from openpitch.core.schema.annotations import PERIOD, Generator, auto_id

    return Event(
        id=auto_id(VIDEO.content_hash, stage, PERIOD, start, end),
        event_type=PERIOD,
        pts_start=start,
        pts_end=end,
        source="auto",
        status="suggested",
        generator=Generator(stage=stage, params=digest),
        confidence=0.6,
    )


def test_seed_suggestions_and_review(tmp_path):
    path = tmp_path / "game.mp4.annotations.jsonl"
    a = Annotations.open(path, VIDEO)
    clip = a.put(Event(pts_start=0, pts_end=50))  # a coach's clip: never touched
    first, second, third = _suggestion(100, 200), _suggestion(300, 400), _suggestion(500, 600)
    result = a.seed([first, second, third], "whistles")
    assert result.added == 3 and a.get(first.id).suggested

    # The same run again: nothing changes, not even a line.
    size = path.stat().st_size
    assert a.seed([first, second, third], "whistles").added == 0
    assert path.stat().st_size == size

    # A person confirms the first, adjusts the second, rejects the third.
    a.confirm(first.id, author="coach")
    a.put(second.model_copy(update={"pts_end": 420, "status": "confirmed"}))
    a.delete(third.id)
    again = Annotations.load(path)
    assert again.get(first.id).status == "confirmed" and again.get(first.id).author == "coach"
    assert third.id in again.rejected

    # A better run: slightly other times, ids change. Reviewed and rejected moments stay
    # as the person left them; an unreviewed suggestion of the old run is replaced.
    unreviewed = _suggestion(700, 800)
    again.seed([unreviewed], "whistles")
    newer = [_suggestion(105, 200), _suggestion(310, 400), _suggestion(505, 600)]
    newer.append(_suggestion(705, 800, digest="b"))
    result = again.seed(newer, "whistles")
    assert (result.added, result.replaced) == (1, 1)
    assert (result.kept_reviewed, result.kept_rejected) == (2, 1)
    final = Annotations.load(path)
    spans = sorted((e.pts_start, e.pts_end, e.status) for e in final.events)
    assert spans == [
        (0, 50, None),
        (100, 200, "confirmed"),
        (300, 420, "confirmed"),
        (705, 800, "suggested"),
    ]
    assert final.get(clip.id) == clip
    # Replaced suggestions are not rejections.
    assert set(final.rejected) == {third.id}


def test_seed_takes_only_suggestions_of_its_stage(tmp_path):
    a = Annotations.open(tmp_path / "game.mp4.annotations.jsonl", VIDEO)
    with pytest.raises(ValueError):
        a.seed([_suggestion(0, 10, stage="goals")], "whistles")
    with pytest.raises(ValueError):
        a.seed([Event(pts_start=0, pts_end=10)], "whistles")
    a.seed([_suggestion(0, 10, stage="goals")], "goals")
    a.seed([_suggestion(20, 30)], "whistles")
    # A run that finds nothing removes its unreviewed suggestions, not another stage's.
    assert a.seed([], "whistles").replaced == 1
    assert [e.generator.stage for e in a.events] == ["goals"]


def test_points_match_within_tolerance(tmp_path):
    from openpitch.core.schema.annotations import Generator, auto_id

    a = Annotations.open(tmp_path / "game.mp4.annotations.jsonl", VIDEO)

    def goal(pts):
        return Event(
            id=auto_id(VIDEO.content_hash, "goals", "goal", pts),
            event_type="goal",
            pts=pts,
            source="auto",
            status="suggested",
            generator=Generator(stage="goals"),
        )

    g = goal(1000)
    a.seed([g], "goals")
    a.delete(g.id)  # rejected
    result = a.seed([goal(1040), goal(5000)], "goals", tolerance=60)
    assert (result.added, result.kept_rejected) == (1, 1)


def test_own_appends_do_not_count_as_changes_on_disk(tmp_path):
    path = tmp_path / "a.jsonl"
    a = Annotations.open(path, VIDEO)
    a.put(Event(pts_start=0, pts_end=100))
    a.put_view(View(area=[(0, 0), (10, 0), (10, 10)]))
    assert not a.changed_on_disk()
    assert not Annotations.load(path).changed_on_disk()


def test_writes_reload_a_file_changed_on_disk_first(tmp_path):
    """Another writer's lines are not lost, and nothing goes into a replaced file."""
    path = tmp_path / "a.jsonl"
    a = Annotations.open(path, VIDEO)
    mine = a.put(Event(pts_start=0, pts_end=100))
    b = Annotations.load(path)
    theirs = b.put(Event(pts_start=200, pts_end=300))
    assert a.changed_on_disk()
    later = a.put(Event(pts_start=400, pts_end=500))
    assert [e.id for e in a.events] == [mine.id, theirs.id, later.id]
    assert [e.id for e in Annotations.load(path).events] == [mine.id, theirs.id, later.id]

    # Replaced by rename (as compacting does): the old inode is never written again.
    old = path.read_bytes()
    tmp = tmp_path / "new.jsonl"
    tmp.write_bytes(old)
    os.replace(tmp, path)
    assert a.changed_on_disk()
    a.delete(mine.id)
    assert not a.changed_on_disk()
    assert [e.id for e in Annotations.load(path).events] == [theirs.id, later.id]


def test_a_file_moved_away_is_not_written(tmp_path):
    path = tmp_path / "a.jsonl"
    a = Annotations.open(path, VIDEO)
    path.rename(tmp_path / "moved.jsonl")
    assert a.changed_on_disk()
    with pytest.raises(OSError, match="moved or deleted"):
        a.put(Event(pts_start=0, pts_end=100))
    assert not path.exists()
