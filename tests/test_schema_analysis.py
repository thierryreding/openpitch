# SPDX-License-Identifier: GPL-3.0-or-later
"""The analysis file (docs/decisions/0003): records, writer, resume."""

import json

import pytest

from openpitch.core.schema.analysis import (
    Analysis,
    AnalysisError,
    AnalysisVideo,
    AnalysisWriter,
    Calibration,
    Crop,
    Detection,
    Frame,
    Header,
    ModelRef,
    PitchModel,
    Point,
    Team,
    View,
    analysis_path,
    dump_record,
    parse_record,
)

VIDEO = AnalysisVideo(
    content_hash="opfp1:" + "ab" * 32,
    path_hint="game.mp4",
    width=3840,
    height=2160,
    time_base="1/30000",
    frame_count=900,
    fps_nominal=30.0,
)
H = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


@pytest.mark.parametrize(
    "record",
    [
        Header(video=VIDEO),
        Header(
            video=VIDEO,
            models=[ModelRef(role="detector", name="yolo26m.pt", version="sha256:1234")],
            source={"camera": "osmo-action-6", "camera_motion": "static"},
            view=View(
                id="a",
                pitch_model=PitchModel(name="soccer", variant="half"),
                crop=Crop(x=0, y=0, w=1920, h=2160),
            ),
            teams=[Team(id=0, label="home", color="#ff0000"), Team(id=1)],
            params={"stride": 2, "tiles": None},
        ),
        Calibration(
            id="c1",
            frame=0,
            pts=0,
            method="manual",
            points=[Point(name="corner", image=(412.5, 300.0), pitch=(0.0, 0.0))],
            homography=H,
            error=0.12,
        ),
        Frame(frame=3, pts=3000),
        Frame(
            frame=4,
            pts=4004,
            homography=H,
            homography_quality=0.9,
            calibration_id="c1",
            detections=[
                Detection(cls="person", conf=0.5, bbox=(1.0, 2.0, 30.5, 80.0)),
                Detection(
                    track_id=7, cls="player", conf=0.9, bbox=(5, 6, 7, 8), foot=(6.0, 8.0), team=1
                ),
            ],
        ),
    ],
)
def test_record_round_trip(record):
    line = dump_record(record)
    assert json.loads(line)["type"] == record.type
    assert parse_record(line) == record


def test_detection_numbers_are_rounded_in_the_file():
    det = Detection(cls="ball", conf=0.123456, bbox=(1.23456, 2.0, 3.0, 4.98765))
    data = json.loads(det.model_dump_json(exclude_none=True))
    assert data == {"cls": "ball", "conf": 0.123, "bbox": [1.2, 2.0, 3.0, 5.0]}


def test_bad_homography_is_refused():
    with pytest.raises(ValueError):
        Frame(frame=0, pts=0, homography=(1.0, 2.0))


def test_writer_resumes_the_same_run(tmp_path):
    path = tmp_path / "a.jsonl"
    header = Header(video=VIDEO, params={"stride": 1})
    with AnalysisWriter.open(path, header) as w:
        assert w.last_frame is None
        w.write(Frame(frame=0, pts=0))
        w.write(Frame(frame=1, pts=1001))
    with path.open("ab") as f:
        f.write(b'{"type":"frame","frame":2,"pt')  # interrupted mid-line

    again = Header(video=VIDEO, params={"stride": 1})  # created later: same run
    with AnalysisWriter.open(path, again) as w:
        assert w.last_frame == 1
        w.write(Frame(frame=2, pts=2002))
    loaded = Analysis.load(path)
    assert sorted(loaded.frames) == [0, 1, 2]
    assert loaded.header.created_at == header.created_at  # the first run's header stays


def test_writer_refuses_another_run(tmp_path):
    path = tmp_path / "a.jsonl"
    AnalysisWriter.open(path, Header(video=VIDEO, params={"stride": 1})).close()
    with pytest.raises(AnalysisError, match="another analysis"):
        AnalysisWriter.open(path, Header(video=VIDEO, params={"stride": 2}))
    with pytest.raises(AnalysisError, match="exists"):
        AnalysisWriter.open(path, Header(video=VIDEO, params={"stride": 1}), resume=False)


def test_load_checks(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text(dump_record(Frame(frame=0, pts=0)) + "\n")
    with pytest.raises(AnalysisError, match="header"):
        Analysis.load(path)
    path.write_text(
        dump_record(Header(video=VIDEO).model_copy(update={"schema_version": 9})) + "\n"
    )
    with pytest.raises(AnalysisError, match="too new"):
        Analysis.load(path)


def test_analysis_path(tmp_path):
    assert analysis_path(tmp_path / "g.mp4").name == "g.mp4.analysis.jsonl"
    assert analysis_path(tmp_path / "g.mp4", "left").name == "g.mp4.left.analysis.jsonl"


def test_same_run_ignores_tuples_against_lists():
    a = Header(video=VIDEO, params={"classes": ("person", "ball")})
    b = parse_record(dump_record(a))
    assert a.same_run(b) and b.same_run(a)


def test_find_analyses(tmp_path):
    from openpitch.core.schema.analysis import find_analyses, read_header

    video = tmp_path / "game [1].mp4"
    video.touch()
    mine = analysis_path(video)
    other_view = analysis_path(video, "left")
    for path in (mine, other_view):
        AnalysisWriter.open(path, Header(video=VIDEO)).close()
    stranger = tmp_path / "game [1].mp4.old.analysis.jsonl"
    other = VIDEO.model_copy(update={"content_hash": "opfp1:" + "00" * 32})
    AnalysisWriter.open(stranger, Header(video=other)).close()
    (tmp_path / "game [1].mp4.broken.analysis.jsonl").write_text("nonsense\n")
    assert find_analyses(video, VIDEO.content_hash) == [mine, other_view]
    assert read_header(tmp_path / "game [1].mp4.broken.analysis.jsonl") is None


def test_default_path_falls_back_for_read_only_folders(tmp_path, monkeypatch):
    from openpitch.core.schema.analysis import default_analysis_path, find_analyses

    folder = tmp_path / "card"
    folder.mkdir()
    video = folder / "g.mp4"
    video.touch()
    assert default_analysis_path(video, VIDEO.content_hash) == analysis_path(video)
    monkeypatch.setattr("openpitch.core.schema.analysis.os.access", lambda p, mode: False)
    path = default_analysis_path(video, VIDEO.content_hash, "left")
    assert path.is_relative_to(tmp_path / "data") and path.name.endswith(".left.analysis.jsonl")
    AnalysisWriter.open(path, Header(video=VIDEO)).close()
    assert find_analyses(video, VIDEO.content_hash) == [path]


def test_interpolated_is_written_only_when_true():
    det = Detection(cls="ball", conf=0.2, bbox=(1.0, 2.0, 3.0, 4.0))
    assert "interpolated" not in json.loads(det.model_dump_json(exclude_none=True))
    filled = det.model_copy(update={"track_id": 1, "interpolated": True})
    frame = Frame(frame=2, pts=2002, detections=[det, filled])
    line = dump_record(frame)
    assert json.loads(line)["detections"][1]["interpolated"] is True
    back = parse_record(line)
    assert back == frame
    assert [d.interpolated for d in back.detections] == [False, True]
    # Files written before the field existed load as detected.
    old = parse_record(
        '{"type":"frame","frame":0,"pts":0,'
        '"detections":[{"cls":"ball","conf":0.5,"bbox":[0,0,1,1]}]}'
    )
    assert old.detections[0].interpolated is False


def test_header_stride_of_detections_and_tracks():
    assert Header(video=VIDEO).stride == 1
    assert Header(video=VIDEO, params={"stage": "detect", "stride": 2}).stride == 2
    # A tracks file keeps the stride of the detections it was built from.
    nested = {"stage": "track", "detections": {"file": "x", "params": {"stride": 3}}}
    assert Header(video=VIDEO, params=nested).stride == 3
    assert Header(video=VIDEO, params={"stage": "track", "detections": "x"}).stride == 1
