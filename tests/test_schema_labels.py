# SPDX-License-Identifier: GPL-3.0-or-later
"""The labels file (docs/decisions/0013): records, ball labels, done frames, safety."""

import json
import os

import pytest
from pydantic import ValidationError

from openpitch.core.schema.annotations import VideoRef
from openpitch.core.schema.labels import (
    Delete,
    Done,
    Header,
    Label,
    Labels,
    LabelsError,
    dump_record,
    find_labels,
    labels_path,
    locate,
    open_for_video,
    parse_record,
)
from openpitch.core.video import load_frame_index

VIDEO = VideoRef(content_hash="opfp1:" + "ab" * 32, path_hint="game.mp4", time_base="1/30")


@pytest.mark.parametrize(
    "record",
    [
        Header(video=VIDEO),
        Label(frame=3, pts=3000, cls="ball", bbox=(10, 20, 22, 32)),
        Label(frame=3, pts=3000, cls="ball", bbox=(1, 2, 3, 4), verdict="not", source="verified"),
        Done(frame=3, pts=3000, classes=["ball", "person"], author="me"),
        Delete(id="abc"),
    ],
)
def test_record_round_trip(record):
    line = dump_record(record)
    assert json.loads(line)["type"] == record.type
    assert parse_record(line) == record


def test_boxes_must_have_an_area():
    with pytest.raises(ValidationError):
        Label(frame=0, pts=0, cls="ball", bbox=(10, 10, 10, 20))


def test_ball_labels_done_frames_and_reload(tmp_path):
    path = tmp_path / "game.mp4.labels.jsonl"
    labels = Labels.open(path, VIDEO)
    first = labels.set_ball(10, 10, (100, 100, 112, 112))
    labels.set_ball(10, 10, (104, 100, 116, 112))  # moved: replaces the first
    labels.set_ball(20, 20, None)  # no ball in frame 20
    labels.put(Label(frame=10, pts=10, cls="ball", bbox=(300, 300, 310, 310), verdict="not"))
    labels.mark_done(30, 30, ["person"])
    labels.set_ball(30, 30, (5, 5, 15, 15))  # adds the ball, keeps person

    again = Labels.load(path)
    balls = [label for label in again.at(10, "ball") if label.verdict == "object"]
    assert [b.bbox for b in balls] == [(104, 100, 116, 112)]
    assert again.get(first.id) is None
    assert [b.verdict for b in again.at(10, "ball")] == ["object", "not"]
    assert again.done_frames("ball") == [10, 20, 30]
    assert again.at(20) == []
    assert again.is_done(30, "person") and again.is_done(30, "ball")
    assert balls[0].center == (110, 106) and balls[0].size == 12


def test_torn_last_line_and_another_video(tmp_path):
    path = tmp_path / "x.labels.jsonl"
    labels = Labels.open(path, VIDEO)
    labels.set_ball(1, 1, (0, 0, 10, 10))
    with path.open("ab") as f:
        f.write(b'{"type": "label", "fr')
    again = Labels.load(path)
    assert again.skipped and again.done_frames("ball") == [1]
    again.set_ball(2, 2, None)
    assert Labels.load(path).done_frames("ball") == [1, 2]
    other = VideoRef(content_hash="opfp1:" + "cd" * 32, time_base="1/30")
    with pytest.raises(LabelsError, match="another video"):
        Labels.open(path, other)


def test_location_like_annotations(videos, tmp_path):
    src = tmp_path / "card" / "game.mp4"
    src.parent.mkdir()
    src.write_bytes(videos["regular"].read_bytes())
    index = load_frame_index(src)
    labels = open_for_video(src, index)
    assert labels.path == labels_path(src)
    assert find_labels(index.content_hash, src) == labels.path

    ro = tmp_path / "ro"
    ro.mkdir()
    (ro / "game.mp4").write_bytes(src.read_bytes())
    ro.chmod(0o555)
    try:
        if os.access(ro, os.W_OK):
            pytest.skip("cannot make a read-only folder")
        path = locate(ro / "game.mp4", index.content_hash)
        assert path.parent != ro and path.name.endswith(".labels.jsonl")
    finally:
        ro.chmod(0o755)


def test_labels_reload_before_writing_a_file_changed_on_disk(tmp_path):
    path = tmp_path / "x.labels.jsonl"
    mine = Labels.open(path, VIDEO)
    mine.set_ball(1, 1, (0, 0, 10, 10))
    assert not mine.changed_on_disk()
    theirs = Labels.load(path)
    theirs.set_ball(2, 2, (0, 0, 10, 10))
    assert mine.changed_on_disk()
    mine.set_ball(3, 3, None)
    assert mine.done_frames("ball") == [1, 2, 3]
    assert Labels.load(path).done_frames("ball") == [1, 2, 3]
