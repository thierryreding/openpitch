# SPDX-License-Identifier: GPL-3.0-or-later
"""Listing the files of videos (docs/decisions/0018)."""

import json
import os
from contextlib import contextmanager

import pytest
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.data.status import status
from openpitch.core.datadir import data_dir
from openpitch.core.fingerprint import fingerprint
from openpitch.core.schema import analysis, motion
from openpitch.core.schema.annotations import (
    Annotations,
    Event,
    VideoRef,
    annotations_path,
)
from openpitch.core.schema.annotations import fallback_path as annotations_fallback
from openpitch.core.video import load_frame_index
from openpitch.core.video.index import index_cache_path
from openpitch.core.video.join import join
from test_join import _recorded


def ref(video) -> VideoRef:
    return VideoRef(content_hash=fingerprint(video), path_hint=video.name, time_base="1/30")


def analysis_file(path, video, stage="detect", frames=3):
    header = analysis.Header(
        video=analysis.AnalysisVideo(
            content_hash=fingerprint(video),
            path_hint=video.name,
            width=64,
            height=48,
            time_base="1/30",
            frame_count=frames,
        ),
        params={"stage": stage},
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [analysis.dump_record(header)]
    lines += [
        json.dumps({"type": "frame", "frame": i, "pts": i, "detections": []}) for i in range(frames)
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


def motion_file(path, video):
    header = motion.Header(
        video=analysis.AnalysisVideo(
            content_hash=fingerprint(video),
            path_hint=video.name,
            width=64,
            height=48,
            time_base="1/30",
            frame_count=3,
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(motion.dump_record(header) + "\n")
    return path


@contextmanager
def read_only(folder):
    folder.chmod(0o555)
    try:
        if os.access(folder, os.W_OK):
            pytest.skip("cannot make a read-only folder (root?)")
        yield
    finally:
        folder.chmod(0o755)


def by_kind(video_data, kind, where=None):
    return [f for f in video_data.files if f.kind == kind and (where is None or f.where == where)]


def test_status_lists_files_beside_and_in_the_data_directory(videos, tmp_path):
    folder = tmp_path / "card"
    folder.mkdir()
    video = folder / "game.mp4"
    video.write_bytes(videos["regular"].read_bytes())
    load_frame_index(video)  # a frame index in the cache
    data_copy = annotations_fallback(fingerprint(video))
    data_copy.parent.mkdir(parents=True)
    a = Annotations.open(data_copy, ref(video))
    clip = a.put(Event(pts_start=0, pts_end=100))
    # The file next to the video was copied before the last edit: behind.
    annotations_path(video).write_bytes(data_copy.read_bytes())
    a.put(clip.model_copy(update={"title": "moved"}))
    analysis_file(folder / "game.mp4.analysis.jsonl", video)
    analysis_file(folder / "game.mp4.tracks.analysis.jsonl", video, stage="track")
    analysis_file(folder / "game.mp4x.analysis.jsonl", video)  # another video's name
    motion_file(folder / "game.mp4.motion.jsonl", video)
    motion_file(data_dir() / "motion" / f"{data_copy.name.split('.')[0]}.motion.jsonl", video)

    result = status([tmp_path])
    (v,) = result.videos
    assert v.writable and v.content_hash == fingerprint(video)
    beside, data = by_kind(v, "annotations", "beside")[0], by_kind(v, "annotations", "data")[0]
    assert data.in_use and data.lines == 3 and data.history == 1 and data.movable
    assert not beside.in_use and beside.stale == "behind"
    runs = sorted(f.run for f in by_kind(v, "analysis"))
    assert runs == ["detect", "track"]
    assert not any(f.cleanable for f in by_kind(v, "analysis"))
    unused = by_kind(v, "motion", "data")[0]
    assert unused.cleanable and not unused.in_use
    assert by_kind(v, "motion", "beside")[0].in_use
    index = by_kind(v, "frame-index")[0]
    assert index.where == "cache" and index.path == str(index_cache_path(v.content_hash))
    assert not index.cleanable
    assert result.cleanable() == [unused]

    with read_only(folder):
        (v,) = status([video]).videos
        data = by_kind(v, "annotations", "data")[0]
        assert not v.writable and not data.movable
        assert "read-only" in " ".join(data.notes)


def test_conflicting_copies_and_files_of_videos_elsewhere(videos, tmp_path):
    video = tmp_path / "game.mp4"
    video.write_bytes(videos["regular"].read_bytes())
    data_copy = annotations_fallback(fingerprint(video))
    data_copy.parent.mkdir(parents=True)
    Annotations.open(data_copy, ref(video)).put(Event(pts_start=0, pts_end=100))
    Annotations.open(annotations_path(video), ref(video)).put(Event(pts_start=5, pts_end=9))
    stranger = annotations_fallback("opfp1:" + "ee" * 32)
    Annotations.open(stranger, VideoRef(content_hash="opfp1:" + "ee" * 32, time_base="1/30"))
    (data_dir() / "annotations" / "notes.txt").write_text("not ours")

    result = status([tmp_path])
    (v,) = result.videos
    beside = by_kind(v, "annotations", "beside")[0]
    data = by_kind(v, "annotations", "data")[0]
    assert beside.stale == "conflict" and not data.movable
    assert [f.path for f in result.elsewhere] == [str(stranger)]
    assert result.elsewhere[0].notes == ["video not found here"]
    assert result.cleanable() == []


def test_parts_of_a_joined_file_need_no_machine_output(tmp_path):
    parts = [_recorded(tmp_path / "A1.MP4", 0.0), _recorded(tmp_path / "A2.MP4", 4.0)]
    joined = tmp_path / "A1_joined.MP4"
    join(parts, joined, proxy=False)
    for part in parts:
        analysis_file(part.with_name(part.name + ".analysis.jsonl"), part)
        load_frame_index(part)
        Annotations.open(annotations_path(part), ref(part)).put(Event(pts_start=0, pts_end=9))
    analysis_file(joined.with_name(joined.name + ".analysis.jsonl"), joined)

    result = status([tmp_path])
    by_video = {os.path.basename(v.video): v for v in result.videos}
    assert by_video["A1.MP4"].joined_into == str(joined)
    assert by_video[joined.name].joined_into is None
    clean = result.cleanable()
    assert {(os.path.basename(f.path), f.kind) for f in clean if f.where == "beside"} == {
        ("A1.MP4.analysis.jsonl", "analysis"),
        ("A2.MP4.analysis.jsonl", "analysis"),
    }
    assert sum(f.kind == "frame-index" for f in clean) == 2
    assert not any(f.user for f in clean)
    assert all(f.kind != "annotations" for f in clean)

    # Without the joined file among the paths, nothing of the parts is cleaned.
    assert status(parts).cleanable() == []


def test_status_command(videos, tmp_path):
    video = tmp_path / "game.mp4"
    video.write_bytes(videos["regular"].read_bytes())
    a = Annotations.open(annotations_path(video), ref(video))
    clip = a.put(Event(pts_start=0, pts_end=100))
    a.put(clip.model_copy(update={"title": "x"}))
    result = CliRunner().invoke(main, ["data", "status", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "game.mp4.annotations.jsonl" in result.output
    assert "3 lines, 1 history" in result.output
    assert "1 lines of history" in result.output
    result = CliRunner().invoke(main, ["data", "status", "--json", str(video)])
    assert json.loads(result.output)["videos"][0]["files"][0]["kind"] == "annotations"
