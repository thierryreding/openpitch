# SPDX-License-Identifier: GPL-3.0-or-later
"""Moving data directory copies back and cleaning up (docs/decisions/0018)."""

import os
from pathlib import Path

from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.data.compact import loaded_state
from openpitch.core.data.status import DataFile, status
from openpitch.core.data.tidy import clean, movable_for, move_back
from openpitch.core.fingerprint import fingerprint
from openpitch.core.schema.annotations import (
    Annotations,
    Event,
    annotations_path,
    find_annotations,
    locate,
)
from openpitch.core.schema.annotations import fallback_path as annotations_fallback
from openpitch.core.schema.labels import Labels
from openpitch.core.video import load_frame_index
from openpitch.core.video.join import join
from test_data_status import analysis_file, motion_file, read_only, ref
from test_join import _recorded


def _video(videos, folder):
    folder.mkdir(exist_ok=True)
    video = folder / "game.mp4"
    video.write_bytes(videos["regular"].read_bytes())
    return video


def _annotated_on_read_only_card(videos, tmp_path):
    """A video whose folder was read-only when it was annotated: its file is in the data
    directory."""
    video = _video(videos, tmp_path / "card")
    with read_only(video.parent):
        path = locate(video, fingerprint(video))
        assert path.parent != video.parent
        a = Annotations.open(path, ref(video))
        clip = a.put(Event(pts_start=0, pts_end=100))
        a.put(clip.model_copy(update={"title": "kick-off"}))
    return video, path


def test_move_back_moves_files_next_to_writable_videos(videos, tmp_path):
    video, data_copy = _annotated_on_read_only_card(videos, tmp_path)
    state = loaded_state(data_copy)
    digest = data_copy.name.split(".")[0]
    analysis = analysis_file(data_copy.parents[1] / "analyses" / f"{digest}.analysis.jsonl", video)
    analysis_bytes = analysis.read_bytes()

    with read_only(video.parent):
        results = move_back(status([video]))
        assert {m.action for m in results} == {"left"}
        assert data_copy.exists()

    assert [f.kind for f in movable_for(video, fingerprint(video))] == ["annotations", "analysis"]
    dry = move_back(status([video]), dry_run=True)
    assert {m.action for m in dry} == {"would move"} and data_copy.exists()

    results = move_back(status([video]))
    assert {m.action for m in results} == {"moved"}
    assert not data_copy.exists() and not analysis.exists()
    assert find_annotations(fingerprint(video), video) == annotations_path(video)
    assert loaded_state(annotations_path(video)) == state
    assert (video.parent / "game.mp4.analysis.jsonl").read_bytes() == analysis_bytes
    assert not list(video.parent.glob(".*partial"))


def test_move_back_replaces_an_older_copy_and_refuses_a_different_one(videos, tmp_path):
    video = _video(videos, tmp_path / "card")
    data_copy = annotations_fallback(fingerprint(video))
    data_copy.parent.mkdir(parents=True)
    a = Annotations.open(data_copy, ref(video))
    a.put(Event(pts_start=0, pts_end=100))
    beside = annotations_path(video)
    beside.write_bytes(data_copy.read_bytes())  # copied before the last edit
    a.put(Event(pts_start=200, pts_end=300))
    (m,) = move_back(status([video]))
    assert m.action == "moved" and m.backup is None
    assert len(Annotations.load(beside).events) == 2

    # Now one in the data directory again, and a different one next to the video.
    data_copy.write_bytes(beside.read_bytes())
    Annotations.load(beside).put(Event(pts_start=400, pts_end=500))
    Annotations.load(data_copy).put(Event(pts_start=600, pts_end=700))
    theirs, mine = beside.read_bytes(), data_copy.read_bytes()
    (m,) = move_back(status([video]))
    assert m.action == "refused" and "differs" in m.reason
    assert beside.read_bytes() == theirs and data_copy.read_bytes() == mine

    (m,) = move_back(status([video]), force=True)
    assert m.action == "moved"
    assert beside.read_bytes() == mine and not data_copy.exists()
    assert Path(m.backup).read_bytes() == theirs


def test_move_back_keeps_a_copy_that_changed_while_moving(videos, tmp_path, monkeypatch):
    import openpitch.core.data.tidy as tidy

    video, data_copy = _annotated_on_read_only_card(videos, tmp_path)
    held = Annotations.load(data_copy)
    real = tidy.relation

    def append_meanwhile(a, b, *args):
        result = real(a, b, *args)
        if a.name.endswith(".partial"):  # Studio appends while the copy is checked
            held.put(Event(pts_start=900, pts_end=950))
        return result

    monkeypatch.setattr(tidy, "relation", append_meanwhile)
    (m,) = move_back(status([video]))
    assert m.action == "refused" and "changed while" in m.reason
    assert data_copy.exists() and len(Annotations.load(data_copy).events) == 2
    monkeypatch.setattr(tidy, "relation", real)
    (m,) = move_back(status([video]))
    assert m.action == "moved" and len(Annotations.load(annotations_path(video)).events) == 2


def test_move_back_command(videos, tmp_path):
    video, data_copy = _annotated_on_read_only_card(videos, tmp_path)
    result = CliRunner().invoke(main, ["data", "move-back", "--dry-run", str(tmp_path)])
    assert result.exit_code == 0 and "would move" in result.output and data_copy.exists()
    result = CliRunner().invoke(main, ["data", "move-back", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "moved:" in result.output and not data_copy.exists()


def test_clean_deletes_only_what_is_no_longer_needed(tmp_path):
    tmp_path = tmp_path / "footage"
    tmp_path.mkdir()
    parts = [_recorded(tmp_path / "A1.MP4", 0.0), _recorded(tmp_path / "A2.MP4", 4.0)]
    joined = tmp_path / "A1_joined.MP4"
    join(parts, joined, proxy=False)
    kept = []
    for part in parts:
        analysis_file(part.with_name(part.name + ".analysis.jsonl"), part)
        motion_file(part.with_name(part.name + ".motion.jsonl"), part)
        load_frame_index(part)
        a = Annotations.open(annotations_path(part), ref(part))
        a.put(Event(pts_start=0, pts_end=9))
        labels = Labels.open(part.with_name(part.name + ".labels.jsonl"), ref(part))
        labels.set_ball(0, 0, None)
        kept += [annotations_path(part), labels.path]
    kept.append(analysis_file(joined.with_name(joined.name + ".analysis.jsonl"), joined))

    result = CliRunner().invoke(main, ["data", "clean", str(tmp_path)], input="n\n")
    assert result.exit_code != 0 and "A1.MP4.analysis.jsonl" in result.output
    assert (tmp_path / "A1.MP4.analysis.jsonl").exists()

    result = CliRunner().invoke(main, ["data", "clean", "--yes", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "deleted 6 files" in result.output
    left = sorted(p.name for p in tmp_path.iterdir())
    camdata = joined.name + ".camdata"  # the archive's camera data (0036) stays
    assert left == sorted([*(p.name for p in parts), joined.name, camdata, *(p.name for p in kept)])
    assert all(p.exists() for p in kept)
    assert CliRunner().invoke(main, ["data", "clean", str(tmp_path)]).output == (
        "nothing to clean\n"
    )


def test_clean_refuses_anything_but_cleanable_machine_output(videos, tmp_path):
    video = _video(videos, tmp_path / "card")
    a = Annotations.open(annotations_path(video), ref(video))
    a.put(Event(pts_start=0, pts_end=9))
    sneaky = [
        DataFile(
            path=str(annotations_path(video)),
            kind="analysis",
            where="beside",
            size=annotations_path(video).stat().st_size,
            user=False,
            cleanable=True,
        ),
        DataFile(
            path=str(video),
            kind="analysis",
            where="beside",
            size=video.stat().st_size,
            user=False,
            cleanable=True,
        ),
        DataFile(
            path=str(annotations_path(video)),
            kind="annotations",
            where="beside",
            size=1,
            user=True,
            cleanable=True,
        ),
    ]
    assert all(error for _, error in clean(sneaky))
    assert video.exists() and annotations_path(video).exists()
    assert os.path.getsize(video) > 0
