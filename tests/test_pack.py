# SPDX-License-Identifier: GPL-3.0-or-later
"""Data packs for sharing a game's data (docs/decisions/0029)."""

import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.fingerprint import fingerprint
from openpitch.core.pack import (
    PackError,
    build_pack,
    embed,
    embedded_pack,
    find_pack,
    has_data,
    make_pack,
    pack_path,
    read_pack,
    unpack,
)
from openpitch.core.schema import analysis as A
from openpitch.core.schema import colors as C
from openpitch.core.schema.annotations import (
    Annotations,
    Event,
    TeamInfo,
    TeamMark,
    VideoRef,
    View,
    find_annotations,
    params_digest,
)
from openpitch.core.schema.annotations import annotations_path as ann_path
from openpitch.core.teams.assign import model_for_analysis
from openpitch.core.teams.sample import find_colors
from openpitch.core.video import load_frame_index
from openpitch.core.video.carry import carry, mapping
from openpitch.core.video.probe import probe
from videogen import VideoSpec, make_video

FRAMES = 30
FAKE = Path(__file__).with_name("fake_rclone.py")


def _box(frame: int, k: int) -> tuple[float, float, float, float]:
    x = 2.0 + 3 * k + 0.3 * frame
    return (round(x, 1), 10.1 + k, round(x + 5.6, 1), 30.3 + k)


@pytest.fixture
def game(tmp_path):
    """A game file with annotations, a tracks file (tracked and untracked detections, a
    foot, a team, a filled-in ball, a homography) and colour samples."""
    path = make_video(tmp_path / "game.mp4", VideoSpec(frames=FRAMES, gop=10))
    index = load_frame_index(path)
    pts = index.pts_of
    video = A.AnalysisVideo(
        content_hash=index.content_hash,
        path_hint=path.name,
        width=64,
        height=48,
        time_base=str(index.time_base),
        frame_count=len(index),
    )
    ann = Annotations.open(
        ann_path(path), VideoRef(content_hash=index.content_hash, time_base=str(index.time_base))
    )
    ann.put_view(View(area=[(4, 40), (60, 40), (50, 20)], teams=[TeamInfo(id=0, label="Blue")]))
    ann.put(Event(event_type="goal", pts=pts(12), title="goal"))
    ann.put_mark(TeamMark(frame=4, pts=pts(4), bbox=_box(4, 0), team=0))

    detect = {"stage": "detect", "stride": 2}
    detections = A.analysis_path(path)
    header = A.Header(
        video=video,
        params={"stage": "track", "detections": {"file": detections.name, "params": detect}},
    )
    tracks = path.with_name(path.name + ".tracks.analysis.jsonl")
    with A.AnalysisWriter.open(tracks, header) as w:
        for f in range(0, FRAMES, 2):
            people = [
                A.Detection(cls="person", conf=0.123, bbox=(1, 1, 3, 3)),  # untracked
                A.Detection(track_id=7, cls="person", conf=0.912, bbox=_box(f, 0)),
                A.Detection(cls="ball", conf=0.05, bbox=(9, 9, 10, 10)),  # untracked
                A.Detection(
                    track_id=8,
                    cls="person",
                    conf=0.8,
                    bbox=_box(f, 1),
                    foot=(_box(f, 1)[0] + 2.5, 31.5),
                    team=1,
                ),
                A.Detection(
                    track_id=1, cls="ball", conf=0.3, bbox=(20, 20, 22, 22), interpolated=f > 20
                ),
            ]
            w.write(
                A.Frame(
                    frame=f,
                    pts=pts(f),
                    detections=people,
                    homography=(1, 0, 0, 0, 1, 0, 0, 0, 1) if f == 4 else None,
                )
            )
    colors = path.with_name(path.name + ".colors.jsonl")
    lines = [
        C.dump_record(
            C.Header(
                video=video,
                detections=C.DetectionRun(file=detections.name, digest=params_digest(detect)),
            )
        )
    ]
    for f in range(0, FRAMES, 4):
        samples = [
            C.Sample(index=0, bbox=(1, 1, 3, 3), colors=[(10.0, 0.0, 0.0, 1.0)], shirt=0.5),
            C.Sample(index=1, bbox=_box(f, 0), colors=[(50.0, 20.0, -5.0, 1.0)], shirt=0.9),
            C.Sample(index=3, bbox=_box(f, 1), colors=[(80.0, -20.0, 5.0, 1.0)], shirt=0.7),
        ]
        lines.append(C.dump_record(C.Frame(frame=f, pts=pts(f), samples=samples)))
    colors.write_text("\n".join(lines) + "\n")
    return path, tracks, colors


def _move(path, to):
    """The video alone, in another folder (as a coach downloads it)."""
    to.mkdir()
    target = to / path.name
    target.write_bytes(path.read_bytes())
    return target


def test_a_pack_holds_tracked_detections_and_unpacks_to_working_files(game, tmp_path):
    path, tracks, colors = game
    result = make_pack(path)
    assert result.path == str(pack_path(path))
    assert any("15 frames, 45 tracked detections (of 75)" in p for p in result.parts)
    p = read_pack(pack_path(path))
    assert p.video["content_hash"] == fingerprint(path)
    with zipfile.ZipFile(pack_path(path)) as z:
        assert {i.compress_type for i in z.infolist()} == {zipfile.ZIP_LZMA}
    # The same data makes the same bytes.
    assert build_pack(path)[0] == pack_path(path).read_bytes()

    shared = _move(path, tmp_path / "coach")
    pack_path(path).rename(pack_path(shared))
    assert not has_data(shared, fingerprint(shared))
    out = unpack(shared)
    assert [k for k, _ in out.files] == ["annotations", "tracks", "colours"]

    original = A.Analysis.load(tracks)
    unpacked_path = shared.with_name(shared.name + ".tracks.analysis.jsonl")
    unpacked = A.Analysis.load(unpacked_path)
    assert unpacked.header.video.content_hash == fingerprint(shared)
    assert unpacked.header.models == original.header.models
    assert sorted(unpacked.frames) == sorted(original.frames)
    for f, frame in original.frames.items():
        got = unpacked.frames[f]
        assert got.pts == frame.pts and got.homography == frame.homography
        kept = [d for d in frame.detections if d.track_id is not None]
        assert len(got.detections) == len(kept)
        for a, b in zip(kept, got.detections, strict=True):
            assert (a.track_id, a.cls, a.conf, a.team, a.interpolated) == (
                b.track_id,
                b.cls,
                b.conf,
                b.team,
                b.interpolated,
            )
            assert np.abs(np.subtract(a.bbox, b.bbox)).max() <= 0.25
            if a.foot is not None:
                assert np.abs(np.subtract(a.foot, b.foot)).max() <= 0.5
            else:
                assert b.foot is None

    # The colour samples are found and match the tracks as before.
    found = find_colors(unpacked_path)
    assert found == shared.with_name(shared.name + ".colors.jsonl")
    loaded = C.Colors.load(found)
    assert [s.index for s in loaded.frames[4].samples] == [0, 1]
    before, after = model_for_analysis(tracks), model_for_analysis(unpacked_path)
    assert {t: len(v) for t, v in after.frames.items()} == {
        t: len(v) for t, v in before.frames.items()
    }
    ann = Annotations.load(find_annotations(fingerprint(shared), shared))
    assert ann.view().teams[0].label == "Blue" and len(ann.marks) == 1

    # Unpacking again keeps what is there, unless forced (a person's file set aside).
    again = unpack(shared)
    assert not again.files and len(again.notes) == 2
    forced = unpack(shared, force=True)
    assert len(forced.files) == 3 and any("kept as" in n for n in forced.notes)


def test_a_pack_for_another_video_is_refused(game, tmp_path):
    path, _, _ = game
    make_pack(path)
    other = make_video(tmp_path / "other.mp4", VideoSpec(frames=12, gop=6))
    with pytest.raises(PackError, match="another video"):
        unpack(other, pack_path(path))
    with pytest.raises(PackError, match="no data"):
        build_pack(other)


@pytest.mark.parametrize("ext", [".mp4", ".mkv"])
def test_a_pack_inside_the_video(game, tmp_path, ext):
    path, _, _ = game
    if ext == ".mkv":
        from openpitch.core.video.clip import export_clip

        index = load_frame_index(path)
        mkv = tmp_path / "game.mkv"
        export_clip(path, mkv, index.pts_of(0), index.end_pts, index=index)
        assert carry(mkv, path).files
        path = mkv
    shared_dir = tmp_path / "shared"
    shared_dir.mkdir()
    shared = shared_dir / path.name
    result = embed(path, shared)
    assert result.output_bytes > path.stat().st_size
    data = embedded_pack(shared)
    assert data is not None and read_pack(data).video is None
    assert find_pack(shared) == (data, True)
    assert embedded_pack(path) is None

    # Same pictures and times; a new file with an embed step to the plain video.
    a, b = load_frame_index(path), load_frame_index(shared)
    assert b.content_hash == fingerprint(shared) != a.content_hash
    assert b.time_base == a.time_base and list(b.pts) == list(a.pts)
    step = probe(shared).provenance[-1]
    assert step.op == "embed" and step.source.content_hash == a.content_hash
    assert step.pts_offset == 0

    out = unpack(shared)
    assert out.embedded and out.files
    ann_file = find_annotations(b.content_hash, shared)
    ann = Annotations.load(ann_file)
    assert ann.header.video.content_hash == b.content_hash
    assert ann.header.derived_from[-1].op == "embed"
    # A coach's event on the shared file carries back to the plain video's lineage.
    m = mapping(shared)
    assert m.source_hash == a.content_hash and m.scale == (1.0, 1.0) and m.shift == 0
    ann.put(Event(event_type="goal", pts=b.pts_of(6), title="coach"))
    if ext == ".mp4":
        tracks = shared.with_name(shared.name + ".tracks.analysis.jsonl")
        assert find_colors(tracks) is not None


def test_cli_pack_unpack_and_upload(game, tmp_path):
    from openpitch.core.config import config_path

    path, _, _ = game
    runner = CliRunner()
    res = runner.invoke(main, ["pack", str(path)])
    assert res.exit_code == 0, res.output
    assert "game.mp4.opk" in res.output and "tracked detections" in res.output
    shared = _move(path, tmp_path / "coach")
    res = runner.invoke(main, ["unpack", str(shared), str(pack_path(path))])
    assert res.exit_code == 0, res.output
    assert "tracks: game.mp4.tracks.analysis.jsonl" in res.output
    res = runner.invoke(main, ["unpack", str(shared), str(pack_path(path))])
    assert "exists already" in res.output

    res = runner.invoke(main, ["pack", str(path), "--embed", "-o", str(tmp_path / "e.mp4")])
    assert res.exit_code == 0, res.output
    assert embedded_pack(tmp_path / "e.mp4") is not None

    launcher = tmp_path / "rclone"
    launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    launcher.chmod(0o755)
    remote = tmp_path / "remote"
    config_path().parent.mkdir(parents=True, exist_ok=True)
    config_path().write_text(f"[upload.club]\nremote = '{remote}'\nrclone = '{launcher}'\n")
    res = runner.invoke(main, ["upload", "-y", "--folder", "g", str(path)])
    assert res.exit_code == 0, res.output
    assert sorted(p.name for p in (remote / "g").iterdir()) == ["game.mp4", "game.mp4.opk"]
    res = runner.invoke(main, ["upload", "-y", "--folder", "g", str(path)])
    assert res.exit_code == 0, res.output  # the same pack again: skipped, not refused
    res = runner.invoke(main, ["upload", "-y", "--folder", "e", "--embed", str(path)])
    assert res.exit_code == 0, res.output
    assert [p.name for p in (remote / "e").iterdir()] == ["game.mp4"]
    assert embedded_pack(remote / "e" / "game.mp4") is not None
    res = runner.invoke(main, ["upload", "-y", "--folder", "n", "--no-data", str(path)])
    assert [p.name for p in (remote / "n").iterdir()] == ["game.mp4"]
    bare = make_video(tmp_path / "bare.mp4", VideoSpec(frames=6, gop=6))
    res = runner.invoke(main, ["upload", "-y", "--folder", "b", str(bare)])
    assert res.exit_code == 0 and "no data to pack" in res.output
