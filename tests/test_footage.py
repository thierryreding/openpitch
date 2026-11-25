# SPDX-License-Identifier: GPL-3.0-or-later
"""Checking a folder of recordings (docs/design/video.md, "Checking footage")."""

import datetime as _dt
import json
import os

import av
import pytest
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.video import dji
from openpitch.core.video.footage import check_footage, find_videos
from videogen import VideoSpec, make_video

T0 = _dt.datetime(2026, 1, 1, 10, 0, 0, tzinfo=_dt.UTC)


def _recorded(path, started: float, *, fps=10, frames=40, width=64, height=48, created=True):
    """A small video that started ``started`` s after T0: the creation time (whole
    seconds) in the container and the modification time at its end, as cameras write
    them."""
    when = T0 + _dt.timedelta(seconds=int(started))
    metadata = {"creation_time": when.strftime("%Y-%m-%dT%H:%M:%S.000000Z")} if created else {}
    spec = VideoSpec(frames=frames, fps=fps, width=width, height=height, audio=True)
    make_video(path, VideoSpec(**{**spec.__dict__, "metadata": metadata}))
    with av.open(str(path)) as c:
        duration = c.duration / 1e6
    t = T0.timestamp() + started + duration
    os.utime(path, (t, t))
    return path


@pytest.fixture
def headers(monkeypatch):
    """DJI headers by file name (the test videos have no ``CAM meta`` track)."""
    table: dict[str, dji.DjiHeader] = {}
    monkeypatch.setattr(dji, "read_header", lambda path: table.get(os.path.basename(path)))
    return table


def _dji(serial, fov="standard", stabilization=False):
    return dji.DjiHeader(
        model="DJI OsmoAction6", serial=serial, fov=fov, stabilization=stabilization
    )


def test_find_videos_skips_proxies(tmp_path):
    (tmp_path / "a").mkdir()
    for name in ("a/X.MP4", "a/X.LRF", "b.mov", "notes.txt", "a/.hidden.mp4"):
        (tmp_path / name).write_bytes(b"")
    assert [p.name for p in find_videos([tmp_path])] == ["X.MP4", "b.mov"]


def test_continuing_files_are_one_recording(tmp_path, headers):
    _recorded(tmp_path / "A1.MP4", 0.0)  # 4 s
    _recorded(tmp_path / "A2.MP4", 4.0)  # continues A1
    _recorded(tmp_path / "A3.MP4", 30.0)  # after a break
    (tmp_path / "A1.LRF").write_bytes(b"")
    for name in ("A1.MP4", "A2.MP4", "A3.MP4"):
        headers[name] = _dji("S1")
    r = check_footage([tmp_path])
    assert len(r.cameras) == 1 and r.cameras[0].label == tmp_path.name
    assert [[os.path.basename(f) for f in rec.files] for rec in r.recordings] == [
        ["A1.MP4", "A2.MP4"],
        ["A3.MP4"],
    ]
    assert abs(r.recordings[0].duration - 8.0) < 0.2
    first = r.files[0]
    assert first.start_from == "file times" and abs(first.start - T0.timestamp()) < 0.01
    assert first.proxy is not None and r.files[1].proxy is None
    assert first.audio and (first.width, first.height) == (64, 48) and first.fps == 10
    assert not r.pairs and not r.warnings  # one camera, calibrated settings


def test_without_creation_time_the_files_times_count(tmp_path):
    path = _recorded(tmp_path / "v.mp4", 12.0, created=False)
    f = check_footage([path]).files[0]
    assert f.created is None and f.start_from == "file times"
    assert abs(f.start - (T0.timestamp() + 12.0)) < 0.01


def test_copied_file_falls_back_to_the_creation_time(tmp_path):
    path = _recorded(tmp_path / "v.mp4", 0.0)
    os.utime(path, (T0.timestamp() + 3600, T0.timestamp() + 3600))  # a copy reset it
    f = check_footage([path]).files[0]
    assert f.start_from == "creation time" and f.start == T0.timestamp()


def test_two_cameras_pairs_and_warnings(tmp_path, headers):
    left, right = tmp_path / "Left", tmp_path / "Right"
    left.mkdir(), right.mkdir()
    _recorded(left / "L1.MP4", 0.0)  # 0-4 s
    _recorded(right / "R1.MP4", 0.6)  # pairs with L1
    _recorded(left / "L2.MP4", 20.0, frames=80, fps=20)  # 20-24 s, 20 fps
    _recorded(right / "R2.MP4", 20.3, frames=20)  # 20.3-22.3 s, 10 fps
    _recorded(right / "R3.MP4", 22.5, frames=15)  # 22.5-24 s: L2 overlaps two
    _recorded(left / "L3.MP4", 60.0, width=96, height=64)  # no partner
    for name in ("L1.MP4", "L2.MP4", "L3.MP4"):
        headers[name] = _dji("LEFT")
    headers["L1.MP4"] = _dji("LEFT", fov="natural_wide")
    for name in ("R1.MP4", "R2.MP4", "R3.MP4"):
        headers[name] = _dji("RIGHT", stabilization=name == "R3.MP4")
    r = check_footage([tmp_path])
    assert [c.label for c in r.cameras] == ["Left", "Right"]
    names = [os.path.basename(rec.files[0]) for rec in r.recordings]
    pairs = {(names[p.a], names[p.b]): p for p in r.pairs}
    assert set(pairs) == {("L1.MP4", "R1.MP4"), ("L2.MP4", "R2.MP4"), ("L2.MP4", "R3.MP4")}
    p = pairs[("L1.MP4", "R1.MP4")]
    assert abs(p.offset - 0.6) < 0.01 and p.offset_from == "file times"
    assert abs(p.overlap - 3.4) < 0.1
    assert p.differs == ["FOV"]
    assert pairs[("L2.MP4", "R2.MP4")].differs == ["frame rate"]
    assert pairs[("L2.MP4", "R3.MP4")].differs == ["frame rate", "stabilization"]
    kinds = [(w.kind, [names[i] for i in w.recordings]) for w in r.warnings]
    assert ("several partners", ["L2.MP4", "R2.MP4", "R3.MP4"]) in kinds
    assert ("no partner", ["L3.MP4"]) in kinds
    assert ("settings", ["L1.MP4"]) in kinds  # Natural Wide: no lens profile
    assert ("settings", ["R3.MP4"]) in kinds  # stabilization on
    assert sum(k == "mismatch" for k, _ in kinds) == 3

    result = CliRunner().invoke(main, ["footage", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "camera Left" in result.output and "several partners" in result.output
    assert "Natural Wide" in result.output
    result = CliRunner().invoke(main, ["footage", "--json", str(tmp_path)])
    assert len(json.loads(result.output)["pairs"]) == 3


def test_cameras_sharing_a_folder_are_told_apart_by_serial(tmp_path, headers):
    _recorded(tmp_path / "A.MP4", 0.0)
    _recorded(tmp_path / "B.MP4", 1.0)
    _recorded(tmp_path / "other.mp4", 2.0)
    headers["A.MP4"], headers["B.MP4"] = _dji("SERIAL0001"), _dji("SERIAL0002")
    r = check_footage([tmp_path])
    assert sorted(c.label for c in r.cameras) == [
        "DJI OsmoAction6 ...0001",
        "DJI OsmoAction6 ...0002",
        f"{tmp_path.name} (no serial)",
    ]
    assert len(r.pairs) == 3
