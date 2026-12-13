# SPDX-License-Identifier: GPL-3.0-or-later
"""Joining the files of a split recording (docs/decisions/0015)."""

import datetime as _dt
import os
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.fingerprint import fingerprint
from openpitch.core.jobs import Cancelled, CancelToken
from openpitch.core.schema.annotations import (
    Annotations,
    Event,
    VideoRef,
    View,
    annotations_path,
    find_annotations,
)
from openpitch.core.video import build_frame_index, dji, probe
from openpitch.core.video.footage import check_footage
from openpitch.core.video.join import JoinError, carry_annotations, check_parts, join
from openpitch.core.video.proxy import camera_proxy, find_proxy
from videogen import VideoSpec, frame_id, make_video

T0 = _dt.datetime(2026, 1, 1, 10, 0, 0, tzinfo=_dt.UTC)


def _recorded(path, started: float, *, fps=10, frames=40, width=64, height=48, audio=True):
    """A part that started ``started`` s after T0, with the times a camera writes."""
    when = T0 + _dt.timedelta(seconds=int(started))
    metadata = {"creation_time": when.strftime("%Y-%m-%dT%H:%M:%S.000000Z")}
    spec = VideoSpec(
        frames=frames, fps=fps, width=width, height=height, audio=audio, metadata=metadata
    )
    make_video(path, spec)
    with av.open(str(path)) as c:
        duration = c.duration / 1e6
    t = T0.timestamp() + started + duration
    os.utime(path, (t, t))
    return path


def _camera(tmp_path, name="A"):
    folder = tmp_path / name
    folder.mkdir(exist_ok=True)
    return folder


def _joined(tmp_path, name="A", suffix=".mp4"):
    """Where a recording of camera folder ``name`` started at T0 is joined to (0036)."""
    return tmp_path / f"{name}-{T0.astimezone():%Y%m%d-%H%M}{suffix}"


@pytest.fixture
def parts(tmp_path):
    cam = _camera(tmp_path)
    return [_recorded(cam / "A1.MP4", 0.0), _recorded(cam / "A2.MP4", 4.0)]


def _packets(path, kind):
    with av.open(str(path)) as c:
        stream = c.streams.video[0] if kind == "video" else c.streams.audio[0]
        return [
            (p.pts, p.duration)
            for p in c.demux(stream)
            if p.pts is not None and not p.is_discard and p.size
        ]


def test_join_makes_one_continuous_timeline(parts, tmp_path):
    result = join(parts)
    out = _joined(tmp_path)
    assert result.output == str(out) and out.is_file()
    assert result.frames == 80 and [p.frames for p in result.parts] == [40, 40]
    assert result.duration_s == pytest.approx(8.0)
    assert [p.start_s for p in result.parts] == [0.0, 4.0]
    assert result.tracks == ["video", "audio"] and result.audio == "copied"
    assert not list(tmp_path.glob(".*partial*"))

    # Video: one frame interval everywhere, also across the join; frames in order.
    video = _packets(out, "video")
    assert len(video) == 80
    assert len(set(np.diff([p for p, _ in video]))) == 1
    with av.open(str(out)) as c:
        ids = [frame_id(f.to_ndarray(format="rgb24")) for f in c.decode(video=0)]
    assert ids == list(range(40)) * 2

    # Audio: no gap and no overlap at the join, as long as the video.
    audio = _packets(out, "audio")
    for (a, d), (b, _) in zip(audio, audio[1:], strict=False):
        assert b == a + d
    end = audio[-1][0] + audio[-1][1]
    assert end / 48000 == pytest.approx(8.0, abs=0.03)
    index = build_frame_index(out)
    assert len(index) == 80


def test_join_records_the_parts_and_maps_back(parts):
    result = join(parts)
    step = probe(result.output).provenance[-1]
    assert step.op == "join"
    assert step.source.content_hash == fingerprint(parts[0])
    assert [i.source.content_hash for i in step.inputs] == [fingerprint(p) for p in parts]
    assert [i.source.file_name for i in step.inputs] == ["A1.MP4", "A2.MP4"]
    tb = Fraction(step.source.time_base)
    assert [i.start for i in step.inputs] == [0, round(4 / tb)]
    # Every frame of the joined file maps to the part and frame it came from.
    index = build_frame_index(result.output)
    part_index = [build_frame_index(p) for p in parts]
    for frame in (0, 39, 40, 41, 79):
        k, pts = step.part_at(index.pts_of(frame) * index.time_base)
        assert (k, part_index[k].frame_at(pts)) == (frame // 40, frame % 40)
    # Times in the first part map back like any step.
    assert step.source_pts(Fraction(1)) == round(1 / tb)
    with pytest.raises(ValueError):
        step.model_copy(update={"op": "clip"}).part_at(1.0)


def test_join_refuses_files_that_do_not_continue(tmp_path):
    a = _recorded(tmp_path / "A1.MP4", 0.0)
    b = _recorded(tmp_path / "A2.MP4", 30.0)  # after a break
    c = _recorded(tmp_path / "A3.MP4", 4.0, width=96)
    with pytest.raises(JoinError) as e:
        join([a, b])
    assert "starts +26.0 s" in str(e.value)
    assert any("96x48" in p for p in check_parts([a, c]))
    assert not list(tmp_path.glob("*_joined*"))
    forced = join([a, b], force=True)
    assert forced.forced and forced.frames == 80


def test_join_checks_the_dji_camera_clock(parts, monkeypatch):
    # Clocks: (first frame, last frame, frame interval) in µs.
    clocks = {"A1.MP4": (0, 3_900_000, 100_000), "A2.MP4": (4_000_000, 7_900_000, 100_000)}
    monkeypatch.setattr(dji, "camera_clocks", lambda p: clocks[os.path.basename(p)])
    assert check_parts(parts) == []
    clocks["A2.MP4"] = (9_000_000, 12_900_000, 100_000)
    (problem,) = check_parts(parts)
    assert "camera clock jumps +5.100 s" in problem


def test_join_refuses_to_overwrite_and_leaves_nothing_when_cancelled(parts, tmp_path):
    out = tmp_path / "out.mp4"
    out.write_bytes(b"")
    with pytest.raises(JoinError, match="exists"):
        join(parts, out)
    cancel = CancelToken()
    cancel.cancel()
    with pytest.raises(Cancelled):
        join(parts, tmp_path / "other.mp4", cancel=cancel)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["A", "out.mp4"]


def test_join_joins_the_camera_proxies(tmp_path):
    cam = _camera(tmp_path)
    parts = [_recorded(cam / "A1.MP4", 0.0), _recorded(cam / "A2.MP4", 4.0)]
    # Small stand-ins for DJI LRFs: half the frame rate, one frame longer than the part.
    for p in parts:
        make_video(p.with_suffix(".LRF"), VideoSpec(frames=21, fps=5, width=32, height=24))
    result = join(parts)
    proxy = _joined(tmp_path, suffix=".lrf")
    assert result.proxy == str(proxy)
    assert camera_proxy(result.output) == proxy
    video = _packets(proxy, "video")
    assert len(video) == 41  # the extra frame of the first LRF is cut
    assert len(set(np.diff([p for p, _ in video]))) == 1
    found = find_proxy(result.output, build_frame_index(result.output))
    assert found is not None and found.path == proxy
    # Without a proxy for every part, none is made.
    parts[1].with_suffix(".LRF").unlink()
    again = join(parts, tmp_path / "B.MP4")
    assert again.proxy is None and "A2.MP4" in again.proxy_note
    assert join(parts, tmp_path / "C.MP4", proxy=False).proxy_note == "not wanted"


def test_join_carries_views_and_events(parts, tmp_path):
    index = build_frame_index(parts[1])
    ref = VideoRef(content_hash=fingerprint(parts[1]), time_base=str(index.time_base))
    ann = Annotations.open(annotations_path(parts[1]), ref)
    ann.put_view(View(area=[(0, 0), (60, 0), (60, 40)]))
    goal = ann.put(Event(event_type="goal", pts=index.pts_of(10)))
    clip = ann.put(Event(pts_start=index.pts_of(0), pts_end=index.pts_of(20)))
    gone = ann.put(Event(event_type="corner", pts=index.pts_of(5)))
    ann.delete(gone.id)

    result = join(parts)
    carried = result.annotations
    assert carried.views == 1 and carried.events == 2
    joined = Annotations.load(find_annotations(fingerprint(result.output), result.output))
    assert joined.header.video.content_hash == fingerprint(result.output)
    assert joined.header.derived_from[-1].op == "join"
    assert joined.view().area == [(0, 0), (60, 0), (60, 40)]
    out_index = build_frame_index(result.output)
    assert out_index.frame_at(joined.get(goal.id).pts) == 50
    shifted = joined.get(clip.id)
    assert (out_index.frame_at(shifted.pts_start), out_index.frame_at(shifted.pts_end)) == (40, 60)
    assert joined.get(gone.id) is None
    # Only into a joined file without annotations.
    step = probe(result.output).provenance[-1]
    hashes = [fingerprint(p) for p in parts]
    again = carry_annotations(parts, hashes, _joined(tmp_path), step)
    assert again.path is None and "already" in again.note


def test_footage_shows_how_to_join(parts, tmp_path):
    report = check_footage([tmp_path])
    (rec,) = report.recordings
    assert rec.join == f"openpitch join {parts[0]} {parts[1]}"
    out = CliRunner().invoke(main, ["footage", str(tmp_path)])
    assert out.exit_code == 0, out.output
    assert f"join them: openpitch join {parts[0]} {parts[1]}" in out.output
    assert (
        '"join": "openpitch join'
        in CliRunner().invoke(main, ["footage", "--json", str(tmp_path)]).output
    )


def test_footage_lists_a_joined_file_once(parts, tmp_path):
    joined = join(parts).output
    other = tmp_path / "Other"
    other.mkdir()
    _recorded(other / "B1.MP4", 0.0, frames=80)  # a second camera, 0-8 s
    report = check_footage([tmp_path])
    mine = [r for r in report.recordings if r.camera == f"folder:{tmp_path / 'A'}"]
    (rec,) = mine
    assert rec.files == [joined] and rec.join is None
    assert rec.parts == [str(p) for p in parts]
    assert [f.joined_into for f in report.files if f.path != joined and "A" in f.path] == [
        joined,
        joined,
    ]
    assert len(report.pairs) == 1 and not report.warnings  # no "several partners"
    out = CliRunner().invoke(main, ["footage", str(tmp_path)])
    assert out.exit_code == 0, out.output
    assert f"{_joined(tmp_path).name}: joined from A1.MP4 (0:04), A2.MP4 (0:04)" in out.output
    assert "join them" not in out.output


def test_join_cli_finds_the_parts_of_one_file(parts, tmp_path):
    out = CliRunner().invoke(main, ["join", str(parts[0])])
    assert out.exit_code == 0, out.output
    assert "joining A1.MP4, A2.MP4" in out.output
    assert "0:08, 80 frames" in out.output
    assert _joined(tmp_path).is_file()
    again = CliRunner().invoke(main, ["join", str(parts[0])])
    assert again.exit_code != 0 and "not overwriting" in again.output
    probed = CliRunner().invoke(main, ["probe", str(_joined(tmp_path))])
    assert "join of A1.MP4" in probed.output and "A2.MP4" in probed.output


def test_join_cli_reports_why_files_do_not_continue(tmp_path):
    a = _recorded(tmp_path / "A1.MP4", 0.0)
    b = _recorded(tmp_path / "A2.MP4", 30.0)
    out = CliRunner().invoke(main, ["join", str(a), str(b)])
    assert out.exit_code != 0 and "--force" in out.output
    single = CliRunner().invoke(main, ["join", str(a)])
    assert single.exit_code != 0 and "no file in its folder continues" in single.output


def test_join_keeps_the_dji_header(parts, monkeypatch):
    """The ``CAM meta`` track is not copied, but its header is, as a tag."""
    real = dji.read_header
    header = dji.DjiHeader(
        model="DJI OsmoAction6", serial="S1", fov="standard", stabilization=False
    )
    names = {p.name for p in parts}
    monkeypatch.setattr(
        dji, "read_header", lambda p: header if os.path.basename(p) in names else real(p)
    )
    result = join(parts)
    assert real(result.output) == header
    assert real(parts[0]) is None  # the test parts themselves have no header


def _creation_times(path) -> list[str]:
    with av.open(str(path)) as c:
        return c.metadata["creation_time"].split(";")


def test_creation_time_does_not_grow_through_derived_files(parts, tmp_path):
    # FFmpeg stores a tagged MP4's creation time twice and reads it back joined with
    # ";": derived files must copy the time, not the string.
    from openpitch.core.video.clip import export_clip

    joined = join(parts).output
    want = "2026-01-01T10:00:00.000000Z"
    assert set(_creation_times(joined)) == {want}
    clip = tmp_path / "clip.mp4"
    tb = probe(joined).time_base
    export_clip(joined, clip, round(Fraction(5) / tb), round(Fraction(7) / tb))
    times = _creation_times(clip)
    assert len(times) <= 2 and len(set(times)) == 1
    assert times[0].startswith("2026-01-01T10:00:0") and times[0] != want  # moved

    third = _recorded(tmp_path / "B1.MP4", 0.0)
    again = join([joined, third], tmp_path / "again.MP4", force=True).output
    times = _creation_times(again)
    assert len(times) <= 2 and set(times) == {want}


def test_recording_tags():
    from openpitch.core.video.metadata import recording_tags

    t = "2026-01-01T10:00:00.000000Z"
    assert recording_tags({"creation_time": f"{t};{t}", "location": "x", "other": "y"}, 1.5) == {
        "creation_time": "2026-01-01T10:00:01.500000Z",
        "location": "x",
    }
    assert recording_tags({"creation_time": "garbage"}) == {}


def _with_camera_data(path, tracks=("CAM meta", "CAM dbgi")):
    """Rewrite ``path`` with data tracks like a DJI camera's: one packet per frame,
    naming the file and the frame."""
    tmp = path.with_name("tmp-" + path.name)
    with av.open(str(path)) as src, av.open(str(tmp), "w", format="mp4") as out:
        out.metadata.update(src.metadata)
        v = src.streams.video[0]
        a = src.streams.audio[0] if src.streams.audio else None
        vo = out.add_stream_from_template(v)
        ao = out.add_stream_from_template(a) if a is not None else None
        data = []
        for name in tracks:
            d = out.add_data_stream(codec_name="bin_data")
            d.metadata["handler_name"] = name
            data.append(d)
        n = 0
        for packet in src.demux(*[s for s in (v, a) if s is not None]):
            if packet.dts is None:
                continue
            is_video = packet.stream is v
            packet.stream = vo if is_video else ao
            out.mux(packet)
            if is_video:
                for d in data:
                    p = av.Packet(f"{path.name}:{d.metadata['handler_name']}:{n}".encode())
                    p.stream = d
                    p.time_base = Fraction(v.time_base)
                    p.pts = p.dts = packet.pts
                    p.duration = packet.duration
                    out.mux(p)
                n += 1
    st = path.stat()
    os.replace(tmp, path)
    os.utime(path, (st.st_atime, st.st_mtime))
    return path


def test_join_keeps_the_camera_data_in_a_sidecar(parts):
    from openpitch.core.video.camdata import CamData, camdata_path

    for p in parts:
        _with_camera_data(p)
    result = join(parts)
    assert result.camdata == str(camdata_path(result.output))
    assert result.camdata_tracks == ["CAM dbgi", "CAM meta"]
    assert "CAM meta" not in result.dropped
    with CamData(result.camdata) as data:
        m = data.manifest
        assert m.content_hash == fingerprint(result.output)
        assert [p.file_name for p in m.parts] == ["A1.MP4", "A2.MP4"]
        assert m.parts[0].metadata["creation_time"].startswith("2026-01-01T10:00:00")
        assert m.parts[1].written == {"video": 40, "audio": m.parts[1].written["audio"],
                                      "CAM meta": 40, "CAM dbgi": 40}  # fmt: skip
        packets = list(data.packets("CAM meta"))
        dtb = Fraction(data.track("CAM meta").time_base)
    assert len(packets) == 80
    # On the joined timeline: the same time as the video frame they belong to.
    vtb = probe(result.output).time_base
    video = sorted(round(p * vtb, 3) for p, _ in _packets(result.output, "video"))
    assert sorted(round(p * dtb, 3) for p, _ in packets) == video
    assert packets[40][1] == b"A2.MP4:CAM meta:0"


def test_remove_parts_after_checking(parts, tmp_path):
    from openpitch.core.video.join import delete_parts, remove_parts

    for p in parts:
        _with_camera_data(p)
        make_video(p.with_suffix(".LRF"), VideoSpec(frames=21, fps=5, width=32, height=24))
    result = join(parts)
    checked = remove_parts(result.output, dry_run=True)
    assert not checked.removed and all(p.is_file() for p in parts)
    assert [len(p.paths) for p in checked.parts] == [2, 2]
    done = delete_parts(checked)
    assert done.removed and not (tmp_path / "A").exists()
    assert done.folders == [str(tmp_path / "A")]
    # The joined file stays and still reads; again finds nothing to delete.
    assert probe(result.output).provenance[-1].op == "join"
    again = remove_parts(result.output)
    assert all(not p.paths for p in again.parts)


def test_remove_parts_refuses_what_is_not_a_full_copy(parts, tmp_path):
    from openpitch.core.video.camdata import camdata_path
    from openpitch.core.video.join import remove_parts

    result = join(parts)
    # A part changed since: not the file that was joined.
    _recorded(parts[1], 4.0, frames=30)
    with pytest.raises(JoinError, match="another fingerprint"):
        remove_parts(result.output)
    # A join without its sidecar (as before 0036).
    camdata_path(result.output).unlink()
    with pytest.raises(JoinError, match="join its parts again"):
        remove_parts(result.output)
    assert all(p.is_file() for p in parts)


def test_remove_parts_finds_a_short_joined_file(parts, tmp_path):
    from openpitch.core.video.join import remove_parts

    result = join(parts)
    out = Path(result.output)
    with av.open(str(out)) as c:
        tb = Fraction(c.streams.video[0].time_base)
    from openpitch.core.video.clip import export_clip

    # Stand-in for a truncated copy: the same lineage and sidecar, fewer frames.
    short = tmp_path / "short.mp4"
    export_clip(out, short, 0, round(Fraction(6) / tb))
    meta = probe(out).provenance
    assert meta[-1].op == "join"
    os.replace(short, out)
    with pytest.raises(JoinError):
        remove_parts(out)
    assert all(p.is_file() for p in parts)


def test_join_cli_removes_parts_when_asked(parts, tmp_path):
    for p in parts:
        _with_camera_data(p)
    out = CliRunner().invoke(main, ["join", str(parts[0]), "--remove-parts"], input="n\n")
    assert out.exit_code == 0, out.output
    assert "camera data: CAM dbgi, CAM meta" in out.output and "parts kept" in out.output
    assert all(p.is_file() for p in parts)
    joined = _joined(tmp_path)
    out = CliRunner().invoke(main, ["join", str(joined), "--remove-parts", "--yes"])
    assert out.exit_code == 0, out.output
    assert "deleted 2 files" in out.output and not (tmp_path / "A").exists()


def test_exposure_from_the_sidecar(parts, monkeypatch):
    from openpitch.core.video.camdata import camdata_path

    for p in parts:
        _with_camera_data(p, tracks=("CAM meta",))
    result = join(parts)
    assert camdata_path(result.output).is_file()
    seen = []
    monkeypatch.setattr(dji, "parse_exposure", lambda b: seen.append(b) or dji.Exposure())
    samples = dji.read_exposure(result.output, step=2.0)
    assert [round(s.seconds) for s in samples] == [0, 2, 4, 6]
    assert seen[2] == b"A2.MP4:CAM meta:0"
