# SPDX-License-Identifier: GPL-3.0-or-later
"""Audio sync of two cameras (synthetic sounds; docs/design/panorama.md, step 2)."""

import json
from fractions import Fraction

import av
import numpy as np
import pytest
from click.testing import CliRunner

from audiogen import RATE, camera, video_with_audio, world
from openpitch.cli import main
from openpitch.core.stitch.sync import (
    SyncError,
    SyncResult,
    gcc_phat,
    nearest_frames,
    sync_samples,
    sync_videos,
)
from openpitch.core.video.index import FrameIndex


def test_gcc_phat_finds_a_fractional_shift():
    x = world(4.0, 1)
    seg = np.interp(np.arange(len(x)) - 123.4, np.arange(len(x)), x)
    m, score = gcc_phat(x[4000:20000], seg[3000:40000], RATE, (100, 7000))
    assert abs(m - (1000 + 123.4)) < 0.25  # parabolic refinement: a fraction of a sample
    assert score > 20


@pytest.mark.parametrize("offset, drift", [(1.3258, 50.0), (-0.731, -20.0)])
def test_offset_and_drift(offset, drift):
    left = world(240.0, 2)
    right = camera(left, offset, drift, 3)
    r = sync_samples(left, right, expected=round(offset))
    assert abs(r.offset - offset) < 0.5e-3
    assert abs(r.drift_ppm - drift) < 3
    assert r.confident and r.windows_used >= 8
    assert r.residual_ms < 0.2
    # The mapping: a sound at left 100 s is at right 100 - offset(100).
    assert abs(r.right_time(100.0) - (100 * (1 - drift * 1e-6) - offset)) < 1e-3
    assert abs(r.left_time(r.right_time(100.0)) - 100.0) < 1e-9


@pytest.mark.parametrize("offset, expected", [(37.37, None), (81.92, 81.0), (-31.2, -31.0)])
def test_a_large_offset_is_found_by_the_coarse_stage(offset, expected):
    left = world(240.0, 4)
    right = camera(left, offset, 0.0, 5)
    r = sync_samples(left, right, expected=expected)
    assert abs(r.coarse_offset - offset) < 0.05
    assert abs(r.offset - offset) < 0.5e-3


def test_no_common_sound_is_an_error():
    left = world(180.0, 6)
    right = world(180.0, 7).astype(np.float32)
    with pytest.raises(SyncError, match="no common sound"):
        sync_samples(left, right)
    with pytest.raises(SyncError, match="no common sound"):
        sync_samples(left, right, expected=0.0)


def test_a_track_shorter_than_a_window_is_an_error():
    left = world(5.0, 8)
    with pytest.raises(SyncError):
        sync_samples(left, camera(left, 0.5, 0.0, 9))


def _index(fps: int, frames: int, start: int = 0) -> FrameIndex:
    tb = Fraction(1, fps * 100)
    pts = start + np.arange(frames) * 100
    return FrameIndex(
        pts=pts, keyframe=np.ones(frames, bool), end_pts=int(pts[-1]) + 100, time_base=tb
    )


def _result(offset: float, drift_ppm: float = 0.0) -> SyncResult:
    return SyncResult(
        offset=offset,
        drift_ppm=drift_ppm,
        residual_ms=0.1,
        windows_used=10,
        windows_total=10,
        overlap=(0.0, 60.0),
        coarse_offset=offset,
        coarse_score=30.0,
        confident=True,
    )


def test_nearest_frames():
    left, right = _index(60, 600), _index(30, 300)  # 10 s each
    # The right camera started 1.0083 s later: left 2.0 s is right 0.9917 s, frame 30.
    m = nearest_frames(_result(1.0083), left, right)
    assert m[120] == 30
    assert m[121] == 30  # left 2.0167 s -> right 1.0083 s: 30.25
    assert m[122] == 31  # left 2.0333 s -> right 1.025 s: 30.75
    assert (m[:60] == -1).all()  # before the right camera started
    assert m[61] == 0  # left 1.0167 s -> right 0.0083 s: frame 0
    # With drift: 1000 ppm (exaggerated) at left 9 s is 9 ms more offset.
    m = nearest_frames(_result(0.0, 1000.0), left, right, frames=np.array([540, 0]))
    assert list(m) == [270, 0]  # 9 s -> 8.991 s, nearest frame 270 (9.0 s)
    # The right camera is ahead by 2 s: left's last 2 s have no right frame.
    m = nearest_frames(_result(-2.0), left, right)
    assert m[0] == 60 and m[479] == 299 and (m[481:] == -1).all()


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """Two 60 s videos: the right camera started 3.25 s after the left (by its clock
    tag, 3 s), with a 20 ppm slower clock."""
    d = tmp_path_factory.mktemp("pair")
    scene = world(64.0, 10)
    left = video_with_audio(d / "left.mp4", scene[: 60 * RATE], "2026-01-01T10:00:00Z")
    right_track = camera(scene, 3.25, 20.0, 11)[: 60 * RATE]
    right = video_with_audio(d / "right.mp4", right_track, "2026-01-01T10:00:03Z", fps=15)
    _ended(left, 0.0)
    _ended(right, 3.3)  # the file times are finer than the creation times
    return left, right


def _ended(path, started: float) -> None:
    """Set the modification time as a camera does: when the recording ended."""
    import os

    with av.open(str(path)) as c:
        duration = c.duration / 1e6
    t = 1_767_261_600 + started + duration  # 2026-01-01T10:00:00Z
    os.utime(path, (t, t))


def test_sync_videos(pair):
    left, right = pair
    seen = []
    r = sync_videos(left, right, progress=seen.append)
    assert abs(r.expected_offset - 3.3) < 0.01 and r.expected_from == "file times"
    assert r.searched == "narrow"
    assert abs(r.offset - 3.25) < 0.5e-3  # both files have the same encoder delay
    assert abs(r.drift_ppm - 20) < 10  # a minute is short for drift
    assert r.confident and r.left == str(left)
    assert seen[0] == 0.0 and seen[-1] == 1.0 and seen == sorted(seen)

    from openpitch.core.video import load_frame_index

    li, ri = load_frame_index(left), load_frame_index(right)
    m = nearest_frames(r, li, ri)
    # Left frame 100 (10 s) is right 6.75 s, frame 101.25 at 15 fps.
    assert m[100] == 101
    assert (m[:30] == -1).all()


def test_sync_videos_cancel(pair):
    from openpitch.core.jobs import Cancelled, CancelToken

    token = CancelToken()
    token.cancel()
    with pytest.raises(Cancelled):
        sync_videos(*pair, cancel=token)


def test_sync_cli(pair):
    left, right = pair
    out = CliRunner().invoke(main, ["sync", str(left), str(right)])
    assert out.exit_code == 0, out.output
    assert "right starts 3.25" in out.output and "after left" in out.output
    assert "verdict: in sync" in out.output
    out = CliRunner().invoke(main, ["sync", str(left), str(right), "--json"])
    assert out.exit_code == 0, out.output
    data = json.loads(out.output[out.output.index("{") :])
    assert abs(data["offset"] - 3.25) < 1e-3


def test_sync_cli_without_common_sound(tmp_path, pair):
    other = video_with_audio(
        tmp_path / "other.mp4", world(60.0, 12)[: 60 * RATE], "2026-01-01T10:00:00Z"
    )
    out = CliRunner().invoke(main, ["sync", str(pair[0]), str(other)])
    assert out.exit_code != 0
    assert "no sync" in out.output and "no common sound" in out.output


def test_estimate_offset():
    import datetime as dt

    from openpitch.core.stitch.sync import estimate_offset

    t = dt.datetime(2026, 1, 1, 10, tzinfo=dt.UTC)
    t0 = t.timestamp()
    created = (t, t + dt.timedelta(seconds=82))  # whole seconds
    durations = (300.0, 268.42)
    ends = (t0 + 300.2, t0 + 81.78 + 268.42)  # started at +0.2 and +81.78 s
    # File times agree with the creation times: the finer file times win.
    e = estimate_offset(created, ends, durations)
    assert e.source == "file times" and abs(e.offset - 81.58) < 1e-6
    assert e.from_creation == 82.0
    # A copy (or a join) reset one modification time: that file's creation time counts.
    e = estimate_offset(created, (ends[0], ends[1] + 11 * 86400), durations)
    assert e.source == "file and creation times" and abs(e.offset - 81.8) < 1e-6
    e = estimate_offset(created, (ends[0] + 9000, ends[1] + 9000), durations)
    assert e.source == "creation times" and e.offset == 82.0
    # No creation times: the file times alone.
    e = estimate_offset((None, None), ends, durations)
    assert e.source == "file times" and abs(e.offset - 81.58) < 1e-6
    # One camera without a creation time, the other's file reset days later: the reset
    # one still falls back to its own creation time.
    e = estimate_offset((None, created[1]), (ends[0], ends[1] + 11 * 86400), durations)
    assert e.source == "file and creation times" and abs(e.offset - 81.8) < 1e-6
    e = estimate_offset((t, None), (None, ends[1]), (None, 268.42))
    assert e.source == "file and creation times" and abs(e.offset - 81.78) < 1e-6
    e = estimate_offset((None, None), (None, ends[1]), (None, 268.42))
    assert e.offset is None and e.source is None


def test_a_wrong_estimate_falls_back_to_every_lag(pair, tmp_path):
    left, _ = pair
    scene = world(64.0, 10)
    right_track = camera(scene, 3.25, 20.0, 11)[: 60 * RATE]
    # The right camera's clock was a minute off, in the tag and the file time alike.
    right = video_with_audio(tmp_path / "right.mp4", right_track, "2026-01-01T10:01:03Z")
    _ended(right, 63.0)
    r = sync_videos(left, right)
    assert r.expected_from == "file times" and abs(r.expected_offset - 63.0) < 0.01
    assert r.searched == "every lag" and abs(r.offset - 3.25) < 0.5e-3


def test_shifted_swapped_and_by_hand():
    r = _result(1.25, 40.0)
    s = r.shifted(0.1)
    assert s.offset == pytest.approx(1.35) and r.offset == 1.25
    # Seen from the right camera, the mapping is the inverse one.
    w = r.swapped()
    for t in (0.0, 30.0, 59.0):
        assert float(w.right_time(r.right_time(t))) == pytest.approx(t, abs=1e-9)
    assert w.offset < 0 and w.drift_ppm == pytest.approx(-40.0, abs=0.01)
    h = SyncResult.by_hand(-0.5)
    assert h.method == "by hand" and not h.confident
    assert float(h.right_time(10.0)) == pytest.approx(10.5)
