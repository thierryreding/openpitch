# SPDX-License-Identifier: GPL-3.0-or-later
"""Audio sync of two cameras (synthetic sounds; docs/design/panorama.md, step 2)."""

import json
from fractions import Fraction

import av
import numpy as np
import pytest
from click.testing import CliRunner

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

RATE = 16000


def world(seconds: float, seed: int, events: bool = True) -> np.ndarray:
    """A scene: pink-ish noise plus sparse claps (noise bursts) and whistle-like tones."""
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    spectrum = np.fft.rfft(rng.normal(size=n))
    spectrum /= np.sqrt(np.maximum(np.fft.rfftfreq(n, 1 / RATE), 20.0))
    x = np.fft.irfft(spectrum, n)
    x = 0.05 * x / x.std()
    if events:
        t = np.arange(int(0.6 * RATE)) / RATE
        for at in np.sort(rng.uniform(0, seconds - 1, int(seconds / 3))):
            i = int(at * RATE)
            if rng.random() < 0.5:  # a clap or kick: a short decaying burst
                k = int(0.05 * RATE)
                burst = rng.normal(size=k) * np.exp(-np.arange(k) / (0.01 * RATE))
                x[i : i + k] += 0.4 * burst
            else:  # a whistle or shout: a tone with harmonics, soft edges
                dur = rng.uniform(0.2, 0.6)
                tt = t[: int(dur * RATE)]
                env = np.minimum(1, np.minimum(tt, dur - tt) / 0.02)
                f0 = rng.uniform(300, 3500)
                tone = sum(np.sin(2 * np.pi * f0 * k * tt) / k for k in (1, 2, 3))
                x[i : i + len(tt)] += 0.2 * env * tone
    return x


def camera(scene: np.ndarray, offset: float, drift_ppm: float, seed: int, level=0.02):
    """What the right camera hears of ``scene`` (the left camera's track): the sound at
    left time t at right time t - offset - drift t, plus its own noise."""
    rng = np.random.default_rng(seed)
    d = drift_ppm * 1e-6
    t_right = np.arange(int((len(scene) / RATE - offset) * (1 - d) * RATE)) / RATE
    t_left = (t_right + offset) / (1 - d)
    ok = (t_left >= 0) & (t_left < len(scene) / RATE)
    out = np.interp(t_left[ok], np.arange(len(scene)) / RATE, scene)
    if offset < 0:  # the right camera started first: silence-free lead-in of its own
        lead = rng.normal(size=int(np.sum(t_left < 0))) * 0.05
        out = np.concatenate([lead, out])
    return (out + level * rng.normal(size=len(out))).astype(np.float32)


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


def _video_with_audio(path, samples: np.ndarray, created: str, fps: int = 10):
    rate = 48000
    up = np.interp(
        np.arange(int(len(samples) * rate / RATE)) / rate, np.arange(len(samples)) / RATE, samples
    )
    with av.open(str(path), "w") as out:
        out.metadata["creation_time"] = created
        video = out.add_stream("libx264", rate=fps)
        video.width, video.height, video.pix_fmt = 64, 48, "yuv420p"
        audio = out.add_stream("aac", rate=rate)
        audio.layout = "stereo"
        black = np.zeros((48, 64, 3), np.uint8)
        for i in range(int(len(samples) / RATE * fps)):
            frame = av.VideoFrame.from_ndarray(black, format="rgb24")
            frame.pts = i
            for packet in video.encode(frame):
                out.mux(packet)
        for packet in video.encode(None):
            out.mux(packet)
        for start in range(0, len(up), 1024):
            chunk = up[start : start + 1024].astype(np.float32)
            frame = av.AudioFrame.from_ndarray(
                np.stack([chunk, chunk]), format="fltp", layout="stereo"
            )
            frame.sample_rate, frame.pts = rate, start
            for packet in audio.encode(frame):
                out.mux(packet)
        for packet in audio.encode(None):
            out.mux(packet)
    return path


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """Two 60 s videos: the right camera started 3.25 s after the left (by its clock
    tag, 3 s), with a 20 ppm slower clock."""
    d = tmp_path_factory.mktemp("pair")
    scene = world(64.0, 10)
    left = _video_with_audio(d / "left.mp4", scene[: 60 * RATE], "2026-01-01T10:00:00Z")
    right_track = camera(scene, 3.25, 20.0, 11)[: 60 * RATE]
    right = _video_with_audio(d / "right.mp4", right_track, "2026-01-01T10:00:03Z", fps=15)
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
    other = _video_with_audio(
        tmp_path / "other.mp4", world(60.0, 12)[: 60 * RATE], "2026-01-01T10:00:00Z"
    )
    out = CliRunner().invoke(main, ["sync", str(pair[0]), str(other)])
    assert out.exit_code != 0
    assert "no sync" in out.output and "no common sound" in out.output


def test_estimate_offset():
    import datetime as dt

    from openpitch.core.stitch.sync import estimate_offset

    t = dt.datetime(2026, 1, 1, 10, tzinfo=dt.UTC)
    created = (t, t + dt.timedelta(seconds=83))
    # File times agree with the creation times: the finer file times win.
    e = estimate_offset(created, (1000.0, 1050.0), (300.0, 268.42))
    assert e.source == "file times" and abs(e.offset - 81.58) < 1e-9
    assert e.from_creation == 83.0
    # A copy reset one modification time: the creation times win.
    e = estimate_offset(created, (1000.0, 9000.0), (300.0, 268.42))
    assert e.source == "creation times" and e.offset == 83.0
    # No creation times: the file times alone.
    e = estimate_offset((None, None), (1000.0, 1050.0), (300.0, 268.42))
    assert e.source == "file times"
    e = estimate_offset((t, None), (None, 1050.0), (None, 268.42))
    assert e.offset is None and e.source is None


def test_a_wrong_estimate_falls_back_to_every_lag(pair, tmp_path):
    left, _ = pair
    scene = world(64.0, 10)
    right_track = camera(scene, 3.25, 20.0, 11)[: 60 * RATE]
    # The right camera's clock was a minute off, in the tag and the file time alike.
    right = _video_with_audio(tmp_path / "right.mp4", right_track, "2026-01-01T10:01:03Z")
    _ended(right, 63.0)
    r = sync_videos(left, right)
    assert r.expected_from == "file times" and abs(r.expected_offset - 63.0) < 0.01
    assert r.searched == "every lag" and abs(r.offset - 3.25) < 0.5e-3
