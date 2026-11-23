# SPDX-License-Identifier: GPL-3.0-or-later
"""Referee whistles in audio, and the playing time they suggest (synthetic sounds)."""

import datetime as dt
import json
from fractions import Fraction

import av
import numpy as np
import pytest
from click.testing import CliRunner

from openpitch.cli import main
from openpitch.core.events.whistles import (
    RATE,
    Recording,
    RefereeSpec,
    Whistle,
    detect,
    referee_pitch,
    referee_whistles,
    suggest_periods,
    whistles_in_video,
)

RNG = np.random.default_rng(7)


def pink(seconds: float, level: float = 0.05) -> np.ndarray:
    """Pink-ish noise: white noise with a 1/f power spectrum."""
    n = int(seconds * RATE)
    spectrum = np.fft.rfft(RNG.normal(size=n))
    f = np.fft.rfftfreq(n, 1 / RATE)
    spectrum /= np.sqrt(np.maximum(f, 20.0))
    x = np.fft.irfft(spectrum, n)
    return (level * x / x.std()).astype(np.float32)


def place(x: np.ndarray, at: float, sound: np.ndarray) -> None:
    i = int(at * RATE)
    x[i : i + len(sound)] += sound[: len(x) - i]


def whistle(seconds: float, pitch: float = 3600.0, level: float = 0.3) -> np.ndarray:
    """A pea whistle: a tone warbling by 80 Hz at 30 Hz, with soft edges."""
    t = np.arange(int(seconds * RATE)) / RATE
    phase = 2 * np.pi * (pitch * t + 80 / 30 * np.sin(2 * np.pi * 30 * t) / (2 * np.pi))
    env = np.minimum(1, np.minimum(t, seconds - t) / 0.02)
    return (level * env * np.sin(phase)).astype(np.float32)


def voice(seconds: float = 0.5, level: float = 0.3) -> np.ndarray:
    """A shout: harmonics of a pitch rising from 400 to 800 Hz."""
    t = np.arange(int(seconds * RATE)) / RATE
    f0 = 400 + 400 * t / seconds
    phase = 2 * np.pi * np.cumsum(f0) / RATE
    x = sum(np.sin(k * phase) / k for k in range(1, 12))
    return (level * x / 3).astype(np.float32)


def horn(seconds: float = 1.0, level: float = 0.3) -> np.ndarray:
    """A car horn: a steady 420 Hz tone with strong harmonics."""
    t = np.arange(int(seconds * RATE)) / RATE
    x = sum(np.sin(2 * np.pi * 420 * k * t) / k**0.5 for k in range(1, 15))
    return (level * x / 4).astype(np.float32)


def chirp(level: float = 0.3) -> np.ndarray:
    """A bird: 60 ms sweeping from 3 to 5.5 kHz."""
    t = np.arange(int(0.06 * RATE)) / RATE
    return (level * np.sin(2 * np.pi * (3000 * t + 2500 / 0.12 * t**2))).astype(np.float32)


def burst(level: float = 0.5) -> np.ndarray:
    return (level * RNG.normal(size=int(0.2 * RATE))).astype(np.float32)


def scene() -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Whistles, then (apart from them) a shout, a horn, bird chirps, a bang, a shout."""
    x = pink(18.0)
    truth = [(1.0, 0.3), (4.0, 1.0), (8.0, 2.0), (8.0 + 2.0 + 0.6, 1.8)]
    for at, seconds in truth:
        place(x, at, whistle(seconds))
    place(x, 13.0, voice())
    place(x, 14.0, horn())
    for at in (15.3, 15.5, 15.7):
        place(x, at, chirp())
    place(x, 16.2, burst())
    place(x, 17.0, voice(0.4))
    return x, truth


def test_whistles_are_found_and_the_rest_is_not():
    x, truth = scene()
    found = detect(x)
    pitch = referee_pitch(found)
    assert pitch is not None and abs(pitch - 3600) < 60
    ref = [w for w in referee_whistles(found, pitch) if w.referee]
    assert len(ref) == len(truth)
    for w, (at, seconds) in zip(ref, truth, strict=True):
        assert abs(w.start - at) < 0.05 and abs(w.end - (at + seconds)) < 0.05
        assert w.jitter < 120
    assert [w.kind for w in ref] == ["short", "long", "long", "long"]
    assert [w.series for w in ref] == [0, 1, 2, 2]  # the last two form a series
    # Horn, chirps and the bang are not even candidates; a shout may be, but not the
    # referee's.
    others = [w for w in found if w not in {r.model_copy(update={"referee": False}) for r in ref}]
    assert all(w.start > 12.9 and w.start < 17.5 for w in others)
    assert not any(14.0 <= w.start < 16.5 for w in others)


def test_a_quiet_whistle_in_loud_noise():
    x = pink(6.0, level=0.2)  # broadband noise louder than the whistle
    place(x, 2.0, whistle(0.5, level=0.15))
    (w,) = detect(x)
    assert abs(w.start - 2.0) < 0.05


def _video_with_audio(path, samples: np.ndarray, rate: int = 48000):
    up = np.interp(
        np.arange(int(len(samples) * rate / RATE)) / rate, np.arange(len(samples)) / RATE, samples
    )
    with av.open(str(path), "w") as out:
        out.metadata["creation_time"] = "2026-01-01T10:00:00.000000Z"
        video = out.add_stream("libx264", rate=10)
        video.width, video.height, video.pix_fmt = 64, 48, "yuv420p"
        audio = out.add_stream("aac", rate=rate)
        audio.layout = "mono"
        for i in range(int(len(samples) / RATE * 10)):
            frame = av.VideoFrame.from_ndarray(np.zeros((48, 64, 3), np.uint8), format="rgb24")
            frame.pts = i
            for packet in video.encode(frame):
                out.mux(packet)
        for packet in video.encode(None):
            out.mux(packet)
        for start in range(0, len(up), 1024):
            chunk = up[start : start + 1024].astype(np.float32)[None, :]
            frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="mono")
            frame.sample_rate, frame.pts = rate, start
            for packet in audio.encode(frame):
                out.mux(packet)
        for packet in audio.encode(None):
            out.mux(packet)
    return path


def test_whistles_in_a_video_file(tmp_path):
    x, truth = scene()
    src = _video_with_audio(tmp_path / "match.mp4", x)
    rec = whistles_in_video(src)
    assert rec.created == dt.datetime(2026, 1, 1, 10, tzinfo=dt.UTC)
    assert abs(rec.duration - 18.0) < 0.1
    # AAC adds a little delay at the start; whistles stay within 50 ms of the truth.
    ref = [
        w.start for w in referee_whistles(rec.whistles, referee_pitch(rec.whistles)) if w.referee
    ]
    assert len(ref) == len(truth)
    assert all(abs(s - a) < 0.05 for s, (a, _) in zip(ref, truth, strict=True))
    tb = Fraction(rec.time_base)
    assert rec.pts(3.0) == round(3 / tb)


def W(start, seconds, pitch=3600.0, peak=30.0, jitter=40.0):
    return Whistle(
        start=start,
        end=start + seconds,
        pitch=pitch,
        sweep=50.0,
        jitter=jitter,
        tonality=peak - 5,
        peak=peak,
        kind="long" if seconds >= 0.7 else "short",
    )


def R(path, start_s, duration, whistles):
    created = dt.datetime(2026, 1, 1, 10, tzinfo=dt.UTC) + dt.timedelta(seconds=start_s)
    return Recording(
        path=path, duration=duration, created=created, time_base="1/60000", whistles=whistles
    )


def test_referee_pitch_from_the_clear_whistles():
    ws = [W(10 * i, 1.0, pitch=3600 + 20 * i) for i in range(4)]
    ws += [W(100, 1.0, pitch=2800), W(110, 0.2, pitch=4400, peak=40)]  # someone else, short
    assert abs(referee_pitch(ws) - 3630) < 40
    assert referee_pitch(ws[:2]) is None  # too few to tell


def test_playing_time_over_split_files_and_a_break():
    clear = [W(t, 0.8) for t in (300, 400, 500)]
    first = R("a.mp4", 0, 1200, [W(60, 0.3), W(150, 0.3), *clear])  # warm-up, then kick-off
    # The camera's next file continues the recording; the half ends with two long whistles.
    second = R("b.mp4", 1200, 900, [W(200, 0.3), W(700, 1.6), W(703, 1.0)])
    # Half-time break: a new recording 12 minutes later, kick-off 10 s in.
    third = R("c.mp4", 2100 + 720, 1500, [W(10, 0.3), W(300, 0.9), W(1400, 2.0, pitch=3650)])
    sug, pitch = suggest_periods([first, second, third])
    assert pitch is not None
    got = [(s.path, s.start, s.end, s.start_from, s.end_from, s.half) for s in sug]
    assert got == [
        ("a.mp4", 60.0, 1200.0, "whistle", "file end", 0),
        ("b.mp4", 0.0, 701.6, "file start", "whistle", 0),
        ("c.mp4", 10.0, 1402.0, "whistle", "whistle", 1),
    ]
    assert sug[2].pts_start == 10 * 60000


def test_a_half_without_its_end_whistle_ends_with_the_recording():
    rec = R("a.mp4", 0, 1000, [W(100, 0.3), W(200, 0.9), W(300, 0.9), W(400, 0.9)])
    (s,), _ = suggest_periods([rec])
    assert (s.start, s.end, s.end_from) == (100.0, 1000.0, "recording end")
    assert s.confidence < 0.5


def test_a_long_whistle_of_another_pitch_does_not_end_a_half():
    ws = [W(100, 0.3)] + [W(t, 0.9) for t in (200, 300, 400)] + [W(700, 2.0, pitch=2500)]
    (s,), _ = suggest_periods([R("a.mp4", 0, 1000, ws)], RefereeSpec())
    assert s.end_from == "recording end"


def test_whistles_cli(tmp_path):
    x, _ = scene()
    src = _video_with_audio(tmp_path / "match.mp4", x)
    runner = CliRunner()
    result = runner.invoke(main, ["whistles", str(src), "--all", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output[result.output.index("{") :])
    assert data["referee_pitch"] and abs(data["referee_pitch"] - 3600) < 60
    referee = [w for w in data["recordings"][0]["whistles"] if w["referee"]]
    assert len(referee) == 4
    result = runner.invoke(main, ["whistles", str(src)])
    assert result.exit_code == 0 and "whistles" in result.output


@pytest.mark.parametrize("missing", ["audio"])
def test_a_video_without_audio(videos, missing):
    with pytest.raises(ValueError, match="no audio"):
        whistles_in_video(videos["regular"])


def test_apply_periods_seeds_suggestions(videos, tmp_path):
    from openpitch.core.events.whistles import PeriodSuggestion, apply_periods
    from openpitch.core.schema.annotations import Annotations
    from openpitch.core.video import load_frame_index

    src = tmp_path / "game.mp4"
    src.write_bytes(videos["regular"].read_bytes())
    p = load_frame_index(src).pts_of
    suggestion = PeriodSuggestion(
        path=str(src),
        start=0.3,
        end=2.0,
        pts_start=p(10),
        pts_end=p(60),
        start_from="whistle",
        end_from="whistle",
        confidence=0.6,
        half=0,
    )
    ((path, result),) = apply_periods([suggestion])
    assert result.added == 1
    (event,) = Annotations.load(path).events
    assert event.suggested and event.source == "auto" and event.generator.stage == "whistles"
    assert (event.pts_start, event.pts_end, event.confidence) == (p(10), p(60), 0.6)
    ((_, again),) = apply_periods([suggestion])
    assert again.added == 0 and len(Annotations.load(path).events) == 1
