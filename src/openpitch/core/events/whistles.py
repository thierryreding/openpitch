# SPDX-License-Identifier: GPL-3.0-or-later
"""Referee whistles in the audio track, and the playing time they suggest.

**Whistles.** A referee's whistle is a loud, nearly pure tone of about 2 to 4.5 kHz (the
pea makes it warble a little) that lasts from a tenth of a second to a couple of
seconds. Crowd noise, wind and kicks are broadband. The audio is analyzed in short
frames (32 ms, every 16 ms), each frequency whitened by its median over the surrounding
20 s (so steady hums and the fall-off of noise towards high frequencies drop out), and
each frame gets a **tonality**: how far the strongest peak in the whistle band (a few
bins wide, to hold the warble) stands above the band's median, in dB. A whistle is a
run of tonal frames: it starts where tonality reaches ``start_db`` and continues while
it stays above ``keep_db``, short dropouts bridged; it lasts ``min_seconds`` to
``max_seconds``; its pitch stays within ``max_sweep``; and its peak is not a harmonic
of a stronger tone below the band (a car horn).

That also finds voices: children's shouts put harmonics into the band, and near the
camera they are louder than a referee across the pitch. What sets the referee apart is
the whistle: **one pitch all match**, held steady. So the referee's pitch is estimated
from the clear whistles (long, steady, strong) and a whistle counts as the referee's
when it is near that pitch and steady (``referee_whistles``).

**Playing time.** A half ends with a long whistle (often two or three); during play the
referee's whistles are short. A half starts with the first referee whistle after a
break. Recordings are put on one timeline by their creation time, so a camera's split
files continue each other while a stop to change batteries is a break
(``suggest_periods``). Kick-off whistles are short and, from far away, weak: the start
is the less reliable end of a suggestion, which people review.

Times are seconds of each file's stream timeline, mapped to the video stream's pts for
periods (pts are the time truth).
"""

from __future__ import annotations

import datetime as _dt
import os
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from openpitch.core.schema.annotations import SeedResult

#: Analysis sample rate: whistles and their first harmonic fit below 8 kHz.
RATE = 16000
N_FFT = 512
HOP = 256
#: Seconds of audio analyzed (and whitened) at a time.
BLOCK_SECONDS = 20.0


class WhistleSpec(BaseModel):
    """Whistle detector settings."""

    model_config = ConfigDict(frozen=True)

    #: Band of the whistle's fundamental (Hz).
    band: tuple[float, float] = (1800.0, 4800.0)
    #: Tonality to start and to keep a whistle (dB above the band median).
    start_db: float = 16.0
    keep_db: float = 10.0
    #: Width of the peak, in Hz on either side (the warble).
    peak_width: float = 100.0
    #: Dropouts bridged within a whistle (s).
    bridge: float = 0.08
    #: A whistle's edges are where its tonality is within this of its peak (dB).
    edge_db: float = 15.0
    min_seconds: float = 0.12
    max_seconds: float = 4.0
    #: Largest pitch range (10th to 90th percentile) of a whistle, Hz.
    max_sweep: float = 700.0
    #: Whistles at most this far apart (s) form a series.
    series_gap: float = 2.0
    #: A whistle at least this long (s) is "long".
    long_seconds: float = 0.7


class RefereeSpec(BaseModel):
    """How the referee's whistles and the playing time are told apart."""

    model_config = ConfigDict(frozen=True)

    #: Clear whistles, which fix the referee's pitch: at least this long (s), steady
    #: (median pitch change per frame, Hz) and strong (peak tonality, dB).
    clear_seconds: float = 0.6
    clear_jitter: float = 120.0
    clear_peak: float = 25.0
    #: Fewer clear whistles than this: no referee pitch, every steady whistle counts.
    min_clear: int = 3
    #: A referee whistle: within this of the referee's pitch (Hz) and this steady.
    pitch_window: float = 250.0
    steady_jitter: float = 150.0
    #: A referee whistle at least this long (s) ends a half.
    end_seconds: float = 1.5
    #: Shortest half (s) and shortest break between halves (s).
    min_half: float = 480.0
    min_break: float = 120.0
    #: Files whose start follows the previous file's end within this (s) continue it.
    continuation: float = 5.0


class Whistle(BaseModel):
    model_config = ConfigDict(frozen=True)

    #: Start and end, seconds of the file's stream timeline.
    start: float
    end: float
    #: Median pitch (Hz), pitch range (Hz), median pitch change per frame (Hz).
    pitch: float
    sweep: float
    jitter: float
    #: Mean and highest tonality (dB above the band median).
    tonality: float
    peak: float
    #: "short" or "long".
    kind: str
    #: Index of its series (whistles close together), in time order.
    series: int = 0
    #: Whether it is taken for the referee's (``referee_whistles``).
    referee: bool = False

    @property
    def seconds(self) -> float:
        return self.end - self.start


# -- per-frame features -----------------------------------------------------------------


class _Frames:
    """Per-frame features of a stretch of audio (arrays of equal length)."""

    def __init__(self, times, tonality, pitch, low_tonality, low_pitch) -> None:
        self.times = times  # frame centre, s
        self.tonality = tonality  # dB
        self.pitch = pitch  # Hz
        self.low_tonality = low_tonality  # dB, strongest peak below the band
        self.low_pitch = low_pitch  # Hz

    @classmethod
    def concat(cls, parts: list[_Frames]) -> _Frames:
        if not parts:
            return frame_features(np.zeros(0), 0.0, WhistleSpec())
        return cls(*(np.concatenate([getattr(p, f) for p in parts]) for f in _FIELDS))


_FIELDS = ("times", "tonality", "pitch", "low_tonality", "low_pitch")


def frame_features(samples: np.ndarray, t0: float, spec: WhistleSpec) -> _Frames:
    """Features of each frame of mono ``samples`` at ``RATE``, the first sample at ``t0``."""
    samples = np.asarray(samples, np.float32)
    count = 0 if len(samples) < N_FFT else 1 + (len(samples) - N_FFT) // HOP
    if count == 0:
        return _Frames(*(np.zeros(0) for _ in _FIELDS))
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(count)[:, None]
    window = np.hanning(N_FFT).astype(np.float32)
    power = np.abs(np.fft.rfft(samples[idx] * window, axis=1)) ** 2 + 1e-12
    power = power / np.median(power, axis=0)[None, :]  # whiten
    freqs = np.fft.rfftfreq(N_FFT, 1 / RATE)
    lo, hi = np.searchsorted(freqs, spec.band)
    band = power[:, lo:hi]
    half = max(1, int(round(spec.peak_width / (RATE / N_FFT))))
    k = np.argmax(band, axis=1)
    cols = np.clip(k[:, None] + np.arange(-half, half + 1)[None, :], 0, band.shape[1] - 1)
    peak = np.take_along_axis(band, cols, axis=1).mean(axis=1)
    tonality = 10 * np.log10(peak / np.median(band, axis=1))
    # Pitch between bins: a parabola through the peak bin and its neighbours.
    kk = np.clip(k, 1, band.shape[1] - 2)
    rows = np.arange(count)
    ym, y0, yp = (np.log(band[rows, kk + d]) for d in (-1, 0, 1))
    denom = ym - 2 * y0 + yp
    shift = np.clip(0.5 * (ym - yp) / np.where(denom == 0, -1e-9, denom), -0.5, 0.5)
    pitch = freqs[lo + kk] + shift * (RATE / N_FFT)
    llo, lhi = np.searchsorted(freqs, (150.0, spec.band[0] * 0.85))
    low = power[:, llo:lhi]
    kl = np.argmax(low, axis=1)
    low_tonality = 10 * np.log10(low[rows, kl] / np.median(low, axis=1))
    times = t0 + (HOP * np.arange(count) + N_FFT / 2) / RATE
    return _Frames(times, tonality, pitch, low_tonality, freqs[llo + kl])


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """``[start, end)`` index ranges where ``mask`` is true."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return list(zip(edges[::2], edges[1::2], strict=True))


def find_whistles(frames: _Frames, spec: WhistleSpec) -> list[Whistle]:
    """Whistles in per-frame features (see the module docstring), numbered in series."""
    if len(frames.times) == 0:
        return []
    hop = HOP / RATE
    # A tone below the band whose harmonic is the band peak (a horn) is not a whistle.
    ratio = frames.pitch / np.maximum(frames.low_pitch, 1.0)
    harmonic = (np.abs(ratio - np.round(ratio)) < 0.04) & (
        frames.low_tonality > frames.tonality - 3
    )
    keep = (frames.tonality >= spec.keep_db) & ~harmonic
    gap = int(round(spec.bridge / hop))
    filled = keep.copy()
    for a, b in _runs(~keep):
        if a > 0 and b < len(keep) and b - a <= gap:
            filled[a:b] = True
    out: list[Whistle] = []
    for a, b in _runs(filled):
        ton = frames.tonality[a:b]
        if ton.max() < spec.start_db:
            continue
        # The edges: where it stays within ``edge_db`` of its peak (a noise frame bridged
        # onto the end is not part of it).
        inside = np.flatnonzero(ton >= max(spec.keep_db, ton.max() - spec.edge_db))
        a, b = a + int(inside[0]), a + int(inside[-1]) + 1
        ton = frames.tonality[a:b]
        tonal = keep[a:b]
        start = float(frames.times[a] - hop / 2)
        end = float(frames.times[b - 1] + hop / 2)
        if not spec.min_seconds <= end - start <= spec.max_seconds:
            continue
        pitches = frames.pitch[a:b][tonal]
        lo_p, hi_p = np.percentile(pitches, [10, 90])
        if hi_p - lo_p > spec.max_sweep:
            continue
        jitter = float(np.median(np.abs(np.diff(frames.pitch[a:b])))) if b - a > 1 else 0.0
        out.append(
            Whistle(
                start=round(start, 3),
                end=round(end, 3),
                pitch=round(float(np.median(pitches)), 1),
                sweep=round(float(hi_p - lo_p), 1),
                jitter=round(jitter, 1),
                tonality=round(float(ton[tonal].mean()), 1),
                peak=round(float(ton.max()), 1),
                kind="long" if end - start >= spec.long_seconds else "short",
            )
        )
    return number_series(out, spec)


def number_series(whistles: list[Whistle], spec: WhistleSpec) -> list[Whistle]:
    """Whistles with their series index (whistles at most ``series_gap`` apart)."""
    out: list[Whistle] = []
    series = -1
    for w in sorted(whistles, key=lambda w: w.start):
        if not out or w.start - out[-1].end > spec.series_gap:
            series += 1
        out.append(w.model_copy(update={"series": series}))
    return out


def detect(samples: np.ndarray, spec: WhistleSpec | None = None, t0: float = 0.0):
    """Whistles in mono ``samples`` at ``RATE`` (one block: for short clips and tests)."""
    spec = spec or WhistleSpec()
    return find_whistles(frame_features(samples, t0, spec), spec)


# -- the referee ------------------------------------------------------------------------


def referee_pitch(whistles: list[Whistle], spec: RefereeSpec | None = None) -> float | None:
    """The referee's whistle pitch, from the clear whistles (None: too few)."""
    spec = spec or RefereeSpec()
    clear = [
        w.pitch
        for w in whistles
        if w.seconds >= spec.clear_seconds
        and w.jitter <= spec.clear_jitter
        and w.peak >= spec.clear_peak
    ]
    if len(clear) < spec.min_clear:
        return None
    # The densest pitch among them: other whistles and voices are spread out.
    pitches = np.array(clear)
    support = [(np.sum(np.abs(pitches - p) <= spec.pitch_window), p) for p in pitches]
    best = max(n for n, _ in support)
    centre = np.median([p for n, p in support if n == best])
    return float(np.median(pitches[np.abs(pitches - centre) <= spec.pitch_window]))


def referee_whistles(
    whistles: list[Whistle], pitch: float | None, spec: RefereeSpec | None = None
) -> list[Whistle]:
    """The whistles with ``referee`` set: steady and, if known, near the referee's pitch."""
    spec = spec or RefereeSpec()
    out = []
    for w in whistles:
        steady = w.jitter <= spec.steady_jitter
        near = pitch is None or abs(w.pitch - pitch) <= spec.pitch_window
        out.append(w.model_copy(update={"referee": bool(steady and near)}))
    return out


# -- audio of a video -------------------------------------------------------------------


class Recording(BaseModel):
    """One video file's audio: its whistles and where it sits in time."""

    path: str
    #: Seconds of its stream timeline that the audio covers.
    duration: float
    #: Wall-clock start (container creation time), if known.
    created: _dt.datetime | None = None
    #: The video stream's time base and first pts, for mapping times to pts.
    time_base: str
    start_pts: int = 0
    whistles: list[Whistle] = []

    def pts(self, seconds: float) -> int:
        """Video pts at ``seconds`` of the stream timeline."""
        return int(round(Fraction(seconds).limit_denominator(10**6) / Fraction(self.time_base)))


def audio_blocks(path, progress=None, cancel=None) -> Iterator[tuple[float, np.ndarray]]:
    """``(t0, samples)`` blocks of the first audio track, mono at ``RATE``; ``t0`` is the
    stream time (s) of the first sample. Consecutive blocks overlap by one frame length
    minus a hop, so no frame is lost on the seams."""
    import av

    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError(f"{path} has no audio track")
        stream = container.streams.audio[0]
        total = float(stream.duration * stream.time_base) if stream.duration else None
        resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
        buffer = np.zeros(0, np.float32)
        t0: float | None = None
        block = int(BLOCK_SECONDS * RATE)
        for frame in container.decode(stream):
            if cancel is not None:
                cancel.check()
            if t0 is None:
                t0 = float((frame.pts or 0) * stream.time_base)
            for out in resampler.resample(frame):
                buffer = np.concatenate([buffer, out.to_ndarray().reshape(-1)])
            if len(buffer) >= block + N_FFT:
                usable = (len(buffer) - N_FFT) // HOP * HOP
                yield t0, buffer[: usable + N_FFT - HOP]
                buffer = buffer[usable:]
                t0 += usable / RATE
                if progress is not None and total:
                    progress(min(0.999, t0 / total))
        for out in resampler.resample(None):
            buffer = np.concatenate([buffer, out.to_ndarray().reshape(-1)])
        if t0 is not None and len(buffer) >= N_FFT:
            yield t0, buffer


def whistles_in_video(
    path: str | os.PathLike[str],
    spec: WhistleSpec | None = None,
    *,
    progress=None,
    cancel=None,
) -> Recording:
    """The whistles of a video's audio track (a job, see ``openpitch.core.jobs``)."""
    import av

    from openpitch.core.jobs import checked_progress

    spec = spec or WhistleSpec()
    report = checked_progress(progress, cancel)
    report(0.0)
    with av.open(str(path)) as container:
        video = container.streams.video[0] if container.streams.video else None
        audio = container.streams.audio[0] if container.streams.audio else None
        duration = 0.0
        if audio is not None and audio.duration:
            duration = float(audio.duration * audio.time_base)
        elif container.duration:
            duration = container.duration / 1_000_000
        created = _creation_time(container.metadata.get("creation_time"))
        time_base = str(video.time_base) if video is not None else "1/1000"
        start_pts = int(video.start_time or 0) if video is not None else 0
    parts = [frame_features(s, t0, spec) for t0, s in audio_blocks(path, report, cancel)]
    whistles = find_whistles(_Frames.concat(parts), spec)
    report(1.0)
    return Recording(
        path=str(path),
        duration=duration,
        created=created,
        time_base=time_base,
        start_pts=start_pts,
        whistles=whistles,
    )


def _creation_time(value: str | None) -> _dt.datetime | None:
    if not value:
        return None
    try:
        return _dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


STAGE = "whistles"


# -- the playing time ---------------------------------------------------------------------


class PeriodSuggestion(BaseModel):
    """Suggested playing time in one file: ``[start, end)`` seconds of its stream time."""

    path: str
    start: float
    end: float
    pts_start: int
    pts_end: int
    #: What the start and end are: "whistle", "file start", "file end", "recording end".
    start_from: str
    end_from: str
    #: 0..1: high for a start and end on referee whistles.
    confidence: float
    #: Which half (0, 1, ...) over all recordings given.
    half: int


def suggest_periods(
    recordings: list[Recording], spec: RefereeSpec | None = None
) -> tuple[list[PeriodSuggestion], float | None]:
    """Suggested playing time over ``recordings`` (in recording order), and the referee
    pitch used. A half may span several files of one recording."""
    spec = spec or RefereeSpec()
    pitch = referee_pitch([w for r in recordings for w in r.whistles], spec)
    # One timeline: wall-clock seconds if every file has its creation time, else each
    # file after the previous with a break between them.
    offsets: list[float] = []
    if recordings and all(r.created is not None for r in recordings):
        first = recordings[0].created
        offsets = [(r.created - first).total_seconds() for r in recordings]  # type: ignore[operator]
    else:
        for i in range(len(recordings)):
            prev_end = offsets[-1] + recordings[i - 1].duration if i else 0.0
            offsets.append(prev_end + (spec.min_break if i else 0.0))
    continues = [False] + [
        abs(offsets[i] - (offsets[i - 1] + recordings[i - 1].duration)) <= spec.continuation
        for i in range(1, len(recordings))
    ]
    events: list[tuple[float, str, int, Whistle | None]] = []
    for i, rec in enumerate(recordings):
        for w in referee_whistles(rec.whistles, pitch, spec):
            if w.referee:
                events.append((offsets[i] + w.start, "whistle", i, w))
        if i + 1 == len(recordings) or not continues[i + 1]:
            events.append((offsets[i] + rec.duration, "recording end", i, None))
    events.sort(key=lambda e: e[0])

    halves: list[tuple[float, str, float, str, float]] = []  # start, from, end, from, conf
    state_start: tuple[float, str, float] | None = None
    last_end = -np.inf
    for t, what, _i, w in events:
        if state_start is None:
            if what == "whistle" and t >= last_end + spec.min_break:
                state_start = (t, "whistle", 0.6 if w is not None and w.peak >= 25 else 0.4)
            continue
        start, start_from, start_conf = state_start
        if what == "recording end":
            halves.append((start, start_from, t, "recording end", min(start_conf, 0.3)))
            state_start, last_end = None, t
        elif w is not None and w.seconds >= spec.end_seconds and t - start >= spec.min_half:
            halves.append((start, start_from, t + w.seconds, "whistle", min(start_conf, 0.9)))
            state_start, last_end = None, t + w.seconds

    out: list[PeriodSuggestion] = []
    for h, (start, start_from, end, end_from, conf) in enumerate(halves):
        for i, rec in enumerate(recordings):
            a, b = offsets[i], offsets[i] + rec.duration
            lo, hi = max(start, a), min(end, b)
            if hi <= lo:
                continue
            s_from = start_from if start >= a else "file start"
            e_from = end_from if end <= b else "file end"
            out.append(
                PeriodSuggestion(
                    path=rec.path,
                    start=round(lo - a, 3),
                    end=round(hi - a, 3),
                    pts_start=rec.pts(lo - a),
                    pts_end=rec.pts(hi - a),
                    start_from=s_from,
                    end_from=e_from,
                    confidence=round(conf, 2),
                    half=h,
                )
            )
    return out, pitch


def apply_periods(
    suggestions: list[PeriodSuggestion],
    whistle_spec: WhistleSpec | None = None,
    referee_spec: RefereeSpec | None = None,
) -> list[tuple[Path, SeedResult]]:
    """Seed suggested periods into their videos' annotations as ``period`` suggestions
    (docs/decisions/0005): Studio shows them to confirm, adjust or delete. A run
    repeated changes nothing; reviewed and rejected periods stay as the person left
    them. ``whistle_spec`` and ``referee_spec``: the settings the suggestions came from
    (their digest is recorded)."""
    from openpitch.core.schema.annotations import (
        PERIOD,
        Event,
        Generator,
        auto_id,
        open_for_video,
        params_digest,
    )
    from openpitch.core.video import load_frame_index

    generator = Generator(
        stage=STAGE,
        params=params_digest(
            {
                "whistle": (whistle_spec or WhistleSpec()).model_dump(),
                "referee": (referee_spec or RefereeSpec()).model_dump(),
            }
        ),
    )
    by_path: dict[str, list[PeriodSuggestion]] = {}
    for s in suggestions:
        by_path.setdefault(s.path, []).append(s)
    written = []
    for path, found in by_path.items():
        index = load_frame_index(path)
        annotations = open_for_video(path, index)
        content_hash = annotations.header.video.content_hash
        events = [
            Event(
                id=auto_id(content_hash, STAGE, PERIOD, s.pts_start, s.pts_end),
                event_type=PERIOD,
                pts_start=s.pts_start,
                pts_end=s.pts_end,
                title=f"Playing time {s.half + 1} (from whistles)",
                source="auto",
                status="suggested",
                generator=generator,
                confidence=s.confidence,
            )
            for s in found
        ]
        written.append((annotations.path, annotations.seed(events, STAGE)))
    return written
