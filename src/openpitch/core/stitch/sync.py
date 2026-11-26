# SPDX-License-Identifier: GPL-3.0-or-later
"""Synchronize the two cameras of a recording by their audio (docs/design/panorama.md,
step 2).

Both cameras hear the same whistles, shouts and kicks from 10 cm apart. They start at
different moments and their clocks run at slightly different rates, so the relation
between their stream times is a straight line, found in two stages:

1. **Coarse.** The log energy of each track in 10 ms hops, with its slow changes (1 s)
   taken out, cross-correlated over a range of lags: a few seconds around the offset
   the files' own times suggest (``estimate_offset``: the creation times, whole
   seconds, and the modification times minus the durations, which the cameras write
   at the end of a recording), or every lag with enough overlap without them. When the
   narrow search finds no sync, every lag is searched. That finds the offset to a hop
   or so, however far apart the cameras were started.
2. **Fine.** Windows of the left track (10 s, spread over the overlap) are each
   searched for in the right track, within a second around the coarse offset, by
   GCC-PHAT: the cross-power spectrum normalized by its magnitude (so every frequency
   counts the same and the correlation peak is sharp), its inverse FFT, the argmax
   refined between samples by a parabola. A window's score is the peak over the
   standard deviation of the correlation; noise alone scores about 5, windows with a
   common sound tens to over a hundred. A straight line through the windows that
   score well (a robust fit: outliers by residual are dropped) gives offset and drift.

**Convention.** ``offset(t) = offset + drift * t`` (``drift`` = ``drift_ppm * 1e-6``),
with ``t`` in seconds of the left camera's stream timeline: a sound heard at left time
``t`` is heard at right time ``t - offset(t)``. ``offset > 0``: the right camera
started later than the left one (its stream time is behind). ``drift > 0``: the right
camera's clock runs slower than the left one's, so the offset grows.

Stream times are the files' own (seconds of the stream timeline, the same timeline as
the video pts). ``nearest_frames`` maps the left camera's frames to the right one's.
"""

from __future__ import annotations

import datetime as _dt
import math
import os
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from openpitch.core.video.index import FrameIndex


class SyncError(ValueError):
    """The two tracks could not be synchronized (no common sound, too little overlap)."""


class SyncSpec(BaseModel):
    """Audio sync settings."""

    model_config = ConfigDict(frozen=True)

    #: Analysis sample rate (Hz).
    rate: int = 16000
    #: Coarse stage: envelope hop and the slow changes removed from it (s).
    hop: float = 0.01
    smooth: float = 1.0
    #: Lags searched around the offset the files' times suggest (s); every lag is
    #: searched when that finds no sync.
    margin: float = 10.0
    #: Shortest overlap a coarse lag may leave (s); less if a track is shorter.
    min_overlap: float = 30.0
    #: Fine stage: window length, spacing (s) and the least number of windows.
    window: float = 10.0
    step: float = 30.0
    min_count: int = 10
    #: Search around the coarse offset (s); it must hold the drift over the overlap.
    search: float = 1.0
    #: Frequencies used by GCC-PHAT (Hz): wind and hum below are left out.
    band: tuple[float, float] = (100.0, 7000.0)
    #: A window takes part in the fit from this score (peak / std of the correlation).
    min_score: float = 8.0
    #: Largest residual of a window kept in the fit (ms).
    max_residual: float = 2.0
    #: Fewer windows than this in the fit: no sync (``SyncError``).
    min_windows: int = 3
    #: The result is confident with at least this fraction of the windows in the fit.
    confident_fraction: float = 0.25


class SyncWindow(BaseModel):
    """One fine-stage window."""

    #: Centre of the window, left stream seconds.
    time: float
    #: Measured offset there (s), and the score of the correlation peak.
    offset: float
    score: float
    #: Whether it is in the line fit.
    used: bool = False


class SyncResult(BaseModel):
    """How the right camera's stream time relates to the left one's (see the module
    docstring for the convention)."""

    #: Offset at left time 0 (s): > 0, the right camera started later.
    offset: float
    #: Drift of the offset (ppm of left time): > 0, the right camera's clock is slower.
    drift_ppm: float
    #: Standard deviation of the fit's residuals (ms).
    residual_ms: float
    windows_used: int
    windows_total: int
    #: Left stream seconds both tracks cover.
    overlap: tuple[float, float]
    #: Coarse stage: the offset it found, its score, the offset expected from the
    #: files' times (None without them) and where that came from.
    coarse_offset: float
    coarse_score: float
    expected_offset: float | None = None
    expected_from: str | None = None
    #: "narrow" (around the expected offset) or "every lag".
    searched: str = "every lag"
    #: Enough windows agree (``SyncSpec.confident_fraction``).
    confident: bool
    method: str = "audio: envelope correlation, then GCC-PHAT windows and a line fit"
    left: str | None = None
    right: str | None = None
    windows: list[SyncWindow] = []

    @property
    def drift(self) -> float:
        return self.drift_ppm * 1e-6

    def offset_at(self, left_time: float) -> float:
        return self.offset + self.drift * left_time

    def right_time(self, left_time):
        """Right stream time (s) of left stream time ``left_time`` (scalar or array)."""
        return np.asarray(left_time) * (1 - self.drift) - self.offset

    def left_time(self, right_time):
        """Left stream time (s) of right stream time ``right_time`` (scalar or array)."""
        return (np.asarray(right_time) + self.offset) / (1 - self.drift)

    def shifted(self, seconds: float) -> SyncResult:
        """The same sync with the offset changed by ``seconds`` (a shift by hand): > 0
        shows the right camera earlier, as if it had started later."""
        return self.model_copy(update={"offset": self.offset + seconds})

    def swapped(self) -> SyncResult:
        """The same sync seen from the right camera (it becomes the left one)."""
        d = self.drift
        offset = -self.offset / (1 - d)
        lo, hi = (float(self.right_time(t)) for t in self.overlap)
        return self.model_copy(
            update={
                "offset": offset,
                "drift_ppm": (1 - 1 / (1 - d)) * 1e6,
                "overlap": (lo, hi),
                "coarse_offset": -self.coarse_offset,
                "expected_offset": None if self.expected_offset is None else -self.expected_offset,
                "left": self.right,
                "right": self.left,
                "windows": [],
            }
        )

    @classmethod
    def by_hand(cls, offset: float, left: str | None = None, right: str | None = None):
        """A sync set by a person, without drift (when the audio has no common sound)."""
        return cls(
            offset=offset,
            drift_ppm=0.0,
            residual_ms=0.0,
            windows_used=0,
            windows_total=0,
            overlap=(0.0, 0.0),
            coarse_offset=offset,
            coarse_score=0.0,
            confident=False,
            method="by hand",
            left=left,
            right=right,
        )


# -- coarse: energy envelopes --------------------------------------------------------------


def envelope(samples: np.ndarray, rate: int, hop: float, smooth: float) -> np.ndarray:
    """Log energy per ``hop`` seconds, minus its moving average over ``smooth`` seconds
    (so loudness changes of minutes and the cameras' gains do not count)."""
    n = int(round(hop * rate))
    count = len(samples) // n
    if count == 0:
        return np.zeros(0)
    x = np.asarray(samples[: count * n], np.float64).reshape(count, n)
    power = np.mean(x * x, axis=1)
    floor = max(float(np.median(power)) * 1e-3, 1e-12)  # digital silence: -30 dB
    env = np.log(np.maximum(power, floor))
    k = max(1, int(round(smooth / hop)))
    c = np.concatenate([[0.0], np.cumsum(env)])
    lo = np.clip(np.arange(count) - k // 2, 0, count)
    hi = np.clip(np.arange(count) + k - k // 2, 0, count)
    return env - (c[hi] - c[lo]) / (hi - lo)


def coarse_lag(
    a: np.ndarray, b: np.ndarray, lags: tuple[int, int], min_overlap: int
) -> tuple[int, float]:
    """The lag ``L`` in ``[lags[0], lags[1]]`` (``a[i]`` matches ``b[i - L]``) with the
    highest normalized correlation over the overlap, and its score (peak over the
    standard deviation of the correlation over the lags)."""
    na, nb = len(a), len(b)
    lo_lag = max(lags[0], -(nb - min_overlap))
    hi_lag = min(lags[1], na - min_overlap)
    if na == 0 or nb == 0 or hi_lag < lo_lag:
        raise SyncError("the tracks do not overlap enough for the lags searched")
    n = 1 << int(math.ceil(math.log2(na + nb)))
    full = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)
    lag = np.arange(lo_lag, hi_lag + 1)
    corr = full[lag % n]
    # Normalize by the energies of the overlapping parts.
    ca = np.concatenate([[0.0], np.cumsum(a * a)])
    cb = np.concatenate([[0.0], np.cumsum(b * b)])
    i0 = np.maximum(0, lag)
    i1 = np.minimum(na, nb + lag)
    energy = (ca[i1] - ca[i0]) * (cb[i1 - lag] - cb[i0 - lag])
    corr = corr / np.sqrt(np.maximum(energy, 1e-12))
    k = int(np.argmax(corr))
    std = float(np.std(corr))
    score = float((corr[k] - np.median(corr)) / std) if std > 0 else 0.0
    return int(lag[k]), score


# -- fine: GCC-PHAT ------------------------------------------------------------------------


def gcc_phat(
    window: np.ndarray,
    segment: np.ndarray,
    rate: int | None = None,
    band: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Where ``window`` best matches in ``segment``: the position ``m`` (samples, refined
    between samples) such that ``window[n]`` matches ``segment[m + n]``, with ``0 <= m
    <= len(segment) - len(window)``, and the score of the peak (over the standard
    deviation of the correlation there). ``band`` (Hz, with ``rate``) limits the
    frequencies used."""
    w, s = len(window), len(segment)
    if w == 0 or s < w:
        raise ValueError("the segment must be at least as long as the window")
    n = 1 << int(math.ceil(math.log2(w + s)))
    spec = np.conj(np.fft.rfft(window, n)) * np.fft.rfft(segment, n)
    spec /= np.abs(spec) + 1e-12 * float(np.abs(spec).max() or 1.0)
    if band is not None and rate is not None:
        f = np.fft.rfftfreq(n, 1 / rate)
        spec[(f < band[0]) | (f > band[1])] = 0
    r = np.fft.irfft(spec, n)[: s - w + 1]
    k = int(np.argmax(r))
    std = float(np.std(r))
    score = float(r[k] / std) if std > 0 else 0.0
    shift = 0.0
    if 0 < k < len(r) - 1:
        ym, y0, yp = r[k - 1], r[k], r[k + 1]
        denom = ym - 2 * y0 + yp
        if denom < 0:
            shift = float(np.clip(0.5 * (ym - yp) / denom, -0.5, 0.5))
    return k + shift, score


def fit_line(times: np.ndarray, offsets: np.ndarray, max_residual: float) -> np.ndarray:
    """Which of the points are on the robust line through them: Theil-Sen first (the
    median of the pairwise slopes), then least squares on the points within
    ``max_residual`` (s) and well within the spread of the residuals."""
    t, y = np.asarray(times, float), np.asarray(offsets, float)
    if len(t) < 2:
        return np.ones(len(t), bool)
    i, j = np.triu_indices(len(t), 1)
    dt = t[j] - t[i]
    ok = dt != 0
    slope = float(np.median((y[j] - y[i])[ok] / dt[ok])) if ok.any() else 0.0
    intercept = float(np.median(y - slope * t))
    keep = np.ones(len(t), bool)
    for _ in range(3):
        res = y - (intercept + slope * t)
        mad = float(np.median(np.abs(res[keep] - np.median(res[keep])))) * 1.4826
        keep = np.abs(res) <= min(max_residual, max(5 * mad, 2.5e-4))
        if keep.sum() < 2:
            break
        slope, intercept = np.polyfit(t[keep], y[keep], 1)
    return keep


# -- both stages ---------------------------------------------------------------------------


def sync_samples(
    left: np.ndarray,
    right: np.ndarray,
    spec: SyncSpec | None = None,
    *,
    left_t0: float = 0.0,
    right_t0: float = 0.0,
    expected: float | None = None,
    progress=None,
) -> SyncResult:
    """Synchronize two mono tracks at ``spec.rate`` whose first samples are at stream
    times ``left_t0`` and ``right_t0``. ``expected``: the offset the creation times
    suggest (the coarse stage searches ``spec.margin`` around it), or None to search
    every lag. Raises ``SyncError`` when too few windows agree."""
    spec = spec or SyncSpec()
    rate = spec.rate
    left = np.asarray(left, np.float32)
    right = np.asarray(right, np.float32)
    left_end = left_t0 + len(left) / rate
    right_end = right_t0 + len(right) / rate

    # Coarse: offset = left_t0 - right_t0 + lag * hop.
    hop_n = int(round(spec.hop * rate))
    hop = hop_n / rate
    env_a = envelope(left, rate, hop, spec.smooth)
    env_b = envelope(right, rate, hop, spec.smooth)
    base = left_t0 - right_t0
    if expected is None:
        lags = (-len(env_b), len(env_a))
    else:
        lags = (
            int(math.floor((expected - spec.margin - base) / hop)),
            int(math.ceil((expected + spec.margin - base) / hop)),
        )
    shorter = min(len(env_a), len(env_b))
    min_overlap = min(int(spec.min_overlap / hop), shorter // 2)
    lag, coarse_score = coarse_lag(env_a, env_b, lags, max(1, min_overlap))
    coarse = base + lag * hop

    # Fine: windows of the left track whose search range lies in the right track.
    w = int(round(spec.window * rate))
    s = int(round(spec.search * rate))
    first = max(left_t0, right_t0 + coarse + spec.search)
    last = min(left_end - spec.window, right_end + coarse - spec.window - spec.search)
    overlap = (max(left_t0, right_t0 + coarse), min(left_end, right_end + coarse))
    if last < first:
        raise SyncError(
            f"the tracks overlap too little for a {spec.window:g} s window"
            f" (coarse offset {coarse:.2f} s)"
        )
    count = max(int((last - first) // spec.step) + 1, spec.min_count)
    starts = np.linspace(first, last, count) if count > 1 else np.array([first])
    windows: list[SyncWindow] = []
    for k, start in enumerate(starts):
        ia = int(round((start - left_t0) * rate))
        jb = int(round((start - coarse - right_t0) * rate)) - s
        ia = min(max(ia, 0), len(left) - w)
        jb = min(max(jb, 0), len(right) - w - 2 * s)
        m, score = gcc_phat(left[ia : ia + w], right[jb : jb + w + 2 * s], rate, spec.band)
        t_a = left_t0 + ia / rate
        t_b = right_t0 + (jb + m) / rate
        windows.append(SyncWindow(time=t_a + spec.window / 2, offset=t_a - t_b, score=score))
        if progress is not None:
            progress((k + 1) / len(starts))

    good = [i for i, win in enumerate(windows) if win.score >= spec.min_score]
    times = np.array([windows[i].time for i in good])
    offsets = np.array([windows[i].offset for i in good])
    keep = fit_line(times, offsets, spec.max_residual / 1000) if good else np.zeros(0, bool)
    used = [i for i, k in zip(good, keep, strict=True) if k]
    if len(used) < spec.min_windows:
        raise SyncError(
            f"no common sound: {len(used)} of {len(windows)} windows agree"
            f" (coarse offset {coarse:.2f} s, score {coarse_score:.1f})"
        )
    for i in used:
        windows[i].used = True
    t_used = np.array([windows[i].time for i in used])
    y_used = np.array([windows[i].offset for i in used])
    if np.ptp(t_used) > 0:
        slope, intercept = np.polyfit(t_used, y_used, 1)
    else:
        slope, intercept = 0.0, float(np.mean(y_used))
    residual = y_used - (intercept + slope * t_used)
    confident = len(used) >= max(spec.min_windows, spec.confident_fraction * len(windows))
    return SyncResult(
        offset=float(intercept),
        drift_ppm=float(slope * 1e6),
        residual_ms=float(np.std(residual) * 1000),
        windows_used=len(used),
        windows_total=len(windows),
        overlap=(float(overlap[0]), float(overlap[1])),
        coarse_offset=float(coarse),
        coarse_score=coarse_score,
        expected_offset=expected,
        searched="every lag" if expected is None else "narrow",
        confident=bool(confident),
        windows=windows,
    )


class StartEstimate(BaseModel):
    """The offset the files' own times suggest (same convention as ``SyncResult``)."""

    offset: float | None
    #: Where the two starts came from: "file times" (both from the modification time
    #: minus the duration), "creation times" (both), "file and creation times" (one
    #: each), or None.
    source: str | None
    from_creation: float | None = None
    from_file_times: float | None = None


#: Creation times (whole seconds) and file times agree within this (s).
AGREE = 3.0


def recording_start(
    created: _dt.datetime | None, end: float | None, duration: float | None
) -> tuple[float | None, str | None]:
    """When one file's recording started (POSIX s), and from what: its modification
    time (``end``) minus its ``duration`` ("file times", finer) when that agrees with
    its creation time within ``AGREE`` or it has none, else the creation time ("creation
    time"). A copy or a later ``openpitch join`` resets the modification time, which the
    creation time then catches. A creation time without a time zone is not used."""
    created_s = created.timestamp() if created is not None and created.tzinfo else None
    from_files = end - duration if end is not None and duration is not None else None
    if from_files is not None and (created_s is None or abs(from_files - created_s) <= AGREE):
        return from_files, "file times"
    if created_s is not None:
        return created_s, "creation time"
    return None, None


def estimate_offset(
    created: tuple[_dt.datetime | None, _dt.datetime | None],
    ends: tuple[float | None, float | None],
    durations: tuple[float | None, float | None],
) -> StartEstimate:
    """The start offset from the files' times: each file's start from
    ``recording_start`` (its creation time in ``created``, its modification time in
    ``ends`` minus its duration), so that a file whose modification time was reset does
    not count, also when the other file has no creation time."""
    from_creation = None
    if created[0] is not None and created[1] is not None:
        try:
            from_creation = (created[1] - created[0]).total_seconds()
        except TypeError:  # one with a time zone, one without
            from_creation = None
    from_files = None
    if None not in ends and None not in durations:
        from_files = (ends[1] - durations[1]) - (ends[0] - durations[0])  # type: ignore[operator]
    (a, how_a), (b, how_b) = (
        recording_start(c, e, d) for c, e, d in zip(created, ends, durations, strict=True)
    )
    if a is None or b is None:
        return StartEstimate(
            offset=None, source=None, from_creation=from_creation, from_file_times=from_files
        )
    if how_a == how_b == "file times":
        source = "file times"
    elif how_a == how_b:
        source = "creation times"
    else:
        source = "file and creation times"
    return StartEstimate(
        offset=b - a, source=source, from_creation=from_creation, from_file_times=from_files
    )


def file_times(path) -> tuple[float | None, float | None]:
    """Modification time (POSIX s) and duration (s) of a media file."""
    import av

    try:
        end = os.stat(path).st_mtime
        with av.open(str(path)) as container:
            duration = container.duration / 1e6 if container.duration else None
    except (OSError, av.error.FFmpegError):
        return None, None
    return end, duration


def sync_videos(
    left: str | os.PathLike[str],
    right: str | os.PathLike[str],
    spec: SyncSpec | None = None,
    *,
    progress=None,
    cancel=None,
) -> SyncResult:
    """Synchronize two videos of one scene by their first audio tracks (a job, see
    ``openpitch.core.jobs``). The files' times (``estimate_offset``) narrow the coarse
    search; without them, or when that finds no sync, every lag is searched. Raises
    ``SyncError`` (a ``ValueError``) when it fails."""
    from openpitch.core.audio import creation_time, decode_mono
    from openpitch.core.jobs import checked_progress

    spec = spec or SyncSpec()
    report = checked_progress(progress, cancel)
    report(0.0)
    (end_a, dur_a), (end_b, dur_b) = file_times(left), file_times(right)
    estimate = estimate_offset(
        (creation_time(left), creation_time(right)), (end_a, end_b), (dur_a, dur_b)
    )
    t0a, a = decode_mono(left, spec.rate, lambda f: report(0.45 * f), cancel)
    t0b, b = decode_mono(right, spec.rate, lambda f: report(0.45 + 0.45 * f), cancel)

    def run(expected: float | None) -> SyncResult:
        return sync_samples(
            a,
            b,
            spec,
            left_t0=t0a,
            right_t0=t0b,
            expected=expected,
            progress=lambda f: report(0.9 + 0.1 * f),
        )

    result: SyncResult | None = None
    if estimate.offset is not None:
        try:
            result = run(estimate.offset)
        except SyncError:
            result = None
        if result is not None and not result.confident:
            try:
                wide = run(None)
            except SyncError:
                wide = None
            if wide is not None and wide.windows_used > result.windows_used:
                result = wide
    if result is None:
        result = run(None)
    report(1.0)
    return result.model_copy(
        update={
            "left": str(left),
            "right": str(right),
            "expected_offset": estimate.offset,
            "expected_from": estimate.source,
        }
    )


def nearest_frames(
    result: SyncResult,
    left: FrameIndex,
    right: FrameIndex,
    frames: np.ndarray | None = None,
) -> np.ndarray:
    """For each frame of the left video (``frames``, default all), the nearest frame of
    the right one by the sync (by pts, in each video's own time base), or -1 where the
    time falls outside the right video (before its first frame by more than half a
    frame interval, or after its end)."""
    idx = np.arange(len(left)) if frames is None else np.asarray(frames, np.int64)
    t_left = left.pts[idx].astype(np.float64) * float(left.time_base)
    target = result.right_time(t_left) / float(right.time_base)  # right pts, fractional
    pts = right.pts.astype(np.float64)
    best = np.zeros(len(idx), np.int64)
    if len(pts) > 1:
        i = np.clip(np.searchsorted(pts, target), 1, len(pts) - 1)
        before = np.abs(target - pts[i - 1]) <= np.abs(pts[i] - target)
        best = np.where(before, i - 1, i).astype(np.int64)
    outside = (target < pts[0] - right.frame_interval / 2) | (target >= right.end_pts)
    return np.where(outside, -1, best)
