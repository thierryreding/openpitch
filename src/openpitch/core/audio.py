# SPDX-License-Identifier: GPL-3.0-or-later
"""Audio tracks of videos, decoded to mono float samples, and the recording start.

Shared by the analyses that listen to the recording (referee whistles, the sync of two
cameras). Times are seconds of the file's stream timeline, which is the timeline of the
video stream's pts too.
"""

from __future__ import annotations

import datetime as _dt
import os
from collections.abc import Callable, Iterator

import numpy as np


def mono_audio(
    path: str | os.PathLike[str],
    rate: int,
    progress: Callable[[float], None] | None = None,
    cancel=None,
) -> Iterator[tuple[float, np.ndarray]]:
    """Pieces ``(t0, samples)`` of the first audio track, mono float32 at ``rate``, in
    order and without gaps between them; ``t0`` is the stream time (s) of the piece's
    first sample. ``progress`` gets the fraction decoded, ``cancel`` (a ``CancelToken``)
    is checked for every decoded frame. Raises ``ValueError`` without an audio track."""
    import av

    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError(f"{path} has no audio track")
        stream = container.streams.audio[0]
        total = float(stream.duration * stream.time_base) if stream.duration else None
        resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
        t0: float | None = None
        done = 0  # samples yielded so far
        reported = 0.0
        for frame in container.decode(stream):
            if cancel is not None:
                cancel.check()
            if t0 is None:
                t0 = float((frame.pts or 0) * stream.time_base)
            for out in resampler.resample(frame):
                samples = out.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                yield t0 + done / rate, samples
                done += len(samples)
            if progress is not None and total:
                fraction = min(0.999, done / rate / total)
                if fraction - reported >= 0.002:
                    progress(fraction)
                    reported = fraction
        for out in resampler.resample(None):
            samples = out.to_ndarray().reshape(-1).astype(np.float32, copy=False)
            yield (t0 or 0.0) + done / rate, samples
            done += len(samples)


def decode_mono(
    path: str | os.PathLike[str],
    rate: int,
    progress: Callable[[float], None] | None = None,
    cancel=None,
) -> tuple[float, np.ndarray]:
    """The whole first audio track, mono float32 at ``rate``, and the stream time (s) of
    its first sample (see ``mono_audio``). About 4 MB per minute at 16 kHz."""
    t0: float | None = None
    pieces = []
    for start, samples in mono_audio(path, rate, progress, cancel):
        if t0 is None:
            t0 = start
        pieces.append(samples)
    data = np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
    return t0 or 0.0, data


def parse_creation_time(value: str | None) -> _dt.datetime | None:
    """A container ``creation_time`` tag (ISO 8601), or None if missing or malformed.
    FFmpeg joins a tag found twice with ";" (files joined by ``openpitch join`` read
    back that way): the first one counts."""
    for part in (value or "").split(";"):
        try:
            return _dt.datetime.fromisoformat(part.strip().replace("Z", "+00:00"))
        except ValueError:
            continue
    return None


def creation_time(path: str | os.PathLike[str]) -> _dt.datetime | None:
    """When the recording started (container, else first stream ``creation_time``)."""
    import av

    with av.open(str(path)) as container:
        found = parse_creation_time(container.metadata.get("creation_time"))
        if found is None:
            for stream in container.streams:
                found = parse_creation_time(stream.metadata.get("creation_time"))
                if found is not None:
                    break
    return found
