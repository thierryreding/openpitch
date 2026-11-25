# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic sound scenes heard by two cameras, and videos that carry them (the audio
sync and the stitch of two cameras)."""

from __future__ import annotations

import av
import numpy as np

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


def video_with_audio(
    path,
    samples: np.ndarray,
    created: str,
    fps: int = 10,
    frame=None,
    size: tuple[int, int] = (64, 48),
    codec: str = "libx264",
):
    """A video of ``samples`` (mono at ``RATE``) as stereo AAC, with ``creation_time``
    ``created``. ``frame(i)`` gives frame ``i`` (RGB, ``size``); default black."""
    rate = 48000
    up = np.interp(
        np.arange(int(len(samples) * rate / RATE)) / rate, np.arange(len(samples)) / RATE, samples
    )
    with av.open(str(path), "w") as out:
        out.metadata["creation_time"] = created
        video = out.add_stream(codec, rate=fps)
        video.width, video.height, video.pix_fmt = size[0], size[1], "yuv420p"
        audio = out.add_stream("aac", rate=rate)
        audio.layout = "stereo"
        black = np.zeros((size[1], size[0], 3), np.uint8)
        for i in range(int(len(samples) / RATE * fps)):
            image = black if frame is None else frame(i)
            vf = av.VideoFrame.from_ndarray(image, format="rgb24")
            vf.pts = i
            for packet in video.encode(vf):
                out.mux(packet)
        for packet in video.encode(None):
            out.mux(packet)
        for start in range(0, len(up), 1024):
            chunk = up[start : start + 1024].astype(np.float32)
            af = av.AudioFrame.from_ndarray(
                np.stack([chunk, chunk]), format="fltp", layout="stereo"
            )
            af.sample_rate, af.pts = rate, start
            for packet in audio.encode(af):
                out.mux(packet)
        for packet in audio.encode(None):
            out.mux(packet)
    return path
