# SPDX-License-Identifier: GPL-3.0-or-later
"""Preview proxies: small copies of a video for smooth playback and scrubbing.

4K HEVC, and the tiled 4K60 10-bit Osmo footage most of all, does not decode in real
time on a laptop without a working hardware decoder (docs/design/video.md). A proxy is
a low-resolution copy with the same timeline: Studio shows it, while the timeline,
markers and export use the original (docs/decisions/0006).

Where a proxy comes from, in order (``find_proxy``):
- one made by ``make_proxy`` (``openpitch proxy``), kept in the cache by the original's
  fingerprint, since it can always be made again;
- a camera's own: DJI's ``.LRF`` next to the ``.MP4`` (960x720 H.264, keyframes at the
  same times as the MP4).

A proxy is used only if its timeline matches the original's (``check_proxy``). Times
map through seconds from the first frame of each file, since the frame rates and time
bases may differ (the LRF of 59.94 fps footage has 29.97 fps).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from openpitch.core.video.index import FrameIndex, load_frame_index

#: Proxies are made to fit this height (never upscaled), like DJI's LRF files.
PROXY_HEIGHT = 720
#: Keyframe interval of made proxies: short, so exact frames decode fast.
PROXY_KEYFRAME_SECONDS = 0.5
#: The proxy's duration may differ from the original's by this much (seconds) plus
#: one frame of each.
DURATION_SLACK = 0.05


def proxy_cache_path(content_hash: str) -> Path:
    """Where ``make_proxy`` puts the proxy of the video with this fingerprint."""
    from openpitch.core.cache import cache_dir

    scheme, _, digest = content_hash.partition(":")
    return cache_dir() / "proxies" / f"{scheme}-{digest}.mp4"


def camera_proxy(video: str | os.PathLike[str]) -> Path | None:
    """A proxy the camera wrote next to ``video`` (DJI ``.LRF``), if there is one."""
    video = Path(video)
    if video.suffix.lower() != ".mp4":
        return None
    for suffix in (".LRF", ".lrf"):
        candidate = video.with_suffix(suffix)
        if candidate.is_file():
            return candidate
    return None


def camera_original(path: str | os.PathLike[str]) -> Path | None:
    """The recording a camera proxy (DJI ``.LRF``) belongs to, if it is next to it.

    A proxy is the same recording at a lower resolution, so it has no annotations or
    analyses of its own: they belong to the original, in the original's pts.
    """
    path = Path(path)
    if path.suffix.lower() != ".lrf":
        return None
    for suffix in (".MP4", ".mp4"):
        candidate = path.with_suffix(suffix)
        if candidate.is_file():
            return candidate
    return None


def check_proxy(original: FrameIndex, proxy: FrameIndex) -> str | None:
    """Why ``proxy`` cannot stand in for ``original`` (None: it can)."""
    a = original.seconds(original.end_pts - original.pts_of(0))
    b = proxy.seconds(proxy.end_pts - proxy.pts_of(0))
    slack = (
        DURATION_SLACK
        + original.seconds(original.frame_interval)
        + proxy.seconds(proxy.frame_interval)
    )
    if abs(a - b) > slack:
        return f"its duration ({b:.3f} s) differs from the video's ({a:.3f} s)"
    return None


@dataclass(frozen=True)
class Proxy:
    """A proxy file and the mapping between its frames and the original's."""

    path: Path
    index: FrameIndex
    original: FrameIndex
    #: "made" (``make_proxy``) or "camera" (e.g. DJI LRF).
    kind: str

    def to_proxy(self, frame: int) -> int:
        """The proxy frame on screen when the original shows ``frame``."""
        o, p = self.original, self.index
        t = o.pts_of(frame) - o.pts_of(0)
        pts = p.pts_of(0) + round(t * o.time_base / p.time_base)
        return p.frame_at(min(max(pts, p.pts_of(0)), p.end_pts - 1))

    def to_original(self, frame: int) -> int:
        """The original frame on screen when the proxy shows ``frame`` starts."""
        o, p = self.original, self.index
        t = p.pts_of(frame) - p.pts_of(0)
        pts = o.pts_of(0) + round(t * p.time_base / o.time_base)
        return o.frame_at(min(max(pts, o.pts_of(0)), o.end_pts - 1))


def find_proxy(video: str | os.PathLike[str], original: FrameIndex) -> Proxy | None:
    """The best usable proxy of ``video``, or None (see the module docstring)."""
    candidates: list[tuple[Path, str]] = []
    if original.content_hash:
        made = proxy_cache_path(original.content_hash)
        if made.is_file():
            candidates.append((made, "made"))
    camera = camera_proxy(video)
    if camera is not None:
        candidates.append((camera, "camera"))
    for path, kind in candidates:
        try:
            index = load_frame_index(path)
        except Exception:  # unreadable or damaged: try the next
            continue
        if check_proxy(original, index) is None:
            return Proxy(path, index, original, kind)
    return None


def make_proxy(
    video: str | os.PathLike[str],
    *,
    output: str | os.PathLike[str] | None = None,
    height: int = PROXY_HEIGHT,
    encoder: str = "auto",
    progress=None,
    cancel=None,
) -> Path:
    """Make a proxy of ``video`` (a job, see ``openpitch.core.jobs``): H.264 at
    ``height``, keyframes every ``PROXY_KEYFRAME_SECONDS``, same timestamps, no audio.
    By default it goes to the cache (``proxy_cache_path``), where ``find_proxy`` finds it.
    """
    from openpitch.core.jobs import checked_progress
    from openpitch.core.video.recode import RecodeSettings, recode

    video = Path(video)
    if output is None:
        index = load_frame_index(video)
        assert index.content_hash is not None
        output = proxy_cache_path(index.content_hash)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    settings = RecodeSettings(
        height=height,
        profile="small",
        codec="h264",
        encoder=encoder,
        container="mp4",
        audio="none",
        keyframe_seconds=PROXY_KEYFRAME_SECONDS,
    )
    recode(video, output, settings, progress=checked_progress(progress, cancel))
    return output
