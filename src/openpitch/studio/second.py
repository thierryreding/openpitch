# SPDX-License-Identifier: GPL-3.0-or-later
"""The second camera of a two-camera rig, shown next to the main video (view only).

People judge the overlap and the sync of the two cameras themselves
(docs/decisions/0014); the panorama is still the video that is clipped and analyzed
(docs/decisions/0012). The main video owns the timeline, clips, annotations and
overlays. The second camera follows it: for the main frame on screen it shows its
nearest frame in time by the sync (``nearest_frames``, by pts), decoded on a frame
server of its own (on its proxy, like the main preview), so the UI thread never
decodes. A shift by hand is added to the sync's offset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Signal

from openpitch.core.stitch.sync import SyncResult, nearest_frames
from openpitch.core.video import FrameIndex
from openpitch.studio.frames import FrameServer, Mode, OpenedVideo, Shown


def camera_name(path: Path) -> str:
    """The folder and the file name: two cameras' files often have the same name."""
    return f"{path.parent.name}/{path.name}" if path.parent.name else path.name


def describe_sync(sync: SyncResult | None, shift: float) -> str:
    """The sync for the status bar: when the second camera started, how it drifts,
    whether the audio windows agree, and the shift by hand."""
    if sync is None:
        offset = shift
        text = "offset by hand"
    else:
        offset = sync.offset + shift
        if sync.method == "by hand":
            text = "offset by hand"
        else:
            verdict = "in sync" if sync.confident else "uncertain, check by eye"
            text = (
                f"audio sync {sync.offset:+.4f} s, drift {sync.drift_ppm:+.1f} ppm,"
                f" {sync.windows_used} of {sync.windows_total} windows agree: {verdict}"
            )
    when = "after" if offset >= 0 else "before"
    head = f"second camera starts {abs(offset):.4f} s {when} the main one"
    if sync is not None and sync.method != "by hand" and shift:
        text += f"; shifted {shift:+.4f} s by hand"
    return f"{head} ({text})"


class SecondCamera(QObject):
    """The second camera's video, its frame server and its sync to the main video.

    ``follow`` is called for every main frame asked for; ``frameShown`` is emitted with
    the image to show (None: the second camera has no frame at that time, with
    ``note`` saying why)."""

    opened = Signal()
    failed = Signal(str)
    #: (QImage | None)
    frameShown = Signal(object)

    def __init__(self, hwaccel: str | None = "auto") -> None:
        super().__init__()
        self.server = FrameServer(hwaccel=hwaccel, name="second")
        # Bound methods, never lambdas (a lambda would run on the server's thread).
        self.server.opened.connect(self._opened)
        self.server.failed.connect(self._failed)
        self.server.frameReady.connect(self._frame_ready)
        self.server.start()
        self.path: Path | None = None
        self.video: OpenedVideo | None = None
        #: The sync from the audio or a stitch file (main = left), None before it.
        self.sync: SyncResult | None = None
        #: Seconds added to the sync's offset by hand.
        self.shift = 0.0
        #: The content hash the opened video must have (from a stitch file), if any.
        self.expected_hash: str | None = None
        #: The second camera's frame for the main frame asked for last (-1: none),
        #: and why there is none.
        self.wanted: int | None = None
        self.note = ""
        self._last: tuple[FrameIndex, int, Mode] | None = None

    # -- opening ----------------------------------------------------------------------

    @property
    def active(self) -> bool:
        return self.path is not None

    def open(self, path: Path, use_proxy: bool = True) -> None:
        self.path = Path(path)
        self.video = None
        self.wanted = None
        self.server.open(self.path, use_proxy=use_proxy)

    def close(self) -> None:
        self.path = self.video = self.sync = self.expected_hash = None
        self.shift = 0.0
        self.wanted = None
        self._last = None
        self.server.generation += 1  # drop frames still on their way

    def stop(self) -> None:
        self.server.stop()

    def _opened(self, video: OpenedVideo) -> None:
        if self.path is None or video.path != self.path:
            return
        self.video = video
        self.opened.emit()
        if self._last is not None:
            self.follow(*self._last)

    def _failed(self, message: str) -> None:
        if self.path is not None:
            self.close()
            self.failed.emit(message)

    # -- the sync ---------------------------------------------------------------------

    @property
    def offset(self) -> float:
        """The total offset (s): the sync's plus the shift by hand."""
        return (self.sync.offset if self.sync is not None else 0.0) + self.shift

    def effective_sync(self) -> SyncResult:
        base = self.sync if self.sync is not None else SyncResult.by_hand(0.0)
        return base.shifted(self.shift)

    def set_sync(self, sync: SyncResult | None) -> None:
        self.sync, self.shift = sync, 0.0
        self.refollow()

    def set_offset(self, offset: float) -> None:
        """Set the total offset by hand (the sync's drift stays)."""
        self.shift = offset - (self.sync.offset if self.sync is not None else 0.0)
        self.refollow()

    def frame_seconds(self) -> float:
        """The second camera's frame interval (s), for a nudge of one frame."""
        if self.video is None:
            return 1 / 30
        index = self.video.index
        return index.seconds(index.frame_interval)

    def nudge(self, seconds: float) -> None:
        """Show the second camera ``seconds`` later (> 0) or earlier."""
        self.shift -= seconds
        self.refollow()

    # -- following the main video -----------------------------------------------------

    def frame_for(self, index: FrameIndex, frame: int) -> int:
        """The second camera's frame nearest in time to main frame ``frame``, or -1."""
        assert self.video is not None
        sync = self.effective_sync()
        return int(nearest_frames(sync, index, self.video.index, np.array([frame]))[0])

    def follow(self, index: FrameIndex, frame: int, mode: Mode = "exact") -> None:
        self._last = (index, frame, mode)
        if self.video is None:
            return
        target = self.frame_for(index, frame)
        self.wanted = target
        if target < 0:
            sync = self.effective_sync()
            t = float(sync.right_time(index.seconds(index.pts_of(frame))))
            second = self.video.index
            start = second.seconds(int(second.pts[0]))
            self.note = (
                f"No frame of {camera_name(self.video.path)} here: it starts later"
                if t < start
                else f"No frame of {camera_name(self.video.path)} here: it has ended"
            )
            self.server.generation += 1  # frames asked for before are not wanted
            self.frameShown.emit(None)
            return
        self.note = ""
        self.server.request(target, mode)

    def refollow(self) -> None:
        if self._last is not None:
            index, frame, mode = self._last
            self.follow(index, frame, "exact" if mode == "keyframe" else mode)

    def _frame_ready(self, shown: Shown) -> None:
        if self.video is None or shown.generation != self.server.generation:
            return
        if self.wanted is None or self.wanted < 0:
            return
        self.frameShown.emit(shown.image)
