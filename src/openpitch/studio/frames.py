# SPDX-License-Identifier: GPL-3.0-or-later
"""Frame servers: open videos and decode preview frames, each on a thread of its own.

The UI thread never decodes. It posts requests; a server always serves the newest one
and drops the rest, so scrubbing and playback never queue up behind a slow decoder
(playback simply skips frames). Decoding is at preview size, which makes the RGB
conversion cheap (docs/design/video.md).

Two modes (docs/design/video.md, "Scrubbing"): ``keyframe`` shows the keyframe at or
before the frame (fast, while dragging), ``exact`` decodes that frame (stepping,
and after a drag), ``play`` is ``exact`` without caching the frames on the way. Markers
snap to keyframes anyway (docs/decisions/0006).

Frames are always numbered on the original's timeline. With a proxy
(``openpitch.core.video.proxy``) the preview server decodes the proxy and maps frames
through time, so what it shows may be a neighbour of the requested frame (the LRF of
60 fps footage has 30 fps). A second server on the original (``attach``) can then
decode the exact frame once the user stops moving.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal, Slot
from PySide6.QtGui import QImage

from openpitch.core.video import FrameIndex, VideoDecoder, VideoInfo, load_frame_index, probe
from openpitch.core.video.proxy import Proxy, find_proxy

Mode = Literal["keyframe", "exact", "play"]

#: Preview frames fit in this box (source pixels are kept for all coordinates).
PREVIEW_BOX = (1280, 960)
#: Frames before a requested one that are converted and cached on the way: stepping
#: back this far is free, and random access does not convert a whole GOP.
KEEP_BEFORE = 8


def preview_size(width: int, height: int, box: tuple[int, int] = PREVIEW_BOX) -> tuple[int, int]:
    """Decode size: fits in ``box``, keeps the aspect ratio, never upscales, even sizes."""
    scale = min(1.0, box[0] / width, box[1] / height)
    return max(2, round(width * scale / 2) * 2), max(2, round(height * scale / 2) * 2)


def typical_gop(index: FrameIndex) -> int:
    """Median keyframe spacing in frames: how far playback decodes on rather than seek."""
    keys = index.keyframes
    return int(np.median(np.diff(keys))) if len(keys) > 1 else len(index)


@dataclass(frozen=True)
class OpenedVideo:
    path: Path
    info: VideoInfo
    index: FrameIndex
    #: The proxy the preview decodes, or None when it decodes the original.
    proxy: Proxy | None
    #: Hardware device decoding the preview, or None for software.
    hwaccel: str | None


@dataclass(frozen=True)
class Shown:
    """A decoded preview frame."""

    #: The frame asked for, and the original frame whose time the image shows.
    requested: int
    frame: int
    image: QImage
    #: True if this is exactly ``frame`` of the original (not a proxy frame).
    exact: bool
    #: The server's ``generation`` when the frame was requested (stale if it differs).
    generation: int


class FrameServer(QObject):
    """Lives on its own thread (``start``). Talk to it through ``open``, ``attach`` and
    ``request``."""

    opened = Signal(object)  # OpenedVideo
    attached = Signal()
    failed = Signal(str)
    status = Signal(str)
    frameReady = Signal(object)  # Shown

    _openRequested = Signal(str, bool)
    _attachRequested = Signal(str, object)
    _wake = Signal()

    def __init__(
        self,
        hwaccel: str | None = "auto",
        name: str = "frames",
        box: tuple[int, int] | None = PREVIEW_BOX,
    ) -> None:
        """Frames are decoded to fit in ``box``; None decodes them at full size (the
        zoomed-in view's detail), without caching the frames on the way."""
        super().__init__()
        self.hwaccel = hwaccel
        self.box = box
        self.keep_before = KEEP_BEFORE if box is not None else 0
        self._decoder: VideoDecoder | None = None
        self._proxy: Proxy | None = None
        self._lock = threading.Lock()
        self._pending: tuple[int, Mode, int] | None = None
        #: Bumped by ``open`` and ``attach`` (UI thread): frames of an earlier video carry
        #: an older value and are ignored.
        self.generation = 0
        self._thread = QThread()
        self._thread.setObjectName(f"openpitch-{name}")
        self.moveToThread(self._thread)
        self._openRequested.connect(self._open)
        self._attachRequested.connect(self._attach)
        self._wake.connect(self._serve)

    # -- called from the UI thread ----------------------------------------------------

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._thread.quit()
        self._thread.wait()
        self._close()  # the thread has stopped, so this is safe here

    def open(self, path: str | Path, use_proxy: bool = True) -> None:
        """Index ``path`` and open the preview (on its proxy if it has one and
        ``use_proxy``); emits ``opened`` or ``failed``."""
        self._drop_pending()
        self.generation += 1
        self._openRequested.emit(str(path), use_proxy)

    def attach(self, path: str | Path, index: FrameIndex) -> None:
        """Decode ``path`` itself, with its known index; emits ``attached``."""
        self._drop_pending()
        self.generation += 1
        self._attachRequested.emit(str(path), index)

    def request(self, frame: int, mode: Mode = "exact") -> None:
        with self._lock:
            idle = self._pending is None
            self._pending = (frame, mode, self.generation)
        if idle:
            self._wake.emit()

    def _drop_pending(self) -> None:
        with self._lock:
            self._pending = None

    # -- on the server thread ---------------------------------------------------------

    def _decoder_for(
        self, path: Path, index: FrameIndex, width: int, height: int, hwaccel: str | None
    ) -> VideoDecoder:
        return VideoDecoder(
            path,
            index=index,
            size=preview_size(width, height, self.box) if self.box is not None else None,
            hwaccel=hwaccel,
            keep_before=self.keep_before,
            forward_slack=typical_gop(index),
        )

    @Slot(str, bool)
    def _open(self, path_text: str, use_proxy: bool) -> None:
        self._close()
        path = Path(path_text)
        try:
            info = probe(path)
            self.status.emit(f"Indexing {path.name}…")

            def indexing(fraction: float) -> None:
                self.status.emit(f"Indexing {path.name}… {fraction:.0%}")

            index = load_frame_index(path, progress=indexing)
            proxy = find_proxy(path, index) if use_proxy else None
            self.status.emit(f"Opening the decoder for {path.name}…")
            if proxy is not None:
                # Proxies decode in software: on a small H.264 stream that is faster than
                # NVDEC (16 against 99 ms per keyframe on an LRF), and works everywhere.
                small = probe(proxy.path)
                size = small.width, small.height
                self._decoder = self._decoder_for(proxy.path, proxy.index, *size, None)
            else:
                size = info.width, info.height
                self._decoder = self._decoder_for(path, index, *size, self.hwaccel)
            self._proxy = proxy
        except Exception as exc:  # anything: show it, keep running
            self._close()
            self.failed.emit(f"{path.name}: {exc}")
            return
        self.opened.emit(OpenedVideo(path, info, index, proxy, self._decoder.hwaccel))

    @Slot(str, object)
    def _attach(self, path_text: str, index: FrameIndex) -> None:
        self._close()
        path = Path(path_text)
        try:
            info = probe(path)
            size = info.width, info.height
            self._decoder = self._decoder_for(path, index, *size, self.hwaccel)
        except Exception as exc:
            self.failed.emit(f"{path.name}: {exc}")
            return
        self.attached.emit()

    @Slot()
    def _serve(self) -> None:
        with self._lock:
            pending, self._pending = self._pending, None
        if pending is None or self._decoder is None:
            return
        requested, mode, generation = pending
        proxy = self._proxy
        frame = proxy.to_proxy(requested) if proxy is not None else requested
        try:
            if mode == "keyframe":
                decoded = self._decoder.decode_keyframe(frame)
            elif mode == "play":
                # Frames skipped in playback are never shown: do not convert them.
                self._decoder.keep_before = 0
                try:
                    decoded = self._decoder.decode_frame(frame)
                finally:
                    self._decoder.keep_before = self.keep_before
            else:
                decoded = self._decoder.decode_frame(frame)
        except Exception as exc:
            self.status.emit(f"frame {requested}: {exc}")
            return
        image = decoded.image
        if not image.flags.c_contiguous:
            # Rows padded by the decoder (a width whose bytes per row are not aligned):
            # a memoryview needs contiguous data. QImage copies it below anyway.
            image = np.ascontiguousarray(image)
        height, width = image.shape[:2]
        qimage = QImage(image.data, width, height, image.strides[0], QImage.Format.Format_RGB888)
        if proxy is not None:
            shown = requested if mode != "keyframe" else proxy.to_original(decoded.frame)
            exact = False
        else:
            shown, exact = decoded.frame, mode != "keyframe"
        self.frameReady.emit(Shown(requested, shown, qimage.copy(), exact, generation))

    @Slot()
    def _close(self) -> None:
        if self._decoder is not None:
            self._decoder.close()
            self._decoder = None
        self._proxy = None
