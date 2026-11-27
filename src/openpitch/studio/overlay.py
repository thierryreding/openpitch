# SPDX-License-Identifier: GPL-3.0-or-later
"""Analysis overlays: load an analysis file off the UI thread, look up the detections of
the frame on screen.

Analysis files can be large (every frame of a match is hundreds of MB), so they load on
a thread of their own. Detections are in source pixels (docs/decisions/0003), so they
draw the same over the original and over a proxy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal, Slot

from openpitch.core.schema.analysis import Analysis, Detection, find_analyses, read_header

#: Later pipeline stages first: a tracked analysis has everything a detection run has.
STAGE_RANK = {"track": 0, "detect": 1}


def pick_analysis(paths: list[Path]) -> Path:
    """The analysis to show by default: the latest stage, then the first by name."""

    def rank(path: Path) -> int:
        header = read_header(path)
        stage = header.params.get("stage") if header is not None else None
        return STAGE_RANK.get(stage, len(STAGE_RANK))

    return min(paths, key=rank)


def detections_among(paths: list[Path]) -> Path | None:
    """The detection run to track among a video's analyses, from their headers only: the
    one the default tracked analysis was made from if it is still there, else the first
    detection run."""
    headers = {path: read_header(path) for path in paths}
    stages = {p: (h.params.get("stage") if h is not None else None) for p, h in headers.items()}
    for path in sorted(paths, key=lambda p: STAGE_RANK.get(stages[p], len(STAGE_RANK))):
        header = headers[path]
        if stages[path] == "detect":
            return path
        if stages[path] == "track" and header is not None:
            name = (header.params.get("detections") or {}).get("file")
            if name and (path.with_name(name)).exists():
                return path.with_name(name)
    return None


class AnalysisLoader(QObject):
    """Loads analysis files on its own thread; emits ``loading`` when it starts on a file,
    then ``loaded`` or ``failed``. ``find`` first emits ``found``: the video's
    fingerprint and the detection run to track (``detections_among``), known from the
    headers long before a large file has loaded."""

    loaded = Signal(object, object)  # (path, Analysis), or (None, None): nothing found
    failed = Signal(str)
    loading = Signal(object)  # path
    found = Signal(str, object)  # (content hash, detections path or None)

    _findRequested = Signal(str, str)
    _loadRequested = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self._thread = QThread()
        self._thread.setObjectName("openpitch-analysis")
        self.moveToThread(self._thread)
        self._findRequested.connect(self._find)
        self._loadRequested.connect(self._load)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._thread.quit()
        self._thread.wait()

    def find(self, video: Path, content_hash: str) -> None:
        """Load the first analysis next to ``video`` that belongs to it, if any."""
        self._findRequested.emit(str(video), content_hash)

    def load(self, path: Path) -> None:
        self._loadRequested.emit(str(path))

    @Slot(str, str)
    def _find(self, video: str, content_hash: str) -> None:
        found = find_analyses(video, content_hash)
        self.found.emit(content_hash, detections_among(found))
        if not found:
            self.loaded.emit(None, None)
            return
        self._load(str(pick_analysis(found)))

    @Slot(str)
    def _load(self, path: str) -> None:
        self.loading.emit(Path(path))
        try:
            analysis = Analysis.load(path)
        except Exception as exc:  # anything: show it, keep running
            self.failed.emit(f"{Path(path).name}: {exc}")
            return
        self.loaded.emit(Path(path), analysis)


class Overlay:
    """The detections of an analysis by frame. A frame between analyzed frames (a run
    with a stride) shows the last analyzed frame before it, up to the stride."""

    def __init__(self, analysis: Analysis) -> None:
        self.analysis = analysis
        self.frames = np.array(sorted(analysis.frames), dtype=np.int64)
        self.stride = analysis.header.stride
        self.detections = sum(len(f.detections) for f in analysis.frames.values())

    def at(self, frame: int) -> list[Detection]:
        i = int(np.searchsorted(self.frames, frame, side="right")) - 1
        if i < 0:
            return []
        analyzed = int(self.frames[i])
        if frame - analyzed >= self.stride:
            return []
        return self.analysis.frames[analyzed].detections
