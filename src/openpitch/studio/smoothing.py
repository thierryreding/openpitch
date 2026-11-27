# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoothed positions for the pitch view (docs/decisions/0023), computed in the
background.

Smoothing needs every detection of a track, before and after the frame on screen, so
the whole analysis is smoothed once, in a worker process of its own
(``openpitch.core.pitch.smooth.smooth_job``). That takes about a minute for a match
half, so it runs beside the window's jobs rather than as one: Studio stays usable and
the other jobs stay available, and the pitch view shows raw positions until it is done.
It runs again when what it depends on changes (the analysis, the calibration, the
camera motion), and a run that is no longer wanted is cancelled.
"""

from __future__ import annotations

from collections.abc import Hashable

from PySide6.QtCore import QObject, QTimer, Signal

#: How long to wait after a change before starting (ms): a calibration being dragged
#: changes many times a second.
SETTLE_MS = 1500
POLL_MS = 200


class BackgroundSmoother(QObject):
    """One smoothing run at a time, for the latest ``request``."""

    progress = Signal(float)
    ready = Signal(object)  # SmoothedTracks
    failed = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.key: Hashable | None = None
        self._job = None
        self._args: tuple = ()
        self._settle = QTimer(self, singleShot=True, interval=SETTLE_MS)
        self._settle.timeout.connect(self._start)
        self._poll = QTimer(self, interval=POLL_MS)
        self._poll.timeout.connect(self._check)

    @property
    def running(self) -> bool:
        return self._job is not None or self._settle.isActive()

    def request(self, key: Hashable, *args) -> bool:
        """Smooth with ``args`` (those of ``smooth_job``) unless ``key`` is what is
        already done or running; True when a new run was asked for."""
        if key == self.key:
            return False
        self.cancel()
        self.key, self._args = key, args
        self._settle.start()
        return True

    def cancel(self) -> None:
        """Stop the run, if any, and forget what it was for."""
        self._settle.stop()
        self._poll.stop()
        if self._job is not None:
            self._job.cancel()
            self._job.terminate()
            self._job = None
        self.key = None

    def _start(self) -> None:
        from openpitch.core.jobs import Job
        from openpitch.core.pitch.smooth import smooth_job

        self._job = Job(smooth_job, *self._args).start()
        self._poll.start()

    def _check(self) -> None:
        job = self._job
        if job is None:
            self._poll.stop()
            return
        for update in job.poll():
            if update.kind == "progress":
                self.progress.emit(float(update.value))
        if not job.finished:
            return
        self._poll.stop()
        self._job = None
        outcome = job.outcome
        if outcome is not None and outcome.kind == "done":
            self.ready.emit(outcome.value)
        elif outcome is not None and outcome.kind == "error":
            self.key = None  # may be asked again
            self.failed.emit(str(outcome.value).split("\n\n", 1)[0])
