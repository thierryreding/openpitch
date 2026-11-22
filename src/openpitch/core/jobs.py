# SPDX-License-Identifier: GPL-3.0-or-later
"""Job API: long-running work with progress and cancellation, in a worker process.

A job function takes keyword arguments ``progress`` (called with the fraction done, 0.0
.. 1.0) and ``cancel`` (a ``CancelToken``), and returns a picklable result. The CLI calls
job functions directly. Studio runs them with ``Job``, in a separate process, which
isolates native crashes, avoids the GIL and keeps the UI responsive
(docs/design/architecture.md). ``Job`` has no Qt in it: the caller polls it.

Processes are started with "spawn" on every platform: forking a process that runs Qt
or decoder threads is unsafe, and spawn is what Windows and macOS do anyway. So the job
function must be importable (a module-level function), and arguments must pickle.
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol


class Cancelled(Exception):
    """Raised inside a job when it was asked to stop."""


class _Flag(Protocol):
    def is_set(self) -> bool: ...
    def set(self) -> None: ...


class CancelToken:
    """Asks a job to stop. Jobs call ``check()`` at safe points (``progress`` does)."""

    def __init__(self, flag: _Flag | None = None) -> None:
        if flag is None:
            import threading

            flag = threading.Event()
        self._flag = flag

    @property
    def cancelled(self) -> bool:
        return self._flag.is_set()

    def cancel(self) -> None:
        self._flag.set()

    def check(self) -> None:
        if self._flag.is_set():
            raise Cancelled()


ProgressCallback = Callable[[float], None]


def checked_progress(progress: ProgressCallback | None, cancel: CancelToken | None):
    """A progress callback that also raises ``Cancelled`` when ``cancel`` is set, for
    passing to core functions that cancel by raising from their progress callback."""

    def report(fraction: float) -> None:
        if cancel is not None:
            cancel.check()
        if progress is not None:
            progress(fraction)

    return report


@dataclass(frozen=True)
class Update:
    kind: Literal["progress", "done", "error", "cancelled"]
    #: progress: the fraction; done: the result; error: the formatted traceback.
    value: Any = None


#: Progress updates are sent at most this often (seconds), plus the last one.
_PROGRESS_INTERVAL = 0.1


def _worker(fn, args, kwargs, updates, flag) -> None:  # runs in the child process
    last = [0.0]

    def progress(fraction: float) -> None:
        now = time.monotonic()
        if now - last[0] >= _PROGRESS_INTERVAL or fraction >= 1.0:
            last[0] = now
            updates.put(Update("progress", float(fraction)))

    cancel = CancelToken(flag)
    try:
        result = fn(*args, progress=progress, cancel=cancel, **kwargs)
    except Cancelled:
        updates.put(Update("cancelled"))
    except BaseException as exc:  # report everything, including KeyboardInterrupt
        text = "".join(traceback.format_exception(exc))
        updates.put(Update("error", f"{type(exc).__name__}: {exc}\n\n{text}"))
    else:
        updates.put(Update("done", result))


class Job:
    """Runs ``fn(*args, progress=..., cancel=..., **kwargs)`` in a worker process.

    Call ``poll()`` regularly (e.g. from a UI timer): it returns the updates received
    since the last call. The job is finished once an update of kind done, error or
    cancelled has been returned, or ``finished`` is true.
    """

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        ctx = mp.get_context("spawn")
        self._updates = ctx.Queue()
        self._flag = ctx.Event()
        self._process = ctx.Process(
            target=_worker,
            args=(fn, args, kwargs, self._updates, self._flag),
            daemon=True,
        )
        self.finished = False
        #: The last update (done, error or cancelled) once finished.
        self.outcome: Update | None = None

    def start(self) -> Job:
        self._process.start()
        return self

    def cancel(self) -> None:
        """Ask the job to stop at its next progress report."""
        self._flag.set()

    def poll(self, timeout: float = 0.0) -> list[Update]:
        """Updates received so far, waiting up to ``timeout`` seconds for the first."""
        out: list[Update] = []
        if self.finished:
            return out
        try:
            out.append(
                self._updates.get(timeout=timeout) if timeout else self._updates.get_nowait()
            )
            while True:
                out.append(self._updates.get_nowait())
        except queue.Empty:
            pass
        for update in out:
            if update.kind != "progress":
                self._finish(update)
        if not self.finished and not self._process.is_alive() and self._updates.empty():
            # Died without a word (native crash, killed).
            code = self._process.exitcode
            update = Update("error", f"the worker process ended unexpectedly (exit code {code})")
            out.append(update)
            self._finish(update)
        return out

    def wait(self, timeout: float | None = None) -> Update | None:
        """Block until the job finishes (or ``timeout``); returns its outcome."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self.finished:
            left = 0.5 if deadline is None else min(0.5, deadline - time.monotonic())
            if left <= 0:
                break
            self.poll(timeout=left)
        return self.outcome

    def terminate(self) -> None:
        """Kill the worker (last resort: it gets no chance to clean up)."""
        if self._process.is_alive():
            self._process.terminate()
        self._process.join(1)

    def _finish(self, update: Update) -> None:
        self.finished = True
        self.outcome = update
        self._process.join(5)
