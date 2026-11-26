# SPDX-License-Identifier: GPL-3.0-or-later
"""Compacting a user file: rewrite it to its current state (docs/decisions/0018).

Annotations and labels files are append-only, so they keep every version of every
record. Compacting keeps the lines that make up what the file says now, and drops the
rest (the *history*):

- annotations: the header; for every rejected suggestion its last version and the
  ``delete`` that rejected it, so a later run does not suggest it again (0005); the
  latest version of every view; the latest version of every live event, in the order
  loading puts them; the latest version of every live team mark. Earlier versions,
  ``replaced`` suggestions and the deletes of people's own events and marks go.
- labels: the header, the latest version of every live label, the latest ``done`` of
  every frame.

Lines are kept byte for byte, so a field this OpenPitch does not know survives, and an
older OpenPitch reads the result. The proof that nothing changed is the loaded state:
``compact`` loads the new file and compares it with the old one before it replaces
anything, and refuses if they differ. The new file is written next to the old one and
replaces it in one step (``os.replace``); the old one stays as ``<file>.bak`` unless
``backup=False``.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openpitch.core.schema import annotations as _annotations
from openpitch.core.schema import labels as _labels
from openpitch.core.schema import userfile

#: The kinds of user file that can be compacted, by their header's ``kind``.
KINDS = ("annotations", "labels")


class CompactError(ValueError):
    pass


def file_kind(path: str | os.PathLike[str]) -> str | None:
    """The ``kind`` of a user file from its header, or None if it is not one."""
    try:
        with Path(path).open("rb") as f:
            first = json.loads(f.readline())
    except (OSError, ValueError):
        return None
    if not isinstance(first, dict) or first.get("type") != "header":
        return None
    kind = first.get("kind")
    return kind if kind in KINDS else None


@dataclass
class Plan:
    """What compacting a file would keep."""

    path: Path
    kind: str
    #: Line numbers (1-based) to keep, in the order to write them.
    keep: list[int]
    #: Complete lines in the file now.
    lines: int
    #: The file ends in a torn line (a crash during a write), which loading skips.
    torn: bool

    @property
    def history(self) -> int:
        """Lines that compacting drops."""
        return self.lines - len(self.keep)


def _keep_annotations(lines: userfile.Lines) -> list[int]:
    a = _annotations
    header: int | None = None
    events: dict[str, tuple[int, a.Event]] = {}
    views: dict[str, int] = {}
    marks: dict[str, int] = {}
    rejected: dict[str, tuple[int, int]] = {}
    for number, record in lines:
        if isinstance(record, a.Header):
            header = number
        elif isinstance(record, a.Event):
            events.pop(record.id, None)
            events[record.id] = (number, record)
        elif isinstance(record, a.View):
            views[record.id] = number
        elif isinstance(record, a.TeamMark):
            marks.pop(record.id, None)
            marks[record.id] = number
        else:
            gone = events.pop(record.id, None)
            views.pop(record.id, None)
            marks.pop(record.id, None)
            if gone is not None and gone[1].source == "auto" and record.reason is None:
                rejected[record.id] = (gone[0], number)
    assert header is not None
    # Rejections first: their deletes must come before a later version of the same id.
    return [
        header,
        *(n for pair in rejected.values() for n in pair),
        *views.values(),
        *(n for n, _ in events.values()),
        *marks.values(),
    ]


def _keep_labels(lines: userfile.Lines) -> list[int]:
    lb = _labels
    header: int | None = None
    labels: dict[str, int] = {}
    done: dict[int, int] = {}
    for number, record in lines:
        if isinstance(record, lb.Header):
            header = number
        elif isinstance(record, lb.Label):
            labels.pop(record.id, None)
            labels[record.id] = number
        elif isinstance(record, lb.Done):
            done[record.frame] = number  # keeps the frame's first place, like loading
        else:
            labels.pop(record.id, None)
    assert header is not None
    return [header, *labels.values(), *done.values()]


def _read(path: Path, kind: str) -> userfile.Lines:
    if kind == "annotations":
        _annotations.Annotations.load(path)  # the loader's checks (header, version)
        return userfile.read(path, _annotations.parse_record, _annotations.AnnotationsError)
    _labels.Labels.load(path)
    return userfile.read(path, _labels.parse_record, _labels.LabelsError)


def plan(path: str | os.PathLike[str]) -> Plan:
    """What ``compact`` would keep of ``path``. Raises ``CompactError`` if it is not an
    annotations or labels file, or ``ValueError`` if it cannot be read."""
    path = Path(path)
    kind = file_kind(path)
    if kind is None:
        raise CompactError(f"{path}: not an annotations or labels file")
    lines = _read(path, kind)
    keep = _keep_annotations(lines) if kind == "annotations" else _keep_labels(lines)
    return Plan(path, kind, keep, len(lines.records), bool(lines.skipped))


def loaded_state(path: str | os.PathLike[str]) -> tuple[Any, ...]:
    """Everything loading ``path`` gives, comparable with ``==``: what compacting must
    keep exactly (records, their order, the rejected suggestions)."""
    kind = file_kind(path)
    if kind == "annotations":
        a = _annotations.Annotations.load(path)
        return (
            kind,
            a.header,
            list(a._events.items()),
            list(a._views.items()),
            list(a._marks.items()),
            list(a.rejected.items()),
        )
    if kind == "labels":
        lb = _labels.Labels.load(path)
        return kind, lb.header, list(lb._labels.items()), list(lb._done.items())
    raise CompactError(f"{path}: not an annotations or labels file")


@dataclass
class Result:
    path: Path
    kind: str
    before: int
    after: int
    #: The old file, kept (None: no backup, or nothing changed).
    backup: Path | None = None
    #: False: the file was compact already and is left alone.
    changed: bool = True


def backup_path(path: Path) -> Path:
    """``<file>.bak``, or ``<file>.<time>.bak`` if that exists."""
    bak = path.with_name(path.name + ".bak")
    if not bak.exists():
        return bak
    when = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    bak = path.with_name(f"{path.name}.{when}.bak")
    n = 1
    while bak.exists():
        n += 1
        bak = path.with_name(f"{path.name}.{when}-{n}.bak")
    return bak


def fsync_dir(folder: Path) -> None:
    """Make a rename in ``folder`` durable (POSIX; elsewhere a no-op)."""
    if os.name != "posix":
        return
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def compact(path: str | os.PathLike[str], *, backup: bool = True) -> Result:
    """Rewrite ``path`` to its current state (see the module docstring)."""
    path = Path(path)
    before_stamp = userfile.file_stamp(path)
    p = plan(path)
    if p.history == 0 and not p.torn:
        return Result(path, p.kind, p.lines, p.lines, changed=False)
    state = loaded_state(path)
    raw = path.read_bytes().split(b"\n")
    if userfile.file_stamp(path) != before_stamp:
        raise CompactError(f"{path} changed while it was read; try again")
    tmp = path.with_name(f".{path.name}.compact.partial")
    try:
        with tmp.open("wb") as f:
            for number in p.keep:
                f.write(raw[number - 1] + b"\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, stat.S_IMODE(path.stat().st_mode))
        if loaded_state(tmp) != state:  # never expected: the plan reproduces the loader
            raise CompactError(f"{path}: the compacted file would not load the same; left alone")
        if userfile.file_stamp(path) != before_stamp:
            raise CompactError(f"{path} changed while it was compacted; try again")
        kept = None
        if backup:
            kept = backup_path(path)
            try:
                os.link(path, kept)
            except OSError:
                shutil.copy2(path, kept)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    fsync_dir(path.parent)
    return Result(path, p.kind, p.lines, len(p.keep), kept)


def user_files(video: str | os.PathLike[str], content_hash: str | None = None) -> list[Path]:
    """The annotations and labels files a video uses (the data directory copy wins)."""
    if content_hash is None:
        from openpitch.core.fingerprint import fingerprint

        content_hash = fingerprint(video)
    found = [
        _annotations.find_annotations(content_hash, video),
        _labels.find_labels(content_hash, video),
    ]
    return [p for p in found if p is not None]
