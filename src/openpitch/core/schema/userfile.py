# SPDX-License-Identifier: GPL-3.0-or-later
"""What the per-video files people write have in common (annotations, labels).

Such a file is user data that cannot be rebuilt, so:
- **Location** (docs/decisions/0011): next to the video as ``<video file name><suffix>``
  when that works (the file travels with the footage), else in the user data directory
  under ``<folder>/<scheme>-<digest><suffix>``, by the video's fingerprint. A copy in the
  data directory wins: it only exists because the file next to the video could not be
  written. A read-only file next to the video (from someone else) is copied there first.
- **Crash safety**: JSONL, append-only, one line per change, written at once. A torn last
  line (a crash during a write) is skipped on load and cut off by the next append; a
  damaged line anywhere else is an error. Loading never writes, so read-only files load.
- **Changes on disk** (docs/decisions/0018): ``data compact`` and ``data move-back``
  replace or remove a file, and other programs may append to it. ``AppendOnly`` keeps the
  file's ``file_stamp`` (device, inode, size, modification time) as of loading and of its own
  last append, so ``changed`` tells another writer's change from its own, and the owner
  reloads before it appends again instead of appending into a file replaced under it.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from pydantic import ValidationError


def beside_path(video: str | os.PathLike[str], suffix: str) -> Path:
    """The file next to ``video``, named after it."""
    video = Path(video)
    return video.with_name(video.name + suffix)


def fallback_path(content_hash: str, suffix: str, folder: str) -> Path:
    """The file of a video in the user data directory, by its fingerprint."""
    from openpitch.core.datadir import data_dir

    scheme, _, digest = content_hash.partition(":")
    return data_dir() / folder / f"{scheme}-{digest}{suffix}"


def locate(video: str | os.PathLike[str], content_hash: str, suffix: str, folder: str) -> Path:
    """Where to read and write the file of ``video`` (see the module docstring)."""
    beside = beside_path(video, suffix)
    fallback = fallback_path(content_hash, suffix, folder)
    if fallback.exists():
        return fallback
    if beside.exists():
        if os.access(beside, os.W_OK):
            return beside
        fallback.parent.mkdir(parents=True, exist_ok=True)
        tmp = fallback.with_name(f".{fallback.name}.partial")
        tmp.write_bytes(beside.read_bytes())
        os.replace(tmp, fallback)
        return fallback
    if os.access(beside.parent, os.W_OK):
        return beside
    fallback.parent.mkdir(parents=True, exist_ok=True)
    return fallback


def find(
    content_hash: str, video: str | os.PathLike[str] | None, suffix: str, folder: str
) -> Path | None:
    """The existing file of a video, without creating one."""
    fallback = fallback_path(content_hash, suffix, folder)
    if fallback.exists():
        return fallback
    if video is not None and beside_path(video, suffix).exists():
        return beside_path(video, suffix)
    return None


#: What identifies a file's content on disk: (device, inode, size, mtime in ns).
Stamp = tuple[int, int, int, int]


def file_stamp(path: str | os.PathLike[str]) -> Stamp | None:
    """The ``Stamp`` of ``path``, or None if it does not exist."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


class Lines:
    """The records of a file as read, with what ``AppendOnly`` needs to know."""

    def __init__(
        self,
        records: list[tuple[int, Any]],
        skipped: list[int],
        valid: int | None,
        stamp: Stamp | None = None,
    ):
        #: (line number, record), the header first.
        self.records = records
        #: Line numbers that could not be read (a torn last line).
        self.skipped = skipped
        #: The size up to the last complete line if the file ends in a torn line.
        self.valid_size = valid
        #: The file's stamp just before it was read.
        self.stamp = stamp

    def __iter__(self) -> Iterator[tuple[int, Any]]:
        return iter(self.records)


def read(path: Path, parse: Callable[[str], Any], error: type[Exception]) -> Lines:
    """Parse every line of ``path``; a torn last line is skipped, others raise ``error``."""
    # Before reading: a write during the read makes the file look changed, never the
    # other way round.
    before = file_stamp(path)
    raw = path.read_bytes()
    lines = raw.split(b"\n")
    torn_tail = not raw.endswith(b"\n")
    last = max(i for i, line in enumerate(lines) if line.strip()) if raw.strip() else -1
    records: list[tuple[int, Any]] = []
    skipped: list[int] = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append((i + 1, parse(line.decode())))
        except (ValidationError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            if i == last and torn_tail:
                skipped.append(i + 1)
                continue
            raise error(f"{path}:{i + 1}: {exc}") from exc
    # Only a last line that did not parse is cut on the next append. A complete record
    # without its newline (written by hand or another tool) stays: append adds the
    # newline before its own line.
    cut = torn_tail and bool(skipped)
    return Lines(records, skipped, len(raw) - len(lines[-1]) if cut else None, before)


def create(path: Path, header_line: str) -> None:
    """Write a new file holding only its header line, atomically."""
    tmp = path.with_name(f".{path.name}.partial")
    tmp.write_bytes(header_line.encode() + b"\n")
    os.replace(tmp, path)


class FileChangedError(OSError):
    """The file was moved or deleted since it was loaded."""


class AppendOnly:
    """Appends lines to a file, first cutting off a torn last line if loading found one.

    ``stamp`` is the file as loaded (None: as it is now); ``changed`` says whether anyone
    else changed it since then.
    """

    def __init__(
        self, path: Path, valid_size: int | None = None, stamp: Stamp | None = None
    ) -> None:
        self.path = path
        self._valid_size = valid_size
        self._stamp: Stamp | None = stamp if stamp is not None else file_stamp(path)

    def changed(self) -> bool:
        """Whether the file is no longer as it was loaded or last appended to by us:
        replaced (compacted), removed (moved back), or appended to by someone else."""
        return self._stamp is None or file_stamp(self.path) != self._stamp

    def append(self, line: str) -> None:
        data = line.encode() + b"\n"
        with self.path.open("r+b") as f:
            if self._valid_size is not None:
                # Only ever cuts an unfinished last line: complete lines stay as written.
                f.truncate(self._valid_size)
                self._valid_size = None
            end = f.seek(0, os.SEEK_END)
            if end > 0:
                f.seek(end - 1)
                if f.read(1) != b"\n":
                    data = b"\n" + data
            f.write(data)
            f.flush()
            end = f.tell()
            st = os.fstat(f.fileno())
        mine = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
        # Another writer's line between ours and the stat shows up as a size we did not
        # write: then the file counts as changed.
        self._stamp = mine if st.st_size == end else None
