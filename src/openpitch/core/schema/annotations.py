# SPDX-License-Identifier: GPL-3.0-or-later
"""The per-video annotations file: coach events and clips (docs/decisions/0005).

JSONL, one ``type``-discriminated record per line, append-only: a ``header`` first, then
``event`` and ``delete`` records. A later record with the same ``id`` supersedes the
earlier one, and ``delete`` hides it. A clip is an ``event`` with ``pts_start`` and
``pts_end`` (Out exclusive), stored exactly as marked; keyframe snapping happens at
export (docs/decisions/0006).

The file lives next to its video as ``<video file name>.annotations.jsonl``, or in the
user data directory when the video's folder is read-only (``locate``). It is tied to the
video by its content fingerprint, not by the name.

Not implemented yet: ``view`` and ``review`` records.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import uuid
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from openpitch import __version__
from openpitch.core.video.index import FrameIndex
from openpitch.core.video.provenance import ProvenanceStep

SCHEMA_VERSION = 0
SUFFIX = ".annotations.jsonl"


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


class VideoRef(BaseModel):
    """The video an annotations file belongs to."""

    model_config = ConfigDict(frozen=True)

    #: Content fingerprint (docs/decisions/0008): the identity.
    content_hash: str
    #: File name when the file was created (informational only).
    path_hint: str | None = None
    #: Time base of the video stream that the pts refer to, e.g. "1/30000".
    time_base: str


class Header(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["header"] = "header"
    kind: Literal["annotations"] = "annotations"
    schema_version: int = SCHEMA_VERSION
    created_at: str = Field(default_factory=_now)
    openpitch_version: str = __version__
    video: VideoRef
    #: Lineage copied from the video's provenance tag, original first (0010).
    derived_from: list[ProvenanceStep] = []


class Event(BaseModel):
    """A point event (``pts``) or a span (``pts_start``/``pts_end``, a virtual clip)."""

    model_config = ConfigDict(frozen=True)

    type: Literal["event"] = "event"
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    #: Sport vocabulary (goal, corner, ...) or free text; ``clip`` for a plain clip.
    event_type: str = "clip"
    title: str | None = None
    view_id: str | None = None
    pts: int | None = None
    pts_start: int | None = None
    #: Exclusive.
    pts_end: int | None = None
    note: str | None = None
    tags: list[str] = []
    source: Literal["manual", "auto"] = "manual"
    author: str | None = None
    created_at: str = Field(default_factory=_now)

    @model_validator(mode="after")
    def _time(self) -> Event:
        span = (self.pts_start, self.pts_end)
        if self.pts is not None:
            if span != (None, None):
                raise ValueError("an event has either pts or pts_start/pts_end, not both")
        elif None in span:
            raise ValueError("an event needs pts, or both pts_start and pts_end")
        elif self.pts_end <= self.pts_start:  # type: ignore[operator]
            raise ValueError("pts_end must be after pts_start")
        return self

    @property
    def is_span(self) -> bool:
        return self.pts is None


class Delete(BaseModel):
    """Tombstone: hides the record with this ``id``."""

    model_config = ConfigDict(frozen=True)

    type: Literal["delete"] = "delete"
    id: str
    author: str | None = None
    created_at: str = Field(default_factory=_now)


Record = Annotated[Header | Event | Delete, Field(discriminator="type")]
_RECORD = TypeAdapter(Record)


def dump_record(record: Header | Event | Delete) -> str:
    """One JSON line (without the newline). Unset optional fields are left out."""
    return record.model_dump_json(exclude_none=True)


def parse_record(line: str) -> Header | Event | Delete:
    return _RECORD.validate_json(line)


def annotations_path(video: str | os.PathLike[str]) -> Path:
    """The annotations file next to ``video``, named after it."""
    video = Path(video)
    return video.with_name(video.name + SUFFIX)


def fallback_path(content_hash: str) -> Path:
    """The annotations file of a video in the user data directory, by fingerprint: for
    videos whose folder is read-only (camera cards, shared drives, USB sticks)."""
    from openpitch.core.datadir import data_dir

    scheme, _, digest = content_hash.partition(":")
    return data_dir() / "annotations" / f"{scheme}-{digest}{SUFFIX}"


def locate(video: str | os.PathLike[str], content_hash: str) -> Path:
    """Where to read and write the annotations of ``video``.

    Next to the video when that works (the file travels with the footage), else in the
    user data directory (``fallback_path``). A copy in the data directory wins: it only
    exists because the file next to the video could not be written. A read-only file
    next to the video (shared by another coach) is copied there first.
    """
    beside = annotations_path(video)
    fallback = fallback_path(content_hash)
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


class AnnotationsError(ValueError):
    pass


class Annotations:
    """An annotations file: its header and the live events, in file order.

    ``put`` and ``delete`` append a line at once (flushed), so nothing is lost if
    Studio crashes, and a file shared while open is always valid up to its last line.
    """

    def __init__(self, path: Path, header: Header, events: dict[str, Event]) -> None:
        self.path = path
        self.header = header
        self._events = events
        #: Lines that could not be read (a torn last line after a crash).
        self.skipped: list[int] = []
        self._valid_size: int | None = None

    @property
    def events(self) -> list[Event]:
        return list(self._events.values())

    def get(self, event_id: str) -> Event | None:
        return self._events.get(event_id)

    def put(self, event: Event) -> Event:
        """Add an event, or supersede the one with the same ``id``."""
        self._append(event)
        self._events.pop(event.id, None)  # an edit moves to the end, like on reload
        self._events[event.id] = event
        return event

    def delete(self, event_id: str, author: str | None = None) -> None:
        if event_id not in self._events:
            raise KeyError(event_id)
        self._append(Delete(id=event_id, author=author))
        del self._events[event_id]

    def _append(self, record: Event | Delete) -> None:
        with self.path.open("r+b") as f:
            if self._valid_size is not None:
                # Only ever cuts an unfinished last line: complete lines stay as written.
                f.truncate(self._valid_size)
                self._valid_size = None
            f.seek(0, os.SEEK_END)
            f.write(dump_record(record).encode() + b"\n")

    # -- opening ----------------------------------------------------------------------

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Annotations:
        """Read a file. An unreadable *last* line (torn write) is skipped and reported in
        ``skipped``; an unreadable line anywhere else is an error."""
        path = Path(path)
        raw = path.read_bytes()
        lines = raw.split(b"\n")
        torn_tail = not raw.endswith(b"\n")
        header: Header | None = None
        events: dict[str, Event] = {}
        skipped: list[int] = []
        last = max(i for i, line in enumerate(lines) if line.strip()) if raw.strip() else -1
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                record = parse_record(line.decode())
            except (ValidationError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                if i == last and torn_tail:
                    skipped.append(i + 1)
                    continue
                raise AnnotationsError(f"{path}:{i + 1}: {exc}") from exc
            if header is None:
                if not isinstance(record, Header):
                    raise AnnotationsError(f"{path}: the first line is not a header")
                header = record
            elif isinstance(record, Header):
                raise AnnotationsError(f"{path}:{i + 1}: a second header")
            elif isinstance(record, Event):
                events.pop(record.id, None)
                events[record.id] = record
            else:
                events.pop(record.id, None)
        if header is None:
            raise AnnotationsError(f"{path}: no header")
        if header.schema_version > SCHEMA_VERSION:
            raise AnnotationsError(
                f"{path}: schema version {header.schema_version} is newer than this"
                f" OpenPitch ({SCHEMA_VERSION})"
            )
        result = cls(path, header, events)
        result.skipped = skipped
        if torn_tail:
            # Bytes of a write that never finished: cut on the next append. Loading
            # itself never writes, so read-only files load fine.
            result._valid_size = len(raw) - len(lines[-1])
        return result

    @classmethod
    def open(
        cls,
        path: str | os.PathLike[str],
        video: VideoRef,
        derived_from: list[ProvenanceStep] | None = None,
    ) -> Annotations:
        """Load ``path``, or create it with a header for ``video``.

        Raises ``AnnotationsError`` if the file belongs to another video.
        """
        path = Path(path)
        if path.exists() and path.stat().st_size > 0:
            result = cls.load(path)
            if result.header.video.content_hash != video.content_hash:
                raise AnnotationsError(
                    f"{path} belongs to another video ({result.header.video.content_hash},"
                    f" this one is {video.content_hash})"
                )
            return result
        header = Header(video=video, derived_from=derived_from or [])
        tmp = path.with_name(f".{path.name}.partial")
        tmp.write_bytes(dump_record(header).encode() + b"\n")
        os.replace(tmp, path)
        return cls(path, header, {})


def open_for_video(
    video: str | os.PathLike[str], index: FrameIndex, path: str | os.PathLike[str] | None = None
) -> Annotations:
    """Open (or create) the annotations of ``video``, whose frame index is ``index``.

    The header copies the video's provenance (docs/decisions/0010).
    """
    from openpitch.core.fingerprint import fingerprint
    from openpitch.core.video.probe import probe

    video = Path(video)
    ref = VideoRef(
        content_hash=index.content_hash or fingerprint(video),
        path_hint=video.name,
        time_base=str(index.time_base),
    )
    target = Path(path) if path is not None else locate(video, ref.content_hash)
    return Annotations.open(target, ref, derived_from=probe(video).provenance)
