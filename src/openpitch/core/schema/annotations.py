# SPDX-License-Identifier: GPL-3.0-or-later
"""The per-video annotations file: coach events and clips (docs/decisions/0005).

JSONL, one ``type``-discriminated record per line, append-only: a ``header`` first, then
``event`` and ``delete`` records. A later record with the same ``id`` supersedes the
earlier one, and ``delete`` hides it. A clip is an ``event`` with ``pts_start`` and
``pts_end`` (Out exclusive), stored exactly as marked; keyframe snapping happens at
export (docs/decisions/0006). A *period* is a span event of type ``period``: playing
time (kick-off to the half-time whistle, and so on). When a video has periods, the
pipeline only analyzes, tracks and scores frames inside them (``periods``).

The file lives next to its video as ``<video file name>.annotations.jsonl``, or in the
user data directory when the video's folder is read-only (``locate``). It is tied to the
video by its content fingerprint, not by the name.

Not implemented yet: ``view`` and ``review`` records.
"""

from __future__ import annotations

import datetime as _dt
import os
import uuid
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from openpitch import __version__
from openpitch.core.schema import userfile
from openpitch.core.schema.analysis import DEFAULT_VIEW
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


class AreaSource(BaseModel):
    """Where a pitch area taken over from another recording came from, and how well the
    two pictures matched (``openpitch.core.pitch.transfer``)."""

    model_config = ConfigDict(frozen=True)

    content_hash: str
    path_hint: str | None = None
    #: Matched background points that fit, and their median error (source pixels).
    inliers: int
    error: float


class View(BaseModel):
    """A view of the video (docs/decisions/0003): for now its pitch area.

    Twin mode will give a video two views, each with its own crop and pitch area. The
    pitch area is a polygon in source pixels around the pitch, drawn by the user
    (``openpitch.core.pitch.PitchArea``).
    """

    model_config = ConfigDict(frozen=True)

    type: Literal["view"] = "view"
    id: str = DEFAULT_VIEW
    label: str | None = None
    #: ``[[x, y], ...]`` in source pixels, at least three points; None: no pitch area.
    area: list[tuple[float, float]] | None = None
    #: Set when the area was taken over from another recording, not drawn here.
    area_from: AreaSource | None = None
    author: str | None = None
    created_at: str = Field(default_factory=_now)

    @model_validator(mode="after")
    def _area(self) -> View:
        if self.area is not None and len(self.area) < 3:
            raise ValueError("a pitch area needs at least three points")
        return self


class Delete(BaseModel):
    """Tombstone: hides the record with this ``id``."""

    model_config = ConfigDict(frozen=True)

    type: Literal["delete"] = "delete"
    id: str
    author: str | None = None
    created_at: str = Field(default_factory=_now)


Record = Annotated[Header | Event | View | Delete, Field(discriminator="type")]
_RECORD = TypeAdapter(Record)


def dump_record(record: Header | Event | View | Delete) -> str:
    """One JSON line (without the newline). Unset optional fields are left out."""
    return record.model_dump_json(exclude_none=True)


def parse_record(line: str) -> Header | Event | View | Delete:
    return _RECORD.validate_json(line)


FOLDER = "annotations"


def annotations_path(video: str | os.PathLike[str]) -> Path:
    """The annotations file next to ``video``, named after it."""
    return userfile.beside_path(video, SUFFIX)


def fallback_path(content_hash: str) -> Path:
    """The annotations file of a video in the user data directory, by fingerprint: for
    videos whose folder is read-only (camera cards, shared drives, USB sticks)."""
    return userfile.fallback_path(content_hash, SUFFIX, FOLDER)


def locate(video: str | os.PathLike[str], content_hash: str) -> Path:
    """Where to read and write the annotations of ``video``: next to it, else in the user
    data directory (``openpitch.core.schema.userfile.locate``)."""
    return userfile.locate(video, content_hash, SUFFIX, FOLDER)


def find_annotations(content_hash: str, video: str | os.PathLike[str] | None = None) -> Path | None:
    """The existing annotations file of a video, without creating one: the copy in the
    data directory (it wins, see ``locate``), else the file next to ``video``."""
    return userfile.find(content_hash, video, SUFFIX, FOLDER)


#: Event type of playing time.
PERIOD = "period"

#: A period as ``(pts_start, pts_end)``, end exclusive, in the video's time base.
Span = tuple[int, int]


def periods(annotations: Annotations) -> list[Span]:
    """The playing time of a video, as sorted spans (empty: none marked)."""
    return sorted(
        (e.pts_start, e.pts_end)  # type: ignore[misc]
        for e in annotations.events
        if e.event_type == PERIOD and e.is_span
    )


def in_periods(pts: int, spans: list[Span] | None) -> bool:
    """Whether ``pts`` is inside one of ``spans``; no spans (None or empty) means all of
    the video counts."""
    if not spans:
        return True
    return any(start <= pts < end for start, end in spans)


def period_frames(index: FrameIndex, spans: list[Span]) -> list[tuple[int, int]]:
    """Frame ranges ``[first, end)`` of ``spans``, merged where they touch or overlap."""
    ranges: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        a, b = index.boundary(start), index.boundary(end)
        if b <= a:
            continue
        if ranges and a <= ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], b))
        else:
            ranges.append((a, b))
    return ranges


def periods_of(content_hash: str, video=None) -> list[Span]:
    """The periods saved for a video (empty: no annotations file, or none marked)."""
    path = find_annotations(content_hash, video)
    if path is None:
        return []
    annotations = Annotations.load(path)
    if annotations.header.video.content_hash != content_hash:
        return []
    return periods(annotations)


def periods_for_analysis(analysis: str | os.PathLike[str]) -> list[Span]:
    """The periods of the video an analysis file belongs to (empty: none found)."""
    from openpitch.core.schema.analysis import read_header, video_candidates

    header = read_header(analysis)
    if header is None:
        return []
    content_hash = header.video.content_hash
    for video in video_candidates(analysis, header):
        if find_annotations(content_hash, video) is not None:
            return periods_of(content_hash, video)
    return periods_of(content_hash)


def pitch_area(content_hash: str, video=None, view_id: str = DEFAULT_VIEW):
    """The pitch area saved for a video's view, or None (no file, view or area)."""
    path = find_annotations(content_hash, video)
    if path is None:
        return None
    annotations = Annotations.load(path)
    if annotations.header.video.content_hash != content_hash:
        return None
    view = annotations.view(view_id)
    return None if view is None else view.area


class AnnotationsError(ValueError):
    pass


class Annotations:
    """An annotations file: its header, the live events in file order, and the views.

    ``put`` and ``delete`` append a line at once (flushed), so nothing is lost if
    Studio crashes, and a file shared while open is always valid up to its last line.
    """

    def __init__(
        self,
        path: Path,
        header: Header,
        events: dict[str, Event],
        views: dict[str, View] | None = None,
    ) -> None:
        self.path = path
        self.header = header
        self._events = events
        self._views = views or {}
        #: Lines that could not be read (a torn last line after a crash).
        self.skipped: list[int] = []
        self._log = userfile.AppendOnly(path)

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

    @property
    def views(self) -> list[View]:
        return list(self._views.values())

    def view(self, view_id: str = DEFAULT_VIEW) -> View | None:
        return self._views.get(view_id)

    def put_view(self, view: View) -> View:
        """Add a view, or supersede the one with the same ``id``."""
        self._append(view)
        self._views[view.id] = view
        return view

    def _append(self, record: Event | View | Delete) -> None:
        self._log.append(dump_record(record))

    # -- opening ----------------------------------------------------------------------

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Annotations:
        """Read a file. An unreadable *last* line (torn write) is skipped and reported in
        ``skipped``; an unreadable line anywhere else is an error."""
        path = Path(path)
        lines = userfile.read(path, parse_record, AnnotationsError)
        header: Header | None = None
        events: dict[str, Event] = {}
        views: dict[str, View] = {}
        for number, record in lines:
            if header is None:
                if not isinstance(record, Header):
                    raise AnnotationsError(f"{path}: the first line is not a header")
                header = record
            elif isinstance(record, Header):
                raise AnnotationsError(f"{path}:{number}: a second header")
            elif isinstance(record, Event):
                events.pop(record.id, None)
                events[record.id] = record
            elif isinstance(record, View):
                views[record.id] = record
            else:
                events.pop(record.id, None)
                views.pop(record.id, None)
        if header is None:
            raise AnnotationsError(f"{path}: no header")
        if header.schema_version > SCHEMA_VERSION:
            raise AnnotationsError(
                f"{path}: schema version {header.schema_version} is newer than this"
                f" OpenPitch ({SCHEMA_VERSION})"
            )
        result = cls(path, header, events, views)
        result.skipped = lines.skipped
        # Bytes of a write that never finished are cut on the next append.
        result._log = userfile.AppendOnly(path, lines.valid_size)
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
        userfile.create(path, dump_record(header))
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
