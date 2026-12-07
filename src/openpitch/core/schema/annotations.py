# SPDX-License-Identifier: GPL-3.0-or-later
"""The per-video annotations file: coach events and clips (docs/decisions/0005).

JSONL, one ``type``-discriminated record per line, append-only: a ``header`` first, then
``event`` and ``delete`` records. A later record with the same ``id`` supersedes the
earlier one, and ``delete`` hides it. A clip is an ``event`` with ``pts_start`` and
``pts_end`` (Out exclusive), stored exactly as marked; keyframe snapping happens at
export (docs/decisions/0006). A *period* is a span event of type ``period``: playing
time (kick-off to the half-time whistle, and so on). When a video has periods, the
pipeline only analyzes, tracks and scores frames inside them (``periods``).

Machine suggestions (whistles, later goals and corners) are events with ``source:
"auto"`` and ``status: "suggested"``, seeded into the file by ``Annotations.seed``. A
person reviews them like any event: an edit or ``confirm`` makes them ``confirmed``, a
delete rejects them. A later run replaces only suggestions nobody reviewed, and never
brings back a rejected one (docs/decisions/0005).

The file lives next to its video as ``<video file name>.annotations.jsonl``, or in the
user data directory when the video's folder is read-only (``locate``). It is tied to the
video by its content fingerprint, not by the name.

Not implemented yet: ``crop`` and ``sport`` of views.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from openpitch import __version__
from openpitch.core.pitch.calibration import PitchCalibration
from openpitch.core.pitch.field import PitchField
from openpitch.core.pitch.model import PitchDims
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


class Generator(BaseModel):
    """What produced a suggestion: a pipeline stage, its version and settings."""

    model_config = ConfigDict(frozen=True)

    #: The stage, e.g. ``whistles``.
    stage: str
    version: str = __version__
    #: A short digest of the stage's settings.
    params: str | None = None


def params_digest(params: dict) -> str:
    """A short digest of settings, for ``Generator.params``."""
    text = json.dumps(params, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class CameraKey(BaseModel):
    """One keyframe of a camera path: where the virtual camera looks at ``pts``."""

    model_config = ConfigDict(frozen=True)

    pts: int
    #: Degrees, in the panorama's cylinder frame (``openpitch.core.stitch.view``).
    yaw: float
    pitch: float
    #: Horizontal field of view (degrees).
    fov: float = Field(gt=0, lt=180)


class CameraPath(BaseModel):
    """How a virtual camera moves across a clip of a panorama (docs/decisions/0016):
    keyframes, interpolated smoothly between them and held before the first and after
    the last (``openpitch.core.stitch.camerapath``).

    ``layout`` identifies the panorama layout the path was made for
    (``camerapath.layout_id``), so a re-stitch that moved the panorama can be noticed.
    A path made by following the action is a suggestion like an automatic event (0005):
    ``source: auto``, ``status: suggested`` until a person confirms or edits it, and
    its ``generator``.
    """

    model_config = ConfigDict(frozen=True)

    keys: list[CameraKey] = Field(min_length=1)
    layout: str | None = None
    source: Literal["manual", "auto"] = "manual"
    status: Literal["suggested", "confirmed"] | None = None
    generator: Generator | None = None

    @property
    def suggested(self) -> bool:
        return self.status == "suggested"

    @model_validator(mode="after")
    def _keys(self) -> CameraPath:
        times = [k.pts for k in self.keys]
        if any(b <= a for a, b in zip(times, times[1:], strict=False)):
            raise ValueError("camera path keys must be in strictly increasing pts")
        return self


class TeamInfo(BaseModel):
    """A team of a view: its id (0 or 1, what marks and assignments use), and how it
    is called and shown."""

    model_config = ConfigDict(frozen=True)

    id: int
    label: str | None = None
    #: Display colour, ``#rrggbb`` (None: the colour found for its shirts).
    color: str | None = None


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
    #: Machine suggestions: "suggested" until a person confirms, adjusts or deletes it.
    status: Literal["suggested", "confirmed"] | None = None
    generator: Generator | None = None
    #: 0..1, how sure the generator was.
    confidence: float | None = None
    #: Clips of a panorama: where the virtual camera looks (docs/decisions/0016).
    camera_path: CameraPath | None = None
    #: Playing time only: the names of its teams, by team id, where they differ from the
    #: view's (a tournament day's games, docs/decisions/0026). Colours stay the view's.
    teams: list[TeamInfo] = Field(default=[], exclude_if=lambda v: not v)
    author: str | None = None
    created_at: str = Field(default_factory=_now)

    @property
    def suggested(self) -> bool:
        return self.status == "suggested"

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

    @model_validator(mode="after")
    def _teams(self) -> Event:
        if self.teams and (self.event_type != "period" or not self.is_span):
            raise ValueError("only playing time (a period span) has team names")
        return self


class AreaSource(BaseModel):
    """Where a pitch area taken over from another recording came from, and how well the
    two pictures matched (``openpitch.core.pitch.transfer``)."""

    model_config = ConfigDict(frozen=True)

    content_hash: str
    path_hint: str | None = None
    #: Matched background points that fit, and their median error (source pixels).
    inliers: int
    error: float


#: Roles of a person on the pitch (docs/decisions/0020).
Role = Literal["player", "goalkeeper", "substitute", "referee", "other"]

#: Roles that belong to a team (0 or 1).
TEAM_ROLES = ("player", "goalkeeper", "substitute")


class TeamMark(BaseModel):
    """A person's statement about who is in a box (docs/decisions/0020): "the person in
    ``bbox`` at ``frame`` is a player of team 0" (or its goalkeeper, a substitute, a
    referee, other).

    A mark is a seed (its colours are a prototype of its class) and a correction (the
    track segment it lies on gets its class); a substitute's mark is only a correction,
    since a substitute wears the team's kit (docs/decisions/0030). It refers to a frame
    and pixels, never to a track id, so it outlives tracking or detecting again.
    """

    model_config = ConfigDict(frozen=True)

    type: Literal["team_mark"] = "team_mark"
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    view_id: str = DEFAULT_VIEW
    frame: int
    pts: int
    #: ``[x1, y1, x2, y2]`` in source pixels: the detection that was marked.
    bbox: tuple[float, float, float, float]
    #: 0 or 1; None for referees and others.
    team: int | None = None
    role: Role = "player"
    author: str | None = None
    created_at: str = Field(default_factory=_now)

    @model_validator(mode="after")
    def _team(self) -> TeamMark:
        if self.role in TEAM_ROLES and self.team not in (0, 1):
            raise ValueError("players, goalkeepers and substitutes need team 0 or 1")
        if self.role in ("referee", "other") and self.team is not None:
            raise ValueError("referees and others have no team")
        return self


class View(BaseModel):
    """A view of the video (docs/decisions/0003): its pitch area, its pitch and the
    pitch calibration.

    Twin mode will give a video two views, each with its own crop, pitch area and
    calibration. The pitch area is a polygon in source pixels around the pitch, drawn by
    the user (``openpitch.core.pitch.PitchArea``). The pitch is its size and markings
    (``openpitch.core.pitch.model.PitchDims``), and the calibration the clicked
    landmarks with the camera fitted to them (docs/decisions/0019). A field is the
    pitch played on when it is not that pitch (docs/decisions/0024). Change one of them
    with ``model_copy`` of the current view, so the others stay.
    """

    model_config = ConfigDict(frozen=True)

    type: Literal["view"] = "view"
    id: str = DEFAULT_VIEW
    label: str | None = None
    #: ``[[x, y], ...]`` in source pixels, at least three points; None: no pitch area.
    area: list[tuple[float, float]] | None = None
    #: Set when the area was taken over from another recording, not drawn here.
    area_from: AreaSource | None = None
    #: The pitch's size and markings (None: not entered; the standard full size is
    #: assumed where one is needed).
    pitch: PitchDims | None = None
    #: The pitch calibration (docs/decisions/0019), on the pitch above (the reference
    #: pitch).
    calibration: PitchCalibration | None = None
    #: The pitch played on when it is a field placed on the reference pitch (a
    #: small-sided game's, docs/decisions/0024); None: the reference pitch itself.
    field: PitchField | None = None
    #: Names and colours of the teams (docs/decisions/0020); empty: not named.
    teams: list[TeamInfo] = []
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
    #: "replaced": a newer run of the generator took over an unreviewed suggestion. Any
    #: other delete of a suggestion rejects it, and later runs leave it out.
    reason: Literal["replaced"] | None = None
    author: str | None = None
    created_at: str = Field(default_factory=_now)


Record = Annotated[Header | Event | View | TeamMark | Delete, Field(discriminator="type")]
_RECORD = TypeAdapter(Record)


def dump_record(record: Header | Event | View | TeamMark | Delete) -> str:
    """One JSON line (without the newline). Unset optional fields are left out."""
    return record.model_dump_json(exclude_none=True)


def parse_record(line: str) -> Header | Event | View | TeamMark | Delete:
    return _RECORD.validate_json(line)


def auto_id(content_hash: str, stage: str, event_type: str, *times: int | None) -> str:
    """The id of a suggestion: the same video, stage, type and time give the same id, so
    files of coaches who ran the same detector merge without duplicates."""
    key = "|".join([content_hash, stage, event_type, *(str(t) for t in times)])
    return "auto-" + hashlib.sha256(key.encode()).hexdigest()[:20]


def _bounds(event: Event) -> tuple[int, int]:
    if event.is_span:
        return event.pts_start, event.pts_end  # type: ignore[return-value]
    return event.pts, event.pts  # type: ignore[return-value]


def _same_moment(a: Event, b: Event, tolerance: int) -> bool:
    """Whether two events of one type are about the same thing: spans that overlap,
    points within ``tolerance`` pts."""
    if a.event_type != b.event_type:
        return False
    (a0, a1), (b0, b1) = _bounds(a), _bounds(b)
    if a.is_span and b.is_span:
        return a0 < b1 and b0 < a1
    return a0 - tolerance <= b1 and b0 - tolerance <= a1


class SeedResult(BaseModel):
    added: int = 0
    #: Unreviewed suggestions of an earlier run taken over or removed.
    replaced: int = 0
    #: Left out: a person already reviewed or rejected the same moment.
    kept_reviewed: int = 0
    kept_rejected: int = 0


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


def period_events(annotations: Annotations) -> list[Event]:
    """The playing time of a video as its events, in time order."""
    return sorted(
        (e for e in annotations.events if e.event_type == PERIOD and e.is_span),
        key=lambda e: e.pts_start,  # type: ignore[arg-type,return-value]
    )


def teams_in(
    annotations: Annotations, start: int, end: int, view_id: str = DEFAULT_VIEW
) -> list[TeamInfo]:
    """The view's teams as named in ``[start, end)`` (pts): with the names and colours
    of the playing time there, when exactly one playing time overlaps the range and it
    has its own (docs/decisions/0026, 0030); else the view's."""
    view = annotations.view(view_id)
    teams = {t.id: t for t in (view.teams if view is not None else [])}
    overlapping = [
        e
        for e in period_events(annotations)
        if e.pts_start < end and start < e.pts_end  # type: ignore[operator]
    ]
    if len(overlapping) == 1:
        for named in overlapping[0].teams:
            base = teams.get(named.id, TeamInfo(id=named.id))
            own = {k: v for k, v in (("label", named.label), ("color", named.color)) if v}
            teams[named.id] = base.model_copy(update=own)
    return [teams[k] for k in sorted(teams)]


def teams_at(annotations: Annotations, pts: int, view_id: str = DEFAULT_VIEW) -> list[TeamInfo]:
    """The view's teams as named at ``pts`` (see ``teams_in``)."""
    return teams_in(annotations, pts, pts + 1, view_id)


def clips(annotations: Annotations) -> list[Event]:
    """The clips of a video (spans that are not playing time), in time order."""
    return sorted(
        (e for e in annotations.events if e.is_span and e.event_type != PERIOD),
        key=lambda e: e.pts_start,  # type: ignore[arg-type,return-value]
    )


def find_clip(events: list[Event], name: str) -> Event | None:
    """A clip of ``events`` by its title, its number in that order (1, 2, ...) or the
    start of its id (when only one id starts so). A number is always a clip number, also
    when it is out of range, so that "2" never matches an id that starts with 2."""
    for event in events:
        if event.title == name:
            return event
    if name.isdigit():
        return events[int(name) - 1] if 1 <= int(name) <= len(events) else None
    hits = [e for e in events if e.id.startswith(name)]
    return hits[0] if len(hits) == 1 else None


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


def saved_view(content_hash: str, video=None, view_id: str = DEFAULT_VIEW) -> View | None:
    """The view saved for a video, or None (no file or view)."""
    path = find_annotations(content_hash, video)
    if path is None:
        return None
    annotations = Annotations.load(path)
    if annotations.header.video.content_hash != content_hash:
        return None
    return annotations.view(view_id)


def pitch_area(content_hash: str, video=None, view_id: str = DEFAULT_VIEW):
    """The pitch area saved for a video's view, or None (no file, view or area)."""
    view = saved_view(content_hash, video, view_id)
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
        marks: dict[str, TeamMark] | None = None,
    ) -> None:
        self.path = path
        self.header = header
        self._events = events
        self._views = views or {}
        self._marks = marks or {}
        #: Suggestions a person deleted (rejected), by id.
        self.rejected: dict[str, Event] = {}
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
        self.refresh()
        self._append(event)
        self._events.pop(event.id, None)  # an edit moves to the end, like on reload
        self._events[event.id] = event
        return event

    def delete(
        self, event_id: str, author: str | None = None, reason: Literal["replaced"] | None = None
    ) -> None:
        self.refresh()
        if event_id not in self._events:
            raise KeyError(event_id)
        self._append(Delete(id=event_id, author=author, reason=reason))
        event = self._events.pop(event_id)
        if event.source == "auto" and reason is None:
            self.rejected[event_id] = event

    def confirm(self, event_id: str, author: str | None = None) -> Event:
        """Mark a suggestion as reviewed and right."""
        self.refresh()
        event = self._events[event_id]
        if not event.suggested:
            return event
        return self.put(event.model_copy(update={"status": "confirmed", "author": author}))

    def put_path(self, event_id: str, path: CameraPath | None) -> Event:
        """Set (or, with None, remove) the camera path of an event, as a person does."""
        event = self._events[event_id]
        return self.put(event.model_copy(update={"camera_path": path}))

    def suggest_path(self, event_id: str, path: CameraPath) -> bool:
        """Put an automatic path (``status: suggested``) on an event, replacing only a
        path nobody reviewed: a confirmed or hand-made path stays (docs/decisions/0005).
        False when it was kept, or when the same path is there already."""
        if not path.suggested:
            raise ValueError("suggest_path takes a suggested path")
        event = self._events[event_id]
        old = event.camera_path
        if old is not None and not old.suggested:
            return False
        if old == path:
            return False
        self.put(event.model_copy(update={"camera_path": path}))
        return True

    def confirm_path(self, event_id: str, author: str | None = None) -> Event:
        """Mark an event's suggested camera path as reviewed and right."""
        event = self._events[event_id]
        path = event.camera_path
        if path is None or not path.suggested:
            return event
        confirmed = path.model_copy(update={"status": "confirmed"})
        return self.put(event.model_copy(update={"camera_path": confirmed, "author": author}))

    def seed(self, suggestions: list[Event], stage: str, tolerance: int = 0) -> SeedResult:
        """Put a generator's suggestions into the file.

        Unreviewed suggestions of an earlier run of ``stage`` are replaced; a suggestion
        is left out when a person already confirmed, adjusted or rejected an event of
        the same type at the same moment (spans that overlap, points within
        ``tolerance`` pts). Suggestions need ``auto_id`` ids, so a run repeated gives
        the same ids and changes nothing.
        """
        self.refresh()
        result = SeedResult()
        for event in suggestions:
            if not (event.suggested and event.generator and event.generator.stage == stage):
                raise ValueError("seed takes suggestions of its stage (status 'suggested')")
        new_ids = {e.id for e in suggestions}
        for old in self.events:
            ours = old.suggested and old.generator and old.generator.stage == stage
            if ours and old.id not in new_ids:
                self.delete(old.id, reason="replaced")
                result.replaced += 1
        reviewed = [
            e
            for e in self.events
            if e.source == "auto" and not e.suggested and e.generator and e.generator.stage == stage
        ]
        for event in suggestions:
            live = self._events.get(event.id)
            if live is not None and live.suggested:
                if live.model_dump(exclude={"created_at"}) != event.model_dump(
                    exclude={"created_at"}
                ):
                    self.put(event)
                    result.replaced += 1
                continue
            if live is not None or any(_same_moment(event, r, tolerance) for r in reviewed):
                result.kept_reviewed += 1
            elif event.id in self.rejected or any(
                _same_moment(event, r, tolerance)
                for r in self.rejected.values()
                if r.generator and r.generator.stage == stage
            ):
                result.kept_rejected += 1
            else:
                self.put(event)
                result.added += 1
        return result

    @property
    def views(self) -> list[View]:
        return list(self._views.values())

    def view(self, view_id: str = DEFAULT_VIEW) -> View | None:
        return self._views.get(view_id)

    def update_view(self, view_id: str = DEFAULT_VIEW, **fields) -> View:
        """Change some fields of a view (creating it if needed), keeping the others."""
        self.refresh()
        old = self._views.get(view_id) or View(id=view_id)
        fields.setdefault("created_at", _now())
        return self.put_view(View.model_validate({**old.model_dump(), **fields}))

    def put_view(self, view: View) -> View:
        """Add a view, or supersede the one with the same ``id``."""
        self.refresh()
        self._append(view)
        self._views[view.id] = view
        return view

    @property
    def marks(self) -> list[TeamMark]:
        """The live team marks (docs/decisions/0020), in file order."""
        return list(self._marks.values())

    def team_marks(self, view_id: str = DEFAULT_VIEW) -> list[TeamMark]:
        return [m for m in self._marks.values() if m.view_id == view_id]

    def put_mark(self, mark: TeamMark) -> TeamMark:
        """Add a team mark, or supersede the one with the same ``id``."""
        self.refresh()
        self._append(mark)
        self._marks.pop(mark.id, None)
        self._marks[mark.id] = mark
        return mark

    def delete_mark(self, mark_id: str, author: str | None = None) -> None:
        self.refresh()
        if mark_id not in self._marks:
            raise KeyError(mark_id)
        self._append(Delete(id=mark_id, author=author))
        del self._marks[mark_id]

    def _append(self, record: Event | View | TeamMark | Delete) -> None:
        self._log.append(dump_record(record))

    # -- changes on disk (docs/decisions/0018) ----------------------------------------

    def changed_on_disk(self) -> bool:
        """Whether someone else changed the file since it was loaded or we last wrote."""
        return self._log.changed()

    def reload(self) -> None:
        """Read the file again, in place (whoever holds this object sees the new state)."""
        if not self.path.exists():
            raise userfile.FileChangedError(f"{self.path} was moved or deleted since it was read")
        fresh = Annotations.load(self.path)
        if fresh.header.video.content_hash != self.header.video.content_hash:
            raise AnnotationsError(f"{self.path} now belongs to another video")
        self.header, self._events, self._views = fresh.header, fresh._events, fresh._views
        self._marks = fresh._marks
        self.rejected, self.skipped, self._log = fresh.rejected, fresh.skipped, fresh._log

    def refresh(self) -> bool:
        """Reload if the file changed on disk, so a write never goes into a file that was
        replaced under us (compacted, moved back) or misses another writer's lines."""
        if not self._log.changed():
            return False
        self.reload()
        return True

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
        marks: dict[str, TeamMark] = {}
        rejected: dict[str, Event] = {}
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
            elif isinstance(record, TeamMark):
                marks.pop(record.id, None)
                marks[record.id] = record
            else:
                gone = events.pop(record.id, None)
                views.pop(record.id, None)
                marks.pop(record.id, None)
                if gone is not None and gone.source == "auto" and record.reason is None:
                    rejected[record.id] = gone
        if header is None:
            raise AnnotationsError(f"{path}: no header")
        if header.schema_version > SCHEMA_VERSION:
            raise AnnotationsError(
                f"{path}: schema version {header.schema_version} is newer than this"
                f" OpenPitch ({SCHEMA_VERSION})"
            )
        result = cls(path, header, events, views, marks)
        result.rejected = rejected
        result.skipped = lines.skipped
        # Bytes of a write that never finished are cut on the next append.
        result._log = userfile.AppendOnly(path, lines.valid_size, lines.stamp)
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
