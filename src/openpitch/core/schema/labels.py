# SPDX-License-Identifier: GPL-3.0-or-later
"""The per-video labels file: ground truth marked by people (docs/decisions/0013).

JSONL, append-only, like the annotations file and located the same way
(``openpitch.core.schema.userfile``): ``<video file name>.labels.jsonl`` next to the
video, or in the user data directory. Records:
- ``label``: an object (or, with ``verdict: "not"``, a negative: "this is not a ball")
  of a class in one frame, as a box in source pixels. Class ``spare_ball`` is a ball
  that is not the one in play (a spare by the touchline): a ball for the detector, a
  wrong choice for ball selection;
- ``done``: every object of these classes in this frame is labeled, so no label means
  none there (a frame without a ball is ``done`` for the ball, without a label);
- ``delete``: hides a label.

A later ``label`` with the same ``id`` supersedes the earlier one; a later ``done`` for a
frame replaces the earlier one. Coordinates only, never images.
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
from openpitch.core.schema.annotations import VideoRef
from openpitch.core.video.index import FrameIndex

SCHEMA_VERSION = 0
SUFFIX = ".labels.jsonl"
FOLDER = "labels"
BALL = "ball"
#: A ball, but not the one in play (a spare): the detector is right to find it, ball
#: selection wrong to choose it. Labeling one says nothing about the ball in play, so
#: it does not make the frame ``done`` for the ball.
SPARE = "spare_ball"


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


class Header(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["header"] = "header"
    kind: Literal["labels"] = "labels"
    schema_version: int = SCHEMA_VERSION
    created_at: str = Field(default_factory=_now)
    openpitch_version: str = __version__
    video: VideoRef


class Label(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["label"] = "label"
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    frame: int
    pts: int
    cls: str
    #: ``[x1, y1, x2, y2]`` in source pixels.
    bbox: tuple[float, float, float, float]
    #: ``object``: this is one; ``not``: this is not one (a rejected candidate).
    verdict: Literal["object", "not"] = "object"
    #: ``manual``: marked by hand; ``verified``: a machine detection a person accepted.
    source: Literal["manual", "verified"] = "manual"
    author: str | None = None
    created_at: str = Field(default_factory=_now)

    @model_validator(mode="after")
    def _box(self) -> Label:
        x1, y1, x2, y2 = self.bbox
        if x2 <= x1 or y2 <= y1:
            raise ValueError("a label box needs x2 > x1 and y2 > y1")
        return self

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def size(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(x2 - x1, y2 - y1)


class Done(BaseModel):
    """Every object of ``classes`` in this frame is labeled."""

    model_config = ConfigDict(frozen=True)

    type: Literal["done"] = "done"
    frame: int
    pts: int
    classes: list[str]
    author: str | None = None
    created_at: str = Field(default_factory=_now)


class Delete(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["delete"] = "delete"
    id: str
    author: str | None = None
    created_at: str = Field(default_factory=_now)


Record = Annotated[Header | Label | Done | Delete, Field(discriminator="type")]
_RECORD = TypeAdapter(Record)


def dump_record(record: Header | Label | Done | Delete) -> str:
    return record.model_dump_json(exclude_none=True)


def parse_record(line: str) -> Header | Label | Done | Delete:
    return _RECORD.validate_json(line)


class LabelsError(ValueError):
    pass


def labels_path(video: str | os.PathLike[str]) -> Path:
    return userfile.beside_path(video, SUFFIX)


def locate(video: str | os.PathLike[str], content_hash: str) -> Path:
    return userfile.locate(video, content_hash, SUFFIX, FOLDER)


def find_labels(content_hash: str, video: str | os.PathLike[str] | None = None) -> Path | None:
    """The existing labels file of a video, without creating one."""
    return userfile.find(content_hash, video, SUFFIX, FOLDER)


def find_for_analysis(analysis: str | os.PathLike[str]) -> Path | None:
    """The labels file of the video an analysis file belongs to, if there is one."""
    from openpitch.core.schema.analysis import read_header, video_candidates

    header = read_header(analysis)
    if header is None:
        return None
    content_hash = header.video.content_hash
    for video in video_candidates(analysis, header):
        found = find_labels(content_hash, video)
        if found is not None:
            return found
    return find_labels(content_hash)


class Labels:
    """A labels file: the live labels by id and the ``done`` classes by frame."""

    def __init__(
        self,
        path: Path,
        header: Header,
        labels: dict[str, Label] | None = None,
        done: dict[int, Done] | None = None,
    ) -> None:
        self.path = path
        self.header = header
        self._labels = labels or {}
        self._done = done or {}
        self.skipped: list[int] = []
        self._log = userfile.AppendOnly(path)

    # -- reading ----------------------------------------------------------------------

    @property
    def labels(self) -> list[Label]:
        return list(self._labels.values())

    @property
    def done_records(self) -> list[Done]:
        """The ``done`` records in effect, one per frame."""
        return list(self._done.values())

    def get(self, label_id: str) -> Label | None:
        return self._labels.get(label_id)

    def at(self, frame: int, cls: str | None = None) -> list[Label]:
        """Labels of ``frame`` (of class ``cls``), in file order."""
        return [
            label
            for label in self._labels.values()
            if label.frame == frame and (cls is None or label.cls == cls)
        ]

    def done_frames(self, cls: str) -> list[int]:
        """Frames in which every object of ``cls`` is labeled, in order."""
        return sorted(f for f, d in self._done.items() if cls in d.classes)

    def is_done(self, frame: int, cls: str) -> bool:
        done = self._done.get(frame)
        return done is not None and cls in done.classes

    # -- writing ----------------------------------------------------------------------

    def put(self, label: Label) -> Label:
        self.refresh()
        self._log.append(dump_record(label))
        self._labels.pop(label.id, None)
        self._labels[label.id] = label
        return label

    def delete(self, label_id: str, author: str | None = None) -> None:
        self.refresh()
        if label_id not in self._labels:
            raise KeyError(label_id)
        self._log.append(dump_record(Delete(id=label_id, author=author)))
        del self._labels[label_id]

    def mark_done(
        self, frame: int, pts: int, classes: list[str], author: str | None = None
    ) -> Done:
        """Mark ``classes`` as fully labeled in ``frame`` (replacing an earlier mark)."""
        done = Done(frame=frame, pts=pts, classes=sorted(set(classes)), author=author)
        self.refresh()
        self._log.append(dump_record(done))
        self._done[frame] = done
        return done

    def undo_done(self, frame: int, pts: int, cls: str) -> None:
        """``cls`` is no longer fully labeled in ``frame``."""
        self.refresh()
        done = self._done.get(frame)
        if done is not None and cls in done.classes:
            self.mark_done(frame, pts, [c for c in done.classes if c != cls])

    def set_ball(
        self, frame: int, pts: int, bbox: tuple[float, float, float, float] | None, **kw
    ) -> Label | None:
        """The ball of ``frame``: replaces its ball labels with one at ``bbox`` (None: no
        ball in this frame) and marks the frame done for the ball."""
        self.refresh()
        for old in self.at(frame, BALL):
            if old.verdict == "object":
                self.delete(old.id)
        label = None
        if bbox is not None:
            label = self.put(Label(frame=frame, pts=pts, cls=BALL, bbox=bbox, **kw))
        done = self._done.get(frame)
        classes = [*(done.classes if done else []), BALL]
        self.mark_done(frame, pts, classes)
        return label

    # -- changes on disk (docs/decisions/0018) ----------------------------------------

    def changed_on_disk(self) -> bool:
        """Whether someone else changed the file since it was loaded or we last wrote."""
        return self._log.changed()

    def reload(self) -> None:
        """Read the file again, in place."""
        if not self.path.exists():
            raise userfile.FileChangedError(f"{self.path} was moved or deleted since it was read")
        fresh = Labels.load(self.path)
        if fresh.header.video.content_hash != self.header.video.content_hash:
            raise LabelsError(f"{self.path} now belongs to another video")
        self.header, self._labels, self._done = fresh.header, fresh._labels, fresh._done
        self.skipped, self._log = fresh.skipped, fresh._log

    def refresh(self) -> bool:
        """Reload if the file changed on disk (see ``Annotations.refresh``)."""
        if not self._log.changed():
            return False
        self.reload()
        return True

    # -- opening ----------------------------------------------------------------------

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Labels:
        path = Path(path)
        lines = userfile.read(path, parse_record, LabelsError)
        header: Header | None = None
        labels: dict[str, Label] = {}
        done: dict[int, Done] = {}
        for number, record in lines:
            if header is None:
                if not isinstance(record, Header):
                    raise LabelsError(f"{path}: the first line is not a header")
                header = record
            elif isinstance(record, Header):
                raise LabelsError(f"{path}:{number}: a second header")
            elif isinstance(record, Label):
                labels.pop(record.id, None)
                labels[record.id] = record
            elif isinstance(record, Done):
                done[record.frame] = record
            else:
                labels.pop(record.id, None)
        if header is None:
            raise LabelsError(f"{path}: no header")
        if header.schema_version > SCHEMA_VERSION:
            raise LabelsError(
                f"{path}: schema version {header.schema_version} is newer than this"
                f" OpenPitch ({SCHEMA_VERSION})"
            )
        result = cls(path, header, labels, done)
        result.skipped = lines.skipped
        result._log = userfile.AppendOnly(path, lines.valid_size, lines.stamp)
        return result

    @classmethod
    def open(cls, path: str | os.PathLike[str], video: VideoRef) -> Labels:
        """Load ``path``, or create it for ``video``; refuses a file of another video."""
        path = Path(path)
        if path.exists() and path.stat().st_size > 0:
            result = cls.load(path)
            if result.header.video.content_hash != video.content_hash:
                raise LabelsError(f"{path} belongs to another video")
            return result
        header = Header(video=video)
        userfile.create(path, dump_record(header))
        return cls(path, header)


def open_for_video(
    video: str | os.PathLike[str], index: FrameIndex, path: str | os.PathLike[str] | None = None
) -> Labels:
    """Open (or create) the labels of ``video``, whose frame index is ``index``."""
    from openpitch.core.fingerprint import fingerprint

    video = Path(video)
    ref = VideoRef(
        content_hash=index.content_hash or fingerprint(video),
        path_hint=video.name,
        time_base=str(index.time_base),
    )
    target = Path(path) if path is not None else locate(video, ref.content_hash)
    return Labels.open(target, ref)
