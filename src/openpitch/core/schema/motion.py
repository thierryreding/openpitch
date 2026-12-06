# SPDX-License-Identifier: GPL-3.0-or-later
"""The per-video motion file: how a static camera moved (sway, a knock), frame by frame
(docs/design/pipeline.md, "Camera sway").

JSONL, append-only like the analysis file, written by the motion stage
(``openpitch.core.motion.run``) as ``<video file name>.motion.jsonl`` next to the video
or in the user data directory. Records:
- ``header``: the video (fingerprint, size) and how the motion was measured;
- ``reference``: from this frame on, homographies map to this frame's picture. The
  first one is the picture the pitch area and calibration are drawn on. A later one
  (after a knock the estimator could not follow) carries ``to_previous``, its picture
  mapped to the previous reference's, if that could be measured; without it, its
  frames cannot be related to the first reference;
- ``frame``: an analyzed frame's homography ``h`` (row-major 3x3) from its picture to
  the current reference's; omitted (None) while the camera is within ``still_px`` of the
  reference, which is most of the time on a tripod.

Like analyses, motion is machine output: it can be measured again at any time.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_serializer

from openpitch import __version__
from openpitch.core.schema.analysis import AnalysisVideo, DerivedFrom

SCHEMA_VERSION = 0
SUFFIX = ".motion.jsonl"


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


def _matrix(values) -> list[float] | None:
    if values is None:
        return None
    m = np.asarray(values, np.float64).reshape(3, 3)
    m = m / m[2, 2]
    return [float(f"{v:.9g}") for v in m.ravel()]


class Header(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["header"] = "header"
    kind: Literal["motion"] = "motion"
    schema_version: int = SCHEMA_VERSION
    created_at: str = Field(default_factory=_now)
    openpitch_version: str = __version__
    video: AnalysisVideo
    #: How the motion was measured (estimator, sizes, stride): two runs with the same
    #: params are the same run, and the second continues the first.
    params: dict[str, Any] = {}
    #: Set when the file was cut from a recording's (docs/decisions/0026).
    derived_from: DerivedFrom | None = None

    def same_run(self, other: Header) -> bool:
        keep = {"created_at", "openpitch_version"}
        return self.model_dump(mode="json", exclude=keep) == other.model_dump(
            mode="json", exclude=keep
        )


class Reference(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["reference"] = "reference"
    id: int
    frame: int
    pts: int
    #: This reference's picture mapped to the previous reference's (row-major 3x3);
    #: None for the first reference, or when it could not be measured.
    to_previous: list[float] | None = None

    @field_serializer("to_previous")
    def _m(self, m):
        return _matrix(m)


class Motion(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["frame"] = "frame"
    frame: int
    pts: int
    #: The frame's picture mapped to the current reference's (row-major 3x3); None:
    #: within ``still_px`` of it.
    h: list[float] | None = None
    #: How well the estimate fits (median reprojection error of the matched background
    #: points, pixels), if known.
    error: float | None = None

    @field_serializer("h")
    def _m(self, m):
        return _matrix(m)

    @field_serializer("error")
    def _e(self, e):
        return None if e is None else round(e, 3)


Record = Annotated[Header | Reference | Motion, Field(discriminator="type")]
_RECORD = TypeAdapter(Record)


def dump_record(record: Header | Reference | Motion) -> str:
    return record.model_dump_json(exclude_none=True)


def parse_record(line: str | bytes) -> Header | Reference | Motion:
    return _RECORD.validate_json(line)


class MotionError(ValueError):
    pass


def iter_records(path: str | os.PathLike[str]) -> Iterator[Header | Reference | Motion]:
    raw = Path(path).read_bytes()
    raw = raw[: raw.rfind(b"\n") + 1]  # a torn last line from an interrupted run
    for number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = parse_record(line)
        except (ValidationError, json.JSONDecodeError) as exc:
            raise MotionError(f"{path}:{number}: {exc}") from exc
        if (number == 1) != isinstance(record, Header):
            raise MotionError(f"{path}:{number}: the header must be the first line, once")
        yield record


def read_header(path: str | os.PathLike[str]) -> Header | None:
    try:
        with Path(path).open("rb") as f:
            record = parse_record(f.readline())
    except (OSError, ValidationError, json.JSONDecodeError):
        return None
    return record if isinstance(record, Header) else None


class MotionWriter:
    """Appends records to a motion file; resumes a file holding the same run."""

    def __init__(self, path: Path, header: Header, last_frame: int | None, references: int) -> None:
        self.path = path
        self.header = header
        #: The last frame written (None: none yet).
        self.last_frame = last_frame
        #: References written so far.
        self.references = references
        self._file = path.open("ab")

    @classmethod
    def open(cls, path: str | os.PathLike[str], header: Header) -> MotionWriter:
        path = Path(path)
        if path.exists() and path.stat().st_size > 0:
            raw = path.read_bytes()
            size = raw.rfind(b"\n") + 1
            records = list(iter_records(path))
            existing = records[0]
            if not isinstance(existing, Header) or not existing.same_run(header):
                raise MotionError(f"{path} holds another motion run; remove it or pick another")
            frames = [r.frame for r in records if isinstance(r, Motion)]
            refs = sum(1 for r in records if isinstance(r, Reference))
            with path.open("r+b") as f:
                f.truncate(size)
            return cls(path, existing, frames[-1] if frames else None, refs)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(dump_record(header).encode() + b"\n")
        return cls(path, header, None, 0)

    def write(self, record: Reference | Motion) -> None:
        self._file.write(dump_record(record).encode() + b"\n")
        self._file.flush()
        if isinstance(record, Motion):
            self.last_frame = record.frame
        else:
            self.references += 1

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> MotionWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# -- location -------------------------------------------------------------------------


def motion_path(video: str | os.PathLike[str]) -> Path:
    video = Path(video)
    return video.with_name(video.name + SUFFIX)


def fallback_path(content_hash: str) -> Path:
    from openpitch.core.datadir import data_dir

    scheme, _, digest = content_hash.partition(":")
    return data_dir() / "motion" / f"{scheme}-{digest}{SUFFIX}"


def default_motion_path(video: str | os.PathLike[str], content_hash: str) -> Path:
    """Next to the video if its folder is writable, else in the user data directory
    (like analyses, docs/decisions/0011)."""
    beside = motion_path(video)
    if beside.exists() or os.access(beside.parent, os.W_OK):
        return beside
    return fallback_path(content_hash)


def find_motion(content_hash: str, video: str | os.PathLike[str] | None = None) -> Path | None:
    """The motion file of a video, if there is one: next to it, else in the data dir."""
    candidates = [motion_path(video)] if video is not None else []
    candidates.append(fallback_path(content_hash))
    for path in candidates:
        header = read_header(path) if path.exists() else None
        if header is not None and header.video.content_hash == content_hash:
            return path
    return None


def motion_for_analysis(analysis: str | os.PathLike[str]) -> Path | None:
    """The motion file of the video an analysis file belongs to, if there is one."""
    from openpitch.core.schema.analysis import read_header as read_analysis_header
    from openpitch.core.schema.analysis import video_candidates

    header = read_analysis_header(analysis)
    if header is None:
        return None
    for video in video_candidates(analysis, header):
        found = find_motion(header.video.content_hash, video)
        if found is not None:
            return found
    return find_motion(header.video.content_hash)


def digest(path: str | os.PathLike[str]) -> str:
    """A short fingerprint of a motion file's content (what a tracked run records)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


# -- reading --------------------------------------------------------------------------


class MotionTrack:
    """A motion file as homographies from analyzed frames to the first reference.

    ``at(frame)`` interpolates between measured frames, so a detection run with another
    stride can use it. Frames of a reference that could not be related to the first one
    map to their own reference (``linked(frame)`` is then false).
    """

    def __init__(
        self,
        header: Header,
        frames: np.ndarray,
        matrices: np.ndarray,
        linked: np.ndarray,
        step: int,
        pts: np.ndarray | None = None,
        errors: np.ndarray | None = None,
        references: list[Reference] | None = None,
    ) -> None:
        self.header = header
        self.frames = frames
        self.matrices = matrices
        self._linked = linked
        #: Largest gap (frames) bridged by interpolation.
        self.step = step
        #: Per measured frame: its pts and the fit error (NaN where unknown).
        self.pts = np.zeros(len(frames), np.int64) if pts is None else pts
        self.errors = np.full(len(frames), np.nan) if errors is None else errors
        #: The reference records, in file order.
        self.references = references or []

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> MotionTrack:
        header: Header | None = None
        to_root = np.eye(3)
        linked = True
        frames, mats, links, pts, errors = [], [], [], [], []
        references: list[Reference] = []
        for record in iter_records(path):
            if isinstance(record, Header):
                header = record
            elif isinstance(record, Reference):
                references.append(record)
                if record.id == 0:
                    to_root, linked = np.eye(3), True
                elif record.to_previous is not None and linked:
                    to_root = to_root @ np.asarray(record.to_previous).reshape(3, 3)
                else:
                    to_root, linked = np.eye(3), False
            else:
                h = np.eye(3) if record.h is None else np.asarray(record.h).reshape(3, 3)
                m = to_root @ h
                frames.append(record.frame)
                mats.append(m / m[2, 2])
                links.append(linked)
                pts.append(record.pts)
                errors.append(np.nan if record.error is None else record.error)
        if header is None:
            raise MotionError(f"{path}: no header")
        f = np.array(frames, np.int64)
        step = int(np.median(np.diff(f))) if len(f) > 1 else 1
        order = np.argsort(f, kind="stable")
        return cls(
            header,
            f[order],
            np.array(mats).reshape(-1, 3, 3)[order],
            np.array(links, bool)[order],
            max(1, step),
            np.array(pts, np.int64)[order],
            np.array(errors, np.float64)[order],
            references,
        )

    @property
    def linked_mask(self) -> np.ndarray:
        """Per measured frame, whether it relates to the first reference."""
        return self._linked

    def at(self, frame: int) -> np.ndarray | None:
        """The homography of ``frame`` to the first reference (None: not measured)."""
        f = self.frames
        if len(f) == 0:
            return None
        i = int(np.searchsorted(f, frame))
        if i < len(f) and f[i] == frame:
            return self.matrices[i]
        if i == 0 or i == len(f):
            j = 0 if i == 0 else len(f) - 1
            return self.matrices[j] if abs(int(f[j]) - frame) <= self.step else None
        a, b = int(f[i - 1]), int(f[i])
        if b - a > 2 * self.step or self._linked[i - 1] != self._linked[i]:
            near = i - 1 if frame - a <= b - frame else i
            return self.matrices[near] if abs(int(f[near]) - frame) <= self.step else None
        w = (frame - a) / (b - a)
        m = (1 - w) * self.matrices[i - 1] + w * self.matrices[i]
        return m / m[2, 2]

    def linked(self, frame: int) -> bool:
        """Whether ``frame`` relates to the first reference (the drawn picture)."""
        if len(self.frames) == 0:
            return True
        i = min(int(np.searchsorted(self.frames, frame)), len(self.frames) - 1)
        return bool(self._linked[i])
