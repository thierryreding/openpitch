# SPDX-License-Identifier: GPL-3.0-or-later
"""The per-video whistles file: the whistle-like sounds found in a video's audio
(docs/design/pipeline.md, "Whistles").

JSONL, ``<video file name>.whistles.jsonl`` next to the video, else in the user data
directory under ``whistles/`` by the video's fingerprint (the rules of the other
per-video files, docs/decisions/0011). Records:
- ``header``: the video (fingerprint, name, time base), its first pts, the audio's
  length and the recording's wall-clock start, the detector settings, and the
  referee's whistle pitch the ``referee`` flags were set with (None: not found);
- ``whistle``: one per whistle-like sound, in time order: ``pts`` (video pts at its
  start), ``start``/``end`` (seconds of the stream timeline), pitch, peak, ``kind``
  and whether it is taken for the referee's.

Machine output (docs/decisions/0005): bulk output stays out of the annotations file.
The file is written whole, once, and a new run replaces it (it is regenerated, not
edited), so it never has to be resumed.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from openpitch import __version__
from openpitch.core.schema import userfile

SCHEMA_VERSION = 0
SUFFIX = ".whistles.jsonl"
FOLDER = "whistles"


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


class WhistlesVideo(BaseModel):
    model_config = ConfigDict(frozen=True)

    #: Content fingerprint (docs/decisions/0008): the identity.
    content_hash: str
    path_hint: str | None = None
    #: Time base of the video stream ``pts`` refer to, e.g. "1/60000".
    time_base: str
    #: The video stream's first pts.
    start_pts: int = 0


class Header(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["header"] = "header"
    kind: Literal["whistles"] = "whistles"
    schema_version: int = SCHEMA_VERSION
    created_at: str = Field(default_factory=_now)
    openpitch_version: str = __version__
    video: WhistlesVideo
    #: Seconds of stream time the audio covers, and the recording's wall-clock start.
    duration: float
    recorded: _dt.datetime | None = None
    #: Detector settings: ``whistle`` (``WhistleSpec``) and ``referee`` (``RefereeSpec``).
    params: dict[str, Any] = {}
    #: The referee's whistle pitch (Hz) the flags were set with, from all the
    #: recordings analyzed together; None: too few clear whistles to tell.
    referee_pitch: float | None = None


class WhistleRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["whistle"] = "whistle"
    #: Video pts at its start.
    pts: int
    #: Start and end, seconds of the stream timeline.
    start: float
    end: float
    #: Median pitch, pitch range and median pitch change per frame (Hz).
    pitch: float
    sweep: float
    jitter: float
    #: Mean and highest tonality (dB above the band median).
    tonality: float
    peak: float
    #: "short" or "long".
    kind: str
    series: int = 0
    referee: bool = False

    @property
    def seconds(self) -> float:
        return self.end - self.start


Record = Annotated[Header | WhistleRecord, Field(discriminator="type")]
_RECORD = TypeAdapter(Record)


def dump_record(record: Header | WhistleRecord) -> str:
    return record.model_dump_json()


def parse_record(line: str | bytes) -> Header | WhistleRecord:
    return _RECORD.validate_json(line)


class WhistlesError(ValueError):
    pass


class WhistlesFile(BaseModel):
    """A whistles file as read."""

    header: Header
    whistles: list[WhistleRecord]

    def write(self, path: str | os.PathLike[str]) -> Path:
        """Write (or replace) the file at ``path``, atomically."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [dump_record(self.header), *(dump_record(w) for w in self.whistles)]
        tmp = path.with_name(f".{path.name}.partial")
        try:
            tmp.write_text("".join(line + "\n" for line in lines))
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return path

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> WhistlesFile:
        header: Header | None = None
        whistles: list[WhistleRecord] = []
        for number, line in enumerate(Path(path).read_bytes().splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = parse_record(line)
            except (ValidationError, json.JSONDecodeError) as exc:
                raise WhistlesError(f"{path}:{number}: {exc}") from exc
            if (header is None) != isinstance(record, Header):
                raise WhistlesError(f"{path}:{number}: the header must be the first line, once")
            if isinstance(record, Header):
                header = record
            else:
                whistles.append(record)
        if header is None:
            raise WhistlesError(f"{path}: no header")
        return cls(header=header, whistles=whistles)


def read_header(path: str | os.PathLike[str]) -> Header | None:
    try:
        with Path(path).open("rb") as f:
            record = parse_record(f.readline())
    except (OSError, ValidationError, json.JSONDecodeError):
        return None
    return record if isinstance(record, Header) else None


# -- location -------------------------------------------------------------------------


def whistles_path(video: str | os.PathLike[str]) -> Path:
    """The whistles file next to ``video``."""
    return userfile.beside_path(video, SUFFIX)


def fallback_path(content_hash: str) -> Path:
    return userfile.fallback_path(content_hash, SUFFIX, FOLDER)


def default_whistles_path(video: str | os.PathLike[str], content_hash: str) -> Path:
    """Where to write the whistles file of ``video``: next to it if that can be written,
    else in the user data directory (docs/decisions/0011). One already in the data
    directory is replaced there, since ``find_whistles`` reads it first."""
    beside = whistles_path(video)
    if fallback_path(content_hash).exists():
        return fallback_path(content_hash)
    writable = os.access(beside, os.W_OK) if beside.exists() else os.access(beside.parent, os.W_OK)
    return beside if writable else fallback_path(content_hash)


def find_whistles(content_hash: str, video: str | os.PathLike[str] | None = None) -> Path | None:
    """The whistles file of a video, if there is one whose header names it: the one in
    the data directory (it only exists because the folder could not be written), else
    the one next to ``video``."""
    candidates = [fallback_path(content_hash)]
    if video is not None:
        candidates.append(whistles_path(video))
    for path in candidates:
        header = read_header(path) if path.exists() else None
        if header is not None and header.video.content_hash == content_hash:
            return path
    return None
