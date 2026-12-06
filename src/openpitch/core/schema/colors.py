# SPDX-License-Identifier: GPL-3.0-or-later
"""The colour samples file: shirt colours of person detections (docs/decisions/0020).

Machine output of ``openpitch teams sample`` (``openpitch.core.teams.sample``): for
sampled frames of the playing time, the dominant shirt colours (CIELAB) of every person
detection large and unoccluded enough. JSONL, append-only and resumable like the
analysis file:
- ``header``: the video, the detection run the samples belong to (its file name and a
  digest of its parameters) and how the samples were taken;
- ``frame``: a sampled frame and its samples, each referring to a detection by its
  index in the frame and its box.

Samples belong to detections, not to tracks, so a tracked analysis made again from the
same detection run uses them as they are. The file is named after the detection
analysis: ``x.analysis.jsonl`` -> ``x.colors.jsonl``, next to the analysis it was made
from, else in the user data directory with the analyses.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_serializer

from openpitch import __version__
from openpitch.core.schema.analysis import SUFFIX as ANALYSIS_SUFFIX
from openpitch.core.schema.analysis import AnalysisVideo, DerivedFrom

SCHEMA_VERSION = 0
SUFFIX = ".colors.jsonl"


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


class DetectionRun(BaseModel):
    """The detection run samples belong to."""

    model_config = ConfigDict(frozen=True)

    #: File name of the detection analysis (informational).
    file: str
    #: ``params_digest`` of the detection run's parameters: the identity.
    digest: str


class Header(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["header"] = "header"
    kind: Literal["colors"] = "colors"
    schema_version: int = SCHEMA_VERSION
    created_at: str = Field(default_factory=_now)
    openpitch_version: str = __version__
    video: AnalysisVideo
    detections: DetectionRun
    #: How samples were taken (``SampleSpec``) and which frames were planned.
    params: dict[str, Any] = {}
    #: Set when the file was cut from a recording's (docs/decisions/0026).
    derived_from: DerivedFrom | None = None

    def same_run(self, other: Header) -> bool:
        skip = {"created_at", "openpitch_version"}
        return self.model_dump(mode="json", exclude=skip) == other.model_dump(
            mode="json", exclude=skip
        )


class Sample(BaseModel):
    """The shirt colours of one detection."""

    model_config = ConfigDict(frozen=True)

    #: Index of the detection in its frame's ``detections``.
    index: int
    #: Its box (source pixels), to check that the detection is still the same.
    bbox: tuple[float, float, float, float]
    #: Dominant colours ``[L, a, b, weight]`` (CIELAB, D65; weights sum to 1), heaviest
    #: first.
    colors: list[tuple[float, float, float, float]]
    #: Share of the shirt region left after removing the grass.
    shirt: float

    @field_serializer("bbox")
    def _bbox(self, bbox):
        return [round(float(v), 1) for v in bbox]

    @field_serializer("colors")
    def _colors(self, colors):
        return [[round(float(v), 1) for v in c[:3]] + [round(float(c[3]), 3)] for c in colors]

    @field_serializer("shirt")
    def _shirt(self, shirt):
        return round(float(shirt), 3)


class Frame(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["frame"] = "frame"
    frame: int
    pts: int
    samples: list[Sample] = []


Record = Annotated[Header | Frame, Field(discriminator="type")]
_RECORD = TypeAdapter(Record)


def dump_record(record: Header | Frame) -> str:
    return record.model_dump_json(exclude_none=True)


def parse_record(line: str | bytes) -> Header | Frame:
    return _RECORD.validate_json(line)


class ColorsError(ValueError):
    pass


def colors_name(detections_file: str) -> str:
    """``x.analysis.jsonl`` -> ``x.colors.jsonl``."""
    stem = (
        detections_file[: -len(ANALYSIS_SUFFIX)]
        if detections_file.endswith(ANALYSIS_SUFFIX)
        else Path(detections_file).stem
    )
    return stem + SUFFIX


def _lines(path: Path) -> tuple[list[bytes], int]:
    raw = path.read_bytes()
    end = raw.rfind(b"\n") + 1
    return raw[:end].splitlines(), end


def iter_records(path: str | os.PathLike[str]) -> Iterator[Header | Frame]:
    lines, _ = _lines(Path(path))
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = parse_record(line)
        except (ValidationError, json.JSONDecodeError) as exc:
            raise ColorsError(f"{path}:{number}: {exc}") from exc
        if (number == 1) != isinstance(record, Header):
            raise ColorsError(f"{path}:{number}: the header must be the first line, once")
        yield record


def read_header(path: str | os.PathLike[str]) -> Header | None:
    try:
        with Path(path).open("rb") as f:
            record = parse_record(f.readline())
    except (OSError, ValidationError, json.JSONDecodeError):
        return None
    return record if isinstance(record, Header) else None


class Colors:
    """A colour samples file in memory: the header and the frames by frame number."""

    def __init__(self, header: Header, frames: dict[int, Frame]) -> None:
        self.header = header
        self.frames = frames

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Colors:
        records = iter_records(path)
        header = next(records, None)
        if not isinstance(header, Header):
            raise ColorsError(f"{path}: empty")
        if header.schema_version > SCHEMA_VERSION:
            raise ColorsError(f"{path}: schema version {header.schema_version} is too new")
        frames = {r.frame: r for r in records if isinstance(r, Frame)}
        return cls(header, frames)


class ColorsWriter:
    """Appends frames to a colour samples file; ``open`` resumes the same run."""

    def __init__(self, path: Path, header: Header, done: set[int]) -> None:
        self.path = path
        self.header = header
        #: Frames already written (a resumed run skips them).
        self.done = done
        self._file = path.open("ab")

    @classmethod
    def open(cls, path: str | os.PathLike[str], header: Header) -> ColorsWriter:
        """Create ``path``, or resume it if it holds the same run; a file of another run
        (other settings, another detection run) is replaced: samples are derived data."""
        path = Path(path)
        if path.exists() and path.stat().st_size > 0:
            lines, size = _lines(path)
            existing = None
            with contextlib.suppress(ValidationError, json.JSONDecodeError):
                existing = parse_record(lines[0]) if lines else None
            if isinstance(existing, Header) and existing.same_run(header):
                done = set()
                for line in lines[1:]:
                    try:
                        record = parse_record(line)
                    except (ValidationError, json.JSONDecodeError):
                        break
                    if isinstance(record, Frame):
                        done.add(record.frame)
                with path.open("r+b") as f:
                    f.truncate(size)
                return cls(path, existing, done)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.partial")
        tmp.write_bytes(dump_record(header).encode() + b"\n")
        os.replace(tmp, path)
        return cls(path, header, set())

    def write(self, record: Frame) -> None:
        self._file.write(dump_record(record).encode() + b"\n")
        self._file.flush()
        self.done.add(record.frame)

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> ColorsWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
