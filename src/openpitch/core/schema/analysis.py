# SPDX-License-Identifier: GPL-3.0-or-later
"""The analysis file: machine output of the extraction pipeline (docs/decisions/0003).

JSONL, one ``type``-discriminated record per line, append-only: a ``header`` first, then
``calibration`` and ``frame`` records as the pipeline runs. One file per analyzed view.
Image coordinates are source-video pixels (never crop-relative), time is pts, pitch
units are meters; ``pitch_xy`` is derived on load and never stored.

Files are written so that a run can resume: ``AnalysisWriter.open`` reads an existing
file with the same header (video, view, models and run parameters), cuts a torn last
line, and says which frame comes next.

Default location: ``<video file name>.analysis.jsonl`` next to the video, or
``<video file name>.<view id>.analysis.jsonl`` for views other than ``main``.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_serializer

from openpitch import __version__

SCHEMA_VERSION = 0
SUFFIX = ".analysis.jsonl"
DEFAULT_VIEW = "main"


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


class AnalysisVideo(BaseModel):
    """The analyzed video (``header.video``)."""

    model_config = ConfigDict(frozen=True)

    #: Content fingerprint (docs/decisions/0008): the identity.
    content_hash: str
    path_hint: str | None = None
    width: int
    height: int
    #: Time base of the video stream the pts refer to, e.g. "1/30000".
    time_base: str
    frame_count: int
    fps_nominal: float | None = None
    codec: str | None = None
    pix_fmt: str | None = None
    color_range: str | None = None
    color_space: str | None = None


class ModelRef(BaseModel):
    model_config = ConfigDict(frozen=True)

    #: What the model does: detector, tracker, keypoints, ...
    role: str
    name: str
    #: Version, or a hash of the weights.
    version: str | None = None


class Crop(BaseModel):
    model_config = ConfigDict(frozen=True)

    x: int
    y: int
    w: int
    h: int


class PitchModel(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    variant: str | None = None


class View(BaseModel):
    """Video + optional crop + pitch model (twin mode: two views of one video)."""

    model_config = ConfigDict(frozen=True)

    id: str = DEFAULT_VIEW
    sport: Literal["soccer", "american_football"] = "soccer"
    pitch_model: PitchModel | None = None
    crop: Crop | None = None


class Team(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    label: str | None = None
    color: str | None = None


class DerivedFrom(BaseModel):
    """Where a file that was cut from another one's, not computed, came from
    (docs/decisions/0026): the file of the recording it was exported from, and the
    range copied, in that file's pts."""

    model_config = ConfigDict(frozen=True)

    #: The recording's content fingerprint.
    content_hash: str
    #: The recording's file name when it was cut (a hint, not an identity).
    path_hint: str | None = None
    #: The file of the recording it was cut from (its name).
    file: str | None = None
    #: The range copied, ``[pts_start, pts_end)`` in ``time_base``.
    pts_start: int
    pts_end: int
    time_base: str


class Header(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["header"] = "header"
    kind: Literal["analysis"] = "analysis"
    schema_version: int = SCHEMA_VERSION
    created_at: str = Field(default_factory=_now)
    openpitch_version: str = __version__
    models: list[ModelRef] = []
    video: AnalysisVideo
    #: Camera and lens, when known: ``{camera, view_type, camera_motion, lens}``.
    source: dict[str, Any] | None = None
    view: View = View()
    teams: list[Team] = []
    #: Run parameters (stride, working resolution, tiling, thresholds...): two runs with
    #: different parameters are different analyses, and a run only resumes its own.
    params: dict[str, Any] = {}
    #: Set when the file was cut from a recording's analysis (docs/decisions/0026).
    derived_from: DerivedFrom | None = None

    @property
    def stride(self) -> int:
        """Analyzed frames are this many frames apart. A tracks file keeps the stride of
        the detections it was built from in ``params["detections"]["params"]``."""
        params: Any = self.params
        while isinstance(params, dict):
            if params.get("stride"):
                return max(1, int(params["stride"]))
            detections = params.get("detections")
            params = detections.get("params") if isinstance(detections, dict) else None
        return 1

    def same_run(self, other: Header) -> bool:
        """True if ``other`` describes the same analysis (only the creation differs)."""
        skip = {"created_at", "openpitch_version"}
        # JSON mode: a header read back from a file has lists where a new one has tuples.
        mine = self.model_dump(mode="json", exclude=skip)
        return mine == other.model_dump(mode="json", exclude=skip)


class Point(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str | None = None
    image: tuple[float, float]
    pitch: tuple[float, float]


class Calibration(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["calibration"] = "calibration"
    id: str
    frame: int
    pts: int
    method: Literal["manual", "auto", "propagated"]
    points: list[Point] = []
    #: 3x3 image -> pitch, row-major.
    homography: tuple[float, ...] = Field(min_length=9, max_length=9)
    error: float | None = None


def _round(values, digits: int) -> list[float]:
    return [round(float(v), digits) for v in values]


class Detection(BaseModel):
    model_config = ConfigDict(frozen=True)

    #: Stable within a file; None when not tracked.
    track_id: int | None = None
    #: player, goalkeeper, referee, ball; ``person`` from detectors that cannot tell
    #: the roles apart (e.g. COCO models).
    cls: str
    conf: float
    #: ``[x1, y1, x2, y2]`` in source pixels.
    bbox: tuple[float, float, float, float]
    #: Image point used for the ground position (bottom center of the box if absent).
    foot: tuple[float, float] | None = None
    #: Team id from the header's ``teams``; None if unassigned.
    team: int | None = None
    #: Not detected: a position filled in between two detections (the chosen ball across
    #: a short gap, ``openpitch.core.track``). Written only when true, so files of runs
    #: without filling stay as they were.
    interpolated: bool = Field(default=False, exclude_if=lambda v: not v)

    @field_serializer("bbox")
    def _bbox(self, bbox):  # a tenth of a pixel is plenty, and keeps files small
        return _round(bbox, 1)

    @field_serializer("foot")
    def _foot(self, foot):
        return None if foot is None else _round(foot, 1)

    @field_serializer("conf")
    def _conf(self, conf):
        return round(float(conf), 3)


class Frame(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["frame"] = "frame"
    frame: int
    pts: int
    #: 3x3 image -> pitch for moving cameras; absent for static ones.
    homography: tuple[float, ...] | None = Field(default=None, min_length=9, max_length=9)
    homography_quality: float | None = None
    calibration_id: str | None = None
    detections: list[Detection] = []


Record = Annotated[Header | Calibration | Frame, Field(discriminator="type")]
_RECORD = TypeAdapter(Record)


def dump_record(record: Header | Calibration | Frame) -> str:
    return record.model_dump_json(exclude_none=True)


def parse_record(line: str | bytes) -> Header | Calibration | Frame:
    return _RECORD.validate_json(line)


def analysis_path(video: str | os.PathLike[str], view: str = DEFAULT_VIEW) -> Path:
    video = Path(video)
    middle = "" if view == DEFAULT_VIEW else f".{view}"
    return video.with_name(f"{video.name}{middle}{SUFFIX}")


class AnalysisError(ValueError):
    pass


def _read_lines(path: Path) -> tuple[list[bytes], int]:
    """Complete lines and the byte size they span (a torn last line is left out)."""
    raw = path.read_bytes()
    end = raw.rfind(b"\n") + 1
    return raw[:end].splitlines(), end


def iter_records(path: str | os.PathLike[str]) -> Iterator[Header | Calibration | Frame]:
    """All complete records of a file, in order; the header first."""
    lines, _ = _read_lines(Path(path))
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = parse_record(line)
        except (ValidationError, json.JSONDecodeError) as exc:
            raise AnalysisError(f"{path}:{number}: {exc}") from exc
        if (number == 1) != isinstance(record, Header):
            raise AnalysisError(f"{path}:{number}: the header must be the first line, once")
        yield record


class Analysis:
    """An analysis file in memory: header, calibrations and frames by frame number."""

    def __init__(self, header: Header) -> None:
        self.header = header
        self.calibrations: list[Calibration] = []
        self.frames: dict[int, Frame] = {}

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Analysis:
        records = iter_records(path)
        header = next(records, None)
        if not isinstance(header, Header):
            raise AnalysisError(f"{path}: empty")
        if header.schema_version > SCHEMA_VERSION:
            raise AnalysisError(f"{path}: schema version {header.schema_version} is too new")
        result = cls(header)
        for record in records:
            if isinstance(record, Frame):
                result.frames[record.frame] = record
            elif isinstance(record, Calibration):
                result.calibrations.append(record)
        return result


class AnalysisWriter:
    """Appends records to an analysis file, one flushed line each."""

    def __init__(self, path: Path, header: Header, last_frame: int | None) -> None:
        self.path = path
        self.header = header
        #: The last frame written (None: none yet): a resumed run continues after it.
        self.last_frame = last_frame
        self._file = path.open("ab")

    @classmethod
    def open(cls, path: str | os.PathLike[str], header: Header, *, resume: bool = True):
        """Create ``path`` with ``header``, or resume it if it holds the same run.

        Raises ``AnalysisError`` if the file exists and holds another run (or ``resume``
        is false): an analysis is never overwritten silently.
        """
        path = Path(path)
        if path.exists() and path.stat().st_size > 0:
            lines, size = _read_lines(path)
            existing = parse_record(lines[0]) if lines else None
            if not isinstance(existing, Header) or not existing.same_run(header):
                raise AnalysisError(f"{path} holds another analysis; remove it or pick another")
            if not resume:
                raise AnalysisError(f"{path} exists")
            last = None
            for line in reversed(lines[1:]):
                if line.startswith(b'{"type":"frame"'):
                    last = parse_record(line).frame  # type: ignore[union-attr]
                    break
            with path.open("r+b") as f:
                f.truncate(size)  # a torn last line from an interrupted run
            return cls(path, existing, last)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            f.write(dump_record(header).encode() + b"\n")
        return cls(path, header, None)

    def write(self, record: Calibration | Frame) -> None:
        self._file.write(dump_record(record).encode() + b"\n")
        self._file.flush()
        if isinstance(record, Frame):
            self.last_frame = record.frame

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> AnalysisWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def read_header(path: str | os.PathLike[str]) -> Header | None:
    """The header of an analysis file, or None if it is not one."""
    try:
        with Path(path).open("rb") as f:
            record = parse_record(f.readline())
    except (OSError, ValidationError, json.JSONDecodeError):
        return None
    return record if isinstance(record, Header) else None


def fallback_dir() -> Path:
    """Where analyses of videos in read-only folders go (the user data directory)."""
    from openpitch.core.datadir import data_dir

    return data_dir() / "analyses"


def _fallback_stem(content_hash: str) -> str:
    scheme, _, digest = content_hash.partition(":")
    return f"{scheme}-{digest}"


def default_analysis_path(
    video: str | os.PathLike[str], content_hash: str, view: str = DEFAULT_VIEW
) -> Path:
    """``analysis_path`` next to the video if its folder is writable, else in the user
    data directory by fingerprint (like annotations, docs/decisions/0011)."""
    beside = analysis_path(video, view)
    if beside.exists() or os.access(beside.parent, os.W_OK):
        return beside
    middle = "" if view == DEFAULT_VIEW else f".{view}"
    return fallback_dir() / f"{_fallback_stem(content_hash)}{middle}{SUFFIX}"


def find_analyses(video: str | os.PathLike[str], content_hash: str) -> list[Path]:
    """Analysis files of ``video``, by fingerprint: next to it
    (``<video file name>*.analysis.jsonl``, in name order), then in the user data
    directory."""
    video = Path(video)
    candidates = sorted(video.parent.glob(f"{glob_escape(video.name)}*{SUFFIX}"))
    stem = glob_escape(_fallback_stem(content_hash))
    candidates += sorted(fallback_dir().glob(f"{stem}*{SUFFIX}"))
    found = []
    for path in candidates:
        header = read_header(path)
        if header is not None and header.video.content_hash == content_hash:
            found.append(path)
    return found


def glob_escape(name: str) -> str:
    """``name`` with glob metacharacters escaped (file names may contain ``[``)."""
    import glob

    return glob.escape(name)


def video_candidates(path: str | os.PathLike[str], header: Header) -> list[Path]:
    """Where the video of the analysis file ``path`` probably is: next to it, by the name
    in the header or by the analysis file's name (``<video file name>[.<view or
    stage>].analysis.jsonl``). The video is identified by fingerprint, never by name, so
    a wrong guess only means its user files are not found next to it."""
    path = Path(path)
    names = [header.video.path_hint] if header.video.path_hint else []
    if path.name.endswith(SUFFIX):
        stem = path.name[: -len(SUFFIX)]
        names += [stem, stem.rsplit(".", 1)[0]]
    seen: list[Path] = []
    for name in names:
        candidate = path.parent / name
        if candidate not in seen:
            seen.append(candidate)
    return seen
