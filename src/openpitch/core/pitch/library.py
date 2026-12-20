# SPDX-License-Identifier: GPL-3.0-or-later
"""The pitch library: the user's pitches by name (docs/decisions/0021).

The same pitch is filmed again and again, so its size is kept once, under a name the
user picks, and used for every video calibrated there (``openpitch pitch calibrate
--pitch NAME``, Studio's calibration panel). The library is one JSONL file per user,
``pitches.jsonl`` in the user data directory (``openpitch.core.datadir``; set
``OPENPITCH_PITCHES`` to use another file). It names places, so it never goes into the
repository or next to the footage.

Append-only like every OpenPitch file: a header, then ``pitch`` records (a name and its
size; a later record of the same name replaces the earlier one) and ``pitch_removed``
records. Names match ignoring case.

A pitch measured on a map keeps a copy of the map picture and the clicks, so it can be
measured again (opened with its points, corrected, saved under the same name). The copy
lives in ``maps/`` next to the library file, named after its content
(``store_map_picture``), so moving or deleting the original breaks nothing. Like the
library, it stays on the user's computer.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from openpitch.core.datadir import data_dir
from openpitch.core.pitch.model import PitchDims

SCHEMA_VERSION = 0
FILE_NAME = "pitches.jsonl"


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


def library_path() -> Path:
    if override := os.environ.get("OPENPITCH_PITCHES"):
        return Path(override)
    return data_dir() / FILE_NAME


class Header(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["header"] = "header"
    kind: Literal["pitches"] = "pitches"
    schema_version: int = SCHEMA_VERSION
    created_at: str = Field(default_factory=_now)


class MapMeasurement(BaseModel):
    """How a size was measured on a map (``openpitch.core.pitch.measure``)."""

    model_config = ConfigDict(frozen=True)

    meters_per_pixel: float
    length_error: float
    width_error: float
    #: Worst corner angle off square (degrees).
    worst_angle: float
    #: Markings fitted to the painted lines on the map (``PitchDims`` fields); the others
    #: are the standard ones (or scaled for a small pitch).
    markings: tuple[str, ...] = ()
    #: The map picture and the clicks in its pixels: the scale bar's two ends, then the
    #: four corners; with the scale bar's length. To measure again. ``picture`` is the
    #: stored copy, relative to the library's folder (``maps/...``), or an absolute
    #: path; ``picture_name`` the original file's name, for display.
    picture: str | None = None
    picture_name: str | None = None
    points: tuple[tuple[float, float], ...] = ()
    bar_meters: float | None = None


class PitchEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["pitch"] = "pitch"
    name: str = Field(min_length=1)
    dims: PitchDims
    #: ``map``: measured on a map picture; ``given``: typed in (a tape, the club's word).
    source: Literal["map", "given"] = "given"
    measurement: MapMeasurement | None = None
    note: str | None = None
    saved_at: str = Field(default_factory=_now)


def map_entry(
    name: str,
    measurement,
    dims: PitchDims,
    note: str | None = None,
    markings: tuple[str, ...] = (),
    *,
    picture: str | os.PathLike[str] | None = None,
    picture_name: str | None = None,
    points: tuple[tuple[float, float], ...] = (),
    bar_meters: float | None = None,
) -> PitchEntry:
    """A library entry for a pitch measured on a map (a ``PitchMeasurement``), with the
    names of the markings fitted on the map, and the picture and clicks to measure it
    again."""
    return PitchEntry(
        name=name,
        dims=dims,
        source="map",
        measurement=MapMeasurement(
            meters_per_pixel=measurement.meters_per_pixel,
            length_error=measurement.length_error,
            width_error=measurement.width_error,
            worst_angle=measurement.worst_angle,
            markings=tuple(markings),
            picture=_picture_field(picture),
            picture_name=picture_name or (Path(picture).name if picture is not None else None),
            points=tuple((float(x), float(y)) for x, y in points),
            bar_meters=bar_meters,
        ),
        note=note,
    )


MAPS_DIR = "maps"


def maps_dir(path: str | os.PathLike[str] | None = None) -> Path:
    """Where map pictures are kept: ``maps/`` next to the library file."""
    return (Path(path) if path is not None else library_path()).parent / MAPS_DIR


def store_map_picture(
    picture: str | os.PathLike[str], path: str | os.PathLike[str] | None = None
) -> Path:
    """Copy a map picture into the library's ``maps/`` folder, named after its content
    (the same picture is kept once), and return the copy. A picture already there is
    returned as it is."""
    source = Path(picture)
    target_dir = maps_dir(path)
    if source.resolve().parent == target_dir.resolve():
        return source
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    target = target_dir / f"{digest}{source.suffix.lower()}"
    if not target.exists():
        target_dir.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f".{target.name}.partial")
        shutil.copyfile(source, partial)
        os.replace(partial, target)
    return target


def _picture_field(picture: str | os.PathLike[str] | None) -> str | None:
    """A picture in the library's ``maps/`` folder as a path relative to the library's
    folder (so the library and its maps can move together); others absolute."""
    if picture is None:
        return None
    p = Path(picture).resolve()
    base = library_path().parent.resolve()
    try:
        return p.relative_to(base).as_posix()
    except ValueError:
        return str(p)


def map_picture(entry: PitchEntry, path: str | os.PathLike[str] | None = None) -> Path | None:
    """The map picture of ``entry`` on this computer, or None (none saved, or gone)."""
    m = entry.measurement
    if m is None or not m.picture:
        return None
    p = Path(m.picture)
    if not p.is_absolute():
        p = (Path(path) if path is not None else library_path()).parent / p
    return p if p.is_file() else None


class PitchRemoved(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: Literal["pitch_removed"] = "pitch_removed"
    name: str
    saved_at: str = Field(default_factory=_now)


Record = Annotated[Header | PitchEntry | PitchRemoved, Field(discriminator="type")]
_RECORD: TypeAdapter[Header | PitchEntry | PitchRemoved] = TypeAdapter(Record)


class LibraryError(ValueError):
    """The library file cannot be read, or a name is not in it."""


def dump_record(record: Header | PitchEntry | PitchRemoved) -> str:
    return record.model_dump_json(exclude_none=True)


def parse_record(line: str | bytes) -> Header | PitchEntry | PitchRemoved:
    return _RECORD.validate_json(line)


def _key(name: str) -> str:
    return name.strip().casefold()


def load_library(path: str | os.PathLike[str] | None = None) -> dict[str, PitchEntry]:
    """The pitches in the library by name (as last saved), sorted by name; empty if
    the file does not exist."""
    path = Path(path) if path is not None else library_path()
    found: dict[str, PitchEntry] = {}
    try:
        lines = path.read_bytes().splitlines()
    except FileNotFoundError:
        return {}
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = parse_record(line)
        except (ValidationError, json.JSONDecodeError) as e:
            if number == len(lines):
                break  # a line cut short by a crash
            raise LibraryError(f"{path}:{number}: {e}") from e
        if isinstance(record, PitchEntry):
            found[_key(record.name)] = record
        elif isinstance(record, PitchRemoved):
            found.pop(_key(record.name), None)
    return {e.name: e for e in sorted(found.values(), key=lambda e: _key(e.name))}


def find_pitch(name: str, path: str | os.PathLike[str] | None = None) -> PitchEntry:
    entries = {_key(n): e for n, e in load_library(path).items()}
    try:
        return entries[_key(name)]
    except KeyError:
        known = ", ".join(e.name for e in entries.values()) or "none yet"
        raise LibraryError(f"no pitch {name!r} in the library (known: {known})") from None


def _append(record: PitchEntry | PitchRemoved, path: str | os.PathLike[str] | None) -> Path:
    path = Path(path) if path is not None else library_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write(dump_record(Header()) + "\n")
        f.write(dump_record(record) + "\n")
    return path


def save_pitch(entry: PitchEntry, path: str | os.PathLike[str] | None = None) -> Path:
    """Add a pitch, or replace the one of the same name."""
    if not entry.name.strip():
        raise LibraryError("a pitch needs a name")
    return _append(entry.model_copy(update={"name": entry.name.strip()}), path)


def remove_pitch(name: str, path: str | os.PathLike[str] | None = None) -> Path:
    entry = find_pitch(name, path)
    return _append(PitchRemoved(name=entry.name), path)


def update_pitch(
    old_name: str, entry: PitchEntry, path: str | os.PathLike[str] | None = None
) -> Path:
    """Replace the pitch ``old_name`` with ``entry``, which may have another name (a
    rename: the old name is removed). Refuses a name that another pitch has."""
    old = find_pitch(old_name, path)
    new_name = entry.name.strip()
    if not new_name:
        raise LibraryError("a pitch needs a name")
    renamed = _key(new_name) != _key(old.name)
    if renamed and _key(new_name) in {_key(n) for n in load_library(path)}:
        raise LibraryError(f"there is already a pitch {new_name!r}")
    saved = save_pitch(entry.model_copy(update={"saved_at": _now()}), path)
    if renamed:
        _append(PitchRemoved(name=old.name), path)
    return saved


def edited(entry: PitchEntry, dims: PitchDims, name: str | None = None, note=...) -> PitchEntry:
    """``entry`` with new sizes (and name, note): a pitch measured on a map whose length
    or width is typed over becomes a given size; its map measurement stays, so it can
    still be measured again."""
    update: dict = {"dims": dims}
    if name is not None:
        update["name"] = name.strip()
    if note is not ...:
        update["note"] = note or None
    if entry.source == "map" and (
        abs(dims.length - entry.dims.length) > 0.05 or abs(dims.width - entry.dims.width) > 0.05
    ):
        update["source"] = "given"
    return entry.model_copy(update=update)
