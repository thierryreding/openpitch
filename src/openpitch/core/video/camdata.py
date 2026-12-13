# SPDX-License-Identifier: GPL-3.0-or-later
"""The camera data of a joined recording, kept next to it (docs/decisions/0036).

A DJI recording has data tracks besides video and audio: ``CAM meta`` (per frame:
exposure, white balance, the camera clock) and ``CAM dbgi`` (the camera's debug data).
No container FFmpeg writes keeps them as they are, so ``openpitch join`` writes them to
a sidecar, ``<video file name>.camdata``: a ZIP with

- ``manifest.json``: the video it belongs to (fingerprint), per track its handler name,
  codec tag and time base, and per part of the recording its file name, fingerprint,
  container tags and how many packets of each track were read and written;
- per track ``tracks/<n>.bin`` (the packets, one after another) and ``tracks/<n>.npy``
  (an int64 array of rows ``pts, duration, size``, pts on the joined timeline).

The sidecar is part of the archive, not shared. A join always writes one, also for a
recording without data tracks: its part counts are what ``join --remove-parts`` checks.
"""

from __future__ import annotations

import io
import os
import shutil
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
from pydantic import BaseModel

SUFFIX = ".camdata"
KIND = "camdata"
VERSION = 1
MANIFEST = "manifest.json"


class CamDataError(ValueError):
    pass


class Track(BaseModel):
    #: The track's handler name, e.g. ``CAM meta``.
    name: str
    codec_tag: str | None = None
    time_base: str
    packets: int
    data: str
    index: str


class Part(BaseModel):
    file_name: str
    content_hash: str
    #: The part's container tags, as the camera wrote them.
    metadata: dict[str, str] = {}
    #: Packets per track (``video``, ``audio`` and the data tracks by name): read from
    #: the part, and written to the joined file or the sidecar.
    read: dict[str, int] = {}
    written: dict[str, int] = {}


class Manifest(BaseModel):
    kind: str = KIND
    version: int = VERSION
    content_hash: str
    path_hint: str
    tracks: list[Track] = []
    parts: list[Part] = []


def camdata_path(video: str | os.PathLike[str]) -> Path:
    """``<video file name>.camdata`` next to the video."""
    video = Path(video)
    return video.with_name(video.name + SUFFIX)


# -- writing ----------------------------------------------------------------------------


@dataclass
class _Open:
    track: int
    codec_tag: str | None
    time_base: Fraction
    file: io.BufferedWriter
    rows: list[tuple[int, int, int]] = field(default_factory=list)


class CamDataWriter:
    """Collects the data packets of a join (in temporary files next to ``target``) and
    writes the sidecar at the end; ``discard`` removes what was collected."""

    def __init__(self, target: Path) -> None:
        self.target = target
        self.tmp = target.with_name(f".{target.name}.partial.d")
        self.tmp.mkdir(parents=True, exist_ok=True)
        self.tracks: dict[str, _Open] = {}
        self.parts: list[Part] = []

    def time_base(self, name: str) -> Fraction | None:
        t = self.tracks.get(name)
        return None if t is None else t.time_base

    def add(
        self,
        name: str,
        codec_tag: str | None,
        time_base: Fraction,
        pts: int,
        duration: int,
        payload: bytes,
    ) -> None:
        t = self.tracks.get(name)
        if t is None:
            n = len(self.tracks)
            t = _Open(n, codec_tag, time_base, (self.tmp / f"{n}.bin").open("wb"))
            self.tracks[name] = t
        t.file.write(payload)
        t.rows.append((pts, duration, len(payload)))

    def part(self, part: Part) -> None:
        self.parts.append(part)

    def finish(self, content_hash: str, path_hint: str) -> Path:
        """Write the sidecar (through a temporary name) and remove the collected files."""
        out = self.target
        partial = out.with_name(f".{out.name}.partial")
        manifest = Manifest(content_hash=content_hash, path_hint=path_hint, parts=self.parts)
        try:
            with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
                for name, t in self.tracks.items():
                    t.file.close()
                    data, index = f"tracks/{t.track}.bin", f"tracks/{t.track}.npy"
                    z.write(self.tmp / f"{t.track}.bin", data)
                    buf = io.BytesIO()
                    np.save(buf, np.asarray(t.rows, dtype=np.int64).reshape(-1, 3))
                    z.writestr(index, buf.getvalue())
                    tb = t.time_base
                    manifest.tracks.append(
                        Track(
                            name=name,
                            codec_tag=t.codec_tag,
                            time_base=f"{tb.numerator}/{tb.denominator}",
                            packets=len(t.rows),
                            data=data,
                            index=index,
                        )
                    )
                z.writestr(MANIFEST, manifest.model_dump_json(indent=1))
            os.replace(partial, out)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        finally:
            self.discard()
        return out

    def discard(self) -> None:
        for t in self.tracks.values():
            t.file.close()
        shutil.rmtree(self.tmp, ignore_errors=True)


# -- reading ----------------------------------------------------------------------------


class CamData:
    """A sidecar, open for reading (use as a context manager)."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        try:
            self._zip = zipfile.ZipFile(self.path)
            self.manifest = Manifest.model_validate_json(self._zip.read(MANIFEST))
        except (OSError, KeyError, ValueError, zipfile.BadZipFile) as e:
            raise CamDataError(f"{self.path.name}: not a camera data file ({e})") from e
        if self.manifest.kind != KIND or self.manifest.version > VERSION:
            raise CamDataError(f"{self.path.name}: not a camera data file this OpenPitch reads")

    def __enter__(self) -> CamData:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._zip.close()

    def track(self, name: str) -> Track | None:
        return next((t for t in self.manifest.tracks if t.name == name), None)

    def index(self, name: str) -> np.ndarray:
        """Rows ``pts, duration, size`` of a track (empty if there is none)."""
        t = self.track(name)
        if t is None:
            return np.zeros((0, 3), dtype=np.int64)
        return np.load(io.BytesIO(self._zip.read(t.index)))

    def packets(self, name: str) -> Iterator[tuple[int, bytes]]:
        """``(pts, payload)`` of every packet of a track, in order."""
        t = self.track(name)
        if t is None:
            return
        rows = self.index(name)
        with self._zip.open(t.data) as f:
            for pts, _, size in rows:
                yield int(pts), f.read(int(size))


def open_camdata(video: str | os.PathLike[str], content_hash: str | None = None) -> CamData | None:
    """The sidecar next to ``video``, if there is one (and it names ``content_hash``,
    when given)."""
    path = camdata_path(video)
    if not path.is_file():
        return None
    data = CamData(path)
    if content_hash is not None and data.manifest.content_hash != content_hash:
        data.close()
        return None
    return data
