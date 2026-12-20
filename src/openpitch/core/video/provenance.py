# SPDX-License-Identifier: GPL-3.0-or-later
"""Provenance of derived video files (docs/decisions/0010).

Files written by ``clip``, ``recode``, ``stitch`` and ``join`` carry their lineage in a
container metadata tag, so annotations made on a recode can be mapped back to the
original footage. The tag value is JSON::

    {"v": 1, "steps": [step, ...]}

Steps are ordered from the original footage to this file: the last step made this file,
from the file it names in ``source``. A step maps a time in the file it made to its
source: ``source_pts = seconds / source.time_base + pts_offset``, where ``seconds`` is
the made file's pts times its time base. Image coordinates scale from the made file's
size to ``source.width`` x ``source.height``.

A ``recode`` step may have cropped its source before scaling (docs/decisions/0028):
``crop`` is ``[x, y, w, h]`` in the source's pixels, and a pixel of the made file maps
back as ``source = (x, y) + pixel * (w, h) / made size``. ``pixel_map`` composes this
over several steps.

Readers ignore fields they do not know, so steps can gain fields without a new version
(a reader that does not know ``crop`` maps a cropped file by a scale, which is wrong).

A ``stitch`` step (docs/decisions/0012) made a panorama from two cameras. Its ``source``
is the first (left) camera, whose timeline the panorama follows, so time maps back as
for the other steps. ``inputs`` lists both cameras with the sync (``offset``/``drift``,
see ``openpitch.core.stitch.sync``), and ``geometry`` holds the rig geometry and the
panorama layout: image coordinates map back through it, not by a scale.

A ``join`` step (docs/decisions/0015) made one file of a recording the camera split
into several. Its ``source`` is the first part, so times in the first part map back as
for the other steps. ``inputs`` lists every part in order with ``start``, where its
first frame is on the joined timeline (pts in the joined file's video time base, which
is the first part's ``source.time_base``), and ``part_start``, that frame's pts in the
part. ``ProvenanceStep.part_at`` maps a joined time to the part and its pts.

A ``view`` step (docs/decisions/0016) rendered a clip of a panorama through a virtual
camera. Time maps back as for a ``clip`` step (``pts_offset`` is the pts of its first
frame). Image coordinates map back through ``view``: the picture size and the camera
path, evaluated at the source pts, then the panorama layout of the ``stitch`` step
before it. Since a view is no longer a panorama, ``find_layout`` stops at this step.

An ``embed`` step (docs/decisions/0029) copied its source by stream copy to put a data
pack inside it: the same pictures and timestamps (``pts_offset`` 0, no scale), a new
file with its own fingerprint. Data made on the file maps back to the plain video as
through a ``clip`` step that kept everything.
"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from openpitch import __version__

#: Container metadata key (an MP4 ``mdta`` key, a Matroska tag). Read case-insensitively.
METADATA_KEY = "org.openpitch.provenance"
VERSION = 1


class SourceRef(BaseModel):
    """The file a step started from."""

    model_config = ConfigDict(frozen=True)

    #: Content fingerprint (docs/decisions/0008).
    content_hash: str
    #: File name when the step ran (a hint for finding it, not an identity).
    file_name: str
    width: int
    height: int
    #: Time base of its video stream, e.g. "1/1000000".
    time_base: str


class StepInput(BaseModel):
    """One input of a step with several: a camera of a ``stitch`` and how its time
    relates to the first one's, or a part of a ``join`` and where it starts."""

    model_config = ConfigDict(frozen=True)

    source: SourceRef
    #: ``stitch``: its stream time is ``t * (1 - drift_ppm * 1e-6) - offset`` at the
    #: first camera's stream time ``t`` (0 and 0 for the first camera itself).
    offset: float = 0.0
    drift_ppm: float = 0.0
    #: ``join``: pts on the joined timeline (the joined file's video time base) where
    #: this part's first frame is, and that frame's pts in the part.
    start: int | None = None
    part_start: int = 0
    #: ``stitch``: the fingerprints of the pieces the camera's file was joined from
    #: (docs/decisions/0036), so a stitch of the same pieces joined again is recognised
    #: as the same recording. None: not a joined file, or a stitch from before this.
    parts: list[str] | None = None


#: The name the ``stitch`` code uses.
StitchInput = StepInput


class ProvenanceStep(BaseModel):
    model_config = ConfigDict(frozen=True)

    op: Literal["clip", "recode", "stitch", "join", "view", "embed"]
    source: SourceRef
    #: Added to a time converted to source pts (see the module docstring).
    pts_offset: int
    created_at: str
    tool: str
    #: ``stitch``: every camera (the first is ``source``) and the geometry
    #: (``openpitch.core.stitch``: rig geometry, panorama spec and layout). ``join``:
    #: every part in order (the first is ``source``), with where it starts.
    inputs: list[StepInput] | None = None
    geometry: dict | None = None
    #: ``view``: the virtual camera the file was rendered through from a panorama
    #: (docs/decisions/0016): ``width``, ``height``, ``projection`` and ``camera_path``
    #: (keyframes in pts of the source, as in the annotations).
    view: dict | None = None
    #: ``recode``: the rectangle ``[x, y, w, h]`` of the source (its pixels) that was
    #: kept, before scaling (docs/decisions/0028). None: the whole picture.
    crop: tuple[int, int, int, int] | None = None

    @property
    def kept(self) -> tuple[int, int, int, int]:
        """The rectangle of the source this step's file shows."""
        return self.crop or (0, 0, self.source.width, self.source.height)

    def source_pts(self, seconds: Fraction | float) -> int:
        """pts in the source of a time (seconds on the made file's timeline)."""
        return round(Fraction(seconds) / Fraction(self.source.time_base)) + self.pts_offset

    def part_at(self, seconds: Fraction | float) -> tuple[int, int]:
        """``join`` only: (index into ``inputs``, pts in that part) of a time in the
        joined file (seconds, its pts times its time base). Times before the first part
        map to it, times after the last part's start to the last part."""
        if self.op != "join" or not self.inputs:
            raise ValueError(f"part_at needs a join step, this is {self.op!r}")
        tb = Fraction(self.source.time_base)
        pts = round(Fraction(seconds) / tb)
        k = 0
        for i, part in enumerate(self.inputs):
            if part.start is not None and part.start <= pts:
                k = i
        part = self.inputs[k]
        offset = pts - (part.start or 0)
        return k, round(offset * tb / Fraction(part.source.time_base)) + part.part_start


@dataclass(frozen=True)
class PixelMap:
    """How a file's pixels relate to an earlier file's in its lineage: file pixel =
    (source pixel - ``origin``) * ``scale``."""

    source_size: tuple[int, int]
    origin: tuple[float, float] = (0.0, 0.0)
    scale: tuple[float, float] = (1.0, 1.0)

    @property
    def cropped(self) -> bool:
        """Whether the file shows less than the source's whole picture."""
        return self.origin != (0.0, 0.0) or abs(self.scale[0] / self.scale[1] - 1) > 1e-3


def pixel_map(steps: list[ProvenanceStep], size: tuple[int, int], first: int = 0) -> PixelMap:
    """Pixels of the file ``steps`` made (``size`` its picture) against the source of
    ``steps[first]``, through the crops and scales of the steps from there. Only
    meaningful for steps that map pixels by a crop and a scale (``clip``, ``recode``)."""
    ox = oy = 0.0
    sx = sy = 1.0
    for i in range(first, len(steps)):
        made = (
            (steps[i + 1].source.width, steps[i + 1].source.height) if i + 1 < len(steps) else size
        )
        x, y, w, h = steps[i].kept
        # (p - O) * S is this step's source pixel; minus its crop, times its scale.
        ox += x / sx
        oy += y / sy
        sx *= made[0] / w
        sy *= made[1] / h
    source = steps[first].source if steps else None
    return PixelMap(
        source_size=(source.width, source.height) if source else size,
        origin=(ox, oy),
        scale=(sx, sy),
    )


def read_provenance(metadata: dict[str, str]) -> list[ProvenanceStep]:
    """Lineage from container metadata. Missing, unreadable or newer tags give ``[]``:
    a bad tag must never stop an export, it only loses the link."""
    # Matroska stores tag names upper-case.
    raw = next((v for k, v in metadata.items() if k.lower() == METADATA_KEY), None)
    if not raw:
        return []
    try:
        value = json.loads(raw)
        if not isinstance(value, dict) or value.get("v") != VERSION:
            return []
        return [ProvenanceStep.model_validate(s) for s in value.get("steps", [])]
    except (ValueError, TypeError, ValidationError):
        return []


def make_step(
    op: Literal["clip", "recode", "stitch", "join", "view", "embed"],
    src: Path,
    content_hash: str,
    width: int,
    height: int,
    time_base: Fraction,
    pts_offset: int,
    crop: tuple[int, int, int, int] | None = None,
) -> ProvenanceStep:
    return ProvenanceStep(
        op=op,
        source=SourceRef(
            content_hash=content_hash,
            file_name=src.name,
            width=width,
            height=height,
            time_base=f"{time_base.numerator}/{time_base.denominator}",
        ),
        pts_offset=pts_offset,
        created_at=_dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        tool=f"openpitch {__version__}",
        crop=crop,
    )


def provenance_value(steps: list[ProvenanceStep]) -> str:
    """The tag value for ``steps``."""
    dumped = [s.model_dump(exclude_none=True) for s in steps]
    return json.dumps({"v": VERSION, "steps": dumped}, separators=(",", ":"))


def add_step(in_metadata: dict[str, str], out_metadata, step: ProvenanceStep) -> None:
    """Write the source's lineage plus ``step`` to the output container's metadata."""
    out_metadata[METADATA_KEY] = provenance_value([*read_provenance(in_metadata), step])
