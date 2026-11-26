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

Readers ignore fields they do not know, so steps can gain fields (e.g. a crop) without a
new version.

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
"""

from __future__ import annotations

import datetime as _dt
import json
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


#: The name the ``stitch`` code uses.
StitchInput = StepInput


class ProvenanceStep(BaseModel):
    model_config = ConfigDict(frozen=True)

    op: Literal["clip", "recode", "stitch", "join", "view"]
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
    op: Literal["clip", "recode", "stitch", "join", "view"],
    src: Path,
    content_hash: str,
    width: int,
    height: int,
    time_base: Fraction,
    pts_offset: int,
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
    )


def provenance_value(steps: list[ProvenanceStep]) -> str:
    """The tag value for ``steps``."""
    dumped = [s.model_dump(exclude_none=True) for s in steps]
    return json.dumps({"v": VERSION, "steps": dumped}, separators=(",", ":"))


def add_step(in_metadata: dict[str, str], out_metadata, step: ProvenanceStep) -> None:
    """Write the source's lineage plus ``step`` to the output container's metadata."""
    out_metadata[METADATA_KEY] = provenance_value([*read_provenance(in_metadata), step])
