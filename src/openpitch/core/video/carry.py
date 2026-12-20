# SPDX-License-Identifier: GPL-3.0-or-later
"""Carry a recording's data onto a file exported from it (docs/decisions/0026).

A file made by ``clip`` or ``recode`` records its lineage (docs/decisions/0010): the
file it was made from, the offset of its first frame and that file's picture size.
Through it, everything of the recording that lies inside the exported range is copied
to the new file, as files of the new file:

- the annotations: the views (pitch area, calibration, field, teams named as in the
  playing time of the range), the events inside the range and the team marks;
- the analyses (detections, tracks), the colour samples, the labels and the camera
  motion, frame by frame.

Times move to the new file's timeline and its frames (matched by pts, half a frame's
tolerance), pixels move and scale to its picture (a recode may have cropped, 0028:
boxes outside the picture are dropped, boxes and the pitch area cut by its edge are
clipped to it). Copies are not links: the new files stand
alone. Analyses, colour samples and motion record where they were cut from
(``derived_from``); their run parameters stay the recording's, with times, pixels and
file names moved to the new file.

Only lineage of ``clip`` and ``recode`` steps is followed: a ``stitch``, ``join`` or
``view`` step changes the picture or the timeline by more than an offset, a crop and a
scale.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from openpitch.core.video.index import FrameIndex, load_frame_index
from openpitch.core.video.provenance import ProvenanceStep, pixel_map

#: Called with the fraction done (0.0 .. 1.0). It may raise to cancel.
ProgressCallback = Callable[[float], None]

#: Steps whose time maps by an offset and whose pixels map by a crop and a scale (an
#: ``embed`` step by neither, docs/decisions/0029).
_SIMPLE = ("clip", "recode", "embed")

#: The start of a frame line, for skipping frames outside the range without parsing.
_FRAME_PTS = re.compile(rb'^\{"type":"frame","frame":-?\d+,"pts":(-?\d+)')


class CarryError(ValueError):
    pass


@dataclass(frozen=True)
class Mapping:
    """How times and pixels of a recording map onto a file exported from it."""

    #: The recording: its fingerprint, file name (a hint) and picture size.
    source_hash: str
    source_name: str
    source_size: tuple[int, int]
    #: The exported file and its frame index.
    target: Path
    index: FrameIndex
    target_size: tuple[int, int]
    #: Seconds on the recording's timeline = seconds on the file's + ``shift``.
    shift: Fraction
    #: File pixel = (recording pixel - origin) * scale.
    scale: tuple[float, float]
    origin: tuple[float, float] = (0.0, 0.0)
    #: Detections dropped by a crop: per recording analysis file, per frame pts that
    #: lost some, the new index of each detection (None: dropped). Colour samples refer
    #: to detections by index.
    reindexed: dict[str, dict[int, list[int | None]]] = field(default_factory=dict)

    @property
    def target_hash(self) -> str:
        return self.index.content_hash or ""

    # -- time -------------------------------------------------------------------------

    @property
    def start_s(self) -> Fraction:
        """The file's first frame on the recording's timeline (seconds)."""
        return self.index.time_base * self.index.pts_of(0) + self.shift

    @property
    def end_s(self) -> Fraction:
        """The file's end on the recording's timeline (seconds, exclusive)."""
        return self.index.time_base * self.index.end_pts + self.shift

    def source_range(self, time_base: Fraction) -> tuple[int, int]:
        """The range the file covers, ``[start, end)`` in recording pts of ``time_base``."""
        return round(self.start_s / time_base), round(self.end_s / time_base)

    def inside(self, pts: int, time_base: Fraction) -> bool:
        """Whether a recording time falls on a frame of the file."""
        return self.frame(pts, time_base) is not None

    def pts(self, pts: int, time_base: Fraction) -> int:
        """A recording time (pts in ``time_base``) on the file's timeline."""
        return round((pts * time_base - self.shift) / self.index.time_base)

    def frame(self, pts: int, time_base: Fraction) -> tuple[int, int] | None:
        """The file's frame shown at a recording time, and its pts; None outside the
        file or between frames."""
        seconds = pts * time_base
        if not self.start_s - self._half <= seconds < self.end_s:
            return None
        k = self.index.find_frame(self.pts(pts, time_base))
        if k is None or k >= len(self.index):
            return None
        return k, self.index.pts_of(k)

    @property
    def _half(self) -> Fraction:
        return Fraction(self.index.frame_interval, 2) * self.index.time_base

    def span(self, start: int, end: int, time_base: Fraction) -> tuple[int, int] | None:
        """A recording span ``[start, end)`` cut to the file, on its timeline; None when
        they do not overlap."""
        a, b = self.source_range(time_base)
        start, end = max(start, a), min(end, b)
        if end <= start:
            return None
        return self.pts(start, time_base), self.pts(end, time_base)

    # -- pixels -----------------------------------------------------------------------

    def xy(self, x: float, y: float) -> tuple[float, float]:
        return (x - self.origin[0]) * self.scale[0], (y - self.origin[1]) * self.scale[1]

    def box(self, box) -> tuple[float, float, float, float] | None:
        """A box on the file's picture, clipped to it; None when it is outside."""
        x1, y1 = self.xy(box[0], box[1])
        x2, y2 = self.xy(box[2], box[3])
        if not self.cropped:
            return x1, y1, x2, y2
        w, h = self.target_size
        x1, x2 = max(0.0, x1), min(float(w), x2)
        y1, y2 = max(0.0, y1), min(float(h), y2)
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    def polygon(self, points) -> list[tuple[float, float]]:
        """A polygon on the file's picture, clipped to it (empty when outside)."""
        moved = [self.xy(p[0], p[1]) for p in points]
        if not self.cropped:
            return moved
        return clip_polygon(moved, self.target_size)

    @property
    def cropped(self) -> bool:
        """Whether the file shows only part of the recording's picture."""
        return self.origin != (0.0, 0.0) or abs(self.scale[0] / self.scale[1] - 1) > 1e-3

    @property
    def matrix(self) -> np.ndarray:
        """Recording pixels to file pixels, as a 3x3 matrix."""
        sx, sy = self.scale
        ox, oy = self.origin
        return np.array([[sx, 0, -ox * sx], [0, sy, -oy * sy], [0, 0, 1]], dtype=float)

    def from_image(self, h) -> list[float]:
        """A row-major 3x3 from recording pixels (image to pitch) made to take file
        pixels."""
        m = np.asarray(h, dtype=float).reshape(3, 3) @ np.linalg.inv(self.matrix)
        return [float(v) for v in m.ravel()]

    def image_to_image(self, h) -> list[float]:
        """A row-major 3x3 between two recording pictures made to map file pixels."""
        s = self.matrix
        m = s @ np.asarray(h, dtype=float).reshape(3, 3) @ np.linalg.inv(s)
        m = m / m[2, 2] if m[2, 2] else m
        return [float(v) for v in m.ravel()]

    @property
    def mean_scale(self) -> float:
        return (self.scale[0] + self.scale[1]) / 2


def clip_polygon(
    points: list[tuple[float, float]], size: tuple[int, int]
) -> list[tuple[float, float]]:
    """``points`` clipped to the picture ``[0, w] x [0, h]`` (Sutherland-Hodgman)."""
    w, h = size
    edges = (
        (lambda p: p[0] >= 0, lambda a, b: _cut(a, b, 0, 0.0)),
        (lambda p: p[0] <= w, lambda a, b: _cut(a, b, 0, float(w))),
        (lambda p: p[1] >= 0, lambda a, b: _cut(a, b, 1, 0.0)),
        (lambda p: p[1] <= h, lambda a, b: _cut(a, b, 1, float(h))),
    )
    out = list(points)
    for inside, cut in edges:
        if not out:
            break
        src, out = out, []
        for i, p in enumerate(src):
            prev = src[i - 1]
            if inside(p):
                if not inside(prev):
                    out.append(cut(prev, p))
                out.append(p)
            elif inside(prev):
                out.append(cut(prev, p))
    return [(float(x), float(y)) for x, y in out]


def _cut(a, b, axis: int, value: float) -> tuple[float, float]:
    t = (value - a[axis]) / (b[axis] - a[axis])
    p = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
    return (value, p[1]) if axis == 0 else (p[0], value)


def mapping(
    target: str | os.PathLike[str],
    source_hash: str | None = None,
    *,
    index: FrameIndex | None = None,
) -> Mapping:
    """How a file maps onto the recording ``source_hash`` in its lineage (the file it
    was made from, when None). Raises ``CarryError`` when the file has no lineage, the
    recording is not in it, or a step between them is not a clip or recode."""
    from openpitch.core.video.probe import probe

    target = Path(target)
    info = probe(target)
    steps = info.provenance
    if not steps:
        raise CarryError(f"{target.name} records no lineage: it was not exported by OpenPitch")
    found = _chain(steps, source_hash)
    if found is None:
        raise CarryError(f"{target.name} was not made from that recording")
    shift = Fraction(0)
    for step in steps[found:]:
        if step.op not in _SIMPLE:
            raise CarryError(
                f"{target.name} was made through a {step.op} step, whose pictures"
                " or times do not map by a crop, a scale and an offset"
            )
        shift += step.pts_offset * Fraction(step.source.time_base)
    pixels = pixel_map(steps, (info.width, info.height), found)
    source = steps[found].source
    return Mapping(
        source_hash=source.content_hash,
        source_name=source.file_name,
        source_size=(source.width, source.height),
        target=target,
        index=index if index is not None else load_frame_index(target),
        target_size=(info.width, info.height),
        shift=shift,
        scale=pixels.scale,
        origin=pixels.origin,
    )


def _chain(steps: list[ProvenanceStep], source_hash: str | None) -> int | None:
    """Index of the step whose source is ``source_hash`` (the last step for None)."""
    if source_hash is None:
        return len(steps) - 1
    for i in range(len(steps) - 1, -1, -1):
        if steps[i].source.content_hash == source_hash:
            return i
    return None


def sources(target: str | os.PathLike[str]) -> list[tuple[str, str]]:
    """The files a file was made from, nearest first, as far as they map by a scale
    and an offset: (fingerprint, file name)."""
    from openpitch.core.video.probe import probe

    out = []
    for step in reversed(probe(Path(target)).provenance):
        if step.op not in _SIMPLE:
            break
        out.append((step.source.content_hash, step.source.file_name))
    return out


# -- results --------------------------------------------------------------------------


@dataclass
class Carried:
    """One file written for the exported file."""

    kind: str
    path: str
    source: str
    #: What it holds, e.g. "1200 frames" or "1 view, 4 events, 12 team marks".
    summary: str


@dataclass
class CarryResult:
    target: str
    source_hash: str
    files: list[Carried] = field(default_factory=list)
    #: What was not carried and why.
    notes: list[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.files


# -- the whole thing --------------------------------------------------------------------


def carry(
    target: str | os.PathLike[str],
    source_video: str | os.PathLike[str] | None = None,
    *,
    source_hash: str | None = None,
    force: bool = False,
    index: FrameIndex | None = None,
    progress: ProgressCallback | None = None,
) -> CarryResult:
    """Copy the data of the recording ``target`` was made from onto ``target``.

    ``source_video`` is the recording's file, or where it would be (its data is found
    next to it by name and in the user data directory by fingerprint); by default, the
    file name the lineage records, next to ``target``. ``source_hash`` picks the
    recording in a lineage of several steps (the nearest one by default). Files the
    target has already are kept, unless ``force``.
    """
    target = Path(target)
    m = mapping(target, source_hash, index=index)
    if source_video is None:
        source_video = target.parent / m.source_name
    source_video = Path(source_video)
    result = CarryResult(target=str(target), source_hash=m.source_hash)

    from openpitch.core.schema.analysis import find_analyses

    analyses = find_analyses(source_video, m.source_hash)
    sizes = [p.stat().st_size for p in analyses]
    total = max(1, sum(sizes))
    done = 0

    def report(fraction: float) -> None:
        if progress is not None:
            progress(min(1.0, fraction))

    report(0.0)
    carry_annotations(m, source_video, result, force=force)
    carry_labels(m, source_video, result, force=force)
    motion = carry_motion(m, source_video, result, force=force)
    # Detections before tracks: a tracks file names the detections it was made from.
    order = sorted(zip(analyses, sizes, strict=True), key=lambda a: _stage(a[0]) != "detect")
    names: dict[str, str] = {}
    written: list[tuple[Path, Path]] = []
    for path, size in order:

        def step(fraction: float, done=done, size=size) -> None:
            report((done + fraction * size) / total * 0.95)

        out = carry_analysis(
            m, path, result, names=names, motion=motion, force=force, progress=step
        )
        if out is not None:
            names[path.name] = out.name
            written.append((path, out))
        done += size
    carry_colors(m, written, result, force=force)
    report(1.0)
    return result


def _stage(path: Path) -> str | None:
    from openpitch.core.schema.analysis import read_header

    header = read_header(path)
    return None if header is None else header.params.get("stage")


def _out_path(target: Path, target_hash: str, suffix: str, fallback: Path) -> Path:
    """``<target file name><suffix>`` next to the target if its folder is writable,
    else ``<scheme>-<digest><suffix>`` in ``fallback`` (a data directory folder)."""
    beside = target.with_name(target.name + suffix)
    if beside.exists() or os.access(beside.parent, os.W_OK):
        return beside
    scheme, _, digest = target_hash.partition(":")
    return fallback / f"{scheme}-{digest}{suffix}"


def _suffix(path: Path, source_name: str, source_hash: str, kind_suffix: str) -> str:
    """What follows the video in a data file's name (``.tracks.analysis.jsonl``)."""
    scheme, _, digest = source_hash.partition(":")
    for stem in (source_name, f"{scheme}-{digest}"):
        if stem and path.name.startswith(stem):
            return path.name[len(stem) :]
    return kind_suffix


def _skip(path: Path, kind: str, result: CarryResult, force: bool) -> bool:
    if path.exists() and not force:
        result.notes.append(f"{kind}: {path.name} exists already, kept (--force replaces it)")
        return True
    return False


def _set_aside(path: Path, result: CarryResult) -> None:
    """Move a person's file (annotations, labels) out of the way before carrying anew:
    it cannot be made again, so it is renamed, never deleted."""
    if not path.exists():
        return
    import datetime as _dt

    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    aside = path.with_name(f"{path.name}.replaced-{stamp}")
    os.replace(path, aside)
    result.notes.append(f"{path.name} was there already; kept as {aside.name}")


def _write_lines(path: Path, lines: Iterator[str]) -> int:
    """Write ``lines`` to ``path`` through a temporary file; the number written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.partial")
    n = 0
    try:
        with tmp.open("w", encoding="utf-8") as f:
            for line in lines:
                f.write(line)
                f.write("\n")
                n += 1
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return n


def _analysis_video(m: Mapping):
    """The ``AnalysisVideo`` of the exported file."""
    from openpitch.core.schema.analysis import AnalysisVideo
    from openpitch.core.video.probe import probe

    info = probe(m.target)
    return AnalysisVideo(
        content_hash=m.target_hash,
        path_hint=m.target.name,
        width=info.width,
        height=info.height,
        time_base=str(m.index.time_base),
        frame_count=len(m.index),
        fps_nominal=float(info.fps_nominal) if info.fps_nominal else None,
        codec=info.codec,
        pix_fmt=info.pix_fmt,
        color_range=info.color_range,
        color_space=info.color_space,
    )


def _derived(m: Mapping, path: Path, time_base: Fraction):
    from openpitch.core.schema.analysis import DerivedFrom

    a, b = m.source_range(time_base)
    return DerivedFrom(
        content_hash=m.source_hash,
        path_hint=m.source_name,
        file=path.name,
        pts_start=a,
        pts_end=b,
        time_base=str(time_base),
    )


# -- annotations ------------------------------------------------------------------------


def carry_annotations(
    m: Mapping, source_video: Path, result: CarryResult, *, force: bool = False
) -> Path | None:
    """The views, the events inside the range and the team marks."""
    from openpitch.core.schema.annotations import (
        Annotations,
        AnnotationsError,
        VideoRef,
        find_annotations,
        locate,
        teams_in,
    )
    from openpitch.core.video.probe import probe

    found = find_annotations(m.source_hash, source_video)
    if found is None:
        return None
    try:
        source = Annotations.load(found)
    except (AnnotationsError, OSError) as e:
        result.notes.append(f"annotations: {found.name} unreadable ({e})")
        return None
    if source.header.video.content_hash != m.source_hash:
        return None
    target = locate(m.target, m.target_hash)
    if _skip(target, "annotations", result, force):
        return None
    _set_aside(target, result)
    tb = Fraction(source.header.video.time_base)
    a, b = m.source_range(tb)
    ref = VideoRef(
        content_hash=m.target_hash, path_hint=m.target.name, time_base=str(m.index.time_base)
    )
    out = Annotations.open(target, ref, derived_from=probe(m.target).provenance)
    views = events = marks = 0
    for view in source.views:
        out.put_view(_view(m, view, tb, teams_in(source, a, b, view.id)))
        views += 1
    for event in source.events:
        moved = _event(m, event, tb)
        if moved is not None:
            out.put(moved)
            events += 1
    for mark in source.marks:
        moved_mark = _mark(m, mark, tb)
        if moved_mark is not None:
            out.put_mark(moved_mark)
            marks += 1
    result.files.append(
        Carried(
            "annotations",
            str(target),
            str(found),
            f"{_n(views, 'view')}, {_n(events, 'event')}, {_n(marks, 'team mark')}",
        )
    )
    return target


def _n(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _view(m: Mapping, view, tb: Fraction, teams):
    update: dict[str, Any] = {"teams": teams}
    if view.area is not None:
        area = m.polygon(view.area)
        update["area"] = area if len(area) >= 3 else None
    if view.calibration is not None:
        update["calibration"] = _calibration(m, view.calibration, tb)
    if view.field is not None:
        update["field"] = view.field.model_copy(
            update={
                "points": [
                    p.model_copy(update={"image": m.xy(*p.image), "pts": _pts(m, p.pts, tb)})
                    for p in view.field.points
                ]
            }
        )
    return view.model_copy(update=update)


def _pts(m: Mapping, pts: int | None, tb: Fraction) -> int | None:
    """An informational pts (the frame a point was clicked on), or None outside."""
    if pts is None:
        return None
    frame = m.frame(pts, tb)
    return None if frame is None else frame[1]


def _calibration(m: Mapping, calibration, tb: Fraction):
    """The calibration on the file's pixels: the clicks moved, the lens scaled, the
    camera's place and angles the same."""
    from openpitch.core.pitch.lens import CylinderLens, map_lens

    lens = calibration.lens
    if isinstance(lens, CylinderLens):
        raise CarryError("a panorama's calibration does not carry")
    lens = map_lens(lens, m.origin, m.scale, m.target_size)
    points = [
        p.model_copy(update={"image": m.xy(*p.image), "pts": _pts(m, p.pts, tb)})
        for p in calibration.points
    ]
    fit = calibration.fit
    if fit is not None:
        s = m.mean_scale
        fit = fit.model_copy(
            update={
                "rms_px": None if fit.rms_px is None else fit.rms_px * s,
                "residuals": [
                    r.model_copy(
                        update={"image_px": None if r.image_px is None else r.image_px * s}
                    )
                    for r in fit.residuals
                ],
            }
        )
    return calibration.model_copy(update={"lens": lens, "points": points, "fit": fit})


def _event(m: Mapping, event, tb: Fraction):
    if event.is_span:
        span = m.span(event.pts_start, event.pts_end, tb)
        if span is None:
            return None
        update: dict[str, Any] = {"pts_start": span[0], "pts_end": span[1]}
        if event.camera_path is not None:
            update["camera_path"] = None  # a panorama's; never on a carried file
        return event.model_copy(update=update)
    frame = m.frame(event.pts, tb)
    if frame is None:
        return None
    return event.model_copy(update={"pts": frame[1]})


def _mark(m: Mapping, mark, tb: Fraction):
    frame = m.frame(mark.pts, tb)
    if frame is None:
        return None
    bbox = m.box(mark.bbox)
    if bbox is None:
        return None
    return mark.model_copy(update={"frame": frame[0], "pts": frame[1], "bbox": bbox})


# -- labels -----------------------------------------------------------------------------


def carry_labels(
    m: Mapping, source_video: Path, result: CarryResult, *, force: bool = False
) -> Path | None:
    """The labels and ``done`` frames inside the range."""
    from openpitch.core.schema.annotations import VideoRef
    from openpitch.core.schema.labels import (
        Header,
        Labels,
        LabelsError,
        dump_record,
        find_labels,
        locate,
    )

    found = find_labels(m.source_hash, source_video)
    if found is None:
        return None
    try:
        source = Labels.load(found)
    except (LabelsError, OSError) as e:
        result.notes.append(f"labels: {found.name} unreadable ({e})")
        return None
    if source.header.video.content_hash != m.source_hash:
        return None
    target = locate(m.target, m.target_hash)
    if _skip(target, "labels", result, force):
        return None
    _set_aside(target, result)
    tb = Fraction(source.header.video.time_base)
    header = Header(
        video=VideoRef(
            content_hash=m.target_hash,
            path_hint=m.target.name,
            time_base=str(m.index.time_base),
        )
    )
    counts = [0, 0]

    def lines() -> Iterator[str]:
        yield dump_record(header)
        for label in source.labels:
            frame = m.frame(label.pts, tb)
            bbox = None if frame is None else m.box(label.bbox)
            if frame is not None and bbox is not None:
                counts[0] += 1
                yield dump_record(
                    label.model_copy(update={"frame": frame[0], "pts": frame[1], "bbox": bbox})
                )
        for done in source.done_records:
            frame = m.frame(done.pts, tb)
            if frame is not None:
                counts[1] += 1
                yield dump_record(done.model_copy(update={"frame": frame[0], "pts": frame[1]}))

    _write_lines(target, lines())
    result.files.append(
        Carried(
            "labels",
            str(target),
            str(found),
            f"{_n(counts[0], 'label')}, {_n(counts[1], 'labeled frame')}",
        )
    )
    return target


# -- motion -----------------------------------------------------------------------------


def carry_motion(
    m: Mapping, source_video: Path, result: CarryResult, *, force: bool = False
) -> Path | None:
    """The camera motion inside the range. The reference in effect at the file's first
    frame moves to that frame: its picture stays the one the view is drawn on."""
    from openpitch.core.schema.motion import (
        Header,
        Motion,
        Reference,
        dump_record,
        fallback_path,
        find_motion,
        iter_records,
    )

    found = find_motion(m.source_hash, source_video)
    if found is None:
        return None
    target = _out_path(
        m.target, m.target_hash, ".motion.jsonl", fallback_path(m.target_hash).parent
    )
    if _skip(target, "motion", result, force):
        return target
    records = iter_records(found)
    header = next(records, None)
    if not isinstance(header, Header) or header.video.content_hash != m.source_hash:
        return None
    tb = Fraction(header.video.time_base)
    a, _ = m.source_range(tb)
    frames = [0]

    def lines() -> Iterator[str]:
        yield dump_record(
            header.model_copy(
                update={"video": _analysis_video(m), "derived_from": _derived(m, found, tb)}
            )
        )
        before: Reference | None = None
        started = False
        for record in records:
            if isinstance(record, Reference):
                if record.pts < a:
                    before = record
                    continue
                frame = m.frame(record.pts, tb)
                if frame is None:
                    continue
                if before is not None and not started:
                    if frame[0] > 0:
                        yield dump_record(_reference(m, before, (0, m.index.pts_of(0))))
                    before = None
                started = True
                yield dump_record(_reference(m, record, frame))
            elif isinstance(record, Motion):
                frame = m.frame(record.pts, tb)
                if frame is None:
                    continue
                if not started:
                    if before is not None:
                        yield dump_record(_reference(m, before, (0, m.index.pts_of(0))))
                    started = True
                frames[0] += 1
                h = None if record.h is None else m.image_to_image(record.h)
                yield dump_record(
                    record.model_copy(update={"frame": frame[0], "pts": frame[1], "h": h})
                )

    _write_lines(target, lines())
    result.files.append(Carried("motion", str(target), str(found), _n(frames[0], "frame")))
    return target


def _reference(m: Mapping, ref, frame: tuple[int, int]):
    back = None if ref.to_previous is None else m.image_to_image(ref.to_previous)
    return ref.model_copy(update={"frame": frame[0], "pts": frame[1], "to_previous": back})


# -- analyses ---------------------------------------------------------------------------


def carry_analysis(
    m: Mapping,
    path: Path,
    result: CarryResult,
    *,
    names: dict[str, str] | None = None,
    motion: Path | None = None,
    force: bool = False,
    progress: ProgressCallback | None = None,
) -> Path | None:
    """One analysis file (detections or tracks): the frames inside the range, under a
    header for the exported file. ``names`` maps the recording's analysis file names to
    the ones written for the file, so a tracks file names its detections."""
    from openpitch.core.schema.analysis import (
        SUFFIX,
        Calibration,
        dump_record,
        fallback_dir,
        read_header,
    )

    header = read_header(path)
    if header is None or header.video.content_hash != m.source_hash:
        return None
    suffix = _suffix(path, m.source_name, m.source_hash, SUFFIX)
    target = _out_path(m.target, m.target_hash, suffix, fallback_dir())
    if _skip(target, "analysis", result, force):
        return target
    tb = Fraction(header.video.time_base)
    a, b = m.source_range(tb)
    params = _params(m, header.params, tb, names or {}, motion)
    new_header = header.model_copy(
        update={
            "video": _analysis_video(m),
            "params": params,
            "derived_from": _derived(m, path, tb),
        }
    )
    size = max(1, path.stat().st_size)
    frames = [0]
    kept = m.reindexed.setdefault(str(path), {})

    def lines() -> Iterator[str]:
        yield dump_record(new_header)
        read = 0
        with path.open("rb") as f:
            next(f, None)
            for raw in f:
                read += len(raw)
                if progress is not None and frames[0] % 500 == 0:
                    progress(read / size)
                hit = _FRAME_PTS.match(raw)
                if hit is not None:
                    pts = int(hit.group(1))
                    if not a - m.index.frame_interval <= pts < b + m.index.frame_interval:
                        continue
                    line = _frame_line(m, raw, tb, kept)
                    if line is not None:
                        frames[0] += 1
                        yield line
                    continue
                try:
                    record = json.loads(raw)
                except ValueError:
                    continue  # a torn last line
                if record.get("type") == "frame":
                    line = _frame_line(m, raw, tb, kept)
                    if line is not None:
                        frames[0] += 1
                        yield line
                elif record.get("type") == "calibration":
                    calibration = Calibration.model_validate(record)
                    frame = m.frame(calibration.pts, tb)
                    if frame is None and calibration.pts >= a:
                        continue
                    frame = frame or (0, m.index.pts_of(0))
                    yield dump_record(
                        calibration.model_copy(
                            update={
                                "frame": frame[0],
                                "pts": frame[1],
                                "homography": tuple(m.from_image(calibration.homography)),
                                "points": [
                                    p.model_copy(update={"image": m.xy(*p.image)})
                                    for p in calibration.points
                                ],
                            }
                        )
                    )
        if progress is not None:
            progress(1.0)

    _write_lines(target, lines())
    kind = "tracks" if header.params.get("stage") == "track" else "detections"
    result.files.append(Carried(kind, str(target), str(path), _n(frames[0], "frame")))
    return target


def _frame_line(
    m: Mapping, raw: bytes, tb: Fraction, kept: dict[int, list[int | None]]
) -> str | None:
    record = json.loads(raw)
    source_pts = int(record["pts"])
    frame = m.frame(source_pts, tb)
    if frame is None:
        return None
    record["frame"], record["pts"] = frame
    if record.get("homography") is not None:
        record["homography"] = m.from_image(record["homography"])
    detections = []
    new_index: list[int | None] = []
    for d in record.get("detections", ()):
        bbox = m.box(d["bbox"])
        if bbox is None:
            new_index.append(None)
            continue
        new_index.append(len(detections))
        d["bbox"] = [round(v, 1) for v in bbox]
        # The foot stays where it is, outside the picture or not: the camera still
        # sees the ground there.
        if d.get("foot") is not None:
            d["foot"] = [round(v, 1) for v in m.xy(*d["foot"])]
        detections.append(d)
    if "detections" in record:
        record["detections"] = detections
    if len(detections) < len(new_index):
        kept[source_pts] = new_index
    return json.dumps(record, separators=(",", ":"))


def _params(
    m: Mapping, params: Any, tb: Fraction, names: dict[str, str], motion: Path | None
) -> Any:
    """Run parameters with their times, pixels and file names moved to the file."""
    if isinstance(params, list):
        return [_params(m, v, tb, names, motion) for v in params]
    if not isinstance(params, dict):
        return params
    out: dict[str, Any] = {}
    for key, value in params.items():
        if key == "periods" and isinstance(value, list):
            spans = [m.span(int(s), int(e), tb) for s, e in value]
            out[key] = [list(s) for s in spans if s is not None]
        elif key == "area" and isinstance(value, list):
            out[key] = [[round(c, 1) for c in p] for p in m.polygon(value)]
        elif key in ("start", "end") and "stride" in params and isinstance(value, int):
            out[key] = 0 if key == "start" else len(m.index)
        elif key == "file" and isinstance(value, str):
            out[key] = names.get(value, value)
        elif key == "motion" and isinstance(value, dict) and "file" in value:
            if motion is not None and motion.exists():
                from openpitch.core.schema.motion import digest

                out[key] = {"file": motion.name, "digest": digest(motion)}
        else:
            out[key] = _params(m, value, tb, names, motion)
    return out


# -- colour samples ---------------------------------------------------------------------


def carry_colors(
    m: Mapping, written: list[tuple[Path, Path]], result: CarryResult, *, force: bool = False
) -> list[Path]:
    """The colour samples of each detection run carried, inside the range."""
    from openpitch.core.schema.analysis import read_header
    from openpitch.core.schema.colors import Frame, Header, dump_record, iter_records
    from openpitch.core.teams.sample import colors_path, detection_run, find_colors

    out: list[Path] = []
    seen: set[Path] = set()
    for source_analysis, new_analysis in written:
        found = find_colors(source_analysis)
        if found is None or found in seen:
            continue
        seen.add(found)
        new_header = read_header(new_analysis)
        if new_header is None:
            continue
        target = colors_path(new_analysis, new_header)
        if _skip(target, "colours", result, force):
            continue
        records = iter_records(found)
        header = next(records, None)
        if not isinstance(header, Header):
            continue
        tb = Fraction(header.video.time_base)
        run = detection_run(new_analysis, new_header)
        frames = [0]
        kept = m.reindexed.get(str(source_analysis), {})

        def lines(
            records=records, header=header, tb=tb, run=run, found=found, frames=frames, kept=kept
        ):
            yield dump_record(
                header.model_copy(
                    update={
                        "video": _analysis_video(m),
                        "detections": header.detections.model_copy(
                            update={"file": run.file, "digest": run.digest}
                        ),
                        "params": _params(m, header.params, tb, {}, None),
                        "derived_from": _derived(m, found, tb),
                    }
                )
            )
            for record in records:
                if not isinstance(record, Frame):
                    continue
                frame = m.frame(record.pts, tb)
                if frame is None:
                    continue
                frames[0] += 1
                yield dump_record(
                    record.model_copy(
                        update={
                            "frame": frame[0],
                            "pts": frame[1],
                            "samples": _samples(m, record.samples, kept.get(record.pts)),
                        }
                    )
                )

        _write_lines(target, lines())
        result.files.append(Carried("colours", str(target), str(found), _n(frames[0], "frame")))
        out.append(target)
    return out


def _samples(m: Mapping, samples, new_index: list[int | None] | None) -> list:
    """Colour samples on the file: boxes moved, and when a crop dropped detections of
    the frame, those samples dropped and the others' indexes moved."""
    out = []
    for s in samples:
        index = s.index
        if new_index is not None:
            index = new_index[s.index] if s.index < len(new_index) else None
        bbox = m.box(s.bbox)
        if index is None or bbox is None:
            continue
        out.append(s.model_copy(update={"index": index, "bbox": bbox}))
    return out


# -- another stitch of the same recordings ----------------------------------------------


def _last_stitch(path: Path) -> tuple[ProvenanceStep, list[ProvenanceStep]]:
    from openpitch.core.video.probe import probe

    steps = probe(path).provenance
    if not steps or steps[-1].op != "stitch":
        raise CarryError(f"{path.name} is not a panorama made by 'openpitch stitch'")
    return steps[-1], steps


def _parts(steps: list[ProvenanceStep], k: int) -> list | None:
    """What camera ``k`` of the last (stitch) step was joined from: the pieces with
    where each starts when the lineage has the join (the first camera's), else the
    pieces' fingerprints the stitch recorded, else None."""
    stitch = steps[-1]
    if k == 0 and len(steps) >= 2 and steps[-2].op == "join" and steps[-2].inputs:
        return [(i.source.content_hash, i.start, i.part_start) for i in steps[-2].inputs]
    assert stitch.inputs is not None
    parts = stitch.inputs[k].parts
    return None if parts is None else list(parts)


def stitch_shift(
    source: str | os.PathLike[str], target: str | os.PathLike[str], notes: list[str] | None = None
) -> Fraction:
    """Seconds on ``source``'s timeline = seconds on ``target``'s + the result, for two
    panoramas stitched from the same recordings with the same sync (a stitch made again
    with another crop, profile or geometry). Raises ``CarryError`` otherwise.

    A camera's recording is the same when its fingerprint is, or when both files were
    joined from the same pieces (docs/decisions/0036: a joined file made again). A
    panorama from before stitches recorded the pieces knows them for its first camera
    only; then the other camera counts as the same when the first one is and the two
    stitches' audio syncs, measured each on its own, agree (a note says so)."""
    source, target = Path(source), Path(target)
    (a, chain_a), (b, chain_b) = _last_stitch(source), _last_stitch(target)
    other = CarryError(f"{source.name} and {target.name} are stitched from other recordings")
    if not a.inputs or not b.inputs or len(a.inputs) != len(b.inputs):
        raise other
    for x, y in zip(a.inputs, b.inputs, strict=True):
        if abs(x.offset - y.offset) > 1e-3 or abs(x.drift_ppm - y.drift_ppm) > 0.1:
            raise CarryError(f"{source.name} and {target.name} sync the cameras differently")
    by_sync = []
    for k, (x, y) in enumerate(zip(a.inputs, b.inputs, strict=True)):
        if x.source.content_hash == y.source.content_hash:
            continue
        pa, pb = _parts(chain_a, k), _parts(chain_b, k)
        if pa is not None and pb is not None:
            hashes_a = [p[0] if isinstance(p, tuple) else p for p in pa]
            hashes_b = [p[0] if isinstance(p, tuple) else p for p in pb]
            starts_known = all(isinstance(p, tuple) for p in pa + pb)
            if hashes_a != hashes_b or (starts_known and pa != pb):
                raise other
            continue
        if k == 0:
            raise other
        by_sync.append(y.source.file_name)
    if by_sync and notes is not None:
        notes.append(
            f"{', '.join(by_sync)}: recognised as the same recording by the sync"
            " (the earlier stitch did not record its pieces)"
        )
    return (b.pts_offset - a.pts_offset) * Fraction(a.source.time_base)


def carry_events(
    source_video: str | os.PathLike[str],
    target: str | os.PathLike[str],
    *,
    force: bool = False,
    index: FrameIndex | None = None,
) -> CarryResult:
    """Copy the events (playing time with its team names, clips, moments) and the teams
    of the panorama ``source_video`` onto ``target``, another stitch of the same
    recordings (``stitch_shift``). The pitch area, the calibration's points and the
    field's go through both panoramas' geometries (docs/decisions/0037: a pixel becomes
    a ray in the camera that shows it and a pixel again), and the calibration is fitted
    again on the target. Team marks, camera paths and analyses stay behind: they are
    computed or drawn again. The target's annotations are kept unless ``force`` (then
    set aside, never deleted)."""
    from openpitch.core.fingerprint import fingerprint
    from openpitch.core.schema.annotations import (
        Annotations,
        AnnotationsError,
        VideoRef,
        find_annotations,
        locate,
    )
    from openpitch.core.video.probe import probe

    source_video, target = Path(source_video), Path(target)
    notes: list[str] = []
    shift = stitch_shift(source_video, target, notes)
    source_hash = fingerprint(source_video)
    info = probe(target)
    source_info = probe(source_video)
    mover = _stitch_mover(
        source_info.provenance[-1],
        info.provenance[-1],
        (source_info.width, source_info.height),
        (info.width, info.height),
    )
    m = Mapping(
        source_hash=source_hash,
        source_name=source_video.name,
        source_size=(probe(source_video).width, probe(source_video).height),
        target=target,
        index=index if index is not None else load_frame_index(target),
        target_size=(info.width, info.height),
        shift=shift,
        scale=(1.0, 1.0),
    )
    result = CarryResult(target=str(target), source_hash=source_hash)
    result.notes += notes
    found = find_annotations(source_hash, source_video)
    if found is None:
        result.notes.append(f"annotations: {source_video.name} has none")
        return result
    try:
        source = Annotations.load(found)
    except (AnnotationsError, OSError) as e:
        raise CarryError(f"{found.name} unreadable ({e})") from e
    out_path = locate(target, m.target_hash)
    if _skip(out_path, "annotations", result, force):
        return result
    _set_aside(out_path, result)
    tb = Fraction(source.header.video.time_base)
    ref = VideoRef(
        content_hash=m.target_hash, path_hint=target.name, time_base=str(m.index.time_base)
    )
    out = Annotations.open(out_path, ref, derived_from=info.provenance)
    views = events = 0
    on_pixels: list[str] = []
    for view in source.views:
        if mover is not None:
            view, what = _moved_view(view, mover, (info.width, info.height), tb, m)
            on_pixels += what
            if view.teams or what:
                out.put_view(view)
                views += 1
        elif view.teams:
            out.put_view(view.model_copy(update={"area": None, "calibration": None, "field": None}))
            views += 1
    for event in source.events:
        moved = _event(m, event, tb)
        if moved is not None:
            out.put(moved)
            events += 1
    left = []
    if source.marks:
        left.append(f"{_n(len(source.marks), 'team mark')}")
    if mover is None and any(v.area is not None or v.calibration is not None for v in source.views):
        left.append("the pitch area and calibration")
    for what in on_pixels:
        if what.startswith("!"):
            result.notes.append(what[1:])
    if left:
        result.notes.append(f"not carried (pixels differ): {', '.join(left)}")
    placed = ", ".join(w for w in dict.fromkeys(on_pixels) if not w.startswith("!"))
    result.files.append(
        Carried(
            "annotations",
            str(out_path),
            str(found),
            f"{_n(views, 'view')} ({placed or 'teams only'}), {_n(events, 'event')}",
        )
    )
    return result


def _stitch_mover(source_step, target_step, source_size, target_size):
    """A function moving pixels of the source panorama to the target's, or None when a
    stitch did not record its geometry and layout."""
    from openpitch.core.stitch.geometry import StitchGeometry
    from openpitch.core.stitch.panorama import PanoramaLayout, move_points

    try:
        sides = []
        for step in (source_step, target_step):
            data = step.geometry or {}
            sides.append(
                (
                    StitchGeometry.model_validate(data["geometry"]),
                    PanoramaLayout.model_validate(data["layout"]),
                )
            )
    except (KeyError, TypeError, ValueError):
        return None
    (_, la), (_, lb) = sides
    sa = np.array([la.width / source_size[0], la.height / source_size[1]])
    sb = np.array([lb.width / target_size[0], lb.height / target_size[1]])

    def move(points) -> np.ndarray:
        p = np.asarray(points, np.float64).reshape(-1, 2)
        return move_points(sides[0], sides[1], p * sa) / sb

    move.target_layout = lb  # type: ignore[attr-defined]
    return move


def _moved_view(view, move, size: tuple[int, int], tb: Fraction, m: Mapping):
    """``view`` with its pixels moved to another stitch, and what was moved (entries
    starting with "!" are notes)."""
    from openpitch.core.pitch.calibration import CalibrationError, PitchCalibration, calibrate
    from openpitch.core.pitch.lens import CylinderLens, lens_from_layout
    from openpitch.core.pitch.model import PitchDims

    def xy(p) -> tuple[float, float]:
        q = move([p])[0]
        return (round(float(q[0]), 2), round(float(q[1]), 2))

    update: dict[str, Any] = {}
    what: list[str] = []
    if view.area is not None:
        update["area"] = [xy(p) for p in view.area]
        what.append("pitch area")
    calibration = view.calibration
    if calibration is not None:
        if not isinstance(calibration.lens, CylinderLens):
            update["calibration"] = None
            what.append("!the calibration is not a panorama's: not carried")
        else:
            lens = lens_from_layout(move.target_layout, *size)
            points = [
                p.model_copy(update={"image": xy(p.image), "pts": _pts(m, p.pts, tb)})
                for p in calibration.points
            ]
            try:
                moved = calibrate(
                    points, lens, view.pitch or PitchDims(), author=calibration.author
                )
            except CalibrationError as e:
                moved = PitchCalibration(points=points, lens=lens, author=calibration.author)
                what.append(f"!calibration points carried, not fitted ({e})")
            update["calibration"] = moved
            what.append("calibration")
            before = calibration.fit.rms_px if calibration.fit else None
            after = moved.fit.rms_px if moved.fit else None
            if before is not None and after is not None:
                what.append(f"!calibration fitted again: {before:.1f} px -> {after:.1f} px")
    if view.field is not None:
        update["field"] = view.field.model_copy(
            update={
                "points": [
                    p.model_copy(update={"image": xy(p.image), "pts": _pts(m, p.pts, tb)})
                    for p in view.field.points
                ]
            }
        )
        what.append("field")
    return view.model_copy(update=update), what
