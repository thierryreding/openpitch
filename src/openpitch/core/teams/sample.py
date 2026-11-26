# SPDX-License-Identifier: GPL-3.0-or-later
"""The colour sampling job: shirt colours of person detections, from a few frames.

Decoding is the cost (a 4K HEVC keyframe takes about 0.15 s on a laptop CPU), so only
keyframes are decoded, at most one per ``every`` seconds of the playing time: the
decoder seeks to each and decodes nothing else. A keyframe that was not analyzed (a
detection run with a stride that misses it) is replaced by the next analyzed frame of
its GOP, decoded from the keyframe. Every person detection of a sampled frame that is
large enough and not covered by someone in front gets a sample
(``openpitch.core.teams.colors``).

The output is append-only and resumes after an interruption
(``openpitch.core.schema.colors``).
"""

from __future__ import annotations

import dataclasses
import os
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from openpitch.core.schema.analysis import (
    AnalysisError,
    Frame,
    Header,
    iter_records,
    read_header,
    video_candidates,
)
from openpitch.core.schema.colors import (
    ColorsWriter,
    DetectionRun,
    colors_name,
)
from openpitch.core.schema.colors import Frame as ColorFrame
from openpitch.core.schema.colors import Header as ColorsHeader
from openpitch.core.schema.colors import Sample as ColorSample
from openpitch.core.teams.colors import ShirtSpec, occluded, shirt_colors

#: Detection classes that are people.
PEOPLE = frozenset({"person", "player", "goalkeeper", "referee"})


class SampleSpec(BaseModel):
    #: At most one sampled frame per this many seconds.
    every: float = 1.0
    #: People shorter than this (source pixels) are not sampled.
    min_height: float = 24.0
    #: More of the shirt than this covered by someone in front: not sampled.
    occlusion: float = 0.25


class SampleResult(BaseModel):
    output: str
    #: Sampled frames planned, of them decoded in this run (the rest: resumed).
    frames: int
    decoded: int
    samples: int
    seconds: float


def detection_run(path: str | os.PathLike[str], header: Header) -> DetectionRun:
    """The detection run of an analysis (a detection run, or a tracked one made from
    it): its file name and a digest of its parameters."""
    from openpitch.core.schema.annotations import params_digest

    params = header.params
    if params.get("stage") == "track":
        detections = params.get("detections") or {}
        return DetectionRun(
            file=str(detections.get("file") or Path(path).name),
            digest=params_digest(detections.get("params") or {}),
        )
    return DetectionRun(file=Path(path).name, digest=params_digest(params))


def colors_path(analysis: str | os.PathLike[str], header: Header | None = None) -> Path:
    """Where the colour samples of an analysis go: named after its detection run, next
    to it if the folder is writable, else in the user data directory."""
    from openpitch.core.schema.analysis import _fallback_stem, fallback_dir

    analysis = Path(analysis)
    header = header or read_header(analysis)
    if header is None:
        raise AnalysisError(f"{analysis}: not an analysis file")
    name = colors_name(detection_run(analysis, header).file)
    beside = analysis.with_name(name)
    if beside.exists() or os.access(beside.parent, os.W_OK):
        return beside
    # Like analyses: <scheme>-<digest>[.<view>].colors.jsonl
    video = header.video.path_hint or ""
    rest = name[len(video) :] if video and name.startswith(video) else "." + name
    return fallback_dir() / f"{_fallback_stem(header.video.content_hash)}{rest}"


def find_colors(analysis: str | os.PathLike[str]) -> Path | None:
    """The colour samples file of an analysis, if there is one for its detection run."""
    from openpitch.core.schema.colors import read_header as read_colors_header

    analysis = Path(analysis)
    header = read_header(analysis)
    if header is None:
        return None
    run = detection_run(analysis, header)
    path = colors_path(analysis, header)
    found = read_colors_header(path) if path.exists() else None
    if found is None or found.detections.digest != run.digest:
        return None
    if found.video.content_hash != header.video.content_hash:
        return None
    return path


def find_video(analysis: str | os.PathLike[str], header: Header) -> Path | None:
    """The video of an analysis next to it, checked by fingerprint."""
    from openpitch.core.video import load_frame_index

    for candidate in video_candidates(analysis, header):
        if candidate.is_file():
            try:
                index = load_frame_index(candidate)
            except (OSError, ValueError):
                continue
            if index.content_hash == header.video.content_hash:
                return candidate
    return None


def plan_frames(
    analyzed: list[tuple[int, int]],
    keyframes: np.ndarray,
    time_base: Fraction,
    every: float,
    periods: list[tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
    """The frames to sample: ``(analyzed frame, keyframe it is decoded from)``.

    ``analyzed``: ``(frame, pts)`` of the analysis, in order. A keyframe that was
    analyzed is sampled itself; otherwise the next analyzed frame before the next
    keyframe stands in for it. At most one frame per ``every`` seconds, and only inside
    ``periods`` (pts spans) when given.
    """
    from openpitch.core.schema.annotations import in_periods

    frames = np.array([f for f, _ in analyzed], np.int64)
    pts = np.array([p for _, p in analyzed], np.int64)
    keys = np.asarray(keyframes, np.int64)
    out: list[tuple[int, int]] = []
    last: float | None = None
    for i, key in enumerate(keys):
        nxt = keys[i + 1] if i + 1 < len(keys) else np.iinfo(np.int64).max
        j = int(np.searchsorted(frames, key))
        if j >= len(frames) or frames[j] >= nxt:
            continue
        if not in_periods(int(pts[j]), periods):
            continue
        seconds = float(pts[j] * time_base)
        if last is not None and seconds - last < every * 0.999:
            continue
        last = seconds
        out.append((int(frames[j]), int(key)))
    return out


def sample_colors(
    analysis: str | os.PathLike[str],
    output: str | os.PathLike[str] | None = None,
    *,
    video: str | os.PathLike[str] | None = None,
    spec: SampleSpec | None = None,
    shirt: ShirtSpec | None = None,
    periods: list[tuple[int, int]] | None = None,
    progress=None,
    cancel=None,
) -> SampleResult:
    """Sample shirt colours for an analysis (a job, see ``openpitch.core.jobs``).

    ``analysis``: a detection or tracked analysis (both have the same detections).
    ``video``: the video (default: found next to the analysis, by fingerprint).
    ``periods``: playing time as pts spans (default: the video's saved periods).
    """
    from openpitch.core.jobs import checked_progress
    from openpitch.core.schema.annotations import periods_for_analysis
    from openpitch.core.video import load_frame_index
    from openpitch.core.video.decode import VideoDecoder

    report = checked_progress(progress, cancel)
    report(0.0)
    spec = spec or SampleSpec()
    shirt = shirt or ShirtSpec()
    analysis = Path(analysis)
    header = read_header(analysis)
    if header is None:
        raise AnalysisError(f"{analysis}: not an analysis file")
    if video is None:
        video = find_video(analysis, header)
        if video is None:
            raise AnalysisError(f"{analysis}: its video was not found next to it (give it)")
    index = load_frame_index(video)
    if index.content_hash != header.video.content_hash:
        raise AnalysisError(f"{video} is not the video of {analysis}")
    if periods is None:
        periods = periods_for_analysis(analysis)
    time_base = Fraction(header.video.time_base)
    analyzed = [(r.frame, r.pts) for r in iter_records(analysis) if isinstance(r, Frame)]
    plan = plan_frames(analyzed, index.keyframes, time_base, spec.every, periods)
    out = Path(output) if output is not None else colors_path(analysis, header)
    colors_header = ColorsHeader(
        video=header.video,
        detections=detection_run(analysis, header),
        params={
            "sample": spec.model_dump(),
            "shirt": dataclasses.asdict(shirt),
            **({"periods": [list(p) for p in sorted(periods)]} if periods else {}),
        },
    )
    started = time.perf_counter()
    wanted = {f: key for f, key in plan}
    decoded = 0
    samples = 0
    with ColorsWriter.open(out, colors_header) as writer:
        todo = len([f for f in wanted if f not in writer.done])
        if todo:
            with VideoDecoder(video, index=index) as decoder:
                for record in iter_records(analysis):
                    if not isinstance(record, Frame) or record.frame not in wanted:
                        continue
                    if record.frame in writer.done:
                        continue
                    key = wanted[record.frame]
                    if key == record.frame:
                        image = decoder.decode_keyframe(key).image
                    else:
                        image = decoder.decode_frame(record.frame).image
                    found = _samples(image, record, spec, shirt)
                    writer.write(ColorFrame(frame=record.frame, pts=record.pts, samples=found))
                    decoded += 1
                    samples += len(found)
                    report(decoded / todo)
    report(1.0)
    return SampleResult(
        output=str(out),
        frames=len(plan),
        decoded=decoded,
        samples=samples,
        seconds=time.perf_counter() - started,
    )


def _samples(image: np.ndarray, record: Frame, spec: SampleSpec, shirt: ShirtSpec):
    people = [i for i, d in enumerate(record.detections) if d.cls in PEOPLE]
    if not people:
        return []
    boxes = np.array([record.detections[i].bbox for i in people], np.float64)
    hidden = occluded(boxes, shirt, spec.occlusion)
    out = []
    for i, box, covered in zip(people, boxes, hidden, strict=True):
        if covered or box[3] - box[1] < spec.min_height:
            continue
        found = shirt_colors(image, box, shirt)
        if found is None:
            continue
        colors, share = found
        out.append(
            ColorSample(index=i, bbox=tuple(float(v) for v in box), colors=colors, shirt=share)
        )
    return out
