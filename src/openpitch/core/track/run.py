# SPDX-License-Identifier: GPL-3.0-or-later
"""The tracking job: read a detection analysis, write a tracked one.

Analysis files are append-only (docs/decisions/0003), so tracking writes a new file
with the same video and view, the detections with their ``track_id``, and a header
naming the tracker and the detection run it started from. CPU only: it runs on a coach
laptop from a detection file, and can be redone with other settings without detecting
again. A tracked file is derived from the detection run alone, so tracking again with
other settings replaces it.

With a pitch area (``openpitch.core.pitch``), people outside it are not tracked: they
stay in the file, without a track id.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from openpitch.core.schema.analysis import (
    SUFFIX,
    AnalysisError,
    AnalysisWriter,
    Frame,
    Header,
    ModelRef,
    iter_records,
    read_header,
)
from openpitch.core.track.bytetrack import ByteTracker, TrackerSpec

#: Classes that are not tracked by this tracker (the ball needs its own handling,
#: issue 13).
UNTRACKED = frozenset({"ball"})
TRACKER = ModelRef(role="tracker", name="openpitch-bytetrack", version="1")


class TrackResult(BaseModel):
    output: str
    frames: int
    tracks: int
    seconds: float


def tracked_path(detections: str | os.PathLike[str]) -> Path:
    """``x.analysis.jsonl`` -> ``x.tracks.analysis.jsonl``."""
    path = Path(detections)
    name = path.name
    stem = name[: -len(SUFFIX)] if name.endswith(SUFFIX) else path.stem
    return path.with_name(f"{stem}.tracks{SUFFIX}")


def track_analysis(
    detections: str | os.PathLike[str],
    output: str | os.PathLike[str] | None = None,
    *,
    tracker: TrackerSpec | None = None,
    area: list[tuple[float, float]] | None = None,
    area_margin: float | None = None,
    progress=None,
    cancel=None,
) -> TrackResult:
    """Track the detections of an analysis file (a job, see ``openpitch.core.jobs``).

    ``area``: the pitch area polygon in source pixels; people whose feet are outside it
    (by more than ``area_margin`` times their height) are not tracked.
    """
    from openpitch.core.jobs import checked_progress
    from openpitch.core.pitch import DEFAULT_MARGIN, PitchArea

    report = checked_progress(progress, cancel)
    report(0.0)
    tracker = tracker or TrackerSpec()
    pitch = PitchArea(area) if area is not None else None
    margin = DEFAULT_MARGIN if area_margin is None else area_margin
    detections = Path(detections)
    records = iter_records(detections)
    source = next(records, None)
    if not isinstance(source, Header):
        raise AnalysisError(f"{detections}: not an analysis file")
    if source.params.get("stage") != "detect":
        raise AnalysisError(
            f"{detections}: not a detection run (stage {source.params.get('stage')})"
        )
    header = source.model_copy(
        update={
            "models": [*source.models, TRACKER],
            "params": {
                "stage": "track",
                "tracker": tracker.model_dump(),
                "detections": {"file": detections.name, "params": source.params},
                **({"area": pitch.as_list(), "area_margin": margin} if pitch is not None else {}),
            },
        }
    )
    total = sum(1 for r in iter_records(detections) if isinstance(r, Frame))
    out = Path(output) if output is not None else tracked_path(detections)
    existing = read_header(out) if out.exists() else None
    stale = existing is not None and existing.params.get("stage") == "track"
    if stale and not existing.same_run(header):  # type: ignore[union-attr]
        out.unlink()  # other settings: derived data, track again
    started = time.perf_counter()
    bt = ByteTracker(tracker)
    frames = 0
    seen: set[int] = set()
    with AnalysisWriter.open(out, header) as writer:
        # A resumed run replays the tracker up to the last frame written: tracking state
        # is not stored, and replaying is cheap.
        skip_to = writer.last_frame
        previous: int | None = None
        for record in records:
            if not isinstance(record, Frame):
                continue
            dets = record.detections
            dt = 1.0 if previous is None else float(record.frame - previous)
            previous = record.frame
            tracked = [i for i, d in enumerate(dets) if d.cls not in UNTRACKED]
            if pitch is not None and tracked:
                inside = pitch.on_pitch(np.array([dets[i].bbox for i in tracked]), margin)
                tracked = [i for i, keep in zip(tracked, inside, strict=True) if keep]
            boxes = np.array([dets[i].bbox for i in tracked], np.float64).reshape(-1, 4)
            scores = np.array([dets[i].conf for i in tracked])
            classes = np.array([dets[i].cls for i in tracked], dtype=object)
            ids = bt.update(boxes, scores, classes, dt)
            frames += 1
            seen.update(int(i) for i in ids if i)
            if skip_to is not None and record.frame <= skip_to:
                continue
            new = list(dets)
            for i, track_id in zip(tracked, ids, strict=True):
                if track_id:
                    new[i] = dets[i].model_copy(update={"track_id": int(track_id)})
            writer.write(record.model_copy(update={"detections": new}))
            report(frames / max(1, total))
    report(1.0)
    return TrackResult(
        output=str(out), frames=frames, tracks=len(seen), seconds=time.perf_counter() - started
    )
