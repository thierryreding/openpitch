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

The ball is not tracked like the players: of the ball candidates, one path over the
whole file is chosen first (``openpitch.core.track.ball``), and the chosen candidates
get a track id per segment of that path, 1 to n; player ids follow. Other candidates
stay without an id. Fixed spots (cones) that ball selection left out are kept in the
header (``ball_spots``). Analyzed frames within a short gap of a segment (``BallSpec.fill_gap``)
get one more ball detection, ``interpolated``, with the segment's id: the detector
misses a small, blurred ball now and then. Its score is the lower of the two detections
it lies between, so a consumer with a score threshold treats it like its neighbours.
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
    Detection,
    Frame,
    Header,
    ModelRef,
    iter_records,
    read_header,
)
from openpitch.core.schema.annotations import in_periods
from openpitch.core.track.ball import (
    BallSpec,
    FixedSpots,
    fill,
    fixed_spots,
    gap_plan,
    gaps,
    select_ball,
    static_share_for,
)
from openpitch.core.track.bytetrack import ByteTracker, TrackerSpec

#: Classes that the player tracker leaves alone (the ball has its own selection).
UNTRACKED = frozenset({"ball"})
BALL = "ball"
TRACKER = ModelRef(role="tracker", name="openpitch-bytetrack", version="1")


class TrackResult(BaseModel):
    output: str
    frames: int
    tracks: int
    seconds: float
    #: Frames with a chosen ball (detected or interpolated), of them interpolated across
    #: a gap, and the number of ball segments.
    ball_frames: int = 0
    ball_interpolated: int = 0
    ball_segments: int = 0
    #: The fixed spots ball selection left out (cones; None: no test).
    ball_spots: FixedSpots | None = None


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
    ball: BallSpec | None = None,
    select_ball_path: bool = True,
    periods: list[tuple[int, int]] | None = None,
    motion: str | os.PathLike[str] | None = None,
    fixed_points: list[tuple[float, float]] | None = None,
    progress=None,
    cancel=None,
) -> TrackResult:
    """Track the detections of an analysis file (a job, see ``openpitch.core.jobs``).

    ``motion``: the video's motion file (``openpitch.core.schema.motion``). Boxes are then
    mapped into the reference picture before the pitch area test, tracking and ball
    selection, so a swaying camera neither moves the pitch area nor the players' motion;
    the detections written keep their source pixels.

    ``area``: the pitch area polygon in source pixels; people whose feet are outside it
    (by more than ``area_margin`` times their height) are not tracked, and ball
    candidates outside it are not chosen. ``periods``: playing time as pts spans; frames
    outside are written unchanged, without track ids, and no ball is chosen there.
    ``select_ball_path=False`` leaves the ball candidates alone. ``fixed_points``: the
    field's clicked marks (cones) in the reference picture, never taken for the ball;
    the fixed spots found and these are kept in the header as ``ball_spots``.
    """
    from openpitch.core.jobs import checked_progress
    from openpitch.core.motion import map_boxes
    from openpitch.core.pitch import DEFAULT_MARGIN, PitchArea
    from openpitch.core.schema.motion import MotionTrack, digest

    report = checked_progress(progress, cancel)
    report(0.0)
    tracker = tracker or TrackerSpec()
    ball = (ball or BallSpec()) if select_ball_path else None
    pitch = PitchArea(area) if area is not None else None
    margin = DEFAULT_MARGIN if area_margin is None else area_margin
    detections = Path(detections)
    track = MotionTrack.load(motion) if motion is not None else None
    records = iter_records(detections)
    source = next(records, None)
    if not isinstance(source, Header):
        raise AnalysisError(f"{detections}: not an analysis file")
    if source.params.get("stage") != "detect":
        raise AnalysisError(
            f"{detections}: not a detection run (stage {source.params.get('stage')})"
        )
    # The frames there are now: a detection run may still be writing the file. Both
    # passes (ball selection, tracking) read exactly these, and the count is part of the
    # header, so a tracked file of a shorter detection file is tracked again instead of
    # resumed (its ball path was chosen without the newer frames).
    total = sum(1 for r in iter_records(detections) if isinstance(r, Frame))
    if ball is not None and "static_share" not in ball.model_fields_set:
        ball = ball.model_copy(update={"static_share": static_share_for(source.params)})
    started = time.perf_counter()
    ball_ids, ball_fills, spots = (
        _ball_ids(detections, source, ball, pitch, total, periods, track, fixed_points)
        if ball is not None
        else ({}, {}, None)
    )
    header = source.model_copy(
        update={
            "models": [*source.models, TRACKER],
            "params": {
                "stage": "track",
                "tracker": tracker.model_dump(),
                "detections": {
                    "file": detections.name,
                    "params": source.params,
                    "frames": total,
                },
                **({"area": pitch.as_list(), "area_margin": margin} if pitch is not None else {}),
                **({"ball": ball.model_dump()} if ball is not None else {}),
                **({"ball_spots": spots.model_dump(mode="json")} if spots is not None else {}),
                **({"periods": [list(p) for p in sorted(periods)]} if periods else {}),
                **(
                    {"motion": {"file": Path(motion).name, "digest": digest(motion)}}
                    if motion is not None
                    else {}
                ),
            },
        }
    )
    out = Path(output) if output is not None else tracked_path(detections)
    existing = read_header(out) if out.exists() else None
    stale = existing is not None and existing.params.get("stage") == "track"
    if stale and not existing.same_run(header):  # type: ignore[union-attr]
        out.unlink()  # other settings: derived data, track again
    segments = len({t for ids in ball_ids.values() for t in ids.values()})
    bt = ByteTracker(tracker, first_id=segments + 1, fps=_fps(detections, source))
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
            if frames == total:
                break  # written after tracking started
            dets = record.detections
            if not in_periods(record.pts, periods):
                # Outside the playing time: kept as detected. The gap counts as lost time
                # for the tracks (dt), so nobody keeps a track across a break.
                frames += 1
                if skip_to is None or record.frame > skip_to:
                    writer.write(record)
                    report(frames / max(1, total))
                continue
            dt = 1.0 if previous is None else float(record.frame - previous)
            previous = record.frame
            tracked = [i for i, d in enumerate(dets) if d.cls not in UNTRACKED]
            # In the reference picture, when the camera moved.
            warp = track.at(record.frame) if track is not None else None
            mapped = map_boxes(np.array([d.bbox for d in dets]).reshape(-1, 4), warp)
            if pitch is not None and tracked:
                inside = pitch.on_pitch(mapped[tracked], margin)
                tracked = [i for i, keep in zip(tracked, inside, strict=True) if keep]
            boxes = mapped[tracked].reshape(-1, 4)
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
            for i, track_id in ball_ids.get(record.frame, {}).items():
                new[i] = dets[i].model_copy(update={"track_id": track_id})
            if record.frame in ball_fills:
                new.append(ball_fills[record.frame])
            writer.write(record.model_copy(update={"detections": new}))
            report(frames / max(1, total))
    report(1.0)
    return TrackResult(
        output=str(out),
        frames=frames,
        tracks=len(seen),
        seconds=time.perf_counter() - started,
        ball_frames=len(ball_ids) + len(ball_fills),
        ball_interpolated=len(ball_fills),
        ball_segments=segments,
        ball_spots=spots,
    )


def _ball_ids(
    detections: Path,
    header: Header,
    spec: BallSpec,
    pitch,
    total: int,
    periods: list[tuple[int, int]] | None = None,
    track=None,
    fixed_points: list[tuple[float, float]] | None = None,
) -> tuple[dict[int, dict[int, int]], dict[int, Detection], FixedSpots | None]:
    """The chosen ball candidates: frame -> {detection index: track id (segment + 1)},
    and the balls filled in across short gaps of a segment: frame -> an interpolated
    detection. With ``track`` (a ``MotionTrack``), candidates are seen in the reference
    picture, where leaves and lights stay put while the camera sways, and gaps are
    interpolated there too: a swaying camera moves the picture, not the ball. Also the
    fixed spots left out (cones), in the same picture."""
    from fractions import Fraction

    from openpitch.core.motion import apply, map_boxes

    time_base = Fraction(header.video.time_base)
    keys: list[tuple[int, list[int]]] = []
    times: list[float] = []
    candidates: list[np.ndarray] = []
    period: list[int] = []
    boxes_of: list[list[tuple[float, float, float, float]]] = []
    confs: list[list[float]] = []
    spans = sorted(periods) if periods else []
    read = 0
    for record in iter_records(detections):
        if not isinstance(record, Frame):
            continue
        if read == total:
            break
        read += 1
        if not in_periods(record.pts, spans):
            continue  # no ball chosen outside the playing time
        index = [i for i, d in enumerate(record.detections) if d.cls == BALL]
        rows = []
        warp = track.at(record.frame) if track is not None else None
        boxes = map_boxes(np.array([record.detections[i].bbox for i in index]), warp)
        for i, (x1, y1, x2, y2) in zip(index, boxes, strict=True):
            size = max(x2 - x1, y2 - y1)
            rows.append(((x1 + x2) / 2, (y1 + y2) / 2, record.detections[i].conf, size))
        keys.append((record.frame, index))
        times.append(float(record.pts * time_base))
        candidates.append(np.array(rows, np.float64).reshape(-1, 4))
        period.append(next((k for k, (a, b) in enumerate(spans) if a <= record.pts < b), 0))
        boxes_of.append([record.detections[i].bbox for i in index])
        confs.append([record.detections[i].conf for i in index])
    if not any(len(c) for c in candidates):
        return {}, {}, None
    t = np.array(times)
    fixed, spots = fixed_spots(t, candidates, spec, fixed_points)
    chosen, segment = select_ball(t, candidates, spec, pitch, fixed)
    ids = {
        keys[f][0]: {keys[f][1][int(chosen[f])]: int(segment[f]) + 1}
        for f in np.flatnonzero(chosen >= 0)
    }

    def warp_of(f: int) -> np.ndarray:
        h = track.at(keys[f][0]) if track is not None else None
        return np.eye(3) if h is None else np.asarray(h, np.float64)

    fills: dict[int, Detection] = {}
    for a, b in gaps(t, segment, spec.fill_gap, np.array(period)):
        ka, kb = int(chosen[a]), int(chosen[b])
        # Centres in the reference picture (the candidate rows), sizes in the image.
        ca, cb = candidates[a][ka, :2], candidates[b][kb, :2]
        ba, bb = np.array(boxes_of[a][ka]), np.array(boxes_of[b][kb])
        sa, sb = ba[2:] - ba[:2], bb[2:] - bb[:2]
        conf = min(confs[a][ka], confs[b][kb])
        for f, k in gap_plan(t, candidates, fixed, chosen, segment, a, b, spec):
            if k is not None:  # a candidate the path left out: the ball, detected
                ids[keys[f][0]] = {keys[f][1][k]: int(segment[a]) + 1}
                continue
            centre = fill(t[f], t[a], t[b], ca, cb)
            x, y = apply(np.linalg.inv(warp_of(f)), centre[None])[0]
            w, h = fill(t[f], t[a], t[b], sa, sb) / 2
            fills[keys[f][0]] = Detection(
                track_id=int(segment[a]) + 1,
                cls=BALL,
                conf=conf,
                bbox=(float(x - w), float(y - h), float(x + w), float(y + h)),
                interpolated=True,
            )
    return ids, fills, spots


def _fps(detections: Path, header: Header) -> float:
    """Frames per second of the analyzed video: nominal, else from the first two frames."""
    from fractions import Fraction

    if header.video.fps_nominal:
        return float(header.video.fps_nominal)
    first = None
    for record in iter_records(detections):
        if not isinstance(record, Frame):
            continue
        if first is None:
            first = record
            continue
        seconds = (record.pts - first.pts) * Fraction(header.video.time_base)
        if seconds > 0:
            return float((record.frame - first.frame) / seconds)
        break
    return 30.0
