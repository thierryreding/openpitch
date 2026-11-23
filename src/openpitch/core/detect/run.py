# SPDX-License-Identifier: GPL-3.0-or-later
"""The detection job: decode a video, detect in every ``stride``-th frame, append the
detections to its analysis file (docs/decisions/0003).

A job (``openpitch.core.jobs``): ``progress`` and ``cancel`` keywords, resumable. Each
frame is one ``frame`` line, written as soon as it is done, so an interrupted run
continues after the last frame written (same video, view and parameters).
"""

from __future__ import annotations

import itertools
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from openpitch.core.detect.base import Detections, DetectorSpec, make_detector
from openpitch.core.detect.tiling import TileSpec, merge, tile_grid
from openpitch.core.schema.analysis import (
    AnalysisVideo,
    AnalysisWriter,
    Detection,
    Frame,
    Header,
    View,
    default_analysis_path,
)
from openpitch.core.video import VideoDecoder, load_frame_index, probe


class DetectResult(BaseModel):
    output: str
    #: Frames analyzed by this run (a resumed run counts only its own).
    frames: int
    detections: int
    #: True if the run continued an earlier one.
    resumed: bool
    seconds: float

    @property
    def fps(self) -> float:
        return self.frames / self.seconds if self.seconds else 0.0


def detect_frames(
    images: list[np.ndarray],
    detector,
    tiles: TileSpec | None,
    offset: tuple[int, int] = (0, 0),
) -> list[Detections]:
    """Detections in frames of one size, in the detector's channel order (in their
    pixels, shifted by ``offset``).

    The tiles of all frames go to the detector in one call, which batches them: per-call
    overhead is a large part of the cost with small models.
    """
    if not images:
        return []
    height, width = images[0].shape[:2]
    grid = tile_grid(width, height, tiles) if tiles is not None else []
    if not grid or grid == [(0, 0, width, height)]:
        results = detector.detect(images)
    else:
        assert tiles is not None
        per_frame = len(grid) + (1 if tiles.full_frame else 0)
        batch: list[np.ndarray] = []
        for image in images:
            batch.extend(image[y1:y2, x1:x2] for x1, y1, x2, y2 in grid)
            if tiles.full_frame:
                batch.append(image)
        raw = detector.detect(batch)
        results = []
        for i in range(len(images)):
            part = raw[i * per_frame : (i + 1) * per_frame]
            full = part[len(grid)] if tiles.full_frame else None
            results.append(merge(part[: len(grid)], grid, width, height, tiles, full))
    spec = getattr(detector, "spec", None)
    if spec is not None:
        results = [spec.keep(det) for det in results]
    if offset != (0, 0):
        results = [det.shifted(*offset) for det in results]
    return results


def detect_frame(
    image: np.ndarray, detector, tiles: TileSpec | None, offset: tuple[int, int] = (0, 0)
) -> Detections:
    """Detections in one frame (see ``detect_frames``)."""
    (det,) = detect_frames([image], detector, tiles, offset)
    return det


#: Frames detected together (their tiles share detector calls).
FRAMES_PER_CALL = 4
#: Decoded frames waiting for the detector (the decoder runs ahead on its own thread).
DECODE_AHEAD = 8


def _decode_ahead(decoder, ranges: list[tuple[int, int]], stride: int, stop: threading.Event):
    """``decoder.iter_frames`` over each ``[first, end)`` of ``ranges`` on a thread of its
    own, so decoding overlaps detection (PyAV and the inference runtime both release the
    GIL while they work)."""
    frames: queue.Queue = queue.Queue(maxsize=DECODE_AHEAD)
    done = object()

    def run() -> None:
        try:
            for first, end in ranges:
                for decoded in decoder.iter_frames(first, end, stride=stride):
                    while not stop.is_set():
                        try:
                            frames.put(decoded, timeout=0.1)
                            break
                        except queue.Full:
                            continue
                    if stop.is_set():
                        return
            frames.put(done)
        except BaseException as exc:  # handed to the consumer
            frames.put(exc)

    thread = threading.Thread(target=run, name="openpitch-detect-decode", daemon=True)
    thread.start()
    try:
        while True:
            item = frames.get()
            if item is done:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        thread.join()


def _records(det: Detections) -> list[Detection]:
    return [
        Detection(cls=str(c), conf=float(s), bbox=tuple(float(v) for v in b))  # type: ignore[arg-type]
        for b, s, c in zip(det.boxes, det.scores, det.classes, strict=True)
    ]


def detect_params(
    detector: DetectorSpec,
    tiles: TileSpec | None,
    stride: int,
    start: int,
    end: int,
    periods: list[tuple[int, int]] | None = None,
) -> dict:
    """The ``params`` of a detection run's header: what makes two runs the same. Periods
    are recorded only when there are some, so runs without them keep their params."""
    tile_params = None
    if tiles is not None:
        # Without an area the tiles are recorded as they always were, so runs started
        # before tiles could follow the pitch area still continue.
        tile_params = tiles.model_dump(exclude_none=True)
        if tiles.area is None:
            tile_params.pop("area_depth")
    params = {
        "stage": "detect",
        "detector": detector.model_dump(exclude={"device", "batch"}),
        "tiles": tile_params,
        "stride": stride,
        "start": start,
        "end": end,
    }
    if periods:
        params["periods"] = [list(p) for p in sorted(periods)]
    return params


def _grid_ranges(
    start: int, end: int, stride: int, first: int, allowed: list[tuple[int, int]] | None
) -> list[tuple[int, int]]:
    """Ranges to decode with ``stride``: frames ``start + k * stride`` from ``first`` on,
    below ``end``, inside ``allowed`` (None: everywhere). Each range starts on the grid."""
    spans = allowed if allowed is not None else [(start, end)]
    out = []
    for a, b in spans:
        a, b = max(a, first, start), min(b, end)
        if a >= b:
            continue
        a = start + -(-(a - start) // stride) * stride  # up to the next grid frame
        if a < b:
            out.append((a, b))
    return out


def _count(ranges: list[tuple[int, int]], stride: int) -> int:
    return sum(len(range(a, b, stride)) for a, b in ranges)


def output_for(
    video: str | os.PathLike[str],
    *,
    detector: DetectorSpec | None = None,
    tiles: TileSpec | None = None,
    stride: int = 1,
    view: View | None = None,
    periods: list[tuple[int, int]] | None = None,
) -> Path:
    """Where a whole-video detection run with these settings goes: the default analysis
    file if it is free or holds a run with the same settings (which then continues),
    else a file named after the settings (``<video>.tiles-s2.analysis.jsonl``), so that
    runs with other settings never collide."""
    from openpitch.core.schema.analysis import SUFFIX, read_header

    detector = detector or DetectorSpec()
    view = view or View()
    index = load_frame_index(video)
    default = default_analysis_path(video, index.content_hash or "", view.id)
    header = read_header(default) if default.exists() else None
    wanted = detect_params(detector, tiles, stride, 0, len(index), periods)
    if header is None and not default.exists():
        return default
    if header is not None and _same(header.params, wanted):
        return default
    tag = "whole" if tiles is None else "tiles-area" if tiles.area is not None else "tiles"
    tag += f"-s{stride}" if stride > 1 else ""
    tag += "-play" if periods else ""
    return default.with_name(default.name[: -len(SUFFIX)] + f".{tag}{SUFFIX}")


def _same(a: dict, b: dict) -> bool:
    import json

    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def detect_video(
    video: str | os.PathLike[str],
    output: str | os.PathLike[str] | None = None,
    *,
    detector: DetectorSpec | None = None,
    tiles: TileSpec | None = None,
    stride: int = 1,
    start: int = 0,
    end: int | None = None,
    view: View | None = None,
    periods: list[tuple[int, int]] | None = None,
    hwaccel: str | None = "auto",
    progress=None,
    cancel=None,
) -> DetectResult:
    """Detect objects in frames ``start, start + stride, ...`` below ``end`` of ``video``.

    ``periods``: playing time as pts spans (annotations ``period`` events); frames
    outside are skipped and not decoded. ``tiles`` None runs the detector on whole
    frames. ``output`` defaults to
    ``default_analysis_path`` (next to the video, or the user data directory). The
    header records the detector, tiling, stride and range, so a run only resumes a file
    written with the same settings.
    """
    from openpitch.core.jobs import checked_progress

    video = Path(video)
    detector = detector or DetectorSpec()
    view = view or View()
    if stride < 1:
        raise ValueError("stride must be at least 1")
    report = checked_progress(progress, cancel)
    report(0.0)

    index = load_frame_index(video)
    info = probe(video)
    n = len(index)
    end = n if end is None else min(end, n)
    if not 0 <= start < end:
        raise ValueError(f"empty frame range [{start}, {end}) for {n} frames")
    model = make_detector(detector)
    header = Header(
        models=[model.model_ref()],
        video=AnalysisVideo(
            content_hash=index.content_hash or "",
            path_hint=video.name,
            width=info.width,
            height=info.height,
            time_base=str(index.time_base),
            frame_count=n,
            fps_nominal=float(info.fps_nominal) if info.fps_nominal else None,
            codec=info.codec,
            pix_fmt=info.pix_fmt,
            color_range=info.color_range,
            color_space=info.color_space,
        ),
        view=view,
        params=detect_params(detector, tiles, stride, start, end, periods),
    )
    allowed = None
    if periods:
        from openpitch.core.schema.annotations import period_frames

        allowed = period_frames(index, periods)
    out = (
        Path(output)
        if output is not None
        else default_analysis_path(video, index.content_hash or "", view.id)
    )
    started = time.perf_counter()
    frames = detections = 0
    crop = view.crop
    with AnalysisWriter.open(out, header) as writer:
        resumed = writer.last_frame is not None
        first = start if writer.last_frame is None else writer.last_frame + stride
        todo = max(1, _count(_grid_ranges(start, end, stride, start, allowed), stride))
        ranges = _grid_ranges(start, end, stride, first, allowed)
        done_before = todo - _count(ranges, stride)
        if ranges:
            offset = (crop.x, crop.y) if crop is not None else (0, 0)
            stop = threading.Event()
            channels = getattr(model, "channels", "rgb")
            fmt = "bgr24" if channels == "bgr" else "rgb24"
            with VideoDecoder(video, index=index, format=fmt, hwaccel=hwaccel) as decoder:
                pending: list = []
                source = _decode_ahead(decoder, ranges, stride, stop)
                try:
                    for decoded in itertools.chain(source, [None]):  # None: flush
                        if decoded is not None:
                            pending.append(decoded)
                            if len(pending) < FRAMES_PER_CALL:
                                continue
                        if not pending:
                            break
                        images = [d.image for d in pending]
                        if crop is not None:
                            images = [
                                im[crop.y : crop.y + crop.h, crop.x : crop.x + crop.w]
                                for im in images
                            ]
                        for d, det in zip(
                            pending, detect_frames(images, model, tiles, offset), strict=True
                        ):
                            record = Frame(frame=d.frame, pts=d.pts, detections=_records(det))
                            writer.write(record)
                            frames += 1
                            detections += len(det)
                            report((done_before + frames) / todo)
                        pending = []
                finally:
                    # Stop and join the decode thread before the decoder closes: closing
                    # it under a running decode crashes.
                    stop.set()
                    source.close()
    report(1.0)
    return DetectResult(
        output=str(out),
        frames=frames,
        detections=detections,
        resumed=resumed,
        seconds=time.perf_counter() - started,
    )
