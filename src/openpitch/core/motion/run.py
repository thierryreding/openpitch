# SPDX-License-Identifier: GPL-3.0-or-later
"""The motion stage: measure how a static camera moved, frame by frame, and write the
video's motion file (``openpitch.core.schema.motion``). A job (``openpitch.core.jobs``):
progress, cancel, and a run with the same settings continues where it stopped.

Frames come from the preview proxy when the video has one (the camera's LRF: 960 px
wide, H.264, fast to decode), else from the original scaled to ``work_width``. People
are masked out with the boxes of the video's detection run, if there is one.

The first frame is the reference: the picture the pitch area is drawn on. Each frame is
matched to the reference directly. When that fails (the camera was knocked or re-aimed
too far, the light changed too much), the frame becomes a new reference, related to the
previous one through the last frame that still matched, if it can be.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from openpitch.core.motion import STILL_PX, displacement

#: A match fitting worse than this (work pixels, median) does not count.
MAX_ERROR = 2.0


class MotionResult(BaseModel):
    output: str
    #: Frames measured in this run, frames that moved by a pixel or more, references.
    frames: int
    moved: int
    references: int
    #: The largest corner displacement measured (source pixels).
    max_displacement: float
    seconds: float
    resumed: bool = False

    @property
    def fps(self) -> float:
        return self.frames / self.seconds if self.seconds else 0.0


def _gray(image: np.ndarray) -> np.ndarray:
    rgb = image.astype(np.float32)
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.uint8)


def _people(video: Path, content_hash: str) -> Iterator:
    """The detection run's records of ``video``, if it has one (people masks)."""
    from openpitch.core.schema.analysis import Frame, find_analyses, iter_records, read_header

    for path in find_analyses(video, content_hash):
        header = read_header(path)
        if header is not None and header.params.get("stage") == "detect":
            for record in iter_records(path):
                if isinstance(record, Frame):
                    yield record
            return


class _PeopleAt:
    """Person boxes of the detection frame at or just before a frame (records in order)."""

    def __init__(self, records: Iterator) -> None:
        self._records = records
        self._current = None
        self._next = next(records, None)

    def at(self, frame: int, within: int) -> np.ndarray:
        while self._next is not None and self._next.frame <= frame:
            self._current, self._next = self._next, next(self._records, None)
        c = self._current
        if c is None or frame - c.frame > within:
            return np.zeros((0, 4))
        boxes = [d.bbox for d in c.detections if d.cls != "ball"]
        return np.array(boxes, np.float64).reshape(-1, 4)


def motion_video(
    video: str | os.PathLike[str],
    output: str | os.PathLike[str] | None = None,
    *,
    method: str = "sift",
    stride: int = 2,
    work_width: int = 960,
    start: int = 0,
    end: int | None = None,
    use_proxy: bool = True,
    progress=None,
    cancel=None,
) -> MotionResult:
    """Measure the camera motion of ``video`` (see the module docstring)."""
    from openpitch.core.jobs import checked_progress
    from openpitch.core.motion.estimate import Estimator, people_mask
    from openpitch.core.schema.analysis import AnalysisVideo
    from openpitch.core.schema.motion import (
        Header,
        Motion,
        MotionWriter,
        Reference,
        default_motion_path,
        iter_records,
    )
    from openpitch.core.video import VideoDecoder, load_frame_index, probe
    from openpitch.core.video.proxy import find_proxy

    report = checked_progress(progress, cancel)
    report(0.0)
    video = Path(video)
    index = load_frame_index(video)
    info = probe(video)
    end = len(index) if end is None else min(end, len(index))
    proxy = find_proxy(video, index) if use_proxy else None
    src_w, src_h = info.width, info.height
    if proxy is not None:
        p_info = probe(proxy.path)
        work = (p_info.width, p_info.height)
    else:
        work = (work_width, max(2, round(src_h * work_width / src_w / 2) * 2))
    # Source = S . work.
    s = np.diag([src_w / work[0], src_h / work[1], 1.0])
    s_inv = np.linalg.inv(s)

    header = Header(
        video=AnalysisVideo(
            content_hash=index.content_hash or "",
            path_hint=video.name,
            width=src_w,
            height=src_h,
            time_base=str(index.time_base),
            frame_count=len(index),
            fps_nominal=float(info.fps_nominal) if info.fps_nominal else None,
        ),
        params={
            "method": method,
            "stride": stride,
            "start": start,
            "end": end,
            "source": "proxy" if proxy is not None else f"original/{work[0]}",
        },
    )
    out = (
        Path(output) if output is not None else default_motion_path(video, index.content_hash or "")
    )
    estimator = Estimator(method)
    people = _PeopleAt(_people(video, index.content_hash or ""))
    started = time.perf_counter()
    frames = moved = 0
    largest = 0.0
    wanted = range(start, end, stride)

    if proxy is not None:
        decoder = VideoDecoder(proxy.path, index=proxy.index, forward_slack=64)

        def picture(f: int) -> np.ndarray:
            return decoder.decode_frame(proxy.to_proxy(f)).image
    else:
        decoder = VideoDecoder(video, index=index, size=work, forward_slack=64)

        def picture(f: int) -> np.ndarray:
            return decoder.decode_frame(f).image

    def masked(f: int) -> tuple[np.ndarray, np.ndarray]:
        gray = _gray(picture(f))
        boxes = people.at(f, within=2 * stride)
        return gray, people_mask(gray.shape, boxes, 1 / s[0, 0])

    with decoder, MotionWriter.open(out, header) as writer:
        resumed = writer.last_frame is not None
        to_ref = np.eye(3)  # the current reference -> the first one (source pixels)
        last_good = None  # (features, frame -> first reference) of the last matched frame
        if resumed:
            # Rebuild the current reference's features from its frame.
            refs = [r for r in iter_records(out) if isinstance(r, Reference)]
            ref = refs[-1]
            gray, mask = masked(ref.frame)
            estimator.set_reference(gray, mask)
            wanted = range(writer.last_frame + stride, end, stride)
        for f in wanted:
            gray, mask = masked(f)
            pts = index.pts_of(f)
            feats = estimator.features(gray, mask)
            if not estimator.has_reference:
                estimator.set_reference_features(feats)
                writer.write(Reference(id=writer.references, frame=f, pts=pts))
                writer.write(Motion(frame=f, pts=pts))
                last_good = (feats, np.eye(3))
                frames += 1
                continue
            found = estimator.match(feats, estimator.reference)
            if found is not None and found.error <= MAX_ERROR:
                h = s @ found.h @ s_inv
                h /= h[2, 2]
                d = displacement(h, src_w, src_h)
                largest = max(largest, d)
                if d >= STILL_PX:
                    moved += 1
                writer.write(
                    Motion(
                        frame=f,
                        pts=pts,
                        h=list(h.ravel()) if d >= STILL_PX else None,
                        error=found.error * s[0, 0],
                    )
                )
                last_good = (feats, to_ref @ h)
            else:
                # Lost the reference: this frame becomes the next one, related to the
                # previous reference through the last frame that matched, if possible.
                link = None
                if last_good is not None:
                    step = estimator.match(feats, last_good[0])
                    if step is not None and step.error <= MAX_ERROR:
                        h_step = s @ step.h @ s_inv
                        link = last_good[1] @ h_step
                        link /= link[2, 2]
                to_previous = None
                if link is not None:
                    to_previous = np.linalg.inv(to_ref) @ link
                    to_ref = link
                else:
                    to_ref = np.eye(3)
                estimator.set_reference_features(feats)
                writer.write(
                    Reference(
                        id=writer.references,
                        frame=f,
                        pts=pts,
                        to_previous=None if to_previous is None else list(to_previous.ravel()),
                    )
                )
                writer.write(Motion(frame=f, pts=pts))
                last_good = (feats, to_ref)
            frames += 1
            report((f - start + 1) / max(1, end - start))
        references = writer.references
    report(1.0)
    return MotionResult(
        output=str(out),
        frames=frames,
        moved=moved,
        references=references,
        max_displacement=largest,
        seconds=time.perf_counter() - started,
        resumed=resumed,
    )
