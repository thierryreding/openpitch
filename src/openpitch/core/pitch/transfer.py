# SPDX-License-Identifier: GPL-3.0-or-later
"""Taking the pitch area over from another recording of the same camera setup.

A camera that is stopped and started again (a mast lowered at half-time to change
batteries, then raised) comes back aimed a little differently, and the next recording
would need its pitch area drawn again. Instead, the two recordings' pictures are matched
on the static background (``openpitch.core.motion.estimate``, OpenCV), and the area is
mapped through the homography between them. The area lies on the ground, and points of
one plane map exactly through a homography between two views, even if the camera moved
a little; boards and fences behind the pitch make the match a close approximation.

Each recording's picture is its reference: the frame of the first reference of its
motion file if it has one (that is the picture its area is stored in), else a few
frames of the playing time (or the middle of the video), of which the best matching
pair counts. People are masked out with the detections of the video's detection run,
if one covers the frame.

The result says how well the pictures matched (matched background points, the share
that fit, the median error), so that a poor match (another pitch, another camera
position) is refused rather than silently giving a wrong area.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from openpitch.core.motion import apply

#: A transfer is trusted with at least this many matched background points...
MIN_INLIERS = 60
#: ...and a median error up to this, in source pixels per 1000 px of picture width.
MAX_ERROR = 2.5
#: Frames tried per recording when it has no motion file.
TRIES = 3


class AreaTransfer(BaseModel):
    #: The area in the target recording (source pixels of its reference picture).
    area: list[tuple[float, float]]
    #: Source picture -> target picture (source pixels), row-major.
    h: list[float]
    #: Matched background points that fit, their share of the target picture's
    #: features, the median reprojection error (source pixels).
    inliers: int
    share: float
    error: float
    #: The frames matched.
    source_frame: int
    target_frame: int
    #: Whether the match is good enough to use without asking.
    ok: bool


def _reference_frames(video: Path, index) -> tuple[list[int], bool]:
    """Frames to match for ``video``, and whether they are fixed by a motion file."""
    from openpitch.core.schema.annotations import period_frames, periods_of
    from openpitch.core.schema.motion import Reference, find_motion, iter_records

    motion = find_motion(index.content_hash or "", video)
    if motion is not None:
        for record in iter_records(motion):
            if isinstance(record, Reference) and record.id == 0:
                return [record.frame], True
    ranges = period_frames(index, periods_of(index.content_hash or "", video))
    if not ranges:
        ranges = [(len(index) // 5, max(len(index) // 5 + 1, 4 * len(index) // 5))]
    a, b = ranges[0]
    return [int(a + (b - a) * k / (TRIES + 1)) for k in range(1, TRIES + 1)], False


def _people(video: Path, content_hash: str, frames: list[int]) -> dict[int, np.ndarray]:
    """Person boxes at (or within a few frames before) ``frames``, from the video's
    detection run, read cheaply: only lines near the wanted frames are parsed."""
    from openpitch.core.schema.analysis import find_analyses, read_header

    out: dict[int, np.ndarray] = {}
    wanted = sorted(frames)
    for path in find_analyses(video, content_hash):
        header = read_header(path)
        if header is None or header.params.get("stage") != "detect":
            continue
        stride = int(header.params.get("stride", 1) or 1)
        with Path(path).open("rb") as f:
            for line in f:
                if b'"type":"frame"' not in line[:40] and b'"type": "frame"' not in line[:40]:
                    continue
                record = json.loads(line)
                for want in wanted:
                    if want - stride < record["frame"] <= want:
                        boxes = [d["bbox"] for d in record["detections"] if d["cls"] != "ball"]
                        out[want] = np.array(boxes, np.float64).reshape(-1, 4)
                if record["frame"] >= wanted[-1]:
                    return out
        return out
    return out


class _Pictures:
    """Work-size grayscale pictures of a video's frames (proxy if there is one)."""

    def __init__(self, video: Path, index, work_width: int) -> None:
        from openpitch.core.video import VideoDecoder, probe
        from openpitch.core.video.proxy import find_proxy

        info = probe(video)
        self.size = (info.width, info.height)
        self.proxy = find_proxy(video, index)
        if self.proxy is not None:
            p = probe(self.proxy.path)
            self.work = (p.width, p.height)
            self.decoder = VideoDecoder(self.proxy.path, index=self.proxy.index)
        else:
            w = work_width
            self.work = (w, max(2, round(info.height * w / info.width / 2) * 2))
            self.decoder = VideoDecoder(video, index=index, size=self.work)
        #: Source pixels = scale . work pixels.
        self.scale = np.diag([self.size[0] / self.work[0], self.size[1] / self.work[1], 1.0])

    def gray(self, frame: int) -> np.ndarray:
        f = self.proxy.to_proxy(frame) if self.proxy is not None else frame
        rgb = self.decoder.decode_frame(f).image.astype(np.float32)
        return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.uint8)

    def close(self) -> None:
        self.decoder.close()


def transfer_area(
    source: str | os.PathLike[str],
    target: str | os.PathLike[str],
    *,
    area: list[tuple[float, float]] | None = None,
    method: str = "sift",
    work_width: int = 960,
    progress=None,
    cancel=None,
) -> AreaTransfer:
    """Map the pitch area of ``source`` (its saved area, or ``area``) into the picture
    of ``target`` (see the module docstring). A job (``openpitch.core.jobs``)."""
    from openpitch.core.jobs import checked_progress
    from openpitch.core.motion.estimate import Estimator, people_mask
    from openpitch.core.schema.annotations import pitch_area
    from openpitch.core.video import load_frame_index

    report = checked_progress(progress, cancel)
    report(0.0)
    source, target = Path(source), Path(target)
    s_index, t_index = load_frame_index(source), load_frame_index(target)
    if area is None:
        area = pitch_area(s_index.content_hash or "", source)
    if not area:
        raise ValueError(f"{source.name} has no pitch area")
    s_frames, _ = _reference_frames(source, s_index)
    t_frames, _ = _reference_frames(target, t_index)
    estimator = Estimator(method)
    best = None
    pictures = []
    try:
        features = []
        for video, index, frames in ((source, s_index, s_frames), (target, t_index, t_frames)):
            pics = _Pictures(video, index, work_width)
            pictures.append(pics)
            people = _people(video, index.content_hash or "", frames)
            per = []
            for f in frames:
                gray = pics.gray(f)
                boxes = people.get(f, np.zeros((0, 4)))
                mask = people_mask(gray.shape, boxes, 1 / pics.scale[0, 0])
                per.append((f, estimator.features(gray, mask)))
            features.append(per)
            report(0.4 * len(pictures))
        s_pics, t_pics = pictures
        for sf, s_feats in features[0]:
            for tf, t_feats in features[1]:
                estimator.size = t_pics.work
                found = estimator.match(t_feats, s_feats)  # target -> source, work pixels
                if found is None:
                    continue
                kp, _ = t_feats
                share = found.inliers / max(1, len(kp))
                if best is None or found.inliers > best[0].inliers:
                    best = (found, sf, tf, share)
    finally:
        for pics in pictures:
            pics.close()
    report(0.9)
    if best is None:
        raise ValueError(
            f"the pictures of {source.name} and {target.name} do not match:"
            " another pitch or camera position?"
        )
    found, sf, tf, share = best
    # Target source pixels -> source source pixels, then inverted: source -> target.
    t2s = s_pics.scale @ found.h @ np.linalg.inv(t_pics.scale)
    s2t = np.linalg.inv(t2s)
    s2t /= s2t[2, 2]
    mapped = apply(s2t, np.asarray(area, np.float64))
    width = s_pics.size[0]
    # The fit's error is measured in the source picture.
    error = float(found.error * s_pics.scale[0, 0])
    ok = found.inliers >= MIN_INLIERS and error <= MAX_ERROR * width / 1000
    report(1.0)
    return AreaTransfer(
        area=[(round(float(x), 1), round(float(y), 1)) for x, y in mapped],
        h=[float(v) for v in s2t.ravel()],
        inliers=found.inliers,
        share=round(share, 3),
        error=round(error, 2),
        source_frame=sf,
        target_frame=tf,
        ok=bool(ok),
    )


def area_source(source: str | os.PathLike[str], transfer: AreaTransfer):
    """The ``area_from`` record of an area taken from ``source``."""
    from openpitch.core.schema.annotations import AreaSource
    from openpitch.core.video import load_frame_index

    source = Path(source)
    return AreaSource(
        content_hash=load_frame_index(source).content_hash or "",
        path_hint=source.name,
        inliers=transfer.inliers,
        error=transfer.error,
    )


def save_area(target: str | os.PathLike[str], area, area_from=None) -> Path:
    """Save ``area`` as the pitch area of ``target`` (its annotations file); returns the
    file. Keeps the view's label."""
    from openpitch.core.schema.analysis import DEFAULT_VIEW
    from openpitch.core.schema.annotations import View, open_for_video
    from openpitch.core.video import load_frame_index

    target = Path(target)
    annotations = open_for_video(target, load_frame_index(target))
    old = annotations.view(DEFAULT_VIEW)
    annotations.put_view(
        View(
            id=DEFAULT_VIEW,
            label=old.label if old is not None else None,
            area=area,
            area_from=area_from,
        )
    )
    return annotations.path
