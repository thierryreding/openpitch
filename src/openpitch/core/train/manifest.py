# SPDX-License-Identifier: GPL-3.0-or-later
"""The training set: what to train on, as a manifest (docs/decisions/0027).

``build_set(videos, hold_out)`` reads each video's tracked analysis, labels file and
playing time, and lists the tiles to train on:

- **Positives**: hand labels (``manual``, ``verified``) of frames done for the ball, and
  the tracker's chosen ball (a ball with a track id) from ``conf``, not interpolated,
  inside the playing time, at most ``per_second`` frames a second (the first one of
  each slot of ``1 / per_second`` seconds, so they spread over the game).
- **Negatives**: frames done for the ball without a ball (a tile around the ball the
  tracker or the detector thought it saw there, else around the pitch), and candidates
  a person rejected (``verdict: not``).
- **People** in every tile: the base model's own person detections from ``person_conf``
  in that frame (the analysis is the base model's), so the model does not forget them.
- **Scale**: a share (``shrink``) of the tracker's positives with a ball larger than the
  far side's ball are cut from a larger region, scaled down to the tile size, so that
  their ball is about the far side's size. The far side's size is the lower quartile of
  the chosen balls' sizes of that video.

Hand labels win: a frame with hand labels gives no tracker positive. Held-out videos
give only their hand-labeled frames, as the validation split; they are scored after
training (``openpitch.core.train.run``).

Every item names its video by fingerprint and holds its tile as a region of the source
frame and its boxes in source pixels, with where each came from. The manifest holds no
pictures and no file names.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from collections import Counter
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from openpitch import __version__

BALL = "ball"
PERSON = "person"
SCHEMA_VERSION = 0

BoxSource = Literal["manual", "verified", "tracker", "base"]


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


class SetSettings(BaseModel):
    """How a training set is chosen. Recorded in its manifest."""

    model_config = ConfigDict(frozen=True)

    #: The tracker's chosen ball counts from this confidence.
    conf: float = 0.35
    #: At most this many tracker positives per second of play.
    per_second: float = 1.0
    #: People of the base model from this confidence are labeled as people.
    person_conf: float = 0.5
    #: Tile size in output pixels (the detector's tile size, 0007 and tiling).
    tile: int = 1280
    #: Share of the tracker's positives with a ball larger than the far side's that are
    #: scaled down to it.
    shrink: float = 0.5
    #: A tile keeps a box cut by its edge when at least this share of it is inside.
    min_visible: float = 0.25


class Box(BaseModel):
    model_config = ConfigDict(frozen=True)

    cls: str
    #: ``[x1, y1, x2, y2]`` in source pixels.
    bbox: tuple[float, float, float, float]
    source: BoxSource


class Item(BaseModel):
    """One tile to train on."""

    model_config = ConfigDict(frozen=True)

    type: Literal["item"] = "item"
    content_hash: str
    frame: int
    pts: int
    #: The region of the source frame ``[x1, y1, x2, y2]`` (square unless the frame is
    #: smaller), scaled to ``SetSettings.tile`` pixels.
    region: tuple[int, int, int, int]
    kind: Literal["positive", "negative"]
    #: What made it: ``manual``/``verified`` (a hand label), ``tracker``, ``no_ball`` (a
    #: frame done without a ball), ``rejected`` (a candidate a person rejected),
    #: ``spare`` (a ball not in play, labeled: a ball for the detector).
    reason: Literal["manual", "verified", "spare", "tracker", "no_ball", "rejected"]
    split: Literal["train", "val"]
    #: Cut from a larger region, so that the ball is the far side's size.
    shrunk: bool = Field(default=False, exclude_if=lambda v: not v)
    boxes: list[Box] = []


class CameraRef(BaseModel):
    """What camera made a video, without what identifies the unit (0022)."""

    model_config = ConfigDict(frozen=True)

    model: str | None = None
    fov: str | None = None
    stabilization: bool | None = None
    width: int
    height: int


class ExposureRange(BaseModel):
    """How a recording, or the recordings of a set, were exposed (DJI cameras):
    ranges, and the settings that changed (auto exposure)."""

    model_config = ConfigDict(frozen=True)

    iso: tuple[float, float] | None = None
    #: Fastest and slowest, as ``"1/n"``.
    shutter: tuple[str, str] | None = None
    wb_kelvin: tuple[int, int] | None = None
    changing: list[str] = []

    @classmethod
    def merge(cls, ranges: list[ExposureRange]) -> ExposureRange | None:
        if not ranges:
            return None

        def span(values, key=None):
            values = [v for r in values if r is not None for v in r]
            return (min(values, key=key), max(values, key=key)) if values else None

        shutter = span([r.shutter for r in ranges], key=Fraction)
        return cls(
            iso=span([r.iso for r in ranges]),
            shutter=shutter,
            wb_kelvin=span([r.wb_kelvin for r in ranges]),
            changing=sorted({c for r in ranges for c in r.changing}),
        )


class VideoEntry(BaseModel):
    model_config = ConfigDict(frozen=True)

    content_hash: str
    role: Literal["train", "hold_out"]
    camera: CameraRef
    #: The analysis's detector (the base model the people come from).
    detector: str | None = None
    #: Counts of items by reason.
    counts: dict[str, int] = {}
    #: The far side's ball size used for scaling (source pixels).
    far_ball: float | None = None
    exposure: ExposureRange | None = None
    notes: list[str] = []


class ManifestHeader(BaseModel):
    type: Literal["header"] = "header"
    kind: Literal["training-set"] = "training-set"
    schema_version: int = SCHEMA_VERSION
    created_at: str = Field(default_factory=_now)
    openpitch_version: str = __version__
    settings: SetSettings
    videos: list[VideoEntry]


class TrainingSet(BaseModel):
    header: ManifestHeader
    items: list[Item]

    @property
    def digest(self) -> str:
        """Of the items and settings (not of when it was made)."""
        h = hashlib.sha256(self.header.settings.model_dump_json().encode())
        for item in self.items:
            h.update(item.model_dump_json().encode())
        return h.hexdigest()[:16]

    def counts(self) -> dict[str, int]:
        return dict(Counter(f"{i.split}:{i.reason}" for i in self.items))

    def summary(self) -> dict:
        """Counts by source and split, over the set and per video."""
        by_split = Counter(i.split for i in self.items)
        return {
            "items": len(self.items),
            "train": by_split["train"],
            "val": by_split["val"],
            "by_reason": dict(Counter(i.reason for i in self.items)),
            "shrunk": sum(i.shrunk for i in self.items),
            "balls": sum(b.cls == BALL for i in self.items for b in i.boxes),
            "people": sum(b.cls == PERSON for i in self.items for b in i.boxes),
            "videos": [v.model_dump() for v in self.header.videos],
        }


def training_dir() -> Path:
    from openpitch.core.datadir import data_dir

    return data_dir() / "training"


def save_set(ts: TrainingSet, path: str | os.PathLike[str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(ts.header.model_dump_json() + "\n")
        for item in ts.items:
            f.write(item.model_dump_json() + "\n")
    tmp.replace(path)
    return path


def load_set(path: str | os.PathLike[str]) -> TrainingSet:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"{path}: empty")
    header = ManifestHeader.model_validate_json(lines[0])
    if header.schema_version > SCHEMA_VERSION:
        raise ValueError(f"{path}: a newer training set than this OpenPitch reads")
    return TrainingSet(
        header=header, items=[Item.model_validate_json(x) for x in lines[1:] if x.strip()]
    )


# -- building -----------------------------------------------------------------------------


class SetError(ValueError):
    pass


def tracked_analysis(video: Path, content_hash: str) -> Path:
    """The video's tracked analysis (with a chosen ball): the newest one by header."""
    from openpitch.core.schema.analysis import find_analyses, read_header

    found = []
    for path in find_analyses(video, content_hash):
        header = read_header(path)
        if header is not None and header.params.get("stage") == "track":
            found.append((header.created_at or "", path))
    if not found:
        raise SetError(f"{video.name}: no tracked analysis (run Track players first)")
    return max(found)[1]


def _camera(video: Path, width: int, height: int) -> CameraRef:
    try:
        from openpitch.core.video.dji import read_header

        header = read_header(video)
    except Exception:  # unreadable metadata is no metadata
        header = None
    return CameraRef(
        model=header.model if header else None,
        fov=header.fov if header else None,
        stabilization=header.stabilization if header else None,
        width=width,
        height=height,
    )


def _exposure(video: Path) -> ExposureRange | None:
    try:
        from openpitch.core.video.dji import exposure_summary

        e = exposure_summary(video)
    except Exception:  # unreadable metadata is no metadata
        return None
    if e is None:
        return None
    return ExposureRange(iso=e.iso, shutter=e.shutter, wb_kelvin=e.wb_kelvin, changing=e.changing)


def _rng(content_hash: str, frame: int, salt: str = "") -> np.random.Generator:
    seed = int.from_bytes(hashlib.sha256(f"{content_hash}:{frame}:{salt}".encode()).digest()[:8])
    return np.random.default_rng(seed)


def place(
    center: tuple[float, float],
    side: int,
    width: int,
    height: int,
    rng: np.random.Generator,
) -> tuple[int, int, int, int]:
    """A square region of ``side`` pixels (at most the frame's smaller side) holding
    ``center``, placed at a random offset (so the ball is not always in the middle)
    and kept inside the frame."""
    side_x, side_y = min(side, width), min(side, height)
    u, v = rng.uniform(0.2, 0.8, 2)
    x1 = int(round(center[0] - u * side_x))
    y1 = int(round(center[1] - v * side_y))
    x1 = min(max(0, x1), width - side_x)
    y1 = min(max(0, y1), height - side_y)
    return x1, y1, x1 + side_x, y1 + side_y


def _center(bbox) -> tuple[float, float]:
    return (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2


def _size(bbox) -> float:
    return max(bbox[2] - bbox[0], bbox[3] - bbox[1])


def _inside(bbox, region, min_visible: float) -> bool:
    x1, y1, x2, y2 = bbox
    ix = max(0.0, min(x2, region[2]) - max(x1, region[0]))
    iy = max(0.0, min(y2, region[3]) - max(y1, region[1]))
    area = (x2 - x1) * (y2 - y1)
    return area > 0 and ix * iy >= min_visible * area


class _FrameInfo:
    __slots__ = ("pts", "people", "chosen", "candidates")

    def __init__(self, pts: int) -> None:
        self.pts = pts
        self.people: list[tuple[float, float, float, float]] = []
        self.chosen = None  # the chosen ball's bbox
        self.candidates: list[tuple[float, tuple[float, float, float, float]]] = []


def _scan(
    analysis: Path,
    wanted: set[int],
    settings: SetSettings,
    periods,
    time_base: Fraction,
    per_second: float,
    cancel: Callable[[], None] | None = None,
    near: set[int] | frozenset[int] = frozenset(),
):
    """One pass over the analysis: the frames in ``wanted`` and ``near``, and the tracker's
    positives (one per slot of ``1 / per_second`` seconds) with their people."""
    from openpitch.core.schema.analysis import Frame, iter_records
    from openpitch.core.schema.annotations import in_periods

    frames: dict[int, _FrameInfo] = {}
    tracker: list[int] = []
    slots: set[int] = set()
    sizes: list[float] = []
    for n, record in enumerate(iter_records(analysis)):
        if not isinstance(record, Frame):
            continue
        if cancel is not None and n % 2000 == 0:
            cancel()
        chosen = None
        for d in record.detections:
            if d.cls == BALL and d.track_id is not None and not d.interpolated:
                chosen = d
                break
        take = False
        if (
            chosen is not None
            and chosen.conf >= settings.conf
            and in_periods(record.pts, periods)
            and per_second > 0
            and record.frame not in wanted  # hand labels win
        ):
            sizes.append(_size(chosen.bbox))
            slot = int(float(record.pts * time_base) * per_second)
            if slot not in slots:
                slots.add(slot)
                take = True
        if not (take or record.frame in wanted or record.frame in near):
            continue
        info = _FrameInfo(record.pts)
        info.people = [
            d.bbox for d in record.detections if d.cls == PERSON and d.conf >= settings.person_conf
        ]
        info.chosen = chosen.bbox if chosen is not None else None
        info.candidates = sorted(
            ((d.conf, d.bbox) for d in record.detections if d.cls == BALL and not d.interpolated),
            reverse=True,
        )
        frames[record.frame] = info
        if take:
            tracker.append(record.frame)
    return frames, tracker, sizes


def _borrow(frames: dict[int, _FrameInfo], frame: int, pts: int | None) -> _FrameInfo | None:
    """The people of ``frame`` from an analyzed neighbour, for a frame the analysis skipped."""
    if pts is None:
        return None
    for near in (frame - 1, frame + 1):
        other = frames.get(near)
        if other is not None:
            info = _FrameInfo(pts)
            info.people = other.people
            info.chosen = other.chosen
            info.candidates = other.candidates
            return info
    return None


def _video_items(
    video: Path,
    role: Literal["train", "hold_out"],
    settings: SetSettings,
    cancel: Callable[[], None] | None = None,
) -> tuple[VideoEntry, list[Item]]:
    from openpitch.core.schema.analysis import read_header
    from openpitch.core.schema.annotations import find_annotations, periods_of
    from openpitch.core.schema.labels import SPARE, Labels, find_labels
    from openpitch.core.video import load_frame_index

    index = load_frame_index(video)
    content_hash = index.content_hash
    assert content_hash is not None
    analysis = tracked_analysis(video, content_hash)
    header = read_header(analysis)
    assert header is not None
    width, height = header.video.width, header.video.height
    time_base = Fraction(header.video.time_base)
    periods = periods_of(content_hash, video)
    notes: list[str] = []
    if not periods:
        notes.append("no playing time marked: the whole video counts")
    labels_path = find_labels(content_hash, video)
    labels = Labels.load(labels_path) if labels_path is not None else None
    done = set(labels.done_frames(BALL)) if labels is not None else set()
    rejected: dict[int, list] = {}
    labeled: dict[int, list] = {}
    spares: set[int] = set()
    if labels is not None:
        for label in labels.labels:
            if label.cls == SPARE and label.verdict == "object":
                # A ball, though not in play: the detector should find it.
                labeled.setdefault(label.frame, []).append(label)
                spares.add(label.frame)
                continue
            if label.cls != BALL:
                continue
            if label.verdict == "not":
                rejected.setdefault(label.frame, []).append(label)
            elif label.frame in done:
                labeled.setdefault(label.frame, []).append(label)
    hand_frames = done | set(rejected) | spares
    area_box = None
    annotations_path = find_annotations(content_hash, video)
    if annotations_path is not None:
        from openpitch.core.schema.annotations import Annotations

        view = Annotations.load(annotations_path).view()
        if view is not None and view.area:
            pts = np.asarray(view.area, np.float64)
            area_box = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())

    per_second = settings.per_second if role == "train" else 0.0
    # A strided analysis skips frames, and a hand label may fall on one: its people are
    # then taken from a neighbouring analyzed frame (one frame away, so a few pixels).
    near = {f + d for f in hand_frames for d in (-1, 1)}
    frames, tracker, sizes = _scan(
        analysis, hand_frames, settings, periods, time_base, per_second, cancel, near - hand_frames
    )
    far_ball = float(np.percentile(sizes, 25)) if sizes else None
    split: Literal["train", "val"] = "train" if role == "train" else "val"
    items: list[Item] = []
    missing = 0
    borrowed = 0

    def people_in(info: _FrameInfo, region) -> list[Box]:
        return [
            Box(cls=PERSON, bbox=b, source="base")
            for b in info.people
            if _inside(b, region, settings.min_visible)
        ]

    def item(frame, info, region, reason, balls, shrunk=False) -> Item:
        inside = [b for b in balls if _inside(b.bbox, region, settings.min_visible)]
        return Item(
            content_hash=content_hash,
            frame=frame,
            pts=info.pts,
            region=region,
            kind="positive" if inside else "negative",
            reason=reason,
            split=split,
            shrunk=shrunk,
            boxes=[*inside, *people_in(info, region)],
        )

    for frame in sorted(hand_frames):
        info = frames.get(frame)
        if info is None:
            info = _borrow(frames, frame, index.pts_of(frame) if 0 <= frame < len(index) else None)
            if info is None:
                missing += 1
                continue
            borrowed += 1
        rng = _rng(content_hash, frame)
        balls = [
            Box(cls=BALL, bbox=label.bbox, source=label.source) for label in labeled.get(frame, [])
        ]
        kinds = [
            "spare" if label.cls == SPARE else label.source for label in labeled.get(frame, [])
        ]
        for label, reason in zip(balls, kinds, strict=True):
            region = place(_center(label.bbox), settings.tile, width, height, rng)
            items.append(item(frame, info, region, reason, balls))
        if frame in done and not balls:
            if info.chosen is not None:
                at = _center(info.chosen)
            elif info.candidates:
                at = _center(info.candidates[0][1])
            elif area_box is not None:
                at = ((area_box[0] + area_box[2]) / 2, area_box[1])
            else:
                at = (width / 2, height / 2)
            region = place(at, settings.tile, width, height, rng)
            items.append(item(frame, info, region, "no_ball", []))
        for label in rejected.get(frame, []):
            region = place(label.center, settings.tile, width, height, rng)
            items.append(item(frame, info, region, "rejected", balls))
    if borrowed:
        notes.append(f"{borrowed} labeled frames not analyzed: people from the next frame")
    if missing:
        notes.append(f"{missing} labeled frames are not in the analysis: left out")

    for frame in tracker:
        if frame in hand_frames:
            continue
        info = frames[frame]
        rng = _rng(content_hash, frame)
        ball = Box(cls=BALL, bbox=info.chosen, source="tracker")
        side, shrunk = settings.tile, False
        size = _size(info.chosen)
        if far_ball and size > 1.5 * far_ball and rng.uniform() < settings.shrink:
            scale = min(size / far_ball, min(width, height) / settings.tile)
            if scale > 1.2:
                side, shrunk = int(round(settings.tile * scale)), True
        region = place(_center(info.chosen), side, width, height, rng)
        items.append(item(frame, info, region, "tracker", [ball], shrunk))

    entry = VideoEntry(
        content_hash=content_hash,
        role=role,
        camera=_camera(video, width, height),
        detector=next((m.name for m in header.models if m.role == "detector"), None),
        counts=dict(Counter(i.reason for i in items)),
        far_ball=far_ball,
        exposure=_exposure(video),
        notes=notes,
    )
    return entry, items


def build_set(
    videos: list[str | os.PathLike[str]],
    hold_out: list[str | os.PathLike[str]] = (),  # type: ignore[assignment]
    settings: SetSettings | None = None,
    *,
    progress: Callable[[float], None] | None = None,
    cancel=None,
) -> TrainingSet:
    """The training set of ``videos``, with ``hold_out`` as the validation split (a
    job: ``progress``, ``cancel``)."""
    from openpitch.core.jobs import checked_progress

    settings = settings or SetSettings()
    report = checked_progress(progress, cancel)
    check = cancel.check if cancel is not None else None
    jobs = [(Path(v), "train") for v in videos] + [(Path(v), "hold_out") for v in hold_out]
    if not any(role == "train" for _, role in jobs):
        raise SetError("no videos to train on")
    entries: list[VideoEntry] = []
    items: list[Item] = []
    seen: set[str] = set()
    for n, (video, role) in enumerate(jobs):
        entry, its = _video_items(video, role, settings, check)  # type: ignore[arg-type]
        if entry.content_hash in seen:
            raise SetError(f"{video.name}: given twice (or as both training and held out)")
        seen.add(entry.content_hash)
        entries.append(entry)
        items.extend(its)
        report((n + 1) / len(jobs))
    header = ManifestHeader(settings=settings, videos=entries)
    return TrainingSet(header=header, items=items)


def manifest_json(ts: TrainingSet) -> str:
    return json.dumps(ts.summary(), indent=2)
