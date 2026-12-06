# SPDX-License-Identifier: GPL-3.0-or-later
"""Data packs: a game's data, small, for sharing (docs/decisions/0029).

A pack (``.opk``) holds what a viewer of a game needs: the annotations as they are, the
tracked detections of the tracks file and the colour samples of those detections. It
is a ZIP file of LZMA-compressed members, readable with Python's standard library:

- ``manifest.json``: ``format`` ("openpitch-pack"), ``version``, ``video`` (the video
  it belongs to, ``{content_hash, path_hint, time_base}``; null for a pack inside its
  video) and ``parts``, what is in it (see below).
- ``annotations.jsonl``: the annotations file, byte for byte.
- ``tracks/header.json``: the tracks file's header line; ``tracks/calibrations.jsonl``
  its calibration records; ``tracks/frames.jsonl`` the frame fields other than
  ``frame``, ``pts`` and ``detections`` of the frames that have any (``[frame index,
  {fields}]``); ``tracks/detections.jsonl`` fields of detections that the columns do
  not hold (``[detection index, {fields}]``).
- ``tracks/<column>.<dtype>``: integer columns, little-endian, named in the manifest's
  ``columns`` with their numpy dtype. Per analyzed frame: ``frame`` and ``pts``
  (deltas from the previous frame), ``count`` (its tracked detections). Per tracked
  detection, in file order: ``track``, ``cls`` (index into the manifest's
  ``classes``), ``conf`` (thousandths), ``x``, ``y``, ``w``, ``h`` (half pixels; each
  the delta from the same track's previous detection), ``flags`` (1 interpolated, 2
  foot, 4 team); then per detection with a foot ``foot_x``, ``foot_y`` (half pixels,
  from the box's bottom centre), and per detection with a team ``team``.
- ``colors/header.json``: the colour samples file's header line;
  ``colors/samples.jsonl``: per sampled frame ``[frame, pts, [[index, shirt, colors],
  ...]]``, ``index`` counting the frame's tracked detections. A sample's box is its
  detection's.

Untracked detections are left out (most of a tracks file: candidates the tracker read
and did not keep), and boxes are rounded to half a pixel. A pack is for delivery: it is
unpacked into the usual files (``unpack``), never worked on.

A pack beside its video is ``<video file name>.opk`` and names the video by
fingerprint. A pack inside its video (``embed``) names none: it belongs to the file it
is in, whose fingerprint cannot be known before the pack is in it. In Matroska it is an
attachment; in MP4/MOV a top-level ``uuid`` box (``PACK_UUID``) after the rest, which
players skip. Embedding copies the video by stream copy and adds an ``embed`` step to
its lineage (docs/decisions/0010), so data made on it maps back to the plain video.
"""

from __future__ import annotations

import io
import json
import os
import struct
import time
import uuid
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "openpitch-pack"
VERSION = 1
SUFFIX = ".opk"
MIMETYPE = "application/x-openpitch-pack"
#: The ``uuid`` box type of a pack inside an MP4/MOV file.
PACK_UUID = uuid.uuid5(uuid.NAMESPACE_URL, "https://openpitch.org/pack/1").bytes
#: A ZIP entry's date: fixed, so the same data makes the same bytes (an upload of a
#: pack made again is skipped, not refused as changed).
_DATE = (1980, 1, 1, 0, 0, 0)

#: Called with the fraction done (0.0 .. 1.0). It may raise to cancel.
ProgressCallback = Callable[[float], None]

_DETECTION_KEYS = {"track_id", "cls", "conf", "bbox", "foot", "team", "interpolated"}
_FRAME_KEYS = {"type", "frame", "pts", "detections"}
_INTERPOLATED, _FOOT, _TEAM = 1, 2, 4


class PackError(ValueError):
    pass


# -- finding the data -----------------------------------------------------------------


def pack_path(video: str | os.PathLike[str]) -> Path:
    """``<video file name>.opk`` next to the video."""
    video = Path(video)
    return video.with_name(video.name + SUFFIX)


def find_tracks(video: str | os.PathLike[str], content_hash: str) -> Path | None:
    """The tracks file of a video (the newest tracked analysis), or None."""
    from openpitch.core.schema.analysis import find_analyses, read_header

    best: tuple[str, Path] | None = None
    for path in find_analyses(video, content_hash):
        header = read_header(path)
        if header is None or header.params.get("stage") != "track":
            continue
        if best is None or header.created_at >= best[0]:
            best = (header.created_at, path)
    return best[1] if best else None


def has_data(video: str | os.PathLike[str], content_hash: str) -> bool:
    """Whether a video has data of its own: annotations or an analysis."""
    from openpitch.core.schema.analysis import find_analyses
    from openpitch.core.schema.annotations import find_annotations

    found = find_annotations(content_hash, video)
    return (found is not None and not _header_only(found)) or bool(
        find_analyses(video, content_hash)
    )


def _header_only(path: Path) -> bool:
    """Whether an annotations file holds nothing but its header (as Studio makes on
    opening a video): no data of a person's to keep."""
    try:
        with path.open("rb") as f:
            f.readline()
            return not any(line.strip() for line in f)
    except OSError:
        return False


# -- making a pack --------------------------------------------------------------------


@dataclass
class PackResult:
    path: str
    size: int
    #: What it holds, e.g. ["annotations", "tracks: 1200 frames, 9000 detections", ...].
    parts: list[str] = field(default_factory=list)
    #: What was left out and why.
    notes: list[str] = field(default_factory=list)
    #: Bytes of the data files packed.
    source_bytes: int = 0
    seconds: float = 0.0


def build_pack(
    video: str | os.PathLike[str],
    *,
    content_hash: str | None = None,
    embedded: bool = False,
    progress: ProgressCallback | None = None,
) -> tuple[bytes, PackResult]:
    """The pack of a video's data, as bytes, and what is in it. ``embedded``: a pack
    to go inside the video, which names no video. Raises ``PackError`` when the video
    has no data to pack."""
    from openpitch.core.fingerprint import fingerprint
    from openpitch.core.schema.annotations import find_annotations
    from openpitch.core.teams.sample import find_colors

    started = time.perf_counter()
    video = Path(video)
    content_hash = content_hash or fingerprint(video)
    result = PackResult(path="", size=0)
    annotations = find_annotations(content_hash, video)
    tracks = find_tracks(video, content_hash)
    colors = find_colors(tracks) if tracks is not None else None
    if annotations is None and tracks is None:
        raise PackError(f"{video.name} has no data to pack (no annotations, no tracks)")

    members: dict[str, bytes] = {}
    manifest: dict[str, Any] = {"format": FORMAT, "version": VERSION, "parts": {}}
    if annotations is not None:
        raw = annotations.read_bytes()
        members["annotations.jsonl"] = raw
        manifest["parts"]["annotations"] = {"file": annotations.name}
        result.source_bytes += len(raw)
        result.parts.append("annotations")
        time_base = json.loads(raw.split(b"\n", 1)[0])["video"]["time_base"]
    else:
        result.notes.append("no annotations")
    kept: dict[int, list[int | None]] = {}
    if tracks is not None:

        def step(fraction: float) -> None:
            if progress is not None:
                progress(0.9 * fraction)

        part, kept = _pack_tracks(tracks, members, step)
        manifest["parts"]["tracks"] = part
        result.source_bytes += tracks.stat().st_size
        result.parts.append(
            f"tracks: {part['frames']} frames, {part['detections']} tracked detections"
            f" (of {part['all_detections']})"
        )
        time_base = json.loads(members["tracks/header.json"])["video"]["time_base"]
    else:
        result.notes.append("no tracks")
    if colors is not None:
        part = _pack_colors(colors, members, kept)
        manifest["parts"]["colors"] = part
        result.source_bytes += colors.stat().st_size
        result.parts.append(f"colours: {part['samples']} samples")
    elif tracks is not None:
        result.notes.append("no colour samples")
    manifest["video"] = (
        None
        if embedded
        else {"content_hash": content_hash, "path_hint": video.name, "time_base": time_base}
    )

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        _put(z, "manifest.json", json.dumps(manifest, indent=1).encode())
        for name, data in members.items():
            _put(z, name, data)
    data = buffer.getvalue()
    if progress is not None:
        progress(1.0)
    result.size = len(data)
    result.seconds = time.perf_counter() - started
    return data, result


def make_pack(
    video: str | os.PathLike[str],
    out: str | os.PathLike[str] | None = None,
    *,
    content_hash: str | None = None,
    progress: ProgressCallback | None = None,
) -> PackResult:
    """Write the pack of a video's data beside it (``<video>.opk``) or to ``out``."""
    video = Path(video)
    out = Path(out) if out is not None else pack_path(video)
    data, result = build_pack(video, content_hash=content_hash, progress=progress)
    _write(out, data)
    result.path = str(out)
    return result


def _put(z: zipfile.ZipFile, name: str, data: bytes) -> None:
    info = zipfile.ZipInfo(name, date_time=_DATE)
    info.compress_type = zipfile.ZIP_LZMA
    info.external_attr = 0o644 << 16
    z.writestr(info, data)


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.partial")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _lines(path: Path) -> Iterator[bytes]:
    """Complete lines of a JSONL file (a torn last line is left out)."""
    raw = path.read_bytes()
    end = raw.rfind(b"\n") + 1
    yield from raw[:end].splitlines()


def _half(v: float) -> int:
    return int(round(float(v) * 2))


def _pack_tracks(
    path: Path, members: dict[str, bytes], progress: ProgressCallback
) -> tuple[dict, dict[int, list[int | None]]]:
    """Pack a tracks file into ``members``; returns its manifest part, and for each
    frame the new index of each of its detections (None: left out)."""
    lines = list(_lines(path))
    if not lines:
        raise PackError(f"{path.name}: empty")
    members["tracks/header.json"] = lines[0]
    calibrations: list[bytes] = []
    frame_extra: list[str] = []
    det_extra: list[str] = []
    classes: list[str] = []
    cls_index: dict[str, int] = {}
    f_frame: list[int] = []
    f_pts: list[int] = []
    f_count: list[int] = []
    track: list[int] = []
    cls: list[int] = []
    conf: list[int] = []
    box: list[tuple[int, int, int, int]] = []
    flags: list[int] = []
    foot: list[tuple[int, int]] = []
    team: list[int] = []
    kept: dict[int, list[int | None]] = {}
    total = 0
    every = max(1, len(lines) // 100)
    for number, line in enumerate(lines[1:], 1):
        if number % every == 0:
            progress(number / len(lines))
        record = json.loads(line)
        if record.get("type") == "calibration":
            calibrations.append(line)
            continue
        if record.get("type") != "frame":
            continue
        extra = {k: v for k, v in record.items() if k not in _FRAME_KEYS}
        if extra:
            frame_extra.append(json.dumps([len(f_frame), extra], separators=(",", ":")))
        f_frame.append(record["frame"])
        f_pts.append(record["pts"])
        new: list[int | None] = []
        count = 0
        for d in record.get("detections", []):
            total += 1
            if d.get("track_id") is None:
                new.append(None)
                continue
            new.append(count)
            count += 1
            more = {k: v for k, v in d.items() if k not in _DETECTION_KEYS}
            if more:
                det_extra.append(json.dumps([len(track), more], separators=(",", ":")))
            track.append(d["track_id"])
            name = d["cls"]
            if name not in cls_index:
                cls_index[name] = len(classes)
                classes.append(name)
            cls.append(cls_index[name])
            conf.append(int(round(float(d["conf"]) * 1000)))
            x1, y1, x2, y2 = (_half(v) for v in d["bbox"])
            box.append((x1, y1, x2 - x1, y2 - y1))
            flag = _INTERPOLATED if d.get("interpolated") else 0
            if d.get("foot") is not None:
                flag |= _FOOT
                fx, fy = (_half(v) for v in d["foot"])
                foot.append((fx - (x1 + x2) // 2, fy - y2))
            if d.get("team") is not None:
                flag |= _TEAM
                team.append(int(d["team"]))
            flags.append(flag)
        kept[record["frame"]] = new
        f_count.append(count)

    boxes = np.array(box, np.int64).reshape(-1, 4)
    tracks = np.array(track, np.int64)
    deltas = boxes.copy()
    if len(boxes):
        # Each box as the change from its track's previous box.
        order = np.lexsort((np.arange(len(tracks)), tracks))
        sorted_boxes = boxes[order]
        same = np.r_[False, tracks[order][1:] == tracks[order][:-1]]
        sorted_deltas = sorted_boxes.copy()
        sorted_deltas[same] -= sorted_boxes[np.flatnonzero(same) - 1]
        deltas[order] = sorted_deltas
    feet = np.array(foot, np.int64).reshape(-1, 2)
    columns: dict[str, tuple[np.ndarray, str]] = {
        "frame": (np.diff(np.array(f_frame, np.int64), prepend=0), "<i4"),
        "pts": (np.diff(np.array(f_pts, np.int64), prepend=0), "<i8"),
        "count": (np.array(f_count, np.int64), "<i4"),
        "track": (tracks, "<i4"),
        "cls": (np.array(cls, np.int64), "<u1"),
        "conf": (np.array(conf, np.int64), "<u2"),
        "x": (deltas[:, 0], "<i4"),
        "y": (deltas[:, 1], "<i4"),
        "w": (deltas[:, 2], "<i4"),
        "h": (deltas[:, 3], "<i4"),
        "flags": (np.array(flags, np.int64), "<u1"),
        "foot_x": (feet[:, 0], "<i4"),
        "foot_y": (feet[:, 1], "<i4"),
        "team": (np.array(team, np.int64), "<i2"),
    }
    for name, (values, dtype) in columns.items():
        members[f"tracks/{name}.{dtype[1:]}"] = values.astype(dtype).tobytes()
    if calibrations:
        members["tracks/calibrations.jsonl"] = b"\n".join(calibrations) + b"\n"
    if frame_extra:
        members["tracks/frames.jsonl"] = ("\n".join(frame_extra) + "\n").encode()
    if det_extra:
        members["tracks/detections.jsonl"] = ("\n".join(det_extra) + "\n").encode()
    part = {
        "file": path.name,
        "classes": classes,
        "columns": {name: dtype for name, (_, dtype) in columns.items()},
        "frames": len(f_frame),
        "detections": len(track),
        "all_detections": total,
    }
    return part, kept


def _pack_colors(path: Path, members: dict[str, bytes], kept: dict) -> dict:
    lines = list(_lines(path))
    members["colors/header.json"] = lines[0]
    out: list[str] = []
    samples = 0
    for line in lines[1:]:
        record = json.loads(line)
        if record.get("type") != "frame":
            continue
        new = kept.get(record["frame"])
        if new is None:
            continue
        packed = []
        for s in record.get("samples", []):
            index = s["index"]
            if not 0 <= index < len(new) or new[index] is None:
                continue
            packed.append([new[index], s["shirt"], s["colors"]])
        if packed:
            samples += len(packed)
            out.append(json.dumps([record["frame"], record["pts"], packed], separators=(",", ":")))
    members["colors/samples.jsonl"] = ("\n".join(out) + "\n").encode() if out else b""
    return {"file": path.name, "samples": samples}


# -- reading a pack -------------------------------------------------------------------


@dataclass
class Pack:
    manifest: dict
    members: dict[str, bytes]

    @property
    def video(self) -> dict | None:
        """The video it belongs to; None for a pack inside its video."""
        return self.manifest.get("video")

    @property
    def parts(self) -> dict:
        return self.manifest.get("parts", {})


def read_pack(data: bytes | str | os.PathLike[str]) -> Pack:
    """A pack from its bytes or its file."""
    if not isinstance(data, bytes | bytearray):
        data = Path(data).read_bytes()
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            members = {name: z.read(name) for name in z.namelist()}
    except (zipfile.BadZipFile, OSError, EOFError) as e:
        raise PackError(f"not a data pack ({e})") from None
    try:
        manifest = json.loads(members.pop("manifest.json"))
    except (KeyError, ValueError):
        raise PackError("not a data pack (no manifest)") from None
    if manifest.get("format") != FORMAT:
        raise PackError("not a data pack")
    if manifest.get("version", 0) > VERSION:
        raise PackError(f"data pack version {manifest.get('version')} is newer than this OpenPitch")
    return Pack(manifest, members)


def _column(pack: Pack, name: str) -> np.ndarray:
    dtype = pack.parts["tracks"]["columns"][name]
    return np.frombuffer(pack.members[f"tracks/{name}.{dtype[1:]}"], dtype).astype(np.int64)


def _jsonl(pack: Pack, name: str) -> list:
    raw = pack.members.get(name, b"")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def tracks_lines(pack: Pack, header: dict) -> Iterator[str]:
    """The tracks file of a pack, as JSONL lines, with ``header`` for its header."""
    part = pack.parts["tracks"]
    yield json.dumps(header, separators=(",", ":"))
    for line in pack.members.get("tracks/calibrations.jsonl", b"").splitlines():
        if line.strip():
            yield line.decode()
    frames = np.cumsum(_column(pack, "frame"))
    pts = np.cumsum(_column(pack, "pts"))
    counts = _column(pack, "count")
    tracks = _column(pack, "track")
    classes = part["classes"]
    cls = _column(pack, "cls")
    conf = _column(pack, "conf")
    deltas = np.stack([_column(pack, k) for k in ("x", "y", "w", "h")], axis=1)
    boxes = deltas.copy()
    if len(boxes):
        order = np.lexsort((np.arange(len(tracks)), tracks))
        t = tracks[order]
        starts = np.r_[True, t[1:] != t[:-1]]
        # A running sum within each track: the cumulative sum, less its value at the
        # track's start.
        total = np.cumsum(deltas[order], axis=0)
        first = np.maximum.accumulate(np.where(starts, np.arange(len(t)), 0))
        base = total[first] - deltas[order][first]
        boxes[order] = total - base
    flags = _column(pack, "flags")
    foot_x, foot_y, team = (_column(pack, k) for k in ("foot_x", "foot_y", "team"))
    frame_extra = {k: v for k, v in _jsonl(pack, "tracks/frames.jsonl")}
    det_extra = {k: v for k, v in _jsonl(pack, "tracks/detections.jsonl")}
    n = nf = nt = 0
    for i in range(len(frames)):
        detections = []
        for _ in range(int(counts[i])):
            x, y, w, h = (int(v) for v in boxes[n])
            d: dict[str, Any] = {
                "track_id": int(tracks[n]),
                "cls": classes[cls[n]],
                "conf": int(conf[n]) / 1000,
                "bbox": [x / 2, y / 2, (x + w) / 2, (y + h) / 2],
            }
            f = int(flags[n])
            if f & _FOOT:
                d["foot"] = [
                    ((2 * x + w) // 2 + int(foot_x[nf])) / 2,
                    (y + h + int(foot_y[nf])) / 2,
                ]
                nf += 1
            if f & _TEAM:
                d["team"] = int(team[nt])
                nt += 1
            if f & _INTERPOLATED:
                d["interpolated"] = True
            if n in det_extra:
                d.update(det_extra[n])
            detections.append(d)
            n += 1
        record: dict[str, Any] = {"type": "frame", "frame": int(frames[i]), "pts": int(pts[i])}
        record.update(frame_extra.get(i, {}))
        record["detections"] = detections
        yield json.dumps(record, separators=(",", ":"))


def colors_lines(pack: Pack, header: dict, boxes: dict[int, list]) -> Iterator[str]:
    """The colour samples file of a pack; ``boxes``: frame -> boxes of its tracked
    detections (a sample's box is its detection's)."""
    yield json.dumps(header, separators=(",", ":"))
    for frame, pts, samples in _jsonl(pack, "colors/samples.jsonl"):
        frame_boxes = boxes.get(frame, [])
        out = [
            {"index": index, "bbox": frame_boxes[index], "colors": colors, "shirt": shirt}
            for index, shirt, colors in samples
            if index < len(frame_boxes)
        ]
        yield json.dumps(
            {"type": "frame", "frame": frame, "pts": pts, "samples": out}, separators=(",", ":")
        )


# -- unpacking ------------------------------------------------------------------------


@dataclass
class UnpackResult:
    video: str
    #: (kind, path) of each file written.
    files: list[tuple[str, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    embedded: bool = False


def find_pack(video: str | os.PathLike[str]) -> tuple[bytes, bool] | None:
    """A video's pack: beside it, else inside it. (bytes, inside)."""
    beside = pack_path(video)
    if beside.is_file():
        return beside.read_bytes(), False
    data = embedded_pack(video)
    return (data, True) if data is not None else None


def unpack(
    video: str | os.PathLike[str],
    pack: bytes | str | os.PathLike[str] | None = None,
    *,
    force: bool = False,
    progress: ProgressCallback | None = None,
) -> UnpackResult:
    """Write a video's pack out as its data files (next to it, or in the user data
    directory). ``pack``: the pack (bytes or file); by default the one beside the video,
    else the one inside it. Files the video has already are kept unless ``force`` (the
    annotations, a person's file, are then renamed aside, never deleted).

    A pack beside its video must name it (by fingerprint). A pack inside it is bound to
    it: the files are written for the video's fingerprint as it is now."""
    from openpitch.core.video import load_frame_index

    video = Path(video)
    embedded = False
    if pack is None:
        found = find_pack(video)
        if found is None:
            raise PackError(f"{video.name} has no data pack (beside it or inside it)")
        data, embedded = found
    elif isinstance(pack, bytes | bytearray):
        data = bytes(pack)
    else:
        data = Path(pack).read_bytes()
    p = read_pack(data)
    index = load_frame_index(video)
    content_hash = index.content_hash
    assert content_hash is not None
    named = p.video
    if named is not None and named.get("content_hash") != content_hash:
        raise PackError(
            f"the pack belongs to another video ({named.get('path_hint') or '?'},"
            f" {named.get('content_hash')}), not {video.name}"
        )
    if named is None and not embedded and pack is not None:
        embedded = True  # a pack taken out of a video by hand: bound like one inside it
    time_base = str(index.time_base)
    result = UnpackResult(video=str(video), embedded=named is None)

    def report(fraction: float) -> None:
        if progress is not None:
            progress(min(1.0, fraction))

    report(0.0)
    if "annotations" in p.parts:
        _unpack_annotations(p, video, content_hash, time_base, result, force)
    if "tracks" in p.parts:
        _unpack_tracks(p, video, index, result, force)
    report(1.0)
    return result


def unpack_job(
    video: str | os.PathLike[str],
    *,
    force: bool = False,
    progress: ProgressCallback | None = None,
    cancel=None,
) -> UnpackResult:
    """``unpack`` as a job (``openpitch.core.jobs``): the pack beside or inside
    ``video``."""
    return unpack(video, force=force, progress=progress)


def _check_time_base(kind: str, stated: str, time_base: str) -> None:
    from fractions import Fraction

    if Fraction(stated) != Fraction(time_base):
        raise PackError(
            f"the pack's {kind} are in time base {stated}, the video's is {time_base}:"
            " it was not made for this video"
        )


def _set_aside(path: Path, result: UnpackResult) -> None:
    import datetime as _dt

    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    aside = path.with_name(f"{path.name}.replaced-{stamp}")
    os.replace(path, aside)
    result.notes.append(f"{path.name} was there already; kept as {aside.name}")


def _unpack_annotations(
    p: Pack, video: Path, content_hash: str, time_base: str, result: UnpackResult, force: bool
) -> None:
    from openpitch.core.schema.annotations import (
        Header,
        VideoRef,
        dump_record,
        locate,
        parse_record,
    )
    from openpitch.core.video.probe import probe

    raw = p.members["annotations.jsonl"]
    first, _, rest = raw.partition(b"\n")
    header = parse_record(first.decode())
    if not isinstance(header, Header):
        raise PackError("the pack's annotations have no header")
    _check_time_base("annotations", header.video.time_base, time_base)
    target = locate(video, content_hash)
    if target.exists() and target.stat().st_size > 0 and not _header_only(target):
        if not force:
            result.notes.append(f"annotations: {target.name} exists already, kept")
            return
        _set_aside(target, result)
    if header.video.content_hash != content_hash:
        header = header.model_copy(
            update={
                "video": VideoRef(
                    content_hash=content_hash,
                    path_hint=video.name,
                    time_base=header.video.time_base,
                ),
                "derived_from": probe(video).provenance,
            }
        )
        raw = dump_record(header).encode() + b"\n" + rest
    _write(target, raw)
    result.files.append(("annotations", str(target)))


def _unpack_tracks(p: Pack, video: Path, index, result: UnpackResult, force: bool) -> None:
    from openpitch.core.schema.analysis import Header, default_analysis_path
    from openpitch.core.schema.colors import Header as ColorsHeader
    from openpitch.core.teams.sample import colors_path

    content_hash = index.content_hash
    header = Header.model_validate_json(p.members["tracks/header.json"])
    _check_time_base("tracks", header.video.time_base, str(index.time_base))
    detections_file = f"{video.name}.analysis.jsonl"
    params = dict(header.params)
    if isinstance(params.get("detections"), dict):
        params["detections"] = {**params["detections"], "file": detections_file}
    header = header.model_copy(
        update={
            "video": header.video.model_copy(
                update={"content_hash": content_hash, "path_hint": video.name}
            ),
            "params": params,
        }
    )
    target = default_analysis_path(video, content_hash, "tracks")
    if target.exists() and not force:
        result.notes.append(f"tracks: {target.name} exists already, kept")
        return
    header_dict = json.loads(header.model_dump_json(exclude_none=True))
    boxes: dict[int, list] = {}

    def lines() -> Iterator[str]:
        for line in tracks_lines(p, header_dict):
            if line.startswith('{"type":"frame"'):
                record = json.loads(line)
                boxes[record["frame"]] = [d["bbox"] for d in record["detections"]]
            yield line

    _write_lines(target, lines())
    result.files.append(("tracks", str(target)))

    if "colors" not in p.parts:
        return
    colors = ColorsHeader.model_validate_json(p.members["colors/header.json"])
    colors = colors.model_copy(
        update={
            "video": header.video,
            "detections": colors.detections.model_copy(update={"file": detections_file}),
        }
    )
    out = colors_path(target, header)
    if out.exists() and not force:
        result.notes.append(f"colours: {out.name} exists already, kept")
        return
    colors_dict = json.loads(colors.model_dump_json(exclude_none=True))
    _write_lines(out, colors_lines(p, colors_dict, boxes))
    result.files.append(("colours", str(out)))


def _write_lines(path: Path, lines: Iterator[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.partial")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            for line in lines:
                f.write(line)
                f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


# -- inside a video -------------------------------------------------------------------


def _is_matroska(path: Path) -> bool:
    return path.suffix.lower() in (".mkv", ".webm")


def embedded_pack(video: str | os.PathLike[str]) -> bytes | None:
    """The pack inside a video file, or None."""
    video = Path(video)
    if _is_matroska(video):
        import av

        try:
            with av.open(str(video)) as c:
                for s in c.streams:
                    if s.type == "attachment" and (
                        s.mimetype == MIMETYPE or str(s.name).endswith(SUFFIX)
                    ):
                        return bytes(s.data)
        except (av.FFmpegError, OSError):
            return None
        return None
    try:
        return _mp4_box(video)
    except OSError:
        return None


def _mp4_box(path: Path) -> bytes | None:
    """The payload of the pack's top-level ``uuid`` box of an MP4/MOV file."""
    size = path.stat().st_size
    with path.open("rb") as f:
        offset = 0
        while offset + 8 <= size:
            f.seek(offset)
            head = f.read(16)
            if len(head) < 8:
                return None
            length, kind = struct.unpack(">I4s", head[:8])
            header = 8
            if length == 1:
                (length,) = struct.unpack(">Q", head[8:16])
                header = 16
            elif length == 0:
                length = size - offset
            if length < header:
                return None
            if kind == b"uuid":
                f.seek(offset + header)
                if f.read(16) == PACK_UUID:
                    return f.read(length - header - 16)
            offset += length
    return None


def _append_box(path: Path, data: bytes) -> None:
    length = 8 + 16 + len(data)
    with path.open("ab") as f:
        if length < 2**32:
            f.write(struct.pack(">I4s", length, b"uuid"))
        else:
            f.write(struct.pack(">I4sQ", 1, b"uuid", length + 8))
        f.write(PACK_UUID)
        f.write(data)


@dataclass
class EmbedResult:
    output: str
    output_bytes: int
    pack: PackResult
    seconds: float


def embed(
    video: str | os.PathLike[str],
    out: str | os.PathLike[str],
    *,
    progress: ProgressCallback | None = None,
) -> EmbedResult:
    """Write a copy of ``video`` with its data pack inside (stream copy: same pictures,
    sound and timestamps). The copy's lineage gains an ``embed`` step."""
    from openpitch.core.video import load_frame_index

    started = time.perf_counter()
    video, out = Path(video), Path(out)
    if video.resolve() == out.resolve():
        raise PackError("the output would overwrite the video")
    if _is_matroska(video) != _is_matroska(out):
        raise PackError("a pack goes into a file of the video's own format (MP4 or MKV)")
    index = load_frame_index(video)

    def step(fraction: float, a: float, b: float) -> None:
        if progress is not None:
            progress(a + (b - a) * fraction)

    data, packed = build_pack(
        video, content_hash=index.content_hash, embedded=True, progress=lambda f: step(f, 0, 0.5)
    )
    tmp = out.with_name(f".{out.name}.partial")
    try:
        _remux(video, tmp, index, data, lambda f: step(f, 0.5, 0.95))
        if not _is_matroska(out):
            _append_box(tmp, data)
        made = load_frame_index(tmp)
        if (
            made.time_base != index.time_base
            or len(made) != len(index)
            or (len(index) and made.pts_of(0) != index.pts_of(0))
        ):
            raise PackError(
                "the copy's timestamps differ from the video's; the pack would not fit it"
            )
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    if progress is not None:
        progress(1.0)
    packed.path = str(out)
    return EmbedResult(
        output=str(out),
        output_bytes=out.stat().st_size,
        pack=packed,
        seconds=time.perf_counter() - started,
    )


def _remux(video: Path, out: Path, index, data: bytes, progress: ProgressCallback) -> None:
    """Stream-copy the video's picture and sound to ``out``, with an ``embed`` step and,
    for Matroska, the pack as an attachment."""
    import av

    from openpitch.core.fingerprint import fingerprint
    from openpitch.core.video.clip import output_format
    from openpitch.core.video.dji import header_tags
    from openpitch.core.video.metadata import recording_tags
    from openpitch.core.video.provenance import add_step, make_step

    muxer, options = output_format(out.with_name(out.name.removesuffix(".partial")))
    with av.open(str(video)) as inp, av.open(str(out), "w", format=muxer, options=options) as o:
        vin = inp.streams[index.stream_index]
        ain = inp.streams.audio[0] if inp.streams.audio else None
        vout = o.add_stream_from_template(vin)
        if vin.codec_context.name == "hevc" and muxer in ("mp4", "mov"):
            vout.codec_context.codec_tag = "hvc1"
        aout = o.add_stream_from_template(ain) if ain is not None else None
        for key, value in {**recording_tags(inp.metadata), **header_tags(video)}.items():
            o.metadata[key] = value
        step = make_step(
            "embed",
            video,
            index.content_hash or fingerprint(video),
            vin.codec_context.width,
            vin.codec_context.height,
            index.time_base,
            0,
        )
        add_step(inp.metadata, o.metadata, step)
        if muxer == "matroska":
            o.add_attachment(video.name + SUFFIX, MIMETYPE, data)
        streams = [s for s in (vin, ain) if s is not None]
        end = max(1, index.end_pts)
        for packet in inp.demux(*streams):
            if packet.dts is None:
                continue
            if packet.stream is vin:
                packet.stream = vout
                if packet.pts is not None:
                    progress(min(0.999, packet.pts / end))
            else:
                packet.stream = aout
            o.mux(packet)


# -- for uploads ----------------------------------------------------------------------


@dataclass
class Prepared:
    #: The files to upload, in order: each video (or its copy with the pack inside)
    #: followed by its pack.
    files: list[Path] = field(default_factory=list)
    #: (video name, what was done) for each video.
    notes: list[tuple[str, str]] = field(default_factory=list)


def with_data(
    files: list[Path],
    workdir: str | os.PathLike[str],
    *,
    inside: bool = False,
    progress: ProgressCallback | None = None,
) -> Prepared:
    """The files to upload for ``files`` with their data: for each video with data, its
    pack beside it (written to ``workdir`` as ``<video>.opk``), or with ``inside`` a
    copy of the video with the pack inside (in ``workdir``, under the video's name).
    Files that are not videos, and videos without data, are uploaded as they are."""
    from openpitch.core.share import has_lineage

    workdir = Path(workdir)
    out = Prepared()
    for n, f in enumerate(files):

        def step(fraction: float, n: int = n) -> None:
            if progress is not None:
                progress((n + fraction) / len(files))

        if f.suffix == SUFFIX or has_lineage(f) is None:
            out.files.append(f)
            continue
        folder = workdir / str(n)  # one folder per video: names may repeat across inputs
        folder.mkdir(parents=True, exist_ok=True)
        try:
            if inside:
                made = embed(f, folder / f.name, progress=step)
                out.files.append(Path(made.output))
                out.notes.append((f.name, f"data inside ({_size(made.pack.size)})"))
            else:
                data, packed = build_pack(f, progress=step)
                path = folder / (f.name + SUFFIX)
                _write(path, data)
                out.files += [f, path]
                out.notes.append((f.name, f"data in {path.name} ({_size(packed.size)})"))
        except PackError:
            out.files.append(f)
            out.notes.append((f.name, "no data to pack, the video alone"))
    if progress is not None:
        progress(1.0)
    return out


def _size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    raise AssertionError
