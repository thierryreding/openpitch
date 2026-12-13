# SPDX-License-Identifier: GPL-3.0-or-later
"""Check a folder of recordings: what each file is, which files make one recording, and
which recordings of two cameras belong together (docs/design/video.md, "Checking
footage").

Per file: resolution, frame rate, codec, duration, audio, when it started, and for DJI
files the camera, its serial number and its FOV and stabilization settings
(``openpitch.core.video.dji``). The start is the container ``creation_time`` (whole
seconds) or, finer, the modification time minus the duration (the cameras write a file
when its recording stops), when the two agree (``openpitch.core.stitch.sync``).

Cameras are told apart by their serial number where the metadata has one; other files
count as one camera per folder. A camera splits a long recording into files (16 GiB on
the Osmo) that start where the previous one ends: those make one recording. A file made
by ``openpitch join`` stands for its parts: those among the files belong to no recording
of their own. With two or more cameras, recordings are paired by overlapping time, and
the check warns about pairs recorded in different modes, recordings without a partner,
and settings that have no lens profile or are bad for stitching.
"""

from __future__ import annotations

import datetime as _dt
import os
import re
from collections.abc import Iterable
from pathlib import Path

import av
from pydantic import BaseModel

#: Video files a camera writes (DJI ``.LRF`` proxies are not recordings of their own).
VIDEO_SUFFIXES = {".mp4", ".mov"}
PROXY_SUFFIXES = (".LRF", ".lrf")

#: A file that starts within this of the previous one's end (s) continues its recording
#: (like ``RefereeSpec.continuation`` for playing time).
CONTINUATION = 5.0
#: Recordings of two cameras are a pair when they overlap by at least this (s) and this
#: share of the shorter one: a camera started some seconds before the other stopped its
#: previous recording does not make a pair.
MIN_OVERLAP = 1.0
MIN_SHARE = 0.25
#: Frame rates that differ by less than this (fps) are the same.
FPS_TOLERANCE = 0.01

#: FOV setting and stabilization of the modes with a lens profile (docs/design/camera.md).
CALIBRATED = {("standard", False)}

FOV_NAMES = {
    "wide": "Wide",
    "standard": "Standard (Dewarp)",
    "ultra_wide": "Ultra Wide",
    "natural_wide": "Natural Wide",
}


class FootageFile(BaseModel):
    path: str
    size: int
    width: int
    height: int
    fps: float | None
    codec: str
    pix_fmt: str | None
    bit_depth: int | None
    #: Seconds, from the container.
    duration: float | None
    audio: bool
    #: Container ``creation_time`` (whole seconds, usually UTC).
    created: _dt.datetime | None = None
    #: Modification time (POSIX seconds): when the camera stopped recording.
    modified: float | None = None
    #: Modification time minus duration (POSIX seconds).
    start_from_file_times: float | None = None
    #: The start used (POSIX seconds): the file times when they agree with the creation
    #: time (or there is none), else the creation time; and which it was.
    start: float | None = None
    start_from: str | None = None
    #: The camera's own proxy next to it (DJI ``.LRF``), if any.
    proxy: str | None = None
    #: Which camera recorded it (``Camera.id``).
    camera: str
    model: str | None = None
    serial: str | None = None
    #: DJI FOV setting ("standard", "wide", ...) and stabilization; None if unknown.
    fov: str | None = None
    stabilization: bool | None = None
    #: For a file made by ``openpitch join`` (docs/decisions/0015): the file names of
    #: its parts, in order, from its lineage (docs/decisions/0010).
    joined_from: list[str] | None = None
    #: For a part of a joined file that is also among the files: the joined file. The
    #: part then belongs to no recording of its own.
    joined_into: str | None = None

    @property
    def end(self) -> float | None:
        if self.start is None or self.duration is None:
            return None
        return self.start + self.duration


class Camera(BaseModel):
    #: "serial:<serial>" or "folder:<path>".
    id: str
    #: Short name: the folder (and the serial's end where several cameras share one).
    label: str
    model: str | None = None
    serial: str | None = None
    folders: list[str] = []


class Recording(BaseModel):
    """One or more files of one camera that continue each other."""

    camera: str
    files: list[str]
    start: float | None
    duration: float
    width: int
    height: int
    fps: float | None
    fov: str | None = None
    stabilization: bool | None = None
    #: For a recording of several files: the command that joins them into one
    #: (``openpitch join``, docs/decisions/0015).
    join: str | None = None
    #: For a joined file: its parts that are among the files too (paths, in order).
    #: They are already joined, so they are not recordings of their own.
    parts: list[str] = []

    @property
    def end(self) -> float | None:
        return None if self.start is None else self.start + self.duration

    @property
    def name(self) -> str:
        first = Path(self.files[0]).name
        return first if len(self.files) == 1 else f"{first} +{len(self.files) - 1}"


class Pair(BaseModel):
    """Recordings of two cameras that overlap in time."""

    a: int
    b: int
    #: Seconds both cover.
    overlap: float
    #: How much later recording ``b`` started than ``a`` (s), from the files' times
    #: (``estimate_offset``), and where that came from.
    offset: float | None
    offset_from: str | None = None
    #: What differs between them: "resolution", "frame rate", "FOV", "stabilization".
    differs: list[str] = []


class FootageWarning(BaseModel):
    kind: str
    message: str
    #: Indices into ``FootageReport.recordings``.
    recordings: list[int] = []


class FootageReport(BaseModel):
    files: list[FootageFile]
    cameras: list[Camera]
    recordings: list[Recording]
    pairs: list[Pair]
    warnings: list[FootageWarning]
    #: Files that could not be read, with the reason.
    errors: dict[str, str] = {}


# -- scanning -----------------------------------------------------------------------------


def find_videos(paths: Iterable[str | os.PathLike[str]]) -> list[Path]:
    """Video files among ``paths`` and, recursively, in the folders among them."""
    found: list[Path] = []
    for p in map(Path, paths):
        candidates = sorted(p.rglob("*")) if p.is_dir() else [p]
        for c in candidates:
            video = c.is_file() and c.suffix.lower() in VIDEO_SUFFIXES
            if video and not c.name.startswith(".") and c not in found:
                found.append(c)
    return found


def _proxy(path: Path) -> str | None:
    for suffix in PROXY_SUFFIXES:
        candidate = path.with_suffix(suffix)
        if candidate.exists():
            return str(candidate)
    return None


def read_file(path: str | os.PathLike[str]) -> FootageFile:
    """The facts of one video file. Raises ``ValueError`` or ``OSError`` if it cannot
    be read."""
    from openpitch.core.audio import creation_time
    from openpitch.core.stitch.sync import file_times, recording_start
    from openpitch.core.video.dji import read_header
    from openpitch.core.video.probe import probe

    path = Path(path)
    try:
        info = probe(path)
        with av.open(str(path)) as container:
            audio = bool(container.streams.audio)
        created = creation_time(path)
        header = read_header(path)
    except av.error.FFmpegError as e:
        raise ValueError(f"{path}: {e}") from e
    modified, duration = file_times(path)
    from_files = modified - duration if modified is not None and duration is not None else None
    start, start_from = recording_start(created, modified, duration)
    serial = header.serial if header is not None else None
    fps = info.fps_avg or info.fps_nominal
    joins = [step for step in info.provenance if step.op == "join" and step.inputs]
    joined_from = [p.source.file_name for p in joins[-1].inputs] if joins else None
    return FootageFile(
        path=str(path),
        size=info.size,
        width=info.width,
        height=info.height,
        fps=float(fps) if fps else None,
        codec=info.codec,
        pix_fmt=info.pix_fmt,
        bit_depth=info.bit_depth,
        duration=duration,
        audio=audio,
        created=created,
        modified=modified,
        start_from_file_times=from_files,
        start=start,
        start_from=start_from,
        proxy=_proxy(path),
        camera=f"serial:{serial}" if serial else f"folder:{camera_folder(path, joined_from)}",
        model=header.model if header is not None else None,
        serial=serial,
        fov=header.fov if header is not None else None,
        stabilization=header.stabilization if header is not None else None,
        joined_from=joined_from,
    )


def camera_folder(path: Path, joined_from: list[str] | None = None) -> Path:
    """The folder of the camera that recorded ``path``: its own folder, or for a file
    joined into the match folder (``<camera folder>-<YYYYMMDD-HHMM>.mp4``,
    docs/decisions/0036) the camera folder it was joined from."""
    if joined_from:
        m = _JOINED_NAME.fullmatch(path.stem)
        if m is not None:
            return path.parent / m[1]
    return path.parent


_JOINED_NAME = re.compile(r"(.+)-\d{8}-\d{4}")


# -- grouping -----------------------------------------------------------------------------


def _cameras(files: list[FootageFile]) -> list[Camera]:
    cams: dict[str, Camera] = {}
    for f in files:
        folder = str(Path(f.path).parent)
        cam = cams.get(f.camera)
        if cam is None:
            cam = cams[f.camera] = Camera(id=f.camera, label="", model=f.model, serial=f.serial)
        if folder not in cam.folders:
            cam.folders.append(folder)
    by_folder: dict[str, int] = {}
    for cam in cams.values():
        for folder in cam.folders:
            by_folder[folder] = by_folder.get(folder, 0) + 1
    for cam in cams.values():
        folders = ", ".join(Path(d).name or d for d in cam.folders)
        shared = any(by_folder[d] > 1 for d in cam.folders)
        if cam.serial and shared:
            cam.label = f"{cam.model or 'camera'} ...{cam.serial[-4:]}"
        elif shared:
            cam.label = f"{folders} (no serial)"
        else:
            cam.label = folders
    return sorted(cams.values(), key=lambda c: (c.label, c.id))


def _same_fps(a: float | None, b: float | None) -> bool:
    return a is None or b is None or abs(a - b) < FPS_TOLERANCE


def continuation_problem(prev: FootageFile, f: FootageFile, *, times: bool = True) -> str | None:
    """Why ``f`` does not continue the recording of ``prev`` (None: it does): another
    camera, another mode, or (with ``times``) a start more than ``CONTINUATION`` from
    ``prev``'s end."""
    a, b = Path(prev.path).name, Path(f.path).name
    if f.camera != prev.camera:
        return f"{b} is from another camera than {a}"
    if (f.width, f.height) != (prev.width, prev.height):
        return f"{b} is {f.width}x{f.height}, {a} {prev.width}x{prev.height}"
    if not _same_fps(f.fps, prev.fps):
        return f"{b} has {f.fps} fps, {a} {prev.fps}"
    if (f.fov, f.stabilization) != (prev.fov, prev.stabilization):
        return f"{b} was recorded with other FOV or stabilization settings than {a}"
    if not times:
        return None
    if prev.end is None or f.start is None:
        return f"the start or end time of {a} or {b} is unknown"
    if abs(f.start - prev.end) > CONTINUATION:
        return f"{b} starts {f.start - prev.end:+.1f} s from the end of {a}"
    return None


def join_command(files: list[str]) -> str:
    """The ``openpitch join`` command that joins the files of a recording (POSIX shell
    quoting)."""
    import shlex

    return " ".join(["openpitch", "join", *(shlex.quote(f) for f in files)])


def _mark_joined(files: list[FootageFile]) -> None:
    """Set ``joined_into`` on the parts of the joined files among ``files``: same
    camera, named in the joined file's lineage."""
    by_name = {(f.camera, Path(f.path).name): f for f in files}
    for joined in files:
        for name in joined.joined_from or []:
            part = by_name.get((joined.camera, name))
            if part is not None and part is not joined and part.joined_into is None:
                part.joined_into = joined.path


def _recordings(files: list[FootageFile], cameras: list[Camera]) -> list[Recording]:
    out: list[Recording] = []
    parts: dict[str, list[str]] = {}
    for f in files:
        if f.joined_into is not None:
            parts.setdefault(f.joined_into, []).append(f.path)
    for cam in cameras:
        mine = [f for f in files if f.camera == cam.id and f.joined_into is None]
        mine.sort(key=lambda f: (f.start is None, f.start or 0.0, f.path))
        current: list[FootageFile] = []
        for f in mine:
            if current and continuation_problem(current[-1], f) is not None:
                out.append(_recording(current))
                current = []
            current.append(f)
        if current:
            out.append(_recording(current))
    by_path = {f.path: f for f in files}
    for rec in out:
        if len(rec.files) == 1 and rec.files[0] in parts:
            names = by_path[rec.files[0]].joined_from or []
            rec.parts = sorted(parts[rec.files[0]], key=lambda p: names.index(Path(p).name))
    return out


def _recording(files: list[FootageFile]) -> Recording:
    first = files[0]
    return Recording(
        camera=first.camera,
        files=[f.path for f in files],
        start=first.start,
        duration=sum(f.duration or 0.0 for f in files),
        width=first.width,
        height=first.height,
        fps=first.fps,
        fov=first.fov,
        stabilization=first.stabilization,
        join=join_command([f.path for f in files]) if len(files) > 1 else None,
    )


def _differs(a: Recording, b: Recording) -> list[str]:
    out = []
    if (a.width, a.height) != (b.width, b.height):
        out.append("resolution")
    if not _same_fps(a.fps, b.fps):
        out.append("frame rate")
    if a.fov is not None and b.fov is not None and a.fov != b.fov:
        out.append("FOV")
    if (
        a.stabilization is not None
        and b.stabilization is not None
        and a.stabilization != b.stabilization
    ):
        out.append("stabilization")
    return out


def _pair_offset(a: Recording, b: Recording, by_path: dict[str, FootageFile]):
    from openpitch.core.stitch.sync import estimate_offset

    fa, fb = by_path[a.files[0]], by_path[b.files[0]]
    return estimate_offset(
        (fa.created, fb.created), (fa.modified, fb.modified), (fa.duration, fb.duration)
    )


def fov_name(fov: str | None) -> str:
    if fov is None:
        return "-"
    return FOV_NAMES.get(fov, fov)


def describe(rec: Recording) -> str:
    fps = f"{rec.fps:.2f}" if rec.fps else "?"
    return f"{rec.width}x{rec.height} at {fps} fps"


def check_footage(paths: Iterable[str | os.PathLike[str]]) -> FootageReport:
    """Read every video under ``paths`` (files or folders, recursively), group the files
    into cameras and recordings, pair the recordings of different cameras and collect
    the warnings."""
    files: list[FootageFile] = []
    errors: dict[str, str] = {}
    for path in find_videos(paths):
        try:
            files.append(read_file(path))
        except (ValueError, OSError) as e:
            errors[str(path)] = str(e)
    _mark_joined(files)
    by_path = {f.path: f for f in files}
    cameras = _cameras(files)
    label = {c.id: c.label for c in cameras}
    recordings = _recordings(files, cameras)

    def name(i: int) -> str:
        return f"{label[recordings[i].camera]}/{recordings[i].name}"

    pairs: list[Pair] = []
    warnings: list[FootageWarning] = []
    for ci, ca in enumerate(cameras):
        for cb in cameras[ci + 1 :]:
            for i, ra in enumerate(recordings):
                if ra.camera != ca.id or ra.start is None:
                    continue
                for j, rb in enumerate(recordings):
                    if rb.camera != cb.id or rb.start is None:
                        continue
                    overlap = min(ra.end, rb.end) - max(ra.start, rb.start)  # type: ignore[type-var]
                    shorter = min(ra.duration, rb.duration)
                    if overlap < MIN_OVERLAP or overlap < MIN_SHARE * shorter:
                        continue
                    estimate = _pair_offset(ra, rb, by_path)
                    pairs.append(
                        Pair(
                            a=i,
                            b=j,
                            overlap=overlap,
                            offset=estimate.offset,
                            offset_from=estimate.source,
                            differs=_differs(ra, rb),
                        )
                    )

    for p in pairs:
        if p.differs:
            ra, rb = recordings[p.a], recordings[p.b]
            details = []
            if "resolution" in p.differs or "frame rate" in p.differs:
                details.append(f"{describe(ra)} against {describe(rb)}")
            if "FOV" in p.differs:
                details.append(f"FOV {fov_name(ra.fov)} against {fov_name(rb.fov)}")
            if "stabilization" in p.differs:
                details.append(
                    f"stabilization {'on' if ra.stabilization else 'off'} against"
                    f" {'on' if rb.stabilization else 'off'}"
                )
            warnings.append(
                FootageWarning(
                    kind="mismatch",
                    message=f"{name(p.a)} and {name(p.b)} differ in"
                    f" {', '.join(p.differs)}: {'; '.join(details)}",
                    recordings=[p.a, p.b],
                )
            )
    if len(cameras) > 1:
        for i, rec in enumerate(recordings):
            for cam in cameras:
                if cam.id == rec.camera:
                    continue
                partners = [
                    p.b if p.a == i else p.a
                    for p in pairs
                    if i in (p.a, p.b) and recordings[p.b if p.a == i else p.a].camera == cam.id
                ]
                if len(partners) > 1:
                    warnings.append(
                        FootageWarning(
                            kind="several partners",
                            message=f"{name(i)} overlaps {len(partners)} recordings of"
                            f" {cam.label}: {', '.join(name(k) for k in partners)}",
                            recordings=[i, *partners],
                        )
                    )
        for i, rec in enumerate(recordings):
            if not any(i in (p.a, p.b) for p in pairs):
                why = "" if rec.start is not None else " (no start time)"
                warnings.append(
                    FootageWarning(
                        kind="no partner",
                        message=f"{name(i)} overlaps no recording of another camera{why}",
                        recordings=[i],
                    )
                )
    for i, rec in enumerate(recordings):
        if rec.fov is None:
            continue
        problems = []
        if rec.fov not in {fov for fov, _ in CALIBRATED}:
            problems.append(f"FOV {fov_name(rec.fov)} has no lens profile")
        if rec.stabilization:
            problems.append(
                "stabilization on (it crops, has no lens profile, and the geometry varies"
                " over time: bad for stitching)"
            )
        if problems:
            warnings.append(
                FootageWarning(
                    kind="settings",
                    message=f"{name(i)}: {'; '.join(problems)}",
                    recordings=[i],
                )
            )
    return FootageReport(
        files=files,
        cameras=cameras,
        recordings=recordings,
        pairs=pairs,
        warnings=warnings,
        errors=errors,
    )


# -- the files of a match -------------------------------------------------------------


class MatchFile(BaseModel):
    """A file that may belong to the same match as a given video (``match_files``)."""

    path: str
    start: float | None
    duration: float | None
    #: Recorded on the same day (local time) as the given video, or it is that video.
    same_day: bool
    #: The given video itself.
    current: bool = False
    #: A joined file (``openpitch join``): the number of parts it was made of.
    parts: int = 0


def match_files(video: str | os.PathLike[str]) -> list[MatchFile]:
    """The files in ``video``'s folder from the same camera (serial, else the folder),
    sorted by start: the recordings that may belong to the same match. A file joined
    from parts (docs/decisions/0015) stands for them: its parts are left out, by its
    lineage. A joined file in the match folder counts with its camera folder, and the
    folder above a part is looked in too (0036). Unless ``video`` itself is a part,
    then the joined file is left out. Files that cannot be read are left out; ``video``
    is always in the list."""
    video = Path(video)
    # A joined file in the match folder and its camera folder belong together (0036).
    folders = {video.parent, video.parent.parent}
    if _JOINED_NAME.fullmatch(video.stem):
        folders.add(video.parent / _JOINED_NAME.fullmatch(video.stem)[1])
    names = sorted(
        p for folder in folders if folder.is_dir() for p in folder.iterdir() if p.is_file()
    )
    files: list[FootageFile] = []
    current: FootageFile | None = None
    for path in find_videos([*names, video]):
        try:
            f = read_file(path)
        except (ValueError, OSError):
            continue
        files.append(f)
        if path.resolve() == video.resolve():
            current = f
    if current is None:
        return [MatchFile(path=str(video), start=None, duration=None, same_day=True, current=True)]
    mine = [f for f in files if f.camera == current.camera]
    present = {Path(f.path).name for f in mine}
    hidden: set[str] = set()
    for f in mine:
        parts = [p for p in f.joined_from or [] if p in present]
        if not parts:
            continue
        if Path(current.path).name in parts:
            hidden.add(Path(f.path).name)  # the open video is a part: keep the parts
        else:
            hidden.update(parts)
    hidden.discard(Path(current.path).name)

    def day(f: FootageFile):
        return None if f.start is None else _dt.datetime.fromtimestamp(f.start).date()

    out = [
        MatchFile(
            path=f.path,
            start=f.start,
            duration=f.duration,
            same_day=f is current or (day(f) is not None and day(f) == day(current)),
            current=f is current,
            parts=len(f.joined_from or []),
        )
        for f in mine
        if Path(f.path).name not in hidden
    ]
    out.sort(key=lambda m: (m.start is None, m.start or 0.0, m.path))
    return out
