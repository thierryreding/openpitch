# SPDX-License-Identifier: GPL-3.0-or-later
"""Every file OpenPitch keeps for a video, and what can be tidied up (docs/decisions/0018).

``status(paths)`` finds the videos among ``paths`` (like ``openpitch footage``) and, per
video, its files next to it (``<video file name><suffix>``), in the user data directory
and in the cache (by its fingerprint), with sizes, which copy is in use, stale copies,
how many lines of a user file are history (``compact`` would drop them), and machine
output that can be deleted. It writes nothing.

Machine output is *cleanable* only where that is certain to lose nothing:
- the analyses, motion, whistles and caches of a video that is a part of a joined file
  (docs/decisions/0015) found among ``paths`` in the same folder: the joined file stands
  for it;
- a copy of machine output that is not used: a motion file in the data directory when
  one next to the video wins, an analysis in the data directory that is the same as the
  one of the same name next to the video;
- a frame index of an older index version.

Everything else is listed only: several analysis runs of a video (which to keep is the
user's call), files of videos not among ``paths`` ("video not found here": the video
may be on another disk), backups, and leftovers of interrupted writes.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel


@dataclass(frozen=True)
class Kind:
    name: str
    suffix: str
    #: Folder in the user data directory.
    folder: str
    #: People's work: never cleaned.
    user: bool
    #: Which copy is read when there is one next to the video and one in the data
    #: directory: "data", "beside", or "all" (every analysis is a run of its own).
    wins: Literal["data", "beside", "all"]


KINDS = (
    Kind("annotations", ".annotations.jsonl", "annotations", True, "data"),
    Kind("labels", ".labels.jsonl", "labels", True, "data"),
    Kind("whistles", ".whistles.jsonl", "whistles", False, "data"),
    Kind("motion", ".motion.jsonl", "motion", False, "beside"),
    Kind("analysis", ".analysis.jsonl", "analyses", False, "all"),
    Kind("colors", ".colors.jsonl", "analyses", False, "all"),
)
KIND = {k.name: k for k in KINDS}

Where = Literal["beside", "data", "cache"]


class DataFile(BaseModel):
    path: str
    #: A ``Kind`` name, or ``frame-index``, ``proxy`` (cache), ``backup`` (kept by
    #: compact or move-back), ``partial`` (left by an interrupted write).
    kind: str
    where: Where
    size: int
    #: People's work (annotations, labels, backups of them): never cleaned.
    user: bool
    #: Read by OpenPitch for this video.
    in_use: bool = True
    #: A copy next to the video compared with the one in the data directory:
    #: ``same``, ``behind`` (a strict prefix of it: the data copy has more lines), or
    #: ``conflict`` (they differ otherwise).
    stale: Literal["same", "behind", "conflict"] | None = None
    #: User files: complete lines, and how many of them ``compact`` would drop.
    lines: int | None = None
    history: int | None = None
    #: Analyses: the stage (detect, track) and view of the run.
    run: str | None = None
    #: Machine output that can be deleted (``clean``), and why.
    cleanable: bool = False
    #: The data directory copy can go next to the video (``move_back``).
    movable: bool = False
    notes: list[str] = []


class VideoData(BaseModel):
    video: str
    content_hash: str | None = None
    #: Its folder can be written (files can go next to it).
    writable: bool = False
    #: The joined file (docs/decisions/0015) among the paths that stands for this one.
    joined_into: str | None = None
    files: list[DataFile] = []
    error: str | None = None


class DataStatus(BaseModel):
    data_dir: str
    cache_dir: str
    videos: list[VideoData] = []
    #: Files in the data directory whose video is not among the paths.
    elsewhere: list[DataFile] = []
    #: Cache entries of videos not among the paths (count, bytes): rebuildable.
    other_cache: tuple[int, int] = (0, 0)

    def cleanable(self) -> list[DataFile]:
        return [f for v in self.videos for f in v.files if f.cleanable]

    def movable(self) -> list[tuple[VideoData, DataFile]]:
        return [(v, f) for v in self.videos for f in v.files if f.movable]


# -- file comparison ----------------------------------------------------------------------


def relation(a: Path, b: Path, chunk: int = 1 << 20) -> Literal["same", "prefix", "differs"]:
    """How the bytes of ``a`` relate to ``b``: the same, a strict prefix of ``b``, or
    neither. Reads both in chunks (analyses can be large)."""
    size_a, size_b = a.stat().st_size, b.stat().st_size
    if size_a > size_b:
        return "differs"
    with a.open("rb") as fa, b.open("rb") as fb:
        while True:
            x = fa.read(chunk)
            if not x:
                break
            if fb.read(len(x)) != x:
                return "differs"
    return "same" if size_a == size_b else "prefix"


def _copy_state(beside: Path, data: Path) -> Literal["same", "behind", "conflict"]:
    r = relation(beside, data)
    return {"same": "same", "prefix": "behind", "differs": "conflict"}[r]  # type: ignore[return-value]


# -- the data directory and cache --------------------------------------------------------


def stem(content_hash: str) -> str:
    scheme, _, digest = content_hash.partition(":")
    return f"{scheme}-{digest}"


@dataclass
class _Entry:
    path: Path
    kind: str
    where: Where
    #: ``<scheme>-<digest>`` of the video it belongs to.
    stem: str
    #: The rest of the name after the stem (e.g. ``.tracks.analysis.jsonl``).
    rest: str


def _scan_data(data: Path) -> list[_Entry]:
    out = []
    for kind in KINDS:
        folder = data / kind.folder
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue
            name = path.name
            hidden = name.startswith(".")
            first, _, rest = name.lstrip(".").partition(".")
            rest = "." + rest
            if hidden or rest.endswith(".partial"):
                what = "partial"
            elif rest.endswith(".bak"):
                what = "backup"
            elif rest == kind.suffix or (kind.name == "analysis" and rest.endswith(kind.suffix)):
                what = kind.name
            else:
                continue  # not ours: never classified, never touched
            out.append(_Entry(path, what, "data", first, rest))
    return out


def _scan_cache(cache: Path) -> list[_Entry]:
    out = []
    index = cache / "frame-index"
    if index.is_dir():
        for path in sorted(index.glob("*.npz")):
            name = path.name
            if ".tmp." in name or "-v" not in name:
                continue
            first, _, version = name[: -len(".npz")].rpartition("-v")
            out.append(_Entry(path, "frame-index", "cache", first, f"-v{version}"))
    proxies = cache / "proxies"
    if proxies.is_dir():
        for path in sorted(proxies.glob("*.mp4")):
            out.append(_Entry(path, "proxy", "cache", path.name[: -len(".mp4")], ".mp4"))
    return out


# -- next to the video ---------------------------------------------------------------------


def _beside(video: Path, content_hash: str) -> list[tuple[Path, str]]:
    """Files next to ``video`` named after it: (path, kind)."""
    from openpitch.core.schema.analysis import read_header as analysis_header

    out: list[tuple[Path, str]] = []
    prefix = video.name
    try:
        names = sorted(
            p for p in video.parent.iterdir() if p.name.startswith((prefix, "." + prefix))
        )
    except OSError:
        return out
    for path in names:
        if path == video or not path.is_file():
            continue
        if path.name.startswith("."):
            if path.name.endswith(".partial"):
                out.append((path, "partial"))
            continue
        rest = path.name[len(prefix) :]
        if rest.endswith(".bak") and any(rest.startswith(k.suffix) for k in KINDS):
            out.append((path, "backup"))
            continue
        for kind in KINDS:
            if rest == kind.suffix:
                out.append((path, kind.name))
                break
            if kind.name == "analysis" and rest.endswith(kind.suffix) and rest.startswith("."):
                # <video file name>.<view or stage>.analysis.jsonl, by its header's video
                header = analysis_header(path)
                if header is not None and header.video.content_hash == content_hash:
                    out.append((path, kind.name))
                break
    return out


def _lines(path: Path) -> tuple[int | None, int | None, list[str]]:
    from openpitch.core.data.compact import plan

    try:
        p = plan(path)
    except (ValueError, OSError) as exc:
        return None, None, [f"cannot be read: {exc}"]
    notes = ["ends in a torn line (a crash during a write)"] if p.torn else []
    return p.lines, p.history, notes


def _run(path: Path) -> str | None:
    from openpitch.core.schema.analysis import DEFAULT_VIEW, read_header

    header = read_header(path)
    if header is None:
        return None
    stage = str(header.params.get("stage") or "detect")
    return stage if header.view.id == DEFAULT_VIEW else f"{stage}, view {header.view.id}"


def _writable(folder: Path) -> bool:
    return os.access(folder, os.W_OK)


def _video_files(
    video: Path, content_hash: str, entries: list[_Entry], writable: bool
) -> list[DataFile]:
    files: list[DataFile] = []
    beside = _beside(video, content_hash)
    beside_by_kind: dict[str, list[Path]] = {}
    for path, kind in beside:
        beside_by_kind.setdefault(kind, []).append(path)
    mine = [e for e in entries if e.stem == stem(content_hash)]
    data_by_kind: dict[str, list[_Entry]] = {}
    for e in mine:
        data_by_kind.setdefault(e.kind, []).append(e)

    def entry(path: Path, kind: str, where: Where, **kw) -> DataFile:
        kw.setdefault("user", KIND[kind].user if kind in KIND else kind == "backup")
        return DataFile(path=str(path), kind=kind, where=where, size=path.stat().st_size, **kw)

    for kind in KINDS:
        here = beside_by_kind.get(kind.name, [])
        there = [e.path for e in data_by_kind.get(kind.name, [])]
        if kind.wins == "all":
            for path in here:
                files.append(entry(path, kind.name, "beside", run=_run(path)))
            for path in there:
                target = video.with_name(video.name + path.name[len(stem(content_hash)) :])
                f = entry(path, kind.name, "data", run=_run(path))
                if target.exists():
                    if relation(target, path) == "same":
                        f.in_use, f.cleanable = False, True
                        f.notes.append(f"the same as {target.name} next to the video")
                    else:
                        f.notes.append(f"differs from {target.name} next to the video")
                elif writable:
                    f.movable = True
                    f.notes.append("the folder can be written: `data move-back` moves it there")
                files.append(f)
            continue
        b = here[0] if here else None
        d = there[0] if there else None
        if b is not None:
            f = entry(b, kind.name, "beside")
            if d is not None and kind.wins == "data":
                f.in_use = False
                f.stale = _copy_state(b, d)
                f.notes.append(
                    {
                        "same": "the same as the copy in the data directory, which is used",
                        "behind": "behind the copy in the data directory, which is used",
                        "conflict": "differs from the copy in the data directory, which is"
                        " used: `data move-back --force` keeps this one as .bak",
                    }[f.stale]
                )
            files.append(f)
        if d is not None:
            f = entry(d, kind.name, "data")
            if b is not None and kind.wins == "beside":
                f.in_use, f.cleanable = False, True
                f.notes.append("not used: the file next to the video wins")
            elif writable and (b is None or os.access(b, os.W_OK)):
                f.movable = b is None or relation(b, d) != "differs"
                f.notes.append(
                    "the folder can be written: `data move-back` moves it there"
                    if f.movable
                    else "the folder can be written, but the file there differs"
                )
            elif not writable:
                f.notes.append("the video's folder is read-only")
            files.append(f)
    for kind in ("backup", "partial"):
        for path in beside_by_kind.get(kind, []):
            files.append(entry(path, kind, "beside", in_use=False))
        for e in data_by_kind.get(kind, []):
            files.append(entry(e.path, kind, "data", in_use=False))
    for f in files:
        if f.kind in ("annotations", "labels"):
            f.lines, f.history, notes = _lines(Path(f.path))
            f.notes += notes
        if f.kind == "partial":
            f.notes.append("left by an interrupted write; never deleted by OpenPitch")
    runs = Counter(f.run for f in files if f.kind == "analysis" and f.in_use)
    for f in files:
        if f.kind == "analysis" and runs[f.run] > 1:
            f.notes.append(f"{runs[f.run]} runs of {f.run}: which to keep is your choice")
    from openpitch.core.video.index import INDEX_VERSION

    for e in data_by_kind.get("frame-index", []) + data_by_kind.get("proxy", []):
        f = entry(e.path, e.kind, "cache")
        if e.kind == "frame-index" and e.rest != f"-v{INDEX_VERSION}":
            f.in_use, f.cleanable = False, True
            f.notes.append("made by an older OpenPitch")
        files.append(f)
    return files


def _joined(videos: list[Path]) -> dict[Path, Path]:
    """part -> the joined file among ``videos`` (same camera, in the part's folder or the
    one above) that stands for it (docs/decisions/0015, 0036)."""
    from openpitch.core.video.footage import read_file

    facts = {}
    for v in videos:
        try:
            facts[v] = read_file(v)
        except (ValueError, OSError):
            continue
    # A joined file lies next to its parts (0015) or in the folder above (0036).
    by_name = {(f.camera, v.name): v for v, f in facts.items()}
    out: dict[Path, Path] = {}
    for v, f in facts.items():
        for name in f.joined_from or []:
            part = by_name.get((f.camera, name))
            if part is not None and v.parent not in (part.parent, part.parent.parent):
                continue
            if part is not None and part != v:
                out[part] = v
    return out


#: Kinds a part of a joined file no longer needs.
PART_CLEANABLE = {"analysis", "colors", "motion", "whistles", "frame-index", "proxy"}


def video_status(video: str | os.PathLike[str], content_hash: str) -> DataStatus:
    """The files of one video whose fingerprint is known (for Studio: no scan of the
    folder, no fingerprinting, no joined files)."""
    from openpitch.core.cache import cache_dir
    from openpitch.core.datadir import data_dir

    video = Path(video)
    data, cache = data_dir(), cache_dir()
    entries = [e for e in _scan_data(data) + _scan_cache(cache) if e.stem == stem(content_hash)]
    v = VideoData(video=str(video), content_hash=content_hash, writable=_writable(video.parent))
    v.files = _video_files(video, content_hash, entries, v.writable)
    return DataStatus(data_dir=str(data), cache_dir=str(cache), videos=[v])


def status(paths, progress=None) -> DataStatus:
    """The files of the videos among ``paths`` (files or folders, recursively)."""
    from openpitch.core.cache import cache_dir
    from openpitch.core.datadir import data_dir
    from openpitch.core.fingerprint import fingerprint
    from openpitch.core.video.footage import find_videos

    data, cache = data_dir(), cache_dir()
    entries = _scan_data(data) + _scan_cache(cache)
    videos = find_videos(paths)
    joined = _joined(videos)
    result = DataStatus(data_dir=str(data), cache_dir=str(cache))
    seen: set[str] = set()
    for i, video in enumerate(videos):
        if progress is not None:
            progress(i, len(videos), video)
        v = VideoData(video=str(video), writable=_writable(video.parent))
        try:
            v.content_hash = fingerprint(video)
            v.files = _video_files(video, v.content_hash, entries, v.writable)
        except OSError as exc:
            v.error = str(exc)
            result.videos.append(v)
            continue
        seen.add(stem(v.content_hash))
        if video in joined:
            v.joined_into = str(joined[video])
            for f in v.files:
                if f.kind in PART_CLEANABLE and not f.cleanable:
                    f.cleanable = True
                    f.notes.append(f"a part of {joined[video].name}, which stands for it")
        result.videos.append(v)
    others = 0, 0
    for e in entries:
        if e.stem in seen:
            continue
        if e.where == "cache":
            others = others[0] + 1, others[1] + e.path.stat().st_size
            continue
        user = KIND[e.kind].user if e.kind in KIND else e.kind == "backup"
        result.elsewhere.append(
            DataFile(
                path=str(e.path),
                kind=e.kind,
                where="data",
                size=e.path.stat().st_size,
                user=user,
                in_use=False,
                notes=["video not found here"],
            )
        )
    result.other_cache = others
    return result
