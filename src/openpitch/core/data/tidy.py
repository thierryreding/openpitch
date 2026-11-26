# SPDX-License-Identifier: GPL-3.0-or-later
"""Moving data directory copies back next to their videos, and deleting machine output
that is no longer needed (docs/decisions/0018).

``move_back``: a file went to the data directory because the video's folder could not
be written (docs/decisions/0011), and keeps winning after the folder is writable again.
Moving it back writes ``.<name>.partial`` next to the video, syncs it, puts it in place
with ``os.replace``, reads it back and compares it with the data directory copy, and
only then deletes that copy. A file already next to the video must be a prefix of the
data directory copy (it is older: the copy has only more lines), else that file is
refused, unless ``force``, which keeps the file next to the video as ``.bak``. If the
data directory copy changes while it is moved (Studio appended to it), it is not
deleted: it still wins, so nothing is lost, and moving it again finishes the job.

``clean``: deletes the files ``status`` marked cleanable. It refuses anything else:
user files, backups, leftovers, videos, files it cannot classify.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from openpitch.core.data.compact import backup_path, fsync_dir
from openpitch.core.data.status import KIND, DataFile, DataStatus, VideoData, relation, stem
from openpitch.core.schema.userfile import file_stamp


class Moved(BaseModel):
    source: str
    target: str
    kind: str
    size: int
    action: Literal["moved", "would move", "refused", "left"]
    reason: str | None = None
    #: The file that was next to the video, kept (``force``).
    backup: str | None = None


def target_of(video: Path, content_hash: str, source: Path) -> Path:
    """Where a data directory file of ``video`` goes next to it: the video's name and
    the rest of the file's name after the fingerprint."""
    return video.with_name(video.name + source.name[len(stem(content_hash)) :])


def _copy(source: Path, tmp: Path) -> None:
    with source.open("rb") as src, tmp.open("wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
        dst.flush()
        os.fsync(dst.fileno())


def _plan(v: VideoData, f: DataFile, force: bool) -> tuple[Path, str | None, bool]:
    """(target, why it is refused or left, whether to keep the target as .bak)."""
    video = Path(v.video)
    source = Path(f.path)
    target = target_of(video, v.content_hash or "", source)
    if not v.writable:
        return target, "the video's folder is read-only", False
    if f.kind == "motion" and target.exists():
        return target, "not used (the file next to the video wins): `data clean` deletes it", False
    if not target.exists():
        return target, None, False
    if relation(target, source) == "differs":
        if force:
            return target, None, True
        return (
            target,
            f"{target.name} next to the video differs from it (not an older version);"
            " --force keeps that one as .bak",
            False,
        )
    if not os.access(target, os.W_OK):
        if force:
            return target, None, True
        return (
            target,
            f"{target.name} next to the video is read-only; --force keeps it as .bak",
            False,
        )
    return target, None, False


def move_back(status: DataStatus, *, force: bool = False, dry_run: bool = False) -> list[Moved]:
    """Move the data directory copies of the videos in ``status`` next to them."""
    out: list[Moved] = []
    for v in status.videos:
        for f in v.files:
            if f.where != "data" or f.kind not in KIND or v.content_hash is None:
                continue
            if f.kind == "analysis" and not f.in_use:
                continue  # the same as the one next to the video: `clean` deletes it
            target, refused, keep = _plan(v, f, force)
            m = Moved(source=f.path, target=str(target), kind=f.kind, size=f.size, action="left")
            if refused is not None:
                m.action = "left" if not v.writable or f.kind == "motion" else "refused"
                m.reason = refused
            elif dry_run:
                m.action = "would move"
                if keep:
                    m.reason = f"keeps {target.name} as .bak"
            else:
                try:
                    m.backup = _move(Path(f.path), target, keep)
                    m.action = "moved"
                except _Changed as exc:
                    m.action, m.reason = "refused", str(exc)
                except OSError as exc:
                    m.action, m.reason = "refused", f"could not be moved: {exc}"
            out.append(m)
    return out


class _Changed(OSError):
    pass


def _move(source: Path, target: Path, keep: bool) -> str | None:
    before = file_stamp(source)
    tmp = target.with_name(f".{target.name}.partial")
    kept: Path | None = None
    try:
        _copy(source, tmp)
        if relation(tmp, source) != "same":
            raise OSError("the copy does not read back the same")
        if keep and target.exists():
            kept = backup_path(target)
            os.replace(target, kept)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    fsync_dir(target.parent)
    if file_stamp(source) != before:
        raise _Changed(
            "changed while it was moved (still in use?); it is kept and still wins, move it again"
        )
    if relation(target, source) != "same":
        raise OSError(f"{target} does not read back the same; the data directory copy is kept")
    source.unlink()
    return str(kept) if kept is not None else None


#: Suffixes of files ``clean`` never deletes, whatever it is told.
NEVER = (".annotations.jsonl", ".labels.jsonl", ".bak", ".partial")


def clean(files: list[DataFile]) -> list[tuple[DataFile, str | None]]:
    """Delete ``files`` (from ``DataStatus.cleanable``): (file, error or None) each.
    Refuses files that are not cleanable machine output."""
    from openpitch.core.video.footage import VIDEO_SUFFIXES

    out: list[tuple[DataFile, str | None]] = []
    for f in files:
        path = Path(f.path)
        if (
            not f.cleanable
            or f.user
            or f.kind in ("annotations", "labels", "backup", "partial")
            or path.name.endswith(NEVER)
            or (f.where != "cache" and path.suffix.lower() in VIDEO_SUFFIXES)
        ):
            out.append((f, "not machine output that can be cleaned; left alone"))
            continue
        try:
            if path.stat().st_size != f.size:
                out.append((f, "changed since it was listed; left alone"))
                continue
            path.unlink()
        except OSError as exc:
            out.append((f, str(exc)))
            continue
        out.append((f, None))
    return out


def movable_for(video: str | os.PathLike[str], content_hash: str) -> list[DataFile]:
    """The data directory files of one video that ``move_back`` moves without ``force``."""
    from openpitch.core.data.status import video_status

    return [f for f in video_status(video, content_hash).videos[0].files if f.movable]
