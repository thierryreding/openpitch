# SPDX-License-Identifier: GPL-3.0-or-later
"""Upload files to shared storage, e.g. recodes for coaches (docs/design/sharing.md).

Destinations live in the user's config file (``openpitch.core.config``), never in the
repository, since they may name clubs and teams::

    [upload]
    default = "club"                 # optional: used when no destination is given

    [upload.club]
    backend = "rclone"               # the only backend so far (the default)
    remote = "drive:Club/Videos"     # an rclone path: remote name and folder
    args = ["--drive-chunk-size", "128M"]   # extra rclone options (optional)
    rclone = "rclone"                # the rclone program (optional)

Uploads only ever copy: nothing on the destination is deleted, and a different file of
the same name is not replaced unless asked to. Files already there unchanged are skipped.

rclone (rclone.org, Linux, Windows and macOS) talks to Google Drive, OneDrive, Dropbox,
Nextcloud, S3 and many more; ``rclone config`` sets up a remote once per user.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, ValidationError

#: Called with the fraction done (0.0 .. 1.0). It may raise to cancel.
ProgressCallback = Callable[[float], None]

INSTALL_HINT = (
    "install rclone from https://rclone.org/downloads/ (Windows: winget install"
    " Rclone.Rclone, macOS: brew install rclone) and set up a remote with 'rclone config'"
)


class UploadError(RuntimeError):
    """An upload could not start or did not complete."""


class Destination(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    backend: Literal["rclone"] = "rclone"
    #: Backend-specific location; for rclone a path such as "drive:Club/Videos".
    remote: str
    #: Extra backend options, e.g. ["--drive-chunk-size", "128M"].
    args: tuple[str, ...] = ()
    #: The rclone program (a name on PATH, or a full path).
    rclone: str = "rclone"

    def target(self, folder: str | None = None) -> str:
        """The destination path, with ``folder`` (relative, "/"-separated) appended."""
        if not folder:
            return self.remote
        parts = PurePosixPath(folder.replace("\\", "/")).parts
        if not parts or folder.startswith(("/", "\\")) or ".." in parts:
            raise ValueError(f"folder {folder!r} must be a relative path without '..'")
        base = self.remote if self.remote.endswith((":", "/")) else self.remote + "/"
        return base + "/".join(parts)


def destinations(config: dict[str, Any]) -> tuple[dict[str, Destination], str | None]:
    """The configured destinations by name, and the default destination's name."""
    section = config.get("upload", {})
    if not isinstance(section, dict):
        raise UploadError("[upload] in the config file must be a table")
    default = section.get("default")
    found = {}
    for name, value in section.items():
        if name == "default":
            continue
        if not isinstance(value, dict):
            raise UploadError(f"[upload.{name}] in the config file must be a table")
        try:
            found[name] = Destination(name=name, **value)
        except ValidationError as e:
            problems = "; ".join(
                f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()
            )
            raise UploadError(f"[upload.{name}] in the config file: {problems}") from None
    if default is not None and default not in found:
        raise UploadError(f"[upload] default = {default!r} is not a configured destination")
    return found, default


def get_destination(config: dict[str, Any], name: str | None = None) -> Destination:
    """The destination ``name``, else the default one, else the only one configured."""
    found, default = destinations(config)
    if not found:
        raise UploadError("no upload destinations configured")
    name = name or default or (next(iter(found)) if len(found) == 1 else None)
    if name is None:
        raise UploadError(f"several destinations configured ({', '.join(found)}): choose one")
    if name not in found:
        raise UploadError(f"unknown destination {name!r} (configured: {', '.join(found)})")
    return found[name]


class UploadResult(BaseModel):
    target: str
    files: list[str]
    total_bytes: int
    #: Bytes actually sent; files already on the destination unchanged are skipped.
    transferred_bytes: int
    dry_run: bool
    seconds: float


class Backend(Protocol):
    def upload(
        self,
        destination: Destination,
        files: Sequence[Path],
        target: str,
        *,
        dry_run: bool,
        replace: bool,
        progress: ProgressCallback | None,
    ) -> int:
        """Copy ``files`` into ``target``; return the bytes transferred."""


class RcloneBackend:
    """``rclone copy`` with an explicit file list, once per source directory."""

    def upload(
        self,
        destination: Destination,
        files: Sequence[Path],
        target: str,
        *,
        dry_run: bool,
        replace: bool,
        progress: ProgressCallback | None,
    ) -> int:
        groups: dict[Path, list[Path]] = defaultdict(list)
        for f in files:
            groups[f.parent].append(f)
        total = max(1, sum(f.stat().st_size for f in files))
        done = 0
        for directory, group in groups.items():
            size = sum(f.stat().st_size for f in group)

            def report(sent: int, done: int = done) -> None:
                if progress is not None:
                    progress(min(0.999, (done + sent) / total))

            sent = self._copy(destination, directory, group, target, dry_run, replace, report)
            done += sent if not dry_run else size
        if progress is not None:
            progress(1.0)
        return 0 if dry_run else done

    def _copy(
        self,
        destination: Destination,
        directory: Path,
        group: list[Path],
        target: str,
        dry_run: bool,
        replace: bool,
        report: Callable[[int], None],
    ) -> int:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("".join(p.name + "\n" for p in group))
            listing = f.name
        command = [
            destination.rclone,
            "copy",
            str(directory),
            target,
            "--files-from-raw",
            listing,
            "--no-traverse",  # do not list the whole destination folder
            "--use-json-log",
            "--stats",
            "1s",
            "--stats-log-level",
            "NOTICE",
        ]
        if not replace:
            command.append("--immutable")  # fail rather than replace a different file
        if dry_run:
            command.append("--dry-run")
        command += destination.args
        try:
            try:
                proc = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
            except FileNotFoundError:
                raise UploadError(f"{destination.rclone!r} not found: {INSTALL_HINT}") from None
            errors, sent = [], 0
            try:
                for line in proc.stderr:
                    record = _json(line)
                    if record is None:
                        if line.strip():
                            errors.append(line.strip())
                        continue
                    if record.get("level") in ("error", "critical", "fatal"):
                        errors.append(_error(record))
                    stats = record.get("stats")
                    if isinstance(stats, dict):
                        sent = int(stats.get("bytes") or 0)
                        report(sent)
                code = proc.wait()
            except BaseException:
                _stop(proc)
                raise
        finally:
            os.unlink(listing)
        if code != 0:
            detail = "; ".join(dict.fromkeys(e for e in errors if e))
            raise UploadError(detail or f"rclone exited with code {code}")
        return sent


def _error(record: dict) -> str:
    """A readable message from an rclone error log record ("" for retry noise)."""
    msg = str(record.get("msg", "")).strip()
    if msg.startswith(("Can't retry", "Attempt ")):
        return ""
    if "immutable file modified" in msg:
        msg = "differs from the file of that name on the destination (--replace replaces it)"
    name = record.get("object")
    return f"{name}: {msg}" if name else msg


def _json(line: str) -> dict | None:
    try:
        value = json.loads(line)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _stop(proc: subprocess.Popen) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


BACKENDS: dict[str, Backend] = {"rclone": RcloneBackend()}


def upload(
    files: Sequence[str | os.PathLike[str]],
    destination: Destination,
    folder: str | None = None,
    *,
    dry_run: bool = False,
    replace: bool = False,
    progress: ProgressCallback | None = None,
) -> UploadResult:
    """Copy ``files`` to ``destination`` (into ``folder`` below it).

    Files keep their names. Two files with the same name are an error: one would replace
    the other on the destination.
    """
    paths = [Path(f).resolve() for f in files]
    if not paths:
        raise UploadError("no files to upload")
    for p in paths:
        if not p.is_file():
            raise UploadError(f"{p}: not a file")
    names = [p.name for p in paths]
    clashes = sorted({n for n in names if names.count(n) > 1})
    if clashes:
        raise UploadError(f"several files named {', '.join(clashes)}")
    target = destination.target(folder)
    started = time.perf_counter()
    sent = BACKENDS[destination.backend].upload(
        destination, paths, target, dry_run=dry_run, replace=replace, progress=progress
    )
    return UploadResult(
        target=target,
        files=[str(p) for p in paths],
        total_bytes=sum(p.stat().st_size for p in paths),
        transferred_bytes=sent,
        dry_run=dry_run,
        seconds=time.perf_counter() - started,
    )


def has_lineage(path: str | os.PathLike[str]) -> bool | None:
    """True if a video carries OpenPitch provenance (made by clip or recode), False if
    not (likely an original recording), None if it is not a readable video."""
    import av

    from openpitch.core.video.provenance import read_provenance

    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                return None
            return bool(read_provenance(dict(container.metadata)))
    except (av.FFmpegError, OSError):
        return None
