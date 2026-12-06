# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch data``: list, move back, compact and clean up the files of videos
(docs/decisions/0018)."""

from __future__ import annotations

import re
from pathlib import Path

import click


def _size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    raise AssertionError


@click.group("data")
def data_cmd() -> None:
    """The files OpenPitch keeps for videos: list, move back, compact, clean up."""


@data_cmd.command("compact")
@click.argument("targets", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--no-backup", is_flag=True, help="Do not keep the old file as <file>.bak.")
def compact_cmd(targets: tuple[Path, ...], no_backup: bool) -> None:
    """Rewrite annotations or labels files to their current state.

    Each TARGET is such a file, or a video (its annotations and labels files are
    compacted). Earlier versions of records, suggestions a later run replaced, and
    deletes that no longer matter are dropped; rejected suggestions stay rejected. The
    new file replaces the old one in one step, and the old one is kept as <file>.bak
    (or <file>.<time>.bak) unless --no-backup. Studio notices and offers to reload.
    """
    from openpitch.core.data.compact import CompactError, compact, file_kind, user_files

    files: list[Path] = []
    for target in targets:
        if file_kind(target) is not None:
            files.append(target)
            continue
        found = user_files(target) if target.is_file() else []
        if not found:
            raise click.ClickException(
                f"{target}: not an annotations or labels file, nor a video that has one"
            )
        files += found
    failed = False
    for path in files:
        try:
            result = compact(path, backup=not no_backup)
        except (CompactError, OSError) as exc:
            click.echo(f"{path}: {exc}", err=True)
            failed = True
            continue
        if not result.changed:
            click.echo(f"{path}: compact already ({result.before} lines)")
            continue
        kept = f", old file kept as {result.backup.name}" if result.backup else ""
        click.echo(f"{path}: {result.before} -> {result.after} lines{kept}")
    if failed:
        raise SystemExit(1)


def _table(rows: list[list[str]]) -> list[str]:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in rows]


def _name(f, status) -> str:
    """A file's name as shown: its name next to the video, else where it is below the
    data directory or cache, with the fingerprint shortened."""
    path = Path(f.path)
    if f.where == "beside":
        return path.name
    root = Path(status.data_dir if f.where == "data" else status.cache_dir)
    try:
        rel = path.relative_to(root)
    except ValueError:
        return str(path)
    name = re.sub(r"^(\w+-[0-9a-f]{12})[0-9a-f]{20,}", r"\1…", rel.name)
    return f"<{f.where}>/{rel.parent.as_posix()}/{name}"


def _row(f, status) -> list[str]:
    use = "in use" if f.in_use else "not used"
    if f.kind in ("backup", "partial"):
        use = ""
    detail = []
    if f.lines is not None:
        detail.append(f"{f.lines} lines, {f.history} history")
    if f.run:
        detail.append(f.run)
    if f.cleanable:
        detail.append("can be cleaned")
    detail += f.notes
    return [f.kind, _name(f, status), _size(f.size), use, "; ".join(detail)]


def _paths_argument():
    return click.argument(
        "paths", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path)
    )


@data_cmd.command("status")
@_paths_argument()
@click.option("--json", "as_json", is_flag=True, help="Print the full result as JSON.")
def status_cmd(paths: tuple[Path, ...], as_json: bool) -> None:
    """List the files of the videos in PATHS (files or folders, searched recursively).

    Per video: its files next to it, in the data directory and in the cache, with
    sizes; which copy is in use and which copies are stale (behind the one in use, or in
    conflict with it); how many lines of annotations and labels are history (`data
    compact` drops them); and machine output that can be cleaned (`data clean`), for
    example the analyses of the parts of a joined file. Files in the data directory
    whose video is not in PATHS are listed as "video not found here": the video may be
    elsewhere. Nothing is written.
    """
    from openpitch.core.data.status import status

    result = status(paths)
    if as_json:
        click.echo(result.model_dump_json(indent=2))
        return
    if not result.videos:
        click.echo("no videos found")
    for v in result.videos:
        flags = []
        if not v.writable:
            flags.append("folder read-only")
        if v.joined_into:
            flags.append(f"a part of {Path(v.joined_into).name}")
        click.echo(v.video + (f"  ({', '.join(flags)})" if flags else ""))
        if v.error:
            click.echo(f"  cannot be read: {v.error}")
            continue
        if not v.files:
            click.echo("  no files")
            continue
        for line in _table([_row(f, result) for f in v.files]):
            click.echo(f"  {line}")
    files = [f for v in result.videos for f in v.files]
    user = sum(f.size for f in files if f.user)
    history = sum(f.history or 0 for f in files)
    machine = sum(f.size for f in files if not f.user)
    clean = result.cleanable()
    movable = result.movable()
    click.echo("")
    click.echo(f"user files: {_size(user)}, {history} lines of history (`data compact`)")
    click.echo(f"machine output and caches: {_size(machine)}")
    if clean:
        size = _size(sum(f.size for f in clean))
        click.echo(f"can be cleaned: {len(clean)} files, {size} (`openpitch data clean`)")
    if movable:
        click.echo(
            f"can move next to their videos: {len(movable)} files (`openpitch data move-back`)"
        )
    if result.elsewhere:
        size = _size(sum(f.size for f in result.elsewhere))
        click.echo(
            f"in the data directory, video not found here: {len(result.elsewhere)} files, {size}"
        )
        for line in _table([_row(f, result)[:3] for f in result.elsewhere]):
            click.echo(f"  {line}")
    count, size = result.other_cache
    if count:
        click.echo(f"cache entries of videos not found here: {count}, {_size(size)}")


@data_cmd.command("move-back")
@_paths_argument()
@click.option("-n", "--dry-run", is_flag=True, help="List what would be moved, move nothing.")
@click.option(
    "--force",
    is_flag=True,
    help="Also move files whose copy next to the video differs; that one is kept as .bak.",
)
def move_back_cmd(paths: tuple[Path, ...], dry_run: bool, force: bool) -> None:
    """Move the files of the videos in PATHS from the data directory next to them.

    Files go to the data directory when a video's folder cannot be written, and keep
    being used from there after it can. This moves them next to their videos where the
    folder can be written now: each is written there, read back and compared, and only
    then deleted from the data directory. A file already next to the video must be an
    older version of the one moved (a prefix of it); otherwise it is left alone and
    named, unless --force, which keeps the file next to the video as .bak.
    """
    from openpitch.core.data.status import status
    from openpitch.core.data.tidy import move_back

    results = move_back(status(paths), force=force, dry_run=dry_run)
    if not results:
        click.echo("nothing in the data directory for these videos")
    refused = False
    for m in results:
        line = f"{m.action}: {m.source} -> {m.target} ({_size(m.size)})"
        if m.backup:
            line += f", kept the old file as {Path(m.backup).name}"
        if m.reason:
            line += f": {m.reason}"
        click.echo(line)
        refused |= m.action == "refused"
    if refused:
        raise SystemExit(1)


@data_cmd.command("clean")
@_paths_argument()
@click.option("-y", "--yes", is_flag=True, help="Do not ask before deleting.")
def clean_cmd(paths: tuple[Path, ...], yes: bool) -> None:
    """Delete machine output of the videos in PATHS that is no longer needed.

    What `data status` marks "can be cleaned": the analyses, motion, whistles and
    caches of the parts of a joined file in PATHS, copies OpenPitch does not read, and
    frame indexes of older versions. They can all be made again. Lists them with
    sizes and asks first. Annotations, labels, backups and the videos themselves are
    never deleted, nor anything of a video that is not in PATHS.
    """
    from openpitch.core.data.status import status
    from openpitch.core.data.tidy import clean

    result = status(paths)
    files = result.cleanable()
    if not files:
        click.echo("nothing to clean")
        return
    for line in _table([[_size(f.size), f.kind, f.path, "; ".join(f.notes)] for f in files]):
        click.echo(line)
    total = _size(sum(f.size for f in files))
    if not yes:
        click.confirm(f"Delete these {len(files)} files ({total})?", abort=True)
    results = clean(files)
    for f, error in results:
        if error:
            click.echo(f"{f.path}: {error}", err=True)
    deleted = [f for f, error in results if error is None]
    click.echo(f"deleted {len(deleted)} files, {_size(sum(f.size for f in deleted))}")
    if len(deleted) < len(results):
        raise SystemExit(1)


@data_cmd.command("training")
@click.option(
    "--clean-pictures",
    is_flag=True,
    help="Delete the kept training pictures (made again from the videos when needed).",
)
def training_cmd(clean_pictures: bool) -> None:
    """Training sets, trained weights and kept training pictures (docs/decisions/0027).

    Sets (manifests) and weights are in the user data directory, pictures in the
    cache. Pictures are cut from footage: they are never uploaded or shared.
    """
    from openpitch.core.train.run import remove_pictures, training_files

    files = training_files()
    if not files:
        click.echo("no training sets, trained weights or pictures")
        return
    rows = [[_size(f.size), f.kind, f.path, f.note or ""] for f in files]
    for line in _table(rows):
        click.echo(line)
    if clean_pictures:
        freed = remove_pictures()
        click.echo(f"deleted the training pictures, {_size(freed)}")
