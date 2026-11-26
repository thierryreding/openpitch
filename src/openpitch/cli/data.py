# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch data``: list, move back, compact and clean up the files of videos
(docs/decisions/0018)."""

from __future__ import annotations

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
