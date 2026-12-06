# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch upload``: copy files (e.g. recodes for coaches) to shared storage."""

from __future__ import annotations

import tempfile
from pathlib import Path

import click

from openpitch.core.config import ConfigError, config_path, load_config
from openpitch.core.share import UploadError, destinations, get_destination, has_lineage, upload

EXAMPLE = """\
[upload.club]
remote = "drive:Club/Videos"
args = ["--drive-chunk-size", "128M"]"""


def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    raise AssertionError


def _list(config: dict) -> None:
    found, default = destinations(config)
    click.echo(f"config file: {config_path()}")
    if not found:
        click.echo(f"no destinations configured; for example:\n\n{EXAMPLE}")
        return
    for name, d in found.items():
        mark = " (default)" if name == default else ""
        args = f"  {' '.join(d.args)}" if d.args else ""
        click.echo(f"{name}{mark}: {d.backend} {d.remote}{args}")


@click.command("upload")
@click.argument("files", nargs=-1, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-t", "--to", "name", help="Destination from the config file (see --list).")
@click.option("--folder", help="Folder below the destination, e.g. '2026-11-08 - Cup'.")
@click.option("-n", "--dry-run", is_flag=True, help="Show what would be copied, copy nothing.")
@click.option(
    "--replace",
    is_flag=True,
    help="Replace different files of the same name on the destination (default: fail).",
)
@click.option(
    "--embed",
    is_flag=True,
    help="Put each video's data pack inside a copy of it, uploaded under its name.",
)
@click.option("--no-data", is_flag=True, help="Upload the videos alone, without their data.")
@click.option("-y", "--yes", is_flag=True, help="Do not ask before uploading.")
@click.option("--list", "list_", is_flag=True, help="List the configured destinations.")
def upload_cmd(
    files: tuple[Path, ...],
    name: str | None,
    folder: str | None,
    dry_run: bool,
    replace: bool,
    embed: bool,
    no_data: bool,
    yes: bool,
    list_: bool,
) -> None:
    """Copy FILES to a destination configured in the user's config file.

    Uploads only ever copy: nothing on the destination is deleted, files already there
    unchanged are skipped, and a different file of the same name is only replaced with
    --replace. Uses rclone (rclone.org), which must be installed with a remote set up
    ('rclone config'). Run with --list to see the config file and the destinations.

    Each video goes with its data (docs/decisions/0029): a small pack, <video>.opk,
    holding its annotations, tracks and shirt colours, which Studio unpacks when it
    opens the video. --embed puts the pack inside a copy of the video instead (one
    file), --no-data leaves it out.
    """
    try:
        config = load_config()
        if list_:
            _list(config)
            return
        if not files:
            raise click.UsageError("no FILES given (or use --list)")
        destination = get_destination(config, name)
        target = destination.target(folder)
    except (ConfigError, UploadError, ValueError) as e:
        hint = f" (config file: {config_path()})" if not isinstance(e, ValueError) else ""
        raise click.ClickException(f"{e}{hint}") from e
    if embed and no_data:
        raise click.UsageError("use either --embed or --no-data")

    with tempfile.TemporaryDirectory(prefix="openpitch-upload-", dir=_workdir()) as workdir:
        if not no_data:
            files = _with_data(files, Path(workdir), embed)
        _upload(files, destination, target, folder, dry_run, replace, yes)


def _workdir() -> Path:
    from openpitch.core.cache import cache_dir

    path = cache_dir() / "upload"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _with_data(files: tuple[Path, ...], workdir: Path, embed: bool) -> tuple[Path, ...]:
    from openpitch.core.pack import with_data

    label = "copying with the data inside" if embed else "packing data"
    with click.progressbar(length=1000, label=label, file=None) as bar:
        done = [0]

        def progress(fraction: float) -> None:
            step = int(fraction * 1000)
            if step > done[0]:
                bar.update(step - done[0])
                done[0] = step

        try:
            prepared = with_data(list(files), workdir, inside=embed, progress=progress)
        except (ValueError, OSError) as e:
            raise click.ClickException(str(e)) from e
    for name, note in prepared.notes:
        click.echo(f"  {name}: {note}")
    return tuple(prepared.files)


def _upload(files, destination, target, folder, dry_run, replace, yes) -> None:
    total = sum(f.stat().st_size for f in files)
    click.echo(f"{len(files)} file(s), {_fmt_bytes(total)} -> {target}")
    originals = 0
    for f in files:
        lineage = has_lineage(f)
        note = "  (no OpenPitch lineage: an original recording?)" if lineage is False else ""
        originals += lineage is False
        click.echo(f"  {f.name}  {_fmt_bytes(f.stat().st_size)}{note}")
    if originals:
        click.echo(
            f"{originals} video(s) were not made by openpitch clip or recode. Footage of"
            " minors: share only what you mean to."
        )
    if not (yes or dry_run):
        click.confirm("Upload?", abort=True)

    with click.progressbar(length=1000, label="uploading", show_eta=True) as bar:
        done = [0]

        def progress(fraction: float) -> None:
            step = int(fraction * 1000)
            if step > done[0]:
                bar.update(step - done[0])
                done[0] = step

        try:
            result = upload(
                files, destination, folder, dry_run=dry_run, replace=replace, progress=progress
            )
        except KeyboardInterrupt:
            click.echo()
            raise click.ClickException(
                "cancelled; files not completely uploaded may be missing on the destination"
            ) from None
        except UploadError as e:
            raise click.ClickException(str(e)) from e
    if result.dry_run:
        click.echo(f"dry run: nothing copied to {result.target}")
        return
    speed = result.transferred_bytes / result.seconds if result.seconds else 0
    skipped = result.total_bytes - result.transferred_bytes
    click.echo(
        f"uploaded {_fmt_bytes(result.transferred_bytes)} to {result.target} in"
        f" {result.seconds:.0f} s ({_fmt_bytes(speed)}/s)"
        + (f"; {_fmt_bytes(skipped)} already there" if skipped > 0 else "")
    )
