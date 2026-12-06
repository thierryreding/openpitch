# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch pack`` and ``openpitch unpack``: a game's data in one small file, for
sharing (docs/decisions/0029)."""

from __future__ import annotations

from pathlib import Path

import click


def _fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    raise AssertionError


def describe(result) -> list[str]:
    """Lines saying what a pack holds (``PackResult``)."""
    lines = [
        f"{Path(result.path).name}: {_fmt_bytes(result.size)} from"
        f" {_fmt_bytes(result.source_bytes)} of data, in {result.seconds:.1f} s"
    ]
    lines += [f"  {p}" for p in result.parts]
    lines += [f"  {n}" for n in result.notes]
    return lines


@click.command("pack")
@click.argument("video", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Output file (default: <VIDEO>.opk; with --embed, <name>_data<ext>).",
)
@click.option(
    "--embed",
    is_flag=True,
    help="Write a copy of VIDEO with the pack inside it (stream copy, same format).",
)
@click.option("-f", "--force", is_flag=True, help="Overwrite an existing output.")
def pack_cmd(video: Path, output: Path | None, embed: bool, force: bool) -> None:
    """Pack VIDEO's data into one small file to share with it.

    The pack holds the annotations, the tracked detections of the tracks file and their
    shirt colour samples: what a coach needs to watch the game with every overlay, add
    clips and events and correct teams. Untracked detections, labels and camera motion
    are left out, and boxes are rounded to half a pixel. Studio unpacks a pack when it
    opens a video with no data of its own; 'openpitch unpack' does the same.
    """
    from openpitch.core.pack import PackError, make_pack, pack_path
    from openpitch.core.pack import embed as embed_pack

    if output is None:
        output = video.with_name(f"{video.stem}_data{video.suffix}") if embed else pack_path(video)
    if output.exists() and not force:
        raise click.ClickException(f"{output} exists (use --force to overwrite)")
    try:
        if embed:
            with click.progressbar(length=1000, label=video.name, file=None) as bar:
                done = [0]

                def progress(fraction: float) -> None:
                    step = int(fraction * 1000)
                    if step > done[0]:
                        bar.update(step - done[0])
                        done[0] = step

                result = embed_pack(video, output, progress=progress)
            for line in describe(result.pack):
                click.echo(line)
            click.echo(f"{output.name}: {_fmt_bytes(result.output_bytes)}, with its data inside")
        else:
            for line in describe(make_pack(video, output)):
                click.echo(line)
    except PackError as e:
        raise click.ClickException(str(e)) from e
    except (ValueError, OSError) as e:
        raise click.ClickException(f"{video.name}: {e}") from e


@click.command("unpack")
@click.argument("video", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument(
    "pack", required=False, type=click.Path(exists=True, dir_okay=False, path_type=Path)
)
@click.option(
    "-f",
    "--force",
    is_flag=True,
    help="Replace data files VIDEO has already (its annotations are kept under another name).",
)
def unpack_cmd(video: Path, pack: Path | None, force: bool) -> None:
    """Write the data pack of VIDEO out as its data files.

    PACK is the pack file; by default <VIDEO>.opk beside it, else the pack inside VIDEO.
    The files go next to VIDEO (or to the user data directory if its folder is
    read-only), like the files of any video.
    """
    from openpitch.core.pack import PackError, unpack

    try:
        result = unpack(video, pack, force=force)
    except PackError as e:
        raise click.ClickException(str(e)) from e
    where = "inside it" if result.embedded and pack is None else None
    if where:
        click.echo(f"{video.name}: the pack {where}")
    for kind, path in result.files:
        click.echo(f"  {kind}: {Path(path).name}")
    for note in result.notes:
        click.echo(f"  {note}")
    if not result.files and not result.notes:
        click.echo("  nothing in the pack")
