# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch carry``: copy the marks of a panorama onto another stitch of it."""

from __future__ import annotations

from pathlib import Path

import click


@click.command("carry")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("target", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-f", "--force", is_flag=True, help="Replace TARGET's annotations (kept under another name)."
)
def carry_cmd(source: Path, target: Path, force: bool) -> None:
    """Copy the playing time, clips, team names, pitch area and calibration of the
    panorama SOURCE onto TARGET, the same recordings stitched again (another crop,
    profile or geometry model, the same sync).

    Times move to TARGET's timeline. The pitch area and the calibration's points go
    through both panoramas' geometries, and the calibration is fitted again. Team marks,
    camera paths and the analyses stay behind: run them again on TARGET. For clips and
    recodes of a recording, see `openpitch clip --carry`.
    """
    from openpitch.core.video.carry import CarryError, carry_events

    try:
        result = carry_events(source, target, force=force)
    except CarryError as e:
        raise click.ClickException(str(e)) from e
    for f in result.files:
        click.echo(f"{f.kind}: {f.summary} -> {f.path}")
    for note in result.notes:
        click.echo(note)
    if result.empty:
        click.echo("nothing carried")
