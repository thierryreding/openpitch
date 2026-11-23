# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch area``: show a video's pitch area, or take it over from another recording."""

from __future__ import annotations

from pathlib import Path

import click

VIDEO = click.Path(exists=True, dir_okay=False, path_type=Path)


@click.group("area")
def area_cmd() -> None:
    """The pitch area of a video (drawn in Studio: Analysis > Draw pitch area)."""


@area_cmd.command("show")
@click.argument("video", type=VIDEO)
def show_cmd(video: Path) -> None:
    """Print the pitch area of VIDEO."""
    from openpitch.core.schema.annotations import pitch_area
    from openpitch.core.video import load_frame_index

    area = pitch_area(load_frame_index(video).content_hash or "", video)
    if not area:
        raise click.ClickException(f"{video.name} has no pitch area")
    click.echo(" ".join(f"{x:g},{y:g}" for x, y in area))


@area_cmd.command("copy")
@click.argument("source", type=VIDEO)
@click.argument("target", type=VIDEO)
@click.option("--force", is_flag=True, help="Save the area even if the pictures match poorly.")
@click.option("--dry-run", is_flag=True, help="Only print the match and the area.")
@click.option("--method", type=click.Choice(["sift", "orb"]), default="sift", show_default=True)
def copy_cmd(source: Path, target: Path, force: bool, dry_run: bool, method: str) -> None:
    """Take the pitch area of SOURCE over to TARGET, another recording of the same camera
    setup (for example after the camera was stopped and started again at half-time).

    The two recordings' pictures are matched on the static background and the area is
    mapped between them; check the result in Studio. A poor match (another pitch or a
    moved tripod) is refused unless --force.
    """
    from openpitch.core.pitch.transfer import area_source, save_area, transfer_area

    try:
        t = transfer_area(source, target, method=method)
    except (ValueError, OSError) as e:
        raise click.ClickException(str(e)) from e
    click.echo(
        f"match: {t.inliers} background points, {t.share:.0%} of the features,"
        f" median error {t.error:.1f} px (frames {t.source_frame} -> {t.target_frame})"
    )
    click.echo("area: " + " ".join(f"{x:g},{y:g}" for x, y in t.area))
    if dry_run:
        return
    if not t.ok and not force:
        raise click.ClickException(
            "the pictures match poorly: check the recordings, or save anyway with --force"
        )
    path = save_area(target, t.area, area_source(source, t))
    click.echo(f"saved in {path}; check it in Studio (Analysis > Edit pitch area)")
