# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch view``: a still of a panorama through the virtual camera (0016)."""

from __future__ import annotations

from pathlib import Path

import click

from openpitch.core.stitch.view import DEFAULT_PITCH


def _size(text: str) -> tuple[int, int]:
    width, sep, height = text.lower().partition("x")
    try:
        size = int(width), int(height)
    except ValueError:
        size = (0, 0)
    if not sep or min(size) < 2:
        raise click.BadParameter(f"{text!r}: use WIDTHxHEIGHT, e.g. 1920x1080")
    return size


def _with_yaw(output: Path, yaw: float) -> Path:
    return output.with_name(f"{output.stem}_yaw{yaw:+g}{output.suffix}")


@click.command("view")
@click.argument("panorama", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="The still (.jpg, .png). With several --yaw, one file each: NAME_yaw+30.jpg.",
)
@click.option("--at", "at", default="0", show_default=True, help="Time: SS, MM:SS or H:MM:SS.")
@click.option(
    "--yaw",
    type=float,
    multiple=True,
    help="Degrees right of straight ahead (0: halfway between the cameras). Repeat for"
    " several stills of one frame.",
)
@click.option(
    "--pitch",
    type=float,
    default=DEFAULT_PITCH,
    show_default=True,
    help="Degrees up (negative: down to the pitch).",
)
@click.option(
    "--fov", type=float, default=80.0, show_default=True, help="Horizontal field of view."
)
@click.option("--panini", is_flag=True, help="The overview of the whole width instead.")
@click.option(
    "--size",
    default=None,
    help="Picture size WIDTHxHEIGHT [default: 1920x1080; the overview: 1920 wide].",
)
@click.option("--no-hwdec", is_flag=True, help="Decode in software even if a GPU decoder works.")
@click.option("-f", "--force", is_flag=True, help="Overwrite existing stills.")
def view_cmd(
    panorama: Path,
    output: Path,
    at: str,
    yaw: tuple[float, ...],
    pitch: float,
    fov: float,
    panini: bool,
    size: str | None,
    no_hwdec: bool,
    force: bool,
) -> None:
    """Write a still of PANORAMA (a stitched video or still) seen by a virtual camera.

    A normal (rectilinear) view turned by --yaw and --pitch with --fov, or with
    --panini the whole width at once. The geometry comes from PANORAMA.stitch.json, or
    from the stitch step in the file's lineage (clips and recodes of a panorama).
    """
    import cv2

    from openpitch.core.stitch.view import View, find_layout, overview, view_stills
    from openpitch.core.video.clip import parse_time

    if panini and yaw:
        raise click.UsageError("--panini shows the whole width: leave out --yaw")
    try:
        seconds = float(parse_time(at))
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--at") from exc
    layout = find_layout(panorama)
    if layout is None:
        raise click.ClickException(
            f"{panorama.name} is not a panorama: no .stitch.json next to it and no stitch"
            " step in its lineage"
        )
    if panini:
        width, height = _size(size) if size else (1920, None)
        views = [overview(layout, width, height)]
        outputs = [output]
    else:
        width, height = _size(size) if size else (1920, 1080)
        yaws = list(yaw) or [0.0]
        views = [View(yaw=y, pitch=pitch, fov=fov, width=width, height=height) for y in yaws]
        outputs = [output] if len(yaws) == 1 else [_with_yaw(output, y) for y in yaws]
    for path in outputs:
        if path.exists() and not force:
            raise click.ClickException(f"output exists (use --force to overwrite): {path}")
    try:
        images, used, time = view_stills(
            panorama, views, seconds, layout=layout, hwaccel=None if no_hwdec else "auto"
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    for path, image, v in zip(outputs, images, used, strict=True):
        if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
            raise click.ClickException(f"could not write {path} (unknown image type?)")
        what = (
            f"overview, {v.fov:.0f} degrees wide"
            if v.projection == "panini"
            else f"yaw {v.yaw:+.1f}, pitch {v.pitch:+.1f}, fov {v.fov:.0f}"
        )
        click.echo(f"{path}: {v.width}x{v.height}, {what}, at {time:.3f} s")
