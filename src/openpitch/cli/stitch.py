# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch stitch``: two cameras' recordings of one scene become one panorama."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import click


def _fmt_s(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


@click.command("stitch")
@click.argument("left", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("right", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="The panorama video (.mp4), or an image with --still (.jpg, .png).",
)
@click.option(
    "--geometry",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Reuse the rig geometry of an earlier run (its .stitch.json) instead of"
    " computing it. Its tilt, roll and crop are used unless given here.",
)
@click.option("--still", type=float, help="Write the panorama at this second of LEFT as an image.")
@click.option("--start", type=float, help="Start at this second of LEFT (default: when both run).")
@click.option("--duration", type=float, help="Seconds to stitch (default: all both cover).")
@click.option("--scale", type=float, help="Panorama size relative to the cameras' (default 1).")
@click.option("--tilt", type=float, help="The rig looks down by this many degrees (levelling).")
@click.option("--roll", type=float, help="The rig leans right by this many degrees (levelling).")
@click.option("--top", type=float, help="Elevation of the top edge (degrees, up positive).")
@click.option("--bottom", type=float, help="Elevation of the bottom edge (e.g. -40).")
@click.option("--feather", type=float, help="Width of the seam in degrees (default 3).")
@click.option(
    "--profile",
    type=click.Choice(["strict", "normal"]),
    help="How the size is chosen. strict (default): the crop widened or deepened to 22:9"
    " and scaled to 352n x 144n pixels (5632x2304, 3520x1440, ...), whole 16x16 blocks;"
    " normal: the crop at the cameras' focal length (default of --geometry's file if it"
    " chose one).",
)
@click.option(
    "--geometry-model",
    type=click.Choice(["rotation", "ground"]),
    help="How the cameras' geometry is fitted. rotation (default): both lenses at one"
    " point; ground: with the lenses' offset, from matches on the ground below the rig"
    " (a rig looking down, docs/decisions/0037). With --geometry: fitted again with this"
    " model, its sync and crop kept.",
)
@click.option(
    "--height",
    type=float,
    help="The cameras' height above the ground (m), with --geometry-model ground: gives"
    " the lenses' offset in centimetres, as a check.",
)
@click.option(
    "--focal",
    type=float,
    help="Focal length in px of both cameras, for footage without a lens profile.",
)
@click.option(
    "--warp",
    type=click.Choice(["auto", "cv2", "torch"]),
    default="auto",
    show_default=True,
    help="torch warps on a CUDA GPU (gpu extra); auto uses it when it works.",
)
@click.option(
    "--encoder",
    type=click.Choice(["auto", "software", "nvenc"]),
    default="auto",
    show_default=True,
    help="HEVC encoder: auto uses NVENC when it works here, else x265.",
)
@click.option("--no-hwdec", is_flag=True, help="Decode in software even if a GPU decoder works.")
@click.option("--no-audio", is_flag=True, help="Leave out the left camera's audio.")
@click.option("-f", "--force", is_flag=True, help="Overwrite an existing output.")
def stitch_cmd(
    left: Path,
    right: Path,
    output: Path,
    geometry: Path | None,
    still: float | None,
    start: float | None,
    duration: float | None,
    scale: float | None,
    tilt: float | None,
    roll: float | None,
    top: float | None,
    bottom: float | None,
    feather: float | None,
    profile: str | None,
    geometry_model: str | None,
    height: float | None,
    focal: float | None,
    warp: str,
    encoder: str,
    no_hwdec: bool,
    no_audio: bool,
    force: bool,
) -> None:
    """Stitch two cameras' recordings of one scene into one panorama video.

    LEFT and RIGHT are one file of each camera of the rig (left camera first). The
    cameras are synchronized by their audio, the rotation between them is found from
    features in the overlap (or taken from --geometry), and both are projected onto a
    cylinder: HEVC in MP4 with the left camera's audio. OUTPUT.stitch.json records the
    geometry and the sync for reuse. An interrupted run continues where it stopped.
    """
    from openpitch.core.jobs import Cancelled
    from openpitch.core.stitch.geometry import GeometrySpec
    from openpitch.core.stitch.run import (
        StitchSettings,
        panorama_spec,
        stitch_still,
        stitch_videos,
    )

    if height is not None and geometry_model != "ground":
        raise click.UsageError("--height needs --geometry-model ground")
    geometry_spec = (
        GeometrySpec(model=geometry_model, height=height)  # type: ignore[arg-type]
        if geometry_model is not None
        else None
    )
    if output.exists() and not force:
        raise click.ClickException(f"output exists (use --force to overwrite): {output}")
    spec = panorama_spec(
        geometry,
        scale=scale,
        tilt=tilt,
        roll=roll,
        top=top,
        bottom=bottom,
        feather=feather,
        profile=profile,
    )
    settings = StitchSettings(
        panorama=spec,
        start=start,
        duration=duration,
        focal_left=focal,
        focal_right=focal,
        warp=warp,  # type: ignore[arg-type]
        encoder=encoder,
        hwaccel=None if no_hwdec else "auto",
        audio=not no_audio,
    )
    with click.progressbar(length=1000, label="stitch", show_eta=True, file=sys.stderr) as bar:
        done = [0]

        def progress(fraction: float) -> None:
            step = int(fraction * 1000)
            if step > done[0]:
                bar.update(step - done[0])
                done[0] = step

        try:
            if still is not None:
                r = stitch_still(
                    left,
                    right,
                    output,
                    still,
                    settings,
                    geometry=geometry,
                    geometry_spec=geometry_spec,
                    progress=progress,
                )
            else:
                r = stitch_videos(
                    left,
                    right,
                    output,
                    settings,
                    geometry=geometry,
                    geometry_spec=geometry_spec,
                    progress=progress,
                )
        except (KeyboardInterrupt, Cancelled):
            click.echo()
            raise click.ClickException(
                "cancelled; run the same command again to continue"
            ) from None
        except (ValueError, OSError) as e:
            raise click.ClickException(str(e)) from e

    for warning in r.warnings:
        click.echo(f"warning: {warning}", err=True)
    g, s = r.geometry, r.sync
    click.echo(
        f"sync: right starts {abs(s.offset):.4f} s {'after' if s.offset >= 0 else 'before'}"
        f" left, drift {s.drift_ppm:+.2f} ppm"
    )
    click.echo(
        f"geometry: {g.angle_deg:.2f} deg apart, {g.inliers} of {g.matches} matches,"
        f" error median {g.median_px:.2f} px, 95% {g.p95_px:.2f} px ({g.model})"
    )
    if g.model == "ground":
        offset = f", {g.offset_cm:.1f} cm apart" if g.offset_cm is not None else ""
        click.echo(
            f"  {g.far_inliers} far matches (median {g.far_median_px or 0:.2f} px),"
            f" {g.ground_inliers} on the ground (median {g.ground_median_px or 0:.2f} px)"
            f"; lenses' offset / height {math.hypot(*g.offset_per_height):.4f}{offset}"
        )
    if still is not None:
        click.echo(f"{output}: {r.width}x{r.height} ({r.warp})")
    else:
        click.echo(
            f"{output}: {r.width}x{r.height} HEVC, {r.total_frames} frames"
            f" ({_fmt_s(r.duration_s)}), {r.encoder}, warp {r.warp}, decoder {r.decoder},"
            f" audio {r.audio}; {r.frames} frames in {_fmt_s(r.seconds)}"
            f" ({r.fps:.1f} frames/s){', resumed' if r.resumed else ''}"
        )
    click.echo(f"geometry and sync: {r.stitch_file}")
