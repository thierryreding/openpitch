# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch sync``: the offset and drift between two cameras, from their audio."""

from __future__ import annotations

import sys
from pathlib import Path

import click


@click.command("sync")
@click.argument("left", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("right", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Print the result as JSON.")
def sync_cmd(left: Path, right: Path, as_json: bool) -> None:
    """Synchronize two cameras that recorded the same scene, by their audio.

    LEFT and RIGHT are one file of each camera covering the same time. Prints how much
    later the right camera started, how fast its clock drifts, and how well the audio
    windows agree. Nothing is written.
    """
    from openpitch.core.stitch.sync import SyncError, sync_videos

    with click.progressbar(length=1000, label="audio", file=sys.stderr) as bar:
        done = [0]

        def progress(fraction: float) -> None:
            step = int(fraction * 1000)
            if step > done[0]:
                bar.update(step - done[0])
                done[0] = step

        try:
            r = sync_videos(left, right, progress=progress)
        except (ValueError, OSError) as e:  # SyncError is a ValueError
            kind = "no sync" if isinstance(e, SyncError) else "error"
            raise click.ClickException(f"{kind}: {e}") from e

    if as_json:
        click.echo(r.model_dump_json(indent=2))
        return
    when = "after" if r.offset >= 0 else "before"
    click.echo(f"right starts {abs(r.offset):.4f} s {when} left")
    click.echo(
        "  (a sound at left time t is at right time t - offset(t),"
        f" offset(t) = {r.offset:+.4f} s {r.drift_ppm:+.2f} ppm * t)"
    )
    span = r.overlap[1] - r.overlap[0]
    drift_ms = r.drift_ppm * 1e-6 * span * 1000
    click.echo(f"drift: {r.drift_ppm:+.2f} ppm ({drift_ms:+.1f} ms over {span / 60:.1f} min)")
    click.echo(f"residual: {r.residual_ms:.3f} ms")
    click.echo(f"windows used: {r.windows_used} of {r.windows_total}")
    if r.expected_offset is not None:
        click.echo(
            f"expected from the {r.expected_from}: {r.expected_offset:+.2f} s"
            f" (audio: {r.offset - r.expected_offset:+.2f} s from that;"
            f" searched {r.searched})"
        )
    else:
        click.echo("no start times in the files: searched every lag")
    if r.confident:
        click.echo("verdict: in sync, the windows agree")
    else:
        click.echo("verdict: uncertain, few windows agree; check the sync by eye")
