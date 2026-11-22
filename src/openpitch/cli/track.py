# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch track``: link detections over time into tracks."""

from __future__ import annotations

from pathlib import Path

import click

from openpitch.core.track import TrackerSpec


@click.command("track")
@click.argument("detections", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Tracked analysis (default: <input>.tracks.analysis.jsonl).",
)
@click.option(
    "--buffer",
    default=TrackerSpec().buffer,
    show_default=True,
    help="Frames a lost track is kept to pick it up again.",
)
@click.option(
    "--high",
    default=TrackerSpec().high,
    show_default=True,
    help="Confidence of detections matched first and starting tracks.",
)
def track_cmd(detections: Path, output: Path | None, buffer: int, high: float) -> None:
    """Track the players in a DETECTIONS analysis file (from 'openpitch detect').

    Writes a new analysis file with a track id on every tracked detection. Runs on the
    CPU, so it also works on a laptop without a GPU.
    """
    from openpitch.core.schema.analysis import AnalysisError
    from openpitch.core.track.run import track_analysis

    spec = TrackerSpec(buffer=buffer, high=high)
    with click.progressbar(length=1000, label=detections.name) as bar:
        done = [0]

        def progress(fraction: float) -> None:
            step = int(fraction * 1000)
            if step > done[0]:
                bar.update(step - done[0])
                done[0] = step

        try:
            result = track_analysis(detections, output, tracker=spec, progress=progress)
        except (AnalysisError, OSError) as e:
            raise click.ClickException(str(e)) from e
    click.echo(
        f"{result.output}: {result.frames} frames, {result.tracks} tracks, {result.seconds:.1f} s"
    )
