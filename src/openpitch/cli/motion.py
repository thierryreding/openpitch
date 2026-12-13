# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch motion``: measure how a static camera moved (sway on a mast, a knock)."""

from __future__ import annotations

from pathlib import Path

import click


@click.command("motion")
@click.argument("video", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Motion file (default: <video>.motion.jsonl next to the video).",
)
@click.option(
    "--method",
    type=click.Choice(["sift", "orb"]),
    default="sift",
    show_default=True,
    help="sift: precise; orb: about 4 times faster, a few pixels off at times.",
)
@click.option("--stride", default=2, show_default=True, help="Measure every n-th frame.")
@click.option(
    "--width",
    default=960,
    show_default=True,
    help="Width the original is scaled to when there is no preview proxy.",
)
@click.option("--start", default=0.0, help="Start time in seconds.")
@click.option("--duration", type=float, help="Seconds to measure (default: to the end).")
@click.option("--no-proxy", is_flag=True, help="Measure on the original even with a proxy.")
@click.option(
    "--summary",
    is_flag=True,
    help="Measure nothing: summarize the existing motion file (-o, or the video's).",
)
@click.option("--json", "as_json", is_flag=True, help="With --summary: print it as JSON.")
@click.option(
    "--jolts",
    default=5,
    show_default=True,
    help="With --summary: list this many of the largest sudden moves (a knock on the"
    " mast, a ball hitting it), at least 3 s apart.",
)
def motion_cmd(
    video: Path,
    output: Path | None,
    method: str,
    stride: int,
    width: int,
    start: float,
    duration: float | None,
    no_proxy: bool,
    summary: bool,
    as_json: bool,
    jolts: int,
) -> None:
    """Measure how the camera of VIDEO moved (sway on a mast, a knock).

    Writes the video's motion file; 'openpitch track' then uses it, so that the pitch
    area holds in every frame. Needs OpenCV (uv sync --extra cv). Run the same command
    again to continue an interrupted run. With --summary, shows how far the picture
    moved (over the pitch area, or a grid without one) from the motion file, without
    measuring.
    """
    from openpitch.core.motion.summary import format_summary, summarize_video_motion
    from openpitch.core.schema.motion import MotionError

    if summary:
        try:
            s = summarize_video_motion(video, output, jolts=jolts)
        except (MotionError, ValueError, OSError) as e:
            raise click.ClickException(str(e)) from e
        if as_json:
            click.echo(s.model_dump_json(indent=2))
        else:
            click.echo(s.path)
            for line in format_summary(s):
                click.echo(line)
        return
    from openpitch.core.motion.estimate import unavailable

    reason = unavailable()
    if reason:
        raise click.ClickException(reason)
    from openpitch.core.motion.run import motion_video
    from openpitch.core.video import load_frame_index

    index = load_frame_index(video)
    first = index.frame_at(index.pts_of(0) + index.pts_from_seconds(start))
    end = None
    if duration is not None:
        t_end = index.pts_of(0) + index.pts_from_seconds(start + duration)
        end = len(index) if t_end >= index.end_pts else index.boundary(t_end)
    with click.progressbar(length=1000, label=video.name, show_eta=True) as bar:
        done = [0]

        def progress(fraction: float) -> None:
            step = int(fraction * 1000)
            if step > done[0]:
                bar.update(step - done[0])
                done[0] = step

        try:
            result = motion_video(
                video,
                output,
                method=method,
                stride=stride,
                work_width=width,
                start=first,
                end=end,
                use_proxy=not no_proxy,
                progress=progress,
            )
        except KeyboardInterrupt:
            click.echo()
            raise click.ClickException("interrupted; run the same command to continue") from None
        except (MotionError, ValueError, OSError) as e:
            raise click.ClickException(str(e)) from e
    resumed = " (continued)" if result.resumed else ""
    click.echo(
        f"{result.output}: {result.frames} frames{resumed}, {result.moved} moved by a pixel or"
        f" more (at most {result.max_displacement:.1f} px), {result.references} references,"
        f" {result.seconds:.1f} s ({result.fps:.0f} frames/s)"
    )
    try:
        for line in format_summary(summarize_video_motion(video, result.output), short=True):
            click.echo(f"  {line}")
    except (MotionError, ValueError, OSError) as e:
        click.echo(f"  no summary: {e}")
