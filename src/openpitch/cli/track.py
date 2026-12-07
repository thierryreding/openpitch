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
    "--lost-for",
    default=TrackerSpec().lost_for,
    show_default=True,
    help="Seconds a lost track is kept to pick it up again.",
)
@click.option(
    "--high",
    default=TrackerSpec().high,
    show_default=True,
    help="Confidence of detections matched first and starting tracks.",
)
@click.option(
    "--area",
    default="auto",
    show_default=True,
    help="Pitch area: 'auto' (the one drawn in Studio, if any), 'none', or the polygon"
    " in source pixels as 'x,y x,y x,y ...'.",
)
@click.option(
    "--periods",
    type=click.Choice(["auto", "none"]),
    default="auto",
    show_default=True,
    help="auto: track only the playing time marked in Studio, if any.",
)
@click.option(
    "--motion",
    type=click.Choice(["auto", "none"]),
    default="auto",
    show_default=True,
    help="auto: compensate camera sway with the video's motion file ('openpitch motion'),"
    " if there is one.",
)
@click.option(
    "--ball/--no-ball",
    default=True,
    show_default=True,
    help="Choose the real ball among the ball candidates.",
)
@click.option(
    "--fill-gap",
    type=float,
    default=None,
    help="Fill in the chosen ball where the detector missed it for at most this many"
    " seconds between two detections of one ball segment; 0: no filling [default: 0.5].",
)
@click.option(
    "--air-hits",
    type=int,
    default=None,
    help="A ball candidate above the pitch area (in the air) is not taken where"
    " candidates showed up in this many other frames within 30 s (a lens flare, a spot"
    " on the fence); 0: no such test [default: 3].",
)
@click.option(
    "--fixed-share",
    type=click.FloatRange(0, 1),
    default=None,
    help="A spot with ball candidates in at least this share of the playing time's"
    " minutes is a fixed object (a cone), never the ball; so are the clicked cones of"
    " the field and the calibration; 0: no such test [default: 0.9].",
)
@click.option(
    "--static-share",
    type=click.FloatRange(0, 1, min_open=True),
    default=None,
    help="A ball candidate is static (a leaf, a light; it never starts a ball path) where"
    " candidates show up at its spot in at least this share of the frames within 5 s"
    " [default: 0.1 for stock weights, 0.5 for weights trained with 'openpitch train'].",
)
@click.option(
    "--area-margin",
    type=float,
    default=None,
    help="How far outside the pitch area feet may be, in box heights [default: 0.1].",
)
def track_cmd(
    detections: Path,
    output: Path | None,
    lost_for: float,
    high: float,
    area: str,
    periods: str,
    motion: str,
    ball: bool,
    fill_gap: float | None,
    air_hits: int | None,
    fixed_share: float | None,
    static_share: float | None,
    area_margin: float | None,
) -> None:
    """Track the players in a DETECTIONS analysis file (from 'openpitch detect').

    Writes a new analysis file with a track id on every tracked detection. Runs on the
    CPU, so it also works on a laptop without a GPU. People outside the pitch area are
    not tracked.
    """
    from openpitch.core.schema.analysis import AnalysisError
    from openpitch.core.track.ball import BallSpec
    from openpitch.core.track.run import track_analysis

    if fill_gap is not None and fill_gap < 0:
        raise click.BadParameter("must be 0 or more", param_hint="--fill-gap")
    if air_hits is not None and air_hits < 0:
        raise click.BadParameter("must be 0 or more", param_hint="--air-hits")
    ball_settings = {
        k: v
        for k, v in (
            ("fill_gap", fill_gap),
            ("air_hits", air_hits),
            ("fixed_share", fixed_share),
            ("static_share", static_share),
        )
        if v is not None
    }

    spec = TrackerSpec(lost_for=lost_for, high=high)
    polygon = _area(area, detections)
    if polygon is not None:
        click.echo(f"pitch area: {len(polygon)} points")
    spans = []
    if periods == "auto":
        from openpitch.core.schema.annotations import AnnotationsError, periods_for_analysis

        try:
            spans = periods_for_analysis(detections)
        except (AnnotationsError, OSError) as e:
            raise click.ClickException(f"cannot read the playing time: {e}") from e
        if spans:
            click.echo(f"playing time: {len(spans)} periods")
    motion_file = None
    if motion == "auto":
        from openpitch.core.schema.motion import motion_for_analysis

        motion_file = motion_for_analysis(detections)
        if motion_file is not None:
            click.echo(f"camera motion: {motion_file.name}")
    marks = _field_marks(detections) if ball else None
    if marks:
        click.echo(f"cones clicked: {len(marks)} (never the ball)")
    with click.progressbar(length=1000, label=detections.name) as bar:
        done = [0]

        def progress(fraction: float) -> None:
            step = int(fraction * 1000)
            if step > done[0]:
                bar.update(step - done[0])
                done[0] = step

        try:
            result = track_analysis(
                detections,
                output,
                tracker=spec,
                area=polygon,
                area_margin=area_margin,
                ball=BallSpec(**ball_settings),
                select_ball_path=ball,
                periods=spans or None,
                motion=motion_file,
                fixed_points=marks,
                progress=progress,
            )
        except (AnalysisError, OSError) as e:
            raise click.ClickException(str(e)) from e
    click.echo(
        f"{result.output}: {result.frames} frames, {result.tracks} tracks, {result.seconds:.1f} s"
    )
    if ball:
        click.echo(
            f"ball: in {result.ball_frames} frames ({result.ball_interpolated} interpolated),"
            f" {result.ball_segments} segments"
        )
        spots = result.ball_spots
        if spots is not None and (spots.spots or spots.points):
            click.echo(
                f"fixed spots (cones, never the ball): {len(spots.spots)} found in at least"
                f" {spots.share:.0%} of {spots.slices} slices, {len(spots.points)} clicked cones"
            )


def _field_marks(detections: Path) -> list[tuple[float, float]] | None:
    """The clicked marks (cones) of the video's view."""
    from openpitch.core.pitch.project import cone_marks, view_for_analysis

    try:
        view, _ = view_for_analysis(detections)
    except (ValueError, OSError):
        return None
    return cone_marks(view) or None


def _area(value: str, detections: Path) -> list[tuple[float, float]] | None:
    if value == "none":
        return None
    if value == "auto":
        from openpitch.core.schema.analysis import read_header, video_candidates
        from openpitch.core.schema.annotations import AnnotationsError, pitch_area

        header = read_header(detections)
        if header is None:
            return None  # track_analysis reports it
        try:
            for video in video_candidates(detections, header):
                area = pitch_area(header.video.content_hash, video, header.view.id)
                if area is not None:
                    return area
            return pitch_area(header.video.content_hash, None, header.view.id)
        except (AnnotationsError, OSError) as e:
            raise click.ClickException(f"cannot read the pitch area: {e}") from e
    try:
        points = [tuple(float(v) for v in p.split(",")) for p in value.split()]
    except ValueError:
        points = []
    if len(points) < 3 or any(len(p) != 2 for p in points):
        raise click.BadParameter("give at least three points 'x,y x,y x,y'", param_hint="--area")
    return points  # type: ignore[return-value]
