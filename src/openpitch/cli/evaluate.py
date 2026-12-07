# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch eval``: score an analysis against the labels of its video."""

from __future__ import annotations

import json
from pathlib import Path

import click


@click.command("eval")
@click.argument("analysis", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--labels",
    "labels_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Labels file (default: the labels of the analysis's video).",
)
@click.option(
    "--tolerance",
    default=1.0,
    show_default=True,
    help="How far (in ball sizes) a ball may be from the labeled one and still count.",
)
@click.option(
    "--periods",
    type=click.Choice(["auto", "none"]),
    default="auto",
    show_default=True,
    help="auto: score only the playing time marked in Studio, if any.",
)
@click.option(
    "--frames",
    "list_frames",
    is_flag=True,
    help="Also list every frame the chosen ball got wrong, with its time.",
)
@click.option("--json", "as_json", is_flag=True, help="Print the scores as JSON.")
def eval_cmd(
    analysis: Path,
    labels_file: Path | None,
    tolerance: float,
    periods: str,
    list_frames: bool,
    as_json: bool,
) -> None:
    """Score ANALYSIS against the labels made in Studio (Analysis > Label the ball).

    Only frames that are labeled and analyzed count. Of a tracked analysis, the chosen
    ball is scored; of any analysis, whether the detector found the ball at all.
    """
    from openpitch.core.evaluate import score_ball
    from openpitch.core.schema.analysis import Analysis, AnalysisError, read_header
    from openpitch.core.schema.annotations import AnnotationsError, periods_for_analysis
    from openpitch.core.schema.labels import Labels, LabelsError, find_for_analysis

    if read_header(analysis) is None:
        raise click.ClickException(f"{analysis}: not an analysis file")
    if labels_file is None:
        labels_file = find_for_analysis(analysis)
        if labels_file is None:
            raise click.ClickException("no labels for this video: label it in Studio first")
    try:
        spans = periods_for_analysis(analysis) if periods == "auto" else []
        labels = Labels.load(labels_file)
        scores = score_ball(
            Analysis.load(analysis), labels, tolerance, spans or None, frames=list_frames
        )
    except (AnalysisError, AnnotationsError, LabelsError, ValueError, OSError) as e:
        raise click.ClickException(str(e)) from e
    if as_json:
        click.echo(
            json.dumps(scores.model_dump(exclude=set() if list_frames else {"errors"}), indent=2)
        )
        return
    s = scores
    click.echo(f"labels: {labels_file}")
    if spans:
        click.echo(f"playing time: {len(spans)} periods")
    click.echo(
        f"ball: {s.frames} labeled frames ({s.with_ball} with a ball, {s.without_ball} without)"
    )
    if s.frames == 0:
        return
    click.echo(
        f"  detector: the ball among the candidates in {s.detector_recall:.0%}"
        " of the frames with one"
    )
    if s.chosen_scored:
        click.echo(
            f"  chosen ball: precision {s.precision:.0%}, recall {s.recall:.0%}"
            f" ({s.correct} right, {s.wrong_place} elsewhere, {s.when_none} with no ball there,"
            f" {s.on_negatives} on labeled non-balls)"
        )
        if s.on_spares:
            click.echo(f"  chosen ball on a labeled spare ball: {s.on_spares} frames")
        for name, part in (("detected", s.detected), ("interpolated", s.interpolated)):
            if not part.chosen:
                continue
            click.echo(
                f"    {name}: {part.chosen} frames, precision {part.precision:.0%},"
                f" recall {part.recall:.0%} ({part.correct} right, {part.wrong_place} elsewhere,"
                f" {part.when_none} with no ball there, {part.on_negatives} on labeled non-balls)"
            )
        g = s.gaps
        if g.still or g.moving:
            click.echo(
                f"      gap ends at one spot: {g.still} ({g.still_correct} right);"
                f" apart: {g.moving} ({g.moving_correct} right, {g.moving_at_end} wrong with"
                f" the ball at one end); wrong while the detector had the ball:"
                f" {g.wrong_with_candidate}"
            )
    else:
        click.echo("  no ball chosen: run 'openpitch track' to score ball selection")
    if list_frames and s.chosen_scored:
        _echo_errors(s.errors)


#: What each kind of error means, in the listing.
KINDS = {
    "elsewhere": "chosen ball elsewhere",
    "no_ball": "chosen ball, no ball labeled",
    "missed": "no ball chosen",
}


def format_clock(seconds: float) -> str:
    """``M:SS.ss`` (``H:MM:SS.ss`` from an hour on), as on Studio's timeline."""
    m, sec = divmod(max(0.0, seconds), 60)
    h, m = divmod(int(m), 60)
    return f"{h}:{m:02d}:{sec:05.2f}" if h else f"{m}:{sec:05.2f}"


def _echo_errors(errors) -> None:
    click.echo(f"wrong frames: {len(errors)}")
    if not errors:
        return
    click.echo(f"  {'time':>11}  {'frame':>7}  what")
    for e in errors:
        what = KINDS[e.kind]
        if e.distance is not None:
            what += f", {e.distance:.0f} px from the label"
        if e.interpolated:
            what += ", filled in"
            if e.gap_frames is not None and e.ends_apart is not None:
                what += f" ({e.gap_frames} frames, ends {e.ends_apart:.0f} ball sizes apart)"
        if e.kind != "no_ball":
            what += (
                ", the detector had it (ball selection)"
                if e.candidate_on_ball
                else ", the detector did not find it"
            )
        if e.on_negative:
            what += ", on a box labeled not a ball"
        click.echo(f"  {format_clock(e.time):>11}  {e.frame:>7}  {what}")
