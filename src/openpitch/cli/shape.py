# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch shape``: the team shape over a time range (docs/decisions/0023)."""

from __future__ import annotations

from pathlib import Path

import click


def _prefix(analysis: Path) -> Path:
    name = analysis.name
    for suffix in (".analysis.jsonl", ".jsonl"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return analysis.with_name(name + ".shape")


@click.command("shape")
@click.argument("analysis", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--period", type=int, help="Only this period of the playing time (1, 2, ...).")
@click.option("--clip", "clip_name", help="Only this clip: its title, number or id's start.")
@click.option("--from", "start", type=float, help="Start (seconds, as in pitch positions).")
@click.option("--to", "end", type=float, help="End (seconds, as in pitch positions).")
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Prefix of the files written [default: the analysis's name + .shape].",
)
@click.option("--step", default=0.2, show_default=True, help="Time grid (seconds).")
@click.option("--cell", default=1.0, show_default=True, help="Heatmap cell size (m).")
@click.option(
    "--margin",
    default=3.0,
    show_default=True,
    help="Leave out positions further than this outside the pitch (m).",
)
@click.option("--no-png", is_flag=True, help="Write the CSV files only.")
@click.option("--no-motion", is_flag=True, help="Ignore the video's motion file.")
def shape_cmd(
    analysis: Path,
    period: int | None,
    clip_name: str | None,
    start: float | None,
    end: float | None,
    output: Path | None,
    step: float,
    cell: float,
    margin: float,
    no_png: bool,
    no_motion: bool,
) -> None:
    """The team shape of the tracked ANALYSIS over a time range.

    Per team: a heatmap, the centroid, the width and depth of its players' shape
    (goalkeepers apart), and the share of time in each third. Needs the video's pitch
    calibration and colour samples (openpitch teams sample). Positions are smoothed per
    track first. The range is the marked playing time by default (else the whole
    analysis), or --period, --clip, and --from/--to to cut it.

    Writes PREFIX.summary.csv, PREFIX.series.csv (the shape every --step seconds),
    PREFIX.heat.csv and, without --no-png, a heatmap PREFIX.CLASS.png per class (0, 1:
    the teams' players; 0g, 1g: their goalkeepers).
    """
    from openpitch.core.pitch.calibration import CalibrationError
    from openpitch.core.pitch.shape import (
        ShapeSpec,
        heat_image,
        shape_for_analysis,
        write_heat,
        write_png,
        write_series,
        write_summary,
    )

    if period is not None and clip_name is not None:
        raise click.UsageError("--period and --clip exclude each other")
    spec = ShapeSpec(step=step, cell=cell, margin=margin)
    try:
        result, what = shape_for_analysis(
            analysis,
            period=period,
            clip=clip_name,
            start=start,
            end=end,
            spec=spec,
            motion=not no_motion,
        )
    except (CalibrationError, ValueError) as e:
        raise click.ClickException(str(e)) from e
    prefix = output or _prefix(analysis)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for name, write in (
        ("summary", write_summary),
        ("series", write_series),
        ("heat", write_heat),
    ):
        path = prefix.with_name(f"{prefix.name}.{name}.csv")
        with path.open("w", encoding="utf-8", newline="") as f:
            write(result, f)
        written.append(path)
    if not no_png:
        for key, c in result.classes.items():
            if c.instants:
                path = prefix.with_name(f"{prefix.name}.{key}.png")
                written.append(write_png(heat_image(c.heat, result.dims, cell), path))
    seconds = len(result.times) * step
    click.echo(f"{what}: {seconds:.0f} s")
    for team, series in result.series.items():
        s = series.summary(result.spec.small_hull)
        players = result.classes[str(team)]
        line = f"  team {team}: "
        if s["instants"] == 0:
            click.echo(line + "no shape (too few players)")
            continue
        thirds = " ".join(
            f"{name} {share:.0%}"
            for name, share in zip(("left", "middle", "right"), players.thirds, strict=True)
        )
        defends = result.defends.get(team)
        click.echo(
            line + f"centroid {s['centroid_x']:+.1f}, {s['centroid_y']:+.1f} m,"
            f" width {s['width']:.1f} m, depth {s['depth']:.1f} m,"
            f" hull {s['hull']:.0f} m^2 (under {result.spec.small_hull:.0f} m^2"
            f" {s['small']:.0%} of the time), spread {s['spread']:.1f} m; thirds {thirds}"
            + (f"; defends {defends}" if defends else "")
        )
    for path in written:
        click.echo(f"  {path}")
