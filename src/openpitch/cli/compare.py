# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch compare``: how two analyses of one video differ."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import click

#: Settings always shown side by side (when either run has them).
MAIN = (
    "stage",
    "detector.weights",
    "detector.imgsz",
    "detector.conf",
    "tiles.size",
    "tiles.overlap",
    "stride",
    "start",
    "end",
    "area",
    "motion.file",
    "periods",
)


def _value(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, list) and v and isinstance(v[0], list):
        return f"{len(v)} points" if all(len(p) == 2 for p in v) else f"{len(v)} spans"
    return str(v)


def _time(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _share(n: int, total: int) -> str:
    return f"{n} ({n / total:.1%})" if total else str(n)


@click.command("compare")
@click.argument("a", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("b", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--json", "as_json", is_flag=True, help="Print the full result as JSON.")
def compare_cmd(a: Path, b: Path, as_json: bool) -> None:
    """Compare two analyses A and B of the same video.

    Over the frames both analyzed: people per frame (on the pitch area too, if the
    video has one), ball candidates, and of tracked analyses where the chosen balls
    agree; disagreements are grouped by place and time, with the time to look at in
    Studio. Shows the run settings side by side. Nothing is written.
    """
    from openpitch.core.compare import CompareError, compare_analyses
    from openpitch.core.schema.analysis import AnalysisError

    try:
        c = compare_analyses(a, b)
    except (CompareError, AnalysisError, OSError) as e:
        raise click.ClickException(str(e)) from e
    if as_json:
        click.echo(c.model_dump_json(indent=2))
        return

    click.echo(f"A: {a}")
    click.echo(f"B: {b}")
    span = f", {_time(c.span[0])} to {_time(c.span[1])}" if c.span else ""
    click.echo(f"frames: {c.frames_a} in A, {c.frames_b} in B, {c.common} in common{span}")

    click.echo("settings:")
    keys = list(dict.fromkeys([*c.params_a, *c.params_b]))
    rows = [(k, _value(c.params_a.get(k)), _value(c.params_b.get(k))) for k in keys]
    shown = [r for r in rows if r[0] in MAIN or (r[0] in c.differs and "-" not in r[1:])]
    only: dict[str, dict[str, int]] = {}
    for k, va, vb in rows:
        if k in c.differs and "-" in (va, vb) and k not in MAIN:
            side = "A" if vb == "-" else "B"
            group = k.split(".")[0]
            if any(r[0].split(".")[0] == group for r in shown):
                continue  # its main setting is in the table
            only.setdefault(side, {})
            only[side][group] = only[side].get(group, 0) + 1
    width = max([len(r[0]) for r in shown] + [3])
    wa = max([len(r[1]) for r in shown] + [1])
    click.echo(f"  {'':<{width}}  {'A':<{wa}}  B")
    for k, va, vb in shown:
        mark = " *" if k in c.differs else ""
        click.echo(f"  {k:<{width}}  {va:<{wa}}  {vb}{mark}")
    for side, groups in only.items():
        names = ", ".join(f"{g} ({n})" if n > 1 else g for g, n in groups.items())
        click.echo(f"  only in {side}: {names}")
    same = len(keys) - len(c.differs)
    click.echo(f"  (* differs; {same} settings are the same)")

    if c.common == 0:
        return
    pa, pb = c.a_per_frame, c.b_per_frame
    assert pa is not None and pb is not None
    click.echo("per frame (mean):            A        B")
    lines = [("people", pa.people, pb.people)]
    if c.area:
        lines.append(("people on the pitch area", pa.people_on_area, pb.people_on_area))
        lines.append(("  of them small (< 80 px)", pa.small_on_area, pb.small_on_area))
    lines.append(("ball candidates", pa.candidates, pb.candidates))
    for name, x, y in lines:
        click.echo(f"  {name:<26}{x:7.2f}  {y:7.2f}")
    if not c.area:
        click.echo("  (no pitch area drawn for this video)")

    bc = c.ball
    click.echo("chosen ball:")
    for side, tracked, chosen in (
        ("A", bc.a_tracked, bc.a_chosen),
        ("B", bc.b_tracked, bc.b_chosen),
    ):
        state = f"in {_share(chosen, c.common)} frames" if tracked else "not tracked"
        click.echo(f"  {side}: {state}")
    if bc.a_tracked and bc.b_tracked:
        click.echo(
            f"  both chose one in {bc.both} frames: the same place in {_share(bc.same, bc.both)},"
            f" elsewhere in {bc.different}"
        )
        click.echo(f"  only A chose one: {bc.a_only} frames; only B: {bc.b_only}")
        for side, other, clusters, total, had in (
            ("A", "B", bc.a_clusters, bc.a_cluster_count, bc.a_spot_b_candidate),
            ("B", "A", bc.b_clusters, bc.b_cluster_count, bc.b_spot_a_candidate),
        ):
            frames = (bc.a_only + bc.different) if side == "A" else (bc.b_only + bc.different)
            if not frames:
                continue
            click.echo(
                f"  {side}'s ball where {other} chose none or another: {frames} frames"
                f" in {total} cluster{'s' if total != 1 else ''}; {other} had a candidate"
                f" there in {_share(had, frames)} (where it did, the selection differed,"
                " not the detection)"
            )
            for cl in clusters:
                still = "still" if cl.still else "moving"
                cand = f", {other} had a candidate in {cl.other_had_candidate}"
                click.echo(
                    f"    {cl.frames} frames over {cl.end - cl.start:.0f} s at"
                    f" ({cl.x:.0f}, {cl.y:.0f}) from {_time(cl.start)} (frame {cl.first_frame}),"
                    f" {still}{cand}"
                )
    else:
        for side, other, tracked, chosen, had in (
            ("A", "B", bc.a_tracked, bc.a_chosen, bc.a_spot_b_candidate),
            ("B", "A", bc.b_tracked, bc.b_chosen, bc.b_spot_a_candidate),
        ):
            if tracked and chosen:
                click.echo(
                    f"  {other} had a candidate at {side}'s chosen ball in {_share(had, chosen)}"
                    " of those frames"
                )
    click.echo(f"compared in {c.seconds:.1f} s")
