# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch teams``: team assignment from shirt colours (docs/decisions/0020)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

ANALYSIS = click.Path(exists=True, dir_okay=False, path_type=Path)
VIDEO = click.Path(exists=True, dir_okay=False, path_type=Path)
ROLES = ("player", "goalkeeper", "substitute", "referee", "other")
NAMES = {
    "0": "team 0",
    "1": "team 1",
    "0g": "goalkeeper 0",
    "1g": "goalkeeper 1",
    "0s": "substitute 0",
    "1s": "substitute 1",
    "r": "referee",
    "o": "other",
}


@click.group("teams")
def teams_cmd() -> None:
    """Who is in which team: shirt colours, clustered, seeded and corrected by marks.

    First `teams sample` the colours (decodes a few frames of the video), then `teams
    show` the assignment. Marks (`teams mark`) tell it who someone is: one player of
    each team is enough to name the teams, one goalkeeper or referee finds the others
    in the same colours, and a mark always wins on its track.
    """


@teams_cmd.command("sample")
@click.argument("analysis", type=ANALYSIS)
@click.option("--video", type=VIDEO, help="The video (default: found next to ANALYSIS).")
@click.option(
    "--every",
    type=float,
    default=1.0,
    show_default=True,
    help="Sample at most one frame (a keyframe) per this many seconds.",
)
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path))
def sample_cmd(analysis: Path, video: Path | None, every: float, output: Path | None) -> None:
    """Sample the shirt colours of the people in ANALYSIS (a detection or tracked run).

    Only keyframes of the playing time are decoded. The samples go next to the analysis
    as <video>.colors.jsonl; an interrupted run continues where it stopped, and
    tracking again reuses them.
    """
    from openpitch.core.jobs import Cancelled, CancelToken
    from openpitch.core.schema.analysis import AnalysisError
    from openpitch.core.teams.sample import SampleSpec, sample_colors

    cancel = CancelToken()
    with click.progressbar(length=1000, label="Sampling", file=sys.stderr) as bar:
        done = [0]

        def progress(fraction: float) -> None:
            step = int(fraction * 1000)
            if step > done[0]:
                bar.update(step - done[0])
                done[0] = step

        try:
            result = sample_colors(
                analysis,
                output,
                video=video,
                spec=SampleSpec(every=every),
                progress=progress,
                cancel=cancel,
            )
        except KeyboardInterrupt:
            cancel.cancel()
            raise click.ClickException("interrupted; run it again to continue") from None
        except Cancelled:
            raise click.ClickException("cancelled") from None
        except (AnalysisError, OSError, ValueError) as e:
            raise click.ClickException(str(e)) from e
    click.echo(
        f"{result.samples} samples from {result.decoded} frames in {result.seconds:.0f} s"
        f" ({result.frames} planned) -> {result.output}"
    )


def limit_options(f):
    """How many referees and goalkeepers can be on at once."""
    f = click.option(
        "--goalkeepers",
        type=int,
        default=1,
        show_default=True,
        help="Goalkeepers per team at once (0: no limit).",
    )(f)
    return click.option(
        "--referees",
        type=int,
        default=1,
        show_default=True,
        help="Referees at once; 3 with assistant referees (0: no limit).",
    )(f)


def _spec(referees: int, goalkeepers: int):
    from openpitch.core.teams.assign import AssignSpec

    return AssignSpec(referees=referees, goalkeepers=goalkeepers)


def _assignment(analysis: Path, colors: Path | None, spec=None):
    from openpitch.core.teams.assign import teams_for_analysis

    try:
        return teams_for_analysis(analysis, colors=colors, spec=spec)
    except ValueError as e:
        raise click.ClickException(str(e)) from e


@teams_cmd.command("show")
@click.argument("analysis", type=ANALYSIS)
@click.option("--colors", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--csv",
    "csv_out",
    type=click.Path(dir_okay=False, allow_dash=True, path_type=Path),
    help="Write every track segment as CSV to this file ('-': standard output).",
)
@click.option("--json", "as_json", is_flag=True, help="Print the summary as JSON.")
@limit_options
def show_cmd(
    analysis: Path,
    colors: Path | None,
    csv_out: Path | None,
    as_json: bool,
    referees: int,
    goalkeepers: int,
) -> None:
    """The team assignment of the tracked ANALYSIS: classes, tracks, marks.

    The assignment is derived on the fly from the colour samples and the marks in the
    video's annotations; nothing is written.
    """
    from openpitch.core.schema.analysis import read_header
    from openpitch.core.teams.assign import write_csv

    header = read_header(analysis)
    if header is None:
        raise click.ClickException(f"{analysis}: not an analysis file")
    result = _assignment(analysis, colors, _spec(referees, goalkeepers))
    if csv_out is not None:
        if str(csv_out) == "-":
            write_csv(result, sys.stdout, header.video.fps_nominal)
        else:
            with csv_out.open("w", encoding="utf-8", newline="") as f:
                n = write_csv(result, f, header.video.fps_nominal)
            click.echo(f"{n} track segments written to {csv_out}")
        return
    summary = result.summary(header.video.fps_nominal or 30.0)
    if as_json:
        click.echo(json.dumps(summary, indent=2))
        return
    click.echo(
        f"{summary['tracks']} tracks, {summary['assigned_tracks']} with a class;"
        f" {summary['assigned_detections']:.0%} of tracked detections assigned"
    )
    for c in summary["classes"]:
        click.echo(
            f"  {NAMES[c['key']]:13} {c['color'] or '-':8} {c['tracks']:5} tracks"
            f" ({c['long_tracks']} of 10 s or longer), {c['marks']} marks"
        )
    for m in summary["marks"]:
        where = f"track {m['track_id']}" if m["track_id"] is not None else "NO DETECTION"
        click.echo(f"  mark {m['id'][:8]} {NAMES[m['key']]:13} frame {m['frame']:7} {where}")
    if summary["substitutes_by_position"]:
        click.echo(
            f"{summary['substitutes_by_position']} track segments off the playing area: substitutes"
        )
    if summary["goalkeepers_by_position"]:
        click.echo(
            f"{summary['goalkeepers_by_position']} track segments in front of a goal: goalkeepers"
        )
    if summary["carried"]:
        fps = header.video.fps_nominal or 30.0
        click.echo(f"{len(summary['carried'])} track segments carried from a mark:")
        for c in summary["carried"]:
            click.echo(
                f"  {NAMES[c['key']]:13} track {c['track_id']:5} frames {c['start']}-{c['end']}"
                f" ({(c['end'] - c['start'] + 1) / fps:.0f} s)"
            )
    if result.conflicts:
        click.echo(
            f"{len(result.conflicts)} conflicts (more referees or goalkeepers at once than"
            " allowed): openpitch teams check"
        )


@teams_cmd.command("check")
@click.argument("analysis", type=ANALYSIS)
@click.option("--colors", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@limit_options
@click.option(
    "--gap",
    type=float,
    default=5.0,
    show_default=True,
    help="Conflicts closer than this (seconds) are one moment.",
)
def check_cmd(
    analysis: Path, colors: Path | None, referees: int, goalkeepers: int, gap: float
) -> None:
    """Moments worth a mark: where more tracks looked like the referee or a goalkeeper
    than can be on at once.

    The tracks that fit the class best kept it; the others got their next class. A
    mark on the right person there settles it (Studio: Shift+T jumps to the next one,
    T marks). Times are as on Studio's timeline (Ctrl+G goes there).
    """
    from fractions import Fraction

    from openpitch.core.schema.analysis import read_header
    from openpitch.core.teams.assign import conflict_moments, marks_for_analysis, model_for_analysis

    header = read_header(analysis)
    if header is None:
        raise click.ClickException(f"{analysis}: not an analysis file")
    try:
        model = model_for_analysis(analysis, colors=colors)
        marks, _, _ = marks_for_analysis(analysis)
    except ValueError as e:
        raise click.ClickException(str(e)) from e
    result = model.assign(marks, _spec(referees, goalkeepers))
    fps = header.video.fps_nominal or 30.0
    moments = conflict_moments(result.conflicts, round(gap * fps))
    if not moments:
        click.echo("no conflicts")
        return
    pts = model.index.pts
    first = pts.get(0, 0)  # times as Studio shows them
    time_base = Fraction(header.video.time_base)

    def clock(frame: int) -> str:
        from openpitch.core.teams.assign import nearest_frame

        seconds = float((pts[nearest_frame(model.index.frames, frame)] - first) * time_base)
        m, sec = divmod(max(0.0, seconds), 60)
        h, m = divmod(int(m), 60)
        return f"{h}:{m:02d}:{sec:04.1f}" if h else f"{m}:{sec:04.1f}"

    total = sum(c.end - c.start + 1 for c in result.conflicts) / fps
    click.echo(f"{len(moments)} moments, {len(result.conflicts)} conflicts, {total:.0f} s")
    click.echo(f"  {'time':>9}  {'frame':>7}  {'length':>6}  what")
    for moment in moments:
        parts = [
            f"{NAMES[c.key]}: track {c.winner} kept it, track {c.loser} -> {NAMES[c.given]}"
            for c in moment.conflicts
        ]
        length = (moment.end - moment.start + 1) / fps
        click.echo(
            f"  {clock(moment.start):>9}  {moment.start:7}  {length:5.1f}s  {parts[0]}"
            + (f" (+{len(parts) - 1} more)" if len(parts) > 1 else "")
        )


def _box(text: str) -> tuple[float, float, float, float]:
    try:
        x1, y1, x2, y2 = (float(v) for v in text.split(","))
    except ValueError:
        raise click.BadParameter(f"--box must be X1,Y1,X2,Y2: {text!r}") from None
    return x1, y1, x2, y2


@teams_cmd.command("mark")
@click.argument("video", type=VIDEO)
@click.option("--frame", type=int, required=True, help="The frame the person is seen on.")
@click.option("--track", "track_id", type=int, help="The person's track in --analysis.")
@click.option("--analysis", type=ANALYSIS, help="The tracked analysis (with --track).")
@click.option("--box", help="The person's box X1,Y1,X2,Y2 in source pixels at --frame.")
@click.option("--pts", type=int, help="pts of --frame (with --box; default: from the video).")
@click.option(
    "--team",
    type=click.Choice(["0", "1"]),
    help="The team (players, goalkeepers, substitutes).",
)
@click.option("--role", type=click.Choice(ROLES), default="player", show_default=True)
@click.option("--author", help="Who made the mark.")
def mark_cmd(
    video: Path,
    frame: int,
    track_id: int | None,
    analysis: Path | None,
    box: str | None,
    pts: int | None,
    team: str | None,
    role: str,
    author: str | None,
) -> None:
    """Mark who a person of VIDEO is: a team's player, goalkeeper or substitute, a referee,
    or other (coaches, spectators).

    The mark is saved in the video's annotations as the box at that frame, so it stays
    valid when tracking is done again.
    """
    from openpitch.core.teams.marks import MarkError, add_mark, detection_of_track

    team_id = int(team) if team is not None else None
    if (track_id is None) == (box is None):
        raise click.UsageError("give either --track (with --analysis) or --box")
    try:
        if track_id is not None:
            if analysis is None:
                raise click.UsageError("--track needs --analysis")
            frame, pts, bbox = detection_of_track(analysis, track_id, frame)
        else:
            bbox = _box(box)  # type: ignore[arg-type]
            if pts is None:
                from openpitch.core.video import load_frame_index

                pts = load_frame_index(video).pts_of(frame)
        mark = add_mark(
            video, frame=frame, pts=pts, bbox=bbox, team=team_id, role=role, author=author
        )  # type: ignore[arg-type]
    except (MarkError, ValueError) as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"mark {mark.id[:8]}: frame {mark.frame}, box {', '.join(f'{v:.0f}' for v in bbox)}")


@teams_cmd.command("unmark")
@click.argument("video", type=VIDEO)
@click.argument("mark_id")
def unmark_cmd(video: Path, mark_id: str) -> None:
    """Delete the mark MARK_ID (or the start of it) of VIDEO."""
    from openpitch.core.teams.marks import MarkError, remove_mark

    try:
        mark = remove_mark(video, mark_id)
    except MarkError as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"deleted mark {mark.id[:8]}")


@teams_cmd.command("name")
@click.argument("video", type=VIDEO)
@click.option("--team", type=click.Choice(["0", "1"]), required=True)
@click.option("--label", help="The team's name, e.g. Home.")
@click.option("--color", help="Display colour, #rrggbb ('': the colour found for its shirts).")
@click.option(
    "--period",
    type=click.IntRange(min=1),
    help="Name or colour the team in playing time N only (1, 2, ... in time order): a game"
    " of a recording of several, whose teams or kits change. An empty --label or --color"
    " removes it there.",
)
def name_cmd(
    video: Path, team: str, label: str | None, color: str | None, period: int | None
) -> None:
    """Name a team of VIDEO and set its display colour.

    Team 0 and 1 are the two kits. On a tournament day the same kits are worn by
    different teams from game to game, or the other team wears another kit: name and
    colour them per playing time with --period, and each game exported (openpitch clip
    --period) carries its names and colours.
    """
    from openpitch.core.teams.marks import MarkError, name_team

    try:
        teams = name_team(video, int(team), label=label, color=color, period=period)
    except MarkError as e:
        raise click.ClickException(str(e)) from e
    for t in teams:
        click.echo(f"team {t.id}: {t.label or '-'} {t.color or ''}")
