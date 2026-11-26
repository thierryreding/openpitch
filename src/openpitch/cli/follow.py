# SPDX-License-Identifier: GPL-3.0-or-later
"""``openpitch follow``: camera paths that follow the action, for clips of a panorama
(docs/decisions/0016)."""

from __future__ import annotations

from pathlib import Path

import click


@click.command("follow")
@click.argument("panorama", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--clip",
    "clips",
    multiple=True,
    help="A clip to follow: its title, number in time order (1, 2, ...) or the start of"
    " its id. Repeat for several.",
)
@click.option("--all", "all_clips", is_flag=True, help="Follow every clip (not playing time).")
@click.option(
    "--analysis",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="The tracked analysis (default: the newest tracked file of the panorama).",
)
@click.option(
    "--dead-zone",
    type=float,
    default=None,
    help="Middle of the view the action may move in without moving the camera, as a"
    " fraction of half the view [default: 0.3].",
)
@click.option("--smooth", type=float, default=None, help="Seconds of smoothing [default: 1].")
def follow_cmd(
    panorama: Path,
    clips: tuple[str, ...],
    all_clips: bool,
    analysis: Path | None,
    dead_zone: float | None,
    smooth: float | None,
) -> None:
    """Suggest a camera path for clips of PANORAMA that follows the ball, else the players
    near where it was last, else all players, from the panorama's tracking ('openpitch
    track').

    The paths go into the panorama's annotations file as suggestions, to review in Studio.
    A clip with a confirmed or hand-made path keeps it; a suggested one is replaced.
    """
    from openpitch.core.schema.annotations import PERIOD, Annotations, find_annotations
    from openpitch.core.stitch.follow import (
        ClipSpan,
        FollowSpec,
        apply_paths,
        find_tracking,
        follow_clips,
    )
    from openpitch.core.stitch.view import find_layout
    from openpitch.core.video import load_frame_index

    if bool(clips) == all_clips:
        raise click.UsageError("give --clip (one or more) or --all")
    layout = find_layout(panorama)
    if layout is None:
        raise click.ClickException(
            f"{panorama.name} is not a panorama: no .stitch.json and no stitch step in its lineage"
        )
    from openpitch.core.fingerprint import fingerprint

    content_hash = load_frame_index(panorama).content_hash or fingerprint(panorama)
    found = find_annotations(content_hash, panorama)
    if found is None:
        raise click.ClickException(f"{panorama.name} has no clips (no annotations file)")
    annotations = Annotations.load(found)
    events = sorted(
        (e for e in annotations.events if e.is_span and e.event_type != PERIOD),
        key=lambda e: e.pts_start,
    )
    if all_clips:
        chosen = events
    else:
        chosen = []
        for name in clips:
            match = _match(events, name)
            if match is None:
                raise click.ClickException(f"no clip {name!r} ({len(events)} clips)")
            chosen.append(match)
    if not chosen:
        raise click.ClickException("no clips to follow")
    analysis = analysis or find_tracking(panorama, content_hash)
    if analysis is None:
        raise click.ClickException(
            f"{panorama.name} has no tracked analysis: run openpitch detect and track first"
        )
    overrides = {
        k: v for k, v in {"dead_zone": dead_zone, "smooth": smooth}.items() if v is not None
    }
    spec = FollowSpec(**overrides)
    spans = [ClipSpan(id=e.id, pts_start=e.pts_start, pts_end=e.pts_end) for e in chosen]
    click.echo(f"tracking: {analysis.name}")
    try:
        result = follow_clips(panorama, analysis, spans, spec, layout=layout)
    except ValueError as e:
        raise click.ClickException(str(e)) from e
    applied = apply_paths(annotations, result.paths)
    frames = result.ball + result.near + result.players + result.none
    click.echo(
        f"{len(result.paths)} paths in {result.seconds:.2f} s from {frames} frames: ball"
        f" {result.ball}, players near it {result.near}, all players {result.players},"
        f" nothing {result.none}"
    )
    click.echo(
        f"suggested on {applied.applied} clips, {applied.unchanged} unchanged,"
        f" {applied.kept} kept (confirmed or made by hand); {annotations.path.name}"
    )
    missing = [e for e in chosen if e.id not in result.paths]
    if missing:
        click.echo(f"{len(missing)} clips have nobody to follow (no tracking there)")


def _match(events, name: str):
    """A clip by its title, its number in time order, or the start of its id."""
    for e in events:
        if e.title == name:
            return e
    if name.isdigit() and 1 <= int(name) <= len(events):
        return events[int(name) - 1]
    hits = [e for e in events if e.id.startswith(name)]
    return hits[0] if len(hits) == 1 else None
