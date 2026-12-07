# SPDX-License-Identifier: GPL-3.0-or-later
"""Team marks and team names: a person's input, saved in the video's annotations file
(docs/decisions/0020).

A mark is made on a detection: by its box at a frame (Studio, a click), or by a track
id at a frame (the command line), which is looked up in the analysis and saved as the
box, so the mark refers to pixels and never to the track id.
"""

from __future__ import annotations

import os
from pathlib import Path

from openpitch.core.schema.analysis import DEFAULT_VIEW, Frame, iter_records
from openpitch.core.schema.annotations import Role, TeamInfo, TeamMark


class MarkError(ValueError):
    pass


def detection_of_track(
    analysis: str | os.PathLike[str], track_id: int, frame: int
) -> tuple[int, int, tuple[float, float, float, float]]:
    """The analyzed frame nearest ``frame`` on which ``track_id`` was seen, its pts and
    the track's box there. Raises ``MarkError`` if the track does not exist."""
    best: tuple[int, int, int, tuple[float, float, float, float]] | None = None
    for record in iter_records(analysis):
        if not isinstance(record, Frame):
            continue
        for d in record.detections:
            if d.track_id == track_id and d.cls != "ball":
                distance = abs(record.frame - frame)
                if best is None or distance < best[0]:
                    best = (distance, record.frame, record.pts, d.bbox)
                break
        if best is not None and record.frame > frame and best[0] < record.frame - frame:
            break
    if best is None:
        raise MarkError(f"{analysis}: no track {track_id}")
    return best[1], best[2], best[3]


def _annotations(video: str | os.PathLike[str]):
    from openpitch.core.schema.annotations import open_for_video
    from openpitch.core.video import load_frame_index

    return open_for_video(Path(video), load_frame_index(video))


def add_mark(
    video: str | os.PathLike[str],
    *,
    frame: int,
    pts: int,
    bbox: tuple[float, float, float, float],
    team: int | None,
    role: Role = "player",
    view_id: str = DEFAULT_VIEW,
    author: str | None = None,
    annotations=None,
) -> TeamMark:
    """Save a mark in the video's annotations (``annotations``: the open file, if the
    caller has it). A mark on the same box at the same frame replaces the old one."""
    annotations = annotations if annotations is not None else _annotations(video)
    mark = TeamMark(
        view_id=view_id,
        frame=frame,
        pts=pts,
        bbox=tuple(float(v) for v in bbox),  # type: ignore[arg-type]
        team=team,
        role=role,
        author=author,
    )
    for old in annotations.team_marks(view_id):
        if old.frame == frame and _same_box(old.bbox, mark.bbox):
            mark = mark.model_copy(update={"id": old.id})
    return annotations.put_mark(mark)


def _same_box(a, b) -> bool:
    return max(abs(x - y) for x, y in zip(a, b, strict=True)) < 1.0


def remove_mark(video: str | os.PathLike[str], mark_id: str, annotations=None) -> TeamMark:
    """Delete a mark by its id, or by the start of it when only one id starts so."""
    annotations = annotations if annotations is not None else _annotations(video)
    hits = [m for m in annotations.marks if m.id.startswith(mark_id)]
    if len(hits) != 1:
        raise MarkError(f"{'no' if not hits else 'more than one'} mark {mark_id!r}")
    annotations.delete_mark(hits[0].id)
    return hits[0]


def name_team(
    video: str | os.PathLike[str],
    team: int,
    *,
    label: str | None = None,
    color: str | None = None,
    view_id: str = DEFAULT_VIEW,
    annotations=None,
    period: int | None = None,
) -> list[TeamInfo]:
    """Set a team's label and display colour (``#rrggbb``) in the video's view; the
    other team keeps its entry. Returns the view's teams.

    With ``period`` (1, 2, ... in time order), they are set for that playing time only
    (a game of a tournament day, docs/decisions/0026 and 0030): an empty label or colour
    removes it there, so the view's applies again. Returns the teams as named in that
    playing time.
    """
    if team not in (0, 1):
        raise MarkError("team must be 0 or 1")
    if color and not (
        len(color) == 7
        and color[0] == "#"
        and all(c in "0123456789abcdefABCDEF" for c in color[1:])
    ):
        raise MarkError(f"colour must be #rrggbb: {color!r}")
    annotations = annotations if annotations is not None else _annotations(video)
    if period is not None:
        return _name_in_period(annotations, team, label, color, period, view_id)
    view = annotations.view(view_id)
    teams = {t.id: t for t in (view.teams if view is not None else [])}
    old = teams.get(team) or TeamInfo(id=team)
    teams[team] = old.model_copy(
        update={
            **({"label": label} if label is not None else {}),
            **({"color": color.lower() or None} if color is not None else {}),
        }
    )
    result = [teams[k] for k in sorted(teams)]
    annotations.update_view(view_id, teams=[t.model_dump() for t in result])
    return result


def _name_in_period(
    annotations, team: int, label: str | None, color: str | None, period: int, view_id: str
) -> list[TeamInfo]:
    from openpitch.core.schema.annotations import period_events, teams_in

    events = period_events(annotations)
    if not 1 <= period <= len(events):
        raise MarkError(f"no playing time {period} ({len(events)} marked)")
    event = events[period - 1]
    if label is not None or color is not None:
        named = {t.id: t for t in event.teams}
        old = named.get(team) or TeamInfo(id=team)
        new = old.model_copy(
            update={
                **({"label": label or None} if label is not None else {}),
                **({"color": color.lower() or None} if color is not None else {}),
            }
        )
        if new.label or new.color:
            named[team] = new
        else:
            named.pop(team, None)
        annotations.put(event.model_copy(update={"teams": [named[k] for k in sorted(named)]}))
    return teams_in(annotations, event.pts_start, event.pts_end, view_id)
