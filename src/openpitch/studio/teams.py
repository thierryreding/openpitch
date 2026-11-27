# SPDX-License-Identifier: GPL-3.0-or-later
"""Teams in Studio (docs/decisions/0020): boxes and the pitch view in team colours, and
marking who someone is.

A tracked analysis with colour samples (Analysis > Sample shirt colours, or ``openpitch
teams sample``) gets a ``TeamModel``, built on a thread of its own (a few seconds for a
half). The assignment itself is redone on every mark (a fraction of a second). While
Analysis > Mark teams is on, a click on a person opens a menu of the classes; the mark
is saved in the annotations as the box at that frame.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal, Slot
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QMenu, QMessageBox

from openpitch.core.jobs import Job
from openpitch.core.schema.analysis import DEFAULT_VIEW, Analysis, Detection
from openpitch.core.teams.assign import CLASSES, TeamAssignment, TeamModel, conflict_moments

#: Colours of classes without a colour of their own (no members yet).
FALLBACK = {
    "0": "#ff5050",
    "1": "#4aa8ff",
    "0g": "#ff9a30",
    "1g": "#30e0ff",
    "r": "#202020",
    "o": "#b0b0b0",
}


class TeamLoader(QObject):
    """Builds the ``TeamModel`` of a loaded analysis on its own thread."""

    ready = Signal(object, object)  # (analysis path, TeamModel or None)
    failed = Signal(str)
    _requested = Signal(object, object)

    def __init__(self) -> None:
        super().__init__()
        self._thread = QThread()
        self._thread.setObjectName("openpitch-teams")
        self.moveToThread(self._thread)
        self._requested.connect(self._build)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._thread.quit()
        self._thread.wait()

    def build(self, path: Path, analysis: Analysis) -> None:
        self._requested.emit(path, analysis)

    @Slot(object, object)
    def _build(self, path: Path, analysis: Analysis) -> None:
        from openpitch.core.teams.assign import model_for_analysis
        from openpitch.core.teams.sample import find_colors

        try:
            if find_colors(path) is None:
                self.ready.emit(path, None)
                return
            frames = [analysis.frames[f] for f in sorted(analysis.frames)]
            self.ready.emit(path, model_for_analysis(path, frames=frames))
        except Exception as exc:  # anything: show it, keep running
            self.failed.emit(f"{path.name}: {exc}")


class TeamTools:
    """Teams of the main window (a mixin of ``openpitch.studio.window.MainWindow``, which
    provides ``view``, ``video``, ``annotations``, ``overlay``, ``overlay_path``,
    ``_run_job``, ``_action``, ``_update_overlay`` and the status bar)."""

    def _init_team_tools(self) -> None:
        self.team_model: TeamModel | None = None
        self.teams: TeamAssignment | None = None
        self.marking_teams = False
        self.team_loader = TeamLoader()
        self.team_loader.ready.connect(self._team_model_ready)
        self.team_loader.failed.connect(self._team_model_failed)
        self.team_loader.start()
        self.view.teamClicked.connect(self._team_clicked)

    def _make_team_actions(self, analysis) -> None:
        self.sample_colors_action = self._action(
            analysis, "Sample shirt &colours", None, self.sample_colors
        )
        self.sample_colors_action.setToolTip(
            "Decode a keyframe per second and save the shirt colours of the people, so"
            " that tracked players can be sorted into teams"
        )
        self.mark_teams_action = self._action(analysis, "&Mark teams", "T", self.toggle_mark_teams)
        self.mark_teams_action.setCheckable(True)
        self.mark_teams_action.setToolTip(
            "Click a person to say who they are: a player or goalkeeper of a team, a"
            " referee, or someone else. One player of each team is enough to start."
        )

        self.next_conflict_action = self._action(
            analysis, "&Next team conflict", "Shift+T", self.next_team_conflict
        )
        self.next_conflict_action.setToolTip(
            "Go to the next moment where more people looked like the referee or a"
            " goalkeeper than can be on at once: a mark there settles it"
        )

    def _update_team_actions(self, has_video: bool, busy: tuple[bool, str]) -> None:
        """``busy``: whether a job runs, and the reason to give then."""
        from openpitch.studio.feedback import first_reason, set_available

        no_video = (not has_video, "Open a video first.")
        if self.waits.waiting("analysis"):
            untracked = (True, "Waits for the analysis to load.")
        else:
            untracked = (
                self._tracked_path() is None,
                "Only with a tracked analysis on screen: Track players first.",
            )
        set_available(self.sample_colors_action, first_reason(no_video, busy, untracked))
        if self.waits.waiting("teams"):
            no_model = (True, "Waits for the tracks to be sorted into teams.")
        else:
            no_model = (
                self.team_model is None,
                "Sample shirt colours first." if self._tracked_path() else untracked[1],
            )
        set_available(self.mark_teams_action, first_reason(no_video, untracked, no_model))
        self.mark_teams_action.setChecked(self.marking_teams)
        set_available(
            self.next_conflict_action,
            first_reason(
                no_video,
                untracked,
                no_model,
                (
                    self.teams is None or not self.teams.conflicts,
                    "No conflicts: never more referees or goalkeepers at once than allowed.",
                ),
            ),
        )

    def _tracked_path(self) -> Path | None:
        if (
            self.overlay is not None
            and self.overlay_path is not None
            and self.overlay.analysis.header.params.get("stage") == "track"
        ):
            return self.overlay_path
        return None

    def _reset_teams(self) -> None:
        self.team_model = None
        self.teams = None
        self.waits.end("teams")
        self._stop_marking_teams()

    # -- the model ----------------------------------------------------------------------------

    def _team_analysis_loaded(self, path: Path, analysis: Analysis) -> None:
        self._reset_teams()
        if analysis.header.params.get("stage") == "track":
            self.waits.begin("teams", "Sorting the tracks into teams…")
            self.team_loader.build(path, analysis)

    def _team_model_ready(self, path: Path, model: TeamModel | None) -> None:
        if path != self.overlay_path:
            return  # another analysis was loaded meanwhile
        self.waits.end("teams")
        self.team_model = model
        self._assign_teams()
        self._update_enabled()

    def _team_model_failed(self, message: str) -> None:
        self.waits.end("teams")
        self._update_enabled()
        self.statusBar().showMessage(f"Teams: {message}")

    def _team_marks(self) -> list:
        if self.annotations is None:
            return []
        return self.annotations.team_marks(self._team_view_id())

    def _team_view_id(self) -> str:
        if self.overlay is not None:
            return self.overlay.analysis.header.view.id
        return DEFAULT_VIEW

    def _assign_teams(self) -> None:
        if self.team_model is None:
            self.teams = None
            return
        self.teams = self.team_model.assign(self._team_marks())
        self._update_overlay()
        if hasattr(self, "_shape_teams_changed"):
            self._shape_teams_changed()
        counts = {c.key: c.tracks for c in self.teams.classes.values()}
        names = ", ".join(
            f"{self._class_name(k)} {n}" for k, n in counts.items() if n and k in CLASSES
        )
        self.statusBar().showMessage(f"Teams (tracks): {names}")

    # -- colours ------------------------------------------------------------------------------

    def _team_infos(self) -> dict:
        if self.annotations is None:
            return {}
        view = self.annotations.view(self._team_view_id())
        return {t.id: t for t in (view.teams if view is not None else [])}

    def _class_name(self, key: str) -> str:
        team, role = CLASSES[key]
        if team is None:
            return "Referee" if role == "referee" else "Other"
        info = self._team_infos().get(team)
        name = info.label if info is not None and info.label else "Team " + "AB"[team]
        return name if role == "player" else f"{name} goalkeeper"

    def _class_color(self, key: str) -> str:
        team, role = CLASSES[key]
        info = self._team_infos().get(team) if team is not None else None
        if info is not None and info.color and role == "player":
            return info.color
        found = self.teams.classes.get(key) if self.teams is not None else None
        if found is not None and found.color and key != "o":
            return found.color
        return FALLBACK[key]

    def team_colors(self, detections: list[Detection], frame: int) -> list[str | None]:
        """Per detection: the colour of its class at ``frame`` (None: unknown)."""
        if self.teams is None:
            return [None] * len(detections)
        out: list[str | None] = []
        for d in detections:
            segment = self.teams.at(d.track_id, frame) if d.cls != "ball" else None
            key = segment.key if segment is not None else None
            out.append(self._class_color(key) if key is not None else None)
        return out

    def team_positions(self, positions: list, frame: int) -> tuple[list, list[str | None]]:
        """``positions`` with the team and role of their tracks, and their colours."""
        from dataclasses import replace

        if self.teams is None:
            return positions, [None] * len(positions)
        out, colors = [], []
        for p in positions:
            segment = self.teams.at(p.track_id, frame) if p.cls != "ball" else None
            if segment is not None and segment.key is not None:
                p = replace(p, team=segment.team, role=segment.role)
                colors.append(self._class_color(segment.key))
            else:
                colors.append(None)
            out.append(p)
        return out, colors

    # -- sampling -----------------------------------------------------------------------------

    def sample_colors(self) -> Job | None:
        path = self._tracked_path()
        if self.video is None or self.job is not None or path is None:
            return None
        from openpitch.core.teams.sample import sample_colors

        video = self.video.path

        def done(result) -> None:
            if self.overlay is None or self.overlay_path != path:
                return
            self.statusBar().showMessage(
                f"{result.samples} shirt colours from {result.frames} frames"
            )
            self.waits.begin("teams", "Sorting the tracks into teams…")
            self.team_loader.build(path, self.overlay.analysis)

        job = Job(sample_colors, path, video=video)
        return self._run_job(job, "Sampling shirt colours…", "Shirt colours", done)

    # -- marking ------------------------------------------------------------------------------

    def toggle_mark_teams(self) -> None:
        if self.marking_teams:
            self._stop_marking_teams()
        elif self.team_model is not None and self.annotations is not None:
            self.marking_teams = True
            self.view.marking_teams = True
            self.statusBar().showMessage("Click a person to mark who they are; T or Esc to stop")
        self._update_enabled()

    def next_team_conflict(self) -> bool:
        """Seek to the start of the next conflict moment after the playhead (from the
        start again after the last one); False when there are none."""
        if self.teams is None or not self.teams.conflicts or self.overlay is None:
            return False
        fps = self.overlay.analysis.header.video.fps_nominal or 30.0
        moments = conflict_moments(self.teams.conflicts, round(5 * fps))
        later = [m for m in moments if m.start > self.current]
        moment = later[0] if later else moments[0]
        n = moments.index(moment) + 1
        self.seek(moment.start)
        names = "; ".join(
            f"{self._class_name(c.key)}: track {c.loser} taken as {self._class_name(c.given)}"
            for c in moment.conflicts[:2]
        )
        self.statusBar().showMessage(
            f"Team conflict {n} of {len(moments)}: {names}. T to mark who is who"
        )
        return True

    def _stop_marking_teams(self) -> None:
        self.marking_teams = False
        if hasattr(self, "view"):
            self.view.marking_teams = False

    def _person_at(self, x: float, y: float, frame: int) -> Detection | None:
        """The tracked person whose box holds (x, y) at ``frame``; the smallest box when
        boxes overlap (the one in front is usually the smaller one further down)."""
        if self.overlay is None:
            return None
        hits = [
            d
            for d in self.overlay.at(frame)
            if d.track_id is not None
            and d.cls != "ball"
            and d.bbox[0] <= x <= d.bbox[2]
            and d.bbox[1] <= y <= d.bbox[3]
        ]
        if not hits:
            return None
        return min(hits, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]))

    def _analyzed_frame(self, frame: int) -> int:
        """The analyzed frame whose detections are on screen at ``frame``."""
        import numpy as np

        assert self.overlay is not None
        frames = self.overlay.frames
        i = int(np.searchsorted(frames, frame, side="right")) - 1
        return int(frames[max(0, i)])

    def _choose_class(self, detection: Detection, current: str | None, marked: bool):
        """Ask which class a person is: a class key, "remove" (the mark), or None."""
        menu = QMenu(self)
        chosen = {}
        for key in CLASSES:
            action = menu.addAction(self._class_name(key))
            action.setCheckable(True)
            action.setChecked(key == current)
            chosen[action] = key
        if marked:
            menu.addSeparator()
            chosen[menu.addAction("Remove the mark")] = "remove"
        picked = menu.exec(QCursor.pos())
        return chosen.get(picked)

    def _team_clicked(self, x: float, y: float) -> None:
        if not self.marking_teams or self.video is None or self.annotations is None:
            return
        frame = self.shown if self.shown is not None else self.current
        person = self._person_at(x, y, frame)
        if person is None:
            self.statusBar().showMessage("No tracked person there")
            return
        analyzed = self._analyzed_frame(frame)
        segment = self.teams.at(person.track_id, analyzed) if self.teams is not None else None
        here = [
            m for m in self._team_marks() if m.frame == analyzed and _same_box(m.bbox, person.bbox)
        ]
        key = self._choose_class(person, segment.key if segment else None, bool(here))
        if key is None:
            return
        from openpitch.core.teams.marks import add_mark, remove_mark

        try:
            if key == "remove":
                for m in here:
                    remove_mark(self.video.path, m.id, annotations=self.annotations)
            else:
                team, role = CLASSES[key]
                add_mark(
                    self.video.path,
                    frame=analyzed,
                    pts=self.video.index.pts_of(analyzed),
                    bbox=person.bbox,
                    team=team,
                    role=role,  # type: ignore[arg-type]
                    view_id=self._team_view_id(),
                    annotations=self.annotations,
                )
        except OSError as exc:
            QMessageBox.critical(self, "Could not save the mark", str(exc))
            return
        self._assign_teams()


def _same_box(a, b) -> bool:
    return max(abs(x - y) for x, y in zip(a, b, strict=True)) < 1.0
