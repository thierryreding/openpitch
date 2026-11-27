# SPDX-License-Identifier: GPL-3.0-or-later
"""The team shape panel (docs/decisions/0023): for a time range, each team's heatmap on
the pitch, its centroid, mean width and depth, and its time in each third.

``ShapePanel`` only shows: the window fills its time ranges from the video's
annotations, runs ``openpitch.core.pitch.shape.shape_job`` as a job when the panel asks
(``computeRequested``), and hands the result back (``show_result``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

#: The range choice that stands for the In mark to the playhead, resolved on Compute.
SELECTION = "selection"
#: Heatmap classes, in the order the panel offers them.
HEAT_CLASSES = ("0", "1", "0g", "1g")


@dataclass(frozen=True)
class RangeChoice:
    """A time range the panel offers: its label, and the keyword arguments of
    ``shape_for_analysis`` that select it."""

    label: str
    kwargs: dict = field(default_factory=dict)


def to_qimage(rgb: np.ndarray) -> QImage:
    """An ``(H, W, 3)`` uint8 array as a QImage (a copy: the array may go)."""
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    height, width, _ = rgb.shape
    return QImage(rgb.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()


class ImageView(QWidget):
    """A picture scaled to fit, keeping its aspect ratio."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.image: QImage | None = None
        policy = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        self.setMinimumSize(200, 130)

    def set_image(self, image: QImage | None) -> None:
        self.image = image
        self.updateGeometry()
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(420, 280)

    def hasHeightForWidth(self) -> bool:
        return self.image is not None

    def heightForWidth(self, width: int) -> int:
        if self.image is None or self.image.width() == 0:
            return super().heightForWidth(width)
        return round(width * self.image.height() / self.image.width())

    def paintEvent(self, event) -> None:
        if self.image is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        iw, ih = self.image.width(), self.image.height()
        scale = min(self.width() / iw, self.height() / ih)
        w, h = iw * scale, ih * scale
        target = QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)
        painter.drawImage(target, self.image)
        painter.end()


def _m(v: float) -> str:
    return "–" if v is None or math.isnan(v) else f"{v:.1f} m"


def _pct(v: float) -> str:
    return f"{100 * v:.0f}%"


class ShapePanel(QWidget):
    """Pick a time range, compute, see the heatmaps and the numbers."""

    computeRequested = Signal(object)  # RangeChoice

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._result = None
        self._names: dict[str, str] = {}
        self.range_combo = QComboBox()
        self.range_combo.setToolTip("The time to look at")
        self.compute_button = QPushButton("Compute")
        self.compute_button.setToolTip(
            "Read the positions of the tracked analysis on screen over this time, smooth"
            " them and sum them up per team (a few seconds to a minute for a half)"
        )
        self.compute_button.clicked.connect(self._compute)
        top = QHBoxLayout()
        top.addWidget(self.range_combo, 1)
        top.addWidget(self.compute_button)

        self.status = QLabel("Choose a time and Compute.")
        self.status.setWordWrap(True)
        self.class_combo = QComboBox()
        self.class_combo.setToolTip("Whose heatmap to show")
        self.class_combo.currentIndexChanged.connect(self._show_heat)
        self.heat_view = ImageView()
        self.heat_caption = QLabel()
        self.heat_caption.setWordWrap(True)
        self.table = QTableWidget(0, 2)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)

        content = QWidget()
        inner = QVBoxLayout(content)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.addWidget(self.status)
        inner.addWidget(self.class_combo)
        inner.addWidget(self.heat_view)
        inner.addWidget(self.heat_caption)
        inner.addWidget(self.table)
        inner.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(scroll, 1)
        self._set_shown(False)

    # -- ranges ----------------------------------------------------------------------

    def set_ranges(self, choices: list[RangeChoice]) -> None:
        """Offer ``choices``, keeping the one chosen if it is still there."""
        current = self.range_combo.currentText()
        self.range_combo.clear()
        for choice in choices:
            self.range_combo.addItem(choice.label, choice)
        index = self.range_combo.findText(current)
        self.range_combo.setCurrentIndex(max(0, index))

    def choice(self) -> RangeChoice | None:
        return self.range_combo.currentData()

    def set_available(self, reason: str | None) -> None:
        """Compute is possible (None), or why not."""
        self.compute_button.setEnabled(reason is None and self.range_combo.count() > 0)
        if reason is not None and self._result is None:
            self.status.setText(reason)

    def _compute(self) -> None:
        choice = self.choice()
        if choice is not None:
            self.computeRequested.emit(choice)

    # -- results ---------------------------------------------------------------------

    def show_message(self, text: str) -> None:
        self.status.setText(text)

    def clear(self, text: str = "Choose a time and Compute.") -> None:
        self._result = None
        self.status.setText(text)
        self._set_shown(False)

    def _set_shown(self, shown: bool) -> None:
        for widget in (self.class_combo, self.heat_view, self.heat_caption, self.table):
            widget.setVisible(shown)

    def show_result(self, result, what: str, names: dict[str, str]) -> None:
        """``result``: a ``ShapeResult``; ``what``: the range it covers; ``names``: the
        name of each class key (a team's name, "... goalkeeper")."""
        self._result, self._names = result, names
        seconds = sum(b - a for a, b in result.ranges)
        self.status.setText(f"{what[:1].upper()}{what[1:]}: {seconds / 60:.1f} min")
        key = self.class_combo.currentData()
        self.class_combo.blockSignals(True)
        self.class_combo.clear()
        for k in HEAT_CLASSES:
            shape = result.classes.get(k)
            if shape is not None and shape.seconds > 0:
                self.class_combo.addItem(names.get(k, k), k)
        index = self.class_combo.findData(key)
        self.class_combo.setCurrentIndex(max(0, index))
        self.class_combo.blockSignals(False)
        self._fill_table()
        self._set_shown(True)
        self._show_heat()

    def _show_heat(self) -> None:
        from openpitch.core.pitch.shape import heat_image

        result = self._result
        key = self.class_combo.currentData()
        if result is None or key is None:
            self.heat_view.set_image(None)
            self.heat_caption.clear()
            return
        shape = result.classes[key]
        image = heat_image(shape.heat, result.dims, result.spec.cell, scale=6)
        self.heat_view.set_image(to_qimage(image))
        left, middle, right = shape.thirds
        self.heat_caption.setText(
            f"Far touchline at the top. {shape.seconds / 60:.0f} person-minutes;"
            f" left third {_pct(left)}, middle {_pct(middle)}, right {_pct(right)}"
        )

    def _fill_table(self) -> None:
        result = self._result
        teams = sorted(result.series)
        self.table.setColumnCount(len(teams))
        self.table.setHorizontalHeaderLabels([self._names.get(str(t), str(t)) for t in teams])
        rows: list[tuple[str, list[str]]] = []
        summaries = {t: result.series[t].summary() for t in teams}
        players = {
            t: float(np.nanmean(result.series[t].players)) if len(result.series[t].players) else 0
            for t in teams
        }
        rows.append(("Players seen (mean)", [f"{players[t]:.1f}" for t in teams]))
        rows.append(("Width (mean)", [_m(summaries[t]["width"]) for t in teams]))
        rows.append(("Depth (mean)", [_m(summaries[t]["depth"]) for t in teams]))
        rows.append(
            (
                "Centroid",
                [
                    f"{_m(summaries[t]['centroid_x'])} along, {_m(summaries[t]['centroid_y'])}"
                    " across"
                    if summaries[t]["instants"]
                    else "–"
                    for t in teams
                ],
            )
        )
        rows.append(("Defends", [result.defends.get(t) or "unknown" for t in teams]))
        for name, i in (("Own third", 0), ("Middle third", 1), ("Attacking third", 2)):
            rows.append((name, [self._third(t, i) for t in teams]))
        self.table.setRowCount(len(rows))
        self.table.setVerticalHeaderLabels([r[0] for r in rows])
        for row, (_, values) in enumerate(rows):
            for col, value in enumerate(values):
                self.table.setItem(row, col, QTableWidgetItem(value))
        self.table.setFixedHeight(
            self.table.horizontalHeader().height()
            + sum(self.table.rowHeight(r) for r in range(len(rows)))
            + 2 * self.table.frameWidth()
        )

    def _third(self, team: int, which: int) -> str:
        """Time in its own (0), the middle (1) or the attacking (2) third, by the side
        it defends; unknown side: "–"."""
        result = self._result
        shape = result.classes.get(str(team))
        side = result.defends.get(team)
        if shape is None or side is None or shape.seconds == 0:
            return "–"
        left, middle, right = shape.thirds
        own, attacking = (left, right) if side == "left" else (right, left)
        return _pct((own, middle, attacking)[which])


class ShapeTools:
    """The team shape panel of the main window (a mixin of
    ``openpitch.studio.window.MainWindow``, which provides ``video``, ``annotations``,
    ``overlay_path``, ``team_model``, ``calibration``, ``pending_in``, ``current``,
    ``_tracked_path``, ``_class_name``, ``_run_job``, ``_action`` and ``waits``)."""

    def _init_shape_tools(self) -> None:
        from PySide6.QtWidgets import QDockWidget

        self.shape_panel = ShapePanel()
        self.shape_dock = QDockWidget("Team shape", self)
        self.shape_dock.setObjectName("team_shape")
        self.shape_dock.setWidget(self.shape_panel)
        self.shape_dock.hide()
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.shape_dock)
        self.shape_dock.visibilityChanged.connect(self._shape_dock_shown)
        self.shape_panel.computeRequested.connect(self.compute_shape)
        #: The analysis the result on show is of.
        self._shape_of = None

    def _make_shape_actions(self, analysis) -> None:
        self.shape_action = self._action(analysis, "Team &shape", "Shift+H", self.toggle_shape)
        self.shape_action.setCheckable(True)
        self.shape_action.setToolTip(
            "For a period, a clip or a stretch of time: each team's heatmap, the width and"
            " depth of its shape, and its time in each third"
        )

    def toggle_shape(self) -> None:
        self.shape_dock.setVisible(not self.shape_dock.isVisible())

    def _shape_dock_shown(self, visible: bool) -> None:
        if visible:
            self._refresh_shape_ranges()
        self._update_enabled()

    def _shape_reason(self) -> str | None:
        """Why the team shape cannot be computed now, or None."""
        if self.video is None:
            return "Open a video first."
        if self.job is not None:
            return f"Waits for {self._job_title.lower()} to finish."
        if self.waits.waiting("analysis"):
            return "Waits for the analysis to load."
        if self._tracked_path() is None:
            return "Needs a tracked analysis on screen: Track players first."
        if self.calibration is None or not self.calibration.ready:
            return "Needs a pitch calibration: Analysis > Calibrate pitch."
        if self.waits.waiting("teams"):
            return "Waits for the tracks to be sorted into teams."
        if self.team_model is None:
            return "Needs the teams: Sample shirt colours, then Mark teams."
        return None

    def _update_shape_actions(self, has_video: bool) -> None:
        from openpitch.studio.feedback import set_available

        set_available(self.shape_action, None if has_video else "Open a video first.")
        self.shape_action.setChecked(self.shape_dock.isVisible())
        if self.shape_dock.isVisible():
            self.shape_panel.set_available(self._shape_reason())
        if self._shape_of is not None and self._shape_of != self._tracked_path():
            self._shape_of = None
            self.shape_panel.clear()

    def _refresh_shape_ranges(self) -> None:
        """Offer the playing time, each period, each clip, and In to the playhead."""
        from openpitch.core.schema.annotations import clips, periods
        from openpitch.studio.timeline import format_time

        if not self.shape_dock.isVisible():
            return
        choices: list[RangeChoice] = []
        spans = periods(self.annotations) if self.annotations is not None else []
        if spans:
            choices.append(RangeChoice("All playing time"))
            if len(spans) > 1:
                choices += [
                    RangeChoice(f"Period {i}", {"period": i}) for i in range(1, len(spans) + 1)
                ]
        else:
            choices.append(RangeChoice("The whole analysis"))
        if self.video is not None and self.pending_in is not None:
            shown = format_time(self.timeline.time_of(self.pending_in), False)
            choices.append(RangeChoice(f"From In ({shown}) to the playhead", {SELECTION: True}))
        for number, event in enumerate(clips(self.annotations) if self.annotations else [], 1):
            title = event.title or f"Clip {number}"
            choices.append(RangeChoice(f"Clip: {title}", {"clip": event.id}))
        self.shape_panel.set_ranges(choices)
        self.shape_panel.set_available(self._shape_reason())

    def compute_shape(self, choice: RangeChoice):
        from openpitch.core.jobs import Job
        from openpitch.core.pitch.shape import shape_job

        path = self._tracked_path()
        if self._shape_reason() is not None or path is None:
            return None
        kwargs = dict(choice.kwargs)
        if kwargs.pop(SELECTION, False):
            if self.pending_in is None:
                return None
            a, b = sorted((self.pending_in, self.current))
            tb = self.video.index.time_base
            kwargs["start"], kwargs["end"] = (float(self._pts(f) * tb) for f in (a, b))
            if kwargs["end"] <= kwargs["start"]:
                self.shape_panel.show_message("Move the playhead away from the In mark.")
                return None

        def done(outcome) -> None:
            if self._tracked_path() != path:
                return  # another analysis meanwhile
            result, what = outcome
            names = {k: self._class_name(k) for k in HEAT_CLASSES}
            self._shape_of = path
            self.shape_panel.show_result(result, what, names)

        def failed(message: str) -> None:
            self.shape_panel.show_message(message.split("\n\n", 1)[0])

        self.shape_panel.show_message(f"Computing the team shape ({choice.label})…")
        job = Job(shape_job, str(path), **kwargs)
        return self._run_job(job, "Computing the team shape…", "Team shape", done, failed)
