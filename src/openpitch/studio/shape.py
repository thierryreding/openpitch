# SPDX-License-Identifier: GPL-3.0-or-later
"""The team shape panel (docs/decisions/0023): for a time range, each team's heatmap on
the pitch, its centroid, mean width and depth, hull area and spread, its time in each
third, and the shape over time.

``ShapePanel`` only shows. The window fills its time ranges from the video's
annotations, and computes from what it holds in memory: the smoothed positions of the
whole analysis (also the pitch view's, ``openpitch.studio.smoothing``) cut by its
current team assignment (``openpitch.core.pitch.shape.tracks_by_class``), on a thread
of its own (``ShapeWorker``): a second or two for a half, so new marks show at once.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QObject, QRectF, QSize, Qt, QThread, Signal, Slot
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


#: The shape over time: what can be plotted, its unit, and how to get it from a series.
METRICS = {
    "Hull area": ("m²", lambda s: s.hull),
    "Spread": ("m", lambda s: s.spread),
    "Width": ("m", lambda s: s.width),
    "Depth": ("m", lambda s: s.depth),
}
#: The plotted lines are a running mean over this many seconds.
PLOT_MEAN_S = 5.0


def running_mean(values: np.ndarray, n: int) -> np.ndarray:
    """The mean of each ``n`` samples around each one, ignoring NaN; NaN where all are."""
    v = np.asarray(values, np.float64)
    if n <= 1 or len(v) == 0:
        return v.copy()
    ok = np.isfinite(v)
    kernel = np.ones(n)
    total = np.convolve(np.where(ok, v, 0.0), kernel, "same")
    count = np.convolve(ok.astype(float), kernel, "same")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = total / count
    out[~ok] = np.nan  # no line where there is no shape
    return out


def _ticks(top: float) -> list[float]:
    """Round values for gridlines between 0 and ``top``: steps of 1, 2 or 5 times a
    power of ten, three or four of them."""
    raw = top / 4
    power = 10 ** math.floor(math.log10(raw)) if raw > 0 else 1
    step = next(m * power for m in (1, 2, 5, 10) if m * power >= raw)
    return [step * k for k in range(1, int(top // step) + 1) if step * k < top]


class ShapeTimeline(QWidget):
    """A metric of each team over the instants of the range, one after the other (the
    ranges' breaks marked); a click asks to go there (``clicked``: seconds)."""

    clicked = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.times = np.zeros(0)
        self.lines: list[tuple[str, np.ndarray]] = []  # (colour, values)
        self.unit = ""
        self.threshold: float | None = None
        self.breaks: list[int] = []
        self.cursor: int | None = None
        self.setMinimumHeight(120)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click to go there in the video")

    def sizeHint(self) -> QSize:
        return QSize(420, 150)

    def set_data(self, times, lines, unit: str, threshold: float | None, step: float):
        self.times = np.asarray(times, np.float64)
        self.lines, self.unit, self.threshold = lines, unit, threshold
        gaps = np.flatnonzero(np.diff(self.times) > 1.5 * step) + 1 if len(times) > 1 else []
        self.breaks = [int(g) for g in gaps]
        self.update()

    def set_cursor(self, t: float | None) -> None:
        """Mark the instant nearest ``t`` (seconds), if it is in the range."""
        cursor = None
        if t is not None and len(self.times):
            i = int(np.clip(np.searchsorted(self.times, t), 0, len(self.times) - 1))
            if abs(self.times[i] - t) < 1.0:
                cursor = i
        if cursor != self.cursor:
            self.cursor = cursor
            self.update()

    def _plot_rect(self) -> QRectF:
        return QRectF(44, 8, max(1, self.width() - 52), max(1, self.height() - 26))

    def _top(self) -> float:
        values = [v[np.isfinite(v)] for _, v in self.lines]
        values = [v for v in values if len(v)]
        top = max((float(np.percentile(v, 99)) for v in values), default=1.0)
        if self.threshold is not None:
            top = max(top, self.threshold * 1.2)
        return top * 1.1 or 1.0

    def paintEvent(self, event) -> None:
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QColor, QPen, QPolygonF

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self._plot_rect()
        painter.fillRect(rect, QColor("#ffffff"))
        n = len(self.times)
        if n < 2 or not self.lines:
            painter.end()
            return
        top = self._top()

        def x_of(i: float) -> float:
            return rect.left() + rect.width() * i / (n - 1)

        def y_of(v: float) -> float:
            return rect.bottom() - rect.height() * min(v, top) / top

        grid = QPen(QColor("#dddddd"))
        painter.setPen(grid)
        text = QColor("#555555")
        for v in _ticks(top):
            painter.setPen(grid)
            painter.drawLine(QPointF(rect.left(), y_of(v)), QPointF(rect.right(), y_of(v)))
            painter.setPen(text)
            painter.drawText(QRectF(0, y_of(v) - 8, 40, 16), Qt.AlignmentFlag.AlignRight,
                             f"{v:.0f}")  # fmt: skip
        painter.setPen(QPen(QColor("#999999"), 1, Qt.PenStyle.DashLine))
        for b in self.breaks:
            painter.drawLine(
                QPointF(x_of(b - 0.5), rect.top()), QPointF(x_of(b - 0.5), rect.bottom())
            )
        if self.threshold is not None:
            painter.setPen(QPen(QColor("#b35c00"), 1, Qt.PenStyle.DotLine))
            y = y_of(self.threshold)
            painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
        for color, values in self.lines:
            painter.setPen(QPen(QColor(color), 1.6))
            run: list = []
            for i, v in enumerate(values):
                if np.isfinite(v) and i not in self.breaks:
                    run.append(QPointF(x_of(i), y_of(float(v))))
                    continue
                if len(run) > 1:
                    painter.drawPolyline(QPolygonF(run))
                run = [QPointF(x_of(i), y_of(float(v)))] if np.isfinite(v) else []
            if len(run) > 1:
                painter.drawPolyline(QPolygonF(run))
        if self.cursor is not None:
            painter.setPen(QPen(QColor("#d00000"), 1))
            x = x_of(self.cursor)
            painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
        painter.setPen(text)
        painter.drawText(QRectF(rect.left(), rect.bottom() + 2, rect.width(), 16),
                         Qt.AlignmentFlag.AlignLeft, self.unit)  # fmt: skip
        painter.end()

    def mousePressEvent(self, event) -> None:
        n = len(self.times)
        rect = self._plot_rect()
        if n < 2 or event.button() != Qt.MouseButton.LeftButton:
            return
        f = (event.position().x() - rect.left()) / rect.width()
        i = int(round(np.clip(f, 0.0, 1.0) * (n - 1)))
        self.clicked.emit(float(self.times[i]))


def _m(v: float) -> str:
    return "–" if v is None or math.isnan(v) else f"{v:.1f} m"


def _m2(v: float) -> str:
    return "–" if v is None or math.isnan(v) else f"{v:.0f} m²"


def _pct(v: float) -> str:
    return f"{100 * v:.0f}%"


class ShapePanel(QWidget):
    """Pick a time range, compute, see the heatmaps and the numbers."""

    computeRequested = Signal(object)  # RangeChoice
    seekRequested = Signal(float)  # seconds (pts times the time base)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._result = None
        self._names: dict[str, str] = {}
        self._colors: dict[str, str] = {}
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
        self.table.setWordWrap(False)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget()
        inner = QVBoxLayout(content)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.addWidget(self.status)
        inner.addWidget(self.class_combo)
        inner.addWidget(self.heat_view)
        inner.addWidget(self.heat_caption)
        inner.addWidget(self.table)
        self.metric_combo = QComboBox()
        self.metric_combo.addItems(list(METRICS))
        self.metric_combo.setToolTip(
            "Over time, a running mean of 5 s per team. Hull area: the area inside the"
            " outermost players, small when they bunch up (the dotted line). Spread: their"
            " mean distance from the team's centre."
        )
        self.metric_combo.currentIndexChanged.connect(self._show_timeline)
        self.timeline = ShapeTimeline()
        self.timeline.clicked.connect(self.seekRequested)
        inner.addWidget(self.metric_combo)
        inner.addWidget(self.timeline)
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
        for widget in (
            self.class_combo,
            self.heat_view,
            self.heat_caption,
            self.table,
            self.metric_combo,
            self.timeline,
        ):
            widget.setVisible(shown)

    def show_result(
        self, result, what: str, names: dict[str, str], colors: dict[str, str] | None = None
    ) -> None:
        """``result``: a ``ShapeResult``; ``what``: the range it covers; ``names``: the
        name of each class key (a team's name, "... goalkeeper"); ``colors``: the colour
        of each, for the lines over time."""
        self._result, self._names = result, names
        self._colors = colors or {}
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
        self._show_timeline()

    def _show_timeline(self) -> None:
        result = self._result
        if result is None:
            return
        metric = self.metric_combo.currentText()
        unit, get = METRICS[metric]
        n = max(1, round(PLOT_MEAN_S / result.spec.step))
        fallback = {0: "#1f77b4", 1: "#d62728"}
        lines = [
            (self._colors.get(str(t)) or fallback.get(t, "#333333"),
             running_mean(get(result.series[t]), n))
            for t in sorted(result.series)
        ]  # fmt: skip
        threshold = result.spec.small_hull if metric == "Hull area" else None
        self.timeline.set_data(result.times, lines, f"{metric} ({unit})", threshold,
                               result.spec.step)  # fmt: skip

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
        summaries = {t: result.series[t].summary(result.spec.small_hull) for t in teams}
        players = {
            t: float(np.nanmean(result.series[t].players)) if len(result.series[t].players) else 0
            for t in teams
        }
        rows.append(("Players seen (mean)", [f"{players[t]:.1f}" for t in teams]))
        rows.append(("Width (mean)", [_m(summaries[t]["width"]) for t in teams]))
        rows.append(("Depth (mean)", [_m(summaries[t]["depth"]) for t in teams]))
        rows.append(("Hull area (mean)", [_m2(summaries[t]["hull"]) for t in teams]))
        rows.append(
            (
                f"Hull under {result.spec.small_hull:.0f} m²",
                ["–" if math.isnan(summaries[t]["small"]) else _pct(summaries[t]["small"])
                 for t in teams],
            )
        )  # fmt: skip
        rows.append(("Spread (mean)", [_m(summaries[t]["spread"]) for t in teams]))
        rows.append(
            (
                "Centroid (along, across)",
                [
                    f"{summaries[t]['centroid_x']:+.1f}, {summaries[t]['centroid_y']:+.1f} m"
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
        self.table.resizeRowsToContents()
        self.table.setFixedHeight(
            self.table.horizontalHeader().sizeHint().height()
            + self.table.verticalHeader().length()
            + 2 * self.table.frameWidth()
            + 2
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


class ShapeWorker(QObject):
    """Computes team shapes on its own thread from what Studio holds; emits ``done``
    with the request's number, the analysis, and ``(ShapeResult, what)`` or a message."""

    done = Signal(int, object, object)
    _requested = Signal(int, object, object, object, object, object, object)

    def __init__(self) -> None:
        super().__init__()
        self._thread = QThread()
        self._thread.setObjectName("openpitch-shape")
        self.moveToThread(self._thread)
        self._requested.connect(self._compute)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._thread.quit()
        self._thread.wait()

    def compute(self, token, path, kwargs, smoothed, teams, frame_times, dims) -> None:
        self._requested.emit(token, path, kwargs, smoothed, teams, frame_times, dims)

    @Slot(int, object, object, object, object, object, object)
    def _compute(self, token, path, kwargs, smoothed, teams, frame_times, dims) -> None:
        from openpitch.core.pitch.shape import ranges_for_analysis, shape_of_tracks, tracks_by_class

        try:
            ranges, what = ranges_for_analysis(path, **kwargs)
            tracks = tracks_by_class(smoothed, teams, frame_times)
            self.done.emit(token, path, (shape_of_tracks(tracks, dims, ranges), what))
        except Exception as exc:  # anything: show it, keep running
            self.done.emit(token, path, str(exc))


class ShapeTools:
    """The team shape panel of the main window (a mixin of
    ``openpitch.studio.window.MainWindow``, which provides ``video``, ``annotations``,
    ``overlay_path``, ``team_model``, ``calibration``, ``pending_in``, ``current``,
    ``teams``, ``pitch_dims``, ``_tracked_path``, ``_class_name``, ``_action``,
    ``waits``, ``smoother``, ``_smoothed`` and ``_want_smoothing``)."""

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
        self.shape_panel.seekRequested.connect(self._shape_seek)
        #: The analysis the result on show is of, the last request (choice, keyword
        #: arguments) and its number (later answers win).
        self._shape_of = None
        self._shape_request: tuple | None = None
        self._shape_token = 0
        self.shape_worker = ShapeWorker()
        self.shape_worker.done.connect(self._shape_done)
        self.shape_worker.start()
        self.smoother.progress.connect(self._shape_smoothing)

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
            self._want_smoothing()  # ahead of Compute
        self._update_enabled()

    def _shape_reason(self) -> str | None:
        """Why the team shape cannot be computed now, or None."""
        if self.video is None:
            return "Open a video first."
        if self.waits.waiting("analysis"):
            return "Waits for the analysis to load."
        if self._tracked_path() is None:
            return "Needs a tracked analysis on screen: Track players first."
        if self.calibration is None or not self.calibration.ready:
            return "Needs a pitch calibration: Analysis > Calibrate pitch."
        if self.waits.waiting("teams"):
            return "Waits for the tracks to be sorted into teams."
        if self.teams is None:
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
            self._shape_request = None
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

    def _shape_seek(self, seconds: float) -> None:
        """Go to ``seconds`` (pts times the time base), from the shape's timeline."""
        if self.video is None:
            return
        pts = round(seconds / float(self.video.index.time_base))
        self.seek(min(self._frame_of(pts), len(self.video.index) - 1))

    def _shape_cursor(self, frame: int) -> None:
        """Mark the frame on screen on the shape's timeline."""
        if self.video is None or self._shape_of is None or not self.shape_dock.isVisible():
            return
        t = float(self._pts(frame) * self.video.index.time_base)
        self.shape_panel.timeline.set_cursor(t)

    def compute_shape(self, choice: RangeChoice) -> bool:
        """Compute the team shape over ``choice`` from what Studio holds: the smoothed
        positions of the pitch view and the team assignment, on a thread (a second or
        two for a half). Until the positions are smoothed (about a minute after an
        analysis loads), it waits for them. True when it was started or will be."""
        if self._shape_reason() is not None or self._tracked_path() is None:
            return False
        kwargs = dict(choice.kwargs)
        if kwargs.pop(SELECTION, False):
            if self.pending_in is None:
                return False
            a, b = sorted((self.pending_in, self.current))
            tb = self.video.index.time_base
            kwargs["start"], kwargs["end"] = (float(self._pts(f) * tb) for f in (a, b))
            if kwargs["end"] <= kwargs["start"]:
                self.shape_panel.show_message("Move the playhead away from the In mark.")
                return False
        self._shape_request = (choice, kwargs)
        self._run_shape()
        return True

    def _run_shape(self, quiet: bool = False) -> None:
        """Start the last request on the worker, or wait for the smoothing."""
        if self._shape_request is None or self.video is None:
            return
        choice, kwargs = self._shape_request
        path = self._tracked_path()
        if path is None or self.teams is None:
            return
        if self._smoothed is None:
            self._want_smoothing()
            self.shape_panel.show_message(
                f"Waits for the positions to be smoothed ({choice.label})…"
            )
            return
        if not quiet:
            self.shape_panel.show_message(f"Computing the team shape ({choice.label})…")
        index = self.video.index
        frame_times = np.asarray(index.pts, np.float64) * float(index.time_base)
        self._shape_token += 1
        self.shape_worker.compute(
            self._shape_token, path, kwargs, self._smoothed[1], self.teams, frame_times,
            self.pitch_dims,
        )  # fmt: skip

    def _shape_smoothing(self, fraction: float) -> None:
        """The smoothing's progress, while a shape waits for it."""
        if self._shape_request is not None and self._smoothed is None:
            choice = self._shape_request[0]
            self.shape_panel.show_message(
                f"Waits for the positions to be smoothed ({choice.label})… {fraction:.0%}"
            )

    def _shape_teams_changed(self) -> None:
        """New marks: compute the shown range again (quietly, it takes a moment)."""
        if self._shape_of is not None and self._shape_request is not None:
            self._run_shape(quiet=True)

    def _shape_done(self, token: int, path, outcome) -> None:
        if token != self._shape_token or self._tracked_path() != path:
            return  # a newer request, or another analysis meanwhile
        if isinstance(outcome, str):
            self.shape_panel.show_message(outcome)
            return
        result, what = outcome
        names = {k: self._class_name(k) for k in HEAT_CLASSES}
        colors = {k: self._class_color(k) for k in HEAT_CLASSES}
        self._shape_of = path
        self.shape_panel.show_result(result, what, names, colors)
        self._shape_cursor(self.shown if self.shown is not None else self.current)
