# SPDX-License-Identifier: GPL-3.0-or-later
"""Pitch calibration and the top-down pitch view in Studio (docs/decisions/0019,
docs/design/calibration.md).

``PitchDiagram`` draws the pitch from above, seen from the camera's side: the near
touchline at the bottom, the left end on the left. It shows landmarks to pick (while
calibrating) or players and the ball (the pitch view). ``CalibrationPanel`` holds the
pitch's size, the diagram to pick the next landmark, the points with their residuals and
the fitted camera. ``PitchViewPanel`` shows the positions at the playhead.

No fitting happens here: the window calls ``openpitch.core.pitch``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from openpitch.core.pitch.model import LANDMARK_NAMES, PitchDims, landmarks, lines
from openpitch.studio.smoothing import BackgroundSmoother

GRASS = "#2e6b34"
LINE = "#f2f2f2"
#: Team colors of the pitch view (team ids 0, 1; others and unknown in grey).
TEAM_COLORS = ["#ff5050", "#4aa8ff"]
BALL_COLOR = "#ffd400"


@dataclass(frozen=True)
class Marker:
    """A position drawn on the diagram."""

    x: float
    y: float
    color: str
    label: str = ""
    #: Drawn faint (outside the pitch, or approximate).
    faint: bool = False
    ball: bool = False


class PitchDiagram(QWidget):
    """The pitch from above. ``picking``: landmarks are dots, a click picks one
    (``landmarkPicked``); ``done`` landmarks are filled, ``selected`` is ringed."""

    landmarkPicked = Signal(str)
    #: Meters of grass drawn around the lines.
    MARGIN = 4.0
    PICK_DISTANCE = 10.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.dims = PitchDims()
        self.picking = False
        self.selected: str | None = None
        self.done: set[str] = set()
        #: Residual (m) per landmark, drawn as a ring of that radius when large.
        self.markers: list[Marker] = []
        #: Where the camera is (pitch meters), if calibrated.
        self.camera: tuple[float, float] | None = None
        self.setMinimumSize(220, 150)
        self.setMouseTracking(True)
        self._hover: str | None = None

    def set_dims(self, dims: PitchDims) -> None:
        self.dims = dims
        self.update()

    # -- pitch meters <-> widget ---------------------------------------------------------

    def _scale(self) -> tuple[float, float, float]:
        """Pixels per meter, and the widget position of the centre spot."""
        hl, hw = self.dims.half
        m = self.MARGIN
        w, h = max(1, self.width()), max(1, self.height())
        scale = min(w / (2 * (hl + m)), h / (2 * (hw + m)))
        return scale, w / 2, h / 2

    def to_widget(self, x: float, y: float) -> QPointF:
        scale, cx, cy = self._scale()
        return QPointF(cx + x * scale, cy - y * scale)

    def to_pitch(self, pos: QPointF) -> tuple[float, float]:
        scale, cx, cy = self._scale()
        return (pos.x() - cx) / scale, (cy - pos.y()) / scale

    def landmark_at(self, pos: QPointF) -> str | None:
        best = None
        for name, (x, y) in landmarks(self.dims).items():
            d = (self.to_widget(x, y) - pos).manhattanLength()
            if d <= self.PICK_DISTANCE and (best is None or d < best[0]):
                best = (d, name)
        return None if best is None else best[1]

    # -- events ---------------------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self.picking and event.button() == Qt.MouseButton.LeftButton:
            name = self.landmark_at(event.position())
            if name is not None:
                self.selected = name
                self.update()
                self.landmarkPicked.emit(name)
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.picking:
            hover = self.landmark_at(event.position())
            if hover != self._hover:
                self._hover = hover
                self.setToolTip(hover or "")
                self.update()
        super().mouseMoveEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(GRASS))
        p.setPen(QPen(QColor(LINE), 1.5))
        for line in lines(self.dims):
            p.drawPolyline(QPolygonF([self.to_widget(x, y) for x, y in line]))
        if self.camera is not None:
            c = self.to_widget(*self.camera)
            c.setY(min(c.y(), self.height() - 6.0))  # behind the near line: at the edge
            p.setPen(QPen(QColor("black"), 1.0))
            p.setBrush(QColor("white"))
            p.drawPolygon(QPolygonF([c + QPointF(-6, 5), c + QPointF(6, 5), c + QPointF(0, -5)]))
        if self.picking:
            self._paint_landmarks(p)
        for m in self.markers:
            self._paint_marker(p, m)
        p.end()

    def _paint_landmarks(self, p: QPainter) -> None:
        for name, (x, y) in landmarks(self.dims).items():
            c = self.to_widget(x, y)
            done = name in self.done
            p.setPen(QPen(QColor("black"), 1.0))
            p.setBrush(QColor("#00e5ff") if done else QColor(255, 255, 255, 90))
            r = 4.5 if name in (self.selected, self._hover) else 3.0
            p.drawEllipse(c, r, r)
            if name == self.selected:
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor("#ffd400"), 2.0))
                p.drawEllipse(c, 8.0, 8.0)
        p.setBrush(Qt.BrushStyle.NoBrush)

    def _paint_marker(self, p: QPainter, m: Marker) -> None:
        c = self.to_widget(m.x, m.y)
        color = QColor(m.color)
        color.setAlphaF(0.35 if m.faint else 1.0)
        p.setPen(QPen(QColor(0, 0, 0, 160 if not m.faint else 60), 1.0))
        p.setBrush(color)
        r = 3.5 if m.ball else 5.0
        p.drawEllipse(c, r, r)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if m.label:
            p.setPen(QColor("white"))
            p.drawText(c + QPointF(6, -4), m.label)


def short_name(name: str) -> str:
    """A landmark name for small spaces: ``left_box_near`` -> ``L box near``."""
    parts = name.split("_")
    if parts[0] in ("left", "right"):
        parts[0] = parts[0][0].upper()
    return " ".join(parts)


class CalibrationPanel(QWidget):
    """The pitch's size, the landmark to place next, the points with their residuals."""

    dimsChanged = Signal(object)
    deletePoint = Signal(str)
    finished = Signal()
    measureOnMap = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        library = QHBoxLayout()
        self.library = QComboBox()
        self.library.setToolTip("A pitch of the pitch library (openpitch pitch library)")
        self.library.activated.connect(self._library_picked)
        library.addWidget(self.library, 1)
        measure = QPushButton("Measure on a map…")
        measure.clicked.connect(self.measureOnMap)
        library.addWidget(measure)
        form.addRow("Library", library)
        self._spins: dict[str, QDoubleSpinBox] = {}

        def spin(field: str, lo: float, hi: float) -> QDoubleSpinBox:
            box = QDoubleSpinBox()
            box.setRange(lo, hi)
            box.setDecimals(2)
            box.setSuffix(" m")
            box.setKeyboardTracking(False)
            box.valueChanged.connect(self._spun)
            self._spins[field] = box
            return box

        size = QHBoxLayout()
        size.addWidget(spin("length", 20, 130))
        size.addWidget(QLabel("x"))
        size.addWidget(spin("width", 15, 100))
        form.addRow("Pitch", size)
        box = QHBoxLayout()
        box.addWidget(spin("penalty_depth", 2, 30))
        box.addWidget(QLabel("x"))
        box.addWidget(spin("penalty_width", 5, 60))
        form.addRow("Penalty area", box)
        six = QHBoxLayout()
        six.addWidget(spin("goal_area_depth", 1, 15))
        six.addWidget(QLabel("x"))
        six.addWidget(spin("goal_area_width", 3, 30))
        form.addRow("Goal area", six)
        other = QHBoxLayout()
        other.addWidget(spin("penalty_spot", 2, 20))
        other.addWidget(spin("circle_radius", 1, 15))
        form.addRow("Spot, circle", other)
        layout.addLayout(form)
        self.dims_error = QLabel()
        self.dims_error.setStyleSheet("color: #ff6060")
        layout.addWidget(self.dims_error)

        layout.addWidget(QLabel("Pick a landmark, then click it in the video:"))
        self.diagram = PitchDiagram()
        self.diagram.picking = True
        layout.addWidget(self.diagram, 1)
        self.next_label = QLabel()
        layout.addWidget(self.next_label)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Landmark", "m", "px"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table, 1)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        buttons = QHBoxLayout()
        self.delete_button = QPushButton("Delete point")
        self.delete_button.clicked.connect(self._delete)
        self.done_button = QPushButton("Done")
        self.done_button.clicked.connect(self.finished)
        buttons.addWidget(self.delete_button)
        buttons.addStretch(1)
        buttons.addWidget(self.done_button)
        layout.addLayout(buttons)
        self._keys: list[str] = []
        self._setting = False
        self.diagram.landmarkPicked.connect(self._picked)

    # -- the pitch's size ------------------------------------------------------------------

    def fill_library(self, select: str | None = None) -> None:
        """Fill the library list (``openpitch.core.pitch.library``)."""
        from openpitch.core.pitch.library import LibraryError, load_library

        try:
            self._library = load_library()
        except LibraryError as e:
            self._library = {}
            self.library.setToolTip(str(e))
        self.library.clear()
        self.library.addItem("(choose a pitch)" if self._library else "(no pitches yet)")
        for name, entry in self._library.items():
            self.library.addItem(f"{name}: {entry.dims.length:g} x {entry.dims.width:g} m", name)
        if select is not None:
            index = self.library.findData(select)
            if index >= 0:
                self.library.setCurrentIndex(index)

    def _library_picked(self, index: int) -> None:
        name = self.library.itemData(index)
        entry = getattr(self, "_library", {}).get(name) if name else None
        if entry is not None:
            self.use_dims(entry.dims)

    def use_dims(self, dims: PitchDims) -> None:
        """Set the size as if typed in: the calibration is refitted."""
        self.set_dims(dims)
        self.dimsChanged.emit(dims)

    def set_dims(self, dims: PitchDims) -> None:
        self._setting = True
        for field, box in self._spins.items():
            box.setValue(getattr(dims, field))
        self._setting = False
        self.dims_error.clear()
        self.diagram.set_dims(dims)

    def dims(self) -> PitchDims | None:
        data = self.diagram.dims.model_dump()
        data.update({f: box.value() for f, box in self._spins.items()})
        try:
            return PitchDims.model_validate(data)
        except ValueError as e:
            message = str(e).splitlines()[-1] if str(e) else "invalid sizes"
            self.dims_error.setText(message.split(", input_value")[0])
            return None

    def _spun(self) -> None:
        if self._setting:
            return
        dims = self.dims()
        if dims is not None:
            self.dims_error.clear()
            self.diagram.set_dims(dims)
            self.dimsChanged.emit(dims)

    # -- landmarks and points ----------------------------------------------------------------

    @property
    def selected(self) -> str | None:
        return self.diagram.selected

    def select(self, name: str | None) -> None:
        self.diagram.selected = name
        self.diagram.update()
        self.next_label.setText(
            f"Next: <b>{name.replace('_', ' ')}</b>" if name else "Pick a landmark on the diagram"
        )

    def _picked(self, name: str) -> None:
        self.select(name)

    def next_landmark(self, after: str | None) -> str | None:
        """The next landmark without a point, in the order of the list after ``after``."""
        names = LANDMARK_NAMES
        start = names.index(after) + 1 if after in names else 0
        for name in names[start:] + names[:start]:
            if name not in self.diagram.done:
                return name
        return None

    def show_calibration(self, calibration, camera_text: str) -> None:
        """The points of ``calibration`` (or None) with their residuals."""
        points = calibration.points if calibration is not None else []
        residuals = {}
        if calibration is not None and calibration.fit is not None:
            residuals = {r.key: r for r in calibration.fit.residuals}
        self._keys = [p.key for p in points]
        self.table.setRowCount(len(points))
        for row, point in enumerate(points):
            r = residuals.get(point.key)
            ground = "" if r is None or r.ground_m is None else f"{r.ground_m:.2f}"
            pixel = "" if r is None or r.image_px is None else f"{r.image_px:.1f}"
            name = short_name(point.name) if point.name else f"@{point.key}"
            for col, text in enumerate((name, ground, pixel)):
                item = QTableWidgetItem(text)
                if col:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight)
                self.table.setItem(row, col, item)
        self.table.resizeColumnsToContents()
        self.diagram.done = {p.name for p in points if p.name}
        if calibration is not None and calibration.pose is not None:
            x, y, _ = calibration.pose.position
            self.diagram.camera = (x, y)
        else:
            self.diagram.camera = None
        self.diagram.update()
        self.summary.setText(camera_text)
        self.delete_button.setEnabled(bool(points))

    def selected_point(self) -> str | None:
        rows = self.table.selectionModel().selectedRows()
        if not rows or rows[0].row() >= len(self._keys):
            return None
        return self._keys[rows[0].row()]

    def _delete(self) -> None:
        key = self.selected_point()
        if key is None and self._keys:
            key = self._keys[-1]
        if key is not None:
            self.deletePoint.emit(key)


class PitchViewPanel(QWidget):
    """Players and the ball on the pitch at the playhead."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        self.diagram = PitchDiagram()
        layout.addWidget(self.diagram, 1)
        self.caption = QLabel()
        layout.addWidget(self.caption)

    def show_positions(
        self, dims: PitchDims | None, positions, caption: str = "", colors=None
    ) -> None:
        """Draw ``positions`` (``openpitch.core.pitch.project.Position``), in ``colors``
        (per position, None: by team id or class) when given."""
        if dims is not None and dims != self.diagram.dims:
            self.diagram.set_dims(dims)
        markers = []
        colors = colors if colors is not None else [None] * len(positions)
        for p, given in zip(positions, colors, strict=True):
            if not p.valid:
                continue
            if given is not None:
                color = given
            elif p.cls == "ball":
                color = BALL_COLOR
            elif p.team is not None and 0 <= p.team < len(TEAM_COLORS):
                color = TEAM_COLORS[p.team]
            elif p.cls == "referee":
                color = "#202020"
            else:
                color = "#d0d0d0"
            label = "" if p.track_id is None or p.cls == "ball" else str(p.track_id)
            markers.append(
                Marker(
                    p.x, p.y, color, label, faint=p.outside or p.interpolated, ball=p.cls == "ball"
                )
            )
        # The ball on top.
        markers.sort(key=lambda m: m.ball)
        self.diagram.markers = markers
        self.diagram.update()
        self.caption.setText(caption)

    def rect_of_pitch(self) -> QRectF:
        hl, hw = self.diagram.dims.half
        a, b = self.diagram.to_widget(-hl, hw), self.diagram.to_widget(hl, -hw)
        return QRectF(a, b)


def _smoothed_at(position, smoothed, t: float):
    """``position`` moved to where its track was smoothed to at ``t``, if it was."""
    from dataclasses import replace

    if position.track_id is None:
        return position
    xy = smoothed.at(position.track_id, t)
    if xy is None:
        return position
    return replace(position, x=xy[0], y=xy[1])


class PitchTools:
    """Pitch calibration and the pitch view of the main window (a mixin of
    ``openpitch.studio.window.MainWindow``, which provides ``view``, ``video``,
    ``annotations``, ``overlay``, ``motion``, ``_warp`` and the status bar)."""

    def _init_pitch_tools(self) -> None:
        from PySide6.QtWidgets import QDockWidget

        #: The open video's pitch and calibration (from its view in the annotations).
        self.pitch_dims: PitchDims = PitchDims()
        self.calibration = None
        self._lens = None
        #: The pitch lines in pixels of the reference picture, for the fitted camera.
        self._pitch_lines: list = []
        self._projector = None
        #: Smoothed positions for the pitch view (docs/decisions/0023), and what they
        #: were made from; None until done.
        self.smoother = BackgroundSmoother(self)
        self.smoother.progress.connect(self._smooth_progress)
        self.smoother.ready.connect(self._smooth_ready)
        self.smoother.failed.connect(self._smooth_failed)
        self._smoothed = None
        self.calibrate_panel = CalibrationPanel()
        self.calibrate_dock = QDockWidget("Calibrate pitch", self)
        self.calibrate_dock.setObjectName("calibrate_pitch")
        self.calibrate_dock.setWidget(self.calibrate_panel)
        self.calibrate_dock.hide()
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.calibrate_dock)
        self.calibrate_dock.visibilityChanged.connect(self._calibrate_dock_shown)
        self.calibrate_panel.dimsChanged.connect(self._calib_dims_changed)
        self.calibrate_panel.deletePoint.connect(self._calib_delete)
        self.calibrate_panel.finished.connect(self.stop_calibration)
        self.calibrate_panel.measureOnMap.connect(self.measure_pitch_on_map)
        self.calibrate_panel.fill_library()
        self.pitch_panel = PitchViewPanel()
        self.pitch_dock = QDockWidget("Pitch", self)
        self.pitch_dock.setObjectName("pitch_view")
        self.pitch_dock.setWidget(self.pitch_panel)
        self.pitch_dock.hide()
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.pitch_dock)
        self.pitch_dock.visibilityChanged.connect(self._pitch_dock_shown)
        self.view.calibClicked.connect(self._calib_clicked)
        self.view.calibDragged.connect(self._calib_dragged)

    def _make_pitch_actions(self, analysis, view) -> None:
        self.calibrate_action = self._action(
            analysis, "&Calibrate pitch", None, self.toggle_calibration
        )
        self.calibrate_action.setCheckable(True)
        self.calibrate_action.setToolTip(
            "Pick landmarks on a pitch diagram and click them in the video: the camera is"
            " fitted to them, and players and the ball get positions on the pitch"
        )
        self.measure_map_action = self._action(
            analysis, "Measure pitch on a &map…", None, self.measure_pitch_on_map
        )
        self.measure_map_action.setToolTip(
            "Measure the pitch's size on a satellite map picture with a scale bar, and keep"
            " it in the pitch library"
        )
        self.pitch_view_action = self._action(
            view, "&Pitch view", "Shift+P", self.toggle_pitch_view
        )
        self.pitch_view_action.setCheckable(True)
        self.pitch_view_action.setToolTip(
            "Players and the ball on the pitch at the playhead (needs a pitch calibration)"
        )

    def _update_pitch_actions(self, has_video: bool, blocked: bool) -> None:
        """``blocked``: the pitch area is being drawn or edited, or the ball labeled."""
        from openpitch.studio.feedback import first_reason, set_available

        set_available(
            self.calibrate_action,
            first_reason(
                (not has_video, "Open a video first."),
                (
                    self.annotations is None,
                    "Nothing can be saved for this video (the warning when it opened says why).",
                ),
                (
                    blocked and not self.calibrating,
                    "Finish the pitch area or the ball labeling first.",
                ),
            ),
        )
        self.calibrate_action.setChecked(self.calibrating)
        set_available(self.pitch_view_action, first_reason((not has_video, "Open a video first.")))
        self.pitch_view_action.setChecked(self.pitch_dock.isVisible())

    @property
    def calibrating(self) -> bool:
        return self.view.calibrating

    # -- the video's calibration ---------------------------------------------------------

    def _load_pitch(self, saved_view) -> None:
        """Take the pitch and calibration of a newly opened video (None: none saved)."""
        if self.calibrating:
            self.stop_calibration()
        self._lens = None
        self.pitch_dims = (saved_view.pitch if saved_view is not None else None) or PitchDims()
        self.calibration = saved_view.calibration if saved_view is not None else None
        self._calibration_changed()

    def _calibration_changed(self) -> None:
        from openpitch.core.pitch.project import Projector, project_lines

        calibration = self.calibration
        if calibration is not None and calibration.ready:
            self._projector = Projector(calibration, self.pitch_dims)
            self._pitch_lines = project_lines(self._projector.camera, self.pitch_dims)
        else:
            self._projector = None
            self._pitch_lines = []
        self.calibrate_panel.set_dims(self.pitch_dims)
        self.calibrate_panel.show_calibration(calibration, self._camera_text())
        self.pitch_panel.diagram.set_dims(self.pitch_dims)
        self.pitch_panel.diagram.camera = self.calibrate_panel.diagram.camera
        self._want_smoothing()

    # -- smoothed positions for the pitch view -------------------------------------------

    def _smoothing_key(self):
        """What smoothed positions depend on, or None when there can be none."""
        path = self._tracked_path() if hasattr(self, "team_loader") else None
        calibration = self.calibration
        if path is None or calibration is None or not calibration.ready:
            return None
        motion = str(self.motion_path) if getattr(self, "motion_path", None) else None
        return (str(path), calibration.model_dump_json(), self.pitch_dims, motion)

    def _want_smoothing(self) -> None:
        """Smooth the analysis on screen in the background while the pitch view or the
        team shape is shown, unless that is done or running; drop a result that no
        longer holds."""
        if not hasattr(self, "pitch_dock"):
            return
        key = self._smoothing_key()
        if self._smoothed is not None and self._smoothed[0] != key:
            self._smoothed = None
        if key is None:
            self.smoother.cancel()
            self.waits.end("smooth")
            return
        shape = getattr(self, "shape_dock", None)
        wanted = self.pitch_dock.isVisible() or (shape is not None and shape.isVisible())
        if self._smoothed is not None or not wanted:
            return
        path, _, _, motion = key
        if self.smoother.request(key, path, self.calibration, self.pitch_dims, motion):
            self.waits.begin("smooth", "Smoothing the positions…")

    def _smooth_progress(self, fraction: float) -> None:
        self.waits.begin("smooth", f"Smoothing the positions… {fraction:.0%}")

    def _smooth_ready(self, smoothed) -> None:
        self.waits.end("smooth")
        self._smoothed = (self.smoother.key, smoothed)
        if self.video is not None:
            self._update_overlay()
            if getattr(self, "_shape_request", None) is not None:
                self._run_shape()

    def _smooth_failed(self, message: str) -> None:
        self.waits.end("smooth")
        self.statusBar().showMessage(f"Could not smooth the positions: {message}")

    def _cancel_smoothing(self) -> None:
        self.smoother.cancel()
        self._smoothed = None
        self.waits.end("smooth")

    def _camera_text(self) -> str:
        calibration = self.calibration
        if calibration is None or not calibration.points:
            return "No points yet."
        lens = calibration.lens
        need = 5 if getattr(lens, "source", "") == "fitted" else 4
        if calibration.pose is None:
            return f"{len(calibration.points)} points: {need} are needed to fit the camera."
        x, y, z = calibration.pose.position
        yaw, pitch, roll = calibration.pose.angles()
        fit = calibration.fit
        text = (
            f"Camera {z:.1f} m high at x {x:.1f}, y {y:.1f} m; looking {yaw:.0f}° across,"
            f" {pitch:.0f}° up, roll {roll:.1f}°."
        )
        if fit is not None:
            m = "-" if fit.rms_m is None else f"{fit.rms_m:.2f} m"
            px = "-" if fit.rms_px is None else f"{fit.rms_px:.1f} px"
            text += f" Error: {m}, {px} RMS."
            if fit.redundancy < 2:
                text += " Add points to check the fit."
        if getattr(lens, "source", "") == "fitted":
            text += f" Lens fitted: {lens.hfov:.0f}° wide."
        return text

    def _video_lens(self):
        """The lens model of the open video (found once per video)."""
        if self._lens is None and self.video is not None:
            from openpitch.core.pitch.lens import lens_for_video

            info = self.video.info
            self._lens = lens_for_video(self.video.path, info.width, info.height)
        return self._lens

    def _fit_points(self, points):
        """A calibration of ``points`` (unsaved), and why it has no pose (or None)."""
        from openpitch.core.pitch.calibration import CalibrationError, PitchCalibration, calibrate

        old = self.calibration
        # Keep the lens the points were clicked with; an unknown one is fitted afresh.
        if old is not None and old.points and getattr(old.lens, "source", "") != "fitted":
            lens = old.lens
        else:
            lens = self._video_lens()
        try:
            return calibrate(points, lens, self.pitch_dims), None
        except CalibrationError as e:
            return PitchCalibration(points=points, lens=lens), str(e)

    def _save_calibration(self, points) -> None:
        """Fit ``points`` and save them with the pitch, even when they cannot be fitted
        (on one line): the calibration then has no pose until more points come."""
        if self.annotations is None:
            return
        calibration, message = self._fit_points(points)
        try:
            self.annotations.update_view(pitch=self.pitch_dims, calibration=calibration)
        except OSError as exc:
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(self, "Could not save the calibration", str(exc))
            return
        self.calibration = calibration
        self._calibration_changed()
        self._update_overlay()
        if message:
            self.statusBar().showMessage(message)

    # -- calibrating ------------------------------------------------------------------------

    def measure_pitch_on_map(self) -> None:
        from PySide6.QtWidgets import QMessageBox

        from openpitch.studio.pitchmap import MapMeasureDialog

        dialog = MapMeasureDialog(self)
        dialog.exec()
        entry = dialog.saved
        if entry is None:
            return
        self.calibrate_panel.fill_library(select=entry.name)
        if self.video is None or self.annotations is None:
            return
        answer = QMessageBox.question(
            self,
            "Pitch library",
            f"Saved {entry.name!r} ({entry.dims.length:g} x {entry.dims.width:g} m)."
            " Use it for this video?",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.calibrate_panel.use_dims(entry.dims)

    def toggle_calibration(self) -> None:
        if self.calibrating:
            self.stop_calibration()
        else:
            self.start_calibration()

    def start_calibration(self) -> None:
        if self.video is None or self.annotations is None:
            return
        # Clicks go to the video's own pixels, not a virtual camera's.
        if self.virtual_on:
            self._leave_virtual()
        if self.drawing_area:
            self.cancel_area()
        if self.view.editing_area:
            self._stop_editing_area()
        self._stop_labeling()
        self.view.calibrating = True
        self.view.setCursor(Qt.CursorShape.CrossCursor)
        # The clip list takes room the picture needs for clicking: back on stop.
        self._clip_list_before_calibrating = self.clip_list.isVisible()
        self.show_clip_list(False)
        self._calibration_changed()
        panel = self.calibrate_panel
        if panel.selected is None:
            panel.select(panel.next_landmark(None))
        self.calibrate_dock.show()
        self._update_overlay()
        self._update_enabled()
        self.statusBar().showMessage(
            "Calibrate the pitch: pick a landmark on the diagram, click it in the video"
            " (zoom in to be precise); the pitch lines show how well the camera fits"
        )

    def stop_calibration(self) -> None:
        if not self.view.calibrating:
            return
        self.view.calibrating = False
        self.view.unsetCursor()
        self.calibrate_dock.hide()
        if getattr(self, "_clip_list_before_calibrating", False):
            self.show_clip_list(True)
        self._update_overlay()
        self._update_enabled()

    def _calibrate_dock_shown(self, visible: bool) -> None:
        if not visible and self.view.calibrating:
            self.stop_calibration()

    def _calib_clicked(self, x: float, y: float) -> None:
        from openpitch.core.pitch.calibration import CalibrationPoint, merge_points
        from openpitch.core.pitch.project import to_reference

        panel = self.calibrate_panel
        name = panel.selected
        if name is None or self.video is None:
            self.statusBar().showMessage("Pick a landmark on the diagram first")
            return
        frame = self.shown if self.shown is not None else self.current
        ((rx, ry),) = to_reference(self.motion, frame, [(x, y)])
        point = CalibrationPoint(
            name=name,
            image=(round(float(rx), 2), round(float(ry), 2)),
            pts=self.video.index.pts_of(frame),
        )
        old = self.calibration.points if self.calibration is not None else []
        self._save_calibration(merge_points(old, [point]))
        panel.select(panel.next_landmark(name))

    #: While a point is dragged, the camera is refitted at most this often (seconds).
    DRAG_REFIT = 0.1

    def _calib_dragged(self, index: int, x: float, y: float, final: bool) -> None:
        """A calibration point dragged to (x, y) of the frame on screen: refit as it moves
        (shown, not saved), save where it ends."""
        import time

        from openpitch.core.pitch.project import to_reference

        calibration = self.calibration
        if calibration is None or not 0 <= index < len(calibration.points) or self.video is None:
            return
        now = time.monotonic()
        if not final and now - getattr(self, "_last_drag_fit", 0.0) < self.DRAG_REFIT:
            return
        self._last_drag_fit = now
        frame = self.shown if self.shown is not None else self.current
        ((rx, ry),) = to_reference(self.motion, frame, [(x, y)])
        points = list(calibration.points)
        points[index] = points[index].model_copy(
            update={
                "image": (round(float(rx), 2), round(float(ry), 2)),
                "pts": self.video.index.pts_of(frame),
            }
        )
        if final:
            self._last_drag_fit = 0.0
            self._save_calibration(points)
            return
        preview, _ = self._fit_points(points)
        self.calibration = preview
        self._calibration_changed()
        self._update_overlay()

    def _calib_dims_changed(self, dims: PitchDims) -> None:
        self.pitch_dims = dims
        points = self.calibration.points if self.calibration is not None else []
        if points:
            self._save_calibration(points)
        elif self.annotations is not None:
            self.annotations.update_view(pitch=dims)
            self._calibration_changed()

    def _calib_delete(self, key: str) -> None:
        if self.calibration is None:
            return
        self._save_calibration([p for p in self.calibration.points if p.key != key])

    def _calibration_marks(self, warp_back):
        """Per clicked point: where it is in the frame on screen, a label, and where its
        landmark projects with the fitted camera (None: not fitted or not seen)."""
        from openpitch.core.motion import apply

        calibration = self.calibration
        if calibration is None or not calibration.points:
            return []
        clicked = np.array([p.image for p in calibration.points], np.float64)
        projected, seen = None, None
        if self._projector is not None:
            world = np.array([p.position(self.pitch_dims) for p in calibration.points])
            projected, seen = self._projector.camera.to_image(world)
        if warp_back is not None:
            clicked = apply(warp_back, clicked)
            if projected is not None:
                projected = apply(warp_back, np.nan_to_num(projected))
        marks = []
        for i, p in enumerate(calibration.points):
            target = None
            if projected is not None and seen is not None and seen[i]:
                target = (float(projected[i, 0]), float(projected[i, 1]))
            label = short_name(p.name) if p.name else f"@{p.key}"
            marks.append((float(clicked[i, 0]), float(clicked[i, 1]), label, target))
        return marks

    # -- per frame ----------------------------------------------------------------------------

    def _update_pitch(self, frame: int, warp) -> None:
        """The pitch lines and points over the video, and the pitch view, for ``frame``
        (``warp``: its picture to the reference, None if unmoved)."""
        from openpitch.core.motion import apply

        warp_back = np.linalg.inv(warp) if warp is not None else None
        show = self.calibrating and not self.virtual_on
        lines_px = []
        if show:
            for line in self._pitch_lines:
                points = apply(warp_back, line) if warp_back is not None else line
                lines_px.append([(float(x), float(y)) for x, y in points])
        self.view.pitch_lines = lines_px
        self.view.calib_marks = self._calibration_marks(warp_back) if show else []
        self.view.update()
        if self.pitch_dock.isVisible():
            self._update_pitch_view(frame, warp)

    def _update_pitch_view(self, frame: int, warp) -> None:
        if self._projector is None:
            self.pitch_panel.show_positions(
                self.pitch_dims, [], "No pitch calibration: Analysis > Calibrate pitch"
            )
            return
        if self.overlay is None:
            self.pitch_panel.show_positions(self.pitch_dims, [], "No analysis loaded")
            return
        detections = self._ball_shown(self.overlay.at(frame))
        pts = self.video.index.pts_of(frame) if self.video is not None else 0
        positions = self._projector.detections(detections, frame, pts, warp)
        smoothed = self._smoothed[1] if self._smoothed is not None else None
        if smoothed is not None and self.video is not None:
            t = float(pts * self.video.index.time_base)
            positions = [_smoothed_at(p, smoothed, t) for p in positions]
        positions, colors = self.team_positions(positions, frame)
        people = sum(1 for p in positions if p.cls != "ball" and p.valid and not p.outside)
        ball = any(p.cls == "ball" and p.valid for p in positions)
        caption = f"{people} on the pitch" + (", ball (approximate)" if ball else "")
        if smoothed is None and self.smoother.running:
            caption += "; raw positions until smoothed"
        self.pitch_panel.show_positions(self.pitch_dims, positions, caption, colors)

    def toggle_pitch_view(self) -> None:
        self.pitch_dock.setVisible(not self.pitch_dock.isVisible())
        if self.video is not None:
            self._update_overlay()
        self._update_enabled()

    def _pitch_dock_shown(self, visible: bool) -> None:
        if hasattr(self, "pitch_view_action"):
            self.pitch_view_action.setChecked(visible)
        if visible and self.video is not None:
            self._want_smoothing()
            self._update_overlay()
