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
    QCheckBox,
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

FIELD_ABOUT = (
    "For a small-sided game on a field marked with cones: calibrate the camera on the"
    " full-size pitch first (its size from the map, the landmarks of the half you see),"
    " then tick this and click the field's cones. Positions, the pitch view and the team"
    " shape then use the field."
)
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
        #: The landmarks that can be picked (None: all of the pitch).
        self.pickable: list[str] | None = None
        #: Draw the boxes and circles; off for a field marked with cones: its outline,
        #: halfway line and goals only.
        self.markings = True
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

    def _landmarks(self) -> dict[str, tuple[float, float]]:
        found = landmarks(self.dims)
        if self.pickable is None:
            return found
        return {name: found[name] for name in self.pickable if name in found}

    def landmark_at(self, pos: QPointF) -> str | None:
        best = None
        for name, (x, y) in self._landmarks().items():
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
        for line in lines(self.dims) if self.markings else _outline(self.dims):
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
        for name, (x, y) in self._landmarks().items():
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


class PointTable(QTableWidget):
    """The points' table: Delete or Backspace deletes the selected point
    (``deleteRequested``). While it has the focus it takes those keys from the window's
    Delete clip shortcut."""

    deleteRequested = Signal()
    KEYS = (Qt.Key.Key_Delete, Qt.Key.Key_Backspace)

    def event(self, event) -> bool:
        from PySide6.QtCore import QEvent

        if event.type() == QEvent.Type.ShortcutOverride and event.key() in self.KEYS:
            event.accept()  # the key comes to keyPressEvent, not to the shortcut
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:
        if event.key() in self.KEYS and self.selectionModel().selectedRows():
            self.deleteRequested.emit()
            return
        super().keyPressEvent(event)


def _outline(dims: PitchDims) -> list[list[tuple[float, float]]]:
    """A field's outline, halfway line and goal mouths (meters)."""
    hl, hw = dims.half
    g = dims.goal_width / 2
    out = [
        [(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw), (-hl, -hw)],
        [(0.0, -hw), (0.0, hw)],
    ]
    for x, s in ((-hl, -1.0), (hl, 1.0)):
        out.append([(x, -g), (x + s * 1.0, -g), (x + s * 1.0, g), (x, g)])
    return out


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
    editLibrary = Signal()
    #: The field mode (docs/decisions/0024) turned on or off.
    fieldToggled = Signal(bool)
    #: The field's size: (given, length, width, goal width); given False: measured.
    fieldSizeChanged = Signal(bool, float, float, float)
    fieldArea = Signal()
    fieldRemove = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.field_check = QCheckBox("Small field on the pitch (cones)")
        self.field_check.setToolTip(FIELD_ABOUT)
        self.field_check.toggled.connect(self._field_toggled)
        layout.addWidget(self.field_check)
        self.field_box = self._make_field_box()
        layout.addWidget(self.field_box)
        self.field_box.hide()
        self.pitch_box = QWidget()
        form = QFormLayout(self.pitch_box)
        form.setContentsMargins(0, 0, 0, 0)
        library = QHBoxLayout()
        self.library = QComboBox()
        self.library.setToolTip("A pitch of the pitch library (openpitch pitch library)")
        self.library.activated.connect(self._library_picked)
        library.addWidget(self.library, 1)
        measure = QPushButton("Measure on a map…")
        measure.clicked.connect(self.measureOnMap)
        library.addWidget(measure)
        edit = QPushButton("Edit…")
        edit.setToolTip("The pitch library: edit, rename, remove, measure again on the map")
        edit.clicked.connect(self.editLibrary)
        library.addWidget(edit)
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
        layout.addWidget(self.pitch_box)
        self.dims_error = QLabel()
        self.dims_error.setStyleSheet("color: #ff6060")
        layout.addWidget(self.dims_error)

        self.pick_label = QLabel("Pick a landmark, then click it in the video:")
        layout.addWidget(self.pick_label)
        self.diagram = PitchDiagram()
        self.diagram.picking = True
        layout.addWidget(self.diagram, 1)
        self.next_label = QLabel()
        layout.addWidget(self.next_label)

        self.table = PointTable(0, 3)
        self.table.setToolTip("Select a point and press Delete to delete it")
        self.table.deleteRequested.connect(self._delete)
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

    # -- the field ---------------------------------------------------------------------------

    def _make_field_box(self) -> QWidget:
        box = QWidget()
        form = QFormLayout(box)
        form.setContentsMargins(0, 0, 0, 0)
        self.field_size_mode = QComboBox()
        self.field_size_mode.addItems(["Measure it from the marks", "Its size is known"])
        self.field_size_mode.setToolTip(
            "Measured: click its 4 corners (or 3 marks across both sides) and the size comes"
            " out of the fit. Known: enter it, then 2 marks are enough."
        )
        self.field_size_mode.currentIndexChanged.connect(self._field_size_changed)
        form.addRow("Size", self.field_size_mode)
        size = QHBoxLayout()
        self.field_spins: dict[str, QDoubleSpinBox] = {}
        for key, lo, hi, value in (
            ("length", 5, 130, 40),
            ("width", 5, 100, 25),
            ("goal", 1, 8, 5),
        ):
            spin = QDoubleSpinBox()
            spin.setRange(lo, hi)
            spin.setDecimals(1)
            spin.setSuffix(" m")
            spin.setValue(value)
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(self._field_size_changed)
            self.field_spins[key] = spin
        size.addWidget(self.field_spins["length"])
        size.addWidget(QLabel("x"))
        size.addWidget(self.field_spins["width"])
        form.addRow("Field", size)
        form.addRow("Goal width", self.field_spins["goal"])
        buttons = QHBoxLayout()
        self.field_area_button = QPushButton("Pitch area from the field")
        self.field_area_button.setToolTip(
            "Detection and tracking keep to the field and the margin around it. Edit"
            " the pitch area afterwards to leave out a corner where people stand."
        )
        self.field_area_button.clicked.connect(self.fieldArea)
        self.field_margin = QDoubleSpinBox()
        self.field_margin.setRange(0.0, 10.0)
        self.field_margin.setSingleStep(0.5)
        self.field_margin.setDecimals(1)
        self.field_margin.setSuffix(" m")
        self.field_margin.setValue(3.0)
        self.field_margin.setToolTip(
            "How far around the field the pitch area reaches: enough for a throw-in or a"
            " player running along the line, less where substitutes stand close by"
        )
        form.addRow("Area margin", self.field_margin)
        self.field_remove_button = QPushButton("Remove field")
        self.field_remove_button.setToolTip("Play on the full-size pitch again")
        self.field_remove_button.clicked.connect(self.fieldRemove)
        buttons.addWidget(self.field_area_button)
        buttons.addWidget(self.field_remove_button)
        form.addRow(buttons)
        self._field_setting = False
        self._update_field_spins()
        return box

    def _update_field_spins(self) -> None:
        given = self.field_size_mode.currentIndex() == 1
        self.field_spins["length"].setEnabled(given)
        self.field_spins["width"].setEnabled(given)

    def _field_size_changed(self) -> None:
        self._update_field_spins()
        if self._field_setting:
            return
        given = self.field_size_mode.currentIndex() == 1
        s = self.field_spins
        self.fieldSizeChanged.emit(
            given, s["length"].value(), s["width"].value(), s["goal"].value()
        )

    def _field_toggled(self, on: bool) -> None:
        self.fieldToggled.emit(on)

    @property
    def field_mode(self) -> bool:
        return self.field_check.isChecked()

    def set_field_mode(self, on: bool, available: str | None = None) -> None:
        """Show the field's controls (``on``) or the pitch's; ``available``: why the
        field mode cannot be used now (None: it can)."""
        from openpitch.core.pitch.field import SCALABLE

        self.field_check.blockSignals(True)
        self.field_check.setChecked(on)
        self.field_check.blockSignals(False)
        self.field_check.setEnabled(on or available is None)
        self.field_check.setToolTip(FIELD_ABOUT + (f"\n\n{available}" if available else ""))
        self.field_box.setVisible(on)
        self.pitch_box.setVisible(not on)
        self.dims_error.setVisible(not on)
        self.diagram.pickable = list(SCALABLE) if on else None
        self.diagram.markings = not on
        self.pick_label.setText(
            "Pick a mark of the field (as you see it from the camera), then click its cone:"
            if on
            else "Pick a landmark, then click it in the video:"
        )
        self.diagram.update()

    def set_field_size(self, field) -> None:
        """Show ``field``'s size (a ``PitchField`` or None) without emitting."""
        if field is None:
            return
        self._field_setting = True
        self.field_size_mode.setCurrentIndex(1 if field.size_given else 0)
        self.field_spins["length"].setValue(field.dims.length)
        self.field_spins["width"].setValue(field.dims.width)
        self.field_spins["goal"].setValue(field.dims.goal_width)
        self._field_setting = False
        self._update_field_spins()

    def show_field(self, field, text: str) -> None:
        """The marks of ``field`` (or None) with their errors, on the diagram and in the
        table."""
        points = field.points if field is not None else []
        residuals = {}
        if field is not None and field.fit is not None:
            residuals = {r.name: r for r in field.fit.residuals}
        self._keys = [p.name for p in points]
        self.table.setRowCount(len(points))
        for row, point in enumerate(points):
            r = residuals.get(point.name)
            ground = "" if r is None or r.ground_m is None else f"{r.ground_m:.2f}"
            for col, value in enumerate((short_name(point.name), ground, "")):
                item = QTableWidgetItem(value)
                if col:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight)
                self.table.setItem(row, col, item)
        self.table.resizeColumnsToContents()
        self._restore_selection()
        self.diagram.done = {p.name for p in points}
        self.diagram.camera = None
        self.diagram.update()
        self.summary.setText(text)
        self.delete_button.setEnabled(bool(points))
        self.field_area_button.setEnabled(field is not None and field.ready)
        self.field_remove_button.setEnabled(field is not None)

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
        names = self.diagram.pickable or LANDMARK_NAMES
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
        self._restore_selection()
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
            rows = self.table.selectionModel().selectedRows()
            # The row that follows is selected after the table is filled again, so
            # Delete can be pressed again.
            self._reselect = rows[0].row() if rows else None
            self.deletePoint.emit(key)

    def _restore_selection(self) -> None:
        row = getattr(self, "_reselect", None)
        self._reselect = None
        if row is not None and self.table.rowCount():
            self.table.selectRow(min(row, self.table.rowCount() - 1))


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


def _field_shown():
    """The field drawn for picking marks before there is one."""
    from openpitch.core.pitch.field import new_field

    return new_field().dims


class PitchTools:
    """Pitch calibration and the pitch view of the main window (a mixin of
    ``openpitch.studio.window.MainWindow``, which provides ``view``, ``video``,
    ``annotations``, ``overlay``, ``motion``, ``_warp`` and the status bar)."""

    def _init_pitch_tools(self) -> None:
        from PySide6.QtWidgets import QDockWidget

        #: The open video's pitch and calibration (from its view in the annotations).
        self.pitch_dims: PitchDims = PitchDims()
        self.calibration = None
        #: The field played on, when it is not the full-size pitch (docs/decisions/0024).
        self.field = None
        self._field_lines: list = []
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
        self.calibrate_panel.editLibrary.connect(self.open_pitch_library)
        self.calibrate_panel.fieldToggled.connect(self._field_toggled)
        self.calibrate_panel.fieldSizeChanged.connect(self._field_size)
        self.calibrate_panel.fieldArea.connect(self._field_area)
        self.calibrate_panel.fieldRemove.connect(self._field_remove)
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

    def _make_pitch_actions(self, analysis, view, tools) -> None:
        self.calibrate_action = self._action(
            analysis, "&Calibrate pitch", None, self.toggle_calibration
        )
        self.calibrate_action.setCheckable(True)
        self.calibrate_action.setToolTip(
            "Pick landmarks on a pitch diagram and click them in the video: the camera is"
            " fitted to them, and players and the ball get positions on the pitch"
        )
        self.measure_map_action = self._action(
            tools, "Measure pitch on a &map…", None, self.measure_pitch_on_map, video=False
        )
        self.measure_map_action.setToolTip(
            "Measure the pitch's size on a satellite map picture with a scale bar, and keep"
            " it in the pitch library"
        )
        self.pitch_library_action = self._action(
            tools, "Pitch &library…", None, self.open_pitch_library, video=False
        )
        self.pitch_library_action.setToolTip(
            "Every saved pitch: edit its size and markings, rename, duplicate, remove, or"
            " measure it again on its map"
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
        self.field = saved_view.field if saved_view is not None else None
        self.calibrate_panel.set_field_size(self.field)
        self.calibrate_panel.set_field_mode(self.field is not None, self._field_reason())
        self._calibration_changed()

    @property
    def play_dims(self) -> PitchDims:
        """The pitch played on: the field's when there is one, else the calibrated one."""
        if self.field is not None and self.field.ready:
            return self.field.dims
        return self.pitch_dims

    def _calibration_changed(self) -> None:
        from openpitch.core.pitch.project import Projector, project_lines

        calibration = self.calibration
        field = self.field if self.field is not None and self.field.ready else None
        self._field_lines = []
        if calibration is not None and calibration.ready:
            self._projector = Projector(calibration, self.pitch_dims, field=field)
            reference = Projector(calibration, self.pitch_dims)
            self._pitch_lines = project_lines(reference.camera, self.pitch_dims)
            if field is not None:
                self._field_lines = project_lines(self._projector.camera, field.dims)
        else:
            self._projector = None
            self._pitch_lines = []
        panel = self.calibrate_panel
        panel.set_field_mode(panel.field_mode, self._field_reason())
        if panel.field_mode:
            panel.diagram.set_dims(self.field.dims if self.field is not None else _field_shown())
            panel.set_field_size(self.field)  # a measured size shows in the boxes
            panel.show_field(self.field, self._field_text())
        else:
            panel.set_dims(self.pitch_dims)
            panel.show_calibration(calibration, self._camera_text())
        self.pitch_panel.diagram.markings = field is None
        self.pitch_panel.diagram.set_dims(self.play_dims)
        camera = None
        if calibration is not None and calibration.pose is not None:
            x, y, _ = calibration.pose.position
            camera = (x, y)
            if field is not None:
                fx, fy = field.to_field(np.array([camera]))[0]
                camera = (float(fx), float(fy))
        self.pitch_panel.diagram.camera = camera
        self._want_smoothing()

    # -- the field (docs/decisions/0024) ---------------------------------------------------

    def _field_reason(self) -> str | None:
        """Why a field cannot be placed now, or None."""
        if self.calibration is None or not self.calibration.ready:
            return (
                "Calibrate the camera on the full-size pitch first: its size (from the map),"
                " then the landmarks of the half you see."
            )
        return None

    def _field_text(self) -> str:
        field = self.field
        if field is None or not field.points:
            return (
                "Click the field's cones as you see them from the camera: its 4 corners"
                " measure it; or enter its size, then 2 are enough."
            )
        if not field.ready:
            return f"{len(field.points)} marks: not enough to place the field yet."
        d, fit = field.dims, field.fit
        how = "measured" if fit is not None and fit.measured else "given"
        text = f"Field {d.length:.1f} x {d.width:.1f} m ({how})."
        if fit is not None:
            text += f" Error: {fit.rms_m:.2f} m RMS, largest {fit.max_m:.2f} m."
        return text

    def _field_toggled(self, on: bool) -> None:
        if on and self._field_reason() is not None:
            self.calibrate_panel.set_field_mode(False, self._field_reason())
            self.statusBar().showMessage(self._field_reason())
            return
        panel = self.calibrate_panel
        panel.set_field_mode(on, self._field_reason())
        self._calibration_changed()
        panel.select(panel.next_landmark(None))
        self._update_overlay()

    def _save_field(self, field) -> None:
        """Place ``field`` (a ``PitchField`` or None: remove it) and save it."""
        from openpitch.core.pitch.field import place_field

        if self.annotations is None:
            return
        if field is not None and self.calibration is not None and self.calibration.ready:
            field = place_field(field, self.calibration.camera())
        try:
            self.annotations.update_view(field=field)
        except OSError as exc:
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(self, "Could not save the field", str(exc))
            return
        self.field = field
        self._calibration_changed()
        self._update_overlay()

    def _field_base(self):
        from openpitch.core.pitch.field import new_field

        return self.field if self.field is not None else new_field()

    def _field_clicked(self, name: str, image, pts: int) -> None:
        from openpitch.core.pitch.field import FieldPoint

        base = self._field_base()
        points = [p for p in base.points if p.name != name]
        points.append(FieldPoint(name=name, image=image, pts=pts))
        self._save_field(base.model_copy(update={"points": points}))

    def _field_size(self, given: bool, length: float, width: float, goal: float) -> None:
        from openpitch.core.pitch.measure import pitch_dims

        base = self._field_base()
        if given:
            try:
                dims = pitch_dims(max(length, width), min(length, width), {"goal_width": goal})
            except ValueError as e:
                self.statusBar().showMessage(f"Field size: {e}")
                return
        else:
            dims = base.dims.model_copy(update={"goal_width": goal})
        self._save_field(base.model_copy(update={"dims": dims, "size_given": given}))

    def _field_area(self) -> None:
        from openpitch.core.pitch.field import field_area

        if self.field is None or not self.field.ready or self.calibration is None:
            return
        margin = self.calibrate_panel.field_margin.value()
        area = field_area(self.field, self.calibration.camera(), margin=margin)
        if area is None:
            self.statusBar().showMessage("Too little of the field is in the picture")
            return
        self._save_area(area)
        self.statusBar().showMessage(
            f"Pitch area: the field and {margin:g} m around it. Track players again to use it."
        )

    def _field_remove(self) -> None:
        self._save_field(None)
        self.calibrate_panel.set_field_mode(False, self._field_reason())
        self._calibration_changed()
        self.statusBar().showMessage("Field removed: the full-size pitch is played on")

    # -- smoothed positions for the pitch view -------------------------------------------

    def _smoothing_key(self):
        """What smoothed positions depend on, or None when there can be none."""
        path = self._tracked_path() if hasattr(self, "team_loader") else None
        calibration = self.calibration
        if path is None or calibration is None or not calibration.ready:
            return None
        motion = str(self.motion_path) if getattr(self, "motion_path", None) else None
        field = self.field if self.field is not None and self.field.ready else None
        placed = field.model_dump_json(exclude={"author", "created_at"}) if field else None
        return (str(path), calibration.model_dump_json(), self.pitch_dims, motion, placed)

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
        path, _, _, motion, placed = key
        field = self.field if placed is not None else None
        if self.smoother.request(key, path, self.calibration, self.pitch_dims, motion, field):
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
        field = self.field
        if field is not None and calibration.ready:
            from openpitch.core.pitch.field import place_field

            field = place_field(field, calibration.camera())  # the same clicks
        try:
            self.annotations.update_view(
                pitch=self.pitch_dims, calibration=calibration, field=field
            )
        except OSError as exc:
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(self, "Could not save the calibration", str(exc))
            return
        self.calibration = calibration
        self.field = field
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

    def open_pitch_library(self) -> None:
        from openpitch.studio.pitchlib import PitchLibraryDialog

        dialog = PitchLibraryDialog(self)
        dialog.exec()
        if dialog.changed:
            self.calibrate_panel.fill_library(select=self.calibrate_panel.library.currentData())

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
        if panel.field_mode:
            image = (round(float(rx), 2), round(float(ry), 2))
            self._field_clicked(name, image, self.video.index.pts_of(frame))
            panel.select(panel.next_landmark(name))
            return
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

        if self.calibrate_panel.field_mode:
            self._field_dragged(index, x, y, final)
            return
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

    def _field_dragged(self, index: int, x: float, y: float, final: bool) -> None:
        """A field mark dragged: refitted as it moves (shown), saved where it ends."""
        import time

        from openpitch.core.pitch.field import place_field
        from openpitch.core.pitch.project import to_reference

        field = self.field
        if field is None or not 0 <= index < len(field.points) or self.video is None:
            return
        now = time.monotonic()
        if not final and now - getattr(self, "_last_drag_fit", 0.0) < self.DRAG_REFIT:
            return
        self._last_drag_fit = now
        frame = self.shown if self.shown is not None else self.current
        ((rx, ry),) = to_reference(self.motion, frame, [(x, y)])
        points = list(field.points)
        points[index] = points[index].model_copy(
            update={"image": (round(float(rx), 2), round(float(ry), 2)),
                    "pts": self.video.index.pts_of(frame)}
        )  # fmt: skip
        moved = field.model_copy(update={"points": points})
        if final:
            self._last_drag_fit = 0.0
            self._save_field(moved)
            return
        if self.calibration is not None and self.calibration.ready:
            self.field = place_field(moved, self.calibration.camera())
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
        if self.calibrate_panel.field_mode:
            if self.field is not None:
                points = [p for p in self.field.points if p.name != key]
                self._save_field(self.field.model_copy(update={"points": points}))
            return
        if self.calibration is None:
            return
        self._save_calibration([p for p in self.calibration.points if p.key != key])

    def _calibration_marks(self, warp_back):
        """Per clicked point: where it is in the frame on screen, a label, and where its
        landmark projects with the fitted camera (None: not fitted or not seen)."""
        from openpitch.core.motion import apply

        if self.calibrate_panel.field_mode:
            points = self.field.points if self.field is not None else []
            if not points:
                return []
            clicked = np.array([p.image for p in points], np.float64)
            if warp_back is not None:
                clicked = apply(warp_back, clicked)
            return [
                (float(c[0]), float(c[1]), short_name(p.name), None)
                for c, p in zip(clicked, points, strict=True)
            ]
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

        def mapped(polylines):
            out = []
            for line in polylines:
                points = apply(warp_back, line) if warp_back is not None else line
                out.append([(float(x), float(y)) for x, y in points])
            return out

        self.view.pitch_lines = mapped(self._pitch_lines) if show else []
        self.view.field_lines = mapped(self._field_lines) if show else []
        self.view.calib_marks = self._calibration_marks(warp_back) if show else []
        self.view.update()
        if self.pitch_dock.isVisible():
            self._update_pitch_view(frame, warp)

    def _update_pitch_view(self, frame: int, warp) -> None:
        if self._projector is None:
            self.pitch_panel.show_positions(
                self.play_dims, [], "No pitch calibration: Analysis > Calibrate pitch"
            )
            return
        if self.overlay is None:
            self.pitch_panel.show_positions(self.play_dims, [], "No analysis loaded")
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
        self.pitch_panel.show_positions(self.play_dims, positions, caption, colors)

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
