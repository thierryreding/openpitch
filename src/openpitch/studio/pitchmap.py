# SPDX-License-Identifier: GPL-3.0-or-later
"""Measuring a pitch on a map picture, and saving it in the pitch library
(docs/decisions/0021; ``openpitch.core.pitch.measure``, ``openpitch.core.pitch.library``).

The dialog shows a picture (a screenshot of a satellite map with its scale bar): click
the scale bar's two ends and type its length, then the pitch's four corners. The size
shows as soon as the clicks allow it, and is saved in the library under a name.
Wheel zooms, right or middle drag pans; a placed point is dragged to move it. Markers keep
the same size on screen at every zoom.

Once the corners are placed, the markings are drawn onto the picture at their standard
sizes. Where the painted lines differ (pitches do not always keep the standard
markings), drag a marking's handle onto its line, or type the size: the fitted markings
are saved with the pitch and noted as measured on the map.
"""

from __future__ import annotations

import contextlib
import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsLineItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from openpitch.core.pitch.library import (
    LibraryError,
    PitchEntry,
    load_library,
    map_entry,
    map_picture,
    save_pitch,
    store_map_picture,
)
from openpitch.core.pitch.measure import (
    MARKINGS,
    MeasureError,
    Scale,
    apply_homography,
    marking_handles,
    marking_value,
    measure_pitch,
    pitch_dims,
    pitch_to_picture,
)
from openpitch.core.pitch.model import lines as pitch_lines

#: What the clicks are, in order.
STEPS = ["scale bar, one end", "scale bar, other end"] + [f"corner {i}" for i in (1, 2, 3, 4)]
SCALE_COLOR = "#ffd400"
CORNER_COLOR = "#ff4040"
MARKING_COLOR = "#40e0ff"
#: Marker sizes on screen (pixels), the same at every zoom.
POINT_RADIUS = 5.0
HANDLE_SIZE = 3.0
FITTED_COLOR = "#ffffff"
#: Short labels of the markings, for the size fields.
MARKING_LABELS = {
    "penalty_depth": "Penalty area depth",
    "penalty_width": "Penalty area width",
    "goal_area_depth": "Goal area depth",
    "goal_area_width": "Goal area width",
    "penalty_spot": "Penalty spot",
    "circle_radius": "Circle radius",
    "goal_width": "Goal width",
}


class MapView(QGraphicsView):
    """The picture, zoomable; reports left clicks in picture pixels."""

    def __init__(self, dialog: MapMeasureDialog) -> None:
        super().__init__()
        self.dialog = dialog
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self._pan: QPointF | None = None

    def wheelEvent(self, event) -> None:
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)

    def mousePressEvent(self, event) -> None:
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._pan = event.position()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            p = self.mapToScene(event.position().toPoint())
            self.dialog.clicked(p.x(), p.y(), self._grab_radius())
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._pan is not None:
            delta = event.position() - self._pan
            self._pan = event.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            return
        if event.buttons() & Qt.MouseButton.LeftButton and self.dialog.is_dragging():
            p = self.mapToScene(event.position().toPoint())
            self.dialog.drag(p.x(), p.y())
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._pan = None
        self.dialog.release()
        super().mouseReleaseEvent(event)

    def _grab_radius(self) -> float:
        """8 screen pixels, in picture pixels."""
        return 8 / max(self.transform().m11(), 1e-6)


class MapMeasureDialog(QDialog):
    """``entry``: a library pitch measured on a map, to measure again: its picture opens
    with its points and fitted markings (or, if the picture has moved, once it is opened
    again)."""

    def __init__(
        self,
        parent: QWidget | None = None,
        image: Path | None = None,
        entry: PitchEntry | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Measure pitch on a map")
        self.picture: Path | None = None
        #: The original file's name (the copy kept with the library is named by content).
        self.picture_name: str | None = None
        self._pending: PitchEntry | None = None
        self._pending_text = ""
        self.resize(1200, 800)
        self.points: list[tuple[float, float]] = []
        self.saved: PitchEntry | None = None
        self._items: list = []
        #: Markings the user fitted (dragged or typed); the others follow the pitch's size.
        self.adjusted: set[str] = set()
        #: The marking being dragged, if any.
        self.dragging: str | None = None
        #: The placed point being dragged (index into ``points``), if any.
        self.dragging_point: int | None = None
        self._homography = None

        layout = QHBoxLayout(self)
        self.scene = QGraphicsScene(self)
        self.view = MapView(self)
        self.view.setScene(self.scene)
        layout.addWidget(self.view, 1)

        side = QVBoxLayout()
        open_button = QPushButton("Open picture…")
        open_button.clicked.connect(self.open_dialog)
        side.addWidget(open_button)
        help_text = QLabel(
            "A screenshot of a satellite map, zoomed in as far as the whole pitch still"
            " fits, with the scale bar in it.\n\nClick the scale bar's ends and type its"
            " length, then the pitch's four corners (where touchline and goal line meet)."
            " Wheel zooms, right drag pans; drag a point to move it.\n\nThen the"
            " markings show at standard sizes: drag a handle (small square) onto the"
            " painted line, or type the size, where they differ."
        )
        help_text.setWordWrap(True)
        side.addWidget(help_text)
        form = QFormLayout()
        self.bar_meters = QDoubleSpinBox()
        self.bar_meters.setRange(0.1, 10000)
        self.bar_meters.setValue(20)
        self.bar_meters.setSuffix(" m")
        self.bar_meters.valueChanged.connect(self._update)
        form.addRow("Scale bar", self.bar_meters)
        side.addLayout(form)
        self.next_label = QLabel()
        side.addWidget(self.next_label)
        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        side.addWidget(self.result)
        markings_form = QFormLayout()
        self.marking_spins: dict[str, QDoubleSpinBox] = {}
        for name in MARKINGS:
            spin = QDoubleSpinBox()
            spin.setRange(0.1, 60.0)
            spin.setDecimals(2)
            spin.setSingleStep(0.1)
            spin.setSuffix(" m")
            spin.setToolTip(MARKINGS[name])
            spin.valueChanged.connect(self._marking_typed)
            spin.setProperty("marking", name)
            markings_form.addRow(MARKING_LABELS[name], spin)
            self.marking_spins[name] = spin
        side.addLayout(markings_form)
        self.reset_markings = QPushButton("Standard markings")
        self.reset_markings.setToolTip("Forget the fitted markings")
        self.reset_markings.clicked.connect(self.standard_markings)
        side.addWidget(self.reset_markings)
        undo = QPushButton("Undo last point")
        undo.clicked.connect(self.undo)
        side.addWidget(undo)
        side.addStretch(1)
        save_form = QFormLayout()
        self.name = QComboBox()
        self.name.setEditable(True)
        with contextlib.suppress(LibraryError):
            self.name.addItems(list(load_library()))
        self.name.setCurrentText("")
        save_form.addRow("Name", self.name)
        self.note = QLineEdit()
        save_form.addRow("Note", self.note)
        side.addLayout(save_form)
        buttons = QHBoxLayout()
        self.save_button = QPushButton("Save in library")
        self.save_button.clicked.connect(self.save)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        buttons.addWidget(self.save_button)
        buttons.addWidget(close)
        side.addLayout(buttons)
        panel = QWidget()
        panel.setLayout(side)
        panel.setFixedWidth(320)
        layout.addWidget(panel)
        self.measurement = None
        self._text = ""
        if image is not None:
            self.load(image)
        if entry is not None:
            self.measure_again(entry)
        self._update()

    # -- picture ------------------------------------------------------------------------

    def open_dialog(self) -> None:
        name, _ = QFileDialog.getOpenFileName(
            self, "Map picture", "", "Pictures (*.png *.jpg *.jpeg *.webp *.bmp)"
        )
        if name:
            self.load(Path(name))

    def load(self, path: Path) -> bool:
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            QMessageBox.warning(self, "Measure pitch", f"Cannot open {path.name}.")
            return False
        self.scene.clear()
        self._items = []
        self.points = []
        self.adjusted.clear()
        self.picture = path
        self.picture_name = None
        self.scene.addItem(QGraphicsPixmapItem(pixmap))
        self.scene.setSceneRect(0, 0, pixmap.width(), pixmap.height())
        self.view.resetTransform()
        self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        if self._pending is not None:
            self._restore(self._pending)
        self._update()
        return True

    def measure_again(self, entry: PitchEntry) -> None:
        """Open a library pitch measured on a map: its picture, points and markings."""
        self.name.setCurrentText(entry.name)
        self.note.setText(entry.note or "")
        m = entry.measurement
        picture = map_picture(entry)
        if picture is not None:
            self.load(picture)
            self._restore(entry)
        else:
            self._pending = entry
            original = m.picture_name or Path(m.picture).name if m and m.picture else None
            where = f" ({original})" if original else ""
            self._pending_text = (
                f"Open the map picture of {entry.name!r}{where} to measure it again: its"
                " points are placed on it."
                if m is not None and m.points
                else f"{entry.name!r} was saved without its map points: measure it anew."
            )

    def _restore(self, entry: PitchEntry) -> None:
        self._pending = None
        m = entry.measurement
        if m is not None and m.picture_name:
            self.picture_name = m.picture_name
        if m is None or not m.points:
            return
        if m.bar_meters:
            self.bar_meters.blockSignals(True)
            self.bar_meters.setValue(m.bar_meters)
            self.bar_meters.blockSignals(False)
        self.points = [tuple(p) for p in m.points][: len(STEPS)]
        self.adjusted = set(m.markings)
        for name in self.adjusted:
            spin = self.marking_spins[name]
            spin.blockSignals(True)
            spin.setValue(getattr(entry.dims, name))
            spin.blockSignals(False)

    # -- points ---------------------------------------------------------------------------

    def clicked(self, x: float, y: float, radius: float = 0.0) -> None:
        """A press at (x, y): on a placed point it grabs it (to drag), otherwise it places
        the next point, or grabs a marking's handle once all points are placed."""
        near = [
            (math.hypot(px - x, py - y), i)
            for i, (px, py) in enumerate(self.points)
            if math.hypot(px - x, py - y) <= radius
        ]
        if near:
            self.dragging_point = min(near)[1]
            return
        if len(self.points) < len(STEPS):
            self.points.append((x, y))
            self._update()
            return
        self.dragging = self._handle_at(x, y, radius)

    # -- markings -------------------------------------------------------------------------

    def _handle_at(self, x: float, y: float, radius: float) -> str | None:
        """The marking whose handle is within ``radius`` picture pixels of (x, y)."""
        dims = self.dims()
        if dims is None or self._homography is None:
            return None
        best = None
        for name, points in marking_handles(dims).items():
            for px, py in apply_homography(self._homography, points):
                d = math.hypot(px - x, py - y)
                if d <= radius and (best is None or d < best[0]):
                    best = (d, name)
        return best[1] if best else None

    def is_dragging(self) -> bool:
        return self.dragging_point is not None or self.dragging is not None

    def drag(self, x: float, y: float) -> None:
        """Move the grabbed point or marking handle to (x, y) in the picture."""
        if self.dragging_point is not None:
            self.points[self.dragging_point] = (x, y)
            self._update()
            return
        dims = self.dims()
        if self.dragging is None or dims is None or self._homography is None:
            return
        inverse = np.linalg.inv(self._homography)
        ((px, py),) = apply_homography(inverse, [(x, y)])
        value = marking_value(self.dragging, (float(px), float(py)), dims)
        self.marking_spins[self.dragging].setValue(round(value, 2))

    def release(self) -> None:
        self.dragging = None
        self.dragging_point = None

    def _marking_typed(self) -> None:
        name = self.sender().property("marking") if self.sender() is not None else None
        if name:
            self.adjusted.add(name)
        self._show()

    def standard_markings(self) -> None:
        self.adjusted.clear()
        self._sync_markings()
        self._show()

    def _sync_markings(self) -> None:
        """Markings not fitted by the user follow the pitch's measured size."""
        m = self.measurement
        if m is None:
            return
        base = pitch_dims(m.length, m.width)
        for name, spin in self.marking_spins.items():
            if name not in self.adjusted:
                spin.blockSignals(True)
                spin.setValue(getattr(base, name))
                spin.blockSignals(False)

    def dims(self):
        """The pitch with the markings as shown; None without a measurement, or when
        the markings do not fit the pitch."""
        m = self.measurement
        if m is None:
            return None
        try:
            return pitch_dims(
                m.length, m.width, {n: s.value() for n, s in self.marking_spins.items()}
            )
        except ValueError:
            return None

    def undo(self) -> None:
        if self.points:
            self.points.pop()
            self._update()

    def _draw(self) -> None:
        for item in self._items:
            self.scene.removeItem(item)
        self._items = []
        for i, (x, y) in enumerate(self.points):
            color = QColor(SCALE_COLOR if i < 2 else CORNER_COLOR)
            self._marker(x, y, color, ring=POINT_RADIUS)
        lines = []
        if len(self.points) >= 2:
            lines.append((self.points[0], self.points[1], SCALE_COLOR))
        corners = self.points[2:]
        for i in range(len(corners) - 1):
            lines.append((corners[i], corners[i + 1], CORNER_COLOR))
        if len(corners) == 4:
            lines.append((corners[3], corners[0], CORNER_COLOR))
        for a, b, color in lines:
            line = QGraphicsLineItem(a[0], a[1], b[0], b[1])
            line.setPen(QPen(QColor(color), 0))
            self.scene.addItem(line)
            self._items.append(line)
        self._draw_markings()

    def _marker(self, x: float, y: float, color: QColor, *, ring=0.0, square=0.0, tip=None):
        """A marker at (x, y) of a fixed size on screen, whatever the zoom: a ring or a
        hollow square (screen pixels) around a dot on the exact spot."""
        pen = QPen(color, 0)
        shapes = [QGraphicsEllipseItem(-0.75, -0.75, 1.5, 1.5)]
        shapes[0].setBrush(QBrush(color))
        if ring:
            shapes.append(QGraphicsEllipseItem(-ring, -ring, 2 * ring, 2 * ring))
        if square:
            shapes.append(QGraphicsRectItem(-square, -square, 2 * square, 2 * square))
        for item in shapes:
            item.setPen(pen)
            item.setPos(x, y)
            item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            if tip:
                item.setToolTip(tip)
            self.scene.addItem(item)
            self._items.append(item)

    def _draw_markings(self) -> None:
        dims = self.dims()
        if dims is None or self._homography is None:
            return
        path = QPainterPath()
        for polyline in pitch_lines(dims)[1:]:  # the outline is the clicked corners already
            mapped = apply_homography(self._homography, polyline)
            path.moveTo(*mapped[0])
            for p in mapped[1:]:
                path.lineTo(*p)
        item = QGraphicsPathItem(path)
        item.setPen(QPen(QColor(MARKING_COLOR), 0))
        self.scene.addItem(item)
        self._items.append(item)
        for name, points in marking_handles(dims).items():
            color = QColor(FITTED_COLOR if name in self.adjusted else MARKING_COLOR)
            for x, y in apply_homography(self._homography, points):
                self._marker(x, y, color, square=HANDLE_SIZE, tip=MARKINGS[name])

    def _update(self) -> None:
        n = len(self.points)
        self.next_label.setText(f"Next: {STEPS[n]}" if n < len(STEPS) else "All points placed.")
        self.measurement = None
        text = ""
        if n >= 2:
            try:
                scale = Scale.from_bar(self.points[0], self.points[1], self.bar_meters.value())
                text = f"Scale: {scale.meters_per_pixel * 100:.2f} cm per pixel"
                if n == len(STEPS):
                    m = measure_pitch(self.points[2:], scale)
                    self.measurement = m
                    text += (
                        f"\n\nPitch: {m.length:.1f} x {m.width:.1f} m"
                        f"\n(+-{m.length_error:.1f}, +-{m.width_error:.1f} m)"
                        "\nSides: " + ", ".join(f"{s:.1f}" for s in m.sides)
                    )
                    text += "".join(f"\n\nWarning: {w}" for w in m.warnings())
            except MeasureError as e:
                text = str(e)
        if self._pending is not None and n == 0:
            text = self._pending_text
        self._homography = None
        if self.measurement is not None:
            self._sync_markings()
            self._homography = pitch_to_picture(
                self.points[2:], self.measurement.length, self.measurement.width
            )
        self._text = text
        self._show()

    def _show(self) -> None:
        """Draw the points and markings, and the result with the fitted markings."""
        self._draw()
        text = self._text
        ready = self.measurement is not None
        for spin in self.marking_spins.values():
            spin.setEnabled(ready)
        self.reset_markings.setEnabled(ready and bool(self.adjusted))
        if ready:
            if self.dims() is None:
                text += "\n\nThe markings do not fit this pitch: check the sizes."
            elif self.adjusted:
                text += "\n\nFitted on the map: " + ", ".join(
                    f"{MARKING_LABELS[n].lower()} {self.marking_spins[n].value():.2f} m"
                    for n in MARKINGS
                    if n in self.adjusted
                )
        self.result.setText(text)
        self.save_button.setEnabled(ready and self.dims() is not None)

    # -- saving ---------------------------------------------------------------------------

    def entry(self) -> PitchEntry | None:
        m = self.measurement
        name = self.name.currentText().strip()
        if m is None or not name:
            return None
        dims = self.dims()
        if dims is None:
            return None
        fitted = tuple(n for n in MARKINGS if n in self.adjusted)
        return map_entry(
            name,
            m,
            dims,
            self.note.text().strip() or None,
            fitted,
            picture=self.picture,
            picture_name=self.picture_name or (self.picture.name if self.picture else None),
            points=tuple(self.points),
            bar_meters=self.bar_meters.value(),
        )

    def save(self) -> None:
        if self.measurement is not None and self.picture is not None:
            # Keep a copy with the library, so the entry survives the original moving.
            try:
                name = self.picture_name or self.picture.name
                self.picture = store_map_picture(self.picture)
                self.picture_name = name
            except OSError as e:
                QMessageBox.warning(self, "Measure pitch", f"Cannot keep the map picture: {e}")
        entry = self.entry()
        if entry is None:
            QMessageBox.information(self, "Measure pitch", "Give the pitch a name first.")
            return
        save_pitch(entry)
        self.saved = entry
        self.accept()
