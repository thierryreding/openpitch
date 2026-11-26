# SPDX-License-Identifier: GPL-3.0-or-later
"""Measuring a pitch on a map picture, and saving it in the pitch library
(docs/decisions/0021; ``openpitch.core.pitch.measure``, ``openpitch.core.pitch.library``).

The dialog shows a picture (a screenshot of a satellite map with its scale bar): click
the scale bar's two ends and type its length, then the pitch's four corners. The size
shows as soon as the clicks allow it, and is saved in the library under a name.
Wheel zooms, right or middle drag pans; a click near a placed point moves it.
"""

from __future__ import annotations

import contextlib
import math
from pathlib import Path

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsEllipseItem,
    QGraphicsLineItem,
    QGraphicsPixmapItem,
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
    save_pitch,
)
from openpitch.core.pitch.measure import MeasureError, Scale, measure_pitch, pitch_dims

#: What the clicks are, in order.
STEPS = ["scale bar, one end", "scale bar, other end"] + [f"corner {i}" for i in (1, 2, 3, 4)]
SCALE_COLOR = "#ffd400"
CORNER_COLOR = "#ff4040"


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
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._pan = None
        super().mouseReleaseEvent(event)

    def _grab_radius(self) -> float:
        """8 screen pixels, in picture pixels."""
        return 8 / max(self.transform().m11(), 1e-6)


class MapMeasureDialog(QDialog):
    def __init__(self, parent: QWidget | None = None, image: Path | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Measure pitch on a map")
        self.resize(1200, 800)
        self.points: list[tuple[float, float]] = []
        self.saved: PitchEntry | None = None
        self._items: list = []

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
            " Wheel zooms, right drag pans; click a point again to move it."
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
        if image is not None:
            self.load(image)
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
        self.scene.addItem(QGraphicsPixmapItem(pixmap))
        self.scene.setSceneRect(0, 0, pixmap.width(), pixmap.height())
        self.view.resetTransform()
        self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._update()
        return True

    # -- points ---------------------------------------------------------------------------

    def clicked(self, x: float, y: float, radius: float = 0.0) -> None:
        for i, (px, py) in enumerate(self.points):
            if math.hypot(px - x, py - y) <= radius:
                self.points[i] = (x, y)
                self._update()
                return
        if len(self.points) < len(STEPS):
            self.points.append((x, y))
            self._update()

    def undo(self) -> None:
        if self.points:
            self.points.pop()
            self._update()

    def _draw(self) -> None:
        for item in self._items:
            self.scene.removeItem(item)
        self._items = []
        r = 6 / max(self.view.transform().m11(), 1e-6)
        for i, (x, y) in enumerate(self.points):
            color = QColor(SCALE_COLOR if i < 2 else CORNER_COLOR)
            pen = QPen(color, 0)
            dot = QGraphicsEllipseItem(x - r, y - r, 2 * r, 2 * r)
            dot.setPen(pen)
            dot.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            self.scene.addItem(dot)
            self._items.append(dot)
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

    def _update(self) -> None:
        self._draw()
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
        self.result.setText(text)
        self.save_button.setEnabled(self.measurement is not None)

    # -- saving ---------------------------------------------------------------------------

    def entry(self) -> PitchEntry | None:
        m = self.measurement
        name = self.name.currentText().strip()
        if m is None or not name:
            return None
        return map_entry(name, m, pitch_dims(m.length, m.width), self.note.text().strip() or None)

    def save(self) -> None:
        entry = self.entry()
        if entry is None:
            QMessageBox.information(self, "Measure pitch", "Give the pitch a name first.")
            return
        save_pitch(entry)
        self.saved = entry
        self.accept()
