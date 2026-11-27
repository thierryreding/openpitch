# SPDX-License-Identifier: GPL-3.0-or-later
"""Dragging a point on the picture: kept on the picture, and auto-panning the zoomed
view when dragged past its edge.

``PointDrag`` is what every draggable point of the video view shares (the pitch area's
points, calibration landmarks). While a point is dragged:
- its position is kept on the part of the picture on screen (``clamp``), so a point
  dragged past the edge stays on the edge;
- zoomed in, holding the pointer past an edge of the view pans the picture that way, a
  little past slowly, further past faster (``edge_speed``), with a dead zone so a small
  overshoot does nothing. Panning stops at the picture's own border (the zoom clamps
  it), and so does the point.

The view gives it two callables: ``clamp(pos)`` and ``pan(dx, dy)`` (widget pixels),
and ``visible()``, the rectangle of the view the picture is shown in. ``moved`` fires
whenever the dragged point's position changes, the pointer's or the picture's.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable

from PySide6.QtCore import QObject, QPointF, QRectF, QTimer, Signal

#: Widget pixels past the edge before panning starts.
DEAD_ZONE = 10.0
#: Pan speed per pixel past the dead zone (widget pixels per tick), and its cap.
GAIN = 0.25
MAX_SPEED = 30.0
TICK_MS = 16


def edge_speed(
    x: float, y: float, rect: tuple[float, float, float, float],
    dead: float = DEAD_ZONE, gain: float = GAIN, cap: float = MAX_SPEED,
) -> tuple[float, float]:  # fmt: skip
    """How fast (widget pixels per tick) to pan for a pointer at (x, y) with the view's
    ``rect`` (left, top, width, height): the direction the pointer is past the edge,
    zero within the dead zone. Positive x: the pointer is past the right edge."""
    left, top, width, height = rect

    def axis(v: float, lo: float, hi: float) -> float:
        if v < lo - dead:
            return -min(cap, (lo - dead - v) * gain + 1.0)
        if v > hi + dead:
            return min(cap, (v - hi - dead) * gain + 1.0)
        return 0.0

    return axis(x, left, left + width), axis(y, top, top + height)


class PointDrag(QObject):
    """One point being dragged (see the module docstring)."""

    moved = Signal()

    def __init__(
        self,
        clamp: Callable[[QPointF], QPointF],
        pan: Callable[[float, float], None],
        visible: Callable[[], QRectF | None],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._clamp, self._pan, self._visible = clamp, pan, visible
        #: What is dragged (the caller's key), the pointer and the point (widget).
        self.key: Hashable | None = None
        self.pointer: QPointF | None = None
        self.pos: QPointF | None = None
        self._timer = QTimer(self, interval=TICK_MS)
        self._timer.timeout.connect(self._tick)

    @property
    def active(self) -> bool:
        return self.key is not None

    def start(self, key: Hashable, pos: QPointF) -> None:
        self.key, self.pointer = key, QPointF(pos)
        self.pos = self._clamp(pos)

    def move(self, pos: QPointF) -> None:
        if not self.active:
            return
        self.pointer = QPointF(pos)
        self.pos = self._clamp(pos)
        if self._speed() != (0.0, 0.0):
            if not self._timer.isActive():
                self._timer.start()
        else:
            self._timer.stop()
        self.moved.emit()

    def finish(self, pos: QPointF | None = None) -> tuple[Hashable, QPointF] | None:
        """End the drag: what was dragged and where it ended (widget, on the picture)."""
        if not self.active:
            return None
        if pos is not None:
            self.pointer, self.pos = QPointF(pos), self._clamp(pos)
        key, end = self.key, self.pos
        self.cancel()
        assert end is not None
        return key, end

    def cancel(self) -> None:
        self._timer.stop()
        self.key = self.pointer = self.pos = None

    def _speed(self) -> tuple[float, float]:
        rect = self._visible()
        if self.pointer is None or rect is None:
            return 0.0, 0.0
        r = (rect.left(), rect.top(), rect.width(), rect.height())
        return edge_speed(self.pointer.x(), self.pointer.y(), r)

    def _tick(self) -> None:
        """Pan towards the pointer: the picture moves the other way."""
        vx, vy = self._speed()
        if not self.active or (vx, vy) == (0.0, 0.0):
            self._timer.stop()
            return
        self._pan(-vx, -vy)
        assert self.pointer is not None
        self.pos = self._clamp(self.pointer)
        self.moved.emit()
