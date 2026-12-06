# SPDX-License-Identifier: GPL-3.0-or-later
"""The timeline: time ruler, keyframes, clips, whistles and the playhead.

Positions are frames of the frame index; the x axis is time (seconds from the first
frame), so variable frame rate footage is drawn true to time. Each clip is drawn twice:
the range as marked, and around it the keyframe-snapped range that the export copies
(docs/decisions/0006).

The playhead is a box on the ruler holding the current time, with a thin line under it
through the lanes. Mouse: click or drag to seek (``scrubbed``); in the ruler band that
always seeks, even over clips. Clicking a clip also selects it. Dragging the edge of a
clip's marked range moves its In or Out (``edgeDragged``). Wheel zooms around the
pointer, Shift+wheel (or a horizontal wheel) pans, and so does a middle- or right-drag,
as on the picture.

Marks of events are ticks at the bottom, in layers (``MarkLayer``): the referee's
whistles (the video's whistles file) in orange, the long ones (ends of halves) taller;
other whistle-like sounds faint and only with ``show_all_whistles``; and whatever layers
the window adds (``set_layers``: team marks, point events by type). Collapsed (the
default), all layers share one lane; expanded (the triangle at the lane's left, or
``set_expanded``), each layer has a lane of its own with its name. Hovering a tick shows
what it is, clicking it seeks there.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from openpitch.core.video import FrameIndex

RULER_H = 30
#: The playhead's colour (its box on the ruler and its line).
PLAYHEAD_COLOR = "#d9534f"
CLIP_LANE_H = 26
KEY_LANE_H = 10
WHISTLE_LANE_H = 12
#: Height of a layer's lane when the marks are expanded.
LAYER_H = 18
#: The disclosure triangle's width at the left of the marks.
TOGGLE_W = 16
#: How close (pixels) the pointer must be to a whistle tick to hover or click it.
WHISTLE_GRAB = 4.0
WHISTLE_COLOR = "#e8730c"
#: Keyframe ticks are drawn only when they are at least this far apart (pixels).
MIN_KEY_SPACING = 4.0
#: Smallest visible span (seconds).
MIN_SPAN = 1.0
#: How close (pixels) the pointer must be to a clip edge to drag it.
EDGE_GRAB = 5.0
#: A right-drag shorter than this (pixels) is a click: the clip's menu, not a pan.
PAN_SLOP = 4.0

_STEPS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600]


def format_time(seconds: float, millis: bool = True) -> str:
    """``H:MM:SS.mmm`` (hours only when needed)."""
    sign = "-" if seconds < 0 else ""
    ms_total = round(abs(seconds) * 1000)
    s, ms = divmod(ms_total, 1000)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    text = f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
    return sign + (f"{text}.{ms:03d}" if millis else text)


def parse_position(text: str) -> tuple[str, float] | None:
    """A time or frame typed by a person: ``("time", seconds)`` for ``1:02:03.5``,
    ``10:00.90`` or ``95.5``; ``("frame", n)`` for ``f36018`` or ``#36018``; None if it
    is neither."""
    text = text.strip().replace(",", ".")
    if text[:1].lower() in ("f", "#"):
        digits = text[1:].strip()
        return ("frame", float(int(digits))) if digits.isdigit() else None
    parts = text.split(":")
    if not 1 <= len(parts) <= 3:
        return None
    try:
        values = [float(v) for v in parts]
    except ValueError:
        return None
    if any(v < 0 for v in values) or any(v >= 60 for v in values[1:]):
        return None
    seconds = 0.0
    for v in values:
        seconds = seconds * 60 + v
    return ("time", seconds)


def tick_step(span: float, width: float, min_px: float = 70.0) -> float:
    """The smallest step in ``_STEPS`` that keeps labels ``min_px`` apart."""
    for step in _STEPS:
        if step / span * width >= min_px:
            return step
    return _STEPS[-1]


@dataclass(frozen=True)
class ClipMark:
    """A clip as the timeline draws it: frames, half-open."""

    id: str
    start: int
    end: int
    snapped_start: int
    snapped_end: int
    #: Playing time (an annotations ``period``) rather than a clip.
    period: bool = False
    #: A machine suggestion nobody reviewed yet: drawn hatched.
    suggested: bool = False
    #: Frames of the keyframes of its camera path (docs/decisions/0016), drawn as small
    #: marks inside the clip; hollow while the path is a suggestion.
    keys: tuple[int, ...] = ()
    path_suggested: bool = False
    #: Drawn on the bar where it fits (its title, "Game 2", "Clip 3").
    label: str = ""
    #: What hovering the bar shows (In, Out, length, what the export makes of it).
    tip: str = ""


@dataclass(frozen=True)
class WhistleMark:
    """A whistle as the timeline draws it."""

    #: Start, seconds from the first frame (the timeline's x), and length (s).
    t: float
    seconds: float
    pitch: float
    peak: float
    referee: bool
    #: Long enough to end a half: drawn taller.
    tall: bool = False

    def describe(self) -> str:
        who = "referee whistle" if self.referee else "whistle-like sound (not the referee's)"
        return (
            f"{format_time(self.t)}: {who}, {self.seconds:.2f} s, {self.pitch:.0f} Hz,"
            f" {self.peak:.0f} dB"
        )


@dataclass(frozen=True)
class LayerMark:
    """A tick in a mark layer."""

    #: Start, seconds from the first frame, and length (s; 0: a point).
    t: float
    seconds: float = 0.0
    #: What hovering it shows.
    text: str = ""
    #: Drawn full height (else about half).
    tall: bool = False
    #: Its own colour (``#rrggbb``), else the layer's.
    color: str | None = None
    #: What it was made from (a ``WhistleMark``, an event), for callers.
    source: object = None


@dataclass(frozen=True)
class MarkLayer:
    """A type of event marks, one lane of its own when expanded."""

    key: str
    name: str
    #: ``#rrggbb``; None: the palette's mid colour.
    color: str | None
    marks: tuple[LayerMark, ...] = ()
    #: Drawn faint and short (sounds that are probably not the referee's).
    faint: bool = False


class Timeline(QWidget):
    #: (frame, dragging): seek there; ``dragging`` is true while the button is held.
    scrubbed = Signal(int, bool)
    clipClicked = Signal(str)
    #: Ctrl+click on a clip: add it to the selection, or take it out.
    clipToggled = Signal(str)
    #: (clip id, "in" or "out", position 0 .. n, final): an edge dragged to a boundary
    #: position (In: the first frame, Out: one past the last); final on release.
    edgeDragged = Signal(str, str, int, bool)
    #: The mark layers were expanded (True) or collapsed into one lane.
    layersToggled = Signal(bool)
    #: A clip's bar was double-clicked: rename it.
    clipDoubleClicked = Signal(str)
    #: (clip id, global position): a right click on a clip's bar, without dragging.
    clipMenuRequested = Signal(str, QPoint)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)  # for the edge cursor
        self.index: FrameIndex | None = None
        self._times = np.zeros(1)  # seconds from the first frame, one per frame + end
        self.duration = 0.0
        self.view = (0.0, 1.0)
        self.playhead = 0
        self.pending_in: int | None = None
        self.clips: list[ClipMark] = []
        self.selected: str | None = None
        #: Every selected clip (Ctrl+click selects several), ``selected`` among them.
        self.selection: frozenset[str] = frozenset()
        self.whistles: list[WhistleMark] = []
        self.show_all_whistles = False
        #: Layers besides the whistles' (``set_layers``).
        self.extra_layers: list[MarkLayer] = []
        self.expanded = False
        self._resize()
        self._dragging = False
        self._edge_drag: tuple[str, str] | None = None
        #: A middle- or right-drag panning the view: the button, the pointer's x and
        #: the view's start when it began.
        self._pan: tuple[Qt.MouseButton, float, float] | None = None

    # -- model ------------------------------------------------------------------------

    def set_index(self, index: FrameIndex | None) -> None:
        self.index = index
        if index is None:
            self._times = np.zeros(1)
            self.duration = 0.0
        else:
            bounds = np.append(index.pts, index.end_pts).astype(np.int64) - int(index.pts[0])
            self._times = bounds * float(index.time_base)
            self.duration = float(self._times[-1])
        self.view = (0.0, max(self.duration, MIN_SPAN))
        self.playhead = 0
        self.pending_in = None
        self.clips = []
        self.selected = None
        self.whistles = []
        self.extra_layers = []
        self._resize()
        self.update()

    def set_whistles(self, whistles: list[WhistleMark], show_all: bool | None = None) -> None:
        self.whistles = sorted(whistles, key=lambda w: w.t)
        if show_all is not None:
            self.show_all_whistles = show_all
        self._resize()
        self.update()

    def set_layers(self, layers: list[MarkLayer]) -> None:
        """The mark layers besides the whistles' (empty ones are not drawn)."""
        self.extra_layers = layers
        self._resize()
        self.update()

    def set_expanded(self, expanded: bool) -> None:
        if expanded != self.expanded:
            self.expanded = expanded
            self._resize()
            self.update()
            self.layersToggled.emit(expanded)

    @property
    def layers(self) -> list[MarkLayer]:
        """The layers with marks, whistles first."""
        referee = tuple(
            LayerMark(w.t, w.seconds, w.describe(), w.tall, None, w)
            for w in self.whistles
            if w.referee
        )
        others = tuple(
            LayerMark(w.t, w.seconds, w.describe(), False, None, w)
            for w in self.whistles
            if not w.referee
        )
        layers = [MarkLayer("whistles", "Referee whistles", WHISTLE_COLOR, referee)]
        if self.show_all_whistles:
            layers.append(MarkLayer("sounds", "Whistle-like sounds", None, others, faint=True))
        return [layer for layer in [*layers, *self.extra_layers] if layer.marks]

    def _lanes(self) -> list[list[MarkLayer]]:
        """The layers drawn in each lane: all in one, or one each when expanded."""
        layers = self.layers
        if self.expanded:
            return [[layer] for layer in layers] or [[]]
        return [layers]

    def _lane_h(self) -> float:
        return LAYER_H if self.expanded else WHISTLE_LANE_H

    def _height(self) -> int:
        return int(self.whistle_top + len(self._lanes()) * self._lane_h() + 4)

    def _resize(self) -> None:
        self.setFixedHeight(self._height())

    @property
    def shown_whistles(self) -> list[WhistleMark]:
        return [w for w in self.whistles if w.referee or self.show_all_whistles]

    def set_playhead(self, frame: int) -> None:
        if frame != self.playhead:
            self.playhead = frame
            self.ensure_visible(frame)
            self.update()

    def set_clips(self, clips: list[ClipMark], selected: str | None, selection=None) -> None:
        """``selection``: every selected clip id (default: ``selected`` alone)."""
        self.clips = clips
        self.selected = selected
        self.selection = frozenset(selection or ()) | ({selected} if selected else set())
        self.update()

    def set_pending_in(self, frame: int | None) -> None:
        self.pending_in = frame
        self.update()

    def time_of(self, frame: int) -> float:
        return float(self._times[frame])

    def frame_at_time(self, t: float) -> int:
        """Frame on screen at ``t`` (clamped to the stream)."""
        n = len(self._times) - 1
        i = int(np.searchsorted(self._times, t, side="right")) - 1
        return max(0, min(i, n - 1))

    # -- view -------------------------------------------------------------------------

    @property
    def span(self) -> float:
        return self.view[1] - self.view[0]

    def x_of(self, t: float) -> float:
        return (t - self.view[0]) / self.span * self.width()

    def t_of(self, x: float) -> float:
        return self.view[0] + x / max(1, self.width()) * self.span

    def set_view(self, start: float, span: float) -> None:
        total = max(self.duration, MIN_SPAN)
        span = min(max(span, MIN_SPAN), total)
        start = min(max(start, 0.0), total - span)
        self.view = (start, start + span)
        self.update()

    def zoom(self, factor: float, around: float | None = None) -> None:
        """``factor`` > 1 zooms in, around time ``around`` (default: the playhead)."""
        if around is None:
            around = self.time_of(self.playhead)
        rel = (around - self.view[0]) / self.span
        span = self.span / factor
        self.set_view(around - rel * span, span)

    def fit(self) -> None:
        self.set_view(0.0, max(self.duration, MIN_SPAN))

    def ensure_visible(self, frame: int) -> None:
        """Page the view when the playhead leaves it (keeps the view stable otherwise)."""
        t = self.time_of(frame)
        if not self.view[0] <= t <= self.view[1]:
            self.set_view(t - 0.1 * self.span, self.span)

    # -- input ------------------------------------------------------------------------

    def _seek_to(self, x: float, dragging: bool) -> None:
        if self.index is None:
            return
        frame = self.frame_at_time(self.t_of(x))
        self.scrubbed.emit(frame, dragging)

    def _clip_at(self, pos: QPointF) -> str | None:
        if not RULER_H <= pos.y() < RULER_H + CLIP_LANE_H:
            return None
        t = self.t_of(pos.x())
        for clip in reversed(self.clips):
            if self.time_of(clip.snapped_start) <= t < self.time_of(clip.snapped_end):
                return clip.id
        return None

    @property
    def whistle_top(self) -> float:
        """The top of the marks' lanes."""
        return RULER_H + CLIP_LANE_H + KEY_LANE_H + 4

    def _lane_at(self, y: float) -> int | None:
        n, top = len(self._lanes()), self.whistle_top
        if not top - 2 <= y <= top + n * self._lane_h() + 2:
            return None
        return min(max(0, int((y - top) // self._lane_h())), n - 1)

    def on_toggle(self, pos: QPointF) -> bool:
        """Whether ``pos`` is on the triangle that expands or collapses the layers."""
        return pos.x() < TOGGLE_W and self._lane_at(pos.y()) == 0

    def mark_at(self, pos: QPointF) -> LayerMark | None:
        """The mark under ``pos`` (the nearest one within ``WHISTLE_GRAB``; strong ones
        win over faint ones)."""
        lane = self._lane_at(pos.y())
        if lane is None:
            return None
        best, best_d, best_faint = None, WHISTLE_GRAB, True
        for layer in self._lanes()[lane]:
            for m in layer.marks:
                x0, x1 = self.x_of(m.t), self.x_of(m.t + m.seconds)
                d = 0.0 if x0 <= pos.x() <= x1 else min(abs(pos.x() - x0), abs(pos.x() - x1))
                if d <= best_d and (best is None or d < best_d or (best_faint and not layer.faint)):
                    best, best_d, best_faint = m, d, layer.faint
        return best

    def whistle_at(self, pos: QPointF) -> WhistleMark | None:
        """The whistle tick under ``pos``, if the mark there is a whistle."""
        mark = self.mark_at(pos)
        return mark.source if mark is not None and isinstance(mark.source, WhistleMark) else None

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            pos = QPointF(event.pos())
            mark = self.mark_at(pos)
            text = mark.text if mark is not None else None
            if text is None:
                clip = self._clip_at(pos)
                mark = next((c for c in self.clips if c.id == clip), None)
                text = mark.tip if mark is not None and mark.tip else None
            if text is None and self.on_toggle(pos):
                text = (
                    "Collapse the marks into one lane"
                    if self.expanded
                    else ("Expand the marks: a lane per type")
                )
            if text:
                QToolTip.showText(event.globalPos(), text, self)
            else:
                QToolTip.hideText()
                event.ignore()
            return True
        return super().event(event)

    def edge_at(self, pos: QPointF) -> tuple[str, str] | None:
        """``(clip id, "in" | "out")`` of a marked clip edge under ``pos``; the selected
        clip wins where edges overlap."""
        if not RULER_H <= pos.y() < RULER_H + CLIP_LANE_H:
            return None
        clips = sorted(self.clips, key=lambda c: c.id == self.selected, reverse=True)
        for clip in clips:
            for edge, frame in (("in", clip.start), ("out", clip.end)):
                if abs(self.x_of(self.time_of(frame)) - pos.x()) <= EDGE_GRAB:
                    return clip.id, edge
        return None

    def _boundary_at(self, x: float) -> int:
        """The frame boundary (0 .. n) nearest to ``x``."""
        t = self.t_of(x)
        i = int(np.searchsorted(self._times, t))
        candidates = [j for j in (i - 1, i) if 0 <= j < len(self._times)]
        return min(candidates, key=lambda j: abs(self._times[j] - t))

    def _drag_edge(self, x: float, final: bool) -> None:
        assert self._edge_drag is not None
        clip_id, edge = self._edge_drag
        self.edgeDragged.emit(clip_id, edge, self._boundary_at(x), final)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self.index is None:
            return
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._pan = (event.button(), event.position().x(), self.view[0])
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if event.position().y() < RULER_H:  # the ruler band (and the playhead's box)
            self._dragging = True
            self._seek_to(event.position().x(), True)
            return
        if self.on_toggle(event.position()):
            self.set_expanded(not self.expanded)
            return
        mark = self.mark_at(event.position())
        if mark is not None:
            self.scrubbed.emit(self.frame_at_time(mark.t), False)
            return
        edge = self.edge_at(event.position())
        if edge is not None:
            self.clipClicked.emit(edge[0])
            self._edge_drag = edge
            return
        clip = self._clip_at(event.position())
        if clip is not None and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.clipToggled.emit(clip)  # selects, without seeking
            return
        if clip is not None:
            self.clipClicked.emit(clip)
        self._dragging = True
        self._seek_to(event.position().x(), True)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pan is not None:
            _, x0, start = self._pan
            dx = event.position().x() - x0
            self.set_view(start - dx / max(1, self.width()) * self.span, self.span)
        elif self._edge_drag is not None:
            self._drag_edge(event.position().x(), False)
        elif self._dragging:
            self._seek_to(event.position().x(), True)
        else:
            on_edge = self.index is not None and self.edge_at(event.position()) is not None
            cursor = Qt.CursorShape.SizeHorCursor if on_edge else Qt.CursorShape.ArrowCursor
            self.setCursor(cursor)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._pan is not None and event.button() == self._pan[0]:
            button, x0, _ = self._pan
            self._pan = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            moved = abs(event.position().x() - x0) > PAN_SLOP
            if button == Qt.MouseButton.RightButton and not moved:
                clip = self._clip_at(event.position())
                if clip is not None:
                    pos = event.globalPosition().toPoint()
                    self.clipMenuRequested.emit(clip, pos)
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._edge_drag is not None:
            self._drag_edge(event.position().x(), True)
            self._edge_drag = None
        elif self._dragging:
            self._dragging = False
            self._seek_to(event.position().x(), False)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self.index is None:
            return
        clip = self._clip_at(event.position())
        if clip is not None and self.edge_at(event.position()) is None:
            self.clipDoubleClicked.emit(clip)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta()
        horizontal = delta.x() if delta.x() else 0
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier and not horizontal:
            horizontal = delta.y()
        if horizontal:
            self.set_view(self.view[0] - horizontal / 120 * 0.1 * self.span, self.span)
        elif delta.y():
            self.zoom(1.25 ** (delta.y() / 120), self.t_of(event.position().x()))
        event.accept()

    # -- painting ---------------------------------------------------------------------

    def _draw_label(self, p: QPainter, clip: ClipMark, inner: QRectF, color: QColor) -> None:
        """The clip's label on its bar, shortened with "…", where 3 letters fit."""
        if not clip.label:
            return
        font = QFont(self.font())
        font.setPointSizeF(max(7.0, font.pointSizeF() * 0.8))
        p.setFont(font)
        metrics = p.fontMetrics()
        visible = inner.intersected(QRectF(0, inner.top(), self.width(), inner.height()))
        room = visible.width() - 6
        if room < metrics.horizontalAdvance("Cl…"):
            return
        text = metrics.elidedText(clip.label, Qt.TextElideMode.ElideRight, int(room))
        p.setPen(QPen(color))
        p.drawText(
            visible.adjusted(3, 0, -3, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            text,
        )

    def _draw_keys(self, p: QPainter, clip: ClipMark, inner: QRectF) -> None:
        """The camera path's keyframes: small triangles on the clip's lower edge."""
        if not clip.keys:
            return
        mark = QColor("#ffffff")
        p.setPen(QPen(QColor("#202020"), 1))
        p.setBrush(Qt.BrushStyle.NoBrush if clip.path_suggested else QBrush(mark))
        size = min(5.0, inner.height() / 2)
        bottom = inner.bottom()
        for frame in clip.keys:
            x = self.x_of(self.time_of(min(frame, len(self._times) - 1)))
            if not inner.left() - 1 <= x <= inner.right() + 1:
                continue
            tip, left, right = (x, bottom - size), (x - size, bottom), (x + size, bottom)
            p.drawPolygon(QPolygonF([QPointF(*tip), QPointF(*left), QPointF(*right)]))
        p.setBrush(Qt.BrushStyle.NoBrush)

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        pal = self.palette()
        width, height = self.width(), self.height()
        p.fillRect(self.rect(), pal.base())
        p.fillRect(QRectF(0, 0, width, RULER_H), pal.window().color().darker(118))
        if self.index is None:
            return
        text = pal.text().color()

        # Ruler.
        font = QFont(self.font())
        font.setPointSizeF(max(7.0, font.pointSizeF() * 0.85))
        p.setFont(font)
        step = tick_step(self.span, width)
        millis = step < 1
        t = math.floor(self.view[0] / step) * step
        p.setPen(QPen(text, 1))
        while t <= self.view[1]:
            x = self.x_of(t)
            p.drawLine(QPointF(x, RULER_H - 6), QPointF(x, RULER_H))
            label = format_time(t, millis)
            if not millis:
                label = label.split(".")[0]
            p.drawText(QPointF(x + 3, RULER_H - 8), label)
            t += step
        minor = step / 5
        t = math.floor(self.view[0] / minor) * minor
        while t <= self.view[1]:
            x = self.x_of(t)
            p.drawLine(QPointF(x, RULER_H - 3), QPointF(x, RULER_H))
            t += minor

        # Keyframes, when zoomed in enough to tell them apart.
        keys = self.index.keyframes
        key_top = RULER_H + CLIP_LANE_H + 2
        if len(keys) > 1:
            spacing = (self.duration / len(keys)) / self.span * width
            if spacing >= MIN_KEY_SPACING:
                lo = int(np.searchsorted(self._times[keys], self.view[0])) - 1
                hi = int(np.searchsorted(self._times[keys], self.view[1])) + 1
                p.setPen(QPen(pal.mid().color(), 1))
                for k in keys[max(0, lo) : hi]:
                    x = self.x_of(self.time_of(int(k)))
                    p.drawLine(QPointF(x, key_top), QPointF(x, key_top + KEY_LANE_H))

        # Outside the playing time, if any is marked: shaded.
        periods = [c for c in self.clips if c.period]
        if periods:
            shade = QColor(0, 0, 0, 40)
            edges = [0.0]
            for c in sorted(periods, key=lambda c: c.start):
                edges += [self.x_of(self.time_of(c.start)), self.x_of(self.time_of(c.end))]
            edges.append(float(width))
            for x0, x1 in zip(edges[::2], edges[1::2], strict=True):
                if x1 > x0:
                    p.fillRect(QRectF(x0, RULER_H, x1 - x0, height - RULER_H), shade)

        # Clips: snapped range (what is exported) behind the marked range.
        highlight = pal.highlight().color()
        lane = QRectF(0, RULER_H + 2, width, CLIP_LANE_H - 4)
        for clip in self.clips:
            selected = clip.id in self.selection
            base = QColor("#3fa34d") if clip.period else QColor("#4a90d9")
            color = QColor(highlight if selected else base)
            snapped = QColor(color)
            snapped.setAlpha(70)
            x0, x1 = (
                self.x_of(self.time_of(clip.snapped_start)),
                self.x_of(self.time_of(clip.snapped_end)),
            )
            p.fillRect(QRectF(x0, lane.top(), max(1.0, x1 - x0), lane.height()), snapped)
            x0, x1 = self.x_of(self.time_of(clip.start)), self.x_of(self.time_of(clip.end))
            inner = QRectF(x0, lane.top() + 4, max(1.0, x1 - x0), lane.height() - 8)
            if clip.suggested:
                p.fillRect(inner, QBrush(color, Qt.BrushStyle.BDiagPattern))
                p.setPen(QPen(color, 1, Qt.PenStyle.DashLine))
                p.drawRect(inner)
            else:
                p.fillRect(inner, color)
            if selected:
                p.setPen(QPen(text, 1))
                p.drawRect(inner)
            tall = QRectF(inner.left(), lane.top(), inner.width(), lane.height())
            self._draw_label(p, clip, tall, text if clip.suggested else QColor("#ffffff"))
            self._draw_keys(p, clip, inner)

        self._draw_marks(p)

        if self.pending_in is not None:
            x = self.x_of(self.time_of(self.pending_in))
            p.setPen(QPen(QColor("#2e9d4f"), 2))
            p.drawLine(QPointF(x, RULER_H), QPointF(x, height))
            p.drawText(QPointF(x + 3, RULER_H + CLIP_LANE_H - 6), "In")

        self._draw_playhead(p, height)

    def _draw_marks(self, p: QPainter) -> None:
        """The mark lanes: ticks per layer, faint layers under strong ones; expanded,
        each lane's name at its left, under the ticks so none is hidden; the disclosure
        triangle at the first lane's."""
        pal = self.palette()
        lane_h = self._lane_h()
        top = self.whistle_top
        for i, lane in enumerate(self._lanes()):
            y = top + i * lane_h
            if self.expanded and i % 2:
                band = QColor(pal.text().color())
                band.setAlpha(12)
                p.fillRect(QRectF(0, y, self.width(), lane_h), band)
            if self.expanded:
                name = lane[0].name if lane else "No marks"
                font = QFont(self.font())
                font.setPointSizeF(max(7.0, font.pointSizeF() * 0.8))
                p.setFont(font)
                width = p.fontMetrics().horizontalAdvance(name) + 8
                back = QColor(pal.base().color())
                back.setAlpha(190)
                p.fillRect(QRectF(TOGGLE_W, y + 1, width, lane_h - 2), back)
                faint = QColor(pal.text().color())
                faint.setAlpha(170)
                p.setPen(QPen(faint))
                p.drawText(
                    QRectF(TOGGLE_W + 4, y, width, lane_h),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    name,
                )
            for layer in sorted(lane, key=lambda la: not la.faint):
                times = [m.t for m in layer.marks]
                lo = int(np.searchsorted(times, self.view[0] - 5.0))
                for m in layer.marks[lo:]:
                    if m.t > self.view[1]:
                        break
                    if layer.faint:
                        color = QColor(pal.mid().color())
                        color.setAlpha(140)
                        h = lane_h * 0.4
                    else:
                        color = QColor(m.color or layer.color or pal.mid().color().name())
                        h = lane_h if m.tall else lane_h * 0.55
                    x0, x1 = self.x_of(m.t), self.x_of(m.t + m.seconds)
                    p.fillRect(QRectF(x0, y + lane_h - h, max(3.0, x1 - x0), h), color)
        # The triangle: pointing right when collapsed, down when expanded.
        back = QColor(pal.base().color())
        back.setAlpha(200)
        p.fillRect(QRectF(0, top, TOGGLE_W, lane_h), back)
        cx, cy, r = TOGGLE_W / 2, top + lane_h / 2, min(4.5, lane_h / 2 - 1)
        if self.expanded:
            points = [(cx - r, cy - r / 2), (cx + r, cy - r / 2), (cx, cy + r * 0.7)]
        else:
            points = [(cx - r / 2, cy - r), (cx - r / 2, cy + r), (cx + r * 0.7, cy)]
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(pal.text().color()))
        p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in points]))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)

    def _draw_playhead(self, p: QPainter, height: float) -> None:
        """A thin line through the lanes at the frame on screen (which spans [start,
        next start)), under a box on the ruler with the current time in it."""
        x = self.x_of(self.time_of(self.playhead))
        color = QColor(PLAYHEAD_COLOR)
        p.setPen(QPen(color, 1.5))
        p.drawLine(QPointF(x, RULER_H), QPointF(x, height))
        font = QFont(self.font())
        font.setPointSizeF(max(7.0, font.pointSizeF() * 0.85))
        font.setBold(True)
        p.setFont(font)
        label = format_time(self.time_of(self.playhead))
        metrics = p.fontMetrics()
        box_w = metrics.horizontalAdvance(label) + 10
        box_h = min(RULER_H - 6, metrics.height() + 4)
        left = min(max(0.0, x - box_w / 2), max(0.0, self.width() - box_w))
        box = QRectF(left, (RULER_H - box_h) / 2, box_w, box_h)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(color))
        p.drawRoundedRect(box, 4, 4)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#ffffff")))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, label)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, False)
