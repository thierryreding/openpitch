# SPDX-License-Identifier: GPL-3.0-or-later
"""The Studio main window: preview, transport, timeline, clips and clip export.

Clips are events with a time span in the video's annotations file
(docs/decisions/0005), written as soon as they change. They are stored as marked; the
timeline and the clip list also show the keyframe-snapped range that the export copies
(docs/decisions/0006). Export runs as a job in a worker process (``openpitch.core.jobs``).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QImage,
    QKeySequence,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPolygonF,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QSplitter,
    QStyle,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from openpitch.core.detect.run import detect_video
from openpitch.core.jobs import Job
from openpitch.core.motion import apply as map_points
from openpitch.core.motion import map_boxes
from openpitch.core.pitch import PitchArea
from openpitch.core.schema.analysis import DEFAULT_VIEW, Analysis, Detection
from openpitch.core.schema.annotations import (
    PERIOD,
    Annotations,
    AnnotationsError,
    CameraKey,
    Event,
    open_for_video,
    periods,
)
from openpitch.core.schema.labels import BALL, SPARE, Labels
from openpitch.core.stitch.camerapath import PathCurve, fits, key_near, layout_id
from openpitch.core.stitch.camerapath import with_key as path_with_key
from openpitch.core.stitch.camerapath import without_key as path_without_key
from openpitch.core.stitch.sync import SyncResult, sync_videos
from openpitch.core.track.run import UNTRACKED, track_analysis
from openpitch.core.video import FrameIndex, plan_clip, snap_frames
from openpitch.core.video.clip import ClipRequest, export_clips, unique_outputs
from openpitch.core.video.proxy import camera_original, make_proxy
from openpitch.studio.drag import PointDrag
from openpitch.studio.feedback import WaitLabel, first_reason, set_available
from openpitch.studio.frames import FrameServer, OpenedVideo, Shown
from openpitch.studio.labeling import BallLabeler
from openpitch.studio.overlay import AnalysisLoader, Overlay
from openpitch.studio.pitchcal import PitchTools
from openpitch.studio.recent import Recent
from openpitch.studio.second import SecondCamera, camera_name, describe_sync
from openpitch.studio.shape import ShapeTools
from openpitch.studio.teams import TeamTools
from openpitch.studio.timeline import (
    ClipMark,
    LayerMark,
    MarkLayer,
    Timeline,
    WhistleMark,
    format_time,
    parse_position,
)
from openpitch.studio.virtual import VirtualCamera
from openpitch.studio.watch import DiskWatch
from openpitch.studio.zoom import KEY_STEP, WHEEL_STEP, Zoom

VIDEO_FILTER = "Videos (*.mp4 *.MP4 *.m4v *.mov *.MOV *.mkv *.LRF *.lrf);;All files (*)"
STITCH_FILTER = "Stitch files (*.stitch.json);;All files (*)"
#: Nudge of the second camera by hand (s), besides one of its frames.
NUDGE_SECONDS = 0.1
#: Playback timer period (ms). The frame shown follows the wall clock, so a slow
#: decoder drops frames instead of slowing down.
PLAY_TICK_MS = 10
#: With a proxy, the exact frame of the original is decoded once the user has stayed on
#: a frame this long (ms).
EXACT_AFTER_MS = 200
#: Playback never runs further ahead of the frame on screen than this (seconds). A
#: decoder slower than real time then plays slower instead of seeking (a seek costs
#: more than decoding on, so skipping ahead would make it fall further behind), and
#: shows every frame it decodes.
MAX_PLAY_LAG = 0.25
#: What Track players does; its tooltip adds why it is unavailable, when it is.
TRACK_ABOUT = (
    "Follow the players of a detection run from frame to frame, on the CPU, and choose the ball"
)
#: Ball candidates of a detection run without ball selection shown from this score.
BALL_SHOW_CONF = 0.25
#: Slow-downs in one playback before Studio suggests a proxy.
SLOW_HINT_AFTER = 20


class VideoView(QWidget):
    """Shows the current preview frame, scaled to fit, with its aspect ratio, the
    detections and the pitch area. While the pitch area is drawn (``area_draft`` is
    not None), clicks are emitted as ``areaClicked`` in source pixels. While it is
    edited (``editing_area``), its points can be dragged, inserted on an edge
    (double-click) and deleted (right-click, or Delete over a point); each change is
    emitted as ``areaEdited`` with all points in source pixels of the frame on screen.

    A ``zoomable`` view zooms (the wheel, about the pointer) and pans (middle- or
    right-drag, or left-drag when no tool is on) outside the virtual camera
    (``openpitch.studio.zoom``). Every mapping between widget and source pixels goes
    through ``_target``, the zoomed picture's rectangle. Zoomed in, the visible part of
    ``detail`` (the full-resolution frame on screen, when the window has it) is drawn
    instead of the preview."""

    #: Box colors by detection class.
    COLORS = {"ball": "#ffd400", "referee": "#ff40ff", "goalkeeper": "#ff8c00"}
    #: Smallest radius of the ring around the chosen ball (screen pixels).
    BALL_RING = 9.0
    DEFAULT_COLOR = "#00e5ff"
    AREA_COLOR = "#ffffff"
    #: A click this close (widget pixels) to the first point closes the pitch area.
    CLOSE_DISTANCE = 10.0

    #: (x, y) in source pixels.
    areaClicked = Signal(float, float)
    #: (x, y) in source pixels: a click while labeling the ball.
    labelClicked = Signal(float, float)
    #: The edited pitch area: its points in source pixels of the frame on screen.
    areaEdited = Signal(object)
    #: (x, y) in source pixels of the frame on screen: a click while calibrating.
    calibClicked = Signal(float, float)
    #: A calibration point dragged: its index in ``calib_marks``, (x, y) in source pixels
    #: of the frame on screen, and whether the drag ended (else it is still moving).
    calibDragged = Signal(int, float, float, bool)
    #: Virtual camera: the picture dragged by (dx, dy) of its own pixels, and zoomed in
    #: by wheel notches (negative: out).
    viewDragged = Signal(float, float)
    viewZoomed = Signal(float)
    #: The plain view's zoom or pan changed.
    zoomChanged = Signal()
    #: (x, y) in source pixels: a click while marking teams.
    teamClicked = Signal(float, float)
    #: How close (widget pixels) the pointer must be to a point or an edge to edit it.
    GRAB_DISTANCE = 8.0
    LABEL_COLOR = "#40ff40"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.image: QImage | None = None
        self.placeholder = "Open a video: File > Open (Ctrl+O), or drop a file here"
        self.setMinimumSize(320, 180)
        #: Size of the source video: detections are in its pixels.
        self.source_size: tuple[int, int] | None = None
        self.detections: list[Detection] = []
        #: Per detection: off the pitch (drawn faint and dashed).
        self.off_pitch: list[bool] = []
        #: Per detection: the colour of its team or role (None: unknown, the track's
        #: own colour), and whether clicks mark teams (``teamClicked``).
        self.team_colors: list[str | None] = []
        self.marking_teams = False
        #: Fixed spots ball selection left out (cones): ``(x, y, radius)`` in source
        #: pixels of the reference picture (mapped like the area), or None.
        self.fixed_spots: list[tuple[float, float, float]] | None = None
        #: The pitch area in source pixels, and the one being drawn.
        self.area: list[tuple[float, float]] | None = None
        self.area_draft: list[tuple[float, float]] | None = None
        #: The reference picture mapped to the frame on screen (camera motion), for
        #: drawing the area where it is in this frame; None: unmoved.
        self.area_warp: np.ndarray | None = None
        #: Editing the pitch area's points; the point dragged and the one under the
        #: pointer (indices), and the dragged point's position (widget).
        self.editing_area = False
        #: The point being dragged (``openpitch.studio.drag``): ``("area", index)`` or
        #: ``("calib", index)``; it keeps the point on the picture and auto-pans.
        self.drag = PointDrag(self.clamp_to_picture, self.pan_by, self._drag_view, self)
        self.drag.moved.connect(self._drag_moved)
        self.hover_point: int | None = None
        #: While labeling the ball: the label of the frame on screen and a caption.
        self.labeling = False
        #: Calibrating the pitch: clicks are emitted as ``calibClicked``; the projected
        #: pitch lines (polylines) and the clicked points with a label and where their
        #: landmark projects, all in source pixels of the frame on screen.
        self.calibrating = False
        self.pitch_lines: list[list[tuple[float, float]]] = []
        #: The lines of the field played on (docs/decisions/0024), drawn in their colour.
        self.field_lines: list[list[tuple[float, float]]] = []
        self.calib_marks: list = []
        self.ball_label: tuple[float, float, float, float] | None = None
        self.label_caption = ""
        #: The part of the picture shown, as fractions of its width (the seam view
        #: shows a half); a short text drawn in a corner (the camera's name).
        self.crop: tuple[float, float] = (0.0, 1.0)
        self.align = "center"
        self.caption = ""
        #: Where the whole picture is drawn (it may extend past the widget with a crop),
        #: and the part of the widget it is visible in.
        self._target: QRectF | None = None
        self._visible: QRectF | None = None
        self._hover: QPointF | None = None
        #: Showing a virtual camera (the picture is a view of the panorama): dragging
        #: pans it and the wheel zooms. ``area_map`` maps the pitch area's points
        #: (panorama source pixels) to the picture's pixels for drawing.
        self.virtual = False
        self.area_map = None
        self._pan_from: QPointF | None = None
        #: Zoom and pan of the plain view (not the virtual camera, not a cropped
        #: picture); the full-resolution frame on screen; a drag panning the zoomed
        #: view (its button and last position); the fitted picture's rectangle.
        self.zoomable = False
        self.zoom = Zoom()
        self.detail: QImage | None = None
        self._zoom_pan: tuple[Qt.MouseButton, QPointF] | None = None
        #: Labeling zoomed in: where the left button went down. Released there it labels
        #: the ball, dragged away it pans.
        self._label_press: QPointF | None = None
        self._cursor_before = None
        self._fit: QRectF | None = None
        self.setMouseTracking(True)

    def set_image(self, image: QImage | None) -> None:
        self.image = image
        self.update()

    def set_detail(self, image: QImage | None) -> None:
        """The full-resolution frame on screen (None: not decoded, or another frame)."""
        if image is not self.detail:
            self.detail = image
            self.update()

    def set_crop(self, crop: tuple[float, float], align: str = "center") -> None:
        """Show part of the picture (fractions of its width), placed in the middle of
        the widget or against its ``"left"`` or ``"right"`` edge."""
        if (crop, align) != (self.crop, self.align):
            self.crop, self.align = crop, align
            self.update()

    def set_caption(self, caption: str) -> None:
        if caption != self.caption:
            self.caption = caption
            self.update()

    def set_detections(
        self,
        detections: list[Detection],
        off_pitch: list[bool] | None = None,
        team_colors: list[str | None] | None = None,
    ):
        off = off_pitch if off_pitch is not None else [False] * len(detections)
        colors = team_colors if team_colors is not None else [None] * len(detections)
        if detections != self.detections or off != self.off_pitch or colors != self.team_colors:
            self.detections, self.off_pitch, self.team_colors = detections, off, colors
            self.update()

    # -- source pixels <-> widget ------------------------------------------------------

    def to_source(self, pos: QPointF) -> tuple[float, float] | None:
        """The source pixel under ``pos``, or None outside the picture."""
        t, size = self._target, self.source_size
        visible = self._visible
        if t is None or size is None or visible is None or not visible.contains(pos):
            return None
        return (
            (pos.x() - t.left()) * size[0] / t.width(),
            (pos.y() - t.top()) * size[1] / t.height(),
        )

    def _drag_view(self) -> QRectF | None:
        """Where dragging past the edge pans: the picture on screen, when zoomed in."""
        if not (self.zooms and self.zoom.zoomed) or self._target is None:
            return None
        if self._visible is None:
            return None
        return self._visible.intersected(self._target)

    def _dragged(self, kind: str) -> int | None:
        key = self.drag.key
        return key[1] if isinstance(key, tuple) and key[0] == kind else None

    def _drag_moved(self) -> None:
        i = self._dragged("calib")
        if i is not None and self.drag.pos is not None:
            point = self.to_source(self.drag.pos)
            if point is not None:
                self.calibDragged.emit(i, point[0], point[1], False)
        self.update()

    def calib_point_at(self, pos: QPointF) -> int | None:
        """The index of the calibration point under ``pos``, if any."""
        if self._target is None or self.source_size is None:
            return None
        best = None
        for i, (x, y, _, _) in enumerate(self.calib_marks):
            d = (self.to_widget(x, y) - pos).manhattanLength()
            if d <= self.GRAB_DISTANCE and (best is None or d < best[0]):
                best = (d, i)
        return None if best is None else best[1]

    def clamp_to_picture(self, pos: QPointF) -> QPointF:
        """``pos`` moved onto the part of the picture on screen, if it is off it: a
        point dragged past the edge stays on the edge."""
        t, visible = self._target, self._visible
        if t is None or visible is None:
            return pos
        area = visible.intersected(t)
        return QPointF(
            min(max(pos.x(), area.left()), area.right()),
            min(max(pos.y(), area.top()), area.bottom()),
        )

    def to_widget(self, x: float, y: float) -> QPointF:
        t, size = self._target, self.source_size
        assert t is not None and size is not None
        return QPointF(t.left() + x * t.width() / size[0], t.top() + y * t.height() / size[1])

    def frame_area(self) -> list[tuple[float, float]]:
        """The pitch area's points where they are in the frame on screen."""
        if not self.area:
            return []
        if self.area_warp is not None:
            return [(float(x), float(y)) for x, y in map_points(self.area_warp, self.area)]
        return list(self.area)

    def point_at(self, pos: QPointF) -> int | None:
        """The index of the area point under ``pos``, if any."""
        if self._target is None or self.source_size is None:
            return None
        best = None
        for i, (x, y) in enumerate(self.frame_area()):
            d = (self.to_widget(x, y) - pos).manhattanLength()
            if d <= self.GRAB_DISTANCE and (best is None or d < best[0]):
                best = (d, i)
        return None if best is None else best[1]

    def edge_at(self, pos: QPointF) -> int | None:
        """The index after which a point on the edge under ``pos`` would be inserted."""
        if self._target is None or self.source_size is None:
            return None
        points = [self.to_widget(x, y) for x, y in self.frame_area()]
        best = None
        for i, a in enumerate(points):
            b = points[(i + 1) % len(points)]
            d = b - a
            length2 = d.x() ** 2 + d.y() ** 2
            if length2 == 0:
                continue
            t = max(0.0, min(1.0, ((pos - a).x() * d.x() + (pos - a).y() * d.y()) / length2))
            near = a + d * t
            dist = ((pos - near).x() ** 2 + (pos - near).y() ** 2) ** 0.5
            if dist <= self.GRAB_DISTANCE and (best is None or dist < best[0]):
                best = (dist, i)
        return None if best is None else best[1]

    def delete_hovered_point(self) -> bool:
        """Delete the point under the pointer (keeping at least three)."""
        points = self.frame_area()
        i = self.hover_point
        if i is None or len(points) <= 3 or i >= len(points):
            return False
        del points[i]
        self.hover_point = None
        self.areaEdited.emit(points)
        return True

    # -- zoom ---------------------------------------------------------------------------

    def _size(self) -> tuple[int, int] | None:
        if self.source_size is not None:
            return self.source_size
        if self.image is not None and not self.image.isNull():
            return self.image.width(), self.image.height()
        return None

    @property
    def zooms(self) -> bool:
        """Whether zoom applies now: the plain, uncropped view of a picture."""
        return (
            self.zoomable
            and not self.virtual
            and self.crop == (0.0, 1.0)
            and self.image is not None
            and not self.image.isNull()
            and self._size() is not None
        )

    def _layout(self) -> None:
        """Where the picture goes: ``_fit`` (whole, fitted), ``_visible`` (the part of
        the widget it shows in) and ``_target`` (the whole picture, zoomed)."""
        if self.image is None or self.image.isNull():
            return
        w, h = self.width(), self.height()
        x0, x1 = self.crop
        iw, ih = self.image.width(), self.image.height()
        scale = min(w / ((x1 - x0) * iw), h / ih)
        dw, dh = (x1 - x0) * iw * scale, ih * scale
        left = {"left": 0.0, "right": w - dw}.get(self.align, (w - dw) / 2)
        visible = QRectF(left, (h - dh) / 2, dw, dh)
        # The whole picture's rectangle: source pixels map through it, crop or not.
        fit = QRectF(visible.left() - x0 * iw * scale, visible.top(), iw * scale, dh)
        self._fit, self._visible, self._target = fit, visible, fit
        size = self._size()
        if self.zooms and size is not None:
            self._target = QRectF(*self.zoom.target(_rect(fit), _rect(visible), size))

    def _zoom_args(self):
        self._layout()
        assert self._fit is not None and self._visible is not None
        return _rect(self._fit), _rect(self._visible), self._size()

    def _zoomed(self) -> None:
        self._layout()
        self.update()
        self.zoomChanged.emit()

    def zoom_by(self, step: float, pos: QPointF | None = None) -> bool:
        """Zoom in by ``step`` (out below 1) about ``pos`` (widget; None: the middle)."""
        if not self.zooms:
            return False
        fit, visible, size = self._zoom_args()
        if pos is None:
            pos = QRectF(*visible).center()
        if not self.zoom.zoom_at(fit, visible, size, (pos.x(), pos.y()), step):
            return False
        self._zoomed()
        return True

    def zoom_fit(self) -> None:
        if self.zoom.zoomed:
            self.zoom.reset()
            self._zoomed()

    def pan_by(self, dx: float, dy: float) -> None:
        """Move the zoomed picture by (dx, dy) widget pixels."""
        if self.zooms and self.zoom.zoomed:
            self.zoom.pan(*self._zoom_args(), dx, dy)
            self._zoomed()

    def center_on(self, x: float, y: float) -> None:
        """Show the source pixel (x, y) in the middle of the zoomed view."""
        if self.zooms and self.zoom.zoomed:
            self.zoom.center_on(*self._zoom_args(), x, y)
            self._zoomed()

    def wants_detail(self) -> bool:
        """Whether the preview is drawn larger than its own pixels: the full-resolution
        frame would show more."""
        size = self._size()
        if not self.zooms or not self.zoom.zoomed or self.image is None or size is None:
            return False
        self._layout()
        assert self._target is not None
        return size[0] > self.image.width() and self._target.width() > self.image.width()

    def paint_source(self) -> tuple[QImage, QRectF] | None:
        """The image drawn and the part of it that is visible, in its own pixels: the
        full-resolution frame when zoomed in and it is there, else the preview."""
        if self.image is None or self.image.isNull():
            return None
        self._layout()
        t, visible = self._target, self._visible
        assert t is not None and visible is not None
        image = self.image
        if self.detail is not None and self.zooms and self.zoom.zoomed:
            image = self.detail
        sx, sy = image.width() / t.width(), image.height() / t.height()
        return image, QRectF(
            (visible.left() - t.left()) * sx,
            (visible.top() - t.top()) * sy,
            visible.width() * sx,
            visible.height() * sy,
        )

    def _start_zoom_pan(self, event: QMouseEvent) -> bool:
        """Middle- or right-drag pans the zoomed view, and left-drag with no tool on."""
        if not self.zooms or not self.zoom.zoomed:
            return False
        button, pos = event.button(), event.position()
        if button == Qt.MouseButton.RightButton:
            if self.editing_area and self.point_at(pos) is not None:
                return False  # deletes the point
        elif button == Qt.MouseButton.LeftButton:
            if self.editing_area or self.labeling or self.calibrating:
                return False
            if self.area_draft is not None:
                return False
        elif button != Qt.MouseButton.MiddleButton:
            return False
        self._begin_zoom_pan(button, pos)
        return True

    def _begin_zoom_pan(self, button: Qt.MouseButton, pos: QPointF) -> None:
        self._zoom_pan = (button, pos)
        self._cursor_before = (
            self.cursor() if self.testAttribute(Qt.WidgetAttribute.WA_SetCursor) else None
        )
        self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self.editing_area and event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            if self.point_at(pos) is None:
                i = self.edge_at(pos)
                point = self.to_source(pos)
                if i is not None and point is not None:
                    points = self.frame_area()
                    points.insert(i + 1, point)
                    self.areaEdited.emit(points)
            return
        super().mouseDoubleClickEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._label_press is not None and event.button() == Qt.MouseButton.LeftButton:
            point = self.to_source(self._label_press)
            self._label_press = None
            if point is not None:
                if self.labeling:
                    self.labelClicked.emit(*point)
                elif self.calibrating:
                    self.calibClicked.emit(*point)
            return
        if self._zoom_pan is not None and event.button() == self._zoom_pan[0]:
            self._zoom_pan = None
            if self._cursor_before is not None:
                self.setCursor(self._cursor_before)
            else:
                self.unsetCursor()
            return
        if self._pan_from is not None and event.button() == Qt.MouseButton.LeftButton:
            self._pan_from = None
            self.unsetCursor()
            return
        if self.drag.active and event.button() == Qt.MouseButton.LeftButton:
            done = self.drag.finish(event.position())
            assert done is not None
            (kind, i), pos = done
            point = self.to_source(pos)
            if point is not None and kind == "area" and self.editing_area:
                points = self.frame_area()
                points[i] = point
                self.areaEdited.emit(points)
            elif point is not None and kind == "calib" and self.calibrating:
                self.calibDragged.emit(i, point[0], point[1], True)
            self.update()
            return
        super().mouseReleaseEvent(event)

    def closes_area(self, pos: QPointF) -> bool:
        """Whether a click at ``pos`` is on the first point of the area being drawn."""
        draft = self.area_draft
        if not draft or len(draft) < 3 or self._target is None:
            return False
        first = self.to_widget(*draft[0])
        return (first - pos).manhattanLength() <= self.CLOSE_DISTANCE

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self.virtual and event.button() == Qt.MouseButton.LeftButton:
            self._pan_from = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if self._start_zoom_pan(event):
            return
        if self.editing_area:
            i = self.point_at(event.position())
            if event.button() == Qt.MouseButton.LeftButton and i is not None:
                self.drag.start(("area", i), event.position())
            elif event.button() == Qt.MouseButton.RightButton and i is not None:
                self.hover_point = i
                self.delete_hovered_point()
            return
        if self.marking_teams and event.button() == Qt.MouseButton.LeftButton:
            point = self.to_source(event.position())
            if point is not None:
                self.teamClicked.emit(*point)
            return
        if self.calibrating and event.button() == Qt.MouseButton.LeftButton:
            i = self.calib_point_at(event.position())
            if i is not None:
                self.drag.start(("calib", i), event.position())
                return
        if (self.labeling or self.calibrating) and event.button() == Qt.MouseButton.LeftButton:
            if self.zooms and self.zoom.zoomed:
                self._label_press = event.position()  # a click labels, a drag pans
                return
            point = self.to_source(event.position())
            if point is not None:
                if self.labeling:
                    self.labelClicked.emit(*point)
                else:
                    self.calibClicked.emit(*point)
            return
        if self.area_draft is not None and event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            if self.closes_area(pos):
                x, y = self.area_draft[0]
                self.areaClicked.emit(x, y)
                return
            point = self.to_source(pos)
            if point is not None:
                self.areaClicked.emit(*point)
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pan_from is not None:
            pos = event.position()
            delta = pos - self._pan_from
            self._pan_from = pos
            t, image = self._target, self.image
            if t is not None and image is not None and t.width() > 0:
                scale = image.width() / t.width()  # picture pixels per widget pixel
                self.viewDragged.emit(delta.x() * scale, delta.y() * scale)
            return
        if self._label_press is not None:
            start = self._label_press
            if (event.position() - start).manhattanLength() < QApplication.startDragDistance():
                return
            # Dragged: a pan from where the button went down, and no label.
            self._label_press = None
            if self.labeling or self.calibrating:
                self._begin_zoom_pan(Qt.MouseButton.LeftButton, start)
        if self.drag.active:
            self.drag.move(event.position())
            return
        if self._zoom_pan is not None:
            button, last = self._zoom_pan
            pos = event.position()
            self._zoom_pan = (button, pos)
            self.pan_by(pos.x() - last.x(), pos.y() - last.y())
            return
        if self.area_draft is not None:
            self._hover = event.position()
            self.update()
        if self.calibrating and self._label_press is None and self._zoom_pan is None:
            if self.calib_point_at(event.position()) is not None:
                self.setCursor(Qt.CursorShape.SizeAllCursor)
            else:
                self.setCursor(Qt.CursorShape.CrossCursor)
        if self.editing_area:
            pos = event.position()
            self.hover_point = self.point_at(pos)
            if self.hover_point is not None:
                self.setCursor(Qt.CursorShape.SizeAllCursor)
            elif self.edge_at(pos) is not None:
                self.setCursor(Qt.CursorShape.CrossCursor)
            else:
                self.unsetCursor()
            self.update()
        super().mouseMoveEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.virtual:
            self.viewZoomed.emit(event.angleDelta().y() / 120)
            event.accept()
            return
        if self.zooms:
            notches = event.angleDelta().y() / 120
            if notches:
                self.zoom_by(WHEEL_STEP**notches, event.position())
            event.accept()
            return
        super().wheelEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("black"))
        if self.image is None or self.image.isNull():
            p.setPen(QColor("#aaaaaa"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.placeholder)
            self._paint_caption(p)
            return
        drawn = self.paint_source()
        assert drawn is not None
        image, part = drawn
        target, visible = self._target, self._visible
        assert target is not None and visible is not None
        # Zoomed far in, every pixel crisp: smoothing would blur the few pixels of a ball.
        if visible.width() < 2 * part.width():
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(visible, image, part)
        p.setClipRect(visible)
        if self.detections and self.source_size is not None:
            self._paint_detections(p, target)
        if self.source_size is not None and (self.area or self.area_draft is not None):
            self._paint_area(p)
        if self.source_size is not None and self.fixed_spots:
            self._paint_fixed_spots(p)
        if self.labeling and self.source_size is not None:
            self._paint_label(p, target)
        if (
            self.pitch_lines or self.field_lines or self.calib_marks
        ) and self.source_size is not None:
            self._paint_pitch(p)
        if self.zooms and self.zoom.zoomed:
            self._paint_zoom(p, visible)
        p.setClipping(False)
        self._paint_caption(p)

    def _paint_zoom(self, p: QPainter, visible: QRectF) -> None:
        """The zoom factor in the visible part's lower right corner."""
        text = self.zoom.describe()
        metrics = p.fontMetrics()
        box = QRectF(0, 0, metrics.horizontalAdvance(text) + 12, metrics.height() + 6)
        box.moveBottomRight(visible.bottomRight() - QPointF(6, 6))
        p.fillRect(box, QColor(0, 0, 0, 160))
        p.setPen(QColor("white"))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_caption(self, p: QPainter) -> None:
        if not self.caption:
            return
        box = p.fontMetrics().boundingRect(self.caption).adjusted(-4, -2, 4, 2)
        box.moveTopLeft(self.rect().topLeft() + QPointF(6, 6).toPoint())
        p.fillRect(box, QColor(0, 0, 0, 160))
        p.setPen(QColor("white"))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, self.caption)

    def _paint_label(self, p: QPainter, target: QRectF) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(self.LABEL_COLOR)
        if self.ball_label is not None:
            x1, y1, x2, y2 = self.ball_label
            a, b = self.to_widget(x1, y1), self.to_widget(x2, y2)
            center = (a + b) / 2
            radius = max(6.0, (b.x() - a.x()) / 2 + 3)
            p.setPen(QPen(color, 2.0))
            p.drawEllipse(center, radius, radius)
        if self.label_caption:
            metrics = p.fontMetrics()
            visible = self._visible if self._visible is not None else target
            box = QRectF(
                visible.left() + 6,
                visible.top() + 6,
                metrics.horizontalAdvance(self.label_caption) + 12,
                metrics.height() + 6,
            )
            p.fillRect(box, QColor(0, 0, 0, 160))
            p.setPen(color)
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, self.label_caption)

    PITCH_COLOR = "#ff40c0"
    FIELD_COLOR = "#30e0ff"

    def _paint_pitch(self, p: QPainter) -> None:
        """The pitch lines of the fitted camera, and the clicked points: a cross, its
        label, and a line to where its landmark projects (the error, on screen)."""
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(self.PITCH_COLOR)
        shadow = QColor(0, 0, 0, 140)
        for line in self.pitch_lines:
            poly = QPolygonF([self.to_widget(x, y) for x, y in line])
            p.setPen(QPen(shadow, 3.0))
            p.drawPolyline(poly)
            p.setPen(QPen(color, 1.5))
            p.drawPolyline(poly)
        field = QColor(self.FIELD_COLOR)
        for line in self.field_lines:
            poly = QPolygonF([self.to_widget(x, y) for x, y in line])
            p.setPen(QPen(shadow, 3.5))
            p.drawPolyline(poly)
            p.setPen(QPen(field, 2.0))
            p.drawPolyline(poly)
        mark = QColor("#ffd400")
        dragged = self._dragged("calib")
        for i, (x, y, label, target) in enumerate(self.calib_marks):
            c = self.to_widget(x, y)
            if i == dragged and self.drag.pos is not None:
                c = self.drag.pos
            if target is not None:
                t = self.to_widget(*target)
                p.setPen(QPen(color, 1.5))
                p.drawLine(c, t)
                p.drawEllipse(t, 2.5, 2.5)
            p.setPen(QPen(shadow, 3.0))
            p.drawLine(c - QPointF(6, 0), c + QPointF(6, 0))
            p.drawLine(c - QPointF(0, 6), c + QPointF(0, 6))
            p.setPen(QPen(mark, 1.5))
            p.drawLine(c - QPointF(6, 0), c + QPointF(6, 0))
            p.drawLine(c - QPointF(0, 6), c + QPointF(0, 6))
            p.drawText(c + QPointF(7, -5), label)

    FIXED_COLOR = "#ff6040"

    def set_fixed_spots(self, spots: list[tuple[float, float, float]] | None) -> None:
        if spots != self.fixed_spots:
            self.fixed_spots = spots
            self.update()

    def _paint_fixed_spots(self, p: QPainter) -> None:
        """Dashed rings at the fixed spots (cones), where they are in this frame."""
        assert self.fixed_spots is not None and self._target is not None
        if self.area_map is not None:
            return  # not drawn through the virtual camera
        points = [(x, y) for x, y, _ in self.fixed_spots]
        if self.area_warp is not None:
            points = [(float(x), float(y)) for x, y in map_points(self.area_warp, points)]
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(self.FIXED_COLOR), 1.5, Qt.PenStyle.DashLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        scale = self._target.width() / self.source_size[0]  # type: ignore[index]
        for (x, y), (_, _, r) in zip(points, self.fixed_spots, strict=True):
            radius = max(5.0, r * scale)
            p.drawEllipse(self.to_widget(x, y), radius, radius)

    def _paint_area(self, p: QPainter) -> None:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = QColor(self.AREA_COLOR)
        if self.area_draft is not None:
            points = [self.to_widget(x, y) for x, y in self.area_draft]
            p.setPen(QPen(color, 2.0))
            if len(points) > 1:
                p.drawPolyline(QPolygonF(points))
            if points and self._hover is not None:
                pen = QPen(color, 1.0, Qt.PenStyle.DashLine)
                p.setPen(pen)
                p.drawLine(points[-1], self._hover)
            p.setBrush(color)
            for i, point in enumerate(points):
                p.drawEllipse(point, 5.0 if i == 0 else 3.0, 5.0 if i == 0 else 3.0)
            p.setBrush(Qt.BrushStyle.NoBrush)
            return
        assert self.area is not None
        points = self.frame_area()
        if self.area_map is not None:
            points = self.area_map(points)
            if not points:
                return
        widget = [self.to_widget(x, y) for x, y in points]
        dragged = self._dragged("area")
        if dragged is not None and self.drag.pos is not None and dragged < len(widget):
            widget[dragged] = self.drag.pos
        outline = QPolygonF(widget)
        # A dark line under the light dashes: visible on grass and on bright footage.
        shadow = QColor("black")
        shadow.setAlphaF(0.5)
        p.setPen(QPen(shadow, 3.0))
        p.drawPolygon(outline)
        color.setAlphaF(0.85)
        p.setPen(QPen(color, 1.5, Qt.PenStyle.DashLine))
        p.drawPolygon(outline)
        if self.editing_area:
            p.setPen(QPen(shadow, 1.5))
            p.setBrush(QColor(self.AREA_COLOR))
            for i, point in enumerate(widget):
                r = 6.0 if i in (self.hover_point, self._dragged("area")) else 4.0
                p.drawEllipse(point, r, r)
            p.setBrush(Qt.BrushStyle.NoBrush)

    def _paint_detections(self, p: QPainter, target: QRectF) -> None:
        assert self.source_size is not None
        sx = target.width() / self.source_size[0]
        sy = target.height() / self.source_size[1]
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        teams = self.team_colors if len(self.team_colors) == len(self.detections) else []
        for k, (det, off) in enumerate(zip(self.detections, self.off_pitch, strict=True)):
            x1, y1, x2, y2 = det.bbox
            team = teams[k] if teams else None
            if team is not None:
                color = QColor(team)
            elif det.track_id is not None and det.cls != "ball":
                # Golden-ratio hues: neighbouring ids get clearly different colors.
                color = QColor.fromHsvF((det.track_id * 0.618034) % 1.0, 0.85, 1.0)
            else:
                color = QColor(self.COLORS.get(det.cls, self.DEFAULT_COLOR))
            color.setAlphaF(0.3 if off else 0.4 + 0.6 * min(1.0, det.conf))
            if det.cls == "ball" and det.track_id is not None:
                # The chosen ball is a few pixels wide on screen: a ring of at least
                # BALL_RING px around it, over a dark one, so it shows on grass and lines.
                center = QPointF(
                    target.left() + (x1 + x2) / 2 * sx, target.top() + (y1 + y2) / 2 * sy
                )
                r = max(self.BALL_RING, max((x2 - x1) * sx, (y2 - y1) * sy) / 2 + 4)
                shadow = QColor("black")
                shadow.setAlphaF(0.6)
                p.setPen(QPen(shadow, 4.0))
                p.drawEllipse(center, r, r)
                color.setAlphaF(1.0)
                pen = QPen(color, 2.0)
                if det.interpolated:
                    # Filled in across a gap, not detected: dashed (6 px on, 4 off), the
                    # dark ring showing through.
                    pen.setDashPattern([3.0, 2.0])
                p.setPen(pen)
                p.drawEllipse(center, r, r)
                continue
            width = 2.5 if team is not None else 1.5
            p.setPen(QPen(color, width, Qt.PenStyle.DotLine if off else Qt.PenStyle.SolidLine))
            p.drawRect(
                QRectF(
                    target.left() + x1 * sx, target.top() + y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy
                )
            )
            if det.track_id is not None and det.cls != "ball":
                p.drawText(
                    QPointF(target.left() + x1 * sx, target.top() + y1 * sy - 2), str(det.track_id)
                )


def _rect(r: QRectF) -> tuple[float, float, float, float]:
    return r.left(), r.top(), r.width(), r.height()


class ClipList(QTreeWidget):
    COLUMNS = ("Title", "In", "Out", "Length", "Exported")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setColumnCount(len(self.COLUMNS))
        self.setHeaderLabels(self.COLUMNS)
        self.setRootIsDecorated(False)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        # Keys belong to the transport (Space, arrows, I/O); editing a title still works.
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in range(1, len(self.COLUMNS)):
            self.header().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)

    def selected_ids(self) -> list[str]:
        return [item.data(0, Qt.ItemDataRole.UserRole) for item in self.selectedItems()]


@dataclass(frozen=True)
class LabelStop:
    """A ball label as the timeline shows it and the label jumps go to."""

    frame: int
    #: ``BALL_LABEL``, ``NO_BALL_LABEL``, ``NOT_BALL_LABEL`` or ``SPARE_LABEL``.
    kind: str
    #: ``manual`` or ``verified``.
    source: str


BALL_LABEL, NO_BALL_LABEL, NOT_BALL_LABEL, SPARE_LABEL = (
    "ball",
    "no ball",
    "not a ball",
    "spare ball",
)
#: The label layers: kind -> (layer name, colour).
LABEL_LAYERS = {
    BALL_LABEL: ("Ball labels", "#2fb84a"),
    NO_BALL_LABEL: ("No ball", "#5a5a5a"),
    NOT_BALL_LABEL: ("Not a ball", "#e03030"),
    SPARE_LABEL: ("Spare balls", "#ffc000"),
}

#: Colours of the point event layers, in turn.
EVENT_COLORS = ["#2a9d8f", "#e9c46a", "#f4a261", "#8ab17d", "#457b9d", "#e76f51"]


def _clip_events(annotations: Annotations | None) -> list[Event]:
    """Clips and periods (playing time), in time order."""
    if annotations is None:
        return []
    return sorted((e for e in annotations.events if e.is_span), key=lambda e: e.pts_start)


def _has_suggestion(event: Event) -> bool:
    """Whether an event, or its camera path, is a suggestion nobody reviewed."""
    return event.suggested or (event.camera_path is not None and event.camera_path.suggested)


def _exportable(annotations: Annotations | None) -> list[Event]:
    """What Export clips exports when nothing is selected: clips, not playing time."""
    return [e for e in _clip_events(annotations) if e.event_type != PERIOD]


def detection_unavailable() -> str | None:
    """Why Studio cannot detect here (None: it can): the capability check."""
    from openpitch.core.detect import available_backends

    reasons = available_backends()
    if any(reason is None for reason in reasons.values()):
        return None
    return "; ".join(f"{name}: {reason}" for name, reason in reasons.items())


class MainWindow(PitchTools, TeamTools, ShapeTools, QMainWindow):
    def __init__(self, hwaccel: str | None = "auto") -> None:
        super().__init__()
        self.hwaccel = hwaccel
        self.review = None  # the ball review dialog while it is open
        self.setWindowTitle("OpenPitch Studio")
        self.resize(1280, 860)
        self.setAcceptDrops(True)

        self.video: OpenedVideo | None = None
        self.annotations: Annotations | None = None
        #: The frame the user is on (requested); ``shown`` is what the preview shows.
        self.current = 0
        self.shown: int | None = None
        self.pending_in: int | None = None
        self.selected: str | None = None
        self.job: Job | None = None
        self._job_done = None  # called with the job's result
        self._job_failed = None  # called with the error, instead of a message box
        self._job_title = ""
        self._reopen_at = 0
        #: The video a data pack was unpacked for (once per video), and what to say.
        self._unpacked: Path | None = None
        self._unpacked_note: str | None = None
        self.use_proxy = True
        #: Extra keyword arguments for ``detect_video`` (tests pass a fake detector).
        #: Tiling and stride come from Analysis > Detection settings.
        self.detect_options: dict = {}
        #: Extra keyword arguments for ``playing_time`` (``whistle_spec``,
        #: ``referee_spec``; tests pass shorter halves).
        self.whistle_options: dict = {}
        #: The frame whose exact (original) image is on screen, if any.
        self._exact_for: int | None = None
        self._play_from: tuple[float, float] | None = None
        self._slowdowns = 0  # (wall clock, video time)

        self.server = FrameServer(hwaccel=hwaccel)
        self.server.opened.connect(self._opened)
        self.server.failed.connect(self._open_failed)
        # Bound methods, never lambdas: a lambda has no receiver, so Qt would call it on
        # the server's thread instead of queueing it to the UI thread.
        self.server.status.connect(self._server_status)
        self.server.frameReady.connect(self._frame_ready)
        self.server.start()
        # Decodes exact frames of the original while the preview shows a proxy, on a
        # thread of its own, so a slow 4K decode never holds up scrubbing.
        self.full = FrameServer(hwaccel=hwaccel, name="full")
        self.full.frameReady.connect(self._full_ready)
        self.full.status.connect(self._server_status)
        self.full.start()
        self.overlay: Overlay | None = None
        self.overlay_path: Path | None = None
        self.loader = AnalysisLoader()
        self.loader.loaded.connect(self._analysis_loaded)
        self.loader.failed.connect(self._analysis_failed)
        self.loader.loading.connect(self._analysis_loading)
        self.loader.found.connect(self._analyses_found)
        #: The analysis file being loaded, and the open video's detection run as found
        #: from the headers (content hash, path), before a large file has loaded.
        self._loading_analysis: Path | None = None
        self._found_detections: tuple[str, Path | None] | None = None
        self.loader.start()
        self.exact_timer = QTimer(self, singleShot=True, interval=EXACT_AFTER_MS)
        self.exact_timer.timeout.connect(self._request_exact)
        # Zoomed in, the frame at full resolution (the preview servers decode at most
        # PREVIEW_BOX), once the playhead and the view have rested, on a thread of its own.
        self.detail = FrameServer(hwaccel=hwaccel, name="detail", box=None)
        self.detail.frameReady.connect(self._detail_ready)
        self.detail.start()
        self.detail_timer = QTimer(self, singleShot=True, interval=EXACT_AFTER_MS)
        self.detail_timer.timeout.connect(self._request_detail)
        #: The video the detail server decodes, and the frame its image is of.
        self._detail_path: Path | None = None
        self._detail_for: int | None = None

        self.view = VideoView()
        self.view.zoomable = True
        self.view.zoomChanged.connect(self._zoom_changed)
        # The second camera of a rig, view only, next to the main picture.
        self.second = SecondCamera(hwaccel=hwaccel)
        self.second.opened.connect(self._second_opened)
        self.second.failed.connect(self._second_failed)
        self.second.frameShown.connect(self._second_frame)
        self.second_view = VideoView()
        self.second_view.hide()
        #: The second camera is drawn on the left of the main one.
        self.second_left = False
        self.seam_view = False
        self.pictures = QWidget()
        self.pictures_row = QHBoxLayout(self.pictures)
        self.pictures_row.setContentsMargins(0, 0, 0, 0)
        self.pictures_row.addWidget(self.view, 1)
        self.pictures_row.addWidget(self.second_view, 1)
        self.view.areaClicked.connect(self._area_clicked)
        self.view.areaEdited.connect(self._area_edited)
        self.view.labelClicked.connect(self._label_clicked)
        self.view.viewDragged.connect(self._view_dragged)
        self.view.viewZoomed.connect(self._view_zoomed)
        #: The panorama's virtual camera (None: the video is not a panorama), whether
        #: it is shown, and the decoded frame it views (the picture before the view).
        self.virtual: VirtualCamera | None = None
        self.virtual_on = False
        #: The overview was opened from the virtual camera (it goes back there).
        self._back_to_camera = False
        self._raw_image: QImage | None = None
        #: The camera paths of clips are followed while playing and scrubbing, except
        #: after the user moved the view by hand, until the next seek, play or keyframe.
        self._path_paused = False
        #: Curves of the clips' paths, by clip id, with the path they were made from.
        self._curves: dict[str, tuple[object, PathCurve]] = {}
        #: Clips whose path was found not to fit the panorama (warned once).
        self._path_warned: set[str] = set()
        # Drags and wheel steps come faster than views are made: one per event loop pass.
        self.view_timer = QTimer(self, singleShot=True, interval=0)
        self.view_timer.timeout.connect(self._view_changed)
        self.labeler: BallLabeler | None = None
        #: The video's labels file, read only for the timeline (None: there is none);
        #: while labeling, the labeler's is shown instead.
        self._labels: Labels | None = None
        #: The video's camera motion (``openpitch.core.schema.motion``), if measured.
        self.motion = None
        self.motion_path: Path | None = None
        #: The video's whistles file (``openpitch.core.schema.whistles``), if any.
        self.whistles = None
        self.whistles_path: Path | None = None
        self._pitch: PitchArea | None = None
        self.timeline = Timeline()
        self.timeline.scrubbed.connect(self._scrubbed)
        self.timeline.clipClicked.connect(self._select_clip)
        self.timeline.clipToggled.connect(self._toggle_clip)
        self.timeline.edgeDragged.connect(self._edge_dragged)
        self.timeline.layersToggled.connect(self._layers_toggled)
        self.timeline.clipDoubleClicked.connect(self._rename_clip_at)
        self.timeline.clipMenuRequested.connect(self._clip_menu)
        self.clip_list = ClipList()
        self.clip_list.itemSelectionChanged.connect(self._list_selection_changed)
        self.clip_list.itemChanged.connect(self._title_edited)

        self.time_label = QLabel("--:--.---")
        self.time_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.frame_label = QLabel("")
        self.view_label = QLabel("")
        #: The icon bar above the timeline: one button per Playback action (made with
        #: the menus, ``_make_transport``); the time on its left, the frame on its right.
        self.transport_bar = QHBoxLayout()
        self.transport_bar.setSpacing(2)
        self.play_button = QToolButton()

        transport = QGridLayout()
        transport.setContentsMargins(4, 2, 4, 2)
        transport.addWidget(self.time_label, 0, 0, Qt.AlignmentFlag.AlignLeft)
        transport.addLayout(self.transport_bar, 0, 1, Qt.AlignmentFlag.AlignCenter)
        labels = QHBoxLayout()
        labels.addWidget(self.view_label)
        labels.addWidget(self.frame_label)
        transport.addLayout(labels, 0, 2, Qt.AlignmentFlag.AlignRight)
        transport.setColumnStretch(0, 1)
        transport.setColumnStretch(2, 1)

        left = QWidget()
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.pictures, 1)
        column.addLayout(transport)
        column.addWidget(self.timeline)

        splitter = QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(self.clip_list)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([900, 480])
        self.setCentralWidget(splitter)

        self.play_timer = QTimer(self, interval=PLAY_TICK_MS)
        self.play_timer.timeout.connect(self._play_tick)
        self.job_timer = QTimer(self, interval=100)
        self.job_timer.timeout.connect(self._poll_job)
        # Job progress lives in the status bar, so Studio stays usable during long jobs.
        self.job_label = QLabel()
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setMaximumWidth(220)
        self.cancel_button = QToolButton()
        self.cancel_button.setText("Cancel")
        self.cancel_button.clicked.connect(self.cancel_job)
        for widget in (self.job_label, self.progress, self.cancel_button):
            self.statusBar().addPermanentWidget(widget)
            widget.hide()
        # What Studio waits for on threads of its own: an analysis file loading (a
        # match's is hundreds of MB and takes a while), the teams being sorted.
        self.waits = WaitLabel()
        self.statusBar().addPermanentWidget(self.waits)
        # Stays visible while clips are saved away from the video (docs/decisions/0011):
        # whoever copies the footage on must know the clips are not next to it.
        self.saved_label = QLabel()
        self.saved_label.setStyleSheet("color: #b35c00; font-weight: bold;")
        self.statusBar().addPermanentWidget(self.saved_label)
        self.saved_label.hide()
        # The second camera's sync stays in view while it is open.
        self.second_label = QLabel()
        self.statusBar().addPermanentWidget(self.second_label)
        self.second_label.hide()
        #: The folder of the last export, offered again for the next one.
        self.export_dir: Path | None = None
        # Files changed on disk, and moving files back next to the video (0018).
        self.disk = DiskWatch(self)
        self.recent = Recent()
        self._init_pitch_tools()
        self._init_team_tools()
        self._init_shape_tools()

        self._make_actions()
        # The clip list is off unless it was shown last time: the timeline has it all.
        self.show_clip_list(self.recent.option("clip_list", False))
        self._update_enabled()

    # -- actions ----------------------------------------------------------------------

    def _action(self, menu, text: str, keys, slot, *, video: bool = True) -> QAction:
        action = QAction(text, self)
        if keys:
            shortcuts = keys if isinstance(keys, list) else [keys]
            action.setShortcuts([QKeySequence(k) for k in shortcuts])
        action.triggered.connect(slot)
        action.setProperty("needs_video", video)
        menu.addAction(action)
        self.addAction(action)  # shortcuts work with the menu bar hidden too
        return action

    def _make_transport(self, buttons: list) -> None:
        """The icon bar: a button per ``(action, standard icon)``, which follows the
        action (enabled, tooltip with its shortcut)."""
        style = self.style()
        for action, icon in buttons:
            action.setIcon(style.standardIcon(icon))
            keys = action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
            action.setToolTip(f"{action.text()} ({keys})" if keys else action.text())
            button = self.play_button if action is self.play_action else QToolButton()
            button.setDefaultAction(action)
            button.setAutoRaise(True)
            self.transport_bar.addWidget(button)

    def _set_play_icon(self, playing: bool) -> None:
        pixmap = QStyle.StandardPixmap
        icon = pixmap.SP_MediaPause if playing else pixmap.SP_MediaPlay
        self.play_action.setIcon(self.style().standardIcon(icon))
        keys = self.play_action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
        self.play_action.setToolTip(f"{'Pause' if playing else 'Play'} ({keys})")

    def _make_actions(self) -> None:
        bar = self.menuBar()
        file = bar.addMenu("&File")
        self._action(
            file, "&Open video…", QKeySequence.StandardKey.Open, self.open_dialog, video=False
        )
        self.recent_menu = file.addMenu("Open &recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        self._action(file, "Open &analysis…", "Ctrl+Shift+O", self.open_analysis_dialog)
        file.addSeparator()
        self.export_action = self._action(file, "&Export clips…", "Ctrl+E", self.export_dialog)
        self.proxy_action = self._action(file, "Make &proxy", None, self.make_proxy)
        self._action(file, "&Move files next to the video", None, self.disk.move_back)
        file.addSeparator()
        self._action(file, "&Quit", QKeySequence.StandardKey.Quit, self.close, video=False)

        play = bar.addMenu("&Playback")
        self.play_action = self._action(play, "Play / pause", "Space", self.toggle_play)
        next_frame = self._action(play, "Next frame", "Right", lambda: self.step(1))
        previous_frame = self._action(play, "Previous frame", "Left", lambda: self.step(-1))
        next_key = self._action(play, "Next keyframe", "Shift+Right", lambda: self.jump_keyframe(1))
        previous_key = self._action(
            play, "Previous keyframe", "Shift+Left", lambda: self.jump_keyframe(-1)
        )
        self._action(play, "Forward 10 s", "Ctrl+Right", lambda: self.skip(10.0))
        self._action(play, "Back 10 s", "Ctrl+Left", lambda: self.skip(-10.0))
        start = self._action(play, "Start", "Home", lambda: self.seek(0))
        end = self._action(play, "End", "End", lambda: self.seek(self._frames() - 1))
        self._make_transport(
            [
                (start, QStyle.StandardPixmap.SP_MediaSkipBackward),
                (previous_key, QStyle.StandardPixmap.SP_MediaSeekBackward),
                (previous_frame, QStyle.StandardPixmap.SP_ArrowLeft),
                (self.play_action, QStyle.StandardPixmap.SP_MediaPlay),
                (next_frame, QStyle.StandardPixmap.SP_ArrowRight),
                (next_key, QStyle.StandardPixmap.SP_MediaSeekForward),
                (end, QStyle.StandardPixmap.SP_MediaSkipForward),
            ]
        )
        self._action(play, "&Go to time…", "Ctrl+G", self.go_to_dialog)
        play.addSeparator()
        self._action(play, "Next whistle", "W", lambda: self.jump_whistle(1))
        self._action(play, "Previous whistle", "Shift+W", lambda: self.jump_whistle(-1))
        # Alt+arrows are the second camera's nudges too: the two are never on together
        # (labeling closes the second camera, opening one ends labeling).
        self.label_jump_actions = [
            self._action(play, "Next label", ["Alt+Right", "L"], lambda: self.jump_label(1)),
            self._action(
                play, "Previous label", ["Alt+Left", "Shift+L"], lambda: self.jump_label(-1)
            ),
            self._action(
                play,
                "Next no-ball label",
                ["Alt+Shift+Right", "Alt+L"],
                lambda: self.jump_label(1, NO_BALL_LABEL),
            ),
            self._action(
                play,
                "Previous no-ball label",
                ["Alt+Shift+Left", "Alt+Shift+L"],
                lambda: self.jump_label(-1, NO_BALL_LABEL),
            ),
        ]

        clips = bar.addMenu("&Clips")
        self._action(clips, "Mark &In", "I", self.mark_in)
        self._action(clips, "Mark &Out", "O", self.mark_out)
        self._action(clips, "Move clip In here", "Shift+I", self.move_in)
        self._action(clips, "Move clip Out here", "Shift+O", self.move_out)
        self._action(clips, "Cancel In / deselect", "Escape", self.cancel_mark)
        self.period_action = self._action(clips, "&Playing time", "P", self.toggle_period)
        self.period_action.setToolTip(
            "Mark the selected clips as playing time (kick-off to the whistle), or back"
        )
        self.confirm_action = self._action(
            clips, "&Confirm suggestion", "C", self.confirm_suggestions
        )
        self.confirm_action.setToolTip(
            "Keep the selected suggestions (for example playing time found from whistles) as"
            " they are; adjusting one confirms it too, deleting it rejects it"
        )
        self._action(
            clips, "&Delete clip", [QKeySequence.StandardKey.Delete, "Backspace"], self.delete_clips
        )
        self.rename_action = self._action(clips, "&Rename clip…", "F2", self.rename_clip)
        self.rename_action.setToolTip(
            "A title for the selected clip or playing time (also a double click on its bar)"
        )
        clips.addAction(self.export_action)
        clips.addSeparator()
        self.set_key_action = self._action(clips, "Set camera &keyframe", "K", self.set_camera_key)
        self.set_key_action.setToolTip(
            "In the virtual camera: the clip's camera looks where the view looks now, at"
            " this time (moves the keyframe that is here)"
        )
        self.delete_key_action = self._action(
            clips, "Delete camera keyframe", "Shift+K", self.delete_camera_key
        )
        clips.setToolTipsVisible(True)

        analysis = bar.addMenu("&Analysis")
        self.detect_action = self._action(analysis, "&Detect players", None, self.detect)
        self.detect_reason = detection_unavailable()
        self.detect_action.setToolTip(
            "Find the people and the ball in every frame (or every 2nd), with the detection"
            " settings below; tracking follows"
        )
        self.track_action = self._action(analysis, "&Track players", None, self.track)
        self.track_action.setToolTip(TRACK_ABOUT)
        self.motion_action = self._action(
            analysis, "Measure camera &motion", None, self.measure_motion
        )
        from openpitch.core.motion.estimate import unavailable as motion_unavailable

        self.motion_reason = motion_unavailable()
        self.motion_action.setToolTip(
            "For a camera swaying on a mast: keeps the pitch area in place in every frame"
        )
        # Whole frames: near real time, finds the players on both cameras. Tiles: the
        # ball on the far side too, at about 3 frames/s (docs/design/pipeline.md).
        settings = analysis.addMenu("Detection settings")
        group = QActionGroup(self)
        self.whole_frames_action = QAction("Whole frames (fast)", self, checkable=True)
        self.tiles_action = QAction(
            "Tiles (finds the distant ball, several times slower)", self, checkable=True
        )
        for action in (self.whole_frames_action, self.tiles_action):
            group.addAction(action)
            settings.addAction(action)
        self.whole_frames_action.setChecked(True)
        settings.addSeparator()
        self.stride2_action = QAction("Every 2nd frame (twice as fast)", self, checkable=True)
        settings.addAction(self.stride2_action)
        self.whistles_action = self._action(
            analysis, "Suggest playing time from &whistles…", None, self.whistles_dialog
        )
        self.whistles_action.setToolTip(
            "Find the referee's whistles in the audio of this match's recordings and suggest"
            " the playing time, to confirm or adjust"
        )
        self.follow_action = self._action(
            analysis, "&Follow the action in the clip", None, self.follow_action_job
        )
        self.follow_action.setToolTip(
            "A panorama's virtual camera follows the ball (else the players near it) through"
            " the selected clips, or the clip at the playhead, from the tracking: a"
            " suggested camera path to review"
        )
        analysis.addSeparator()
        self.area_action = self._action(analysis, "Draw &pitch area", None, self.start_area)
        self.area_action.setToolTip(
            "Click around the pitch: people outside it are hidden and not tracked"
        )
        self.finish_area_action = self._action(
            analysis, "Finish pitch area", ["Return", "Enter"], self.finish_area
        )
        self.edit_area_action = self._action(
            analysis, "&Edit pitch area", None, self.toggle_edit_area
        )
        self.edit_area_action.setCheckable(True)
        self.edit_area_action.setToolTip(
            "Drag a point, double-click an edge to add one, right-click a point to delete it"
        )
        self.take_area_action = self._action(
            analysis, "Take pitch area from another recording…", None, self.take_area_dialog
        )
        from openpitch.core.motion.estimate import unavailable as matching_unavailable

        self.take_area_reason = matching_unavailable()
        self.take_area_action.setToolTip(
            "For a camera stopped and started again: match the pictures, map the area"
        )
        self.clear_area_action = self._action(analysis, "Clear pitch area", None, self.clear_area)
        analysis.addSeparator()
        self.label_action = self._action(analysis, "&Label the ball", "B", self.toggle_labeling)
        self.label_action.setCheckable(True)
        self.no_ball_action = self._action(
            analysis, "No ball in this frame", "N", self.label_no_ball
        )
        self.accept_ball_action = self._action(
            analysis, "Accept the chosen ball", ["Return", "Enter"], self.accept_ball
        )
        self.review_action = self._action(
            analysis, "&Review the chosen ball…", None, self.review_ball
        )
        self.label_action.setToolTip(
            "Click the ball in frames to label it, to score the ball tracking against"
            " (openpitch eval)"
        )
        self.review_action.setToolTip(
            "Go through the chosen ball frame by frame, as crops, and mark the wrong ones"
        )
        analysis.setToolTipsVisible(True)

        second = bar.addMenu("&Second camera")
        self.open_second_action = self._action(
            second, "&Open second camera…", None, self.open_second_dialog
        )
        self.open_second_action.setToolTip(
            "The other camera of a two-camera rig, next to this one, synchronized by audio"
        )
        self.open_stitch_action = self._action(
            second, "Open second camera from a &stitch file…", None, self.open_stitch_dialog
        )
        self.open_stitch_action.setToolTip(
            "The other camera of a panorama, with the sync the stitch used"
        )
        second.addSeparator()
        self.resync_action = self._action(second, "Synchronize by &audio", None, self.sync_second)
        self.set_offset_action = self._action(second, "Set &offset…", None, self.set_offset_dialog)
        self.second_actions = [
            self.resync_action,
            self.set_offset_action,
            self._action(
                second, "Second camera 1 frame later", "Alt+Right", lambda: self.nudge_second(1)
            ),
            self._action(
                second, "Second camera 1 frame earlier", "Alt+Left", lambda: self.nudge_second(-1)
            ),
            self._action(
                second,
                f"Second camera {NUDGE_SECONDS:g} s later",
                "Alt+Shift+Right",
                lambda: self.nudge_second(seconds=NUDGE_SECONDS),
            ),
            self._action(
                second,
                f"Second camera {NUDGE_SECONDS:g} s earlier",
                "Alt+Shift+Left",
                lambda: self.nudge_second(seconds=-NUDGE_SECONDS),
            ),
        ]
        second.addSeparator()
        self.swap_action = self._action(second, "S&wap sides", "X", self.swap_sides)
        self.seam_action = self._action(second, "S&eam view", "S", self.toggle_seam_view)
        self.seam_action.setCheckable(True)
        self.seam_action.setToolTip(
            "Only the inner halves of both pictures, larger: where the two cameras overlap"
        )
        second.addSeparator()
        self.close_second_action = self._action(
            second, "&Close second camera", None, self.close_second
        )
        self.second_actions += [self.swap_action, self.seam_action, self.close_second_action]
        second.setToolTipsVisible(True)

        view = bar.addMenu("&View")
        self._action(view, "Zoom in on the picture", ["Ctrl+=", "Ctrl++"], self.zoom_in)
        self._action(view, "Zoom out of the picture", "Ctrl+-", self.zoom_out)
        self._action(view, "Fit the picture", "Ctrl+0", self.view.zoom_fit)
        view.addSeparator()
        self._action(view, "Zoom in", ["+", "="], lambda: self.timeline.zoom(2.0))
        self._action(view, "Zoom out", "-", lambda: self.timeline.zoom(0.5))
        self._action(view, "Whole video", "0", self.timeline.fit)
        self.layers_action = self._action(
            view, "Marks in &layers", None, self.timeline.set_expanded, video=False
        )
        self.layers_action.setCheckable(True)
        self.layers_action.setToolTip(
            "The timeline's marks (whistles, team marks, events) in a lane per type,"
            " instead of all in one (also the triangle at the lane's left)"
        )
        view.addSeparator()
        self.clip_list_action = self._action(view, "&Clip list", "Ctrl+L", self.toggle_clip_list)
        self.clip_list_action.setCheckable(True)
        self.clip_list_action.setToolTip(
            "Show or hide the list of clips beside the video (remembered); the timeline"
            " shows their titles, and its right-click menu does what the list does"
        )
        self.show_detections_action = self._action(
            view, "Show detections", "D", self._update_overlay
        )
        self.show_detections_action.setCheckable(True)
        self.show_detections_action.setChecked(True)
        self.show_off_pitch_action = self._action(
            view, "Show people off the pitch", None, self._update_overlay
        )
        self.show_off_pitch_action.setCheckable(True)
        self.show_fixed_spots_action = self._action(
            view, "Show fixed ball spots", None, self._toggle_fixed_spots
        )
        self.show_fixed_spots_action.setCheckable(True)
        self.show_fixed_spots_action.setToolTip(
            "Rings where tracking found ball candidates nearly all the time (cones, marks)"
            " and the clicked cones: never taken for the ball"
        )
        self.all_whistles_action = self._action(
            view, "Show all whistle-like sounds", None, self._toggle_all_whistles
        )
        self.all_whistles_action.setCheckable(True)
        self.all_whistles_action.setToolTip(
            "Also the whistle-like sounds not taken for the referee's (shouts, other whistles)"
        )
        view.addSeparator()
        self.virtual_action = self._action(view, "&Virtual camera", "V", self.toggle_virtual)
        self.virtual_action.setCheckable(True)
        self.virtual_action.setToolTip(
            "A panorama seen like a normal camera: drag to pan and tilt, the wheel zooms"
        )
        self.panini_action = self._action(view, "Panorama &overview", "Shift+V", self.toggle_panini)
        self.panini_action.setCheckable(True)
        self.panini_action.setToolTip("The whole width of a panorama at once, undistorted")
        from openpitch.core.stitch.view import unavailable as view_unavailable

        self.virtual_reason = view_unavailable()
        view.setToolTipsVisible(True)
        view.addSeparator()
        self.use_proxy_action = self._action(view, "Preview from proxy", None, self._toggle_proxy)
        self.use_proxy_action.setCheckable(True)
        self.use_proxy_action.setChecked(True)
        view.addSeparator()
        analysis.addSeparator()
        self._make_pitch_actions(analysis, view)
        self._make_team_actions(analysis)
        self._make_shape_actions(analysis)
        # Tooltips say why an action is unavailable, so every menu shows them.
        for menu in bar.findChildren(QMenu):
            menu.setToolTipsVisible(True)

    def toggle_clip_list(self) -> None:
        visible = not self.clip_list.isVisible()
        self.show_clip_list(visible)
        self.recent.set_option("clip_list", visible)

    def show_clip_list(self, visible: bool) -> None:
        self.clip_list.setVisible(visible)
        self.clip_list_action.setChecked(visible)

    def _update_enabled(self) -> None:
        """Enable what can be done now; what cannot says why in its tooltip."""
        has_video = self.video is not None
        no_video = (not has_video, "Open a video first.")
        for action in self.actions():
            if action.property("needs_video"):
                set_available(action, first_reason(no_video))
        busy = (self.job is not None, f"Waits for {self._job_title.lower()} to finish.")
        no_clips = (
            self.annotations is None,
            "Nothing can be saved for this video (the warning when it opened says why).",
        )
        drawing = self.drawing_area
        labeling = self.labeler is not None
        calibrating = self.calibrating
        editing = self.view.editing_area
        is_drawing = (drawing, "Finish drawing the pitch area first (Enter).")
        is_labeling = (labeling, "Stop labeling the ball first.")
        is_editing = (editing, "Finish editing the pitch area first.")
        is_calibrating = (calibrating, "Finish calibrating the pitch first.")
        set_available(
            self.export_action,
            first_reason(
                no_video,
                busy,
                (
                    not (_exportable(self.annotations) or self.clip_list.selected_ids()),
                    "Mark a clip first (I and O).",
                ),
            ),
        )
        set_available(self.proxy_action, first_reason(no_video, busy))
        set_available(
            self.detect_action,
            first_reason((bool(self.detect_reason), self.detect_reason or ""), no_video, busy),
        )
        set_available(self.track_action, self._track_reason())
        self._update_team_actions(has_video, busy)
        self._update_shape_actions(has_video)
        set_available(
            self.motion_action,
            first_reason((bool(self.motion_reason), self.motion_reason or ""), no_video, busy),
        )
        set_available(self.whistles_action, first_reason(no_video, busy, no_clips))
        set_available(
            self.follow_action,
            first_reason(
                no_video,
                busy,
                no_clips,
                (self.virtual is None, "Only for a panorama: a video with its .stitch.json."),
            ),
        )
        set_available(self.label_action, first_reason(no_video, is_drawing, is_calibrating))
        self.label_action.setChecked(labeling)
        not_labeling = (not labeling, "Only while labeling the ball.")
        set_available(self.no_ball_action, first_reason(not_labeling))
        chosen = self.overlay is not None and "ball" in self.overlay.analysis.header.params
        set_available(
            self.review_action,
            first_reason(
                no_video,
                (not chosen, self._no_ball_reason()),
                is_drawing,
                is_labeling,
            ),
        )
        set_available(self.accept_ball_action, first_reason(not_labeling))
        set_available(
            self.area_action,
            first_reason(no_video, no_clips, is_drawing, is_labeling, is_editing, is_calibrating),
        )
        self._update_pitch_actions(has_video, drawing or labeling or editing)
        no_area = (not self.view.area, "Draw a pitch area first.")
        set_available(
            self.edit_area_action,
            first_reason(no_video, no_clips, is_drawing, is_labeling, is_calibrating, no_area),
        )
        self.edit_area_action.setChecked(editing)
        set_available(
            self.take_area_action,
            first_reason(
                (bool(self.take_area_reason), self.take_area_reason or ""),
                no_video,
                busy,
                no_clips,
                is_drawing,
                is_labeling,
                is_editing,
            ),
        )
        set_available(
            self.finish_area_action,
            first_reason(
                (not drawing, "Only while drawing the pitch area."),
                (len(self.view.area_draft or []) < 3, "A pitch area needs at least 3 points."),
            ),
        )
        set_available(
            self.clear_area_action, first_reason(no_video, is_drawing, is_editing, no_area)
        )
        set_available(self.open_second_action, first_reason(no_video, busy))
        set_available(self.open_stitch_action, first_reason(no_video, busy))
        no_second = (not self.second.active, "Open a second camera first.")
        for action in self.second_actions:
            set_available(action, first_reason(no_video, no_second))
        second_open = (self.second.active, "Close the second camera first (its Alt+arrows).")
        for action in self.label_jump_actions:
            set_available(action, first_reason(no_video, second_open))
        set_available(self.resync_action, first_reason(no_video, no_second, busy))
        self.seam_action.setChecked(self.seam_view)
        panorama = has_video and self.virtual is not None
        not_panorama = (
            not panorama,
            self.virtual_reason
            or "Only for a panorama: a video with its .stitch.json, or a clip or recode of one.",
        )
        set_available(self.virtual_action, first_reason(no_video, not_panorama))
        set_available(self.panini_action, first_reason(no_video, not_panorama))
        self.virtual_action.setChecked(self.virtual_on and not self._panini)
        self.panini_action.setChecked(self.virtual_on and self._panini)

    def _no_ball_reason(self) -> str:
        if self.waits.waiting("analysis"):
            return "Waits for the analysis to load."
        return "Only with a tracked analysis on screen: Track players chooses the ball."

    # -- opening ----------------------------------------------------------------------

    def open_dialog(self) -> None:
        start = str(self.video.path.parent) if self.video else self.recent.start_dir()
        path, _ = QFileDialog.getOpenFileName(self, "Open video", start, VIDEO_FILTER)
        if path:
            self.open(Path(path))

    def _fill_recent(self) -> None:
        """File > Open recent: the last videos, newest first; missing ones greyed out."""
        menu = self.recent_menu
        menu.clear()
        for i, name in enumerate(self.recent.files):
            path = Path(name)
            prefix = f"&{i + 1} " if i < 9 else ""
            action = menu.addAction(f"{prefix}{path.name}  ({path.parent})")
            action.setEnabled(path.exists())
            action.setToolTip(str(path))
            action.triggered.connect(lambda _=False, path=path: self.open(path))
        if not self.recent.files:
            menu.addAction("No recent videos").setEnabled(False)
        else:
            menu.addSeparator()
            menu.addAction("Clear the list", self.recent.clear)

    def open(self, path: Path) -> None:
        # A camera proxy is the same recording: open the original, preview the proxy.
        original = camera_original(path)
        if original is not None:
            path = original
        if self.second.active and (self.video is None or self.video.path != path):
            self.close_second()  # the pair belongs to the video that was open
        self.pause()
        self.video = None
        self.annotations = None
        self.view.set_image(None)
        self._raw_image = None
        self._set_virtual(None)
        self.view.placeholder = f"Opening {path.name}…"
        self.waits.begin("video", f"Opening {path.name}…")
        self.timeline.set_index(None)
        self.overlay = None
        self._cancel_smoothing()
        self._found_detections = None
        self._set_loading_analysis(None)
        self._reset_teams()
        self.view.set_detections([])
        self.view.area_draft = None
        self.view.editing_area = False
        self.view.drag.cancel()
        self.view.hover_point = None
        self._set_area(None)
        self._stop_labeling()
        self._labels = None
        self._exact_for = None
        self.exact_timer.stop()
        self.view.zoom.reset()
        self._clear_detail()
        self._detail_path = None
        self._show_saved_location()
        self._refresh_clips()
        self._update_enabled()
        self.disk.opened()
        self.server.open(path, use_proxy=self.use_proxy)

    def _opened(self, video: OpenedVideo) -> None:
        self.waits.end("video")
        self.video = video
        self.recent.add(video.path)
        self.current, self.shown, self.pending_in, self.selected = 0, None, None, None
        self.timeline.set_index(video.index)
        self.view.source_size = (video.info.width, video.info.height)
        self._set_virtual(self._find_panorama(video))
        if video.index.content_hash:
            self.loader.find(video.path, video.index.content_hash)
        self._load_motion()
        self._load_whistles()
        if video.proxy is not None:
            self.full.attach(video.path, video.index)
        decoder = video.hwaccel or "software"
        if video.proxy is not None:
            decoder += f", preview from the {video.proxy.kind} proxy {video.proxy.path.name}"
        fps = f"{float(video.info.fps_avg):.3g} fps" if video.info.fps_avg else "VFR"
        self.setWindowTitle(f"{video.path.name} — OpenPitch Studio")
        try:
            self.annotations = open_for_video(video.path, video.index)
        except (AnnotationsError, OSError) as exc:
            self.annotations = None
            QMessageBox.warning(
                self, "Clips cannot be saved", f"{exc}\n\nClips cannot be marked for this video."
            )
        view = self.annotations.view(DEFAULT_VIEW) if self.annotations else None
        self._set_area(view.area if view is not None else None)
        self._load_pitch(view)
        self._load_labels()
        skipped = self.annotations.skipped if self.annotations else []
        note = f"; skipped a damaged line {skipped[0]} in the annotations" if skipped else ""
        self._show_saved_location()
        self.statusBar().showMessage(
            f"{video.info.width}x{video.info.height} {video.info.codec}, {fps},"
            f" {len(video.index)} frames, {len(video.index.keyframes)} keyframes,"
            f" decoding: {decoder}{note}"
        )
        self._refresh_clips()
        self._update_enabled()
        self.disk.opened()
        frame, self._reopen_at = self._reopen_at, 0
        self.seek(min(frame, len(video.index) - 1))
        if self._unpacked_note:
            self.statusBar().showMessage(self._unpacked_note)
            self._unpacked_note = None
        self._unpack_data(video)

    def _unpack_data(self, video: OpenedVideo) -> Job | None:
        """A video with no data of its own but a data pack beside or inside it
        (docs/decisions/0029, e.g. a game downloaded from a shared drive): unpack it in
        the background, then open the video again with its data."""
        from openpitch.core.pack import embedded_pack, has_data, pack_path, unpack_job

        content_hash = video.index.content_hash
        if not content_hash or self.job is not None or self._unpacked == video.path:
            return None
        if has_data(video.path, content_hash):
            return None
        if pack_path(video.path).is_file():
            where = f"{pack_path(video.path).name} beside it"
        elif embedded_pack(video.path) is not None:
            where = "the pack inside it"
        else:
            return None
        path = video.path
        self._unpacked = path

        def done(result) -> None:
            if self.video is None or self.video.path != path:
                return
            if not result.files:
                self.statusBar().showMessage(f"Nothing unpacked from {where}")
                return
            self._reopen_at = self.current
            self.open(path)
            kinds = ", ".join(kind for kind, _ in result.files)
            self._unpacked_note = f"Unpacked the data of {path.name} from {where}: {kinds}"

        label = f"Unpacking the data of {path.name} from {where}…"
        return self._run_job(Job(unpack_job, path), label, "Unpacking data", done)

    # -- analysis overlay -------------------------------------------------------------

    def open_analysis_dialog(self) -> None:
        if self.video is None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open analysis", str(self.video.path.parent), "Analysis (*.jsonl);;All files (*)"
        )
        if path:
            self.loader.load(Path(path))

    def _analysis_loading(self, path: Path) -> None:
        self._set_loading_analysis(path)

    def _set_loading_analysis(self, path: Path | None) -> None:
        self._loading_analysis = path
        if path is None:
            self.waits.end("analysis")
        else:
            self.waits.begin("analysis", f"Loading analysis {path.name}…")
        self._update_enabled()

    def _analyses_found(self, content_hash: str, detections: Path | None) -> None:
        if self.video is not None and self.video.index.content_hash == content_hash:
            self._found_detections = (content_hash, detections)
            self._update_enabled()

    def _analysis_loaded(self, path: Path | None, analysis: Analysis | None) -> None:
        self._set_loading_analysis(None)
        if path is None or analysis is None or self.video is None:
            return
        if analysis.header.video.content_hash != self.video.index.content_hash:
            QMessageBox.warning(
                self, "Another video", f"{path.name} is the analysis of another video."
            )
            return
        self.overlay = Overlay(analysis)
        self.overlay_path = path
        self._team_analysis_loaded(path, analysis)
        self._want_smoothing()
        self.disk.analysis_loaded(path)
        self._update_overlay()
        self._update_enabled()
        models = ", ".join(m.name for m in analysis.header.models) or "no model"
        self.statusBar().showMessage(
            f"Analysis {path.name}: {len(self.overlay.frames)} frames,"
            f" {self.overlay.detections} detections ({models})"
        )

    def _analysis_failed(self, message: str) -> None:
        self._set_loading_analysis(None)
        QMessageBox.warning(self, "Could not load the analysis", message)

    def _update_overlay(self) -> None:
        show = self.overlay is not None and self.show_detections_action.isChecked()
        frame = self.shown if self.shown is not None else self.current
        self._shape_cursor(frame)
        detections = self.overlay.at(frame) if show and self.overlay else []
        detections = self._ball_shown(detections)
        warp = self._warp(frame)
        self.view.area_warp = np.linalg.inv(warp) if warp is not None else None
        off = self._off_pitch(detections, warp)
        if not self.show_off_pitch_action.isChecked():
            detections = [d for d, o in zip(detections, off, strict=True) if not o]
            off = [False] * len(detections)
        if self.virtual_on and self.virtual is not None and self.video is not None:
            source = (self.video.info.width, self.video.info.height)
            detections, off = self.virtual.detections(detections, off, source)
        self.view.set_detections(detections, off, self.team_colors(detections, frame))
        self.view.set_fixed_spots(self._fixed_spots())
        self._update_pitch(frame, warp)
        self._update_label_view()

    def _toggle_fixed_spots(self) -> None:
        self._update_overlay()
        if self.show_fixed_spots_action.isChecked():
            self.statusBar().showMessage(self.fixed_spots_summary())

    def _fixed_spots(self) -> list[tuple[float, float, float]] | None:
        """The fixed ball spots of the tracked analysis on screen, when shown."""
        if self.overlay is None or not self.show_fixed_spots_action.isChecked():
            return None
        from openpitch.core.track.ball import FixedSpots

        found = self.overlay.analysis.header.params.get("ball_spots")
        if not found:
            return None
        spots = FixedSpots.model_validate(found)
        r = spots.radius
        return [(x, y, r) for x, y, _ in spots.spots] + [(x, y, r) for x, y in spots.points]

    def fixed_spots_summary(self) -> str:
        """What the fixed spots of the analysis on screen are, for the status bar."""
        from openpitch.core.track.ball import FixedSpots

        found = self.overlay.analysis.header.params.get("ball_spots") if self.overlay else None
        if not found:
            return "No fixed ball spots: track the players again to find them."
        spots = FixedSpots.model_validate(found)
        return (
            f"Fixed ball spots: {len(spots.spots)} with ball candidates in at least"
            f" {spots.share:.0%} of {spots.slices} minutes, {len(spots.points)} clicked cones"
        )

    def _ball_shown(self, detections: list[Detection]) -> list[Detection]:
        """Detection runs keep weak ball candidates for ball selection (dozens a frame);
        show the chosen ball of a tracked analysis, or only confident candidates."""
        if self.overlay is None:
            return detections
        chosen = "ball" in self.overlay.analysis.header.params
        return [
            d
            for d in detections
            if d.cls != "ball" or (d.track_id is not None if chosen else d.conf >= BALL_SHOW_CONF)
        ]

    def _off_pitch(self, detections: list[Detection], warp=None) -> list[bool]:
        """Per detection: a person outside the pitch area (the same test as tracking,
        through the camera motion ``warp`` if there is one)."""
        off = [False] * len(detections)
        people = [i for i, d in enumerate(detections) if d.cls not in UNTRACKED]
        if self._pitch is None or not people:
            return off
        on = self._pitch.on_pitch(map_boxes([detections[i].bbox for i in people], warp))
        for i, inside in zip(people, on, strict=True):
            off[i] = not inside
        return off

    # -- ball labels ------------------------------------------------------------------

    def toggle_labeling(self) -> None:
        """Label the ball (docs/decisions/0013): click it, N if there is none, Enter to
        accept the chosen ball; each moves on half a second. Backspace clears the frame,
        Esc or B ends."""
        if self.labeler is not None:
            self._stop_labeling()
            return
        video = self.video
        if video is None:
            return
        self._leave_virtual()
        if self.second.active:  # one or the other: they share the Alt+arrow keys
            self.close_second()
        from openpitch.core.schema.labels import LabelsError, open_for_video

        try:
            labels = open_for_video(video.path, video.index)
        except (LabelsError, OSError) as exc:
            QMessageBox.warning(self, "Labels cannot be saved", str(exc))
            self._update_enabled()
            return
        fps = float(video.info.fps_avg) if video.info.fps_avg else 30.0
        self.labeler = BallLabeler(labels, video.info.height, fps)
        self.disk.watch()
        self.view.labeling = True
        self.view.setCursor(Qt.CursorShape.CrossCursor)
        self.statusBar().showMessage(
            "Labeling the ball: click it, N if there is none, Enter accepts the chosen ball;"
            " Backspace clears the frame, Esc ends."
            f" {self.labeler.done} frames labeled, in {labels.path.name}"
        )
        self._update_enabled()
        self._update_label_view()

    def review_ball(self) -> int | None:
        """Review the chosen ball of the tracked analysis on screen as a grid of crops."""
        video, overlay = self.video, self.overlay
        if video is None or overlay is None or "ball" not in overlay.analysis.header.params:
            return None
        from openpitch.core.schema.labels import LabelsError, open_for_video
        from openpitch.studio.review import BallReview

        try:
            labels = open_for_video(video.path, video.index)
        except (LabelsError, OSError) as exc:
            QMessageBox.warning(self, "Labels cannot be saved", str(exc))
            return None
        self.pause()
        self.review = BallReview(
            video.path,
            video.index,
            overlay.analysis,
            labels,
            self.hwaccel,
            parent=self,
            periods=self.periods() or None,
        )
        result = self.review.exec()
        self.statusBar().showMessage(
            f"Reviewed: {self.review.saved_right} right, {self.review.saved_wrong} wrong"
        )
        if self.labeler is None:
            self._labels = labels
        self._labels_changed()
        self.review = None
        return result

    def _stop_labeling(self) -> None:
        if self.labeler is None:
            return
        done = self.labeler.done
        self._labels = self.labeler.labels
        self.labeler = None
        self.disk.watch()
        self.view.labeling = False
        self.view.ball_label = None
        self.view.label_caption = ""
        self.view.unsetCursor()
        self.view.update()
        self.statusBar().showMessage(f"Ball labeled in {done} frames")
        self._update_enabled()

    def _update_label_view(self) -> None:
        if self.labeler is None:
            return
        frame = self.current
        label = self.labeler.ball(frame)
        self.view.ball_label = label.bbox if label is not None else None
        if label is not None:
            state = "ball labeled"
        elif self.labeler.is_done(frame):
            state = "no ball"
        else:
            state = "not labeled"
        if self.overlay is not None and frame not in self.overlay.analysis.frames:
            state += " · not analyzed"  # not scored, and trained on the next frame's people
        self.view.label_caption = f"{state} · {self.labeler.done} frames labeled"
        self.view.update()

    def _analyzed(self, frame: int) -> list[Detection]:
        """The detections of exactly this frame (no stride fill-in), if analyzed."""
        if self.overlay is None:
            return []
        record = self.overlay.analysis.frames.get(frame)
        return record.detections if record is not None else []

    def _pts(self, frame: int) -> int:
        assert self.video is not None
        return self.video.index.pts_of(frame)

    def _label_step(self) -> None:
        assert self.labeler is not None
        self._labels_changed()
        self._update_label_view()
        nxt = self._label_target(self.current + self.labeler.step)
        if nxt < self._frames():
            self.seek(nxt)

    def _label_target(self, frame: int) -> int:
        """The analyzed frame at or after ``frame``, within one stride: a label there is
        scored by ``openpitch eval`` and trained on with its own people."""
        overlay = self.overlay
        if overlay is None or overlay.stride <= 1:
            return frame
        i = int(np.searchsorted(overlay.frames, frame))
        if i < len(overlay.frames) and overlay.frames[i] - frame < overlay.stride:
            return int(overlay.frames[i])
        return frame

    def _label_clicked(self, x: float, y: float) -> None:
        if self.labeler is None or self.video is None:
            return
        frame = self.current
        self.labeler.click(frame, self._pts(frame), x, y, self._analyzed(frame))
        self._center_on_label(frame)
        self._label_step()

    def _center_on_label(self, frame: int) -> None:
        """Zoomed in, keep the ball just labeled in the middle while labeling moves on."""
        assert self.labeler is not None
        label = self.labeler.ball(frame)
        if label is not None:
            x1, y1, x2, y2 = label.bbox
            self.view.center_on((x1 + x2) / 2, (y1 + y2) / 2)

    def label_no_ball(self) -> None:
        if self.labeler is None or self.video is None:
            return
        self.labeler.no_ball(self.current, self._pts(self.current))
        self._label_step()

    def accept_ball(self) -> None:
        if self.labeler is None or self.video is None:
            return
        frame = self.current
        chosen = [d for d in self._analyzed(frame) if d.cls == "ball" and d.track_id is not None]
        if not chosen:
            self.statusBar().showMessage("No chosen ball in this frame: click the ball or N")
            return
        self.labeler.accept(frame, self._pts(frame), chosen[0])
        self._center_on_label(frame)
        self._label_step()

    def clear_ball_label(self) -> None:
        if self.labeler is None or self.video is None:
            return
        self.labeler.clear(self.current, self._pts(self.current))
        self._labels_changed()
        self._update_label_view()

    # -- pitch area -------------------------------------------------------------------

    @property
    def drawing_area(self) -> bool:
        return self.view.area_draft is not None

    def _set_area(self, area: list[tuple[float, float]] | None) -> None:
        self.view.area = list(area) if area else None
        self._pitch = PitchArea(area) if area else None
        self.view.update()

    def start_area(self) -> None:
        """Draw the pitch area: clicks add points, Enter (or a click on the first point)
        finishes, Backspace removes the last point, Esc cancels."""
        if self.video is None or self.annotations is None:
            return
        self._leave_virtual()  # points are clicked on the panorama itself
        self.view.area_draft = []
        self.view.setCursor(Qt.CursorShape.CrossCursor)
        self.statusBar().showMessage(
            "Click around the pitch, just outside the lines. Enter or a click on the first"
            " point finishes, Backspace removes the last point, Esc cancels."
        )
        self._update_enabled()
        self.view.update()

    def _area_clicked(self, x: float, y: float) -> None:
        draft = self.view.area_draft
        if draft is None:
            return
        if len(draft) >= 3 and (x, y) == draft[0]:
            self.finish_area()
            return
        draft.append((x, y))
        self._update_enabled()
        self.view.update()

    def remove_area_point(self) -> None:
        if self.view.area_draft:
            self.view.area_draft.pop()
            self._update_enabled()
            self.view.update()

    def cancel_area(self) -> None:
        self._end_drawing()
        self.statusBar().showMessage("Pitch area not changed")

    def _end_drawing(self) -> None:
        self.view.area_draft = None
        self.view._hover = None
        self.view.unsetCursor()
        self._update_enabled()
        self.view.update()

    def finish_area(self) -> None:
        draft = self.view.area_draft
        if draft is None or self.annotations is None:
            return
        if len(draft) < 3:
            self.statusBar().showMessage("A pitch area needs at least three points")
            return
        points = draft
        warp = self._warp(self.current)
        if warp is not None:
            # Drawn on a frame of a moving camera: stored in the reference picture.
            points = [tuple(p) for p in map_points(warp, draft)]
        area = [(round(float(x), 1), round(float(y), 1)) for x, y in points]
        self._save_area(area)
        self._end_drawing()
        self.statusBar().showMessage(
            f"Pitch area saved ({len(area)} points): people outside it are hidden"
            " (View > Show people off the pitch) and not tracked"
        )

    def toggle_edit_area(self) -> None:
        """Edit the pitch area's points: drag one, double-click an edge to insert one,
        right-click (or Delete over) one to delete it. Esc or the menu item ends."""
        if self.view.editing_area:
            self._stop_editing_area()
            return
        if self.video is None or self.annotations is None or not self.view.area:
            self._update_enabled()
            return
        self._leave_virtual()
        self.view.editing_area = True
        self.statusBar().showMessage(
            "Editing the pitch area: drag a point, double-click an edge to add one,"
            " right-click a point to delete it; Esc ends"
        )
        self._update_enabled()
        self.view.update()

    def _stop_editing_area(self) -> None:
        self.view.editing_area = False
        self.view.drag.cancel()
        self.view.hover_point = None
        self.view.unsetCursor()
        self.view.update()
        self._update_enabled()

    def _area_edited(self, points) -> None:
        """Save an edit: ``points`` are in the frame on screen, the area is stored in the
        reference picture (through the camera motion, if any)."""
        if self.annotations is None or len(points) < 3:
            return
        warp = self._warp(self.current)
        if warp is not None:
            points = [tuple(p) for p in map_points(warp, points)]
        area = [(round(float(x), 1), round(float(y), 1)) for x, y in points]
        self._save_area(area)
        self.statusBar().showMessage(f"Pitch area saved ({len(area)} points)")

    def take_area_dialog(self) -> None:
        if self.video is None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Take the pitch area from",
            str(self.video.path.parent),
            VIDEO_FILTER,
        )
        if path:
            self.take_area(Path(path))

    def take_area(self, source: Path) -> Job | None:
        """Take the pitch area of ``source``, another recording of the same camera setup,
        over to this video: the pictures are matched as a job, then the area is saved
        (after asking, if they match poorly) for the user to check."""
        if self.video is None or self.job is not None or self.annotations is None:
            return None
        from openpitch.core.pitch.transfer import area_source, transfer_area

        source = camera_original(source) or source
        target = self.video.path

        def done(result) -> None:
            if self.video is None or self.video.path != target or self.annotations is None:
                return
            quality = f"{result.inliers} matched background points, error {result.error:.1f} px"
            if not result.ok:
                answer = QMessageBox.question(
                    self,
                    "The pictures match poorly",
                    f"{source.name} and this video match poorly ({quality}): another pitch"
                    " or camera position? Use its pitch area anyway?",
                )
                if answer != QMessageBox.StandardButton.Yes:
                    self.statusBar().showMessage("Pitch area not changed")
                    return
            self._save_area(result.area, area_source(source, result))
            self.statusBar().showMessage(
                f"Pitch area taken from {source.name} ({quality}): check it, and adjust it"
                " with Analysis > Edit pitch area if needed"
            )

        label = f"Matching {target.name} with {source.name}…"
        return self._run_job(Job(transfer_area, source, target), label, "Pitch area", done)

    def clear_area(self) -> None:
        if self.annotations is None or not self.view.area:
            return
        self._save_area(None)
        self.statusBar().showMessage("Pitch area cleared")

    def _save_area(self, area: list[tuple[float, float]] | None, area_from=None) -> None:
        assert self.annotations is not None
        try:
            self.annotations.update_view(DEFAULT_VIEW, area=area, area_from=area_from)
        except OSError as exc:
            QMessageBox.warning(self, "Could not save the pitch area", str(exc))
            return
        self._set_area(area)
        self._update_overlay()
        self._update_enabled()

    def _server_status(self, text: str) -> None:
        if self.video is None and self.waits.waiting("video"):
            self.waits.begin("video", text)  # indexing, opening the decoder
            return
        self.statusBar().showMessage(text)

    def _open_failed(self, message: str) -> None:
        self.waits.end("video")
        self.view.placeholder = "Could not open the video"
        self.view.update()
        QMessageBox.critical(self, "Could not open the video", message)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            if url.isLocalFile():
                self.open(Path(url.toLocalFile()))
                break

    # -- position ---------------------------------------------------------------------

    @property
    def index(self) -> FrameIndex | None:
        return self.video.index if self.video else None

    def _frames(self) -> int:
        return len(self.index) if self.index is not None else 0

    def go_to_dialog(self) -> None:
        """Ask for a time (as the timeline shows it) or a frame (f36018) and go there."""
        if self.video is None:
            return
        text, ok = QInputDialog.getText(
            self,
            "Go to time",
            "Time (10:00.90, 1:02:03) or frame (f36018):",
            text=format_time(self.timeline.time_of(self.current)),
        )
        if ok and not self.go_to(text):
            self.statusBar().showMessage(f"Not a time or a frame: {text}", 5000)

    def go_to(self, text: str) -> bool:
        """Go to a time or frame typed as ``parse_position`` reads it."""
        position = parse_position(text)
        if position is None or self.video is None:
            return False
        kind, value = position
        if kind == "frame":
            self.seek(min(int(value), self._frames() - 1))
        else:
            self.seek(self.timeline.frame_at_time(value))  # seconds from the first frame
        return True

    def seek(self, frame: int, mode: str = "exact") -> None:
        if self.index is None:
            return
        frame = max(0, min(frame, self._frames() - 1))
        self.current = frame
        if mode != "play":
            self._path_paused = False
        self.timeline.set_playhead(frame)
        self._update_time_label()
        if frame != self._detail_for:
            self._clear_detail()
        if mode != "keyframe" and not self.playing:
            self._zoom_changed()
        else:
            self.detail_timer.stop()
        self.server.request(frame, mode)  # type: ignore[arg-type]
        if self.second.active:
            self.second.follow(self.index, frame, mode)  # type: ignore[arg-type]
        if self.video is not None and self.video.proxy is not None:
            if mode != "keyframe" and not self.playing:
                self.exact_timer.start()
            else:
                self.exact_timer.stop()

    def _request_exact(self) -> None:
        if self.showing_proxy and not self.playing:
            self.full.request(self.current, "exact")

    # -- zoom -------------------------------------------------------------------------

    def zoom_in(self) -> None:
        self.view.zoom_by(KEY_STEP)

    def zoom_out(self) -> None:
        self.view.zoom_by(1 / KEY_STEP)

    def _clear_detail(self) -> None:
        self._detail_for = None
        self.detail_timer.stop()
        self.view.set_detail(None)

    def _zoom_changed(self) -> None:
        """Ask for the full-resolution frame once the view and the playhead rest."""
        if self.view.wants_detail() and not self.playing and self._detail_for != self.current:
            self.detail_timer.start()

    def _request_detail(self) -> None:
        video = self.video
        if video is None or self.playing or not self.view.wants_detail():
            return
        if self._detail_path != video.path:
            self.detail.attach(video.path, video.index)
            self._detail_path = video.path
        self.detail.request(self.current, "exact")

    def _detail_ready(self, shown: Shown) -> None:
        if (
            self.video is None
            or shown.generation != self.detail.generation
            or shown.requested != self.current
            or not shown.exact
            or self.playing
        ):
            return
        self._detail_for = shown.frame
        self.view.set_detail(shown.image)

    def step(self, delta: int) -> None:
        self.pause()
        self.seek(self.current + delta)

    def skip(self, seconds: float) -> None:
        self.pause()
        t = self.timeline.time_of(self.current) + seconds
        self.seek(self.timeline.frame_at_time(t))

    def jump_keyframe(self, direction: int) -> None:
        index = self.index
        if index is None:
            return
        self.pause()
        if direction > 0:
            target = index.keyframe_at_or_after(self.current + 1)
            if target >= len(index):
                return
        else:
            target = index.keyframe_at_or_before(self.current - 1) if self.current else None
            if target is None:
                return
        self.seek(target)

    def _scrubbed(self, frame: int, dragging: bool) -> None:
        self.pause()
        self.seek(frame, "keyframe" if dragging else "exact")

    def _frame_ready(self, shown: Shown) -> None:
        if self.video is None or shown.generation != self.server.generation:
            return
        if self._exact_for is not None and self._exact_for == shown.requested == self.current:
            return  # the exact frame is already on screen
        self._exact_for = None
        self.shown = shown.frame
        self._follow_path(shown.frame)
        self._show_image(shown.image)
        self._update_overlay()
        self._update_time_label()

    def _full_ready(self, shown: Shown) -> None:
        if (
            self.video is None
            or shown.generation != self.full.generation
            or shown.requested != self.current
            or self.playing
        ):
            return
        self._exact_for = shown.frame
        self.shown = shown.frame
        self._follow_path(shown.frame)
        self._show_image(shown.image)
        self._update_overlay()
        self._update_time_label()

    @property
    def showing_proxy(self) -> bool:
        return (
            self.video is not None
            and self.video.proxy is not None
            and self._exact_for != self.current
        )

    def _update_time_label(self) -> None:
        index = self.index
        if index is None:
            self.time_label.setText("--:--.---")
            self.frame_label.setText("")
            return
        now = format_time(self.timeline.time_of(self.current))
        total = format_time(self.timeline.duration)
        self.time_label.setText(f"{now} / {total}")
        key = " (keyframe)" if index.keyframe[self.current] else ""
        text = f"frame {self.current}{key}"
        if self.shown is not None and self.shown != self.current and not self.playing:
            text += f", showing keyframe {self.shown}"
        if self.showing_proxy:
            text += " · proxy"
        if self.pending_in is not None:
            text += f"  ·  In at {format_time(self.timeline.time_of(self.pending_in))}"
        self.frame_label.setText(text)

    # -- playback ---------------------------------------------------------------------

    @property
    def playing(self) -> bool:
        return self._play_from is not None

    def toggle_play(self) -> None:
        if self.playing:
            self.pause()
        elif self.index is not None:
            if self.current >= self._frames() - 1:
                self.seek(0)
            self._play_from = (time.monotonic(), self.timeline.time_of(self.current))
            self.detail_timer.stop()
            self._path_paused = False
            self._slowdowns = 0
            self._set_play_icon(True)
            self.play_timer.start()

    def pause(self) -> None:
        if self._play_from is not None:
            self._play_from = None
            self.play_timer.stop()
            self._set_play_icon(False)

    def _play_tick(self) -> None:
        if self._play_from is None or self.index is None:
            return
        wall, start = self._play_from
        t = start + (time.monotonic() - wall)
        if t >= self.timeline.duration:
            self.pause()
            self.seek(self._frames() - 1)
            return
        on_screen = self.timeline.time_of(self.shown if self.shown is not None else self.current)
        if t - on_screen > MAX_PLAY_LAG:
            # Behind: go on from the next frame, so every decoded frame is shown (smooth
            # slow motion instead of jumps).
            assert self.index is not None
            t = on_screen + self.index.seconds(self.index.frame_interval)
            self._play_from = (time.monotonic(), t)
            self._slowdowns += 1
            if self._slowdowns == SLOW_HINT_AFTER:
                proxy = self.video is not None and self.video.proxy is not None
                hint = "a faster disk" if proxy else "File > Make proxy"
                self.statusBar().showMessage(
                    f"Playback is slower than real time on this computer; {hint} makes it smooth"
                )
        frame = self.timeline.frame_at_time(t)
        # Never backwards: the frame asked for last may still be decoding, and asking for
        # an earlier one would seek.
        if frame > self.current:
            self.seek(frame, "play")

    # -- clips ------------------------------------------------------------------------

    def _pts(self, frame: int) -> int:
        assert self.index is not None
        return self.index.pts_of(frame)

    def _frame_of(self, pts: int) -> int:
        """Position of a stored marker pts (0 .. n)."""
        assert self.index is not None
        return self.index.boundary(pts)

    def mark_in(self) -> None:
        """Start a new clip at the frame on screen."""
        if self.annotations is None:
            return
        self.pending_in = self.current
        self.timeline.set_pending_in(self.current)
        self._refresh_shape_ranges()
        self._update_time_label()

    def mark_out(self) -> None:
        """End the clip started with In; it includes the frame on screen."""
        if self.annotations is None:
            return
        if self.pending_in is None:
            self.statusBar().showMessage("Mark In first (I)")
            return
        if self.current < self.pending_in:
            self.statusBar().showMessage("Out must be after In")
            return
        start, end = self._pts(self.pending_in), self._out_pts()
        self.pending_in = None
        self.timeline.set_pending_in(None)
        self._refresh_shape_ranges()
        event = self._put(Event(event_type="clip", pts_start=start, pts_end=end))
        self.selected = event.id
        self._refresh_clips()
        self._update_time_label()

    def _out_pts(self) -> int:
        """Out at the frame on screen: the start of the next frame (Out is exclusive)."""
        return self._pts(self.current + 1)

    def move_in(self) -> None:
        """Move the selected clip's In to the frame on screen."""
        event = self._selected_event()
        if event is None:
            return
        start = self._pts(self.current)
        if start >= event.pts_end:
            self.statusBar().showMessage("In must be before the clip's Out")
            return
        self._put(event.model_copy(update={"pts_start": start}))

    def move_out(self) -> None:
        """Move the selected clip's Out to the frame on screen (included)."""
        event = self._selected_event()
        if event is None:
            return
        end = self._out_pts()
        if end <= event.pts_start:
            self.statusBar().showMessage("Out must be after the clip's In")
            return
        self._put(event.model_copy(update={"pts_end": end}))

    def _edge_dragged(self, clip_id: str, edge: str, position: int, final: bool) -> None:
        """A clip edge dragged on the timeline: preview while dragging, save on release."""
        event = self.annotations.get(clip_id) if self.annotations else None
        if event is None or self.index is None:
            return
        start, end = self._frame_of(event.pts_start), self._frame_of(event.pts_end)
        if edge == "in":
            start = max(0, min(position, end - 1))
        else:
            end = min(self._frames(), max(position, start + 1))
        self.pause()
        # Show the frame at the edge: the first frame of the clip, or its last.
        self.seek(start if edge == "in" else end - 1, "exact" if final else "keyframe")
        if final:
            pts_start, pts_end = self._pts(start), self._pts(end)
            if (pts_start, pts_end) != (event.pts_start, event.pts_end):
                self._put(event.model_copy(update={"pts_start": pts_start, "pts_end": pts_end}))
            else:
                self._refresh_clips()
            return
        try:
            snapped = snap_frames(self.index, start, end).snapped
            snap = snapped.start, snapped.end
        except ValueError:
            snap = start, end
        marks = [
            ClipMark(m.id, start, end, *snap) if m.id == clip_id else m for m in self.timeline.clips
        ]
        self.timeline.set_clips(marks, clip_id)

    def _selected_event(self) -> Event | None:
        event = self.annotations.get(self.selected) if self.annotations and self.selected else None
        if event is None:
            self.statusBar().showMessage("Select a clip first")
        return event

    def cancel_mark(self) -> None:
        if self.marking_teams:
            self._stop_marking_teams()
            self._update_enabled()
            return
        if self.calibrating:
            self.stop_calibration()
            return
        if self.view.editing_area:
            self._stop_editing_area()
            return
        if self.labeler is not None:
            self._stop_labeling()
            return
        if self.drawing_area:
            self.cancel_area()
            return
        self.pending_in = None
        self.timeline.set_pending_in(None)
        self._refresh_shape_ranges()
        if self.selected is not None:
            self.selected = None
            self._refresh_clips()
        self._update_time_label()

    def periods(self) -> list[tuple[int, int]]:
        """The playing time marked for the open video (empty: none)."""
        return periods(self.annotations) if self.annotations is not None else []

    def toggle_period(self) -> None:
        """Turn the selected clips into playing time, or playing time back into clips."""
        if self.annotations is None:
            return
        ids = self.clip_list.selected_ids() or ([self.selected] if self.selected else [])
        events = [e for e in (self.annotations.get(i) for i in ids) if e is not None]
        if not events:
            self.statusBar().showMessage("Select a clip first: mark In and Out, then P")
            return
        to_period = not all(e.event_type == PERIOD for e in events)
        for event in events:
            self._put(event.model_copy(update={"event_type": PERIOD if to_period else "clip"}))
        self._refresh_clips()
        what = "playing time" if to_period else "clips"
        self.statusBar().showMessage(
            f"{len(events)} marked as {what}; tracking and the ball review use"
            f" {len(self.periods())} periods of playing time"
        )

    def delete_clips(self) -> None:
        if self.view.editing_area:
            self.view.delete_hovered_point()
            return
        if self.labeler is not None:
            self.clear_ball_label()
            return
        if self.drawing_area:
            self.remove_area_point()
            return
        if self.annotations is None:
            return
        ids = self.clip_list.selected_ids() or ([self.selected] if self.selected else [])
        # A suggested playing time is rejected by deleting it: no question.
        periods = [
            e
            for e in (self.annotations.get(i) for i in ids)
            if e is not None and e.event_type == PERIOD and not e.suggested
        ]
        if periods:
            what = "this playing time" if len(periods) == 1 else f"{len(periods)} playing times"
            others = len(ids) - len(periods)
            if others:
                what += f" and {others} clip{'s' if others > 1 else ''}"
            answer = QMessageBox.question(
                self,
                "Delete playing time",
                f"Delete {what}? Tracking, the ball review and exporting games use the"
                " playing time.",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        for event_id in ids:
            self.annotations.delete(event_id)
        self.selected = None
        self._refresh_clips()

    def confirm_suggestions(self) -> None:
        """Confirm the selected suggestions, or all of them if none is selected."""
        if self.annotations is None:
            return
        ids = self.clip_list.selected_ids() or ([self.selected] if self.selected else [])
        events = [e for e in (self.annotations.get(i) for i in ids) if e is not None]
        if not events:
            events = [e for e in self.annotations.events if _has_suggestion(e)]
        events = [e for e in events if _has_suggestion(e)]
        if not events:
            self.statusBar().showMessage("No suggestions to confirm")
            return
        paths = 0
        try:
            for event in events:
                if event.suggested:
                    self.annotations.confirm(event.id)
                if event.camera_path is not None and event.camera_path.suggested:
                    self.annotations.confirm_path(event.id)
                    paths += 1
        except OSError as exc:
            QMessageBox.critical(self, "Could not save the clip", str(exc))
        self._refresh_clips()
        what = f"{len(events)} suggestions confirmed"
        if paths:
            what += f" ({paths} camera paths)"
        self.statusBar().showMessage(what)

    def _put(self, event: Event) -> Event:
        """Save an event; a suggestion the user changed counts as reviewed."""
        assert self.annotations is not None
        if event.suggested:
            event = event.model_copy(update={"status": "confirmed"})
        try:
            stored = self.annotations.put(event)
        except OSError as exc:
            QMessageBox.critical(self, "Could not save the clip", str(exc))
            return event
        self._refresh_clips()
        return stored

    def _select_clip(self, event_id: str) -> None:
        """A plain click: this clip alone is selected."""
        self.clip_list.blockSignals(True)
        self.clip_list.clearSelection()
        self.clip_list.blockSignals(False)
        self.selected = event_id
        self._refresh_clips()

    def _toggle_clip(self, event_id: str) -> None:
        """Ctrl+click on the timeline: add the clip to the selection or take it out. The
        clip list holds the selection, shown or not."""
        for i in range(self.clip_list.topLevelItemCount()):
            item = self.clip_list.topLevelItem(i)
            if item.data(0, Qt.ItemDataRole.UserRole) == event_id:
                self.clip_list.blockSignals(True)
                item.setSelected(not item.isSelected())
                self.clip_list.blockSignals(False)
        ids = self.clip_list.selected_ids()
        if self.selected not in ids:
            self.selected = ids[-1] if ids else None
        self.timeline.set_clips(self.timeline.clips, self.selected, ids)
        self._update_enabled()
        if len(ids) > 1:
            self.statusBar().showMessage(
                f"{len(ids)} selected: export, delete or P act on all of them"
            )

    def _list_selection_changed(self) -> None:
        ids = self.clip_list.selected_ids()
        if len(ids) == 1 and ids[0] != self.selected and self.annotations is not None:
            self.selected = ids[0]
            event = self.annotations.get(ids[0])
            if event is not None:
                self.pause()
                self.seek(self._frame_of(event.pts_start))
            self.timeline.set_clips(self.timeline.clips, self.selected, ids)
        elif not ids and self.selected is not None:
            self.selected = None
            self.timeline.set_clips(self.timeline.clips, None)
        else:
            self.timeline.set_clips(self.timeline.clips, self.selected, ids)

    def _title_edited(self, item: QTreeWidgetItem, column: int) -> None:
        if column != 0 or self.annotations is None:
            return
        event = self.annotations.get(item.data(0, Qt.ItemDataRole.UserRole))
        title = item.text(0).strip() or None
        if event is not None and title != event.title:
            self._put(event.model_copy(update={"title": title}))

    def snapped_frames(self, event: Event) -> tuple[int, int]:
        """The frames the export copies for a clip (docs/decisions/0006)."""
        assert self.index is not None and event.pts_start is not None
        snapped = plan_clip(self.index, event.pts_start, event.pts_end).snapped
        return snapped.start, snapped.end

    def rename_clip(self) -> None:
        """Ask for a title for the selected clip or playing time; empty: the default."""
        event = self.annotations.get(self.selected) if self.annotations and self.selected else None
        if event is None:
            self.statusBar().showMessage("Select a clip first (click it on the timeline)")
            return
        what = "playing time" if event.event_type == PERIOD else "clip"
        title, ok = QInputDialog.getText(
            self, f"Rename the {what}", "Title:", text=event.title or ""
        )
        if ok and (title.strip() or None) != event.title:
            self._put(event.model_copy(update={"title": title.strip() or None}))

    def _rename_clip_at(self, event_id: str) -> None:
        self._select_clip(event_id)
        self.rename_clip()

    def clip_menu(self, event_id: str) -> QMenu:
        """The right-click menu of a clip's bar: what the clip list and the Clips menu do
        with the selected clip, for this one (it gets selected)."""
        self._select_clip(event_id)
        event = self.annotations.get(event_id) if self.annotations is not None else None
        menu = QMenu(self)
        if event is None:
            return menu
        period = event.event_type == PERIOD
        menu.addAction("Rename…", self.rename_clip)
        menu.addAction("Go to In", lambda: self.seek(self._frame_of(event.pts_start)))
        menu.addAction("Go to Out", lambda: self.seek(max(0, self._frame_of(event.pts_end) - 1)))
        menu.addSeparator()
        menu.addAction("Make it a clip" if period else "Make it playing time", self.toggle_period)
        if _has_suggestion(event):
            menu.addAction("Confirm suggestion", self.confirm_suggestions)
        menu.addAction("Export…", self.export_dialog)
        menu.addSeparator()
        menu.addAction("Delete", self.delete_clips)
        return menu

    def _clip_menu(self, event_id: str, pos) -> None:
        self.clip_menu(event_id).exec(pos)

    def _layers_toggled(self, expanded: bool) -> None:
        self.layers_action.setChecked(expanded)

    def _refresh_layers(self) -> None:
        """The timeline's mark layers from the annotations: team marks, and the point
        events (goals, corners, ...) in a layer per type."""
        if self.annotations is None or self.index is None:
            self.timeline.set_layers([])
            return
        layers = [self._team_mark_layer()]
        by_type: dict[str, list[LayerMark]] = {}
        for event in sorted(
            (e for e in self.annotations.events if not e.is_span), key=lambda e: e.pts
        ):
            t = self.timeline.time_of(self._frame_of(event.pts))
            name = event.event_type.replace("_", " ")
            text = f"{format_time(t)}: {event.title or name}"
            if event.suggested:
                text += " (suggested)"
            by_type.setdefault(event.event_type, []).append(LayerMark(t, 0.0, text, source=event))
        for i, (kind, marks) in enumerate(sorted(by_type.items())):
            color = EVENT_COLORS[i % len(EVENT_COLORS)]
            name = kind.replace("_", " ").capitalize()
            layers.append(MarkLayer(f"event:{kind}", name, color, tuple(marks)))
        layers += self._label_layers()
        self.timeline.set_layers(layers)

    # -- ball labels on the timeline --------------------------------------------------

    def _load_labels(self) -> None:
        """The video's labels file for the timeline, read only: never created here."""
        self._labels = None
        video = self.video
        if video is None or not video.index.content_hash:
            return
        from openpitch.core.schema.labels import LabelsError, find_labels

        path = find_labels(video.index.content_hash, video.path)
        if path is None:
            return
        try:
            self._labels = Labels.load(path)
        except (LabelsError, OSError, ValueError) as exc:
            self.statusBar().showMessage(f"{path.name} could not be read: {exc}")

    def shown_labels(self) -> Labels | None:
        """The labels the timeline shows: the labeler's while labeling."""
        return self.labeler.labels if self.labeler is not None else self._labels

    def label_stops(self) -> list[LabelStop]:
        """Every ball label, in frame order: frames done for the ball (with a ball or
        without), rejected candidates, spare balls."""
        labels = self.shown_labels()
        if labels is None:
            return []
        stops: list[LabelStop] = []
        done = set(labels.done_frames(BALL))
        for f in done:
            here = labels.at(f, BALL)
            balls = [b for b in here if b.verdict == "object"]
            if balls:
                stops.append(LabelStop(f, BALL_LABEL, balls[-1].source))
            else:  # "no ball" is only ever said by hand (N)
                stops.append(LabelStop(f, NO_BALL_LABEL, "manual"))
        for label in labels.labels:
            if label.cls == BALL and label.verdict == "not":
                stops.append(LabelStop(label.frame, NOT_BALL_LABEL, label.source))
            elif label.cls == SPARE:
                stops.append(LabelStop(label.frame, SPARE_LABEL, label.source))
        stops.sort(key=lambda s: (s.frame, s.kind))
        return stops

    def _label_layers(self) -> list[MarkLayer]:
        if self.index is None:
            return []
        stops = self.label_stops()
        by_kind: dict[str, list[LayerMark]] = {kind: [] for kind in LABEL_LAYERS}
        n = len(self.index)
        for stop in stops:
            if not 0 <= stop.frame < n:
                continue
            t = self.timeline.time_of(stop.frame)
            text = f"{format_time(t)}: {stop.kind} ({stop.source})"
            by_kind[stop.kind].append(LayerMark(t, 0.0, text, tall=True, source=stop))
        return [
            MarkLayer(f"labels:{kind}", name, color, tuple(by_kind[kind]))
            for kind, (name, color) in LABEL_LAYERS.items()
        ]

    def _labels_changed(self) -> None:
        """A label was set or cleared: show it on the timeline."""
        self._refresh_layers()

    def jump_label(self, direction: int, kind: str | None = None) -> None:
        """Go to the next (1) or previous (-1) ball label, of ``kind`` only if given. The
        no-ball jumps are for checking those labels, so they turn label mode on (click
        the ball, Backspace clears, N keeps it)."""
        if self.video is None:
            return
        stops = [s for s in self.label_stops() if kind is None or s.kind == kind]
        if not stops:
            what = f"{kind} labels" if kind else "ball labels"
            self.statusBar().showMessage(f"No {what}: Analysis > Label the ball (B)")
            return
        if direction > 0:
            ahead = [i for i, s in enumerate(stops) if s.frame > self.current]
        else:
            ahead = [i for i, s in enumerate(stops) if s.frame < self.current][::-1]
        if not ahead:
            where = "after" if direction > 0 else "before"
            self.statusBar().showMessage(f"No more labels {where} here")
            return
        i = ahead[0]
        here = [s for s in stops if s.frame == stops[i].frame]
        if kind == NO_BALL_LABEL and self.labeler is None:
            self.toggle_labeling()
        self.pause()
        self.seek(stops[i].frame)
        first = next(j for j, s in enumerate(stops) if s.frame == stops[i].frame)
        what = ", ".join(f"{s.kind} ({s.source})" for s in here)
        self.statusBar().showMessage(f"label {first + 1} of {len(stops)}: {what}")

    def _refresh_clips(self) -> None:
        self._refresh_layers()
        events = _clip_events(self.annotations)
        marks: list[ClipMark] = []
        # Several clips selected (Ctrl+click) stay selected while one of them is edited.
        keep = set(self.clip_list.selected_ids())
        if self.selected not in keep:
            keep = {self.selected} if self.selected else set()
        self.clip_list.blockSignals(True)
        self.clip_list.clear()
        clip_number = period_number = 0
        for event in events:
            period = event.event_type == PERIOD
            start, end = self._frame_of(event.pts_start), self._frame_of(event.pts_end)
            try:
                snap_start, snap_end = self.snapped_frames(event)
                t0, t1 = self.timeline.time_of(snap_start), self.timeline.time_of(snap_end)
                exported = f"{format_time(t0)} – {format_time(t1)}"
            except ValueError as exc:
                snap_start, snap_end, exported = start, end, f"not exportable: {exc}"
            if period:
                period_number += 1
                exported = "playing time"
                default = f"Playing time {period_number}"
                label = event.title or f"Game {period_number}"
            else:
                clip_number += 1
                default = f"Clip {clip_number}"
                label = event.title or default
            if event.suggested:
                exported = (
                    f"suggested ({event.confidence:.1f}), C confirms"
                    if (event.confidence is not None)
                    else "suggested, C confirms"
                )
            path = event.camera_path
            keys: tuple[int, ...] = ()
            if path is not None:
                keys = tuple(self._frame_of(k.pts) for k in path.keys)
                exported += f" · camera path, {len(path.keys)} keyframes"
                if path.suggested:
                    exported += " (suggested, C confirms)"
                if self.virtual is not None and fits(path, self.virtual.layout) is False:
                    exported += " (made for another stitch)"
            t_in, t_out = self.timeline.time_of(start), self.timeline.time_of(end)
            tip = (
                f"{event.title or default}\nIn {format_time(t_in)}, Out {format_time(t_out)},"
                f" {format_time(t_out - t_in)} long\n{exported}\n"
                "Double-click to rename, right-click for more"
            )
            marks.append(
                ClipMark(
                    event.id,
                    start,
                    end,
                    snap_start,
                    snap_end,
                    period,
                    event.suggested,
                    keys,
                    path is not None and path.suggested,
                    label,
                    tip,
                )
            )
            item = QTreeWidgetItem(
                [
                    event.title or default,
                    format_time(t_in),
                    format_time(t_out),
                    format_time(t_out - t_in),
                    exported,
                ]
            )
            item.setData(0, Qt.ItemDataRole.UserRole, event.id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
            if period:
                font = item.font(0)
                font.setItalic(True)
                for column in range(item.columnCount()):
                    item.setFont(column, font)
            self.clip_list.addTopLevelItem(item)
            if event.id in keep:
                item.setSelected(True)
        self.clip_list.blockSignals(False)
        if self.selected is not None and self.selected not in {m.id for m in marks}:
            self.selected = None
        self.timeline.set_clips(marks, self.selected, self.clip_list.selected_ids())
        self._refresh_shape_ranges()
        self._update_enabled()

    # -- export -----------------------------------------------------------------------

    def export_dialog(self) -> None:
        if self.video is None or self.job is not None:
            return
        chosen = set(self.clip_list.selected_ids())
        if chosen:  # selected: exported, playing time too
            events = [e for e in _clip_events(self.annotations) if e.id in chosen]
        else:
            events = _exportable(self.annotations)
        if not events:
            return
        directory = QFileDialog.getExistingDirectory(
            self, f"Export {len(events)} clip(s) to", self._export_start_dir()
        )
        if directory:
            self.export_dir = Path(directory)
            self.export(events, self.export_dir)

    def export(self, events: list[Event], directory: Path) -> Job:
        """Export clips in a worker process; returns the running job. Clips of a panorama
        with a camera path are rendered through it (1080p), the others copied, with the
        video's data for their range (docs/decisions/0026)."""
        assert self.video is not None and self.index is not None
        ranges = [(e.pts_start, e.pts_end) for e in events]
        outputs = unique_outputs(self.video.path, self.index, ranges, directory)  # type: ignore[arg-type]
        panorama = self.virtual is not None
        requests = [
            ClipRequest(dst, pts_in, pts_out, e.camera_path if panorama else None)
            for dst, (pts_in, pts_out), e in zip(outputs, ranges, events, strict=True)
        ]
        return self._run_job(
            Job(export_clips, self.video.path, requests, carry=True),
            f"Exporting {len(requests)} clip(s)…",
            "Export",
            self._exported,
        )

    def _export_start_dir(self) -> str:
        """Where the export dialog starts: the last export folder, else the video's folder
        if clips can be written there, else the home folder."""
        if self.export_dir is not None and self.export_dir.is_dir():
            return str(self.export_dir)
        if self.video is not None and os.access(self.video.path.parent, os.W_OK):
            return str(self.video.path.parent)
        return str(Path.home())

    def _show_saved_location(self) -> None:
        video, annotations = self.video, self.annotations
        away = (
            video is not None
            and annotations is not None
            and annotations.path.parent != video.path.parent
        )
        self.saved_label.setVisible(away)
        if away:
            self.saved_label.setText("Clips saved outside the video's folder")
            self.saved_label.setToolTip(
                f"The video's folder is read-only, so clips are saved in\n{annotations.path}"
                "\nThey are not next to the video: copying the video does not copy them."
            )

    def _exported(self, results) -> None:
        folder = Path(results[0].output).parent if results else ""
        rendered = [r for r in results if hasattr(r, "maps")]
        text = f"Exported {len(results)} clip(s) to {folder}"
        carried = [r for r in results if getattr(r, "carried", None)]
        if carried:
            text += ", with the video's data for their ranges"
        if rendered:
            text += f", {len(rendered)} rendered through their camera path"
            if any(r.fits is False for r in rendered):
                text += " (some made for another stitch of the panorama)"
        self.statusBar().showMessage(text)

    def make_proxy(self) -> Job | None:
        """Make a preview proxy of the open video in a worker process, then use it."""
        if self.video is None or self.job is not None:
            return None
        path = self.video.path

        def done(_proxy_path) -> None:
            self.statusBar().showMessage(f"Made a proxy for {path.name}")
            self.use_proxy = True
            self.use_proxy_action.setChecked(True)
            if self.video is not None and self.video.path == path:
                self._reopen()

        return self._run_job(
            Job(make_proxy, path), f"Making a proxy of {path.name}…", "Proxy", done
        )

    def detection_settings(self) -> dict:
        """``detect_video`` keyword arguments from Analysis > Detection settings."""
        from openpitch.core.detect import TileSpec

        tiles = None
        if self.tiles_action.isChecked():
            # Tiles only over the pitch area, if there is one: they are for the small,
            # distant players and the ball, and this needs far fewer of them.
            area = self.view.area
            tiles = TileSpec(area=tuple(tuple(p) for p in area) if area else None)
        return {
            **self.detect_options,
            "tiles": tiles,
            "stride": 2 if self.stride2_action.isChecked() else 1,
        }

    def detect(self) -> Job | None:
        """Detect players and ball candidates in the open video as a job, with the
        settings of Analysis > Detection settings, then track them (pitch area, ball
        selection) and show the result. Only offered when a detector backend works here.
        A run with the same settings continues where it stopped."""
        if self.video is None or self.job is not None or self.detect_reason:
            return None
        from openpitch.core.detect.run import output_for

        path = self.video.path
        options = self.detection_settings()
        spans = self.periods() or None
        output = output_for(
            path,
            detector=options.get("detector"),
            tiles=options["tiles"],
            stride=options["stride"],
            periods=spans,
        )

        def done(result) -> None:
            self.statusBar().showMessage(
                f"Detected {result.detections} objects in {result.frames} frames"
                f" ({result.fps:.1f} frames/s); tracking…"
            )
            if self.video is not None and self.video.path == path:
                self.loader.load(Path(result.output))
                self.track(Path(result.output))

        label = f"Detecting players in {path.name}…"
        job = Job(detect_video, path, output, periods=spans, **options)
        return self._run_job(job, label, "Detection", done)

    def _detections_file(self) -> Path | None:
        """The detection run behind the analysis on screen: itself, or the one a tracked
        analysis was made from (so that changing the pitch area can track again). Until
        an analysis has loaded, the one found next to the video."""
        if self.overlay is None or self.overlay_path is None:
            found = self._found_detections
            if found is None or self.video is None:
                return None
            content_hash, path = found
            return path if content_hash == self.video.index.content_hash else None
        params = self.overlay.analysis.header.params
        if params.get("stage") == "detect":
            return self.overlay_path
        if params.get("stage") != "track":
            return None
        name = (params.get("detections") or {}).get("file")
        if name:
            source = self.overlay_path.with_name(name)
            if source.exists():
                return source
        return None

    # -- camera motion ----------------------------------------------------------------

    def _load_motion(self) -> None:
        """Load the open video's motion file, if it has one."""
        from openpitch.core.schema.motion import MotionError, MotionTrack, find_motion

        self.motion, self.motion_path = None, None
        video = self.video
        if video is None or not video.index.content_hash:
            return
        path = find_motion(video.index.content_hash, video.path)
        if path is None:
            return
        try:
            self.motion, self.motion_path = MotionTrack.load(path), path
        except (MotionError, OSError) as exc:
            self.statusBar().showMessage(f"Could not read the camera motion: {exc}")
        self._want_smoothing()

    def _warp(self, frame: int):
        """The frame's picture mapped to the reference picture, if the camera moved."""
        return self.motion.at(frame) if self.motion is not None else None

    def measure_motion(self) -> Job | None:
        """Measure how the camera moved (sway on a mast, a knock) as a job; afterwards
        the pitch area stays in place in every frame, and Track players uses it."""
        if self.video is None or self.job is not None or self.motion_reason:
            return None
        from openpitch.core.motion.run import motion_video

        path = self.video.path

        def done(result) -> None:
            from openpitch.core.motion.summary import summarize_video_motion

            moved = ""
            try:
                d = summarize_video_motion(path, result.output).displacement
            except (ValueError, OSError):
                d = None
            if d is not None:
                moved = f", the worst point a median {d.median:.1f} px (95th {d.p95:.1f})"
            self.statusBar().showMessage(
                f"Camera motion: {result.moved} of {result.frames} frames moved by a pixel"
                f" or more (at most {result.max_displacement:.0f} px{moved}). Track players"
                " again to use it."
            )
            if self.video is not None and self.video.path == path:
                self._load_motion()
                self._update_overlay()

        label = f"Measuring the camera motion of {path.name}…"
        return self._run_job(Job(motion_video, path), label, "Camera motion", done)

    # -- whistles ---------------------------------------------------------------------

    def _load_whistles(self) -> None:
        """Load the open video's whistles file, if it has one, onto the timeline."""
        from openpitch.core.events.whistles import RefereeSpec
        from openpitch.core.schema.whistles import WhistlesError, WhistlesFile, find_whistles

        self.whistles, self.whistles_path = None, None
        self.timeline.set_whistles([])
        video = self.video
        if video is None or not video.index.content_hash:
            return
        path = find_whistles(video.index.content_hash, video.path)
        if path is None:
            return
        try:
            self.whistles, self.whistles_path = WhistlesFile.load(path), path
        except (WhistlesError, OSError) as exc:
            self.statusBar().showMessage(f"Could not read the whistles: {exc}")
            return
        end_seconds = RefereeSpec.model_validate(
            self.whistles.header.params.get("referee", {})
        ).end_seconds
        first = float(int(video.index.pts[0]) * video.index.time_base)
        marks = [
            WhistleMark(
                t=w.start - first,
                seconds=w.seconds,
                pitch=w.pitch,
                peak=w.peak,
                referee=w.referee,
                tall=w.referee and w.seconds >= end_seconds,
            )
            for w in self.whistles.whistles
        ]
        self.timeline.set_whistles(marks, self.all_whistles_action.isChecked())

    def _toggle_all_whistles(self) -> None:
        self.timeline.set_whistles(self.timeline.whistles, self.all_whistles_action.isChecked())

    def jump_whistle(self, direction: int) -> None:
        """Go to the next (1) or previous (-1) referee whistle (any shown whistle with
        "Show all whistle-like sounds")."""
        if self.video is None:
            return
        shown = self.timeline.shown_whistles
        if not shown:
            self.statusBar().showMessage(
                "No whistles: Analysis > Suggest playing time from whistles finds them"
            )
            return
        # A whistle starts inside a frame: the frame it starts in counts as "here".
        here = self.timeline.frame_at_time
        if direction > 0:
            targets = [w for w in shown if here(w.t) > self.current]
        else:
            targets = [w for w in shown if here(w.t) < self.current][::-1]
        if not targets:
            where = "after" if direction > 0 else "before"
            self.statusBar().showMessage(f"No more whistles {where} here")
            return
        target = targets[0]
        self.pause()
        self.seek(here(target.t))
        self.statusBar().showMessage(target.describe())

    def whistles_dialog(self) -> None:
        if self.video is None or self.job is not None:
            return
        from openpitch.core.video.footage import match_files
        from openpitch.studio.whistles import MatchFilesDialog

        dialog = MatchFilesDialog(match_files(self.video.path), self)
        if dialog.exec() and dialog.checked_paths():
            self.suggest_playing_time(dialog.checked_paths())

    def suggest_playing_time(self, paths: list[Path]) -> Job | None:
        """Find the whistles of ``paths`` (the recordings of a match) as a job, suggest
        the playing time and seed it into every video's annotations; the open video's
        through the annotations Studio holds, so its suggestions appear at once."""
        if self.video is None or self.job is not None or not paths:
            return None
        from openpitch.core.events.whistles import STAGE, period_events, playing_time

        path = self.video.path

        def done(result) -> None:
            mine = [s for s in result.periods if Path(s.path).resolve() == path.resolve()]
            seeded = None
            if self.video is not None and self.video.path == path and self.annotations:
                events = period_events(
                    mine, self.annotations.header.video.content_hash, **self.whistle_options
                )
                try:
                    seeded = self.annotations.seed(events, STAGE)
                except OSError as exc:
                    QMessageBox.critical(self, "Could not save the suggestions", str(exc))
                self._refresh_clips()
                self._load_whistles()
            elif mine:
                from openpitch.core.events.whistles import apply_periods

                apply_periods(mine, **self.whistle_options)
            pitch = (
                f"referee whistle {result.referee_pitch:.0f} Hz"
                if result.referee_pitch
                else "no referee pitch found (too few clear whistles), every steady whistle counted"
            )
            if result.periods:
                halves = "1 half" if result.halves == 1 else f"{result.halves} halves"
                found = f"{halves} of playing time suggested"
                files = len({s.path for s in result.periods})
                if files > 1:
                    found += f" over {files} files"
                if seeded is not None and not seeded.added and not seeded.replaced:
                    found += "; nothing new here, the suggestions were reviewed already"
                elif mine:
                    found += ": review the hatched ones (C confirms)"
            else:
                found = "no playing time found"
            self.statusBar().showMessage(
                f"Whistles: {pitch}, {result.referee_count} referee whistles in"
                f" {len(result.files)} files; {found}"
            )

        label = f"Finding whistles in {len(paths)} files…"
        job = Job(
            playing_time, [str(p) for p in paths], seed_except=[str(path)], **self.whistle_options
        )
        return self._run_job(job, label, "Whistles", done)

    def track(self, source: Path | None = None) -> Job | None:
        """Track the players of a detection run (default: the one on screen) on the CPU,
        only those on the pitch if there is a pitch area, choose the ball, then show the
        result."""
        source = source if isinstance(source, Path) else self._detections_file()
        if self.video is None or self.job is not None or source is None:
            return None
        path = self.video.path

        def done(result) -> None:
            ball = (
                f"; ball in {result.ball_frames} frames ({result.ball_interpolated} interpolated)"
                if result.ball_segments
                else ""
            )
            self.statusBar().showMessage(f"{result.tracks} tracks in {result.frames} frames{ball}")
            if self.video is not None and self.video.path == path:
                self.loader.load(Path(result.output))

        label = f"Tracking players in {source.name}…"
        job = Job(
            track_analysis,
            source,
            area=self.view.area,
            periods=self.periods() or None,
            motion=self.motion_path,
            fixed_points=self._field_marks(),
        )
        return self._run_job(job, label, "Tracking", done)

    def _field_marks(self) -> list[tuple[float, float]] | None:
        """The clicked marks (cones), never taken for the ball."""
        from openpitch.core.pitch.project import cone_marks

        view = self.annotations.view(DEFAULT_VIEW) if self.annotations else None
        return cone_marks(view) or None

    def _track_reason(self) -> str | None:
        """Why Track players is unavailable now, or None when it is available."""
        if self.video is None:
            return "Open a video first."
        if self.job is not None:
            return f"Waits for {self._job_title.lower()} to finish."
        if self._detections_file() is not None:
            return None
        if self._loading_analysis is not None:
            return f"Waits for {self._loading_analysis.name} to load."
        if self.overlay is not None:
            return (
                "The analysis on screen is not a detection run, nor tracked from one that"
                " is still next to it. Open one with File > Open analysis."
            )
        return "Detect players first: tracking follows the players of a detection run."

    def _tracking_file(self) -> Path | None:
        """The tracked analysis to follow: the one on screen if it is tracked, else the
        newest tracked file of the video."""
        if self.video is None or self.annotations is None:
            return None
        overlay = self.overlay
        if (
            overlay is not None
            and self.overlay_path is not None
            and overlay.analysis.header.params.get("stage") == "track"
        ):
            return self.overlay_path
        from openpitch.core.stitch.follow import find_tracking

        return find_tracking(self.video.path, self.annotations.header.video.content_hash)

    def follow_action_job(self) -> Job | None:
        """Suggest camera paths that follow the action for the selected clips (else the
        clip at the playhead), as a job; they are put into the annotations Studio holds."""
        if self.video is None or self.job is not None or self.annotations is None:
            return None
        if self.virtual is None:
            self.statusBar().showMessage("Following the action needs a panorama")
            return None
        from openpitch.core.stitch.follow import ClipSpan, apply_paths, follow_clips

        ids = self.clip_list.selected_ids()
        events = [e for e in (self.annotations.get(i) for i in ids) if e is not None]
        events = [e for e in events if e.is_span]
        if not events:
            here = self._clip_at(self.current)
            events = [here] if here is not None else []
        if not events:
            self.statusBar().showMessage("Select a clip to follow, or move the playhead into one")
            return None
        tracking = self._tracking_file()
        if tracking is None:
            self.statusBar().showMessage(
                "Following the action needs tracking: Analysis > Detect players, then Track"
            )
            return None
        spans = [ClipSpan(id=e.id, pts_start=e.pts_start, pts_end=e.pts_end) for e in events]
        path = self.video.path

        def done(result) -> None:
            if self.video is None or self.video.path != path or self.annotations is None:
                return
            try:
                applied = apply_paths(self.annotations, result.paths)
            except OSError as exc:
                QMessageBox.critical(self, "Could not save the camera paths", str(exc))
                return
            self._refresh_clips()
            self._path_paused = False
            self._follow_path(self.shown if self.shown is not None else self.current)
            if self._raw_image is not None:
                self._show_image(self._raw_image)
                self._update_overlay()
            kept = f", {applied.kept} kept (reviewed or made by hand)" if applied.kept else ""
            nobody = len(spans) - len(result.paths)
            none = f", {nobody} with nobody to follow" if nobody else ""
            self.statusBar().showMessage(
                f"Camera path suggested for {applied.applied} clips{kept}{none}; C confirms"
            )

        job = Job(follow_clips, path, tracking, spans, layout=self.virtual.layout)
        return self._run_job(job, f"Following the action in {len(spans)} clip(s)…", "Follow", done)

    # -- virtual camera ---------------------------------------------------------------

    def _find_panorama(self, video: OpenedVideo):
        """The panorama layout of the open video (None: not a panorama, or no OpenCV)."""
        if self.virtual_reason:
            return None
        from openpitch.core.stitch.view import find_layout

        return find_layout(video.path, video.info.provenance)

    @property
    def _panini(self) -> bool:
        return self.virtual is not None and self.virtual.panini

    def _set_virtual(self, layout) -> None:
        self.virtual = VirtualCamera(layout) if layout is not None else None
        self.virtual_on = False
        self._curves.clear()
        self._path_warned.clear()
        self._apply_virtual()

    def toggle_virtual(self) -> None:
        """The virtual camera on or off (from the overview: to the camera)."""
        if self.virtual is None:
            return
        if self.virtual_on and not self.virtual.panini:
            self._leave_virtual()
            return
        self._enter_virtual(panini=False)

    def toggle_panini(self) -> None:
        """The overview of the whole width on, or back to where it was before."""
        if self.virtual is None:
            return
        if self.virtual_on and self.virtual.panini:
            if self._back_to_camera:
                self._enter_virtual(panini=False)
            else:
                self.virtual.set_panini(False)
                self._leave_virtual()
            return
        self._back_to_camera = self.virtual_on
        self._enter_virtual(panini=True)

    def _enter_virtual(self, panini: bool) -> None:
        assert self.virtual is not None
        # The tools that click on the panorama work on the panorama itself.
        self.stop_calibration()
        if self.drawing_area:
            self.cancel_area()
        if self.view.editing_area:
            self._stop_editing_area()
        self._stop_labeling()
        self.view.zoom_fit()
        self.virtual.set_panini(panini)
        self.virtual_on = True
        self._path_paused = False
        self._follow_path(self.shown if self.shown is not None else self.current)
        self._apply_virtual()
        self.statusBar().showMessage(
            "Virtual camera: drag to look around, the wheel zooms; Shift+V the overview,"
            " V back to the panorama"
            if not panini
            else "Overview of the whole width; Shift+V back, V the virtual camera"
        )

    def _leave_virtual(self) -> None:
        if self.virtual_on:
            self.virtual_on = False
            self._apply_virtual()

    def _apply_virtual(self) -> None:
        """Show the picture, overlays and labels for the current mode."""
        on = self.virtual_on and self.virtual is not None
        self.view.virtual = on
        if on:
            assert self.virtual is not None
            view = self.virtual.view
            self.view.source_size = (view.width, view.height)
            self.view.area_map = self._area_in_view
            self.view_label.setText(self.virtual.describe())
        else:
            if self.video is not None:
                self.view.source_size = (self.video.info.width, self.video.info.height)
            self.view.area_map = None
            self.view_label.setText("")
        if self._raw_image is not None:
            self._show_image(self._raw_image)
        self._update_overlay()
        self._update_enabled()

    # -- camera paths -------------------------------------------------------------------

    def _clip_at(self, frame: int) -> Event | None:
        """The clip shown at ``frame``: the selected one if it covers the frame, else the
        last one that does."""
        if self.index is None or self.annotations is None:
            return None
        pts = self._pts(frame)
        covering = [e for e in _clip_events(self.annotations) if e.pts_start <= pts < e.pts_end]
        for event in covering:
            if event.id == self.selected:
                return event
        return covering[-1] if covering else None

    def _path_curve(self, event: Event) -> PathCurve | None:
        path = event.camera_path
        if path is None:
            return None
        cached = self._curves.get(event.id)
        if cached is None or cached[0] is not path:
            cached = (path, PathCurve(path))
            self._curves[event.id] = cached
        return cached[1]

    def _follow_path(self, frame: int | None) -> None:
        """Point the virtual camera along the camera path of the clip at ``frame``,
        unless the user moved the view since the last seek."""
        if (
            frame is None
            or self._path_paused
            or not self.virtual_on
            or self.virtual is None
            or self.virtual.panini
        ):
            return
        event = self._clip_at(frame)
        curve = self._path_curve(event) if event is not None else None
        if curve is None:
            return
        assert event is not None and event.camera_path is not None
        yaw, pitch, fov = curve.at(self._pts(frame))
        self.virtual.set_view(
            self.virtual.camera.model_copy(update={"yaw": yaw, "pitch": pitch, "fov": fov})
        )
        self.view_label.setText(self.virtual.describe())
        if (
            fits(event.camera_path, self.virtual.layout) is False
            and event.id not in self._path_warned
        ):
            self._path_warned.add(event.id)
            self.statusBar().showMessage(
                "This clip's camera path was made for another stitch of the panorama: it may"
                " look elsewhere than intended"
            )

    def _path_target(self) -> Event | None:
        """The clip a keyframe action works on, with a message when there is none."""
        if not (self.virtual_on and self.virtual is not None and not self.virtual.panini):
            self.statusBar().showMessage(
                "Camera keyframes are set in the virtual camera (V) of a panorama"
            )
            return None
        event = self._clip_at(self.current)
        if event is None:
            self.statusBar().showMessage("Camera keyframes belong to a clip: go inside one")
        return event

    def _key_tolerance(self) -> int:
        assert self.index is not None
        return self.index.frame_interval

    def set_camera_key(self) -> None:
        """Set a keyframe of the clip's camera path here, from the current view."""
        event = self._path_target()
        if event is None:
            return
        assert self.virtual is not None
        view = self.virtual.camera
        key = CameraKey(pts=self._pts(self.current), yaw=view.yaw, pitch=view.pitch, fov=view.fov)
        old = event.camera_path
        moved = key_near(old, key.pts, self._key_tolerance()) is not None
        layout = layout_id(self.virtual.layout) if old is None else None
        path = path_with_key(old, key, self._key_tolerance(), layout)
        self._put(event.model_copy(update={"camera_path": path}))
        self._path_paused = False
        self.statusBar().showMessage(
            f"Camera keyframe {'moved' if moved else 'set'}: {self.virtual.describe()}"
            f" ({len(path.keys)} in this clip)"
        )

    def delete_camera_key(self) -> None:
        """Delete the keyframe of the clip's camera path here (within a frame)."""
        event = self._path_target()
        if event is None:
            return
        if event.camera_path is None:
            self.statusBar().showMessage("This clip has no camera path")
            return
        path = path_without_key(event.camera_path, self._pts(self.current), self._key_tolerance())
        if path is event.camera_path:
            self.statusBar().showMessage("No camera keyframe here")
            return
        self._put(event.model_copy(update={"camera_path": path}))
        self._path_paused = False
        self._follow_path(self.current)
        if self._raw_image is not None:
            self._show_image(self._raw_image)
            self._update_overlay()
        left = len(path.keys) if path is not None else 0
        self.statusBar().showMessage(f"Camera keyframe deleted ({left} left in this clip)")

    def _area_in_view(self, points):
        if self.virtual is None or self.video is None:
            return []
        return self.virtual.polygon(points, (self.video.info.width, self.video.info.height))

    def _show_image(self, image: QImage | None) -> None:
        """A decoded frame, through the virtual camera when it is on."""
        self._raw_image = image
        if image is not None and self.virtual_on and self.virtual is not None:
            image = self.virtual.render(image)
        self.view.set_image(image)

    def _view_dragged(self, dx: float, dy: float) -> None:
        if self.virtual_on and self.virtual is not None:
            self.virtual.pan(dx, dy)
            self._path_paused = True
            self.view_timer.start()

    def _view_zoomed(self, steps: float) -> None:
        if self.virtual_on and self.virtual is not None:
            self.virtual.zoom(steps)
            self._path_paused = True
            self.view_timer.start()

    def _view_changed(self) -> None:
        if self.virtual_on:
            self._apply_virtual()

    def _toggle_proxy(self, checked: bool) -> None:
        self.use_proxy = checked
        self._reopen()

    def _reopen(self) -> None:
        """Open the current video again (e.g. with or without its proxy), keeping the
        position."""
        if self.video is None:
            return
        frame, path = self.current, self.video.path
        self._reopen_at = frame
        self.open(path)

    # -- second camera ----------------------------------------------------------------

    def open_second_dialog(self) -> None:
        if self.video is None:
            return
        start = str(self.video.path.parent.parent)
        path, _ = QFileDialog.getOpenFileName(self, "Open second camera", start, VIDEO_FILTER)
        if path:
            self.open_second(Path(path))

    def open_second(self, path: Path, sync: SyncResult | None = None) -> Job | None:
        """Show ``path`` next to the main video. Without ``sync`` it is synchronized by
        audio, as a job, which is returned."""
        if self.video is None:
            return None
        original = camera_original(Path(path))
        path = original if original is not None else Path(path)
        if path == self.video.path:
            QMessageBox.warning(self, "Second camera", "This is the video that is open.")
            return None
        if self.second.active:
            self.close_second()
        self._stop_labeling()  # one or the other: they share the Alt+arrow keys
        self.second.open(path, use_proxy=self.use_proxy)
        self.second.sync = sync
        self.second.follow(self.video.index, self.current)  # shown once it is open
        self.second_view.set_image(None)
        self.second_view.placeholder = f"Opening {camera_name(path)}…"
        self.second_view.source_size = None
        self.second_view.show()
        self._layout_pictures()
        self._update_second_label()
        self._update_enabled()
        return self.sync_second() if sync is None else None

    def open_stitch_dialog(self) -> None:
        if self.video is None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Open stitch file", str(self.video.path.parent), STITCH_FILTER
        )
        if path:
            self.open_from_stitch(Path(path))

    def open_from_stitch(self, path: Path, second: Path | None = None) -> bool:
        """Open the other camera of the stitch file ``path`` (``second``: where it is,
        if not where the stitch file says) with the stitch's sync."""
        from openpitch.core.stitch.run import StitchSources

        if self.video is None:
            return False
        try:
            stitch = StitchSources.load(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Not a stitch file", f"{path.name}: {exc}")
            return False
        own = self.video.index.content_hash
        if own == stitch.left_hash:
            other, other_hash, sync = stitch.right, stitch.right_hash, stitch.sync
        elif own == stitch.right_hash:
            other, other_hash, sync = stitch.left, stitch.left_hash, stitch.sync.swapped()
        else:
            QMessageBox.warning(
                self, "Another recording", f"{path.name} was not made from the open video."
            )
            return False
        if second is None:
            second = Path(other)
            if not second.is_absolute():
                second = path.parent / second
            if not second.is_file():
                found, _ = QFileDialog.getOpenFileName(
                    self, f"Where is {second.name}?", str(path.parent), VIDEO_FILTER
                )
                if not found:
                    return False
                second = Path(found)
        self.open_second(second, sync=sync)
        self.second.expected_hash = other_hash
        # The camera on the left of the stitch goes on the left here too.
        self.second_left = own == stitch.right_hash
        self._layout_pictures()
        self._update_second_label()
        self.statusBar().showMessage(f"Sync from {path.name}")
        return True

    def sync_second(self) -> Job | None:
        """Synchronize the second camera with the main one by their audio (a job)."""
        if self.video is None or self.second.path is None or self.job is not None:
            return None
        main, other = self.video.path, self.second.path

        def done(result: SyncResult) -> None:
            if self.second.path != other:
                return
            self.second.set_sync(result)
            self._update_second_label()
            self.statusBar().showMessage(describe_sync(result, 0.0))

        def failed(message: str) -> None:
            if self.second.path != other:
                return
            first = message.split("\n", 1)[0]
            no_sound = first.startswith("SyncError")
            reason = first.split(": ", 1)[-1]
            self._update_second_label()
            self.statusBar().showMessage(
                f"No sync from the audio ({reason}). Set the offset by hand:"
                " Second camera > Set offset…, Alt+arrows to nudge"
            )
            if not no_sound:
                QMessageBox.warning(self, "Synchronizing failed", message)

        job = Job(sync_videos, main, other)
        label = f"Synchronizing {camera_name(other)} by audio…"
        return self._run_job(job, label, "Synchronizing", done, failed)

    def set_offset_dialog(self) -> None:
        if not self.second.active:
            return
        value, ok = QInputDialog.getDouble(
            self,
            "Second camera offset",
            "Seconds the second camera started after the main one (negative: before):",
            self.second.offset,
            -86400.0,
            86400.0,
            4,
        )
        if ok:
            self.set_second_offset(value)

    def set_second_offset(self, offset: float) -> None:
        self.second.set_offset(offset)
        self._update_second_label()

    def nudge_second(self, frames: int = 0, seconds: float = 0.0) -> None:
        """Show the second camera ``frames`` of its frames plus ``seconds`` later."""
        if not self.second.active:
            return
        self.second.nudge(frames * self.second.frame_seconds() + seconds)
        self._update_second_label()

    def swap_sides(self) -> None:
        self.second_left = not self.second_left
        self._layout_pictures()

    def toggle_seam_view(self) -> None:
        self.seam_view = not self.seam_view and self.second.active
        self._layout_pictures()
        self._update_enabled()

    def close_second(self) -> None:
        if self.job is not None and self._job_title == "Synchronizing":
            self.job.cancel()
        self.second.close()
        self.second_view.hide()
        self.second_view.set_image(None)
        self.second_view.set_caption("")
        self.second_left = self.seam_view = False
        self._layout_pictures()
        self._update_second_label()
        self._update_enabled()

    def _layout_pictures(self) -> None:
        row = self.pictures_row
        row.removeWidget(self.view)
        row.removeWidget(self.second_view)
        first, last = (
            (self.second_view, self.view) if self.second_left else (self.view, self.second_view)
        )
        row.addWidget(first, 1)
        row.addWidget(last, 1)
        seam = self.seam_view and self.second.active
        row.setSpacing(0 if seam else 4)
        # The seam view: the left picture's right half against the right one's left half.
        if seam:
            first.set_crop((0.5, 1.0), "right")
            last.set_crop((0.0, 0.5), "left")
        else:
            first.set_crop((0.0, 1.0))
            last.set_crop((0.0, 1.0))
        shown = self.second.active and self.video is not None
        self.view.set_caption(camera_name(self.video.path) if shown else "")

    def _update_second_label(self) -> None:
        if not self.second.active or self.second.path is None:
            self.second_label.hide()
            return
        if self.second.sync is None and self.second.shift == 0.0:
            text = f"{camera_name(self.second.path)}: not synchronized"
        else:
            text = describe_sync(self.second.sync, self.second.shift)
        self.second_label.setText(text)
        self.second_label.setToolTip(str(self.second.path))
        self.second_label.show()

    def _second_opened(self) -> None:
        video = self.second.video
        assert video is not None
        self.second_view.source_size = (video.info.width, video.info.height)
        self.second_view.set_caption(camera_name(video.path))
        self._layout_pictures()
        expected = self.second.expected_hash
        if expected is not None and video.index.content_hash != expected:
            self.statusBar().showMessage(
                f"{video.path.name} is not the file the stitch was made from"
            )

    def _second_failed(self, message: str) -> None:
        self.close_second()
        QMessageBox.critical(self, "Could not open the second camera", message)

    def _second_frame(self, image) -> None:
        if image is None:
            self.second_view.placeholder = self.second.note
        self.second_view.set_image(image)

    # -- jobs -------------------------------------------------------------------------

    def cancel_job(self) -> None:
        if self.job is not None:
            self.job.cancel()
            self.job_label.setText(f"{self._job_title}: cancelling…")

    def _run_job(self, job: Job, label: str, title: str, on_done, on_failed=None) -> Job:
        """Start ``job`` with progress in the status bar; ``on_done(result)`` when it
        succeeds, ``on_failed(message)`` (default: a message box) when it fails."""
        self.job = job.start()
        self._job_title = title
        self._job_done = on_done
        self._job_failed = on_failed
        self.job_label.setText(label)
        self.progress.setValue(0)
        for widget in (self.job_label, self.progress, self.cancel_button):
            widget.show()
        self.job_timer.start()
        self._update_enabled()
        return self.job

    def _poll_job(self) -> None:
        job = self.job
        if job is None:
            self.job_timer.stop()
            return
        for update in job.poll():
            if update.kind == "progress":
                self.progress.setValue(int(update.value * 1000))
        if not job.finished:
            return
        self.job_timer.stop()
        self.job = None
        for widget in (self.job_label, self.progress, self.cancel_button):
            widget.hide()
        outcome = job.outcome
        assert outcome is not None
        done, self._job_done = self._job_done, None
        failed, self._job_failed = self._job_failed, None
        if outcome.kind == "done":
            if done is not None:
                done(outcome.value)
        elif outcome.kind == "cancelled":
            self.statusBar().showMessage(f"{self._job_title} cancelled")
        elif failed is not None:
            failed(outcome.value)
        else:
            QMessageBox.critical(self, f"{self._job_title} failed", outcome.value)
        self._update_enabled()

    # -- closing ----------------------------------------------------------------------

    def closeEvent(self, event) -> None:
        self.pause()
        if self.job is not None:
            self.job.cancel()
            if self.job.wait(timeout=10) is None:
                self.job.terminate()
        self.server.stop()
        self.full.stop()
        self.detail.stop()
        self.second.stop()
        self.loader.stop()
        self.team_loader.stop()
        self.smoother.cancel()
        self.shape_worker.stop()
        super().closeEvent(event)
