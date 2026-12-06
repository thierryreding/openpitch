# SPDX-License-Identifier: GPL-3.0-or-later
"""Reviewing the chosen ball as a grid of crops (docs/decisions/0013).

Analysis > Review the chosen ball shows the chosen ball of a tracked analysis in many
frames at once, each as a crop of the full-resolution frame around it. A crop starts
unjudged; clicking marks it the ball, right-clicking marks it "not a ball", Shift+click
or a middle click marks it a spare ball (a ball, but not the one in play), and "Mark
the rest as ball" judges the unjudged ones as the ball. Saving labels the ones on the
ball as the ball of their frame, the spares as spare balls (``SPARE``: a ball for the
detector, a wrong choice for ball selection) and the others as "not a ball" (a
negative), leaves the
unjudged ones unlabeled (they are not shown again while the dialog is open), then shows
the next page. Judging a crop takes far
less time than finding the ball in a frame, and the wrong ones are exactly the hard
cases (boots, leaves, lights) a model has to learn.

Balls tracking filled in across a gap (``interpolated``) are shown like detected ones:
the crop shows the filled-in box, so the verdict saved is the person's on that
position (on a fast ball it may be a little off, which is exactly what it measures).

Frames are picked among those with a chosen ball that are not labeled yet, inside the
playing time if it is marked, spread over the whole video, keyframes first: a keyframe
decodes on its own, while any other frame needs the frames from the keyframe before
it. On 4K60 HEVC with a keyframe a second that made a page of 40 crops take about 4 s
instead of 76 s in software. Crops are decoded on a thread of their own, in frame
order, and shown as they arrive.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QRectF, Qt, QThread, Signal, Slot
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from openpitch.core.schema.analysis import Analysis
from openpitch.core.schema.annotations import in_periods
from openpitch.core.schema.labels import BALL, SPARE, Label, Labels
from openpitch.core.video import FrameIndex

#: Crops per page.
PAGE = 40
COLUMNS = 8
#: Crop size: this many ball sizes, at least ``MIN_CROP`` source pixels.
CROP_BALLS = 8
MIN_CROP = 96
TILE = 150
SPARE_COLOR = "#ffc000"


@dataclass
class Item:
    frame: int
    pts: int
    bbox: tuple[float, float, float, float]
    #: The crop and where the ball is in it (crop pixels), once decoded.
    image: QImage | None = None
    box: tuple[float, float, float, float] | None = None
    #: The person's verdict: ``ball``, ``not`` (not a ball), ``spare`` (a ball, not the
    #: one in play), or None: not judged (saved as nothing, so it stays unlabeled).
    verdict: str | None = None


def pick(
    analysis: Analysis,
    labels: Labels,
    index: FrameIndex,
    count: int,
    periods: list[tuple[int, int]] | None = None,
    skip: set[int] | frozenset[int] = frozenset(),
) -> list[Item]:
    """Up to ``count`` frames with a chosen ball and no ball label yet (neither the ball
    nor a rejected one), inside the playing time if ``periods``, spread evenly. Frames
    in ``skip`` (left unjudged) are left out."""
    keyframes = set(index.keyframes)
    at_keys, others = [], []
    for f in sorted(analysis.frames):
        if f in skip or labels.is_done(f, BALL) or labels.at(f, BALL) or labels.at(f, SPARE):
            continue
        if not in_periods(analysis.frames[f].pts, periods):
            continue
        chosen = [d for d in analysis.frames[f].detections if d.cls == BALL and d.track_id]
        if chosen:
            (at_keys if f in keyframes else others).append((f, chosen[0].bbox))

    def spread(items: list, n: int) -> list:
        if len(items) <= n:
            return items
        keep = np.linspace(0, len(items) - 1, n).round().astype(int)
        return [items[i] for i in sorted(set(keep))]

    picked = spread(at_keys, count)
    picked += spread(others, count - len(picked))
    return [Item(f, index.pts_of(f), bbox) for f, bbox in sorted(picked)]


def crop(image: np.ndarray, bbox) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """A square crop of ``image`` around ``bbox``, and the box in crop pixels."""
    x1, y1, x2, y2 = bbox
    size = max(MIN_CROP, int(CROP_BALLS * max(x2 - x1, y2 - y1)))
    height, width = image.shape[:2]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left = int(min(max(0, cx - size / 2), max(0, width - size)))
    top = int(min(max(0, cy - size / 2), max(0, height - size)))
    part = np.ascontiguousarray(image[top : top + size, left : left + size])
    return part, (x1 - left, y1 - top, x2 - left, y2 - top)


class CropLoader(QObject):
    """Decodes the crops of a page on its own thread; emits ``ready(page, i, image,
    box)`` per crop."""

    ready = Signal(int, int, object, object)
    failed = Signal(str)
    _requested = Signal(int, object)

    def __init__(self, video: Path, index: FrameIndex, hwaccel: str | None) -> None:
        super().__init__()
        self.video, self.index, self.hwaccel = video, index, hwaccel
        self.page = 0
        self._thread = QThread()
        self._thread.setObjectName("openpitch-review")
        self.moveToThread(self._thread)
        self._requested.connect(self._load)
        self._thread.start()

    def stop(self) -> None:
        self.page = -1  # stops a page being decoded
        self._thread.quit()
        self._thread.wait()

    def load(self, page: int, items: list[tuple[int, int, tuple]]) -> None:
        self.page = page
        self._requested.emit(page, items)

    @Slot(int, object)
    def _load(self, page: int, items) -> None:
        from openpitch.core.video import VideoDecoder

        keyframes = set(self.index.keyframes)
        try:
            with VideoDecoder(self.video, index=self.index, hwaccel=self.hwaccel) as dec:
                for i, frame, bbox in sorted(items, key=lambda it: it[1]):
                    if self.page != page:
                        return  # another page was asked for, or the dialog closed
                    if frame in keyframes:
                        decoded = dec.decode_keyframe(frame)  # one frame, no run-up
                    else:
                        decoded = dec.decode_frame(frame)
                    part, box = crop(decoded.image, bbox)
                    h, w = part.shape[:2]
                    image = QImage(part.data, w, h, part.strides[0], QImage.Format.Format_RGB888)
                    self.ready.emit(page, i, image.copy(), box)
        except Exception as exc:  # anything: show it, keep Studio running
            self.failed.emit(str(exc))


class Tile(QWidget):
    #: The tile's index and the verdict its click gives: ``ball`` (a click), ``not`` (a
    #: right click), ``spare`` (Shift+click or a middle click).
    toggled = Signal(int, str)

    def __init__(self, i: int) -> None:
        super().__init__()
        self.i = i
        self.item: Item | None = None
        self.setFixedSize(TILE, TILE)

    def set_item(self, item: Item | None) -> None:
        self.item = item
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self.item is not None and self.item.image is not None:
            verdict = "ball"
            if event is not None:
                shift = event.modifiers() & Qt.KeyboardModifier.ShiftModifier
                if event.button() == Qt.MouseButton.RightButton:
                    verdict = "not"
                elif event.button() == Qt.MouseButton.MiddleButton or shift:
                    verdict = "spare"
            self.toggled.emit(self.i, verdict)

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#202020"))
        item = self.item
        if item is None:
            return
        if item.image is None:
            p.setPen(QColor("#888888"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "…")
            return
        scale = TILE / item.image.width()
        p.drawImage(QRectF(0, 0, TILE, item.image.height() * scale), item.image)
        x1, y1, x2, y2 = item.box or (0, 0, 0, 0)
        color = {"ball": "#40ff40", "not": "#ff3030", "spare": SPARE_COLOR, None: "#e0e0e0"}[
            item.verdict
        ]
        p.setPen(QPen(QColor(color), 2))
        pad = 4
        p.drawRect(
            QRectF(
                x1 * scale - pad,
                y1 * scale - pad,
                (x2 - x1) * scale + 2 * pad,
                (y2 - y1) * scale + 2 * pad,
            )
        )
        if item.verdict == "not":
            p.fillRect(self.rect(), QColor(255, 0, 0, 60))
            p.setPen(QPen(QColor("#ff3030"), 3))
            p.drawLine(6, 6, TILE - 6, TILE - 6)
            p.drawLine(TILE - 6, 6, 6, TILE - 6)
        elif item.verdict == "ball":
            p.setPen(QPen(QColor("#40ff40"), 4))
            p.drawRect(QRectF(2, 2, TILE - 4, TILE - 4))
        elif item.verdict == "spare":
            p.setPen(QPen(QColor(SPARE_COLOR), 4, Qt.PenStyle.DashLine))
            p.drawRect(QRectF(2, 2, TILE - 4, TILE - 4))
            font = p.font()
            font.setBold(True)
            p.setFont(font)
            p.setPen(QColor(SPARE_COLOR))
            p.drawText(QRectF(6, 4, TILE - 12, 24), Qt.AlignmentFlag.AlignLeft, "spare")


class BallReview(QDialog):
    """The review dialog: pages of crops, a click marks the ball, a right click not a
    ball, Save labels them."""

    def __init__(
        self,
        video: Path,
        index: FrameIndex,
        analysis: Analysis,
        labels: Labels,
        hwaccel: str | None = None,
        parent: QWidget | None = None,
        periods: list[tuple[int, int]] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Review the chosen ball")
        self.index, self.analysis, self.labels = index, analysis, labels
        self.periods = periods
        self.items: list[Item] = []
        self.page = 0
        self.saved_right = self.saved_wrong = self.saved_spare = 0
        #: Frames left unjudged: not labeled, not shown again in this dialog.
        self.skipped: set[int] = set()
        self.loader = CropLoader(video, index, hwaccel)
        self.loader.ready.connect(self._ready)
        self.loader.failed.connect(self._failed)

        self.caption = QLabel()
        grid = QGridLayout()
        grid.setSpacing(4)
        self.tiles = [Tile(i) for i in range(PAGE)]
        for i, tile in enumerate(self.tiles):
            tile.toggled.connect(self._toggle)
            grid.addWidget(tile, i // COLUMNS, i % COLUMNS)
        self.save_button = QPushButton("Save and next page")
        self.save_button.setDefault(True)
        self.save_button.clicked.connect(self.save)
        self.rest_button = QPushButton("Mark the rest as ball")
        self.rest_button.setToolTip("Every crop not judged yet is on the ball")
        self.rest_button.clicked.connect(self.mark_rest)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        buttons.addWidget(self.caption, 1)
        buttons.addWidget(close)
        buttons.addWidget(self.rest_button)
        buttons.addWidget(self.save_button)
        layout = QVBoxLayout(self)
        hint = QLabel(
            "Click the crops whose box is on the ball (green), right-click the ones that are"
            " not a ball (red), Shift+click or middle-click a ball that is not the one in"
            " play (a spare, yellow). Crops left unmarked stay unlabeled. Then save."
        )
        layout.addWidget(hint)
        layout.addLayout(grid)
        layout.addLayout(buttons)
        self.next_page()

    def next_page(self) -> None:
        self.page += 1
        self.items = pick(self.analysis, self.labels, self.index, PAGE, self.periods, self.skipped)
        for tile, item in zip(self.tiles, [*self.items, *[None] * PAGE], strict=False):
            tile.set_item(item)
        self.save_button.setEnabled(bool(self.items))
        self.rest_button.setEnabled(bool(self.items))
        self._caption()
        if self.items:
            self.loader.load(self.page, [(i, it.frame, it.bbox) for i, it in enumerate(self.items)])

    def _caption(self) -> None:
        left = len(pick(self.analysis, self.labels, self.index, 10**9, self.periods, self.skipped))
        self.caption.setText(
            f"Saved {self.saved_right} ball, {self.saved_wrong} not a ball,"
            f" {self.saved_spare} spare, {len(self.skipped)} left unmarked;"
            f" {left} chosen balls not labeled yet"
            if self.items
            else f"Saved {self.saved_right} ball, {self.saved_wrong} not a ball,"
            f" {self.saved_spare} spare, {len(self.skipped)} left unmarked; nothing left"
        )

    @Slot(int, int, object, object)
    def _ready(self, page: int, i: int, image, box) -> None:
        if page != self.page or i >= len(self.items):
            return
        self.items[i].image, self.items[i].box = image, box
        self.tiles[i].update()

    @Slot(str)
    def _failed(self, message: str) -> None:
        self.caption.setText(f"Could not decode: {message}")

    def _toggle(self, i: int, verdict: str = "ball") -> None:
        """Give crop ``i`` a verdict (``ball``, ``not``, ``spare``); the same click again
        takes it back."""
        item = self.items[i]
        item.verdict = None if item.verdict == verdict else verdict
        self.tiles[i].update()

    def mark_rest(self) -> None:
        """Mark every decoded crop not judged yet as on the ball."""
        for item, tile in zip(self.items, self.tiles, strict=False):
            if item.image is not None and item.verdict is None:
                item.verdict = "ball"
                tile.update()

    def save(self) -> None:
        """Label the decoded crops of this page, then show the next page."""
        for item in self.items:
            if item.image is None:
                continue  # not seen: not judged
            if item.verdict is None:
                self.skipped.add(item.frame)
            elif item.verdict == "spare":
                self.labels.put(
                    Label(
                        frame=item.frame, pts=item.pts, cls=SPARE, bbox=item.bbox, source="verified"
                    )
                )
                self.saved_spare += 1
            elif item.verdict == "not":
                label = Label(
                    frame=item.frame,
                    pts=item.pts,
                    cls=BALL,
                    bbox=item.bbox,
                    verdict="not",
                    source="verified",
                )
                self.labels.put(label)
                self.saved_wrong += 1
            else:
                self.labels.set_ball(item.frame, item.pts, item.bbox, source="verified")
                self.saved_right += 1
        self.next_page()

    def done(self, result: int) -> None:
        self.loader.stop()
        super().done(result)
