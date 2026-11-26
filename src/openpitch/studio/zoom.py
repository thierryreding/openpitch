# SPDX-License-Identifier: GPL-3.0-or-later
"""The video view's zoom: how large the picture is drawn and which part of it shows.

Without Qt, so the arithmetic is tested on its own. Rectangles are ``(left, top,
width, height)`` in widget pixels. ``fit`` is where the whole picture is drawn to fit
the widget, ``visible`` the part of the widget it shows in (the same as ``fit`` unless
the picture is cropped). Points of the picture are in source pixels, ``size`` is the
source size. The zoom is a factor over ``fit`` and the source pixel shown in the middle
of ``visible``; the picture always covers ``visible``, so the centre is clamped.
"""

from __future__ import annotations

from dataclasses import dataclass

Rect = tuple[float, float, float, float]

#: Zooming in stops at this many screen pixels per source pixel (a ball of 10 source
#: pixels is then 80 screen pixels wide)...
MAX_SCALE = 8.0
#: ... but always allows at least this factor over fitting the widget (small videos).
MIN_RANGE = 4.0
#: Zoom factor per wheel notch, and per key press.
WHEEL_STEP = 1.25
KEY_STEP = 1.5


@dataclass
class Zoom:
    #: The factor over fitting the widget (1: the whole picture).
    factor: float = 1.0
    #: The source pixel in the middle of the visible part (None: the picture's middle).
    center: tuple[float, float] | None = None

    @property
    def zoomed(self) -> bool:
        return self.factor > 1.0 + 1e-9

    def reset(self) -> None:
        self.factor, self.center = 1.0, None

    def limit(self, fit: Rect, size: tuple[int, int]) -> float:
        """The largest factor for this fit."""
        fit_scale = fit[2] / size[0]
        return max(MIN_RANGE, MAX_SCALE / fit_scale)

    def scale(self, fit: Rect, size: tuple[int, int]) -> float:
        """Widget pixels per source pixel."""
        return fit[2] / size[0] * self.factor

    def target(self, fit: Rect, visible: Rect, size: tuple[int, int]) -> Rect:
        """Where the whole picture is drawn. Clamps ``center`` so that the picture
        covers ``visible``."""
        if not self.zoomed:
            self.center = None
            return fit
        s = self.scale(fit, size)
        w, h = size[0] * s, size[1] * s
        vx, vy, vw, vh = visible
        cx, cy = self.center if self.center is not None else (size[0] / 2, size[1] / 2)
        left = min(vx, max(vx + vw - w, vx + vw / 2 - cx * s))
        top = min(vy, max(vy + vh - h, vy + vh / 2 - cy * s))
        self.center = ((vx + vw / 2 - left) / s, (vy + vh / 2 - top) / s)
        return left, top, w, h

    def zoom_at(
        self,
        fit: Rect,
        visible: Rect,
        size: tuple[int, int],
        pos: tuple[float, float],
        step: float,
    ) -> bool:
        """Zoom by ``step`` (over 1: in) keeping the source pixel under ``pos`` (widget)
        where it is, as far as the clamping allows. Returns whether the zoom changed."""
        factor = max(1.0, min(self.factor * step, self.limit(fit, size)))
        if abs(factor - self.factor) < 1e-9:
            return False
        left, top, _, _ = self.target(fit, visible, size)
        s = self.scale(fit, size)
        x, y = (pos[0] - left) / s, (pos[1] - top) / s  # the source pixel under pos
        self.factor = factor
        s = self.scale(fit, size)
        left, top = pos[0] - x * s, pos[1] - y * s
        vx, vy, vw, vh = visible
        self.center = ((vx + vw / 2 - left) / s, (vy + vh / 2 - top) / s)
        self.target(fit, visible, size)  # clamp
        return True

    def pan(self, fit: Rect, visible: Rect, size: tuple[int, int], dx: float, dy: float) -> None:
        """Move the picture by (dx, dy) widget pixels."""
        if not self.zoomed:
            return
        self.target(fit, visible, size)
        assert self.center is not None
        s = self.scale(fit, size)
        self.center = (self.center[0] - dx / s, self.center[1] - dy / s)
        self.target(fit, visible, size)

    def center_on(self, fit: Rect, visible: Rect, size: tuple[int, int], x: float, y: float):
        """Show the source pixel (x, y) in the middle, as far as the clamping allows."""
        if not self.zoomed:
            return
        self.center = (x, y)
        self.target(fit, visible, size)

    def describe(self) -> str:
        """The indicator: "4x", "1.5x"."""
        if self.factor >= 10:
            return f"{self.factor:.0f}x"
        return f"{self.factor:.1f}".removesuffix(".0") + "x"
