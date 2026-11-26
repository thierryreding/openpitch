# SPDX-License-Identifier: GPL-3.0-or-later
"""Studio's virtual camera on a panorama (docs/decisions/0016): the preview frame seen
through a rectilinear view the user pans, tilts and zooms, or the Panini overview.

The frame servers still decode the panorama (its proxy while scrubbing and playing,
the original once the playhead rests); this only remaps the decoded frame on the UI
thread, about a millisecond at preview size. The maps are made once per view and image
size (``openpitch.core.stitch.view``) and kept until the view changes. Coordinates of
the overlays (source pixels of the panorama) are mapped into the view's pixels.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtGui import QImage

from openpitch.core.schema.analysis import Detection
from openpitch.core.stitch.panorama import PanoramaLayout
from openpitch.core.stitch.view import (
    View,
    box_to_view,
    centre_yaw,
    clamp_view,
    overview,
    polygon_to_view,
    remap,
    view_maps,
)

#: The view's picture: 16:9 at about the preview's size.
VIEW_SIZE = (1280, 720)
#: Field of view (degrees) at the start and the zoom limits.
START_FOV = 80.0
MIN_FOV = 30.0
MAX_FOV = 100.0
#: Pitch (degrees) at the start: a little down, to the pitch rather than the sky.
START_PITCH = -8.0
#: Field of view factor per wheel step (120 units, one notch).
ZOOM_STEP = 0.9


def qimage_array(image: QImage) -> np.ndarray:
    """An RGB888 QImage's pixels as an (H, W, 3) array (a view, not a copy)."""
    if image.format() != QImage.Format.Format_RGB888:
        image = image.convertToFormat(QImage.Format.Format_RGB888)
    w, h = image.width(), image.height()
    rows = np.frombuffer(image.constBits(), np.uint8, h * image.bytesPerLine())
    return rows.reshape(h, image.bytesPerLine())[:, : w * 3].reshape(h, w, 3)


def array_qimage(rgb: np.ndarray) -> QImage:
    h, w = rgb.shape[:2]
    rgb = np.ascontiguousarray(rgb)
    return QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()


class VirtualCamera:
    """The view of one panorama: where it looks, and its maps for the image sizes seen
    (the proxy and the original)."""

    def __init__(self, layout: PanoramaLayout) -> None:
        self.layout = layout
        self.panini = False
        start = View(
            yaw=centre_yaw(layout),
            pitch=START_PITCH,
            fov=START_FOV,
            width=VIEW_SIZE[0],
            height=VIEW_SIZE[1],
        )
        self.camera = clamp_view(layout, start)
        self._overview = overview(layout, VIEW_SIZE[0])
        self._maps: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    @property
    def view(self) -> View:
        """The view shown: the overview or the camera."""
        return self._overview if self.panini else self.camera

    def set_panini(self, on: bool) -> None:
        if on != self.panini:
            self.panini = on
            self._maps.clear()

    def set_view(self, view: View) -> None:
        view = view.model_copy(update={"fov": min(max(view.fov, MIN_FOV), MAX_FOV)})
        view = clamp_view(self.layout, view)
        if view != self.camera:
            self.camera = view
            if not self.panini:
                self._maps.clear()

    def pan(self, dx: float, dy: float) -> None:
        """Drag the picture by (dx, dy) view pixels: the scene follows the pointer."""
        if self.panini:
            return
        degrees = self.camera.fov / self.camera.width
        self.set_view(
            self.camera.model_copy(
                update={
                    "yaw": self.camera.yaw - dx * degrees,
                    "pitch": self.camera.pitch + dy * degrees,
                }
            )
        )

    def zoom(self, steps: float) -> None:
        """Zoom in by ``steps`` wheel notches (negative: out)."""
        if self.panini:
            return
        self.set_view(self.camera.model_copy(update={"fov": self.camera.fov * ZOOM_STEP**steps}))

    def maps(self, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        if size not in self._maps:
            self._maps[size] = view_maps(self.layout, self.view, size)
        return self._maps[size]

    def render(self, image: QImage) -> QImage:
        """The panorama frame ``image`` (any size) seen by the view."""
        rgb = qimage_array(image)
        h, w = rgb.shape[:2]
        return array_qimage(remap(rgb, self.maps((w, h))))

    # -- overlays ---------------------------------------------------------------------

    def detections(
        self, detections: list[Detection], off: list[bool], source: tuple[int, int]
    ) -> tuple[list[Detection], list[bool]]:
        """The detections (source pixels of the panorama of size ``source``) in view
        pixels; those behind the camera or outside the picture are left out."""
        view = self.view
        out, out_off = [], []
        for det, o in zip(detections, off, strict=True):
            box = box_to_view(self.layout, view, det.bbox, source)
            if box is None:
                continue
            x1, y1, x2, y2 = box
            if x2 < 0 or y2 < 0 or x1 > view.width or y1 > view.height:
                continue
            out.append(det.model_copy(update={"bbox": box, "foot": None}))
            out_off.append(o)
        return out, out_off

    def polygon(
        self, points: list[tuple[float, float]], source: tuple[int, int]
    ) -> list[tuple[float, float]]:
        return polygon_to_view(self.layout, self.view, points, source)

    def describe(self) -> str:
        if self.panini:
            return f"overview, {self.view.fov:.0f}° wide"
        v = self.camera
        return f"yaw {v.yaw:+.0f}°, pitch {v.pitch:+.0f}°, fov {v.fov:.0f}°"
