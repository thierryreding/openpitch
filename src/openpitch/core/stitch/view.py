# SPDX-License-Identifier: GPL-3.0-or-later
"""A virtual camera looking at a cylindrical panorama (docs/decisions/0016,
docs/design/panorama.md, "Virtual camera").

Frame. Views are given in the panorama's cylinder frame (``openpitch.core.stitch.panorama``):
the rig frame after levelling (``tilt``/``roll``), x right, y down along the cylinder's
axis, z forward. A panorama pixel at azimuth ``theta`` and ``h`` (tan elevation, down
positive) looks along ``(sin theta, h, cos theta)``. ``yaw`` is the azimuth of the view's
centre (degrees, right positive; 0 is halfway between the cameras), ``pitch`` its
elevation (degrees, up positive), ``fov`` its horizontal field of view (degrees). There
is no roll, so vertical lines of the scene stay vertical at ``pitch = 0``.

Two projections:

- ``rectilinear``: a normal (pinhole) camera. Output pixel ``(u, v)`` (continuous,
  pixel ``i`` covers ``[i, i + 1)``) is the ray ``((u - cx) / f, (v - cy) / f, 1)`` with
  ``f = (W / 2) / tan(fov / 2)``, turned by ``pitch`` about x, then by ``yaw`` about y.
- ``panini``: the Panini projection (d = 1) about ``yaw``, for an overview of a wide
  panorama: ``theta = yaw + 2 atan(x / 2)``, ``h = y (1 + cos(theta - yaw)) / 2`` for the
  normalized output position ``(x, y)``; ``fov`` is the azimuth covered across the width.
  ``pitch`` is the elevation of the centre row. Straight vertical lines stay vertical
  and lines through the centre stay straight.

Panorama pixels: column ``(theta - theta0) * focal``, row ``(h - h0) * focal`` in the
layout's size (``PanoramaLayout``); an image of another size (a proxy, a recode) scales
them. Maps are computed once per view (``view_maps``, NumPy) and applied to every frame
(``remap``, OpenCV); ``panorama_to_view`` and ``view_to_panorama`` map points (detections,
the pitch area, later camera paths) between the two.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from openpitch.core.stitch.panorama import PanoramaLayout

#: Limits of a rectilinear view's horizontal field of view (degrees).
MIN_FOV = 20.0
MAX_FOV = 120.0
#: The default pitch (degrees): a little down, so a view from a rig on a mast frames the
#: pitch rather than the sky (Studio and ``openpitch view`` start there).
DEFAULT_PITCH = -8.0
#: The part of a view's width that may lie outside the panorama when yaw is clamped.
OUTSIDE = 0.1
#: Panorama files' suffix (``openpitch.core.stitch.run.SUFFIX``, not imported: run pulls
#: in the encoder).
STITCH_SUFFIX = ".stitch.json"

Projection = Literal["rectilinear", "panini"]


class View(BaseModel):
    """Where a virtual camera looks, and the size of its picture."""

    model_config = ConfigDict(frozen=True)

    yaw: float = 0.0
    pitch: float = 0.0
    fov: float = 80.0
    width: int = 1920
    height: int = 1080
    projection: Projection = "rectilinear"

    @property
    def focal(self) -> float:
        """Rectilinear: px per unit of the image plane. Panini: px per unit of x."""
        half = math.radians(self.fov) / 2
        if self.projection == "panini":
            return (self.width / 2) / (2 * math.tan(half / 2))
        return (self.width / 2) / math.tan(half)

    @property
    def vfov(self) -> float:
        """Vertical field of view (degrees) of a rectilinear view."""
        half = math.atan(math.tan(math.radians(self.fov) / 2) * self.height / self.width)
        return math.degrees(2 * half)


# -- finding a panorama's layout ----------------------------------------------------------


class _LayoutOnly(BaseModel):
    """The part of a stitch file (or a provenance ``stitch`` step) a view needs, so any
    version of it gives its layout."""

    kind: Literal["stitch"] = "stitch"
    layout: PanoramaLayout


def stitch_file_for(path: str | os.PathLike[str]) -> Path:
    path = Path(path)
    return path.with_name(path.name + STITCH_SUFFIX)


def unavailable() -> str | None:
    """Why views cannot be shown here (None: they can): they need OpenCV's remap.
    Looks for OpenCV without importing it."""
    import importlib.util

    if importlib.util.find_spec("cv2") is None:
        return "OpenCV is not installed (uv sync --extra cv)"
    return None


def find_layout(
    path: str | os.PathLike[str], provenance: list | None = None
) -> PanoramaLayout | None:
    """The panorama layout of a panorama video or still: from ``<path>.stitch.json``,
    else from the ``stitch`` step of its lineage (docs/decisions/0010), which clips and
    recodes of a panorama keep. ``provenance``: the file's lineage if it was read
    already (``VideoInfo.provenance``), else it is probed. None: not a panorama (or its
    layout is unreadable)."""
    path = Path(path)
    stitch = stitch_file_for(path)
    if stitch.is_file():
        try:
            data = json.loads(stitch.read_text(encoding="utf-8"))
            return _LayoutOnly.model_validate(data).layout
        except (OSError, ValueError, ValidationError):
            pass
    if provenance is not None:
        steps = provenance
    else:
        try:
            from openpitch.core.video import probe

            steps = probe(path).provenance
        except Exception:  # not a video (a still), unreadable: no lineage
            return None
    for step in reversed(steps):
        if step.op == "view":
            return None  # rendered through a virtual camera: a normal video now
        if step.op == "stitch" and step.geometry:
            try:
                return _LayoutOnly.model_validate(step.geometry).layout
            except ValidationError:
                return None
    return None


# -- views ---------------------------------------------------------------------------------


def _theta_range(layout: PanoramaLayout) -> tuple[float, float]:
    return layout.theta0, layout.theta0 + layout.width / layout.focal


def _h_range(layout: PanoramaLayout) -> tuple[float, float]:
    return layout.h0, layout.h0 + layout.height / layout.focal


def centre_yaw(layout: PanoramaLayout) -> float:
    """The azimuth (degrees) of the panorama's middle column."""
    t0, t1 = _theta_range(layout)
    return math.degrees((t0 + t1) / 2)


def clamp_view(layout: PanoramaLayout, view: View) -> View:
    """``view`` with its field of view within limits and its yaw and pitch such that it
    stays mostly inside the panorama (a panini view covers at most the panorama's
    width)."""
    t0, t1 = (math.degrees(t) for t in _theta_range(layout))
    if view.projection == "panini":
        fov = min(max(view.fov, MIN_FOV), t1 - t0)
        half = fov / 2
        yaw = min(max(view.yaw, t0 + half), t1 - half)
        return view.model_copy(update={"fov": fov, "yaw": yaw})
    fov = min(max(view.fov, MIN_FOV), MAX_FOV)
    half = fov / 2 * (1 - 2 * OUTSIDE)
    lo, hi = t0 + half, t1 - half
    yaw = (lo + hi) / 2 if lo > hi else min(max(view.yaw, lo), hi)
    top, bottom = layout.top_deg, layout.bottom_deg
    vhalf = view.model_copy(update={"fov": fov}).vfov / 2 * (1 - 2 * OUTSIDE)
    lo, hi = bottom + vhalf, top - vhalf
    pitch = (lo + hi) / 2 if lo > hi else min(max(view.pitch, lo), hi)
    return view.model_copy(update={"fov": fov, "yaw": yaw, "pitch": pitch})


def overview(layout: PanoramaLayout, width: int = 1920, height: int | None = None) -> View:
    """The Panini view of the panorama's whole width. Without ``height``, the picture is
    as high as the panorama's rows at its centre column."""
    t0, t1 = _theta_range(layout)
    fov = math.degrees(t1 - t0)
    yaw = math.degrees((t0 + t1) / 2)
    h0, h1 = _h_range(layout)
    view = View(yaw=yaw, fov=fov, width=width, height=height or 2, projection="panini")
    if height is None:
        height = max(2, int(round((h1 - h0) * view.focal / 2)) * 2)
    pitch = -math.degrees(math.atan((h0 + h1) / 2))
    return view.model_copy(update={"height": height, "pitch": pitch})


def _rotation(view: View) -> np.ndarray:
    """``d_cylinder = M d_view``: pitch about x (up positive), then yaw about y."""
    p, y = math.radians(view.pitch), math.radians(view.yaw)
    cp, sp, cy, sy = math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    pitch = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    yaw = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    return yaw @ pitch


def _floats(a) -> np.ndarray:
    """``a`` as a float array: float32 stays float32 (remap grids), the rest float64."""
    a = np.asarray(a)
    return a if a.dtype == np.float32 else a.astype(np.float64)


def view_to_angles(view: View, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(theta in radians, h) seen at continuous view positions ``(u, v)``."""
    u, v = _floats(u), _floats(v)
    f = view.focal
    x = (u - view.width / 2) / f
    y = (v - view.height / 2) / f
    if view.projection == "panini":
        yaw = math.radians(view.yaw)
        h_mid = -math.tan(math.radians(view.pitch))
        dt = 2 * np.arctan(x / 2)
        theta = yaw + dt
        h = (y + h_mid) * (1 + np.cos(dt)) / 2
        return theta, h
    m = _rotation(view).tolist()  # Python floats keep float32 arrays float32
    dx = m[0][0] * x + m[0][1] * y + m[0][2]
    dy = m[1][0] * x + m[1][1] * y + m[1][2]
    dz = m[2][0] * x + m[2][1] * y + m[2][2]
    theta = np.arctan2(dx, dz)
    h = dy / np.hypot(dx, dz)
    return theta, h


def angles_to_view(
    view: View, theta: np.ndarray, h: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Continuous view positions ``(u, v)`` of (theta, h), and whether each is in front
    of the camera (positions behind it are meaningless)."""
    theta = np.asarray(theta, np.float64)
    h = np.asarray(h, np.float64)
    f = view.focal
    if view.projection == "panini":
        dt = np.angle(np.exp(1j * (theta - math.radians(view.yaw))))  # wrapped to (-pi, pi]
        front = np.abs(dt) < math.pi * 0.999
        x = 2 * np.tan(dt / 2)
        h_mid = -math.tan(math.radians(view.pitch))
        y = h * 2 / (1 + np.cos(dt)) - h_mid
    else:
        m = _rotation(view).T
        sx, cz = np.sin(theta), np.cos(theta)
        dx = m[0, 0] * sx + m[0, 1] * h + m[0, 2] * cz
        dy = m[1, 0] * sx + m[1, 1] * h + m[1, 2] * cz
        dz = m[2, 0] * sx + m[2, 1] * h + m[2, 2] * cz
        front = dz > 1e-6
        dz = np.where(front, dz, 1.0)
        x, y = dx / dz, dy / dz
    return x * f + view.width / 2, y * f + view.height / 2, front


def _scale(layout: PanoramaLayout, size: tuple[int, int] | None) -> tuple[float, float]:
    if size is None:
        return 1.0, 1.0
    return size[0] / layout.width, size[1] / layout.height


def view_to_panorama(
    layout: PanoramaLayout,
    view: View,
    u: np.ndarray,
    v: np.ndarray,
    size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Continuous panorama positions (x, y) seen at view positions ``(u, v)``, in an
    image of ``size`` (default: the layout's)."""
    theta, h = view_to_angles(view, u, v)
    sx, sy = _scale(layout, size)
    return (theta - layout.theta0) * layout.focal * sx, (h - layout.h0) * layout.focal * sy


def panorama_to_angles(
    layout: PanoramaLayout,
    x: np.ndarray,
    y: np.ndarray,
    size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The (yaw, pitch) in degrees a view needs to look at continuous panorama positions
    (x, y) in an image of ``size`` (default: the layout's): the centre of a rectilinear
    view with that yaw and pitch sees them."""
    sx, sy = _scale(layout, size)
    theta = layout.theta0 + np.asarray(x, np.float64) / (layout.focal * sx)
    h = layout.h0 + np.asarray(y, np.float64) / (layout.focal * sy)
    return np.degrees(theta), -np.degrees(np.arctan(h))


def panorama_to_view(
    layout: PanoramaLayout,
    view: View,
    x: np.ndarray,
    y: np.ndarray,
    size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """View positions ``(u, v)`` of continuous panorama positions (x, y) in an image of
    ``size`` (default: the layout's), and whether each is in front of the camera: the
    inverse of ``view_to_panorama``."""
    sx, sy = _scale(layout, size)
    theta = layout.theta0 + np.asarray(x, np.float64) / (layout.focal * sx)
    h = layout.h0 + np.asarray(y, np.float64) / (layout.focal * sy)
    return angles_to_view(view, theta, h)


def box_to_view(
    layout: PanoramaLayout,
    view: View,
    bbox: tuple[float, float, float, float],
    size: tuple[int, int] | None = None,
) -> tuple[float, float, float, float] | None:
    """The view box ``[x1, y1, x2, y2]`` around a panorama box (its corners and edge
    middles mapped), or None when part of it is behind the camera."""
    x1, y1, x2, y2 = bbox
    xm, ym = (x1 + x2) / 2, (y1 + y2) / 2
    xs = np.array([x1, xm, x2, x2, x2, xm, x1, x1])
    ys = np.array([y1, y1, y1, ym, y2, y2, y2, ym])
    u, v, front = panorama_to_view(layout, view, xs, ys, size)
    if not front.all():
        return None
    return float(u.min()), float(v.min()), float(u.max()), float(v.max())


#: Clip polygons this far in front of a rectilinear camera (z of the unit ray).
_NEAR = 0.05


def polygon_to_view(
    layout: PanoramaLayout,
    view: View,
    points: list[tuple[float, float]],
    size: tuple[int, int] | None = None,
    step: float = 0.01,
) -> list[tuple[float, float]]:
    """A closed panorama polygon (the pitch area) in the view: its edges, straight in
    the panorama, are cut every ``step`` radians so they bend as they should, and for a
    rectilinear view the part behind the camera is clipped off (its edge then runs far
    outside the picture). Empty when it is all behind."""
    if len(points) < 2:
        return []
    sx, sy = _scale(layout, size)
    pts = np.asarray(points, np.float64)
    theta = layout.theta0 + pts[:, 0] / (layout.focal * sx)
    h = layout.h0 + pts[:, 1] / (layout.focal * sy)
    dense_t, dense_h = [], []
    for i in range(len(pts)):
        j = (i + 1) % len(pts)
        n = max(1, int(math.ceil(max(abs(theta[j] - theta[i]), abs(h[j] - h[i])) / step)))
        f = np.arange(n) / n
        dense_t.append(theta[i] + (theta[j] - theta[i]) * f)
        dense_h.append(h[i] + (h[j] - h[i]) * f)
    t, hh = np.concatenate(dense_t), np.concatenate(dense_h)
    if view.projection == "panini":
        u, v, _ = angles_to_view(view, t, hh)
        return list(zip(u.tolist(), v.tolist(), strict=True))
    m = _rotation(view).T
    d = m @ np.stack([np.sin(t), hh, np.cos(t)])
    # Sutherland-Hodgman against the plane z = _NEAR.
    kept = []
    for i in range(d.shape[1]):
        a, b = d[:, i - 1], d[:, i]
        if (a[2] >= _NEAR) != (b[2] >= _NEAR):
            s = (_NEAR - a[2]) / (b[2] - a[2])
            kept.append(a + (b - a) * s)
        if b[2] >= _NEAR:
            kept.append(b)
    if not kept:
        return []
    k = np.stack(kept, axis=1)
    f = view.focal
    u = k[0] / k[2] * f + view.width / 2
    v = k[1] / k[2] * f + view.height / 2
    return list(zip(u.tolist(), v.tolist(), strict=True))


def view_maps(
    layout: PanoramaLayout, view: View, size: tuple[int, int] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Remap grids ``(map_x, map_y)`` (float32, ``view.height`` x ``view.width``, OpenCV
    pixel-centre coordinates) that sample an image of the panorama of ``size`` (default:
    the layout's; a proxy or a recode scales them) for ``view``."""
    # float32: twice as fast as float64, and precise to well under a thousandth of a pixel.
    u = np.arange(view.width, dtype=np.float32) + np.float32(0.5)
    v = np.arange(view.height, dtype=np.float32) + np.float32(0.5)
    if view.projection == "panini":
        # The azimuth depends on the column only, h on the row times a column factor.
        sx, sy = _scale(layout, size)
        f = view.focal
        dt = 2 * np.arctan((u - view.width / 2) / f / 2)
        x = (math.radians(view.yaw) + dt - layout.theta0) * layout.focal * sx
        y = (v - view.height / 2) / f - math.tan(math.radians(view.pitch))
        h = y[:, None] * ((1 + np.cos(dt)) / 2)[None, :]
        map_y = (h - layout.h0) * layout.focal * sy - 0.5
        map_x = np.broadcast_to(x[None, :] - 0.5, map_y.shape)
        return np.ascontiguousarray(map_x, np.float32), np.ascontiguousarray(map_y, np.float32)
    uu, vv = np.meshgrid(u, v)
    x, y = view_to_panorama(layout, view, uu, vv, size)
    return (x - 0.5).astype(np.float32), (y - 0.5).astype(np.float32)


def coarse_view_maps(
    layout: PanoramaLayout, view: View, size: tuple[int, int] | None = None, step: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """``view_maps`` computed every ``step`` pixels and interpolated bilinearly (OpenCV
    ``resize``): for a view that changes every frame. The coarse samples sit at the
    centres of ``step`` x ``step`` blocks, with one more block on each side, so the
    interpolation never extrapolates at the edges. Needs OpenCV."""
    import cv2

    if view.projection == "panini" or step <= 1:
        return view_maps(layout, view, size)
    nx = -(-view.width // step) + 2
    ny = -(-view.height // step) + 2
    u = ((np.arange(nx) - 1 + 0.5) * step).astype(np.float32)
    v = ((np.arange(ny) - 1 + 0.5) * step).astype(np.float32)
    uu, vv = np.meshgrid(u, v)
    x, y = view_to_panorama(layout, view, uu, vv, size)
    full = (nx * step, ny * step)
    crop = (slice(step, step + view.height), slice(step, step + view.width))
    map_x = cv2.resize((x - 0.5).astype(np.float32), full, interpolation=cv2.INTER_LINEAR)
    map_y = cv2.resize((y - 0.5).astype(np.float32), full, interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(map_x[crop]), np.ascontiguousarray(map_y[crop])


def remap(image: np.ndarray, maps: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """``image`` (a panorama frame of the size the maps were made for) seen through the
    maps of ``view_maps``; outside the panorama is black. Needs OpenCV (cv extra)."""
    import cv2

    return cv2.remap(
        image, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )


def render_view(layout: PanoramaLayout, view: View, image: np.ndarray) -> np.ndarray:
    """One frame of the panorama (any size: the full panorama, a proxy) seen by ``view``."""
    height, width = image.shape[:2]
    return remap(image, view_maps(layout, view, (width, height)))


# -- stills -------------------------------------------------------------------------------

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def panorama_frame(
    path: str | os.PathLike[str], at: float = 0.0, hwaccel: str | None = None
) -> tuple[np.ndarray, float]:
    """The panorama frame shown ``at`` seconds after the first frame of the video
    ``path`` (RGB), and its time; a still image (by its extension) is its only frame."""
    path = Path(path)
    if path.suffix.lower() in IMAGE_SUFFIXES:
        import cv2

        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"could not read {path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), 0.0
    from openpitch.core.video import VideoDecoder, load_frame_index

    index = load_frame_index(path)
    start = index.pts_of(0)
    frame = index.frame_at(start + index.pts_from_seconds(at))
    with VideoDecoder(path, index=index, hwaccel=hwaccel) as decoder:
        image = decoder.decode_frame(frame).image
    return image, index.seconds(index.pts_of(frame) - start)


def view_stills(
    path: str | os.PathLike[str],
    views: list[View],
    at: float = 0.0,
    *,
    layout: PanoramaLayout | None = None,
    hwaccel: str | None = None,
) -> tuple[list[np.ndarray], list[View], float]:
    """The panorama ``path`` at ``at`` seconds seen by each of ``views`` (clamped to
    the panorama, see ``clamp_view``): the pictures (RGB), the views used and the
    frame's time. Raises ``ValueError`` when ``path`` is not a panorama."""
    layout = layout or find_layout(path)
    if layout is None:
        raise ValueError(
            f"{Path(path).name} is not a panorama: no {STITCH_SUFFIX} next to it and no"
            " stitch step in its lineage"
        )
    image, time = panorama_frame(path, at, hwaccel)
    used = [clamp_view(layout, v) for v in views]
    return [render_view(layout, v, image) for v in used], used, time
