# SPDX-License-Identifier: GPL-3.0-or-later
"""The cylindrical panorama of the two cameras (docs/design/panorama.md, steps 4-6).

Coordinates. The middle frame lies halfway between the cameras: with ``R = exp(w)`` the
rotation of the geometry (``d_left = R d_right``) and ``H = exp(w / 2)``, a bearing in
the middle frame is ``H d_mid`` in the left camera and ``H^T d_mid`` in the right one.
The cylinder's axis is by default the rotation axis ``w`` (the bracket's pivot, about
vertical when the rig is level), turned by ``tilt`` (the rig looks down by that many
degrees) and ``roll`` (it leans right, clockwise seen from behind). A panorama pixel at
azimuth ``theta`` (radians, increasing to the right) and height ``h`` (the tangent of
the elevation, positive downwards like image rows) looks along
``(sin theta, h, cos theta)`` in the cylinder's frame. Columns are ``focal`` px per
radian of azimuth, rows ``focal`` px per unit of ``h``: vertical lines stay vertical and
near the horizon the cameras' angular resolution is kept.

Blending: each camera's weight comes from its distance to its image border; across the
overlap the seam is where both distances are equal, feathered over ``feather`` degrees.
Optional per-channel gains make the two exposures meet in the middle.

Lens coordinates are continuous (pixel ``i`` covers ``[i, i + 1)``); OpenCV samples at
pixel centres, so maps subtract half a pixel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from openpitch.core.stitch.geometry import Lens, StitchGeometry, rotation_matrix, rotation_vector

#: The "strict" profile's sizes: ``STRICT_BLOCKS * n`` 16-pixel blocks (docs/decisions/0035).
STRICT_BLOCKS = (22, 9)
BLOCK = 16


def strict_size(n: int) -> tuple[int, int]:
    """Member ``n`` of the strict series: 352 n x 144 n pixels."""
    return STRICT_BLOCKS[0] * BLOCK * n, STRICT_BLOCKS[1] * BLOCK * n


class PanoramaSpec(BaseModel):
    """How the panorama is laid out (the geometry says how the cameras relate)."""

    model_config = ConfigDict(frozen=True)

    #: How the size is chosen (docs/decisions/0035). normal: the crop at the cameras'
    #: focal length, even sizes. strict: the crop, widened or deepened to 22:9 (rows at
    #: the bottom, columns at both sides), scaled to the nearest 352 n x 144 n.
    profile: Literal["normal", "strict"] = "normal"

    #: Size relative to the cameras' angular resolution (1: the larger camera focal).
    scale: float = 1.0
    #: Levelling of the cylinder axis (degrees): the rig looks down by ``tilt`` and
    #: leans right by ``roll``.
    tilt: float = 0.0
    roll: float = 0.0
    #: Elevation (degrees, up positive) of the top and bottom edges. None: the band both
    #: cameras cover, limited to ``max_top`` and ``min_bottom``.
    top: float | None = None
    bottom: float | None = None
    max_top: float = 30.0
    min_bottom: float = -45.0
    #: Rows are kept where some camera covers at least this fraction of the columns.
    coverage: float = 0.9
    #: Width of the feathered seam (degrees of azimuth).
    feather: float = 3.0


class PanoramaLayout(BaseModel):
    """Where the panorama's pixels look, derived from a geometry and a spec."""

    model_config = ConfigDict(frozen=True)

    width: int
    height: int
    #: px per radian of azimuth (and per unit of tan elevation).
    focal: float
    #: Azimuth (radians) of the left edge and tan elevation (down positive) of the top edge.
    theta0: float
    h0: float
    #: Columns: the cylinder frame's x, y (axis, down) and z (forward) in the middle frame.
    basis: list[list[float]]
    #: Elevations of the top and bottom edges (degrees, up positive) and azimuth covered.
    top_deg: float
    bottom_deg: float
    azimuth_deg: float


def _frames(geometry: StitchGeometry, spec: PanoramaSpec) -> tuple[np.ndarray, np.ndarray]:
    """(half rotation H, cylinder basis B): d_left = H B d_P, d_right = H^T B d_P."""
    w = rotation_vector(geometry.r)
    half = rotation_matrix(w / 2)
    angle = float(np.linalg.norm(w))
    y0 = w / angle if angle > 1e-9 else np.array([0.0, 1.0, 0.0])
    if y0[1] < 0:
        y0 = -y0
    z0 = np.array([0.0, 0.0, 1.0]) - y0[2] * y0
    z0 /= np.linalg.norm(z0)
    x0 = np.cross(y0, z0)
    t, r = math.radians(spec.tilt), math.radians(spec.roll)
    y1 = math.cos(t) * y0 + math.sin(t) * z0
    z1 = -math.sin(t) * y0 + math.cos(t) * z0
    x2 = math.cos(r) * x0 - math.sin(r) * y1
    y2 = math.sin(r) * x0 + math.cos(r) * y1
    return half, np.column_stack([x2, y2, z1])


def _project(
    lens: Lens, m: np.ndarray, theta: np.ndarray, h: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Continuous pixel positions (u, v) in ``lens`` of the grid ``theta`` (columns) x
    ``h`` (rows), with ``d_cam = m d_P``, and the distance to the image border (<= 0
    outside the image or behind the camera)."""
    s, c = np.sin(theta)[None, :], np.cos(theta)[None, :]
    hh = h[:, None]
    x = m[0, 0] * s + m[0, 1] * hh + m[0, 2] * c
    y = m[1, 0] * s + m[1, 1] * hh + m[1, 2] * c
    z = m[2, 0] * s + m[2, 1] * hh + m[2, 2] * c
    front = z > 1e-6
    zs = np.where(front, z, 1.0)
    u = (lens.cx + lens.focal * x / zs).astype(np.float32)
    v = (lens.cy + lens.focal * y / zs).astype(np.float32)
    dist = np.minimum(np.minimum(u, lens.width - u), np.minimum(v, lens.height - v))
    dist = np.where(front, dist, -1.0).astype(np.float32)
    return u, v, dist


def make_layout(geometry: StitchGeometry, spec: PanoramaSpec | None = None) -> PanoramaLayout:
    """The panorama's size and placement: the azimuth both cameras cover, and the rows
    some camera covers across ``spec.coverage`` of it (or ``spec.top``/``bottom``)."""
    spec = spec or PanoramaSpec()
    if not spec.scale > 0:
        raise ValueError("scale must be positive")
    half, basis = _frames(geometry, spec)
    focal = max(geometry.left.focal, geometry.right.focal) * spec.scale
    # Coverage on a coarse grid (0.25 degrees).
    step = math.radians(0.25)
    theta = np.arange(-math.pi, math.pi, step)
    h = np.tan(np.arange(math.radians(-80), math.radians(80), step))
    valid = np.zeros((len(h), len(theta)), bool)
    for lens, m in ((geometry.left, half @ basis), (geometry.right, half.T @ basis)):
        valid |= _project(lens, m, theta, h)[2] > 0
    cols = np.flatnonzero(valid.any(axis=0))
    if len(cols) == 0:
        raise ValueError("the cameras cover nothing of the panorama")
    if cols[-1] - cols[0] + 1 != len(cols):  # wraps around: start after the gap
        raise ValueError("the cameras cover more than a full turn")
    t0, t1 = theta[cols[0]], theta[cols[-1]] + step
    fraction = valid[:, cols[0] : cols[-1] + 1].mean(axis=1)
    rows = np.flatnonzero(fraction >= spec.coverage)
    if len(rows) == 0:
        rows = np.flatnonzero(fraction >= fraction.max() * spec.coverage)
    band_top, band_bottom = h[rows[0]], h[rows[-1]]
    if spec.top is not None:
        h_top = -math.tan(math.radians(spec.top))
    else:
        h_top = max(band_top, -math.tan(math.radians(spec.max_top)))
    if spec.bottom is not None:
        h_bottom = -math.tan(math.radians(spec.bottom))
    else:
        h_bottom = min(band_bottom, -math.tan(math.radians(spec.min_bottom)))
    if not h_bottom > h_top:
        raise ValueError("the bottom of the panorama must be below its top")
    if spec.profile == "strict":
        width, height, focal, t0, t1, h_bottom = _strict(focal, t0, t1, h_top, h_bottom)
    else:
        width = int(math.ceil((t1 - t0) * focal / 2)) * 2
        height = int(math.ceil((h_bottom - h_top) * focal / 2)) * 2
    return PanoramaLayout(
        width=max(2, width),
        height=max(2, height),
        focal=focal,
        theta0=float(t0),
        h0=float(h_top),
        basis=basis.tolist(),
        top_deg=-math.degrees(math.atan(h_top)),
        bottom_deg=-math.degrees(math.atan(h_bottom)),
        azimuth_deg=math.degrees(t1 - t0),
    )


def _strict(
    focal: float, t0: float, t1: float, h_top: float, h_bottom: float
) -> tuple[int, int, float, float, float, float]:
    """The strict profile: the crop ``[t0, t1] x [h_top, h_bottom]`` grown to 22:9 (rows
    at the bottom, or columns at both sides), at the focal length that makes it the
    nearest member of the series. Returns width, height, focal, t0, t1, h_bottom."""
    aw, ah = STRICT_BLOCKS
    span, depth = t1 - t0, h_bottom - h_top  # radians of azimuth, units of h
    if span * ah > depth * aw:
        depth = span * ah / aw
    else:
        middle = (t0 + t1) / 2
        span = depth * aw / ah
        t0, t1 = middle - span / 2, middle + span / 2
    n = max(1, round(depth * focal / (ah * BLOCK)))
    width, height = strict_size(n)
    return width, height, height / depth, t0, t1, h_top + depth


# -- pixels and rays -----------------------------------------------------------------------


def _border(lens: Lens, d: np.ndarray) -> np.ndarray:
    """Distance (px) of bearings ``d`` (N, 3) to ``lens``'s image border (<= 0: unseen)."""
    front = d[:, 2] > 1e-6
    with np.errstate(divide="ignore", invalid="ignore"):
        p = lens.project(np.where(front[:, None], d, [0.0, 0.0, 1.0]))
    dist = np.minimum(
        np.minimum(p[:, 0], lens.width - p[:, 0]), np.minimum(p[:, 1], lens.height - p[:, 1])
    )
    return np.where(front, dist, -1.0)


def panorama_rays(
    geometry: StitchGeometry, layout: PanoramaLayout, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Which camera shows each panorama pixel ``points`` (N, 2; layout pixels) and the
    bearing (N, 3) in that camera: True for the right camera, on its side of the seam
    (where it is farther from its image border than the left one, as ``build_maps``)."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    half, _ = _frames(geometry, PanoramaSpec())
    basis = np.asarray(layout.basis)
    theta = layout.theta0 + p[:, 0] / layout.focal
    h = layout.h0 + p[:, 1] / layout.focal
    d = np.column_stack([np.sin(theta), h, np.cos(theta)])
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d_left = d @ (half @ basis).T
    d_right = d @ (half.T @ basis).T
    right = _border(geometry.right, d_right) > _border(geometry.left, d_left)
    return right, np.where(right[:, None], d_right, d_left)


def panorama_pixels(
    geometry: StitchGeometry, layout: PanoramaLayout, right: np.ndarray, rays: np.ndarray
) -> np.ndarray:
    """The panorama pixels (N, 2; layout pixels) of bearings ``rays`` (N, 3) in the left
    camera, or in the right one where ``right``."""
    half, _ = _frames(geometry, PanoramaSpec())
    basis = np.asarray(layout.basis)
    rays = np.asarray(rays, np.float64).reshape(-1, 3)
    right = np.asarray(right, bool).reshape(-1)
    d = np.where(right[:, None], rays @ (half.T @ basis), rays @ (half @ basis))
    theta = np.arctan2(d[:, 0], d[:, 2])
    h = d[:, 1] / np.hypot(d[:, 0], d[:, 2])
    return np.column_stack([(theta - layout.theta0) * layout.focal, (h - layout.h0) * layout.focal])


def move_points(
    source: tuple[StitchGeometry, PanoramaLayout],
    target: tuple[StitchGeometry, PanoramaLayout],
    points: np.ndarray,
) -> np.ndarray:
    """Pixels of one panorama (layout pixels) where another stitch of the same
    recordings shows them (docs/decisions/0037): through the camera that shows each, so
    a corrected geometry moves the two halves apart as it should. Exact for anything
    beyond a few metres of the rig."""
    right, rays = panorama_rays(*source, points)
    return panorama_pixels(*target, right, rays)


@dataclass
class CameraMap:
    """One camera's part of the panorama: columns ``[x0, x1)``, and where each pixel
    there samples the camera (OpenCV pixel-centre coordinates, far outside if not seen)."""

    x0: int
    x1: int
    map_x: np.ndarray = field(repr=False)
    map_y: np.ndarray = field(repr=False)


@dataclass
class PanoramaMaps:
    """Precomputed remap grids and seam weights for one layout."""

    layout: PanoramaLayout
    left: CameraMap
    right: CameraMap
    #: Overlap columns ``[o0, o1)`` and the left camera's weight there (right: 1 - it).
    o0: int
    o1: int
    weight: np.ndarray = field(repr=False)
    #: Per-channel gains (RGB) applied to each camera before blending.
    gain_left: tuple[float, float, float] = (1.0, 1.0, 1.0)
    gain_right: tuple[float, float, float] = (1.0, 1.0, 1.0)
    _fixed: dict = field(default_factory=dict, repr=False)

    @property
    def size(self) -> tuple[int, int]:
        return self.layout.width, self.layout.height


def build_maps(
    geometry: StitchGeometry, layout: PanoramaLayout, spec: PanoramaSpec | None = None
) -> PanoramaMaps:
    """Remap grids of both cameras and the seam weights for ``layout``."""
    spec = spec or PanoramaSpec()
    half, _ = _frames(geometry, spec)
    basis = np.asarray(layout.basis)
    theta = layout.theta0 + (np.arange(layout.width) + 0.5) / layout.focal
    h = layout.h0 + (np.arange(layout.height) + 0.5) / layout.focal
    parts = {}
    for name, lens, m in (
        ("left", geometry.left, half @ basis),
        ("right", geometry.right, half.T @ basis),
    ):
        u, v, dist = _project(lens, m, theta, h)
        seen = dist > 0
        cols = np.flatnonzero(seen.any(axis=0))
        x0, x1 = (int(cols[0]), int(cols[-1]) + 1) if len(cols) else (0, 0)
        far = np.float32(-1e5)
        mx = np.where(seen, u - 0.5, far)[:, x0:x1]
        my = np.where(seen, v - 0.5, far)[:, x0:x1]
        parts[name] = (CameraMap(x0, x1, np.ascontiguousarray(mx), np.ascontiguousarray(my)), dist)
    (lm, ld), (rm, rd) = parts["left"], parts["right"]
    o0, o1 = max(lm.x0, rm.x0), min(lm.x1, rm.x1)
    if o1 <= o0:
        o0 = o1 = rm.x0
        weight = np.zeros((layout.height, 0), np.float32)
    else:
        dl, dr = ld[:, o0:o1], rd[:, o0:o1]
        lens_focal = (geometry.left.focal + geometry.right.focal) / 2
        feather = max(1.0, math.radians(spec.feather) * lens_focal)
        weight = np.clip(0.5 + (dl - dr) / (2 * feather), 0, 1)
        weight = np.where(dr > 0, weight, 1.0)
        weight = np.where(dl > 0, weight, 0.0).astype(np.float32)
    return PanoramaMaps(layout, lm, rm, o0, o1, np.ascontiguousarray(weight))


def _lut(gain: tuple[float, float, float]) -> np.ndarray | None:
    if all(abs(g - 1) < 1e-3 for g in gain):
        return None
    x = np.arange(256, dtype=np.float32)
    return np.clip(np.stack([x * g for g in gain], axis=-1) + 0.5, 0, 255).astype(np.uint8)[
        :, None, :
    ]


def _remap(image: np.ndarray, cm: CameraMap, fixed: dict, key: str) -> np.ndarray:
    import cv2

    if key not in fixed:
        fixed[key] = cv2.convertMaps(cm.map_x, cm.map_y, cv2.CV_16SC2)
    m1, m2 = fixed[key]
    return cv2.remap(image, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def warp(maps: PanoramaMaps, left: np.ndarray, right: np.ndarray | None) -> np.ndarray:
    """The panorama of one frame pair (``(H, W, 3)`` uint8 arrays; ``right`` None: the
    left camera only), with OpenCV on the CPU."""
    import cv2

    width, height = maps.size
    out = np.zeros((height, width, 3), np.uint8)
    lm, rm = maps.left, maps.right
    a = _remap(left, lm, maps._fixed, "left")
    lut = _lut(maps.gain_left)
    if lut is not None:
        a = cv2.LUT(a, lut)
    out[:, lm.x0 : lm.x1] = a
    if right is None:
        if maps.o1 > maps.o0:  # fade the left camera out where the right one would take over
            w = maps.weight[..., None]
            out[:, maps.o0 : maps.o1] = (a[:, maps.o0 - lm.x0 : maps.o1 - lm.x0] * w).astype(
                np.uint8
            )
        return out
    b = _remap(right, rm, maps._fixed, "right")
    lut = _lut(maps.gain_right)
    if lut is not None:
        b = cv2.LUT(b, lut)
    out[:, rm.x0 : rm.x1] = b
    if maps.o1 > maps.o0:
        if "wr" not in maps._fixed:
            maps._fixed["wr"] = np.ascontiguousarray(1 - maps.weight)
        out[:, maps.o0 : maps.o1] = cv2.blendLinear(
            np.ascontiguousarray(a[:, maps.o0 - lm.x0 : maps.o1 - lm.x0]),
            np.ascontiguousarray(b[:, maps.o0 - rm.x0 : maps.o1 - rm.x0]),
            maps.weight,
            maps._fixed["wr"],
        )
    return out


def measure_gains(
    maps: PanoramaMaps, left: np.ndarray, right: np.ndarray
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Per-channel gains (left, right) that make both cameras agree in the overlap,
    each moving halfway: the ratio of the means over pixels both cameras see well
    (neither dark nor clipped), limited to 0.67-1.5."""
    lm, rm = maps.left, maps.right
    if maps.o1 <= maps.o0:
        return (1.0, 1.0, 1.0), (1.0, 1.0, 1.0)
    a = _remap(left, lm, maps._fixed, "left")[:, maps.o0 - lm.x0 : maps.o1 - lm.x0]
    b = _remap(right, rm, maps._fixed, "right")[:, maps.o0 - rm.x0 : maps.o1 - rm.x0]
    # Where both cameras see the scene (not only near the seam: it may be narrow).
    both = (a.max(axis=-1) > 0) & (b.max(axis=-1) > 0)
    gl, gr = [], []
    for c in range(3):
        x, y = a[..., c][both].astype(np.float64), b[..., c][both].astype(np.float64)
        ok = (x > 16) & (x < 240) & (y > 16) & (y < 240)
        ratio = float(x[ok].mean() / y[ok].mean()) if ok.sum() > 100 else 1.0
        ratio = min(1.5, max(1 / 1.5, ratio))
        gl.append(1 / math.sqrt(ratio))
        gr.append(math.sqrt(ratio))
    return tuple(gl), tuple(gr)  # type: ignore[return-value]


class TorchWarper:
    """The same warp with torch ``grid_sample`` on a GPU. Frames go up as uint8 and the
    panorama comes back as uint8 RGB, or as yuv420p planes (BT.709 limited range) so the
    encoder needs no conversion on the CPU."""

    def __init__(self, maps: PanoramaMaps, device: str = "cuda") -> None:
        import torch

        self.torch = torch
        self.maps = maps
        self.device = torch.device(device)
        self.grids: dict = {"left": None, "right": None}
        self.weight = torch.from_numpy(maps.weight).to(self.device)[None, None]
        self._sizes: dict[str, tuple[int, int]] = {}

    def _grid(self, key: str, width: int, height: int):
        torch = self.torch
        if self.grids[key] is None or self._sizes[key] != (width, height):
            cm = self.maps.left if key == "left" else self.maps.right
            gx = (cm.map_x + 0.5) * (2.0 / width) - 1
            gy = (cm.map_y + 0.5) * (2.0 / height) - 1
            grid = np.stack([gx, gy], axis=-1).astype(np.float32)
            self.grids[key] = torch.from_numpy(grid).to(self.device)[None]
            self._sizes[key] = (width, height)
        return self.grids[key]

    def _sample(self, image: np.ndarray, key: str, gain):
        torch = self.torch
        t = torch.from_numpy(image).to(self.device, non_blocking=True)
        t = t.permute(2, 0, 1)[None].float()
        if any(abs(g - 1) > 1e-3 for g in gain):
            t = t * torch.tensor(gain, device=self.device).view(1, 3, 1, 1)
        grid = self._grid(key, image.shape[1], image.shape[0])
        return torch.nn.functional.grid_sample(
            t, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )

    def warp_tensor(self, left: np.ndarray, right: np.ndarray | None):
        """The panorama as a float tensor ``(1, 3, H, W)``, 0..255."""
        torch = self.torch
        maps = self.maps
        width, height = maps.size
        out = torch.zeros((1, 3, height, width), device=self.device)
        lm, rm = maps.left, maps.right
        a = self._sample(left, "left", maps.gain_left)
        out[..., lm.x0 : lm.x1] = a
        w = self.weight
        if right is None:
            if maps.o1 > maps.o0:
                out[..., maps.o0 : maps.o1] = a[..., maps.o0 - lm.x0 : maps.o1 - lm.x0] * w
            return out
        b = self._sample(right, "right", maps.gain_right)
        out[..., rm.x0 : rm.x1] = b
        if maps.o1 > maps.o0:
            pa = a[..., maps.o0 - lm.x0 : maps.o1 - lm.x0]
            pb = b[..., maps.o0 - rm.x0 : maps.o1 - rm.x0]
            out[..., maps.o0 : maps.o1] = pb + (pa - pb) * w
        return out

    def warp(self, left: np.ndarray, right: np.ndarray | None) -> np.ndarray:
        t = self.warp_tensor(left, right)
        t = t[0].permute(1, 2, 0).round_().clamp_(0, 255).to(self.torch.uint8)
        return t.cpu().numpy()

    def warp_yuv420(self, left: np.ndarray, right: np.ndarray | None) -> np.ndarray:
        """The panorama as one yuv420p array ``(H * 3 / 2, W)`` (BT.709 limited range)."""
        return tensor_yuv420(self.warp_tensor(left, right)[0])


def tensor_yuv420(t) -> np.ndarray:
    """A torch RGB tensor ``(3, H, W)`` (0..255, even size) as one yuv420p array
    ``(H * 3 / 2, W)``, BT.709 limited range, converted on its device."""
    import torch

    t = t / 255.0
    r, g, b = t[0], t[1], t[2]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = (b - y) / 1.8556
    cr = (r - y) / 1.5748
    h, w = y.shape
    y8 = (16 + 219 * y).round_().clamp_(0, 255).to(torch.uint8)
    pool = torch.nn.functional.avg_pool2d
    cb = pool(cb[None, None], 2)[0, 0]
    cr = pool(cr[None, None], 2)[0, 0]
    u8 = (128 + 224 * cb).round_().clamp_(0, 255).to(torch.uint8)
    v8 = (128 + 224 * cr).round_().clamp_(0, 255).to(torch.uint8)
    out = torch.cat([y8.reshape(-1), u8.reshape(-1), v8.reshape(-1)])
    return out.cpu().numpy().reshape(h * 3 // 2, w)


def torch_available() -> bool:
    """True if torch with a CUDA device can be used here."""
    try:
        import torch
    except ImportError:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False
