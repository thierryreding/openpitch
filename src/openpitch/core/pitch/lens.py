# SPDX-License-Identifier: GPL-3.0-or-later
"""Lens models for pitch calibration: a pixel becomes a ray in the camera's frame, and a
ray becomes a pixel (docs/decisions/0019).

Camera frame: x right, y down, z forward. Pixel coordinates are continuous source
pixels (pixel ``i`` covers ``[i, i + 1)``), as everywhere in OpenPitch's geometry.

- ``PinholeLens``: a rectilinear camera, with OpenCV's distortion terms when a camera
  profile gives them (``k1 k2 p1 p2 k3``). Without a profile, the focal length is fitted
  with the pose (``source: "fitted"``).
- ``FisheyeLens``: a wide lens that is not rectilinear (an action camera's Wide or
  Ultra Wide FOV): the distance from the centre grows with the angle off the axis,
  ``r = f * theta * (1 + k1 theta^2 + k2 theta^4)`` (equidistant with polynomial terms,
  like OpenCV's fisheye model). It also describes a rectilinear lens closely
  (``tan theta``: k1 about 1/3), so it is the default for unknown wide lenses. Without a
  profile, ``f``, ``k1`` and ``k2`` are fitted with the pose (``source: "fitted"``).
- ``CylinderLens``: a cylindrical panorama of the rig (``openpitch.core.stitch.panorama``):
  column ``(theta - theta0) * focal``, row ``(h - h0) * focal``, the ray
  ``(sin theta, h, cos theta)``. A picture of another size than the layout (a proxy, a
  recode) is scaled.
"""

from __future__ import annotations

import math
import os
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

#: Undistortion iterations (OpenCV uses 5 by default; wide lenses need more).
UNDISTORT_ITERATIONS = 20


class PinholeLens(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["pinhole"] = "pinhole"
    #: The picture the pixels belong to.
    width: int
    height: int
    fx: float = Field(gt=0)
    fy: float = Field(gt=0)
    cx: float
    cy: float
    #: OpenCV order (k1, k2, p1, p2, k3); all zero: rectilinear.
    distortion: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)
    #: Where it came from: a camera ``profile`` file, a camera known to OpenPitch
    #: (``known``, e.g. a DJI Osmo in Standard FOV), the focal length ``fitted`` with the
    #: pose (unknown lens), or ``given`` by the user.
    source: Literal["profile", "known", "fitted", "given"] = "given"
    #: The profile's file name, or what the known camera is.
    note: str | None = None

    @property
    def distorted(self) -> bool:
        return any(abs(k) > 0 for k in self.distortion)

    @property
    def hfov(self) -> float:
        return math.degrees(2 * math.atan(self.width / 2 / self.fx))

    def with_focal(self, focal: float) -> PinholeLens:
        return self.model_copy(update={"fx": focal, "fy": focal * self.fy / self.fx})

    def _distort(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k1, k2, p1, p2, k3 = self.distortion
        r2 = x * x + y * y
        radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        return xd, yd

    def rays(self, points: np.ndarray) -> np.ndarray:
        """Unit rays ``(N, 3)`` of pixels ``(N, 2)``."""
        p = np.asarray(points, np.float64).reshape(-1, 2)
        xd = (p[:, 0] - self.cx) / self.fx
        yd = (p[:, 1] - self.cy) / self.fy
        x, y = xd.copy(), yd.copy()
        if self.distorted:
            k1, k2, p1, p2, k3 = self.distortion
            for _ in range(UNDISTORT_ITERATIONS):
                r2 = x * x + y * y
                radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
                dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
                dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
                x = (xd - dx) / radial
                y = (yd - dy) / radial
        d = np.column_stack([x, y, np.ones(len(p))])
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def project(self, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixels ``(N, 2)`` of rays ``(N, 3)``, and which are in front of the camera
        (others are NaN)."""
        d = np.asarray(rays, np.float64).reshape(-1, 3)
        front = d[:, 2] > 1e-9
        z = np.where(front, d[:, 2], 1.0)
        x, y = d[:, 0] / z, d[:, 1] / z
        if self.distorted:
            # The polynomial folds back far outside the calibrated field: keep it where
            # the model still grows outwards.
            front &= x * x + y * y < 4.0
            x, y = self._distort(x, y)
        out = np.column_stack([self.cx + self.fx * x, self.cy + self.fy * y])
        out[~front] = np.nan
        return out, front


class FisheyeLens(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["fisheye"] = "fisheye"
    width: int
    height: int
    #: Pixels per radian at the centre (across; ``focal_y`` down, if it differs).
    focal: float = Field(gt=0)
    cx: float
    cy: float
    k1: float = 0.0
    k2: float = 0.0
    #: Higher terms, from a camera profile (OpenCV's fisheye model has four).
    k3: float = 0.0
    k4: float = 0.0
    focal_y: float | None = Field(None, gt=0)
    source: Literal["profile", "fitted", "given"] = "fitted"
    note: str | None = None

    @property
    def fx(self) -> float:
        return self.focal

    @property
    def hfov(self) -> float:
        """Degrees across the picture's width (through the centre)."""
        theta = self._theta(np.array([self.width / 2 / self.focal]))[0]
        return math.degrees(2 * theta)

    def with_params(self, focal: float, k1: float, k2: float) -> FisheyeLens:
        return self.model_copy(update={"focal": focal, "k1": k1, "k2": k2})

    @property
    def _fy(self) -> float:
        return self.focal_y if self.focal_y is not None else self.focal

    def _rd(self, theta: np.ndarray) -> np.ndarray:
        t2 = theta * theta
        return theta * (1 + t2 * (self.k1 + t2 * (self.k2 + t2 * (self.k3 + t2 * self.k4))))

    def _drd(self, theta: np.ndarray) -> np.ndarray:
        t2 = theta * theta
        k1, k2, k3, k4 = self.k1, self.k2, self.k3, self.k4
        return 1 + t2 * (3 * k1 + t2 * (5 * k2 + t2 * (7 * k3 + 9 * k4 * t2)))

    def _theta(self, rd: np.ndarray) -> np.ndarray:
        """The angle off the axis of a normalized distance ``rd`` (Newton's method)."""
        theta = rd.copy()
        for _ in range(UNDISTORT_ITERATIONS):
            df = self._drd(theta)
            theta = theta - (self._rd(theta) - rd) / np.where(np.abs(df) < 1e-9, 1e-9, df)
        return theta

    def _max_theta(self) -> float:
        """Where the polynomial stops growing (it folds back beyond), up to 180 degrees."""
        t = np.linspace(0, math.pi, 721)
        grows = self._drd(t) > 0
        return float(t[np.argmin(grows)] if not grows.all() else math.pi)

    def rays(self, points: np.ndarray) -> np.ndarray:
        p = np.asarray(points, np.float64).reshape(-1, 2)
        x = (p[:, 0] - self.cx) / self.focal
        y = (p[:, 1] - self.cy) / self._fy
        rd = np.hypot(x, y)
        theta = self._theta(rd)
        s = np.where(rd > 1e-12, np.sin(theta) / np.maximum(rd, 1e-12), 1.0)
        d = np.column_stack([x * s, y * s, np.cos(theta)])
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def project(self, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = np.asarray(rays, np.float64).reshape(-1, 3)
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        side = np.hypot(d[:, 0], d[:, 1])
        theta = np.arctan2(side, d[:, 2])
        ok = theta < self._max_theta()
        rd = self._rd(theta)
        s = np.where(side > 1e-12, rd / np.maximum(side, 1e-12), 0.0)
        out = np.column_stack(
            [self.cx + self.focal * d[:, 0] * s, self.cy + self._fy * d[:, 1] * s]
        )
        out[~ok] = np.nan
        return out, ok


class CylinderLens(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["cylinder"] = "cylinder"
    #: The picture the pixels belong to.
    width: int
    height: int
    #: The panorama layout (``PanoramaLayout``): its size, px per radian, and the
    #: azimuth (radians) of its left edge and tan elevation (down positive) of its top.
    layout_width: int
    layout_height: int
    focal: float = Field(gt=0)
    theta0: float
    h0: float
    source: Literal["stitch"] = "stitch"
    note: str | None = None

    @property
    def _scale(self) -> tuple[float, float]:
        return self.layout_width / self.width, self.layout_height / self.height

    @property
    def hfov(self) -> float:
        return math.degrees(self.layout_width / self.focal)

    def rays(self, points: np.ndarray) -> np.ndarray:
        p = np.asarray(points, np.float64).reshape(-1, 2)
        sx, sy = self._scale
        theta = self.theta0 + p[:, 0] * sx / self.focal
        h = self.h0 + p[:, 1] * sy / self.focal
        d = np.column_stack([np.sin(theta), h, np.cos(theta)])
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def project(self, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = np.asarray(rays, np.float64).reshape(-1, 3)
        horizontal = np.hypot(d[:, 0], d[:, 2])
        ok = horizontal > 1e-9
        theta = np.arctan2(d[:, 0], d[:, 2])
        h = d[:, 1] / np.where(ok, horizontal, 1.0)
        sx, sy = self._scale
        u = (theta - self.theta0) * self.focal / sx
        v = (h - self.h0) * self.focal / sy
        # Behind the panorama's azimuth range there is no picture (it does not wrap).
        ok &= (u > -0.25 * self.width) & (u < 1.25 * self.width)
        out = np.column_stack([u, v])
        out[~ok] = np.nan
        return out, ok


Lens = Annotated[PinholeLens | FisheyeLens | CylinderLens, Field(discriminator="kind")]


def unknown_lens(width: int, height: int, hfov: float = 90.0) -> PinholeLens:
    """A pinhole of unknown focal length (fitted with the pose), centred."""
    focal = width / 2 / math.tan(math.radians(hfov) / 2)
    return PinholeLens(
        width=width, height=height, fx=focal, fy=focal, cx=width / 2, cy=height / 2,
        source="fitted",
    )  # fmt: skip


def unknown_fisheye(width: int, height: int, hfov: float = 120.0) -> FisheyeLens:
    """A fisheye of unknown focal length and distortion (fitted with the pose), centred."""
    return FisheyeLens(
        width=width, height=height, focal=width / 2 / math.radians(hfov / 2),
        cx=width / 2, cy=height / 2, source="fitted",
    )  # fmt: skip


def lens_from_profile(
    profile, width: int, height: int, note: str | None = None
) -> PinholeLens | FisheyeLens:
    """The lens of a camera profile (``openpitch.core.camera.CameraProfile``), scaled to
    a picture of ``width`` x ``height`` (a proxy, a recode). OpenCV puts pixel centres at
    integers, so the principal point moves by half a pixel into continuous coordinates.
    Raises ``ValueError`` for a picture of another aspect ratio."""
    sx, sy = width / profile.mode.width, height / profile.mode.height
    if abs(sx / sy - 1) > 0.01:
        # Another aspect ratio is another crop of the sensor (16:9 cut from 4:3), not a
        # scaled picture: scaling the profile would squash its focal length.
        raise ValueError(
            f"the camera profile is for {profile.mode.width}x{profile.mode.height}, the"
            f" video is {width}x{height}: another aspect ratio needs a profile of its own"
            " (openpitch camera calibrate on a board clip in that mode)"
        )
    k = profile.intrinsics
    if profile.distortion_model == "fisheye":
        k1, k2, k3, k4 = (list(profile.distortion) + [0.0] * 4)[:4]
        return FisheyeLens(
            width=width,
            height=height,
            focal=k.fx * sx,
            focal_y=k.fy * sy,
            cx=(k.cx + 0.5) * sx,
            cy=(k.cy + 0.5) * sy,
            k1=k1,
            k2=k2,
            k3=k3,
            k4=k4,
            source="profile",
            note=note,
        )
    d = (list(profile.distortion) + [0.0] * 5)[:5]
    return PinholeLens(
        width=width,
        height=height,
        fx=k.fx * sx,
        fy=k.fy * sy,
        cx=(k.cx + 0.5) * sx,
        cy=(k.cy + 0.5) * sy,
        distortion=tuple(d),  # type: ignore[arg-type]
        source="profile",
        note=note,
    )


def map_lens(
    lens: PinholeLens | FisheyeLens,
    origin: tuple[float, float],
    scale: tuple[float, float],
    size: tuple[int, int],
) -> PinholeLens | FisheyeLens:
    """The same lens on a picture cropped at ``origin`` and scaled by ``scale``, of
    ``size`` (docs/decisions/0028): the principal point moves with the crop and scales,
    the focal length scales; distortion is in normalized coordinates and stays."""
    sx, sy = scale
    ox, oy = origin
    w, h = size
    if isinstance(lens, PinholeLens):
        return lens.model_copy(
            update={
                "width": w,
                "height": h,
                "fx": lens.fx * sx,
                "fy": lens.fy * sy,
                "cx": (lens.cx - ox) * sx,
                "cy": (lens.cy - oy) * sy,
            }
        )
    focal_y = lens.focal_y if lens.focal_y is not None else lens.focal
    return lens.model_copy(
        update={
            "width": w,
            "height": h,
            "focal": lens.focal * sx,
            "focal_y": None if abs(sx - sy) < 1e-9 and lens.focal_y is None else focal_y * sy,
            "cx": (lens.cx - ox) * sx,
            "cy": (lens.cy - oy) * sy,
        }
    )


def lens_from_layout(layout, width: int, height: int) -> CylinderLens:
    """The lens of a panorama with the stitch layout ``layout`` (``PanoramaLayout``)."""
    return CylinderLens(
        width=width,
        height=height,
        layout_width=layout.width,
        layout_height=layout.height,
        focal=layout.focal,
        theta0=layout.theta0,
        h0=layout.h0,
    )


def lens_for_video(
    video: str | os.PathLike[str],
    width: int,
    height: int,
    *,
    profile: str | os.PathLike[str] | None = None,
    focal: float | None = None,
    fisheye: bool | None = None,
    lineage: bool = True,
) -> PinholeLens | FisheyeLens | CylinderLens:
    """The lens model of a video: a ``profile`` file or a ``focal`` length if given, else
    the panorama layout of a panorama, else the camera profile of its camera and mode
    (the user's own or a shipped one, docs/decisions/0022), else a camera OpenPitch
    knows (a DJI Osmo Action 6 in Standard FOV, stabilization off), else an unknown lens,
    fitted with the pose: a fisheye for a DJI camera's wide FOV settings (or
    ``fisheye=True``), else a pinhole."""
    from pathlib import Path

    if profile is not None:
        from openpitch.core.camera.profile import load_profile

        return lens_from_profile(load_profile(profile), width, height, Path(profile).name)
    if focal is not None:
        return PinholeLens(
            width=width, height=height, fx=focal, fy=focal, cx=width / 2, cy=height / 2,
            source="given",
        )  # fmt: skip
    if fisheye:
        return unknown_fisheye(width, height)
    from openpitch.core.stitch.view import find_layout

    layout = find_layout(video)
    if layout is not None:
        return lens_from_layout(layout, width, height)
    through = _through_crop(video, width, height) if lineage else None
    if through is not None:
        return through
    from openpitch.core.camera.share import find_profile

    found = find_profile(video, width, height)
    if found is not None:
        path, camera_profile = found
        return lens_from_profile(camera_profile, width, height, path.name)
    from openpitch.core.stitch.geometry import LensError, lens_for

    try:
        known, warning = lens_for(video, width, height)
    except LensError:
        known, warning = None, None
    if known is None or warning is not None:
        if fisheye is None and _wide_fov(video):
            return unknown_fisheye(width, height)
        return unknown_lens(width, height)
    return PinholeLens(
        width=width,
        height=height,
        fx=known.focal,
        fy=known.focal,
        cx=known.cx,
        cy=known.cy,
        source="known",
        note="DJI Osmo Action 6, Standard FOV",
    )


def _through_crop(
    video: str | os.PathLike[str], width: int, height: int
) -> PinholeLens | FisheyeLens | None:
    """For a file cropped from its recording (docs/decisions/0028): the recording's
    profile or known lens, mapped through the crop onto ``width`` x ``height``. None
    when the file is not cropped, or the recording's lens is not known."""
    from openpitch.core.video.probe import probe
    from openpitch.core.video.provenance import pixel_map

    try:
        info = probe(video)
    except Exception:
        return None
    steps = info.provenance
    first = len(steps)
    while first > 0 and steps[first - 1].op in ("clip", "recode", "embed"):
        first -= 1
    if first == len(steps):
        return None
    pixels = pixel_map(steps, (info.width, info.height), first)
    if not pixels.cropped:
        return None
    sw, sh = pixels.source_size
    lens = lens_for_video(video, sw, sh, lineage=False)
    if lens.source not in ("profile", "known") or isinstance(lens, CylinderLens):
        return None
    # The file's own size may differ from width x height (a proxy of it).
    fx, fy = width / info.width, height / info.height
    return map_lens(
        lens,
        pixels.origin,
        (pixels.scale[0] * fx, pixels.scale[1] * fy),
        (width, height),
    )


def _wide_fov(video: str | os.PathLike[str]) -> bool:
    """Whether a DJI recording's FOV setting is one of the wide, non-rectilinear ones."""
    from openpitch.core.video.dji import read_header

    try:
        header = read_header(video)
    except Exception:  # unreadable metadata is no metadata
        return False
    return header is not None and (header.fov or "") not in ("", "standard")
