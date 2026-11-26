# SPDX-License-Identifier: GPL-3.0-or-later
"""Lens models for pitch calibration: a pixel becomes a ray in the camera's frame, and a
ray becomes a pixel (docs/decisions/0019).

Camera frame: x right, y down, z forward. Pixel coordinates are continuous source
pixels (pixel ``i`` covers ``[i, i + 1)``), as everywhere in OpenPitch's geometry.

- ``PinholeLens``: a rectilinear camera, with OpenCV's distortion terms when a camera
  profile gives them (``k1 k2 p1 p2 k3``). Without a profile, the focal length is fitted
  with the pose (``source: "fitted"``).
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


Lens = Annotated[PinholeLens | CylinderLens, Field(discriminator="kind")]


def unknown_lens(width: int, height: int, hfov: float = 90.0) -> PinholeLens:
    """A pinhole of unknown focal length (fitted with the pose), centred."""
    focal = width / 2 / math.tan(math.radians(hfov) / 2)
    return PinholeLens(
        width=width, height=height, fx=focal, fy=focal, cx=width / 2, cy=height / 2,
        source="fitted",
    )  # fmt: skip


def lens_from_profile(profile, width: int, height: int, note: str | None = None) -> PinholeLens:
    """The lens of a camera profile (``openpitch.core.camera.CameraProfile``), scaled to
    a picture of ``width`` x ``height``. OpenCV puts pixel centres at integers, so the
    principal point moves by half a pixel into continuous coordinates."""
    sx, sy = width / profile.mode.width, height / profile.mode.height
    k = profile.intrinsics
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
) -> PinholeLens | CylinderLens:
    """The lens model of a video: a ``profile`` file or a ``focal`` length if given, else
    the panorama layout of a panorama, else a camera OpenPitch knows (a DJI Osmo Action 6
    in Standard FOV, stabilization off), else an unknown pinhole (focal fitted)."""
    from pathlib import Path

    if profile is not None:
        from openpitch.core.camera.profile import load_profile

        return lens_from_profile(load_profile(profile), width, height, Path(profile).name)
    if focal is not None:
        return PinholeLens(
            width=width, height=height, fx=focal, fy=focal, cx=width / 2, cy=height / 2,
            source="given",
        )  # fmt: skip
    from openpitch.core.stitch.view import find_layout

    layout = find_layout(video)
    if layout is not None:
        return lens_from_layout(layout, width, height)
    from openpitch.core.stitch.geometry import LensError, lens_for

    try:
        known, warning = lens_for(video, width, height)
    except LensError:
        return unknown_lens(width, height)
    if warning is not None:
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
