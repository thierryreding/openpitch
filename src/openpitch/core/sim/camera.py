# SPDX-License-Identifier: GPL-3.0-or-later
"""Camera models for synthetic footage: world points (meters) to source pixels.

- ``cylinder``: what the two-camera rig's panorama will be (docs/design/panorama.md):
  azimuth maps linearly to x, and height over horizontal distance to y. 180 degrees fit
  in one image; vertical lines stay vertical.
- ``pinhole``: one rectilinear camera (the Osmo Action 6 in Standard (Dewarp) FOV is
  rectilinear, docs/design/camera.md), pitched down.

The default focal length, 1515 px, is the Osmo's in 4:3 4K with stabilization off.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OSMO_FOCAL = 1515.0


@dataclass(frozen=True)
class Camera:
    #: Camera center (x, y, z) in pitch coordinates (meters).
    position: tuple[float, float, float]
    width: int
    height: int
    focal: float = OSMO_FOCAL
    kind: str = "cylinder"
    #: Image row of the horizon (cylinder), or the principal point's row (pinhole).
    cy: float = 0.0
    #: Downward tilt in degrees (pinhole only).
    tilt: float = 0.0

    @classmethod
    def for_pitch(
        cls,
        length: float,
        width: float,
        *,
        mast: float = 6.0,
        behind: float = 5.0,
        kind: str = "cylinder",
        focal: float = OSMO_FOCAL,
    ) -> Camera:
        """A camera on a mast ``mast`` meters high, ``behind`` meters behind the near
        touchline at the halfway line, framed so that the whole pitch is in view."""
        pos = (length / 2, -behind, mast)
        if kind == "cylinder":
            w = int(np.ceil(focal * np.pi / 2)) * 2  # 180 degrees
            # Heads (2 m) on the far touchline 120 px below the top; feet on the near
            # touchline 500 px above the bottom, leaving some foreground (people
            # between the camera and the pitch).
            cy = 120.0 - focal * (mast - 2.0) / (width + behind)
            h = int(np.ceil((cy + focal * mast / behind + 500) / 2)) * 2
            return cls(pos, w, h, focal, kind, cy)
        if kind == "pinhole":
            # 4:3 4K, aimed at the middle of the pitch.
            tilt = float(np.degrees(np.arctan2(mast, behind + width / 2)))
            return cls(pos, 3840, 2880, focal, kind, 1440.0, tilt)
        raise ValueError(f"unknown camera kind {kind!r}")

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``points`` (N, 3) -> image points (N, 2) and distance (N,), the depth along
        the axis for a pinhole, the horizontal distance for a cylinder. Points behind
        the camera get NaN."""
        p = np.asarray(points, np.float64).reshape(-1, 3) - np.array(self.position)
        if self.kind == "cylinder":
            rho = np.hypot(p[:, 0], p[:, 1])
            theta = np.arctan2(p[:, 0], p[:, 1])
            u = self.width / 2 + self.focal * theta
            v = self.cy - self.focal * p[:, 2] / np.maximum(rho, 1e-6)
            behind = np.abs(theta) > np.pi / 2
            uv = np.column_stack([u, v])
            uv[behind] = np.nan
            return uv, rho
        a = np.radians(self.tilt)
        forward = np.array([0.0, np.cos(a), -np.sin(a)])
        up = np.array([0.0, np.sin(a), np.cos(a)])
        depth = p @ forward
        u = self.width / 2 + self.focal * p[:, 0] / np.maximum(depth, 1e-6)
        v = self.cy - self.focal * (p @ up) / np.maximum(depth, 1e-6)
        uv = np.column_stack([u, v])
        uv[depth <= 0.1] = np.nan
        return uv, depth

    def person_boxes(self, ground: np.ndarray, heights: np.ndarray) -> np.ndarray:
        """Boxes (N, 4) of people standing at ``ground`` (N, 2) with ``heights`` (N,):
        from the feet to the head, 0.38 times the height wide."""
        ground = np.asarray(ground, np.float64).reshape(-1, 2)
        zeros = np.zeros(len(ground))
        feet, dist = self.project(np.column_stack([ground, zeros]))
        head, _ = self.project(np.column_stack([ground, heights]))
        half = 0.19 * heights * self.focal / np.maximum(dist, 1e-6)
        return np.column_stack([feet[:, 0] - half, head[:, 1], feet[:, 0] + half, feet[:, 1]])

    def ball_boxes(self, centers: np.ndarray, diameter: float = 0.22) -> np.ndarray:
        """Boxes (N, 4) of balls of ``diameter`` meters centered at ``centers`` (N, 3)."""
        uv, dist = self.project(centers)
        half = diameter / 2 * self.focal / np.maximum(dist, 1e-6)
        return np.column_stack([uv[:, 0] - half, uv[:, 1] - half, uv[:, 0] + half, uv[:, 1] + half])

    def pitch_area(
        self, length: float, width: float, margin: float = 1.0, per_side: int = 8
    ) -> list[tuple[float, float]]:
        """The pitch outline, ``margin`` meters outside the lines, as an image polygon:
        the points a user would click around the pitch (lines curve in a cylinder),
        kept inside the image like clicks."""
        lo, hi = -margin, length + margin
        bottom, top = -margin, width + margin
        s = np.linspace(0, 1, per_side, endpoint=False)
        edges = [
            np.column_stack([lo + (hi - lo) * s, np.full(per_side, bottom)]),
            np.column_stack([np.full(per_side, hi), bottom + (top - bottom) * s]),
            np.column_stack([hi - (hi - lo) * s, np.full(per_side, top)]),
            np.column_stack([np.full(per_side, lo), top - (top - bottom) * s]),
        ]
        ground = np.vstack(edges)
        uv, _ = self.project(np.column_stack([ground, np.zeros(len(ground))]))
        uv = uv[~np.isnan(uv).any(axis=1)]
        uv[:, 0] = np.clip(uv[:, 0], 0, self.width)
        uv[:, 1] = np.clip(uv[:, 1], 0, self.height)
        return [(round(float(x), 1), round(float(y), 1)) for x, y in uv]


@dataclass(frozen=True)
class SwaySpec:
    """A camera swaying on a mast: small rotations about its center over time.

    Each axis (yaw, pitch, roll) oscillates at about ``hz`` with its amplitude (degrees),
    plus a slow drift of up to ``drift`` degrees. A mast top moving a few centimetres
    turns a camera 6 m up by up to about a degree. ``knock_at`` (seconds): from then on
    the aim is off by ``knock`` degrees (yaw, pitch, roll) for good, as when the rig is
    bumped.
    """

    yaw: float = 0.5
    pitch: float = 0.3
    roll: float = 0.15
    hz: float = 1.2
    drift: float = 0.2
    knock_at: float | None = None
    knock: tuple[float, float, float] = (1.5, 0.8, 0.3)
    seed: int = 0

    def angles(self, times: np.ndarray) -> np.ndarray:
        """(T, 3) yaw, pitch, roll in degrees at ``times`` (seconds)."""
        rng = np.random.default_rng(self.seed)
        t = np.asarray(times, np.float64)[:, None]
        amp = np.array([self.yaw, self.pitch, self.roll])
        # Two close frequencies per axis: the swing waxes and wanes like in gusts.
        f1 = self.hz * rng.uniform(0.85, 1.15, 3)
        f2 = self.hz * rng.uniform(0.6, 0.8, 3)
        p1, p2, p3 = (rng.uniform(0, 2 * np.pi, 3) for _ in range(3))
        w1, w2 = 2 * np.pi * f1 * t + p1, 2 * np.pi * f2 * t + p2
        swing = amp * (0.7 * np.sin(w1) + 0.3 * np.sin(w2))
        slow = rng.uniform(0.03, 0.08, 3)
        drift = self.drift * np.sin(2 * np.pi * slow * t + p3) * np.array([1.0, 0.6, 0.3])
        out = swing + drift
        if self.knock_at is not None:
            out = out + (t >= self.knock_at) * np.array(self.knock)
        return out

    def homographies(self, camera: Camera, times: np.ndarray) -> np.ndarray:
        """(T, 3, 3): the reference picture mapped to the swayed picture at ``times``."""
        from openpitch.core.motion import rotation_homography

        center = (camera.width / 2, camera.height / 2)
        return np.stack([rotation_homography(*a, camera.focal, center) for a in self.angles(times)])
