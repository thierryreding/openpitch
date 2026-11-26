# SPDX-License-Identifier: GPL-3.0-or-later
"""The pitch model: a soccer pitch's size and markings, its landmarks and its lines
(docs/decisions/0019, docs/design/calibration.md).

Coordinates are meters with the origin on the centre spot: x along the length towards
the right end as seen from the camera, y across towards the far touchline, z up. So the
left end is at ``x = -length / 2`` and the near touchline at ``y = -width / 2``.

Youth pitches vary a lot, so every size is the user's to set; they default to the
standard full-size ones.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class PitchDims(BaseModel):
    """A soccer pitch: the rectangle inside the lines, and the markings (meters)."""

    model_config = ConfigDict(frozen=True)

    sport: Literal["soccer"] = "soccer"
    #: Along the touchlines, and along the goal lines.
    length: float = Field(105.0, gt=0)
    width: float = Field(68.0, gt=0)
    #: Penalty area: how far it reaches into the pitch, and its width along the goal line.
    penalty_depth: float = Field(16.5, gt=0)
    penalty_width: float = Field(40.32, gt=0)
    #: Goal area (the six-yard box).
    goal_area_depth: float = Field(5.5, gt=0)
    goal_area_width: float = Field(18.32, gt=0)
    #: Penalty spot's distance from the goal line.
    penalty_spot: float = Field(11.0, gt=0)
    #: Radius of the centre circle and of the penalty arc (about the penalty spot).
    circle_radius: float = Field(9.15, gt=0)
    #: Between the posts.
    goal_width: float = Field(7.32, gt=0)

    @model_validator(mode="after")
    def _fits(self) -> PitchDims:
        if self.penalty_width >= self.width or self.goal_area_width > self.penalty_width:
            raise ValueError("the penalty and goal areas must be narrower than the pitch")
        if 2 * self.penalty_depth >= self.length or self.goal_area_depth > self.penalty_depth:
            raise ValueError("the penalty and goal areas must be shorter than half the pitch")
        if self.penalty_spot >= self.length / 2:
            raise ValueError("the penalty spot must lie in its half")
        return self

    @property
    def half(self) -> tuple[float, float]:
        return self.length / 2, self.width / 2


#: Landmark names, in the order Studio and ``openpitch pitch landmarks`` list them.
LANDMARK_GROUPS: dict[str, list[str]] = {
    "corners": ["corner_near_left", "corner_far_left", "corner_near_right", "corner_far_right"],
    "halfway": ["halfway_near", "halfway_far", "centre"],
    "circle": ["circle_near", "circle_far", "circle_left", "circle_right"],
}
for _side in ("left", "right"):
    LANDMARK_GROUPS[f"{_side} end"] = [
        f"{_side}_post_near",
        f"{_side}_post_far",
        f"{_side}_six_near_line",
        f"{_side}_six_far_line",
        f"{_side}_six_near",
        f"{_side}_six_far",
        f"{_side}_box_near_line",
        f"{_side}_box_far_line",
        f"{_side}_box_near",
        f"{_side}_box_far",
        f"{_side}_penalty_spot",
        f"{_side}_arc_near",
        f"{_side}_arc_far",
    ]
LANDMARK_NAMES = [name for names in LANDMARK_GROUPS.values() for name in names]


def landmarks(dims: PitchDims) -> dict[str, tuple[float, float]]:
    """Every named landmark of ``dims``: name -> (x, y) in meters."""
    hl, hw = dims.half
    r = dims.circle_radius
    out: dict[str, tuple[float, float]] = {
        "corner_near_left": (-hl, -hw),
        "corner_far_left": (-hl, hw),
        "corner_near_right": (hl, -hw),
        "corner_far_right": (hl, hw),
        "halfway_near": (0.0, -hw),
        "halfway_far": (0.0, hw),
        "centre": (0.0, 0.0),
        "circle_near": (0.0, -r),
        "circle_far": (0.0, r),
        "circle_left": (-r, 0.0),
        "circle_right": (r, 0.0),
    }
    # Where the penalty arc (about the spot) crosses the front of the box.
    front = dims.penalty_depth - dims.penalty_spot
    arc_y = math.sqrt(max(0.0, r * r - front * front))
    for side, sign in (("left", -1.0), ("right", 1.0)):
        goal = sign * hl
        inward = -sign
        for name, depth, w in (
            ("six", dims.goal_area_depth, dims.goal_area_width),
            ("box", dims.penalty_depth, dims.penalty_width),
        ):
            out[f"{side}_{name}_near_line"] = (goal, -w / 2)
            out[f"{side}_{name}_far_line"] = (goal, w / 2)
            out[f"{side}_{name}_near"] = (goal + inward * depth, -w / 2)
            out[f"{side}_{name}_far"] = (goal + inward * depth, w / 2)
        out[f"{side}_post_near"] = (goal, -dims.goal_width / 2)
        out[f"{side}_post_far"] = (goal, dims.goal_width / 2)
        out[f"{side}_penalty_spot"] = (goal + inward * dims.penalty_spot, 0.0)
        out[f"{side}_arc_near"] = (goal + inward * dims.penalty_depth, -arc_y)
        out[f"{side}_arc_far"] = (goal + inward * dims.penalty_depth, arc_y)
    return {name: out[name] for name in LANDMARK_NAMES}


def _arc(cx: float, cy: float, r: float, a0: float, a1: float, n: int) -> np.ndarray:
    a = np.linspace(a0, a1, n)
    return np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a)])


def lines(dims: PitchDims) -> list[np.ndarray]:
    """The pitch markings as polylines ``(N, 2)`` in meters: outline, halfway line,
    centre circle and spot, penalty and goal areas, penalty spots and arcs."""
    hl, hw = dims.half
    r = dims.circle_radius
    spot = 0.25
    out = [
        np.array([(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw), (-hl, -hw)]),
        np.array([(0.0, -hw), (0.0, hw)]),
        _arc(0, 0, r, 0, 2 * math.pi, 97),
        _arc(0, 0, spot, 0, 2 * math.pi, 13),
    ]
    front = dims.penalty_depth - dims.penalty_spot
    half_angle = math.acos(min(1.0, front / r))
    for sign in (-1.0, 1.0):
        goal = sign * hl
        inward = -sign
        for depth, w in (
            (dims.penalty_depth, dims.penalty_width),
            (dims.goal_area_depth, dims.goal_area_width),
        ):
            x = goal + inward * depth
            out.append(np.array([(goal, -w / 2), (x, -w / 2), (x, w / 2), (goal, w / 2)]))
        sx = goal + inward * dims.penalty_spot
        out.append(_arc(sx, 0, spot, 0, 2 * math.pi, 13))
        # The arc outside the box, centred on the direction into the pitch.
        centre_angle = 0.0 if inward > 0 else math.pi
        out.append(_arc(sx, 0, r, centre_angle - half_angle, centre_angle + half_angle, 33))
    return out


def densify(polyline: np.ndarray, step: float = 1.0) -> np.ndarray:
    """``polyline`` with points added so none are more than ``step`` meters apart (a
    straight line on the ground is curved in a wide-angle picture)."""
    p = np.asarray(polyline, np.float64)
    if len(p) < 2:
        return p
    parts = []
    for a, b in zip(p[:-1], p[1:], strict=True):
        n = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / step)))
        t = np.arange(n)[:, None] / n
        parts.append(a + t * (b - a))
    parts.append(p[-1:])
    return np.concatenate(parts)


def outside_distance(dims: PitchDims, xy: np.ndarray) -> np.ndarray:
    """How far (meters) points ``(N, 2)`` lie outside the pitch rectangle (0 inside)."""
    p = np.asarray(xy, np.float64).reshape(-1, 2)
    hl, hw = dims.half
    dx = np.maximum(np.abs(p[:, 0]) - hl, 0)
    dy = np.maximum(np.abs(p[:, 1]) - hw, 0)
    return np.hypot(dx, dy)
