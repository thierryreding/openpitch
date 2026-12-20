# SPDX-License-Identifier: GPL-3.0-or-later
"""Measuring a pitch on a map: a satellite picture with a scale bar (docs/decisions/0021).

The user clicks the two ends of the map's scale bar and gives its length, then the
pitch's four corners (where the touchlines meet the goal lines). From those the pitch's
length and width follow, with how far the picture is from a rectangle and how much a
click's error moves the result. Other distances (the penalty area, the goal area) can be
measured the same way.

A map's picture is close to a vertical view at one scale across a pitch (web maps keep
the scale of their centre over a screenful), so plain distances in pixels times the
scale are good to about the click error. Satellite pictures are sometimes taken a little
obliquely; the corner angles show that.

Pitches do not always keep the standard markings. Once the corners are placed, the
markings can be drawn onto the picture (``pitch_to_picture``) and fitted to the painted
lines by dragging them (``marking_handles``, ``marking_value``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

Point = tuple[float, float]


class MeasureError(ValueError):
    """The clicks do not make a measurement."""


class Scale(BaseModel):
    """Meters per pixel of the picture, and the scale bar it came from."""

    model_config = ConfigDict(frozen=True)

    meters_per_pixel: float = Field(gt=0)
    #: The scale bar's length in pixels (none if the scale was given as a number).
    bar_pixels: float | None = None

    @classmethod
    def from_bar(cls, a: Point, b: Point, meters: float) -> Scale:
        pixels = math.dist(a, b)
        if pixels < 1:
            raise MeasureError("the scale bar's ends are the same point")
        if meters <= 0:
            raise MeasureError("the scale bar's length must be positive")
        return cls(meters_per_pixel=meters / pixels, bar_pixels=pixels)

    def relative_error(self, click_px: float) -> float:
        """Relative error of the scale from clicking each end of the bar ``click_px``
        off (along the bar), at one standard deviation."""
        if self.bar_pixels is None:
            return 0.0
        return math.sqrt(2) * click_px / self.bar_pixels


def order_corners(corners: Sequence[Point]) -> list[Point]:
    """Four corners in order around the pitch (counter-clockwise in the picture, which
    is clockwise on screen since y runs down), starting from the first one given."""
    if len(corners) != 4:
        raise MeasureError(f"a pitch has 4 corners, got {len(corners)}")
    cx = sum(p[0] for p in corners) / 4
    cy = sum(p[1] for p in corners) / 4
    angles = [math.atan2(p[1] - cy, p[0] - cx) for p in corners]
    order = sorted(range(4), key=lambda i: angles[i])
    start = order.index(0)
    return [tuple(corners[i]) for i in order[start:] + order[:start]]  # type: ignore[misc]


class Distance(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    meters: float
    #: One standard deviation, from the clicks and the scale.
    error: float


class PitchMeasurement(BaseModel):
    """A pitch measured on a picture."""

    model_config = ConfigDict(frozen=True)

    #: Along the touchlines and along the goal lines: the mean of each pair of sides.
    length: float
    width: float
    length_error: float
    width_error: float
    #: The four sides in order around the pitch (meters).
    sides: tuple[float, float, float, float]
    #: The corners' angles minus 90 degrees, in order; large ones mean a wrong click, an
    #: oblique picture or a pitch that is not a rectangle.
    corner_angles: tuple[float, float, float, float]
    #: The two opposite sides of a pair differ by at most this (meters).
    side_mismatch: float
    meters_per_pixel: float
    #: Other distances measured, by name.
    distances: tuple[Distance, ...] = ()

    @property
    def worst_angle(self) -> float:
        return max(abs(a) for a in self.corner_angles)

    def warnings(self) -> list[str]:
        out = []
        if self.worst_angle > 3:
            out.append(
                f"a corner is {self.worst_angle:.1f} degrees off square: check the clicks"
                " (or the picture is oblique)"
            )
        if self.side_mismatch > max(1.0, 3 * max(self.length_error, self.width_error)):
            out.append(f"opposite sides differ by {self.side_mismatch:.1f} m: check the corners")
        return out


def _distance_error(pixels: float, scale: Scale, click_px: float) -> float:
    meters = pixels * scale.meters_per_pixel
    from_clicks = math.sqrt(2) * click_px * scale.meters_per_pixel
    from_scale = meters * scale.relative_error(click_px)
    return math.hypot(from_clicks, from_scale)


def measure_distance(
    name: str, a: Point, b: Point, scale: Scale, click_px: float = 1.0
) -> Distance:
    pixels = math.dist(a, b)
    return Distance(
        name=name,
        meters=pixels * scale.meters_per_pixel,
        error=_distance_error(pixels, scale, click_px),
    )


def measure_pitch(
    corners: Sequence[Point],
    scale: Scale,
    click_px: float = 1.0,
    distances: Sequence[tuple[str, Point, Point]] = (),
) -> PitchMeasurement:
    """The pitch's size from its four corners (any order) on a picture of ``scale``.

    ``click_px``: how far a click may be off, in pixels (one standard deviation).
    """
    c = order_corners(corners)
    sides_px = [math.dist(c[i], c[(i + 1) % 4]) for i in range(4)]
    if min(sides_px) < 1:
        raise MeasureError("two corners are the same point")
    angles = []
    for i in range(4):
        prev, here, nxt = c[i - 1], c[i], c[(i + 1) % 4]
        ax, ay = prev[0] - here[0], prev[1] - here[1]
        bx, by = nxt[0] - here[0], nxt[1] - here[1]
        cos = (ax * bx + ay * by) / (math.hypot(ax, ay) * math.hypot(bx, by))
        angles.append(math.degrees(math.acos(max(-1.0, min(1.0, cos)))) - 90.0)
    mpp = scale.meters_per_pixel
    sides = [s * mpp for s in sides_px]
    pair_a = (sides[0] + sides[2]) / 2
    pair_b = (sides[1] + sides[3]) / 2
    if pair_a >= pair_b:
        length, width = pair_a, pair_b
        length_px, width_px = (sides_px[0] + sides_px[2]) / 2, (sides_px[1] + sides_px[3]) / 2
    else:
        length, width = pair_b, pair_a
        length_px, width_px = (sides_px[1] + sides_px[3]) / 2, (sides_px[0] + sides_px[2]) / 2

    # The mean of two sides: their click errors average down by sqrt(2), the scale's not.
    def error(pixels: float) -> float:
        from_clicks = click_px * mpp
        from_scale = pixels * mpp * scale.relative_error(click_px)
        return math.hypot(from_clicks, from_scale)

    return PitchMeasurement(
        length=length,
        width=width,
        length_error=error(length_px),
        width_error=error(width_px),
        sides=tuple(sides),  # type: ignore[arg-type]
        corner_angles=tuple(angles),  # type: ignore[arg-type]
        side_mismatch=max(abs(sides[0] - sides[2]), abs(sides[1] - sides[3])),
        meters_per_pixel=mpp,
        distances=tuple(measure_distance(n, a, b, scale, click_px) for n, a, b in distances),
    )


#: The markings that can be measured like the pitch (``PitchDims`` fields).
MARKINGS = {
    "penalty_depth": "penalty area, from the goal line",
    "penalty_width": "penalty area, along the goal line",
    "goal_area_depth": "goal area, from the goal line",
    "goal_area_width": "goal area, along the goal line",
    "penalty_spot": "penalty spot, from the goal line",
    "circle_radius": "centre circle (the radius)",
    "goal_width": "between the posts",
}


def pitch_to_picture(corners: Sequence[Point], length: float, width: float):
    """The homography ``(3, 3)`` from pitch meters (centre origin, x along the
    touchlines) to the picture's pixels, through the four clicked corners (any order).

    The markings are symmetric about both of the pitch's axes, so which corner becomes
    which is decided only by which pair of sides is the length.
    """
    import numpy as np

    from openpitch.core.pitch.calibration import fit_homography

    c = order_corners(corners)
    sides = [math.dist(c[i], c[(i + 1) % 4]) for i in range(4)]
    hl, hw = length / 2, width / 2
    if sides[0] + sides[2] >= sides[1] + sides[3]:  # c0 -> c1 runs along a touchline
        pitch = [(-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)]
    else:
        pitch = [(-hl, -hw), (-hl, hw), (hl, hw), (hl, -hw)]
    return fit_homography(np.array(pitch), np.array(c))


def apply_homography(h, points):
    """``points`` ``(N, 2)`` mapped by the homography ``h``."""
    import numpy as np

    p = np.asarray(points, np.float64).reshape(-1, 2)
    q = np.column_stack([p, np.ones(len(p))]) @ np.asarray(h).T
    return q[:, :2] / q[:, 2:3]


def marking_handles(dims) -> dict[str, list[Point]]:
    """Where each marking can be grabbed to change it, on the pitch (meters): the middle
    of a box's front line (its depth), its front corners (its width), the penalty
    spots, the centre circle's top and bottom (its radius), the posts (the goal's
    width). Both ends of the pitch have them; they change the same size."""
    hl = dims.length / 2
    out: dict[str, list[Point]] = {name: [] for name in MARKINGS}
    for sign in (-1.0, 1.0):
        goal = sign * hl
        for depth_name, width_name, depth, w in (
            ("penalty_depth", "penalty_width", dims.penalty_depth, dims.penalty_width),
            ("goal_area_depth", "goal_area_width", dims.goal_area_depth, dims.goal_area_width),
        ):
            x = goal - sign * depth
            out[depth_name].append((x, 0.0))
            out[width_name] += [(x, -w / 2), (x, w / 2)]
        out["penalty_spot"].append((goal - sign * dims.penalty_spot, 0.0))
        out["goal_width"] += [(goal, -dims.goal_width / 2), (goal, dims.goal_width / 2)]
    out["circle_radius"] += [(0.0, -dims.circle_radius), (0.0, dims.circle_radius)]
    return out


def marking_value(name: str, point: Point, dims) -> float:
    """The size ``name`` that puts its handle at ``point`` (pitch meters): a dragged
    handle becomes a size. Depths count from the nearer goal line, widths are twice the
    distance from the long axis, the circle's radius is the distance from the centre."""
    x, y = point
    hl = dims.length / 2
    if name in ("penalty_depth", "goal_area_depth", "penalty_spot"):
        return max(0.0, hl - abs(x))
    if name in ("penalty_width", "goal_area_width", "goal_width"):
        return 2 * abs(y)
    if name == "circle_radius":
        return math.hypot(x, y)
    raise MeasureError(f"not a marking: {name}")


def pitch_dims(length: float, width: float, markings: dict[str, float] | None = None):
    """A ``PitchDims`` of a measured size. Markings not given are the full-size ones,
    unless the pitch is too small for them (a youth pitch): then they are scaled with
    the pitch, which is a guess to check against the picture."""
    from openpitch.core.pitch.model import PitchDims

    fields = {k: round(v, 2) for k, v in (markings or {}).items() if k in MARKINGS}
    fields.update(length=round(length, 1), width=round(width, 1))
    full = PitchDims()
    data = full.model_dump()
    try:
        return PitchDims.model_validate({**data, **fields})
    except ValueError:
        pass
    k = min(length / full.length, width / full.width)
    for name in MARKINGS:
        data[name] = round(getattr(full, name) * k, 2)
    return PitchDims.model_validate({**data, **fields})
