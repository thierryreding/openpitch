# SPDX-License-Identifier: GPL-3.0-or-later
"""A field placed on the calibrated pitch (docs/decisions/0024): the pitch played on
when it is not the full-size one the camera is calibrated on, such as a small-sided
game's field marked with cones.

The camera is calibrated on the full-size pitch (the reference pitch, 0019). The
field's marks are clicked in the video, each as a landmark of the field (its corners,
halfway line ends, goal posts); the calibration turns each click into a point on the
reference pitch's ground, and the field's centre, angle and (unless given) size are
fitted to them. ``FieldCamera`` then gives positions in the field's coordinates, so
everything after calibration works on the field unchanged.

The fit: for a given angle, the points rotated into the field's frame are a linear
function of the centre and the half sizes, solved by least squares; the angle is
searched over the full turn, then refined. The landmark names say which corner is which
(near and far, left and right as seen from the camera), so the field's orientation is
never ambiguous.
"""

from __future__ import annotations

import datetime as _dt
import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from openpitch.core.pitch.calibration import CalibrationError, Camera
from openpitch.core.pitch.model import PitchDims

#: The landmarks a field is placed from, named as seen from the camera (the middles of
#: its near and far sides are ``halfway_near`` and ``halfway_far``): as multiples of
#: (length / 2, width / 2), plus the goal posts at half the goal width across.
SCALABLE: dict[str, tuple[float, float]] = {
    "corner_near_left": (-1, -1),
    "corner_far_left": (-1, 1),
    "corner_near_right": (1, -1),
    "corner_far_right": (1, 1),
    "halfway_near": (0, -1),
    "halfway_far": (0, 1),
    "centre": (0, 0),
    "left_post_near": (-1, 0),
    "left_post_far": (-1, 0),
    "right_post_near": (1, 0),
    "right_post_far": (1, 0),
}
#: Posts: across the goal mouth, at half the goal width (``PitchDims.goal_width``).
_POST_SIGN = {"left_post_near": -1, "left_post_far": 1, "right_post_near": -1, "right_post_far": 1}


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


class FieldPoint(BaseModel):
    """A mark of the field clicked in the video: the field's landmark it is, and its
    pixel in the reference picture (like a calibration point, 0019)."""

    model_config = ConfigDict(frozen=True)

    name: str
    image: tuple[float, float]
    #: The frame it was clicked on (informational).
    pts: int | None = None

    @model_validator(mode="after")
    def _known(self) -> FieldPoint:
        if self.name not in SCALABLE:
            raise ValueError(f"{self.name!r} is not a field mark: {', '.join(SCALABLE)}")
        return self


class FieldResidual(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    #: From where the click meets the ground to where the fitted field puts the landmark
    #: (meters); None: the click misses the ground.
    ground_m: float | None = None


class FieldFit(BaseModel):
    model_config = ConfigDict(frozen=True)

    points: int
    #: Whether the size came out of the fit (else it was given).
    measured: bool
    rms_m: float
    max_m: float
    residuals: list[FieldResidual]


class PitchField(BaseModel):
    """The pitch played on, placed on the reference pitch: its size and markings, the
    clicked marks it was fitted from, and the fit (None until there are enough)."""

    model_config = ConfigDict(frozen=True)

    #: Its size and markings. Fitted when ``size_given`` is false.
    dims: PitchDims
    #: The size was entered (or taken from the pitch library), not fitted.
    size_given: bool = False
    points: list[FieldPoint] = []
    #: Its centre on the reference pitch (meters) and the angle of its x axis from the
    #: reference pitch's x axis (degrees, counterclockwise seen from above).
    centre: tuple[float, float] | None = None
    angle: float | None = None
    fit: FieldFit | None = None
    author: str | None = None
    created_at: str = Field(default_factory=_now)

    @property
    def ready(self) -> bool:
        return self.centre is not None and self.angle is not None

    def _r(self) -> np.ndarray:
        a = math.radians(self.angle or 0.0)
        return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])

    def to_field(self, xy: np.ndarray) -> np.ndarray:
        """Reference pitch meters ``(N, 2)`` to the field's."""
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        return (xy - np.asarray(self.centre)) @ self._r()

    def to_reference(self, xy: np.ndarray) -> np.ndarray:
        """The field's meters ``(N, 2)`` to the reference pitch's."""
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        return xy @ self._r().T + np.asarray(self.centre)

    def corners(self) -> np.ndarray:
        """The field's corners on the reference pitch ``(4, 2)``, around it."""
        hl, hw = self.dims.half
        return self.to_reference(np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]]))


class FieldCamera:
    """A calibrated camera whose ground coordinates are a field's (same interface as
    ``openpitch.core.pitch.calibration.Camera``)."""

    def __init__(self, camera: Camera, field: PitchField) -> None:
        if not field.ready:
            raise CalibrationError("the field is not placed yet")
        self.camera = camera
        self.field = field
        self.lens = camera.lens
        self.pose = camera.pose

    def to_pitch(self, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xy, ok = self.camera.to_pitch(pixels)
        return self.field.to_field(xy), ok

    def to_image(self, xy: np.ndarray, z: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        return self.camera.to_image(self.field.to_reference(xy), z)


# -- the fit -------------------------------------------------------------------------------


def _model(names: list[str], half: tuple[float, float], goal_width: float) -> np.ndarray:
    """Where ``names`` are on a field of half sizes ``half`` (its own meters)."""
    out = np.empty((len(names), 2))
    for i, n in enumerate(names):
        fx, fy = SCALABLE[n]
        out[i] = (fx * half[0], fy * half[1] + _POST_SIGN.get(n, 0) * goal_width / 2)
    return out


def _solve(angle: float, names: list[str], p: np.ndarray, goal_width: float, half=None):
    """For ``angle``: the centre and the half sizes that fit best (``half`` given: only
    the centre), and each point's error."""
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    q = p @ rot  # the points in the field's axes
    if half is None:
        n = len(names)
        a = np.zeros((2 * n, 4))
        rhs = (q - _model(names, (0.0, 0.0), goal_width)).reshape(-1)
        for i, name in enumerate(names):
            fx, fy = SCALABLE[name]
            a[2 * i] = (1, 0, fx, 0)
            a[2 * i + 1] = (0, 1, 0, fy)
        sol, *_ = np.linalg.lstsq(a, rhs, rcond=None)
        centre_rot, half = sol[:2], (float(sol[2]), float(sol[3]))
    else:
        centre_rot = (q - _model(names, half, goal_width)).mean(axis=0)
    err = np.linalg.norm(q - (_model(names, half, goal_width) + centre_rot), axis=1)
    return centre_rot @ rot.T, half, err


def fit_field(
    points: list[tuple[str, tuple[float, float]]],
    size: tuple[float, float] | None = None,
    goal_width: float = 5.0,
) -> tuple[tuple[float, float], float, tuple[float, float], np.ndarray]:
    """Place a field on the reference pitch from ``points``: each a landmark of the field
    named as seen from the camera (``SCALABLE``: corners, the middles of the near and
    far sides, the centre, goal posts ``goal_width`` apart) and its point on the
    reference pitch's ground (meters). ``size``: its length and width, if known (either
    way round); else they are fitted.

    Returns the centre, the angle of the named field's x axis (degrees), its size along
    its x and y axes (which may have the length across: ``orient`` turns it), and each
    point's error (meters). Raises ``CalibrationError`` when the points cannot place
    it."""
    names = [name for name, _ in points]
    p = np.array([xy for _, xy in points], np.float64).reshape(-1, 2)
    if len(set(names)) != len(names):
        raise CalibrationError("a field mark is clicked twice")
    unknown = [n for n in names if n not in SCALABLE]
    if unknown:
        raise CalibrationError(
            f"{', '.join(unknown)}: a field is placed from its corners, the middles of its"
            " near and far sides, its centre and its goal posts"
        )
    if size is None:
        xs = {SCALABLE[n][0] for n in names}
        ys = {SCALABLE[n][1] for n in names if n not in _POST_SIGN}
        if len(names) < 3 or len(xs) < 2 or len(ys) < 2:
            raise CalibrationError(
                "to measure the field, click at least 3 marks that span its length and"
                " its width (best: its 4 corners); or enter its size"
            )
        halves = [None]
    else:
        if len(names) < 2:
            raise CalibrationError("a field of a given size needs at least 2 marks")
        halves = [(size[0] / 2, size[1] / 2), (size[1] / 2, size[0] / 2)]
    if np.ptp(p, axis=0).max() < 1.0:
        raise CalibrationError("the marks are all within a metre of each other")

    best = None
    for half in halves:

        def total(angle: float, half=half):
            centre, h, err = _solve(angle, names, p, goal_width, half)
            # Turned by half a turn with negative sizes fits as well: never take that.
            wrong = sum(max(0.0, -v) for v in h) * 1e3
            return float(np.sum(err**2)) + wrong, centre, h, err

        angles = np.radians(np.arange(0.0, 360.0, 2.0))
        a0 = min(angles, key=lambda a: total(a)[0])
        lo, hi = a0 - math.radians(2), a0 + math.radians(2)
        for _ in range(40):  # golden section
            m1 = hi - (hi - lo) / 1.618
            m2 = lo + (hi - lo) / 1.618
            if total(m1)[0] < total(m2)[0]:
                hi = m2
            else:
                lo = m1
        angle = (lo + hi) / 2
        result = (*total(angle), angle)
        if best is None or result[0] < best[0]:
            best = result
    _, centre, half, err, angle = best
    if half[0] <= 0.25 or half[1] <= 0.25:
        raise CalibrationError(
            "the marks do not fit a field that way round: check that near and far, left"
            " and right are as seen from the camera"
        )
    deg = (math.degrees(angle) + 180.0) % 360.0 - 180.0
    return (float(centre[0]), float(centre[1])), deg, (2 * half[0], 2 * half[1]), err


def orient(angle: float, size: tuple[float, float], camera: Camera) -> tuple[float, float, float]:
    """The field's angle and its length and width once its x axis runs along its longer
    side, pointing to the right as seen from ``camera`` (away from it when the length
    points straight at it): docs/decisions/0024."""
    length, width = size
    if length < width:
        angle, length, width = angle + 90.0, width, length
    right = camera.pose.r[0][:2]
    forward = camera.pose.r[2][:2]
    x = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    along = float(x @ right) / (np.linalg.norm(right) or 1.0)
    if along < -0.1 or (abs(along) <= 0.1 and float(x @ forward) < 0):
        angle += 180.0
    return (angle + 180.0) % 360.0 - 180.0, length, width


#: A field before it is measured: a small-sided pitch with 5 m goals.
DEFAULT_FIELD_SIZE = (40.0, 25.0)
DEFAULT_GOAL_WIDTH = 5.0


def new_field(dims: PitchDims | None = None) -> PitchField:
    """A field without points: of size ``dims`` (given), or to be measured."""
    from openpitch.core.pitch.measure import pitch_dims

    if dims is not None:
        return PitchField(dims=dims, size_given=True)
    return PitchField(
        dims=pitch_dims(*DEFAULT_FIELD_SIZE, {"goal_width": DEFAULT_GOAL_WIDTH}), size_given=False
    )


def place_field(field: PitchField, camera: Camera, author: str | None = None) -> PitchField:
    """``field`` placed from its points through ``camera`` (the reference pitch's
    calibration): fitted when there are enough, else without a place."""
    from openpitch.core.pitch.measure import pitch_dims

    clicked = np.array([pt.image for pt in field.points], np.float64).reshape(-1, 2)
    ground, ok = camera.to_pitch(clicked) if len(clicked) else (np.zeros((0, 2)), [])
    usable = [
        (pt.name, (float(g[0]), float(g[1])))
        for pt, g, k in zip(field.points, ground, ok, strict=True)
        if k
    ]
    base = field.model_copy(update={"centre": None, "angle": None, "fit": None})
    size = (field.dims.length, field.dims.width) if field.size_given else None
    try:
        centre, angle, fitted, err = fit_field(usable, size, field.dims.goal_width)
    except CalibrationError:
        return base
    angle, length, width = orient(angle, fitted, camera)
    dims = field.dims
    if not field.size_given:
        dims = pitch_dims(length, width, {"goal_width": field.dims.goal_width})
    errs = iter(err)
    residuals = [
        FieldResidual(name=pt.name, ground_m=float(next(errs)) if k else None)
        for pt, k in zip(field.points, ok, strict=True)
    ]
    return base.model_copy(
        update={
            "dims": dims,
            "centre": centre,
            "angle": angle,
            "fit": FieldFit(
                points=len(usable),
                measured=not field.size_given,
                rms_m=float(np.sqrt(np.mean(err**2))),
                max_m=float(err.max()),
                residuals=residuals,
            ),
            "author": author,
            "created_at": _now(),
        }
    )


def field_area(
    field: PitchField, camera: Camera, margin: float = 3.0, step: float = 0.5
) -> list[tuple[float, float]] | None:
    """A pitch area (polygon in pixels of the reference picture) from ``field``: its
    rectangle widened by ``margin`` meters, through ``camera`` (the reference pitch's
    calibration), cut to the picture. Densely sampled, so the lens's bending shows.
    None when not enough of it is in the picture."""
    from openpitch.core.pitch.model import densify

    hl, hw = field.dims.half
    hl, hw = hl + margin, hw + margin
    ring = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw], [-hl, -hw]])
    ground = field.to_reference(densify(ring, step))
    px, ok = camera.to_image(ground)
    width, height = camera.lens.width, camera.lens.height
    px = px[ok]
    if len(px) < 3:
        return None
    px[:, 0] = np.clip(px[:, 0], 0, width - 1)
    px[:, 1] = np.clip(px[:, 1], 0, height - 1)
    # Thin it out: points closer than 4 px to the last kept one go.
    kept = [px[0]]
    for p in px[1:]:
        if np.hypot(*(p - kept[-1])) >= 4.0:
            kept.append(p)
    if len(kept) < 3:
        return None
    return [(round(float(x), 1), round(float(y), 1)) for x, y in kept]
