# SPDX-License-Identifier: GPL-3.0-or-later
"""Pitch calibration: the camera's pose on the pitch, fitted to clicked landmarks
(docs/decisions/0019, docs/design/calibration.md).

A clicked pixel is a ray in the camera's frame (``openpitch.core.pitch.lens``). The pose
is the camera's position ``C`` (meters, z up: its height above the ground) and the
rotation ``R`` from pitch to camera directions: a pitch point ``X`` is seen along
``R (X - C)``. The fit minimizes, over all points, the squared difference between the
clicked ray turned into the pitch frame, ``R^T d``, and the unit direction from ``C`` to
the landmark: an angular error, which is what clicking errs by, and stays bounded for
points near the horizon where errors in meters do not.

It needs no starting guess: for a candidate position the best rotation is a Kabsch fit
of the rays to the directions, in closed form, so a coarse grid of positions around the
points (and, for an unknown lens, of fields of view) is scored at once, and the best
few are refined by Levenberg-Marquardt. NumPy only.

Residuals are reported per point in meters, where the clicked ray meets the ground,
and in pixels, where the landmark projects.
"""

from __future__ import annotations

import datetime as _dt
import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from openpitch.core.pitch.lens import CylinderLens, FisheyeLens, Lens, PinholeLens
from openpitch.core.pitch.model import LANDMARK_NAMES, PitchDims, landmarks

#: Fewest points a fit takes: 4 points give 8 equations for the 6 unknowns of a pose.
MIN_POINTS = 4
#: Points must span at least this much (meters) in their narrower direction.
MIN_SPREAD = 1.0
#: Rays meeting the ground further than this (meters) count as missing it.
MAX_RANGE = 2000.0


class CalibrationError(ValueError):
    """The points cannot give a calibration (too few, on one line, unknown names)."""


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


class CalibrationPoint(BaseModel):
    """A clicked point: a landmark (by name) or a position in meters, and its pixel in
    the reference picture (the motion file's first reference; the video's first frame
    without one)."""

    model_config = ConfigDict(frozen=True)

    #: A landmark of the pitch model (``openpitch.core.pitch.model.LANDMARK_NAMES``);
    #: None: a position given in meters (``pitch``).
    name: str | None = None
    #: Meters; only for points without a name (named ones follow the pitch model).
    pitch: tuple[float, float] | None = None
    image: tuple[float, float]
    #: The frame it was clicked on (informational; ``image`` is in the reference).
    pts: int | None = None

    @model_validator(mode="after")
    def _either(self) -> CalibrationPoint:
        if (self.name is None) == (self.pitch is None):
            raise ValueError("a calibration point has a landmark name or a pitch position")
        if self.name is not None and self.name not in LANDMARK_NAMES:
            raise ValueError(f"unknown landmark {self.name!r}")
        return self

    @property
    def key(self) -> str:
        """The landmark name, or the position as text (``12.0,-3.5``)."""
        if self.name is not None:
            return self.name
        assert self.pitch is not None
        return f"{self.pitch[0]:g},{self.pitch[1]:g}"

    def position(self, dims: PitchDims) -> tuple[float, float]:
        if self.pitch is not None:
            return self.pitch
        return landmarks(dims)[self.name]  # type: ignore[index]


class CameraPose(BaseModel):
    """Where the camera is (meters) and how it is turned (rotation vector, radians, of
    the rotation from pitch to camera directions)."""

    model_config = ConfigDict(frozen=True)

    position: tuple[float, float, float]
    rotation: tuple[float, float, float]

    @property
    def r(self) -> np.ndarray:
        return rotation_matrix(np.asarray(self.rotation))

    @property
    def c(self) -> np.ndarray:
        return np.asarray(self.position, np.float64)

    def angles(self) -> tuple[float, float, float]:
        """Yaw, pitch and roll (degrees) of the camera's forward axis: yaw from looking
        straight across the pitch (+y) towards the right end (+x), pitch up positive,
        roll positive when the picture's right side dips."""
        r = self.r
        forward, right = r[2], r[0]  # rows of R are the camera axes in pitch coordinates
        yaw = math.degrees(math.atan2(forward[0], forward[1]))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, forward[2]))))
        roll = math.degrees(math.asin(max(-1.0, min(1.0, -right[2]))))
        return yaw, pitch, roll


class PointResidual(BaseModel):
    model_config = ConfigDict(frozen=True)

    key: str
    #: Where the clicked ray meets the ground, to the landmark (meters); None: it misses
    #: the ground (at or above the horizon).
    ground_m: float | None = None
    #: Where the landmark projects, to the click (pixels); None: not in the picture.
    image_px: float | None = None


class FitResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    points: int
    #: RMS and largest error over the points, meters on the ground and pixels.
    rms_m: float | None = None
    max_m: float | None = None
    rms_px: float | None = None
    #: RMS angle between the clicked rays and the landmarks (degrees).
    rms_deg: float
    residuals: list[PointResidual]
    #: Equations beyond the unknowns (2 per point, 6 for a pose, 1 for a fitted focal
    #: length): 0 fits any points exactly and checks nothing.
    redundancy: int


class PitchCalibration(BaseModel):
    """A view's calibration: the clicked points, the lens they are seen through, and the
    fitted pose (None until there are enough points)."""

    model_config = ConfigDict(frozen=True)

    points: list[CalibrationPoint] = []
    lens: Lens
    pose: CameraPose | None = None
    fit: FitResult | None = None
    author: str | None = None
    created_at: str = Field(default_factory=_now)

    @property
    def ready(self) -> bool:
        return self.pose is not None

    def camera(self) -> Camera:
        if self.pose is None:
            raise CalibrationError("not calibrated yet: fewer than 4 points")
        return Camera(self.lens, self.pose)


# -- rotations ---------------------------------------------------------------------------


def rotation_matrix(v: np.ndarray) -> np.ndarray:
    """Rotation matrix of a rotation vector (Rodrigues)."""
    v = np.asarray(v, np.float64)
    angle = float(np.linalg.norm(v))
    if angle < 1e-15:
        return np.eye(3)
    k = v / angle
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx


def rotation_vector(r: np.ndarray) -> np.ndarray:
    """Axis times angle (radians) of a rotation matrix."""
    r = np.asarray(r, np.float64)
    angle = math.acos(max(-1.0, min(1.0, (np.trace(r) - 1) / 2)))
    if angle < 1e-12:
        return np.zeros(3)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    norm = np.linalg.norm(axis)
    if norm < 1e-9:  # about 180 degrees
        w, vecs = np.linalg.eigh((r + r.T) / 2)
        axis = vecs[:, int(np.argmax(w))]
        norm = 1.0
    return axis / norm * angle


def _kabsch_batch(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per batch: the rotation ``M`` minimizing ``sum |a_i - M b_i|^2`` and that sum.
    ``a`` (K, N, 3), ``b`` (N, 3) or (K, N, 3)."""
    if b.ndim == 2:
        b = np.broadcast_to(b, a.shape)
    m = np.einsum("kni,knj->kij", a, b)
    u, _, vt = np.linalg.svd(m)
    det = np.sign(np.linalg.det(u @ vt))
    det = np.where(det == 0, 1.0, det)
    s = np.ones((len(a), 3))
    s[:, 2] = det
    rot = (u * s[:, None, :]) @ vt
    pred = np.einsum("kij,knj->kni", rot, b)
    cost = ((a - pred) ** 2).sum(axis=(1, 2))
    return rot, cost


# -- the camera --------------------------------------------------------------------------


class Camera:
    """A lens and a pose: pixels to the pitch and back."""

    def __init__(self, lens: PinholeLens | FisheyeLens | CylinderLens, pose: CameraPose) -> None:
        self.lens = lens
        self.pose = pose
        self.r = pose.r
        self.c = pose.c

    def to_pitch(self, pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Ground points ``(N, 2)`` (meters) of pixels ``(N, 2)``, and which rays meet
        the ground (others are NaN)."""
        d = self.lens.rays(pixels) @ self.r  # R^T d, as rows
        return ground(self.c, d)

    def to_image(self, xy: np.ndarray, z: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Pixels ``(N, 2)`` of pitch points ``(N, 2)`` at height ``z``, and which are in
        front of the camera (others are NaN)."""
        p = np.asarray(xy, np.float64).reshape(-1, 2)
        world = np.column_stack([p, np.full(len(p), z)])
        return self.lens.project((world - self.c) @ self.r.T)


def ground(c: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where rays from ``c`` along ``d`` (N, 3) meet the ground z = 0."""
    dz = d[:, 2]
    hits = dz < -1e-9
    t = np.where(hits, -c[2] / np.where(hits, dz, -1.0), np.nan)
    xy = c[:2] + t[:, None] * d[:, :2]
    hits &= t < MAX_RANGE
    xy[~hits] = np.nan
    return xy, hits


# -- fitting -----------------------------------------------------------------------------


def _check_points(world: np.ndarray, minimum: int) -> None:
    if len(world) < minimum:
        raise CalibrationError(f"{len(world)} points: a calibration needs at least {minimum}")
    centred = world - world.mean(axis=0)
    spread = np.linalg.svd(centred, compute_uv=False)
    narrow = spread[1] / math.sqrt(len(world)) if len(spread) > 1 else 0.0
    if narrow < MIN_SPREAD / 2:
        raise CalibrationError("the points lie on one line: add points off it")


def _search(
    world: np.ndarray, rays_for, starts: list[tuple], top: int = 6
) -> list[tuple[float, np.ndarray, tuple]]:
    """The best grid candidates ``(cost, params, focal)``: positions around the points,
    the rotation of each by Kabsch."""
    lo, hi = world.min(axis=0), world.max(axis=0)
    span = max(float(np.max(hi - lo)), 10.0)
    pad = max(40.0, 1.5 * span)
    xs = np.linspace(lo[0] - pad, hi[0] + pad, 25)
    ys = np.linspace(lo[1] - pad, hi[1] + pad, 25)
    zs = np.array([1.5, 3.0, 5.0, 8.0, 12.0, 18.0, 27.0, 40.0])
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    p3 = np.column_stack([world, np.zeros(len(world))])
    a = p3[None, :, :] - grid[:, None, :]
    a /= np.linalg.norm(a, axis=2, keepdims=True)
    found = []
    for extra in starts:
        b, scale = rays_for(extra)
        rot, cost = _kabsch_batch(a, b)  # rot: R^T (camera -> pitch)
        cost = cost * scale**2
        for i in np.argsort(cost)[:top]:
            params = np.concatenate([rotation_vector(rot[i].T), grid[i]])
            found.append((float(cost[i]), params, extra))
    found.sort(key=lambda f: f[0])
    return found[:top]


def _residuals(params: np.ndarray, world3: np.ndarray, rays_for, n_extra: int) -> np.ndarray:
    """Angular residuals times the lens's pixels per radian: about pixels, and not
    smaller for a camera that is far away with a long lens (with the focal length
    fitted, plain angles would pull the camera off to infinity). ``rays_for(extra)``
    gives the clicked rays and the pixels per radian for the lens parameters
    ``params[6:]``."""
    r = rotation_matrix(params[:3])
    c = params[3:6]
    rays, scale = rays_for(tuple(params[6 : 6 + n_extra]))
    d = rays @ r
    to = world3 - c
    to /= np.linalg.norm(to, axis=1, keepdims=True)
    return ((d - to) * scale).ravel()


def _levenberg_marquardt(f, x0: np.ndarray, iterations: int = 100) -> tuple[np.ndarray, float]:
    x = x0.astype(np.float64).copy()
    r = f(x)
    cost = float(r @ r)
    lam = 1e-3
    for _ in range(iterations):
        jac = np.empty((len(r), len(x)))
        for j in range(len(x)):
            step = 1e-6 * max(1.0, abs(x[j]))
            e = np.zeros_like(x)
            e[j] = step
            jac[:, j] = (f(x + e) - f(x - e)) / (2 * step)
        g = jac.T @ r
        a = jac.T @ jac
        improved = done = False
        delta = np.zeros_like(x)
        while lam < 1e10:
            try:
                delta = np.linalg.solve(a + lam * np.diag(np.diag(a) + 1e-12), -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            trial = f(x + delta)
            trial_cost = float(trial @ trial)
            if trial_cost < cost:
                x, r = x + delta, trial
                done = cost - trial_cost < 1e-14 * max(cost, 1e-30)
                cost = trial_cost
                lam = max(lam / 10, 1e-12)
                improved = True
                break
            lam *= 10
        if not improved or done or float(np.max(np.abs(delta))) < 1e-12:
            break
    return x, cost


def _fits_lens(lens) -> bool:
    return isinstance(lens, PinholeLens | FisheyeLens) and lens.source == "fitted"


def fit_camera(
    points: list[CalibrationPoint],
    lens: PinholeLens | FisheyeLens | CylinderLens,
    dims: PitchDims,
    *,
    fit_focal: bool | None = None,
) -> tuple[PinholeLens | FisheyeLens | CylinderLens, CameraPose, FitResult]:
    """The pose (and, for an unknown lens, its focal length, and for an unknown fisheye
    its distortion) that fits ``points`` best.

    ``fit_focal`` defaults to whether the lens is ``source: "fitted"``. Raises
    ``CalibrationError`` with too few points, or points on one line.
    """
    if fit_focal is None:
        fit_focal = _fits_lens(lens)
    if fit_focal and not isinstance(lens, PinholeLens | FisheyeLens):
        raise CalibrationError("only a pinhole or fisheye lens can have its focal length fitted")
    world = np.array([p.position(dims) for p in points], np.float64).reshape(-1, 2)
    fisheye = fit_focal and isinstance(lens, FisheyeLens)
    # A fisheye's distortion: k1 from 5 points, k2 too from 8 (fewer would follow the
    # clicking errors).
    n_extra = 0 if not fit_focal else 1 if not fisheye else (3 if len(world) >= 8 else 2)
    minimum = MIN_POINTS + (1 if fit_focal else 0)
    _check_points(world, minimum)
    pixels = np.array([p.image for p in points], np.float64)
    world3 = np.column_stack([world, np.zeros(len(world))])

    def lens_at(extra: tuple):
        if not extra:
            return lens
        focal = math.exp(extra[0])
        if isinstance(lens, FisheyeLens):
            k1 = extra[1] if len(extra) > 1 else 0.0
            k2 = extra[2] if len(extra) > 2 else 0.0
            return lens.with_params(focal, k1, k2)
        assert isinstance(lens, PinholeLens)
        return lens.with_focal(focal)

    cache: dict = {}

    def rays_for(extra: tuple) -> tuple[np.ndarray, float]:
        key = tuple(round(float(v), 12) for v in extra)
        if key not in cache:
            if len(cache) > 64:
                cache.clear()
            at = lens_at(extra)
            cache[key] = (at.rays(pixels), _pixels_per_radian(at))
        return cache[key]

    if fit_focal:
        assert isinstance(lens, PinholeLens | FisheyeLens)
        if fisheye:
            starts = [
                (math.log(lens.width / 2 / math.radians(fov / 2)), 0.0, 0.0)[:n_extra]
                for fov in (60, 90, 120, 150, 180)
            ]
        else:
            starts = [
                (math.log(lens.width / 2 / math.tan(math.radians(fov) / 2)),)
                for fov in (40, 60, 80, 100, 120, 140)
            ]
    else:
        starts = [()]
    best = None
    for _, params, extra in _search(world, rays_for, starts):
        x0 = np.concatenate([params, np.array(extra, np.float64)])
        x, cost = _levenberg_marquardt(lambda p: _residuals(p, world3, rays_for, n_extra), x0)
        if x[5] <= 0:  # under the ground: the mirror image of a real pose
            continue
        if best is None or cost < best[1]:
            best = (x, cost)
    if best is None:
        raise CalibrationError("no camera pose above the ground fits these points")
    x, _ = best
    fitted = lens_at(tuple(x[6 : 6 + n_extra]))
    pose = CameraPose(
        position=tuple(round(float(v), 4) for v in x[3:6]),  # type: ignore[arg-type]
        rotation=tuple(float(v) for v in x[:3]),  # type: ignore[arg-type]
    )
    result = evaluate(points, fitted, pose, dims, unknowns=6 + n_extra)
    return fitted, pose, result


def _pixels_per_radian(lens) -> float:
    return lens.focal if isinstance(lens, FisheyeLens | CylinderLens) else lens.fx


def evaluate(
    points: list[CalibrationPoint],
    lens: PinholeLens | FisheyeLens | CylinderLens,
    pose: CameraPose,
    dims: PitchDims,
    unknowns: int = 6,
) -> FitResult:
    """How well ``pose`` fits ``points``: per point in meters and pixels."""
    camera = Camera(lens, pose)
    world = np.array([p.position(dims) for p in points], np.float64).reshape(-1, 2)
    pixels = np.array([p.image for p in points], np.float64).reshape(-1, 2)
    on_ground, hits = camera.to_pitch(pixels)
    projected, seen = camera.to_image(world)
    ground_err = np.linalg.norm(on_ground - world, axis=1)
    px_err = np.linalg.norm(projected - pixels, axis=1)
    d = lens.rays(pixels) @ camera.r
    to = np.column_stack([world, np.zeros(len(world))]) - camera.c
    to /= np.linalg.norm(to, axis=1, keepdims=True)
    angles = np.degrees(np.arccos(np.clip((d * to).sum(axis=1), -1, 1)))
    residuals = [
        PointResidual(
            key=p.key,
            ground_m=round(float(g), 3) if h else None,
            image_px=round(float(e), 2) if s else None,
        )
        for p, g, h, e, s in zip(points, ground_err, hits, px_err, seen, strict=True)
    ]

    def rms(v: np.ndarray, ok: np.ndarray) -> float | None:
        return round(float(np.sqrt(np.mean(v[ok] ** 2))), 3) if ok.any() else None

    return FitResult(
        points=len(points),
        rms_m=rms(ground_err, hits),
        max_m=round(float(ground_err[hits].max()), 3) if hits.any() else None,
        rms_px=rms(px_err, seen),
        rms_deg=round(float(np.sqrt(np.mean(angles**2))), 4),
        residuals=residuals,
        redundancy=2 * len(points) - unknowns,
    )


def calibrate(
    points: list[CalibrationPoint],
    lens: PinholeLens | FisheyeLens | CylinderLens,
    dims: PitchDims,
    *,
    author: str | None = None,
) -> PitchCalibration:
    """A calibration of ``points``: fitted when there are enough of them, else only the
    points and the lens (so a calibration in progress can be saved). Raises
    ``CalibrationError`` for points that cannot be fitted (on one line)."""
    fit_focal = _fits_lens(lens)
    if len(points) < MIN_POINTS + (1 if fit_focal else 0):
        return PitchCalibration(points=points, lens=lens, author=author)
    fitted, pose, result = fit_camera(points, lens, dims)
    if fit_focal:
        # Keep the lens marked as fitted, so a refit starts from scratch again.
        fitted = fitted.model_copy(update={"source": "fitted"})
    return PitchCalibration(points=points, lens=fitted, pose=pose, fit=result, author=author)


# -- the homography check ------------------------------------------------------------------


def fit_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The homography ``H`` (3, 3) mapping ``src`` (N, 2) to ``dst`` (N, 2), N >= 4, by
    the normalized DLT."""
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    if len(src) < 4:
        raise CalibrationError("a homography needs at least 4 points")

    def normalize(p):
        m = p.mean(axis=0)
        s = math.sqrt(2) / max(float(np.mean(np.linalg.norm(p - m, axis=1))), 1e-12)
        return np.array([[s, 0, -s * m[0]], [0, s, -s * m[1]], [0, 0, 1]])

    ts, td = normalize(src), normalize(dst)
    a = np.column_stack([src, np.ones(len(src))]) @ ts.T
    b = np.column_stack([dst, np.ones(len(dst))]) @ td.T
    rows = []
    for (x, y, w), (u, v, q) in zip(a, b, strict=True):
        rows.append([0, 0, 0, -q * x, -q * y, -q * w, v * x, v * y, v * w])
        rows.append([q * x, q * y, q * w, 0, 0, 0, -u * x, -u * y, -u * w])
    _, _, vt = np.linalg.svd(np.array(rows))
    h = np.linalg.inv(td) @ vt[-1].reshape(3, 3) @ ts
    return h / h[2, 2]


def homography_check(
    points: list[CalibrationPoint], lens: PinholeLens | FisheyeLens | CylinderLens, dims: PitchDims
) -> tuple[np.ndarray, float] | None:
    """A plain homography from the undistorted picture to the pitch, and its RMS error
    on the ground (meters): a check of a pinhole calibration. None for a panorama (no
    homography maps a cylinder to the ground) or with fewer than 5 points (4 fit any
    homography exactly)."""
    if not isinstance(lens, PinholeLens) or len(points) < 5:
        return None
    rays = lens.rays(np.array([p.image for p in points], np.float64))
    plane = rays[:, :2] / rays[:, 2:3]
    world = np.array([p.position(dims) for p in points], np.float64)
    h = fit_homography(plane, world)
    q = np.column_stack([plane, np.ones(len(plane))]) @ h.T
    err = np.linalg.norm(q[:, :2] / q[:, 2:3] - world, axis=1)
    return h, float(np.sqrt(np.mean(err**2)))


class CheckResult(BaseModel):
    """A saved calibration checked again (``check``)."""

    model_config = ConfigDict(frozen=True)

    #: How far the camera moves in a fresh fit of the same points (meters), and that
    #: fit; None when the points no longer fit (``error`` says why).
    refit_moved_m: float | None = None
    refit: FitResult | None = None
    error: str | None = None
    #: RMS on the ground (meters) of a plain homography; None for a panorama or with
    #: fewer than 5 points.
    homography_rms_m: float | None = None

    @property
    def out_of_date(self) -> bool:
        return self.refit_moved_m is not None and self.refit_moved_m >= 0.05


def check(calibration: PitchCalibration, dims: PitchDims) -> CheckResult:
    """Fit a saved calibration's points again (the pitch model or the fitting may have
    changed since) and run the homography check."""
    if calibration.pose is None:
        return CheckResult(error="not fitted yet")
    h = homography_check(calibration.points, calibration.lens, dims)
    rms = None if h is None else round(h[1], 3)
    try:
        _, pose, fit = fit_camera(calibration.points, calibration.lens, dims)
    except CalibrationError as e:
        return CheckResult(error=str(e), homography_rms_m=rms)
    moved = float(np.linalg.norm(pose.c - calibration.pose.c))
    return CheckResult(refit_moved_m=round(moved, 3), refit=fit, homography_rms_m=rms)


def merge_points(
    old: list[CalibrationPoint], new: list[CalibrationPoint]
) -> list[CalibrationPoint]:
    """``old`` with ``new`` added; a new point replaces an old one of the same landmark
    (or position)."""
    keys = {p.key for p in new}
    return [p for p in old if p.key not in keys] + list(new)
