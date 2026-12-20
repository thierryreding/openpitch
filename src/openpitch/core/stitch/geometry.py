# SPDX-License-Identifier: GPL-3.0-or-later
"""The rig geometry: how the two cameras of the rig are rotated against each other
(docs/design/panorama.md, step 3).

The cameras sit side by side on one bracket, 10 cm apart, so for anything more than a
few metres away the two pictures differ by a pure rotation: a scene point seen in the
right camera along bearing ``d_right`` (camera coordinates: x right, y down, z forward)
is seen in the left camera along ``d_left = R @ d_right``. ``R`` is estimated once per
rig setup from features in the overlap of a few simultaneous frame pairs:

1. grayscale with CLAHE (night footage), SIFT in the overlap strips only (the left
   camera's right part and the right camera's left part), Lowe's ratio test;
2. the matches of all pairs pooled, and a homography fitted with MAGSAC to find the
   inliers (a pure rotation is a homography, ``K_left R K_right^-1``);
3. ``R`` from the inliers' bearing vectors by Kabsch (SVD), refitted a few times
   without the matches above ``max(3 px, 90th percentile)``.

The focal lengths come from the camera profile (``lens_for``), not from the fit: with a
fixed focal length, the rotation is well determined even from a narrow overlap.

On a rig tilted down, most matches are on the ground a few metres below it, where the
lenses' offset matters. The ``ground`` model (docs/decisions/0037) fits it: a match is
either far (``d_left ~ R d_right``) or a point on the ground plane ``n . X = d`` in the
left camera's frame, seen from the right lens at ``t``. Only ``t / d`` shows in the
pictures, so no measurement of the rig is needed; a known height turns it into metres.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

GEOMETRY_VERSION = 2

GeometryModel = Literal["rotation", "ground"]


class GeometryError(ValueError):
    """The rotation between the cameras could not be found (too few matches)."""


class LensError(ValueError):
    """There is no lens profile for a camera's recording mode."""


class Lens(BaseModel):
    """A rectilinear (distortion-free) pinhole camera in source pixels."""

    model_config = ConfigDict(frozen=True)

    width: int
    height: int
    #: Focal length (px), the same horizontally and vertically.
    focal: float
    cx: float
    cy: float

    @property
    def matrix(self) -> np.ndarray:
        return np.array([[self.focal, 0, self.cx], [0, self.focal, self.cy], [0, 0, 1.0]])

    @property
    def hfov(self) -> float:
        """Horizontal field of view (degrees)."""
        return math.degrees(2 * math.atan(self.width / 2 / self.focal))

    def bearings(self, points: np.ndarray) -> np.ndarray:
        """Unit bearing vectors ``(N, 3)`` of pixel positions ``(N, 2)``."""
        p = np.asarray(points, np.float64)
        d = np.column_stack(
            [(p[:, 0] - self.cx) / self.focal, (p[:, 1] - self.cy) / self.focal, np.ones(len(p))]
        )
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def project(self, d: np.ndarray) -> np.ndarray:
        """Pixel positions ``(N, 2)`` of bearings ``(N, 3)`` (in front of the camera)."""
        d = np.asarray(d, np.float64)
        return np.column_stack(
            [self.cx + self.focal * d[:, 0] / d[:, 2], self.cy + self.focal * d[:, 1] / d[:, 2]]
        )


#: DJI Osmo Action 6, Standard (Dewarp) FOV, stabilization off: focal length at 3840 px
#: wide (docs/design/camera.md, 1512-1517 px measured at 3840x2880). The 16:9 modes crop
#: the sensor vertically, so the focal length is the same at the same width.
OSMO_ACTION_6_STANDARD_FOCAL = 1515.0
OSMO_ACTION_6_WIDTH = 3840


def lens_for(
    path: str | os.PathLike[str], width: int, height: int, focal: float | None = None
) -> tuple[Lens, str | None]:
    """The lens of a recording, and a warning (or None).

    ``focal`` (px at this recording's size) overrides the profile. Without it, the
    recording's camera profile is used (``openpitch.core.camera.share.find_profile``:
    the user's own or a shipped one, docs/decisions/0022) if it is rectilinear. Without a
    profile, the recording must be a DJI Osmo Action 6 file in Standard (Dewarp) FOV
    with stabilization off, whose lens is built in; anything else raises ``LensError``
    (other FOV settings are not rectilinear, stabilization changes the crop over time).
    """
    from openpitch.core.video.dji import read_header

    if focal is None:
        from openpitch.core.camera.share import find_profile

        found = find_profile(path, width, height)
        if found is not None:
            profile_file, profile = found
            if profile.distortion_model != "none":
                raise LensError(
                    f"{Path(path).name}: its camera profile ({profile_file.name}) has lens"
                    f" distortion ({profile.distortion_model}); stitching needs a rectilinear"
                    " mode (DJI: Standard (Dewarp))"
                )
            k = profile.intrinsics
            sx, sy = width / profile.mode.width, height / profile.mode.height
            # OpenCV puts pixel centres at integers: half a pixel into continuous ones.
            return Lens(
                width=width,
                height=height,
                focal=(k.fx * sx + k.fy * sy) / 2,
                cx=(k.cx + 0.5) * sx,
                cy=(k.cy + 0.5) * sy,
            ), None
    try:
        header = read_header(path)
    except Exception:  # unreadable metadata is no metadata
        header = None
    warning = None
    if header is not None and (header.fov != "standard" or header.stabilization):
        stab = "on" if header.stabilization else "off"
        what = f"FOV {header.fov or 'unknown'}, stabilization {stab}"
        if focal is None:
            raise LensError(
                f"{Path(path).name}: no lens profile for {what}; the rig needs Standard"
                " (Dewarp) FOV with stabilization off (or give the focal length)"
            )
        warning = f"{Path(path).name}: {what} has no profile, using focal {focal:g} px"
    if focal is None:
        if header is None or not (header.model or "").replace(" ", "").endswith("Action6"):
            raise LensError(
                f"{Path(path).name}: not a recording with a lens profile (DJI Osmo Action 6,"
                " Standard FOV); give the focal length"
            )
        focal = OSMO_ACTION_6_STANDARD_FOCAL * width / OSMO_ACTION_6_WIDTH
    return Lens(width=width, height=height, focal=focal, cx=width / 2, cy=height / 2), warning


# -- rotations -----------------------------------------------------------------------------


def rotation_vector(r: np.ndarray) -> np.ndarray:
    """Axis times angle (radians) of a rotation matrix."""
    r = np.asarray(r, np.float64)
    angle = math.acos(max(-1.0, min(1.0, (np.trace(r) - 1) / 2)))
    if angle < 1e-12:
        return np.zeros(3)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    norm = np.linalg.norm(axis)
    if norm < 1e-9:  # angle near 180 degrees
        w, v = np.linalg.eigh((r + r.T) / 2)
        axis = v[:, int(np.argmax(w))]
        norm = 1.0
    return axis / norm * angle


def rotation_matrix(v: np.ndarray) -> np.ndarray:
    """Rotation matrix of a rotation vector (Rodrigues)."""
    v = np.asarray(v, np.float64)
    angle = float(np.linalg.norm(v))
    if angle < 1e-15:
        return np.eye(3)
    k = v / angle
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx


def kabsch(a: np.ndarray, b: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """The rotation ``R`` minimizing ``sum |a_i - R b_i|^2`` (rows are vectors)."""
    w = np.ones(len(a)) if weights is None else np.asarray(weights, np.float64)
    m = (a * w[:, None]).T @ b
    u, _, vt = np.linalg.svd(m)
    s = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(u @ vt))) or 1.0])
    return u @ s @ vt


# -- the model -----------------------------------------------------------------------------


class GeometrySpec(BaseModel):
    """Feature matching settings."""

    model_config = ConfigDict(frozen=True)

    #: Frame pairs used, spread over the recording.
    pairs: int = 3
    #: Width of each camera's overlap strip, as a fraction of its width.
    strip: float = 0.4
    clahe_clip: float = 3.0
    clahe_tiles: int = 16
    sift_features: int = 20000
    sift_contrast: float = 0.01
    ratio: float = 0.75
    #: MAGSAC threshold (px).
    ransac_px: float = 3.0
    #: Reweighting rounds: matches above max(min_drop_px, drop_percentile) are dropped.
    rounds: int = 3
    min_drop_px: float = 3.0
    drop_percentile: float = 90.0
    #: Fewer inliers than this: no geometry (``GeometryError``).
    min_inliers: int = 50
    #: ``rotation``: the lenses at one point; ``ground``: with their offset and the ground
    #: below the rig (docs/decisions/0037).
    model: GeometryModel = "rotation"
    #: The ground model needs this many matches that only it explains (else: rotation).
    min_ground: int = 20
    #: The left lens's height above the ground (m), to give the offset in metres.
    height: float | None = None


class StitchGeometry(BaseModel):
    """The two cameras of the rig: lenses and the rotation between them, plus how well
    it fits. Computed once per rig setup and reused (``save``/``load``)."""

    kind: Literal["stitch_geometry"] = "stitch_geometry"
    version: int = GEOMETRY_VERSION
    left: Lens
    right: Lens
    #: ``d_left = rotation @ d_right`` for the bearings of one scene point (camera
    #: coordinates x right, y down, z forward).
    rotation: list[list[float]]
    #: The same as a rotation vector, degrees (axis times angle), and its angle.
    rotation_vector_deg: list[float]
    angle_deg: float
    #: Matches pooled over all pairs, the inliers of the final fit, and their
    #: reprojection errors in the left camera (px).
    matches: int
    inliers: int
    median_px: float
    p95_px: float
    #: The model fitted (docs/decisions/0037). Files from before it are ``rotation``.
    model: GeometryModel = "rotation"
    #: The right lens's position in the left camera's frame, divided by the left lens's
    #: height above the ground (zero for ``rotation``).
    offset_per_height: list[float] = [0.0, 0.0, 0.0]
    #: The ground's normal in the left camera's frame, pointing down (``ground`` only).
    ground_normal: list[float] | None = None
    #: The height given (m) and the offset in metres from it.
    height_m: float | None = None
    offset_m: list[float] | None = None
    #: Inliers explained as far (rotation only) and as on the ground, and their median
    #: errors (px; ``ground`` only).
    far_inliers: int | None = None
    ground_inliers: int | None = None
    far_median_px: float | None = None
    ground_median_px: float | None = None
    #: Why the ground model was asked for but the rotation used.
    fallback: str | None = None
    #: The frame pairs it was estimated from: (left frame, right frame).
    frames: list[tuple[int, int]] = []
    #: Seconds of the left camera of those frames.
    times: list[float] = []
    left_file: str | None = None
    right_file: str | None = None

    @property
    def r(self) -> np.ndarray:
        return np.asarray(self.rotation, np.float64)

    @property
    def offset_cm(self) -> float | None:
        """The lenses' distance (cm), when a height was given."""
        if self.offset_m is None:
            return None
        return float(np.linalg.norm(self.offset_m)) * 100

    def save(self, path: str | os.PathLike[str]) -> None:
        Path(path).write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> StitchGeometry:
        """A geometry file, or the ``geometry`` of a stitch file (``<output>.stitch.json``)."""
        import json

        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("kind") == "stitch":
            data = data["geometry"]
        return cls.model_validate(data)


# -- estimation ----------------------------------------------------------------------------


def _features(image: np.ndarray, side: Literal["left", "right"], spec: GeometrySpec):
    """SIFT keypoints (positions) and descriptors in a camera's overlap strip: the right
    part of the left camera, the left part of the right camera."""
    import cv2

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=spec.clahe_clip, tileGridSize=(spec.clahe_tiles,) * 2)
    gray = clahe.apply(gray)
    h, w = gray.shape
    mask = np.zeros((h, w), np.uint8)
    strip = int(round(w * spec.strip))
    if side == "left":
        mask[:, w - strip :] = 255
    else:
        mask[:, :strip] = 255
    sift = cv2.SIFT_create(nfeatures=spec.sift_features, contrastThreshold=spec.sift_contrast)
    keypoints, descriptors = sift.detectAndCompute(gray, mask)
    # OpenCV puts pixel centres at integers; lenses are continuous (centres at i + 0.5).
    points = np.array([k.pt for k in keypoints], np.float64).reshape(-1, 2) + 0.5
    return points, descriptors


def match_pair(
    left: np.ndarray, right: np.ndarray, spec: GeometrySpec | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Matched pixel positions ``(N, 2)`` in the left and the right image (RGB or gray)."""
    import cv2

    spec = spec or GeometrySpec()
    pl, dl = _features(left, "left", spec)
    pr, dr = _features(right, "right", spec)
    if dl is None or dr is None or len(pl) < 2 or len(pr) < 2:
        return np.zeros((0, 2)), np.zeros((0, 2))
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dl, dr, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < spec.ratio * m[1].distance]
    a = np.array([pl[m.queryIdx] for m in good]).reshape(-1, 2)
    b = np.array([pr[m.trainIdx] for m in good]).reshape(-1, 2)
    return a, b


def fit_rotation(
    left_points: np.ndarray,
    right_points: np.ndarray,
    left: Lens,
    right: Lens,
    spec: GeometrySpec | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``R`` (``d_left = R d_right``) from matched pixels, the inlier mask and the
    inliers' reprojection errors in the left image (px). Raises ``GeometryError``."""
    import cv2

    spec = spec or GeometrySpec()
    n = len(left_points)
    if n < max(8, spec.min_inliers):
        raise GeometryError(
            f"only {n} feature matches in the overlap (need {spec.min_inliers}):"
            " are the two cameras of one rig, given left first, and do their pictures overlap?"
        )
    _, mask = cv2.findHomography(
        right_points.astype(np.float32),
        left_points.astype(np.float32),
        cv2.USAC_MAGSAC,
        spec.ransac_px,
    )
    keep = mask.reshape(-1).astype(bool) if mask is not None else np.zeros(n, bool)
    if keep.sum() < spec.min_inliers:
        raise GeometryError(
            f"only {int(keep.sum())} of {n} matches agree on one geometry"
            f" (need {spec.min_inliers}): are the two cameras of one rig, given left first?"
        )
    bl = left.bearings(left_points)
    br = right.bearings(right_points)
    r = kabsch(bl[keep], br[keep])
    for _ in range(spec.rounds):
        err = _errors(r, left_points, br, left)
        limit = max(spec.min_drop_px, float(np.percentile(err[keep], spec.drop_percentile)))
        keep = keep & (err <= limit)
        if keep.sum() < spec.min_inliers:
            break
        r = kabsch(bl[keep], br[keep])
    err = _errors(r, left_points, br, left)
    if keep.sum() < spec.min_inliers:
        raise GeometryError(
            f"only {int(keep.sum())} matches left after refining (need {spec.min_inliers})"
        )
    return r, keep, err[keep]


def _errors(r: np.ndarray, left_points: np.ndarray, br: np.ndarray, left: Lens) -> np.ndarray:
    d = br @ r.T
    with np.errstate(divide="ignore", invalid="ignore"):
        p = left.project(d)
    err = np.linalg.norm(p - left_points, axis=1)
    return np.where(d[:, 2] > 0, err, np.inf)


def estimate_geometry(
    pairs: list[tuple[np.ndarray, np.ndarray]],
    left: Lens,
    right: Lens,
    spec: GeometrySpec | None = None,
) -> StitchGeometry:
    """The rotation between the cameras from simultaneous frame pairs ``(left, right)``
    (RGB arrays at the lenses' sizes). Raises ``GeometryError`` with too few inliers."""
    spec = spec or GeometrySpec()
    a, b = [], []
    for image_l, image_r in pairs:
        if image_l.shape[:2] != (left.height, left.width) or image_r.shape[:2] != (
            right.height,
            right.width,
        ):
            raise ValueError("frame sizes do not match the lenses")
        pa, pb = match_pair(image_l, image_r, spec)
        a.append(pa)
        b.append(pb)
    pl = np.concatenate(a) if a else np.zeros((0, 2))
    pr = np.concatenate(b) if b else np.zeros((0, 2))
    r, keep, err = fit_rotation(pl, pr, left, right, spec)
    if spec.model == "ground":
        try:
            ground = fit_ground(pl, pr, left, right, spec, r, keep)
        except GeometryError as e:
            return _rotation_geometry(left, right, r, keep, err, len(pl)).model_copy(
                update={"fallback": str(e)}
            )
        return ground.model_copy(update={"matches": len(pl)})
    return _rotation_geometry(left, right, r, keep, err, len(pl))


def _rotation_geometry(left, right, r, keep, err, matches) -> StitchGeometry:
    v = rotation_vector(r)
    return StitchGeometry(
        left=left,
        right=right,
        rotation=r.tolist(),
        rotation_vector_deg=np.degrees(v).tolist(),
        angle_deg=math.degrees(float(np.linalg.norm(v))),
        matches=matches,
        inliers=int(keep.sum()),
        median_px=float(np.median(err)),
        p95_px=float(np.percentile(err, 95)),
    )


# -- the ground model (docs/decisions/0037) --------------------------------------------------


def _ground_pixels(r, u, n, br, left: Lens) -> tuple[np.ndarray, np.ndarray]:
    """Where the left camera sees the ground point that the right one sees along ``br``:
    the right lens at ``u`` (left frame, units of the height), the ground ``n . X = 1``.
    Pixels and which of them are valid (the ray reaches the ground in front of both)."""
    m = br @ r.T
    nm = m @ n
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (1.0 - float(n @ u)) / nm
        x = u + s[:, None] * m
        p = left.project(x)
    valid = (nm > 1e-6) & (s > 0) & (x[:, 2] > 1e-6)
    return p, valid


def _far_pixels(r, br, left: Lens) -> tuple[np.ndarray, np.ndarray]:
    d = br @ r.T
    with np.errstate(divide="ignore", invalid="ignore"):
        p = left.project(d)
    return p, d[:, 2] > 1e-6


def _tangent(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


class _GroundFit:
    """One robust fit of ``R``, ``u = t / d`` and ``n`` from a start, by rounds of
    assigning each match to the model that explains it better, dropping the worst and
    refitting (Levenberg-Marquardt)."""

    def __init__(self, pl, br, left: Lens, spec: GeometrySpec, r0, u0, n0, keep0):
        from openpitch.core.optimize import levenberg_marquardt

        self.r, self.u, self.n = r0, np.asarray(u0, float), n0 / np.linalg.norm(n0)
        keep = keep0.copy()
        for round_ in range(spec.rounds + 4):
            e_far, e_ground = self.errors(pl, br, left)
            if round_ == 0:
                # First every inlier of the rotation on the ground (most are, on a rig
                # looking down), to get near the answer before sorting them.
                ground = np.isfinite(e_ground)
            else:
                ground = e_ground < e_far
                best = np.minimum(e_far, e_ground)
                if keep.sum() < 8:
                    break
                limit = max(
                    spec.min_drop_px, float(np.percentile(best[keep], spec.drop_percentile))
                )
                keep = best <= limit
            if keep.sum() < 8:
                break
            r_base, n_base = self.r, self.n
            e1, e2 = _tangent(n_base)
            sel_far, sel_ground = keep & ~ground, keep & ground

            def unpack(x, r_base=r_base, n_base=n_base, e1=e1, e2=e2):
                n = n_base + x[6] * e1 + x[7] * e2
                return rotation_matrix(x[:3]) @ r_base, x[3:6], n / np.linalg.norm(n)

            def residuals(x, sel_far=sel_far, sel_ground=sel_ground):
                r, u, n = unpack(x)
                pf, _ = _far_pixels(r, br[sel_far], left)
                pg, ok = _ground_pixels(r, u, n, br[sel_ground], left)
                rg = np.where(ok[:, None], pg - pl[sel_ground], 100.0)
                return np.concatenate(
                    [(pf - pl[sel_far]).ravel(), np.nan_to_num(rg, nan=100.0).ravel()]
                )

            x, self.cost = levenberg_marquardt(
                residuals, np.concatenate([np.zeros(3), self.u, np.zeros(2)])
            )
            self.r, self.u, self.n = unpack(x)
        self.e_far, self.e_ground = self.errors(pl, br, left)
        best = np.minimum(self.e_far, self.e_ground)
        self.limit = max(spec.min_drop_px, float(np.percentile(best[keep], spec.drop_percentile)))
        self.keep = best <= self.limit
        self.ground = self.keep & (self.e_ground < self.e_far)
        self.score = float(np.mean(np.minimum(best, self.limit) ** 2))

    def errors(self, pl, br, left: Lens) -> tuple[np.ndarray, np.ndarray]:
        pf, okf = _far_pixels(self.r, br, left)
        pg, okg = _ground_pixels(self.r, self.u, self.n, br, left)
        with np.errstate(invalid="ignore"):
            e_far = np.where(okf, np.linalg.norm(pf - pl, axis=1), np.inf)
            e_ground = np.where(okg, np.linalg.norm(pg - pl, axis=1), np.inf)
        return np.nan_to_num(e_far, nan=np.inf), np.nan_to_num(e_ground, nan=np.inf)


def fit_ground(
    left_points: np.ndarray,
    right_points: np.ndarray,
    left: Lens,
    right: Lens,
    spec: GeometrySpec,
    r0: np.ndarray,
    keep0: np.ndarray,
) -> StitchGeometry:
    """The ground model from matched pixels, starting from the rotation fit ``r0`` and
    its inliers ``keep0``. Raises ``GeometryError`` when the ground does not show (too
    few matches that only it explains): then the rotation alone is the geometry."""
    pl = np.asarray(left_points, np.float64)
    br = right.bearings(right_points)
    # Starts: the rig level, each camera looking down by some angle (the ground's normal
    # in the camera is then (0, cos, sin)); the right lens beside the left one.
    best: _GroundFit | None = None
    for tilt in (0, 15, 30, 45, 60):
        t = math.radians(tilt)
        fit = _GroundFit(
            pl, br, left, spec, r0, [0.03, 0, 0], np.array([0, math.cos(t), math.sin(t)]), keep0
        )
        if best is None or fit.score < best.score:
            best = fit
    assert best is not None
    only_ground = best.ground & (best.e_far > best.limit)
    if only_ground.sum() < spec.min_ground:
        raise GeometryError(
            f"the ground below the rig does not show ({int(only_ground.sum())} matches need the"
            f" lenses' offset, {spec.min_ground} wanted): the rotation alone is used"
        )
    keep, ground = best.keep, best.ground
    far = keep & ~ground
    err = np.where(ground, best.e_ground, best.e_far)[keep]
    r, u, n = best.r, best.u, best.n
    v = rotation_vector(r)
    return StitchGeometry(
        left=left,
        right=right,
        rotation=r.tolist(),
        rotation_vector_deg=np.degrees(v).tolist(),
        angle_deg=math.degrees(float(np.linalg.norm(v))),
        matches=len(pl),
        inliers=int(keep.sum()),
        median_px=float(np.median(err)),
        p95_px=float(np.percentile(err, 95)),
        model="ground",
        offset_per_height=u.tolist(),
        ground_normal=n.tolist(),
        height_m=spec.height,
        offset_m=None if spec.height is None else (u * spec.height).tolist(),
        far_inliers=int(far.sum()),
        ground_inliers=int(ground.sum()),
        far_median_px=float(np.median(best.e_far[far])) if far.any() else None,
        ground_median_px=float(np.median(best.e_ground[ground])) if ground.any() else None,
    )
