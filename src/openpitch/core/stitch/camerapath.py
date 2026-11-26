# SPDX-License-Identifier: GPL-3.0-or-later
"""Camera paths on clips of a panorama (docs/decisions/0016, docs/design/panorama.md,
"Camera paths").

A path (``openpitch.core.schema.annotations.CameraPath``) is a list of keyframes: pts,
yaw, pitch and field of view. Between them, yaw and pitch follow a monotone cubic
(Fritsch-Carlson, as in PCHIP): it passes through every keyframe, is smooth (C1), and
never overshoots, so the camera does not swing past a keyframe and back. The field of
view is interpolated the same way in ``log(tan(fov / 2))``, where a zoom by a constant
factor per second looks steady. Before the first keyframe and after the last the camera
holds still.

A path is made for one panorama layout. ``layout_id`` is a short digest of it; when a
re-stitch changes the layout, the path's angles no longer point where they did, which
``fits`` tells (the path is still played).
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math

from openpitch.core.schema.annotations import CameraKey, CameraPath
from openpitch.core.stitch.panorama import PanoramaLayout


def layout_id(layout: PanoramaLayout) -> str:
    """A short digest of a panorama layout: where its pixels look (size, focal, edges and
    the cylinder's basis), rounded so that a layout read back from JSON gives the same."""
    data = {
        "width": layout.width,
        "height": layout.height,
        "focal": round(layout.focal, 3),
        "theta0": round(layout.theta0, 6),
        "h0": round(layout.h0, 6),
        "basis": [[round(v, 6) for v in row] for row in layout.basis],
    }
    text = json.dumps(data, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def fits(path: CameraPath, layout: PanoramaLayout | None) -> bool | None:
    """Whether ``path`` was made for ``layout``; None when that cannot be told (the path
    names no layout, or the panorama's layout is unknown)."""
    if path.layout is None or layout is None:
        return None
    return path.layout == layout_id(layout)


def _fov_space(fov: float) -> float:
    return math.log(math.tan(math.radians(fov) / 2))


def _fov_back(value: float) -> float:
    return math.degrees(2 * math.atan(math.exp(value)))


def _slopes(xs: list[float], ys: list[float]) -> list[float]:
    """Fritsch-Carlson tangents: zero at local extrema and flat spots, limited so that
    each piece stays monotone."""
    n = len(xs)
    if n < 2:
        return [0.0] * n
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    if n == 2:
        return [d[0], d[0]]
    m = [0.0] * n
    for i in range(1, n - 1):
        if d[i - 1] * d[i] <= 0:
            m[i] = 0.0
        else:  # weighted harmonic mean (Fritsch-Butland), monotone by construction
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    m[0] = _end_slope(h[0], h[1], d[0], d[1])
    m[-1] = _end_slope(h[-1], h[-2], d[-1], d[-2])
    return m


def _end_slope(h0: float, h1: float, d0: float, d1: float) -> float:
    """The three-point end tangent, kept within the bounds that keep the end piece
    monotone (as in PCHIP)."""
    t = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    if t * d0 <= 0:
        return 0.0
    if d0 * d1 <= 0 and abs(t) > abs(3 * d0):
        return 3 * d0
    return t


def _hermite(xs: list[float], ys: list[float], ms: list[float], x: float) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = bisect.bisect_right(xs, x) - 1
    h = xs[i + 1] - xs[i]
    t = (x - xs[i]) / h
    t2, t3 = t * t, t * t * t
    return (
        (2 * t3 - 3 * t2 + 1) * ys[i]
        + (t3 - 2 * t2 + t) * h * ms[i]
        + (-2 * t3 + 3 * t2) * ys[i + 1]
        + (t3 - t2) * h * ms[i + 1]
    )


class PathCurve:
    """A camera path ready to be evaluated at any pts (the tangents computed once)."""

    def __init__(self, path: CameraPath) -> None:
        self.keys = list(path.keys)
        self._xs = [float(k.pts) for k in self.keys]
        self._ys = [
            [k.yaw for k in self.keys],
            [k.pitch for k in self.keys],
            [_fov_space(k.fov) for k in self.keys],
        ]
        self._ms = [_slopes(self._xs, y) for y in self._ys]

    def at(self, pts: float) -> tuple[float, float, float]:
        """(yaw, pitch, fov) in degrees at ``pts``."""
        yaw, pitch, fov = (
            _hermite(self._xs, y, m, float(pts)) for y, m in zip(self._ys, self._ms, strict=True)
        )
        return yaw, pitch, _fov_back(fov)


def evaluate(path: CameraPath, pts: float) -> tuple[float, float, float]:
    """(yaw, pitch, fov) of ``path`` at ``pts``. For many times use ``PathCurve``."""
    return PathCurve(path).at(pts)


# -- editing --------------------------------------------------------------------------


def key_near(path: CameraPath | None, pts: int, tolerance: int) -> int | None:
    """The index of the keyframe nearest ``pts`` within ``tolerance`` pts, or None."""
    if path is None:
        return None
    best = None
    for i, key in enumerate(path.keys):
        gap = abs(key.pts - pts)
        if gap <= tolerance and (best is None or gap < abs(path.keys[best].pts - pts)):
            best = i
    return best


def _edited(path: CameraPath, keys: list[CameraKey], layout: str | None) -> CameraPath:
    """``path`` with new keys, as a person edited it: an automatic path becomes
    confirmed (adjusting a suggestion reviews it, 0005)."""
    update: dict = {"keys": keys}
    if layout is not None:
        update["layout"] = layout
    if path.source == "auto":
        update["status"] = "confirmed"
    return CameraPath.model_validate(path.model_copy(update=update).model_dump())


def with_key(
    path: CameraPath | None, key: CameraKey, tolerance: int, layout: str | None = None
) -> CameraPath:
    """``path`` (or a new hand-made one) with ``key`` set: it replaces a keyframe within
    ``tolerance`` pts of it, else it is added. ``layout``: the panorama's layout id,
    recorded when given (a path set on a re-stitched panorama is made for it now)."""
    if path is None:
        return CameraPath(keys=[key], layout=layout)
    keys = list(path.keys)
    near = key_near(path, key.pts, tolerance)
    if near is not None:
        keys[near] = key.model_copy(update={"pts": keys[near].pts})
    else:
        bisect.insort(keys, key, key=lambda k: k.pts)
    return _edited(path, keys, layout)


def without_key(path: CameraPath, pts: int, tolerance: int) -> CameraPath | None:
    """``path`` without its keyframe within ``tolerance`` pts of ``pts`` (unchanged when
    there is none); None when it was the last one."""
    near = key_near(path, pts, tolerance)
    if near is None:
        return path
    keys = [k for i, k in enumerate(path.keys) if i != near]
    if not keys:
        return None
    return _edited(path, keys, None)
