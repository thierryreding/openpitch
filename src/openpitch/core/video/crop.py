# SPDX-License-Identifier: GPL-3.0-or-later
"""Choose a crop around the pitch for a recode (docs/decisions/0028).

The rectangle starts from the bounding box of the view's pitch area, is widened upwards
so a person standing at the far side keeps their head (2 m, through the calibration;
without one, a share of the area's height), gets a margin around, and is grown to the
ratio around its centre and moved inside the picture. ``fit="width"`` takes the
picture's whole width and only cuts above and below. When the area does not fit the
ratio at the picture's size, the crop is the largest rectangle of the ratio, centred on
the area, and ``CropChoice.cut`` says how much of the area is left out.

Sizes and coordinates are even, as 4:2:0 video needs.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Height of a person, for the head room above the far side (meters).
HEAD_M = 2.0
#: Without a calibration, the head room as a share of the area's height.
HEAD_SHARE = 0.2
MARGIN = 0.05
FITS = ("tight", "width")


class CropError(ValueError):
    pass


@dataclass(frozen=True)
class CropChoice:
    #: ``(x, y, w, h)`` in the video's pixels, even numbers.
    rect: tuple[int, int, int, int]
    #: Share of the pitch area outside the rectangle (0: all of it is kept).
    cut: float
    #: How the head room was found: "calibration" or "estimate".
    head_room: str


def parse_crop(text: str) -> tuple[float, float] | tuple[int, int, int, int]:
    """``16:9`` (a ratio, ``W:H``) or ``X,Y,W,H`` (a rectangle in source pixels)."""
    text = text.strip()
    ratio = re.fullmatch(r"(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)", text)
    if ratio:
        w, h = float(ratio.group(1)), float(ratio.group(2))
        if w <= 0 or h <= 0:
            raise CropError(f"not a ratio: {text!r}")
        return w, h
    rect = re.fullmatch(r"\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*", text)
    if rect:
        x, y, w, h = (int(v) for v in rect.groups())
        return x, y, w, h
    raise CropError(f"crop is a ratio (16:9) or a rectangle (X,Y,W,H), not {text!r}")


def choose_crop(
    area,
    size: tuple[int, int],
    *,
    ratio: tuple[float, float] = (16, 9),
    fit: str = "tight",
    calibration=None,
    margin: float = MARGIN,
    head_m: float = HEAD_M,
) -> CropChoice:
    """The crop of a ``size`` picture around the pitch area ``area`` (image points),
    with head room from ``calibration`` (a ``PitchCalibration``) when it is ready."""
    if fit not in FITS:
        raise CropError(f"unknown fit {fit!r}, use one of {FITS}")
    pts = np.asarray(area, dtype=float).reshape(-1, 2)
    if len(pts) < 3:
        raise CropError("the pitch area needs at least 3 points")
    width, height = size
    r = ratio[0] / ratio[1]
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)

    heads = _heads(pts, calibration, head_m)
    if heads is not None and len(heads):
        how = "calibration"
        x0, y0 = min(x0, heads[:, 0].min()), min(y0, heads[:, 1].min())
        x1 = max(x1, heads[:, 0].max())
    else:
        how = "estimate"
        y0 -= HEAD_SHARE * (y1 - y0)
    x0, x1 = max(0.0, x0), min(float(width), x1)
    y0, y1 = max(0.0, y0), min(float(height), y1)

    w, h = x1 - x0, y1 - y0
    x0, x1 = x0 - margin * w, x1 + margin * w
    y0, y1 = y0 - margin * h, y1 + margin * h
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w, h = x1 - x0, y1 - y0
    if fit == "width":
        w, h = float(width), width / r
    elif w / h < r:
        w = h * r
    else:
        h = w / r
    if w > width or h > height:
        # Too big for the picture: the largest rectangle of the ratio.
        w, h = (float(width), width / r) if width / r <= height else (height * r, float(height))
    rect = _even(cx - w / 2, cy - h / 2, w, h, r, size)
    return CropChoice(rect=rect, cut=_cut(pts, rect), head_room=how)


def _heads(pts: np.ndarray, calibration, head_m: float) -> np.ndarray | None:
    """Where the head of a person standing on the pitch area's outline is, in the
    picture (densified along its edges). None without a ready calibration."""
    if calibration is None or not getattr(calibration, "ready", False):
        return None
    from openpitch.core.pitch.lens import CylinderLens

    if isinstance(calibration.lens, CylinderLens):
        return None
    camera = calibration.camera()
    t = np.linspace(0, 1, 9, endpoint=False)[:, None]
    ends = np.roll(pts, -1, axis=0)
    dense = np.concatenate([a + t * (b - a) for a, b in zip(pts, ends, strict=True)])
    ground, ok = camera.to_pitch(dense)
    if not np.any(ok):
        return None
    image, seen = camera.to_image(ground[ok], z=head_m)
    image = np.asarray(image)[np.asarray(seen, dtype=bool)]
    return image[np.all(np.isfinite(image), axis=1)]


def _even(
    x: float, y: float, w: float, h: float, r: float, size: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Even numbers, the ratio kept, moved inside the picture."""
    width, height = size
    hi = min(_even_down(height), 2 * round(h / 2))
    wi = 2 * round(hi * r / 2)
    if wi > width:
        wi = _even_down(width)
        hi = min(hi, 2 * round(wi / r / 2))
    hi = min(hi, _even_down(height))
    xi = min(max(0, 2 * round((x + (w - wi) / 2) / 2)), _even_down(width - wi))
    yi = min(max(0, 2 * round((y + (h - hi) / 2) / 2)), _even_down(height - hi))
    return xi, yi, max(2, wi), max(2, hi)


def _even_down(v: float) -> int:
    v = int(v)
    return v - v % 2


def _cut(pts: np.ndarray, rect: tuple[int, int, int, int]) -> float:
    from openpitch.core.video.carry import clip_polygon

    x, y, w, h = rect
    full = _area(pts)
    if full <= 0:
        return 0.0
    inside = clip_polygon([(px - x, py - y) for px, py in pts], (w, h))
    return max(0.0, 1.0 - _area(np.asarray(inside)) / full) if len(inside) >= 3 else 1.0


def _area(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def crop_for_video(
    video: str | os.PathLike[str],
    ratio: tuple[float, float] = (16, 9),
    *,
    fit: str = "tight",
    view_id: str | None = None,
) -> CropChoice:
    """The crop of ``video`` around its view's pitch area (its annotations file).
    Raises ``CropError`` when it has none."""
    from openpitch.core.schema.analysis import DEFAULT_VIEW
    from openpitch.core.schema.annotations import Annotations, find_annotations
    from openpitch.core.video import load_frame_index

    video = Path(video)
    index = load_frame_index(video)
    found = find_annotations(index.content_hash, video)
    if found is None:
        raise CropError(
            f"{video.name} has no pitch area to crop around: draw it in Studio (Analysis >"
            " Draw pitch area) or take it over (openpitch area copy), or give the crop as"
            " X,Y,W,H"
        )
    view = Annotations.load(found).view(view_id or DEFAULT_VIEW)
    if view is None or view.area is None:
        raise CropError(
            f"{video.name} has no pitch area to crop around: draw it in Studio (Analysis >"
            " Draw pitch area) or take it over (openpitch area copy), or give the crop as"
            " X,Y,W,H"
        )
    from openpitch.core.video.probe import probe

    info = probe(video)
    return choose_crop(
        view.area,
        (info.width, info.height),
        ratio=ratio,
        fit=fit,
        calibration=view.calibration,
    )
