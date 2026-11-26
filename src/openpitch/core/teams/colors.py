# SPDX-License-Identifier: GPL-3.0-or-later
"""Shirt colours of people in a picture (docs/decisions/0020; docs/design/pipeline.md,
"Team assignment"). NumPy only.

For a person's box: the shirt region is the upper body below the head and inside the
arms. The grass is what lies beside the person's legs (the median colour of two strips
left and right of the lower half of the box); shirt pixels close to it are dropped, so
a loose box or a thin child keeps only the shirt. What is left is summed up as a few
dominant colours in CIELAB (k-means), with their weights: a striped kit gives two.

``embed`` turns dominant colours into a fixed-length vector, a soft colour histogram
whose square root makes Euclidean distance the Hellinger distance, for clustering.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# -- colour space ----------------------------------------------------------------------------

_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
_WHITE = np.array([0.95047, 1.0, 1.08883])
_XYZ_TO_RGB = np.linalg.inv(_RGB_TO_XYZ)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (``uint8`` or floats 0..1, ``(..., 3)``) to CIELAB (D65)."""
    c = np.asarray(rgb)
    c = c.astype(np.float64) / 255.0 if c.dtype == np.uint8 else c.astype(np.float64)
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = linear @ _RGB_TO_XYZ.T / _WHITE
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack(
        [116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])],
        axis=-1,
    )


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """CIELAB to sRGB floats 0..1 (clipped)."""
    lab = np.asarray(lab, np.float64)
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], axis=-1)
    xyz = np.where(f > 6 / 29, f**3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * _WHITE
    linear = np.clip(xyz @ _XYZ_TO_RGB.T, 0, 1)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def lab_hex(lab) -> str:
    """``#rrggbb`` of a CIELAB colour."""
    r, g, b = (int(round(v * 255)) for v in lab_to_rgb(np.asarray(lab, np.float64)[:3]))
    return f"#{r:02x}{g:02x}{b:02x}"


# -- one person --------------------------------------------------------------------------------


@dataclass(frozen=True)
class ShirtSpec:
    """Where the shirt is in a person's box, and how colours are summed up."""

    #: The shirt region, as fractions of the box: from below the head to the waist,
    #: inside the arms.
    top: float = 0.17
    bottom: float = 0.5
    side: float = 0.25
    #: Shirt pixels closer than this to the grass (CIELAB delta E) are dropped.
    grass_delta: float = 14.0
    #: Dominant colours per person.
    colors: int = 3
    #: Colours lighter than this share are dropped (noise, a hand, a number).
    min_weight: float = 0.08
    #: Pixels used for the k-means at most (a large near player is subsampled).
    max_pixels: int = 600


def _clip_box(box, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (
        int(max(0, np.floor(x1))),
        int(max(0, np.floor(y1))),
        int(min(width, np.ceil(x2))),
        int(min(height, np.ceil(y2))),
    )


def grass_color(image: np.ndarray, box) -> np.ndarray | None:
    """The median CIELAB colour beside the lower half of a person's box (the grass they
    stand on), or None when the strips fall outside the picture."""
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = x2 - x1, y2 - y1
    strips = []
    for a, b in ((x1 - 0.6 * w, x1 - 0.1 * w), (x2 + 0.1 * w, x2 + 0.6 * w)):
        c = _clip_box((a, y1 + 0.55 * h, b, y2 + 0.05 * h), width, height)
        if c[2] > c[0] and c[3] > c[1]:
            strips.append(image[c[1] : c[3], c[0] : c[2]].reshape(-1, 3))
    if not strips:
        return None
    pixels = np.concatenate(strips)
    if len(pixels) < 4:
        return None
    return np.median(rgb_to_lab(pixels), axis=0)


def _kmeans(points: np.ndarray, k: int, iterations: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic k-means: starts from lightness quantiles. Returns (centres, counts)."""
    order = np.argsort(points[:, 0], kind="stable")
    k = min(k, len(points))
    centres = points[order[((np.arange(k) + 0.5) * len(points) / k).astype(int)]].copy()
    labels = np.zeros(len(points), int)
    for _ in range(iterations):
        d = ((points[:, None, :] - centres[None]) ** 2).sum(axis=2)
        labels = d.argmin(axis=1)
        moved = False
        for j in range(k):
            members = points[labels == j]
            if len(members):
                new = members.mean(axis=0)
                moved |= not np.allclose(new, centres[j])
                centres[j] = new
        if not moved:
            break
    counts = np.bincount(labels, minlength=k)
    return centres, counts


def shirt_colors(
    image: np.ndarray, box, spec: ShirtSpec | None = None, grass: np.ndarray | None = None
) -> tuple[list[tuple[float, float, float, float]], float] | None:
    """The dominant shirt colours ``[(L, a, b, weight), ...]`` (heaviest first) of the
    person in ``box`` of ``image`` (RGB ``uint8``, source pixels), and the share of the
    shirt region that is not grass. None when too little of the shirt is left.

    ``grass``: the grass colour (CIELAB) if known, else measured beside the box.
    """
    spec = spec or ShirtSpec()
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = x2 - x1, y2 - y1
    region = (x1 + spec.side * w, y1 + spec.top * h, x2 - spec.side * w, y1 + spec.bottom * h)
    c = _clip_box(region, width, height)
    if c[2] - c[0] < 2 or c[3] - c[1] < 2:
        return None
    lab = rgb_to_lab(image[c[1] : c[3], c[0] : c[2]].reshape(-1, 3))
    total = len(lab)
    if grass is None:
        grass = grass_color(image, box)
    if grass is not None:
        lab = lab[np.linalg.norm(lab - grass, axis=1) >= spec.grass_delta]
    share = len(lab) / total
    if len(lab) < 6 or share < 0.25:
        return None
    if len(lab) > spec.max_pixels:
        lab = lab[np.linspace(0, len(lab) - 1, spec.max_pixels).astype(int)]
    centres, counts = _kmeans(lab, spec.colors)
    weights = counts / counts.sum()
    keep = weights >= spec.min_weight
    centres, weights = centres[keep], weights[keep] / weights[keep].sum()
    order = np.argsort(-weights, kind="stable")
    colors = [(*(float(v) for v in centres[i]), float(weights[i])) for i in order]
    return colors, share


def occluded(boxes: np.ndarray, spec: ShirtSpec | None = None, limit: float = 0.25) -> np.ndarray:
    """``(N,)`` true where more than ``limit`` of a person's shirt region is covered by
    another person standing in front (whose box ends lower in the picture)."""
    spec = spec or ShirtSpec()
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    shirt = np.column_stack(
        [
            boxes[:, 0] + spec.side * w,
            boxes[:, 1] + spec.top * h,
            boxes[:, 2] - spec.side * w,
            boxes[:, 1] + spec.bottom * h,
        ]
    )
    out = np.zeros(len(boxes), bool)
    for i in range(len(boxes)):
        area = max(1e-9, (shirt[i, 2] - shirt[i, 0]) * (shirt[i, 3] - shirt[i, 1]))
        front = boxes[:, 3] > boxes[i, 3]
        front[i] = False
        if not front.any():
            continue
        o = boxes[front]
        iw = np.clip(np.minimum(o[:, 2], shirt[i, 2]) - np.maximum(o[:, 0], shirt[i, 0]), 0, None)
        ih = np.clip(np.minimum(o[:, 3], shirt[i, 3]) - np.maximum(o[:, 1], shirt[i, 1]), 0, None)
        out[i] = (iw * ih).sum() / area > limit
    return out


# -- vectors for clustering --------------------------------------------------------------------

_L = np.linspace(5, 95, 6)
_AB = np.linspace(-50, 50, 7)
_GRID = np.stack(np.meshgrid(_L, _AB, _AB, indexing="ij"), axis=-1).reshape(-1, 3)
#: Spread of a colour over the grid (CIELAB units: lightness, then a and b).
_SIGMA = np.array([11.0, 10.0, 10.0])
DIMENSIONS = len(_GRID)


def embed(colors) -> np.ndarray:
    """A sample's dominant colours ``[(L, a, b, weight), ...]`` as a unit vector
    (``DIMENSIONS``): the square root of a soft colour histogram."""
    c = np.asarray(colors, np.float64).reshape(-1, 4)
    d = (c[:, None, :3] - _GRID[None]) / _SIGMA
    splat = np.exp(-0.5 * (d**2).sum(axis=2))
    splat /= splat.sum(axis=1, keepdims=True)
    hist = (c[:, 3:4] * splat).sum(axis=0)
    hist /= max(hist.sum(), 1e-12)
    return np.sqrt(hist)


def embed_many(samples: list) -> np.ndarray:
    """``embed`` of many samples at once: ``(N, DIMENSIONS)`` float32."""
    if not samples:
        return np.zeros((0, DIMENSIONS), np.float32)
    k = max(len(c) for c in samples)
    c = np.zeros((len(samples), k, 4), np.float32)
    for i, colors in enumerate(samples):
        if len(colors):
            c[i, : len(colors)] = np.asarray(colors, np.float32).reshape(-1, 4)
    out = np.zeros((len(samples), DIMENSIONS), np.float32)
    grid = _GRID.astype(np.float32)
    sigma = _SIGMA.astype(np.float32)
    for start in range(0, len(samples), 4096):
        part = c[start : start + 4096]
        d = (part[:, :, None, :3] - grid[None, None]) / sigma
        splat = np.exp(-0.5 * (d**2).sum(axis=3))
        splat /= np.maximum(splat.sum(axis=2, keepdims=True), 1e-12)
        hist = (part[:, :, 3:4] * splat).sum(axis=1)
        hist /= np.maximum(hist.sum(axis=1, keepdims=True), 1e-12)
        out[start : start + 4096] = np.sqrt(hist)
    return out
