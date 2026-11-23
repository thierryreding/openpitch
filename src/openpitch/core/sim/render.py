# SPDX-License-Identifier: GPL-3.0-or-later
"""A synthetic static background for testing the camera motion estimator: grass with
texture, pitch lines, boards with lettering along the far side, fence posts and a sky,
plus blobs for people (NumPy only; grayscale)."""

from __future__ import annotations

import numpy as np


def background(width: int, height: int, seed: int = 0) -> np.ndarray:
    """A grayscale picture (height, width) uint8 of a pitch seen from the side."""
    rng = np.random.default_rng(seed)
    y = np.arange(height)[:, None]
    horizon = int(0.3 * height)
    img = np.empty((height, width), np.float64)
    img[:] = 60 + 40 * (y / height)  # grass, lighter towards the camera
    img[:horizon] = 30 + 40 * (y[:horizon] / horizon)  # sky
    # Grass texture: noise smoothed a little, and mowing stripes.
    noise = rng.normal(0, 12, (height, width))
    noise = (noise + np.roll(noise, 1, 0) + np.roll(noise, 1, 1)) / 3
    img += noise
    stripes = ((np.arange(width) // max(8, width // 16)) % 2) * 8
    img[horizon:] += stripes[None, :]
    # Fence posts above the boards, boards with lettering along the far side.
    board_top, board_bottom = horizon - int(0.06 * height), horizon
    for x in range(0, width, max(6, width // 40)):
        img[int(0.12 * height) : board_top, x : x + 2] = 150
    img[board_top:board_bottom] = 200
    for x in range(0, width, max(10, width // 24)):
        w = int(rng.integers(4, max(5, width // 30)))
        h = int(rng.integers(2, max(3, board_bottom - board_top - 2)))
        top = board_top + int(rng.integers(1, max(2, board_bottom - board_top - h)))
        img[top : top + h, x : x + w] = rng.uniform(20, 120)
    # Pitch lines: the far touchline, the halfway line and the centre circle.
    far = horizon + int(0.03 * height)
    img[far : far + 2, int(0.02 * width) : int(0.98 * width)] = 235
    xs = np.linspace(width / 2, width / 2 + 0.25 * width, height - far)
    for k, x in enumerate(xs):
        img[far + k, int(x) : int(x) + 3] = 235
    t = np.linspace(0, 2 * np.pi, 400)
    cx, cy, rx, ry = width / 2 + 0.06 * width, 0.55 * height, 0.15 * width, 0.08 * height
    for u, v in zip(cx + rx * np.cos(t), cy + ry * np.sin(t), strict=True):
        img[int(v) : int(v) + 2, int(u) : int(u) + 2] = 235
    return np.clip(img, 0, 255).astype(np.uint8)


def people(image: np.ndarray, boxes: np.ndarray, seed: int = 0) -> np.ndarray:
    """``image`` with dark and light blobs where ``boxes`` (N, 4) are."""
    rng = np.random.default_rng(seed)
    out = image.copy()
    h, w = out.shape
    for x1, y1, x2, y2 in np.asarray(boxes, np.float64).reshape(-1, 4):
        a, b, c, d = int(max(0, x1)), int(max(0, y1)), int(min(w, x2)), int(min(h, y2))
        if c > a and d > b:
            out[b:d, a:c] = rng.uniform(20, 230)
    return out
