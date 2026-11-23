# SPDX-License-Identifier: GPL-3.0-or-later
"""Camera motion of a static camera: sway on a mast, a knock (docs/design/pipeline.md,
"Camera sway").

Each analyzed frame gets a homography that maps its pixels to the reference picture,
the one the pitch area and calibration were drawn on. A mast top moves centimetres while
the pitch is tens of metres away, so the camera only rotates, and a rotation is exactly
a homography between pictures. This package holds the geometry (NumPy only); the
estimator (``estimate``, OpenCV, the ``cv`` extra) and the job (``run``) import OpenCV
lazily.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

IDENTITY = np.eye(3)


def apply(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    """``points`` (N, 2) mapped through the homography ``h`` (3, 3)."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    q = np.column_stack([p, np.ones(len(p))]) @ np.asarray(h, np.float64).T
    return q[:, :2] / q[:, 2:3]


def map_boxes(boxes: np.ndarray, h: np.ndarray | None) -> np.ndarray:
    """Boxes (N, 4) mapped through ``h``: the bounding box of the mapped corners. None
    or the identity returns the boxes unchanged."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    if h is None or len(boxes) == 0:
        return boxes
    x1, y1, x2, y2 = boxes.T
    corners = np.stack([np.column_stack(c) for c in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))])
    mapped = apply(h, corners.reshape(-1, 2)).reshape(4, -1, 2)
    return np.column_stack(
        [
            mapped[:, :, 0].min(axis=0),
            mapped[:, :, 1].min(axis=0),
            mapped[:, :, 0].max(axis=0),
            mapped[:, :, 1].max(axis=0),
        ]
    )


def rotation_homography(
    yaw: float, pitch: float, roll: float, focal: float, center: tuple[float, float]
) -> np.ndarray:
    """The homography of a camera rotating by small angles (degrees) about its center:
    K R K^-1, with the principal point at ``center``. It maps the picture before the
    rotation to the picture after it."""
    a, b, c = np.radians([yaw, pitch, roll])
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    k = np.array([[focal, 0, center[0]], [0, focal, center[1]], [0, 0, 1.0]])
    h = k @ (rz @ rx @ ry) @ np.linalg.inv(k)
    return h / h[2, 2]


def displacement(h: np.ndarray | None, width: int, height: int) -> float:
    """How far (pixels) ``h`` moves the corners of a ``width`` x ``height`` picture at
    most: below about a pixel, a frame needs no correction."""
    if h is None:
        return 0.0
    corners = np.array([(0, 0), (width, 0), (width, height), (0, height)], np.float64)
    return float(np.abs(apply(h, corners) - corners).max())


#: Below this many pixels of corner displacement a frame counts as unmoved.
STILL_PX = 1.0


def write_motion(
    path,
    video,
    frames,
    pts,
    matrices,
    *,
    params: dict | None = None,
    still_px: float = STILL_PX,
) -> None:
    """Write a motion file with one reference (the first frame's picture) from known
    homographies (frame -> reference): for the synthetic benchmark's exact motion."""
    from openpitch.core.schema.motion import Header, Motion, MotionWriter, Reference

    path = Path(path)
    if path.exists():
        path.unlink()
    header = Header(video=video, params=params or {"method": "given"})
    with MotionWriter.open(path, header) as writer:
        writer.write(Reference(id=0, frame=int(frames[0]), pts=int(pts[0])))
        for f, p, h in zip(frames, pts, matrices, strict=True):
            moved = displacement(h, video.width, video.height) >= still_px
            h = np.asarray(h).ravel() if moved else None
            writer.write(Motion(frame=int(f), pts=int(p), h=h))
