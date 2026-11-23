# SPDX-License-Identifier: GPL-3.0-or-later
"""Estimating a frame's homography to the reference picture from the static background
(OpenCV, the ``cv`` extra).

Works on a small grayscale copy of the frame (the preview proxy, or the original scaled
down): sway moves the whole picture, so about a thousand pixels across are plenty, and
the static background (boards, fences, goals, lines, floodlight masts) carries the
features. People are masked out, since they move on their own.

Features of the frame are matched to the reference's (ratio test), the homography is
fitted with MAGSAC (1 px) and refitted by least squares on its inliers. Matching to the
reference directly, not frame to frame, keeps errors from adding up over a match, and a
knock is just a larger homography as long as the reference can still be matched.

Methods (docs/design/pipeline.md, "Camera sway"): ``sift`` (the default) and ``orb``.
On real night footage of a pitch warped by known sway, SIFT recovered it to a median of
0.25 4K pixels (95th percentile 1.1) at about 80 ms per 960x720 frame, ORB to 0.7 (95th
percentile 3.3) at 17 ms; on a clean synthetic background both reached about 0.4. Direct
pixel alignment (ECC) diverged whenever its start was not close to the answer (the
knock, the drift) and took 300 ms, so it was left out.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openpitch.core.motion import displacement

METHODS = ("sift", "orb")
#: Fewer matched background points than this: no estimate.
MIN_INLIERS = 20
#: A fit keeping less than this share of the matches is chance, not the scene.
MIN_INLIER_SHARE = 0.25
#: The picture moving by more than this share of its width is a re-aimed camera (or
#: another scene), not sway or a knock.
MAX_SHIFT = 0.25


def cv2_module():
    import cv2

    return cv2


def unavailable() -> str | None:
    """Why the motion stage cannot run here (None: it can): Studio's capability check.
    Looks for OpenCV without importing it."""
    import importlib.util

    if importlib.util.find_spec("cv2") is None:
        return "OpenCV is not installed (uv sync --extra cv)"
    return None


@dataclass
class Estimate:
    #: Frame -> reference in work pixels.
    h: np.ndarray
    #: Median reprojection error of the matched background points (work pixels).
    error: float
    #: Matched background points that fit.
    inliers: int


class Estimator:
    """Estimates homographies of frames to one reference picture."""

    def __init__(self, method: str = "sift", features: int = 2000) -> None:
        if method not in METHODS:
            raise ValueError(f"unknown motion method {method!r}, use one of {METHODS}")
        cv2 = cv2_module()
        self.cv2 = cv2
        self.method = method
        if method == "orb":
            self.detector = cv2.ORB_create(nfeatures=features, fastThreshold=10)
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        else:
            self.detector = cv2.SIFT_create(nfeatures=features)
            self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self._robust = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
        self._ref_kp = None
        self._ref_desc = None
        #: The size of the pictures (width, height), from the last ``features()``.
        self.size: tuple[int, int] | None = None

    def features(self, gray: np.ndarray, mask: np.ndarray | None = None):
        self.size = (gray.shape[1], gray.shape[0])
        return self.detector.detectAndCompute(gray, mask)

    def set_reference(self, gray: np.ndarray, mask: np.ndarray | None = None) -> None:
        self._ref_kp, self._ref_desc = self.features(gray, mask)

    @property
    def has_reference(self) -> bool:
        return self._ref_desc is not None

    @property
    def reference(self):
        """The reference's features (as ``features()`` returns them)."""
        return self._ref_kp, self._ref_desc

    def set_reference_features(self, features) -> None:
        self._ref_kp, self._ref_desc = features

    def estimate(self, gray: np.ndarray, mask: np.ndarray | None = None) -> Estimate | None:
        """The homography from ``gray`` to the reference, or None if it cannot be
        measured (too few matches)."""
        return self.match(self.features(gray, mask), (self._ref_kp, self._ref_desc))

    def match(self, frame, reference) -> Estimate | None:
        """The homography between two sets of features (``features()``), frame to
        reference."""
        cv2 = self.cv2
        kp, desc = frame
        ref_kp, ref_desc = reference
        if desc is None or ref_desc is None or len(kp) < MIN_INLIERS:
            return None
        pairs = self.matcher.knnMatch(desc, ref_desc, k=2)
        good = [m for m, *rest in pairs if rest and m.distance < 0.8 * rest[0].distance]
        if len(good) < MIN_INLIERS:
            return None
        src = np.float32([kp[m.queryIdx].pt for m in good])
        dst = np.float32([ref_kp[m.trainIdx].pt for m in good])
        h, inliers = cv2.findHomography(src, dst, self._robust, 1.0, maxIters=2000)
        if h is None:
            return None
        inl = inliers.ravel().astype(bool)
        if inl.sum() < max(MIN_INLIERS, MIN_INLIER_SHARE * len(good)):
            return None
        refit, _ = cv2.findHomography(src[inl], dst[inl], 0)
        if refit is not None:
            h = refit
        h = h / h[2, 2]
        if self.size is not None:
            width, height = self.size
            if displacement(h, width, height) > MAX_SHIFT * width:
                return None
        proj = cv2.perspectiveTransform(src[inl][None], h)[0]
        error = float(np.median(np.linalg.norm(proj - dst[inl], axis=1)))
        return Estimate(h, error, int(inl.sum()))


def people_mask(
    shape: tuple[int, int], boxes: np.ndarray, scale: float = 1.0, grow: float = 0.3
) -> np.ndarray:
    """A mask of the static background (255) for a work picture of ``shape`` (h, w): the
    people's ``boxes`` (source pixels, scaled by ``scale``) and some room around them
    are 0."""
    mask = np.full(shape, 255, np.uint8)
    for x1, y1, x2, y2 in np.asarray(boxes, np.float64).reshape(-1, 4) * scale:
        gw, gh = (x2 - x1) * grow, (y2 - y1) * grow
        a, b = int(max(0, x1 - gw)), int(max(0, y1 - gh))
        c, d = int(min(shape[1], x2 + gw + 1)), int(min(shape[0], y2 + gh + 1))
        mask[b:d, a:c] = 0
    return mask
