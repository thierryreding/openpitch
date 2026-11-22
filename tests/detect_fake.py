# SPDX-License-Identifier: GPL-3.0-or-later
"""Fake detector backends for tests (``DetectorSpec(backend="detect_fake:...")``).

- ``red``: finds pure red rectangles (R > 200, G and B < 60), as ``person``.
- ``whole``: one ``person`` box covering each whole input image.
"""

from __future__ import annotations

import numpy as np

from openpitch.core.detect.base import Detections, DetectorSpec
from openpitch.core.schema.analysis import ModelRef

#: Every call to ``detect`` appends the sizes of the images it got.
CALLS: list[list[tuple[int, int]]] = []


def _components(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Bounding boxes (x1, y1, x2, y2, exclusive ends) of 4-connected components."""
    seen = np.zeros_like(mask)
    boxes = []
    for y, x in zip(*np.nonzero(mask), strict=True):
        if seen[y, x]:
            continue
        stack, xs, ys = [(y, x)], [], []
        seen[y, x] = True
        while stack:
            cy, cx = stack.pop()
            xs.append(cx)
            ys.append(cy)
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                inside = 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1]
                if inside and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        boxes.append((min(xs), min(ys), max(xs) + 1, max(ys) + 1))
    return boxes


class _Fake:
    channels = "rgb"

    def __init__(self, spec: DetectorSpec, kind: str) -> None:
        self.spec = spec
        self.kind = kind

    def model_ref(self) -> ModelRef:
        return ModelRef(role="detector", name=f"fake-{self.kind}", version="1")

    def detect(self, images):
        CALLS.append([im.shape[1::-1] for im in images])
        out = []
        for im in images:
            if self.kind == "whole":
                boxes = [(0, 0, im.shape[1], im.shape[0])]
            else:
                r, g, b = (im[..., i].astype(int) for i in range(3))
                boxes = _components((r > 200) & (g < 60) & (b < 60))
            out.append(
                Detections(
                    np.array(boxes, np.float32).reshape(-1, 4),
                    np.full(len(boxes), 0.9, np.float32),
                    np.array(["person"] * len(boxes), dtype=object),
                )
            )
        return out


def red(spec: DetectorSpec) -> _Fake:
    return _Fake(spec, "red")


def whole(spec: DetectorSpec) -> _Fake:
    return _Fake(spec, "whole")


class _FakeBgr(_Fake):
    channels = "bgr"

    def detect(self, images):  # sees blue where the RGB fake sees red
        return super().detect([im[..., ::-1] for im in images])


def red_bgr(spec: DetectorSpec) -> _FakeBgr:
    return _FakeBgr(spec, "red")
