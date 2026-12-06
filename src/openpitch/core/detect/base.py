# SPDX-License-Identifier: GPL-3.0-or-later
"""Detector interface and backend lookup.

A detector takes images (``(H, W, 3)`` uint8 arrays, RGB, or BGR if its ``channels`` is
``"bgr"``) and returns one ``Detections`` per image, in that image's pixels. Callers
decode straight into the detector's order: flipping channels of a tile copies it, which
cost more than the inference of a small model. Class names are OpenPitch's (``person``, ``ball``,
...), never a backend's numeric ids.

Backends are named in ``DetectorSpec.backend``: a built-in name (``ultralytics``) or
``"module:factory"`` for anything importable, where ``factory(spec)`` returns a
detector. The spec is picklable, so a job can build the detector inside its worker.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict

from openpitch.core.schema.analysis import ModelRef


@dataclass
class Detections:
    """Detections in one image: ``boxes`` ``(N, 4)`` x1, y1, x2, y2 in pixels, ``scores``
    ``(N,)`` and ``classes`` ``(N,)`` (OpenPitch class names)."""

    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    scores: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    classes: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=object))

    def __len__(self) -> int:
        return len(self.scores)

    @classmethod
    def concat(cls, parts: list[Detections]) -> Detections:
        parts = [p for p in parts if len(p)]
        if not parts:
            return cls()
        return cls(
            np.concatenate([p.boxes for p in parts]).astype(np.float32),
            np.concatenate([p.scores for p in parts]).astype(np.float32),
            np.concatenate([p.classes for p in parts]),
        )

    def select(self, keep: np.ndarray) -> Detections:
        return Detections(self.boxes[keep], self.scores[keep], self.classes[keep])

    def shifted(self, dx: float, dy: float) -> Detections:
        return Detections(
            self.boxes + np.array([dx, dy, dx, dy], np.float32), self.scores, self.classes
        )


class DetectorSpec(BaseModel):
    """What detector to build. Recorded in the analysis header's ``params``."""

    model_config = ConfigDict(frozen=True)

    backend: str = "ultralytics"
    #: Weights: a file name the backend knows how to fetch, or a path.
    weights: str = "yolo26m.pt"
    #: Network input size (pixels, the longer side).
    imgsz: int = 1280
    #: Minimum confidence kept.
    conf: float = 0.25
    #: Per-class minimum confidence, overriding ``conf``. The ball is kept down to 0.05:
    #: a distant ball scores low, and ball selection over time
    #: (``openpitch.core.track.ball``) sorts out the false candidates.
    class_conf: dict[str, float] = {"ball": 0.05}
    #: OpenPitch classes to keep (None: everything the model knows).
    classes: tuple[str, ...] | None = ("person", "ball")
    #: "auto" (the first GPU if there is one), "cpu", "cuda:0", ...
    device: str = "auto"
    #: Images per inference call.
    batch: int = 8

    @property
    def min_conf(self) -> float:
        """The lowest confidence any class keeps: what the backend has to return."""
        return min([self.conf, *self.class_conf.values()])

    def keep(self, det: Detections) -> Detections:
        """``det`` without detections below their class's confidence."""
        if not self.class_conf or len(det) == 0:
            return det
        thresholds = np.array([self.class_conf.get(c, self.conf) for c in det.classes])
        return det.select(det.scores >= thresholds)


class Detector(Protocol):
    spec: DetectorSpec
    #: "rgb" or "bgr": the channel order ``detect`` expects.
    channels: str

    def detect(self, images: list[np.ndarray]) -> list[Detections]: ...

    def model_ref(self) -> ModelRef: ...


_BUILTIN = {"ultralytics": "openpitch.core.detect.ultralytics_backend:make"}


def _resolve(name: str):
    target = _BUILTIN.get(name, name)
    module, sep, attr = target.partition(":")
    if not sep:
        raise ValueError(f"unknown detector backend {name!r}, use one of {list(_BUILTIN)}")
    return getattr(importlib.import_module(module), attr)


def make_detector(spec: DetectorSpec) -> Detector:
    """Build the detector ``spec`` names (imports its backend now)."""
    return _resolve(spec.backend)(spec)


def trainer(backend: str = "ultralytics"):
    """The training function of a backend (``train`` in its module, docs/decisions/0027):
    ``train(weights, tiles, out, *, epochs, imgsz, batch, device, progress, cancel)``,
    which returns the trained weights' path."""
    target = _BUILTIN.get(backend, backend)
    fn = getattr(importlib.import_module(target.partition(":")[0]), "train", None)
    if fn is None:
        raise ValueError(f"the detector backend {backend!r} cannot train")
    return fn


def available_backends() -> dict[str, str | None]:
    """Built-in backends and why each is unusable here (None: usable).

    For Studio's capability check: extraction is offered only if one is usable.
    """
    out: dict[str, str | None] = {}
    for name, target in _BUILTIN.items():
        module = importlib.import_module(target.partition(":")[0])
        out[name] = module.unavailable()
    return out
