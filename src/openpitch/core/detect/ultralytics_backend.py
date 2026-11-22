# SPDX-License-Identifier: GPL-3.0-or-later
"""Ultralytics YOLO detector backend (docs/decisions/0007).

The only module that imports Ultralytics, and only when a detector is built. It is
AGPL-3.0 and part of the ``gpu`` extra; nothing outside returns its types.

- Weights are fetched into OpenPitch's cache (``<cache>/models``), never into the
  working directory or the repository.
- Ultralytics' usage analytics are switched off for the process (without changing the
  user's Ultralytics settings file): OpenPitch never reports anything about a user's
  machine or footage to a third party.
- COCO models know ``person`` and ``sports ball``: they become ``person`` and ``ball``.
  Models trained on football classes (player, goalkeeper, referee, ball) keep theirs.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import numpy as np

from openpitch.core.detect.base import Detections, DetectorSpec
from openpitch.core.schema.analysis import ModelRef

#: Model class names -> OpenPitch class names (others are kept as they are).
CLASS_NAMES = {"sports ball": "ball", "football": "ball", "soccer ball": "ball"}


def unavailable() -> str | None:
    """Why this backend cannot run here (None: it can)."""
    for module in ("torch", "ultralytics"):
        if importlib.util.find_spec(module) is None:
            return f"{module} is not installed (uv sync --extra gpu)"
    return None


def models_dir() -> Path:
    from openpitch.core.cache import cache_dir

    return cache_dir() / "models"


def _quiet_ultralytics() -> None:
    from ultralytics.utils import events

    events.events.enabled = False


def _device(name: str) -> str:
    if name != "auto":
        return name
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


class UltralyticsDetector:
    #: Ultralytics takes NumPy images in OpenCV's BGR order.
    channels = "bgr"

    def __init__(self, spec: DetectorSpec) -> None:
        reason = unavailable()
        if reason:
            raise RuntimeError(f"the ultralytics backend is unavailable: {reason}")
        _quiet_ultralytics()
        from ultralytics import YOLO

        self.spec = spec
        weights = Path(spec.weights)
        if not weights.is_absolute() and len(weights.parts) == 1:
            weights = models_dir() / weights  # fetched there if it is a known model
            weights.parent.mkdir(parents=True, exist_ok=True)
        self.weights = weights
        self.device = _device(spec.device)
        self.model = YOLO(str(weights))
        names = self.model.names  # id -> model class name
        self._names = {i: CLASS_NAMES.get(n, n) for i, n in names.items()}
        wanted = set(spec.classes) if spec.classes is not None else None
        self._ids = None if wanted is None else [i for i, n in self._names.items() if n in wanted]
        if self._ids is not None and not self._ids:
            raise ValueError(f"{weights.name} knows none of the classes {spec.classes}")
        self._half = self.device.startswith("cuda")

    def model_ref(self) -> ModelRef:
        digest = hashlib.sha256(self.weights.read_bytes()).hexdigest()[:16]
        return ModelRef(role="detector", name=self.weights.name, version=f"sha256:{digest}")

    def detect(self, images: list[np.ndarray]) -> list[Detections]:
        out: list[Detections] = []
        for start in range(0, len(images), self.spec.batch):
            chunk = images[start : start + self.spec.batch]
            results = self.model.predict(
                chunk,
                imgsz=self.spec.imgsz,
                conf=self.spec.min_conf,
                classes=self._ids,
                device=self.device,
                quantize=16 if self._half else 32,
                verbose=False,
            )
            for r in results:
                boxes = r.boxes
                ids = boxes.cls.cpu().numpy().astype(int)
                out.append(
                    Detections(
                        boxes.xyxy.cpu().numpy().astype(np.float32),
                        boxes.conf.cpu().numpy().astype(np.float32),
                        np.array([self._names[i] for i in ids], dtype=object),
                    )
                )
        return out


def make(spec: DetectorSpec) -> UltralyticsDetector:
    return UltralyticsDetector(spec)
