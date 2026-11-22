# SPDX-License-Identifier: GPL-3.0-or-later
"""Object detection: detector backends, tiled inference, and the detection job.

Backends are imported lazily (docs/decisions/0002); Ultralytics only inside its own
backend (docs/decisions/0007). Everything else sees ``Detections`` (NumPy arrays).
"""

from openpitch.core.detect.base import (
    Detections,
    DetectorSpec,
    available_backends,
    make_detector,
)
from openpitch.core.detect.tiling import TileSpec, merge, tile_grid

__all__ = [
    "DetectorSpec",
    "Detections",
    "TileSpec",
    "available_backends",
    "make_detector",
    "merge",
    "tile_grid",
]
