# SPDX-License-Identifier: GPL-3.0-or-later
"""Fine-tuning the detector on a club's own footage (docs/decisions/0027).

- ``manifest``: the training set, as a JSONL manifest in the user data directory:
  fingerprints, frames, tiles and boxes, never pictures or file names.
- ``tiles``: the pictures, cut from the videos into the cache when training runs.
- ``run``: the training job (behind the detector backend, 0007), the model card, the
  held-out score and where trained weights live.

Nothing here imports Ultralytics, torch or OpenCV at import time.
"""

from openpitch.core.train.manifest import (
    Box,
    Item,
    ManifestHeader,
    SetSettings,
    TrainingSet,
    VideoEntry,
    build_set,
    load_set,
    save_set,
)

__all__ = [
    "Box",
    "Item",
    "ManifestHeader",
    "SetSettings",
    "TrainingSet",
    "VideoEntry",
    "build_set",
    "load_set",
    "save_set",
]
