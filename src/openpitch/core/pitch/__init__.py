# SPDX-License-Identifier: GPL-3.0-or-later
"""The pitch: the area of the image where play happens, the pitch model, and pitch
calibration (``model``, ``lens``, ``calibration``; docs/design/calibration.md)."""

from openpitch.core.pitch.area import DEFAULT_MARGIN, PitchArea, foot_points

__all__ = ["DEFAULT_MARGIN", "PitchArea", "foot_points"]
