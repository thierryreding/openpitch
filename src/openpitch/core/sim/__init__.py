# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic matches with exact ground truth, to measure tracking and ball selection.

No rendering: players and the ball move in pitch coordinates (``scene``), a camera
model projects them to source pixels (``camera``), and a noise model turns them into
the detections a detector would report, written as an ordinary detection analysis file
(``detect``). ``metrics`` scores a tracked analysis against the ground truth.
"""

from openpitch.core.sim.camera import Camera, SwaySpec
from openpitch.core.sim.detect import NoiseSpec, Truth, synthesize
from openpitch.core.sim.metrics import BallMetrics, TrackingMetrics, ball_metrics, tracking_metrics
from openpitch.core.sim.scene import Scene, SceneSpec, simulate

__all__ = [
    "BallMetrics",
    "Camera",
    "NoiseSpec",
    "Scene",
    "SceneSpec",
    "SwaySpec",
    "TrackingMetrics",
    "Truth",
    "ball_metrics",
    "simulate",
    "synthesize",
    "tracking_metrics",
]
