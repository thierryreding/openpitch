# SPDX-License-Identifier: GPL-3.0-or-later
"""Camera profiles: the calibration of one camera in one recording mode.

A profile is a JSON file (``CameraProfile``). It holds a pinhole model with OpenCV's
distortion coefficients, or OpenCV's fisheye model for wide lenses that are not
rectilinear, the mode it was calibrated in (resolution, frame rate, and the
camera's FOV and stabilization settings where the metadata records them), the fit, and
where it came from. Profiles are per mode: a lens setting, stabilization (which crops)
or a different resolution needs its own profile. See docs/design/camera.md.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from openpitch.core.camera.board import BoardSpec

#: Distortion models, simplest first. Coefficients are stored in OpenCV order: for the
#: pinhole models (k1, k2, p1, p2, k3), with zeros for terms a model does not use; for
#: ``fisheye`` (OpenCV's ``cv2.fisheye``: ``theta_d = theta (1 + k1 theta^2 + k2
#: theta^4 + k3 theta^6 + k4 theta^8)``), (k1, k2, k3, k4).
DISTORTION_MODELS = ("none", "k1k2", "fisheye", "k1k2p1p2k3")
DistortionModel = Literal["none", "k1k2", "fisheye", "k1k2p1p2k3"]
PROFILE_VERSION = 1


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class Intrinsics(_Frozen):
    """Pinhole camera matrix in source pixels."""

    fx: float
    fy: float
    cx: float
    cy: float


class FieldOfView(_Frozen):
    """Degrees, after undistortion: between opposite edge midpoints, and corners."""

    horizontal: float
    vertical: float
    diagonal: float


class Fit(_Frozen):
    distortion_model: DistortionModel
    rms_px: float
    frame_rms_median_px: float
    frame_rms_max_px: float
    intrinsics: Intrinsics
    distortion: list[float]
    fov: FieldOfView


class Unfitted(_Frozen):
    distortion_model: DistortionModel
    reason: str


class CameraInfo(_Frozen):
    """From the recording's metadata where it has any (DJI ``CAM meta``)."""

    model: str | None = None
    #: The unit's serial number: never in a shared profile.
    serial: str | None = None
    firmware: str | None = None


class CameraMode(_Frozen):
    width: int
    height: int
    #: Frame rate as a fraction, e.g. "60000/1001".
    fps: str | None = None
    #: Camera FOV setting, e.g. "standard" (DJI Standard (Dewarp)); None if unknown.
    fov_setting: str | None = None
    #: Electronic stabilization (it crops); None if unknown.
    stabilization: bool | None = None


class SourceRef(_Frozen):
    content_hash: str
    file_name: str


class CameraProfile(_Frozen):
    kind: Literal["camera_profile"] = "camera_profile"
    version: int = PROFILE_VERSION
    camera: CameraInfo
    mode: CameraMode
    intrinsics: Intrinsics
    distortion_model: DistortionModel
    #: OpenCV order: (k1, k2, p1, p2, k3), or (k1, k2, k3, k4) for ``fisheye``.
    distortion: list[float]
    rms_px: float
    fov: FieldOfView
    #: Every model that was fitted, for comparison.
    fits: list[Fit]
    #: Models that could not be fitted, and why.
    unfitted: list[Unfitted] = []
    frames_used: int
    corners_used: int
    #: Image cells (8 across, 6 down) with detected corners: "#" covered, "." not.
    coverage: list[str]
    board: BoardSpec
    #: The board clip; None in a shared profile (docs/decisions/0022).
    source: SourceRef | None = None
    created_at: str | None = None
    tool: str
    #: Shared: written by ``openpitch camera share``, without what identifies the
    #: camera (serial, the clip, when it was made).
    shared: bool = False
    #: Free text, e.g. that a profile with stabilization on only holds approximately.
    note: str | None = None

    def coverage_cells(self) -> int:
        return sum(row.count("#") for row in self.coverage)


def profile_path(video: str | os.PathLike[str]) -> tuple[Path, str | None]:
    """Where the profile of a calibration ``video`` goes, and why not beside it (None
    when it does): ``<video>.camera.json`` beside the video, else (a read-only folder,
    e.g. the camera's card) in the user data directory, ``cameras/<video>.camera.json``."""
    from openpitch.core.datadir import data_dir

    video = Path(video)
    beside = video.with_suffix(".camera.json")
    if beside.exists() or os.access(video.parent, os.W_OK):
        return beside, None
    return (
        data_dir() / "cameras" / beside.name,
        f"{video.parent} is not writable",
    )


def save_profile(profile: CameraProfile, path: str | os.PathLike[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(profile.model_dump_json(indent=1) + "\n")


def load_profile(path: str | os.PathLike[str]) -> CameraProfile:
    return CameraProfile.model_validate_json(Path(path).read_text())
