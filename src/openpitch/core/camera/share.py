# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared camera profiles (docs/decisions/0022): a profile without what identifies the
camera, the ones shipped with OpenPitch, and finding the profile of a recording.

A shared copy drops the camera's serial number, the board clip (its file name holds
the date and time of the recording) and when the profile was made. What is left (the
model, firmware, mode, fits, coverage and board) says how good the profile is, so a
reviewer can check it without the clip.

Profiles are found by the recording's camera metadata (model, FOV setting,
stabilization) and aspect ratio: the user's own profiles first (``cameras/`` in the user
data directory, the newest first), then the shipped ones (``profiles/`` in this
package).
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from openpitch.core.camera.profile import CameraProfile, load_profile

#: Shipped profiles (package data).
SHIPPED = Path(__file__).parent / "profiles"
SUFFIX = ".camera.json"
#: What a shipped profile must meet.
MAX_RMS_PX = 1.0
MIN_COVERAGE = 36
APPROXIMATE_NOTE = (
    "Recorded with stabilization on, which crops and turns the picture over time: the"
    " profile holds only approximately."
)


def share(profile: CameraProfile, note: str | None = None) -> tuple[CameraProfile, list[str]]:
    """A copy of ``profile`` without what identifies the camera, and warnings where it
    falls short of what a shipped profile must meet."""
    if note is None and profile.mode.stabilization:
        note = profile.note or APPROXIMATE_NOTE
    shared = profile.model_copy(
        update={
            "camera": profile.camera.model_copy(update={"serial": None}),
            "source": None,
            "created_at": None,
            "shared": True,
            "note": note if note is not None else profile.note,
        }
    )
    return shared, check(shared)


def check(profile: CameraProfile) -> list[str]:
    """Why a profile could not be shipped as it is (empty: it can)."""
    out = []
    if profile.camera.serial or profile.source is not None or profile.created_at:
        out.append("it identifies the camera (serial, board clip or date): share it first")
    if not profile.camera.model:
        out.append("it names no camera model, so no recording would find it")
    if profile.rms_px > MAX_RMS_PX:
        out.append(f"its RMS is {profile.rms_px:.2f} px (at most {MAX_RMS_PX:g})")
    cells = profile.coverage_cells()
    if cells < MIN_COVERAGE:
        out.append(
            f"the board covered {cells} of 48 cells (at least {MIN_COVERAGE}): record again,"
            " reaching the edges and corners"
        )
    if profile.mode.stabilization and not profile.note:
        out.append("it was made with stabilization on: say so in a note")
    return out


def shared_name(profile: CameraProfile) -> str:
    """The file name of a shared profile: the model and the mode, nothing else."""
    mode = profile.mode
    parts = [
        profile.camera.model or "unknown",
        f"{mode.width}x{mode.height}",
        mode.fov_setting or "fov-unknown",
    ]
    if mode.stabilization:
        parts.append("stab")
    name = "-".join(parts).lower()
    return re.sub(r"[^a-z0-9_.x-]+", "", name.replace(" ", "")) + SUFFIX


def _aspect(width: int, height: int) -> float:
    return width / height


def matches(
    profile: CameraProfile,
    model: str | None,
    fov: str | None,
    stabilization: bool | None,
    width: int,
    height: int,
) -> bool:
    """Whether ``profile`` is for this camera model and mode (any size of the same
    aspect ratio)."""
    mode = profile.mode
    if not model or not profile.camera.model:
        return False
    same_model = profile.camera.model.replace(" ", "").lower() == model.replace(" ", "").lower()
    return (
        same_model
        and mode.fov_setting == fov
        and mode.stabilization == stabilization
        and abs(_aspect(mode.width, mode.height) / _aspect(width, height) - 1) <= 0.01
    )


def _profiles(folder: Path) -> list[tuple[Path, CameraProfile]]:
    out = []
    if not folder.is_dir():
        return out
    for path in sorted(folder.glob("*" + SUFFIX)):
        try:
            out.append((path, load_profile(path)))
        except (OSError, ValueError):
            continue  # not a profile, or one of a newer version
    return out


def user_profiles() -> list[tuple[Path, CameraProfile]]:
    from openpitch.core.datadir import data_dir

    found = _profiles(data_dir() / "cameras")
    return sorted(found, key=lambda item: item[0].stat().st_mtime, reverse=True)


def shipped_profiles() -> list[tuple[Path, CameraProfile]]:
    return _profiles(SHIPPED)


def find_profile(
    video: str | os.PathLike[str], width: int, height: int
) -> tuple[Path, CameraProfile] | None:
    """The profile of a recording: by its camera metadata (DJI's) and its aspect
    ratio, the user's own first, then the shipped ones. None: no metadata, or no
    profile of that mode."""
    from openpitch.core.video.dji import read_header

    try:
        header = read_header(video)
    except Exception:  # unreadable metadata is no metadata
        header = None
    if header is None:
        return None
    for path, profile in user_profiles() + shipped_profiles():
        if matches(profile, header.model, header.fov, header.stabilization, width, height):
            return path, profile
    return None
