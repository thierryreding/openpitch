# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-user data directory for files the user made that have no better place.

Unlike the cache (``openpitch.core.cache``), nothing here can be rebuilt: e.g.
annotations of videos on read-only media. Set ``OPENPITCH_DATA_DIR`` to override the
location (tests, portable installs). Default: ``$XDG_DATA_HOME/openpitch`` (default
``~/.local/share/openpitch``) on Linux, ``~/Library/Application Support/openpitch`` on
macOS, ``%APPDATA%\\openpitch\\Data`` on Windows.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def data_dir() -> Path:
    if override := os.environ.get("OPENPITCH_DATA_DIR"):
        return Path(override)
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "openpitch" / "Data"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "openpitch"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "openpitch"
