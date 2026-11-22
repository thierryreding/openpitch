# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-user configuration file (TOML).

Settings that belong to one user and never to the repository: e.g. where uploads go
(``[upload]``, see ``openpitch.core.share``), which may name clubs and teams.

Location: ``$OPENPITCH_CONFIG`` if set, else ``config.toml`` in the platform's config
directory: ``$XDG_CONFIG_HOME/openpitch`` (default ``~/.config/openpitch``) on Linux,
``~/Library/Application Support/openpitch`` on macOS, ``%APPDATA%\\openpitch`` on Windows.
"""

from __future__ import annotations

import os
import sys
import tomllib
from pathlib import Path
from typing import Any


def config_path() -> Path:
    if override := os.environ.get("OPENPITCH_CONFIG"):
        return Path(override)
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "openpitch" / "config.toml"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "openpitch" / "config.toml"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "openpitch" / "config.toml"


class ConfigError(ValueError):
    """The configuration file exists but cannot be used."""


def load_config(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """The configuration as a dict; empty if the file does not exist."""
    path = Path(path) if path is not None else config_path()
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        return {}
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from e
